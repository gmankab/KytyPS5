//! `shc-gpu-mesh --recipes R --store S --oracle O --first-op A --last-op B --count N --out TSV --log LOG [--no-validation]`
//!
//! Pipeline creation only (nothing is drawn): for up to N distinct mesh modules used by the oracle
//! ops A..=B, compiles the Rust mesh module from exactly the reference's recipe inputs and creates
//! two graphics pipelines with the op's pixel module (the reference's) and attachment formats:
//! reference mesh + pixel (control) and Rust mesh + pixel. The layout is the union of the
//! reference mesh, the Rust mesh and the pixel module's bindings (creation only: the Rust module
//! need not be bindable). Run under the GPU lock.

use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::path::Path;
use std::sync::Arc;

use psvi_shc_gpu::reflect::{Reflection, reflect};
use psvi_shc_gpu::run::{Gpu, RefFacts};
use psvi_shc_gpu::{Error, Result};
use psvi_vk::{GraphicsPipeline, GraphicsPipelineDesc, ShaderModule, ShaderStage, vk};

const MESH_EXT: u32 = 5365;
const FRAGMENT: u32 = 4;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let (Some(recipes), Some(store), Some(oracle), Some(out), Some(log)) =
        (arg("--recipes"), arg("--store"), arg("--oracle"), arg("--out"), arg("--log"))
    else {
        eprintln!("usage: shc-gpu-mesh --recipes R --store S --oracle O --first-op A --last-op B --count N --out TSV --log LOG");
        std::process::exit(2);
    };
    let first: u64 = arg("--first-op").and_then(|x| x.parse().ok()).unwrap_or(0);
    let last: u64 = arg("--last-op").and_then(|x| x.parse().ok()).unwrap_or(u64::MAX);
    let count: usize = arg("--count").and_then(|x| x.parse().ok()).unwrap_or(10);
    let validation = !a.iter().any(|x| x == "--no-validation");
    let list_only = a.iter().any(|x| x == "--list");
    if let Err(e) = run(&recipes, &store, &oracle, first, last, count, &out, &log, validation, list_only) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run(
    recipes: &str,
    store: &str,
    oracle: &str,
    first: u64,
    last: u64,
    count: usize,
    out: &str,
    log: &str,
    validation: bool,
    list_only: bool,
) -> Result<()> {
    psvi_shader::init(true, true).ok();
    let st = psvi_shader::Store::open(Path::new(store)).map_err(|e| Error::Input(format!("store: {e}")))?;
    let rec = psvi_shader::Recipes::open(Path::new(recipes)).map_err(|e| Error::Input(format!("recipes: {e}")))?;
    let od = psvi_oracle::OracleDump::open(oracle).map_err(|e| Error::Input(format!("oracle: {e:?}")))?;
    // candidate (mesh, pixel, colour formats, depth format) per distinct mesh module
    let mut cands: Vec<(u64, u64, Vec<u32>, u32, u64)> = Vec::new();
    let mut seen = HashSet::new();
    let mut stage_cache: HashMap<u64, u32> = HashMap::new();
    let mut model = |id: u64| -> u32 {
        *stage_cache.entry(id).or_insert_with(|| {
            st.find_module(id).and_then(|ix| st.load_module(ix)).map_or(0, |m| reflect(m.spirv()).exec_model)
        })
    };
    for op in od.ops.iter().filter(|o| o.ordinal >= first && o.ordinal <= last) {
        let ids: Vec<u64> = op.slots.iter().filter(|s| s.present()).map(|s| s.module_id).collect();
        let mesh = ids.iter().copied().find(|&i| model(i) == MESH_EXT);
        let pix = ids.iter().copied().find(|&i| model(i) == FRAGMENT);
        let (Some(m), Some(p)) = (mesh, pix) else { continue };
        if !seen.insert(m) {
            continue;
        }
        let colors: Vec<u32> = (0..op.color_count.min(8) as usize).map(|i| op.colors[i].vk_format).collect();
        cands.push((m, p, colors, op.depth.vk_format, op.ordinal));
        if cands.len() >= count {
            break;
        }
    }
    if list_only {
        for c in &cands {
            println!("{:016x}\t{:016x}\t{:?}\t{}\top {}", c.0, c.1, c.2, c.3, c.4);
        }
        return Ok(());
    }
    // recipes of the wanted mesh modules
    let want: HashSet<u64> = cands.iter().map(|c| c.0).collect();
    let mut recipe_of: HashMap<u64, psvi_shc_review::OwnedRecipe> = HashMap::new();
    let info = rec.info().map_err(|e| Error::Input(format!("{e}")))?;
    for i in 0..info.variant_count {
        if let Ok(r) = rec.get(i) {
            if want.contains(&r.module_id) && !recipe_of.contains_key(&r.module_id) {
                recipe_of.insert(r.module_id, psvi_shc_review::OwnedRecipe::from_recipe(&r));
            }
        }
    }
    let comp = psvi_shc::ShaderCompiler::with_layout(psvi_shc::ir::LayoutVersion::V0);
    let mut gpu = Gpu::new(validation, Path::new(log))?;
    let mut tsv = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
    writeln!(tsv, "mesh_id\tpixel_id\top\tref_words\trust_words\tcontrol\trust\tvalidation_errors\tdetail")?;
    for (mid, pid, colors, depth, ord) in cands {
        gpu.take_validation();
        let head = format!("{mid:016x}\t{pid:016x}\t{ord}");
        let Some(r) = recipe_of.get(&mid) else {
            writeln!(tsv, "{head}\t0\t0\tskip\tskip\t0\tno recipe")?;
            continue;
        };
        let ours = match comp.compile(&r.input()) {
            Ok((_, m)) => m.spirv,
            Err(e) => {
                writeln!(tsv, "{head}\t0\t0\tskip\tskip\t0\tnot compiled: {e}")?;
                continue;
            }
        };
        let load = |id: u64| st.find_module(id).and_then(|ix| st.load_module(ix));
        let (Ok(rm), Ok(pm)) = (load(mid), load(pid)) else {
            writeln!(tsv, "{head}\t0\t0\tskip\tskip\t0\tstored module missing")?;
            continue;
        };
        let rmw = rm.spirv().to_vec();
        let pmw = pm.spirv().to_vec();
        let mut facts = RefFacts::default();
        let ri = rm.info().map_err(|e| Error::Input(format!("{e}")))?;
        let pi = pm.info().map_err(|e| Error::Input(format!("{e}")))?;
        // run-time array counts: mesh kinds for group 0, pixel kinds for group 1 (index % 58)
        facts.descriptor_counts =
            ri.descriptor_counts.iter().zip(pi.descriptor_counts.iter()).map(|(a, b)| (*a).max(*b)).collect();
        let (rr, or, pr) = (reflect(&rmw), reflect(&ours), reflect(&pmw));
        let mut union = Reflection::default();
        let mut conflict = String::new();
        for x in [&rr, &or, &pr] {
            for (k, b) in &x.bindings {
                match union.bindings.get(k) {
                    Some(u) if u.kind != b.kind => conflict = format!("binding {k:?} {:?} vs {:?}", u.kind, b.kind),
                    Some(u) if u.count != 0 && (b.count == 0 || b.count > u.count) => {
                        union.bindings.insert(*k, *b);
                    }
                    Some(_) => {}
                    None => {
                        union.bindings.insert(*k, *b);
                    }
                }
            }
        }
        if !conflict.is_empty() {
            writeln!(tsv, "{head}\t{}\t{}\tskip\tskip\t0\tlayout conflict: {conflict}", rmw.len(), ours.len())?;
            continue;
        }
        let push = rr.push_bytes.max(or.push_bytes).max(pr.push_bytes).min(gpu.ctx.caps().limits.max_push_constants_size);
        let stages = vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT;
        let layout = match gpu.layout(&union, &facts, stages, push) {
            Ok(l) => l,
            Err(e) => {
                writeln!(tsv, "{head}\t{}\t{}\tskip\tskip\t0\tlayout: {e}", rmw.len(), ours.len())?;
                continue;
            }
        };
        let colors_vk: Vec<vk::Format> = colors.iter().map(|&f| vk::Format::from_raw(f as i32)).collect();
        let depth_vk = vk::Format::from_raw(depth as i32);
        let make = |gpu: &mut Gpu, what: &str, mesh: &[u32]| -> String {
            if let Err(e) = gpu.note(&format!("create mesh pipeline {what}")) {
                return format!("log: {e}");
            }
            let mb: Vec<u8> = mesh.iter().flat_map(|w| w.to_le_bytes()).collect();
            let pb: Vec<u8> = pmw.iter().flat_map(|w| w.to_le_bytes()).collect();
            let res = (|| -> std::result::Result<(), psvi_vk::VkError> {
                let ms = ShaderModule::new(&gpu.ctx, what, &mb)?;
                let fs = ShaderModule::new(&gpu.ctx, what, &pb)?;
                let st = [ShaderStage::new(vk::ShaderStageFlags::MESH_EXT, &ms), ShaderStage::fragment(&fs)];
                let mut d = GraphicsPipelineDesc::new(what, &st, &colors_vk);
                if depth != 0 {
                    d.depth_format = depth_vk;
                }
                let _p = GraphicsPipeline::with_desc(&gpu.ctx, Arc::clone(&layout), &d)?;
                Ok(())
            })();
            let _ = gpu.note(&format!("created {what}"));
            match res {
                Ok(()) => "ok".into(),
                Err(e) => format!("error: {e}"),
            }
        };
        let control = make(&mut gpu, &format!("{mid:016x}.reference+{pid:016x}"), &rmw);
        let (n0, m0) = gpu.take_validation();
        let rust = make(&mut gpu, &format!("{mid:016x}.rust+{pid:016x}"), &ours);
        let (n1, m1) = gpu.take_validation();
        let det = format!("control validation {n0}: {} || rust validation {n1}: {}", m0.join(" | "), m1.join(" | "));
        let det: String = det.chars().map(|c| if c == '\t' || c == '\n' { ' ' } else { c }).take(900).collect();
        writeln!(tsv, "{head}\t{}\t{}\t{control}\t{rust}\t{n1}\t{det}", rmw.len(), ours.len())?;
        tsv.sync_all()?;
    }
    gpu.note("end")?;
    Ok(())
}
