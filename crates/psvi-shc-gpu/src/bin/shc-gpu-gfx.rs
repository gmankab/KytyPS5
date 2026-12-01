//! `shc-gpu-gfx --store S --oracle O [--oracle O2 ...] --ovr DIR --modules LIST --out TSV --log LOG [--no-validation] [--list]`
//! `shc-gpu-gfx --draw --store S --ovr DIR --modules LIST --out TSV --log LOG [--no-validation]`
//!
//! Pipeline creation only (nothing is drawn) for READY vertex / pixel modules of an override set:
//! per module the first oracle op (over the given oracles, in order) whose slots use it; the
//! reference graphics pipeline of that op (every present slot's stored module, the op's colour and
//! depth formats and topology) is created as the control, then the same pipeline with the module
//! replaced by `DIR/<id>.spv`. The layout is the union of every stage's bindings and the Rust
//! module's (creation only). Run under the GPU lock.
//!
//! `--draw` (shc-gpu-pixel-diff; no oracle): for every pixel module of LIST with an override, the
//! stored reference module and `DIR/<id>.spv` are each drawn twice (a full-screen triangle into
//! 64x64 RGBA32F targets, one per colour output location) behind a synthetic vertex shader that
//! drives the module's located inputs with gradients ([`psvi_shc_gpu::gfx`], compiled with glslc:
//! `GLSLC`, else `glslc` from the Vulkan SDK or the PATH), on the deterministic buffer inputs of the
//! compute differential; the images are compared byte for byte (`equal` with the covered pixel
//! count, `nothing-drawn`, `different` with the first pixel, `nondeterministic-*`), and one more
//! draw of each is timed coarsely (wall time including the readbacks; no GPU timestamps).
//! Buffer-only modules: images and samplers are refused as in the compute differential.

use std::collections::HashMap;
use std::io::Write as _;
use std::path::Path;
use std::sync::Arc;

use psvi_shc_gpu::reflect::{Reflection, reflect};
use psvi_shc_gpu::run::{Gpu, RefFacts};
use psvi_shc_gpu::{Error, Result};
use psvi_vk::{GraphicsPipeline, GraphicsPipelineDesc, ShaderModule, ShaderStage, vk};

const VERTEX: u32 = 0;
const FRAGMENT: u32 = 4;
const TASK_EXT: u32 = 5364;
const MESH_EXT: u32 = 5365;

fn stage_flag(model: u32) -> Option<vk::ShaderStageFlags> {
    match model {
        VERTEX => Some(vk::ShaderStageFlags::VERTEX),
        FRAGMENT => Some(vk::ShaderStageFlags::FRAGMENT),
        TASK_EXT => Some(vk::ShaderStageFlags::TASK_EXT),
        MESH_EXT => Some(vk::ShaderStageFlags::MESH_EXT),
        _ => None,
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let oracles: Vec<String> =
        a.iter().enumerate().filter(|(_, x)| *x == "--oracle").filter_map(|(i, _)| a.get(i + 1).cloned()).collect();
    let (Some(store), Some(ovr), Some(mods), Some(out), Some(log)) =
        (arg("--store"), arg("--ovr"), arg("--modules"), arg("--out"), arg("--log"))
    else {
        eprintln!("usage: shc-gpu-gfx --store S --oracle O [--oracle O2] --ovr DIR --modules LIST --out TSV --log LOG");
        std::process::exit(2);
    };
    let validation = !a.iter().any(|x| x == "--no-validation");
    let list_only = a.iter().any(|x| x == "--list");
    if a.iter().any(|x| x == "--draw") {
        match draw::run(&store, &ovr, &mods, &out, &log, validation) {
            Ok(()) => return,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(if matches!(e, Error::Hang(_)) { 3 } else { 1 });
            }
        }
    }
    if let Err(e) = run(&store, &oracles, &ovr, &mods, &out, &log, validation, list_only) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// One candidate: the module, the oracle it was found in, the op and the op's pipeline facts.
struct Cand {
    id: u64,
    oracle: usize,
    op: u64,
    slots: Vec<u64>,
    colors: Vec<u32>,
    depth: u32,
    /// The oracle's topology word (reported; pipelines use a triangle list).
    topology: u32,
}

fn read_words(p: &Path) -> Result<Vec<u32>> {
    let b = std::fs::read(p)?;
    if b.len() % 4 != 0 || b.len() < 20 {
        return Err(Error::Input(format!("{}: not SPIR-V", p.display())));
    }
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run(
    store: &str,
    oracles: &[String],
    ovr: &str,
    mods: &str,
    out: &str,
    log: &str,
    validation: bool,
    list_only: bool,
) -> Result<()> {
    psvi_shader::init(true, true).ok();
    let st = psvi_shader::Store::open(Path::new(store)).map_err(|e| Error::Input(format!("store: {e}")))?;
    let want: Vec<u64> = std::fs::read_to_string(mods)?
        .lines()
        .filter_map(|l| u64::from_str_radix(l.split_whitespace().next().unwrap_or(""), 16).ok())
        .collect();
    let mut cands: Vec<Cand> = Vec::new();
    let mut missing: Vec<u64> = want.clone();
    for (oi, o) in oracles.iter().enumerate() {
        if missing.is_empty() {
            break;
        }
        let od = psvi_oracle::OracleDump::open(o).map_err(|e| Error::Input(format!("oracle {o}: {e:?}")))?;
        for op in &od.ops {
            let slots: Vec<u64> = op.slots.iter().filter(|s| s.present()).map(|s| s.module_id).collect();
            let hit: Vec<u64> = missing.iter().copied().filter(|m| slots.contains(m)).collect();
            for m in hit {
                missing.retain(|x| *x != m);
                let colors: Vec<u32> = (0..op.color_count.min(8) as usize).map(|i| op.colors[i].vk_format).collect();
                cands.push(Cand {
                    id: m,
                    oracle: oi,
                    op: op.ordinal,
                    slots: slots.clone(),
                    colors,
                    depth: op.depth.vk_format,
                    topology: op.topology,
                });
            }
        }
    }
    let mut tsv = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
    writeln!(
        tsv,
        "module_id\tstage\toracle\top\tother_stages\tcolors\tdepth\tref_words\trust_words\tcontrol\trust\tvalidation_errors\tdetail"
    )?;
    for m in &missing {
        writeln!(tsv, "{m:016x}\t-\t-\t-\t-\t-\t-\t0\t0\tskip\tskip\t0\tno op of the given oracles uses it")?;
    }
    if list_only {
        for c in &cands {
            println!("{:016x}\toracle {}\top {}\t{:x?}\t{:?}\t{}\ttopology {}", c.id, c.oracle, c.op, c.slots, c.colors, c.depth, c.topology);
        }
        return Ok(());
    }
    let mut gpu = Gpu::new(validation, Path::new(log))?;
    let mut model_cache: HashMap<u64, u32> = HashMap::new();
    for c in cands {
        gpu.take_validation();
        let others: Vec<String> = c.slots.iter().filter(|&&s| s != c.id).map(|s| format!("{s:016x}")).collect();
        let mut head = format!(
            "{:016x}\t?\t{}\t{}\t{}\t{:?}\t{}",
            c.id,
            c.oracle,
            c.op,
            others.join(","),
            c.colors,
            c.depth
        );
        let ours = match read_words(&Path::new(ovr).join(format!("{:016x}.spv", c.id))) {
            Ok(w) => w,
            Err(e) => {
                writeln!(tsv, "{head}\t0\t0\tskip\tskip\t0\t{e}")?;
                continue;
            }
        };
        // reference modules of every present slot
        let mut refs: Vec<(u64, Vec<u32>, Vec<u32>)> = Vec::new(); // (id, words, descriptor counts)
        let mut err = String::new();
        for &s in &c.slots {
            match st.find_module(s).and_then(|ix| st.load_module(ix)) {
                Ok(m) => {
                    let counts = m.info().map(|i| i.descriptor_counts.to_vec()).unwrap_or_default();
                    refs.push((s, m.spirv().to_vec(), counts));
                }
                Err(e) => err = format!("stored module {s:016x}: {e}"),
            }
        }
        if !err.is_empty() {
            writeln!(tsv, "{head}\t0\t{}\tskip\tskip\t0\t{err}", ours.len())?;
            continue;
        }
        let ref_words = refs.iter().find(|r| r.0 == c.id).map_or(0, |r| r.1.len());
        let mut facts = RefFacts::default();
        for r in &refs {
            if facts.descriptor_counts.len() < r.2.len() {
                facts.descriptor_counts.resize(r.2.len(), 0);
            }
            for (d, s) in facts.descriptor_counts.iter_mut().zip(r.2.iter()) {
                *d = (*d).max(*s);
            }
        }
        let refl: Vec<Reflection> = refs.iter().map(|r| reflect(&r.1)).collect();
        let our_refl = reflect(&ours);
        for (r, x) in refs.iter().zip(refl.iter()) {
            model_cache.insert(r.0, x.exec_model);
        }
        let my_model = model_cache.get(&c.id).copied().unwrap_or(u32::MAX);
        let stage_name = match my_model {
            VERTEX => "vertex",
            FRAGMENT => "pixel",
            MESH_EXT => "mesh",
            _ => "other",
        };
        head = head.replacen("\t?\t", &format!("\t{stage_name}\t"), 1);
        if our_refl.exec_model != my_model {
            writeln!(
                tsv,
                "{head}\t{ref_words}\t{}\tskip\tskip\t0\texecution model {} vs reference {my_model}",
                ours.len(),
                our_refl.exec_model
            )?;
            continue;
        }
        let mut union = Reflection::default();
        let mut conflict = String::new();
        let mut stages = vk::ShaderStageFlags::empty();
        for x in refl.iter().chain(std::iter::once(&our_refl)) {
            if let Some(f) = stage_flag(x.exec_model) {
                stages |= f;
            } else {
                conflict = format!("unsupported execution model {}", x.exec_model);
            }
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
            union.push_bytes = union.push_bytes.max(x.push_bytes);
        }
        if !conflict.is_empty() {
            writeln!(tsv, "{head}\t{ref_words}\t{}\tskip\tskip\t0\tlayout conflict: {conflict}", ours.len())?;
            continue;
        }
        let push = union.push_bytes.min(gpu.ctx.caps().limits.max_push_constants_size);
        let layout = match gpu.layout(&union, &facts, stages, push) {
            Ok(l) => l,
            Err(e) => {
                writeln!(tsv, "{head}\t{ref_words}\t{}\tskip\tskip\t0\tlayout: {e}", ours.len())?;
                continue;
            }
        };
        let colors_vk: Vec<vk::Format> = c.colors.iter().map(|&f| vk::Format::from_raw(f as i32)).collect();
        let depth_vk = vk::Format::from_raw(c.depth as i32);
        let make = |gpu: &mut Gpu, what: &str, swap: Option<&[u32]>| -> String {
            if let Err(e) = gpu.note(&format!("create graphics pipeline {what}")) {
                return format!("log: {e}");
            }
            let res = (|| -> std::result::Result<(), psvi_vk::VkError> {
                let mut mods = Vec::new();
                let mut flags = Vec::new();
                for (r, x) in refs.iter().zip(refl.iter()) {
                    let words: &[u32] = match swap {
                        Some(w) if r.0 == c.id => w,
                        _ => &r.1,
                    };
                    let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    mods.push(ShaderModule::new(&gpu.ctx, what, &b)?);
                    flags.push(stage_flag(x.exec_model).unwrap_or(vk::ShaderStageFlags::VERTEX));
                }
                let st: Vec<ShaderStage<'_>> = mods.iter().zip(flags.iter()).map(|(m, f)| ShaderStage::new(*f, m)).collect();
                let mut d = GraphicsPipelineDesc::new(what, &st, &colors_vk);
                if c.depth != 0 && c.depth != u32::MAX {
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
        let control = make(&mut gpu, &format!("{:016x}.reference op {}", c.id, c.op), None);
        let (n0, m0) = gpu.take_validation();
        let rust = make(&mut gpu, &format!("{:016x}.rust op {}", c.id, c.op), Some(&ours));
        let (n1, m1) = gpu.take_validation();
        let det = format!("control validation {n0}: {} || rust validation {n1}: {}", m0.join(" | "), m1.join(" | "));
        let det: String = det.chars().map(|ch| if ch == '\t' || ch == '\n' { ' ' } else { ch }).take(900).collect();
        writeln!(tsv, "{head}\t{ref_words}\t{}\t{control}\t{rust}\t{n1}\t{det}", ours.len())?;
        tsv.sync_all()?;
    }
    gpu.note("end")?;
    Ok(())
}

/// `--draw`: the pixel-module differential draws.
mod draw {
    use std::io::Write as _;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;

    use psvi_shc_gpu::gfx;
    use psvi_shc_gpu::reflect::{Reflection, reflect};
    use psvi_shc_gpu::run::{Gpu, facts_of};
    use psvi_shc_gpu::{Error, Result};
    use psvi_vk::{GraphicsPipeline, GraphicsPipelineDesc, Layout, OffscreenTarget, ShaderModule, ShaderStage, vk};

    use super::{FRAGMENT, read_words};

    fn glslc() -> PathBuf {
        if let Some(p) = std::env::var_os("GLSLC") {
            return p.into();
        }
        if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
            for bin in ["Bin", "bin"] {
                let p = Path::new(&sdk).join(bin).join(if cfg!(windows) { "glslc.exe" } else { "glslc" });
                if p.is_file() {
                    return p;
                }
            }
        }
        "glslc".into()
    }

    /// The synthetic vertex module for `refl`'s inputs (compiled once per input interface).
    fn vertex_module(refl: &Reflection, dir: &Path) -> std::result::Result<Vec<u8>, String> {
        let src = gfx::vertex_glsl(&refl.inputs)?;
        let h = src.bytes().fold(0xcbf2_9ce4_8422_2325u64, |a, b| (a ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        let spv = dir.join(format!("vs-{h:016x}.spv"));
        if !spv.is_file() {
            let glsl = dir.join(format!("vs-{h:016x}.vert"));
            std::fs::write(&glsl, &src).map_err(|e| e.to_string())?;
            let o = std::process::Command::new(glslc())
                .args(["--target-env=vulkan1.3", "-O0", "-o"])
                .arg(&spv)
                .arg(&glsl)
                .output()
                .map_err(|e| format!("glslc: {e}"))?;
            if !o.status.success() {
                return Err(format!("glslc: {}", String::from_utf8_lossy(&o.stderr).trim()));
            }
        }
        std::fs::read(&spv).map_err(|e| e.to_string())
    }

    fn pipeline(
        gpu: &mut Gpu,
        what: &str,
        layout: &Arc<Layout>,
        vs: &[u8],
        ps: &[u32],
        targets: u32,
    ) -> Result<GraphicsPipeline> {
        gpu.note(&format!("create graphics pipeline {what}"))?;
        let ps: Vec<u8> = ps.iter().flat_map(|w| w.to_le_bytes()).collect();
        let v = ShaderModule::new(&gpu.ctx, what, vs)?;
        let f = ShaderModule::new(&gpu.ctx, what, &ps)?;
        let st = [
            ShaderStage::new(vk::ShaderStageFlags::VERTEX, &v),
            ShaderStage::new(vk::ShaderStageFlags::FRAGMENT, &f),
        ];
        let formats = vec![vk::Format::R32G32B32A32_SFLOAT; targets as usize];
        let desc = GraphicsPipelineDesc::new(what, &st, &formats);
        let p = GraphicsPipeline::with_desc(&gpu.ctx, Arc::clone(layout), &desc)?;
        gpu.note(&format!("created {what}"))?;
        Ok(p)
    }

    pub fn run(store: &str, ovr: &str, mods: &str, out: &str, log: &str, validation: bool) -> Result<()> {
        psvi_shader::init(true, true).ok();
        let st = psvi_shader::Store::open(Path::new(store)).map_err(|e| Error::Input(format!("store: {e}")))?;
        let want: Vec<u64> = std::fs::read_to_string(mods)?
            .lines()
            .filter_map(|l| u64::from_str_radix(l.split_whitespace().next().unwrap_or(""), 16).ok())
            .collect();
        let work = Path::new(out).with_extension("vs");
        std::fs::create_dir_all(&work)?;
        let mut tsv = std::fs::OpenOptions::new().create(true).append(true).open(out)?;
        writeln!(tsv, "module_id\ttargets\tinputs\tresult\tdetail\tref_ms\trust_ms\tvalidation_errors")?;
        let mut gpu = Gpu::new(validation, Path::new(log))?;
        for id in want {
            gpu.take_validation();
            let line = match one(&mut gpu, &st, id, ovr, &work) {
                Ok(l) => l,
                Err(Error::Hang(h)) => {
                    writeln!(tsv, "{id:016x}\t-\t-\thang\t{h}\t-\t-\t-")?;
                    tsv.sync_all()?;
                    return Err(Error::Hang(h));
                }
                Err(e) => format!("-\t-\tskip\t{e}\t-\t-"),
            };
            let (n, m) = gpu.take_validation();
            let m: String =
                m.join(" | ").chars().map(|c| if c == '\t' || c == '\n' { ' ' } else { c }).take(600).collect();
            writeln!(tsv, "{id:016x}\t{line}\t{n}{}", if m.is_empty() { String::new() } else { format!(" {m}") })?;
            tsv.sync_all()?;
        }
        gpu.note("end")?;
        Ok(())
    }

    /// One module: `targets \t inputs \t result \t detail \t ref_ms \t rust_ms`.
    fn one(gpu: &mut Gpu, st: &psvi_shader::Store, id: u64, ovr: &str, work: &Path) -> Result<String> {
        let ours = read_words(&Path::new(ovr).join(format!("{id:016x}.spv")))?;
        let m = st
            .find_module(id)
            .and_then(|ix| st.load_module(ix))
            .map_err(|e| Error::Input(format!("stored module: {e}")))?;
        let reference = m.spirv().to_vec();
        let facts = facts_of(&m)?;
        let (rr, or) = (reflect(&reference), reflect(&ours));
        if rr.exec_model != FRAGMENT || or.exec_model != FRAGMENT {
            return Err(Error::Refused(format!("not a pixel module (models {} / {})", rr.exec_model, or.exec_model)));
        }
        if let Some(why) = gfx::interface_mismatch(&rr, &or) {
            return Err(Error::Refused(why));
        }
        let targets = gfx::target_count(&rr).map_err(Error::Refused)?;
        let vs = vertex_module(&rr, work).map_err(Error::Refused)?;
        let mut s = gpu.setup_for(&rr, &or, &facts, id, [0; 3], vk::ShaderStageFlags::FRAGMENT)?;
        let rp = pipeline(gpu, &format!("{id:016x}.reference"), &s.layout, &vs, &reference, targets)?;
        let op = pipeline(gpu, &format!("{id:016x}.rust"), &s.layout, &vs, &ours, targets)?;
        let (w, h) = gfx::EXTENT;
        let extent = vk::Extent2D { width: w, height: h };
        let tg: Vec<OffscreenTarget> = (0..targets)
            .map(|i| {
                OffscreenTarget::new(&gpu.ctx, &format!("pixel-diff.t{i}"), vk::Format::R32G32B32A32_SFLOAT, extent)
            })
            .collect::<std::result::Result<_, _>>()?;
        let outcome = gpu.differential_draw(id, &rp, &op, &mut s, &tg)?;
        // One more draw of each, timed: wall time of recording, submit, completion and the
        // readback of every target (a coarse figure; no GPU timestamps).
        let time = |gpu: &mut Gpu, what: &str, p: &GraphicsPipeline, s: &mut psvi_shc_gpu::run::Setup| -> Result<f64> {
            let t = Instant::now();
            gpu.draw(what, p, s, &tg)?;
            Ok(t.elapsed().as_secs_f64() * 1e3)
        };
        let rms = time(gpu, &format!("{id:016x} reference timed"), &rp, &mut s)?;
        let oms = time(gpu, &format!("{id:016x} rust timed"), &op, &mut s)?;
        Ok(format!("{targets}\t{}\t{outcome}\t{rms:.2}\t{oms:.2}", rr.inputs.len()))
    }
}
