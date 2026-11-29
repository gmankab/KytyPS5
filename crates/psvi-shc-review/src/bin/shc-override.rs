//! `shc-override --recipes <file> --store <file> --modules <file|all> --out <dir> [--layout v0|v1]`
//!
//! For each requested module (module ids as 16 hex digits, or program hashes meaning every module
//! of that program, first whitespace-separated column of each line; `all` = every recipe
//! variant), compiles the recipe's inputs with psvi-shc and writes `<module id>.spv` only when
//! (a) `spirv-val --target-env vulkan1.3` passes and (b) the module interface (descriptor
//! set/binding/kind/array length, push-constant block, stage inputs/outputs) equals the stored
//! reference module's. Every decision goes to `<out>/report.tsv`; a summary goes to stdout.

use psvi_shc::ir::{ComputeMeta, LayoutVersion, Stage};
use psvi_shc::{ShaderCompiler, TranslateInput};
use psvi_shc_review::{diff, interface, le_u32};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let (Some(recipes), Some(store), Some(modules), Some(out)) =
        (arg("--recipes"), arg("--store"), arg("--modules"), arg("--out"))
    else {
        eprintln!("usage: shc-override --recipes <file> --store <file> --modules <file|all> --out <dir> [--layout v0|v1]");
        std::process::exit(2);
    };
    let layout = if arg("--layout").as_deref() == Some("v1") { LayoutVersion::V1 } else { LayoutVersion::V0 };
    let out = PathBuf::from(out);
    fs::create_dir_all(&out).unwrap();
    psvi_shader::init(true, true).ok();
    let rec = psvi_shader::Recipes::open(Path::new(&recipes)).expect("recipes");
    let st = psvi_shader::Store::open(Path::new(&store)).expect("store");
    let info = rec.info().unwrap();
    let want: Option<HashSet<u64>> = if modules == "all" {
        None
    } else {
        Some(
            fs::read_to_string(&modules)
                .unwrap()
                .lines()
                .filter_map(|l| l.split_whitespace().next())
                .filter_map(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok())
                .collect(),
        )
    };
    let comp = ShaderCompiler::with_layout(layout);
    let tmp = out.join(".tmp.spv");
    let mut report = String::from("stage\tprogram_hash\tmodule_id\tmodules_of_program\tresult\treason\n");
    let mut summary: BTreeMap<(String, String), u64> = BTreeMap::new();
    let mut per_prog: HashMap<(u32, u64), u32> = HashMap::new();
    for i in 0..info.variant_count {
        if let Ok(r) = rec.get(i) {
            *per_prog.entry((r.key.stage, r.key.hash)).or_default() += 1;
        }
    }
    let mut done = HashSet::new();
    let mut cache: HashMap<(u32, u64), Result<psvi_shc::spirv::EmittedModule, String>> = HashMap::new();
    for i in 0..info.variant_count {
        let Ok(r) = rec.get(i) else { continue };
        if let Some(w) = &want {
            if !w.contains(&r.module_id) && !w.contains(&r.key.hash) {
                continue;
            }
        }
        if !done.insert(r.module_id) {
            continue;
        }
        let stage_class = match r.key.stage {
            3 => "compute",
            2 => "pixel",
            _ => "vertex+mesh",
        };
        let nmod = per_prog[&(r.key.stage, r.key.hash)];
        let mut compute = ComputeMeta::default();
        if r.key.stage == 3 && r.input_info.len() >= 16 {
            let x = le_u32(r.input_info, 0).unwrap();
            let y = le_u32(r.input_info, 4).unwrap();
            let z = le_u32(r.input_info, 8).unwrap();
            if x > 0 && y > 0 && z > 0 && x * y * z <= 1024 {
                compute.workgroup_size = [x, y, z];
            }
            compute.lds_size_dwords = le_u32(r.input_info, 12).unwrap();
        }
        // What psvi-shc cannot consume: back code, the specialization, the push window.
        let input = TranslateInput {
            stage: Stage::from_raw(r.key.stage).unwrap_or(Stage::Compute),
            code: r.code,
            user_data_base: r.user_data_base,
            user_data_count: r.key.user_data_count,
            wave_size: if r.wave_size == 0 { 64 } else { r.wave_size },
            shader_hash: r.key.hash,
            compute,
            reference: Default::default(),
        };
        // psvi-shc output depends only on the program (not on the specialization): compile once.
        let compiled = cache.entry((r.key.stage, r.key.hash)).or_insert_with(|| comp.compile(&input).map(|(_, m)| m).map_err(|e| e.to_string()));
        let (result, reason) = match compiled.clone() {
            Err(e) => ("fail", format!("not compiled: {}", e.split(" at pc ").next().unwrap_or(""))),
            Ok(m) => {
                let bytes: Vec<u8> = m.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                fs::write(&tmp, &bytes).unwrap();
                let val = Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&tmp).output();
                let val_err = match val {
                    Ok(o) if o.status.success() => None,
                    Ok(o) => Some(
                        String::from_utf8_lossy(&o.stderr)
                            .lines()
                            .next()
                            .unwrap_or("")
                            .chars()
                            .map(|c| if c.is_ascii_digit() { 'N' } else { c })
                            .collect::<String>(),
                    ),
                    Err(e) => Some(format!("spirv-val not runnable: {e}")),
                };
                if let Some(e) = val_err {
                    ("fail", format!("spirv-val: {e}"))
                } else {
                    match st.find_module(r.module_id).and_then(|ix| st.load_module(ix)) {
                        Err(e) => ("fail", format!("stored module not found: {e}")),
                        Ok(refm) => match diff(&interface(&m.spirv), &interface(refm.spirv())) {
                            Some(d) => ("fail", format!("interface: {d}")),
                            None => {
                                fs::write(out.join(format!("{:016x}.spv", r.module_id)), &bytes).unwrap();
                                ("written", String::new())
                            }
                        },
                    }
                }
            }
        };
        let _ = writeln!(
            report,
            "{}\t{:016x}\t{:016x}\t{}\t{}\t{}",
            stage_class, r.key.hash, r.module_id, nmod, result, reason
        );
        let cls = if result == "written" { "written".to_string() } else { reason.chars().take(90).collect::<String>() };
        *summary.entry((stage_class.to_string(), cls)).or_default() += 1;
    }
    let _ = fs::remove_file(&tmp);
    fs::write(out.join("report.tsv"), report).unwrap();
    for ((s, c), n) in summary {
        println!("{n:7}  {s:12}  {c}");
    }
}
