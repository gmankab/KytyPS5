//! `shc-override --recipes <file> --store <file> --modules <file|all> --out <dir> [--layout v0|v1] [--strict] [--bindable-only] [--source own|plan] [--ray-query-walks]`
//!
//! `--source plan` (SHC7) compiles with the reference plan's resources (`ResourceSource::ReferencePlan`);
//! the flattened SRT is then the reference's by construction. `ready_ids_<stage>.txt` lists the
//! written modules per stage.
//!
//! By default a module is written only when it is READY (the meter's column): a compute module,
//! spirv-val clean, bindable, with the stored module's resource lists, no gaps (nothing the
//! compiler knows it computes differently from the reference), the stored module's shader-data
//! layout, and a flattened SRT whose words equal the stored plan's walk (synthetic memory, CPU).
//! `--bindable-only` restores the older, weaker gate (spirv-val + bindable).
//! `--ray-query-walks` compiles with `TranslateOptions::ray_query_walks` (flat direct BVH walks
//! as inline ray queries; off by default, shc-rt-ray-query-step3).
//!
//! For each requested module (module ids as 16 hex digits, or program hashes meaning every module
//! of that program, first whitespace-separated column of each line; `all` = every recipe
//! variant), compiles exactly the recipe's inputs with psvi-shc and writes `<module id>.spv` only
//! when (a) `spirv-val --target-env vulkan1.3` passes and (b) the module is BINDABLE by the
//! existing backend in place of the stored module (`psvi_shc_review::bindable`; with `--strict`:
//! its interface equals the stored module's). Beside each written module, `<module id>.iface.txt`
//! lists every interface difference to the stored module (shorter arrays, omitted built-ins, ...)
//! for the harness owner to accept or not. Every decision goes to `<out>/report.tsv` (with the
//! number of stored modules of the program whose compiled SPIR-V is byte-identical to this one:
//! the modules one variant can replace); a summary goes to stdout. Nothing here runs a module.

use psvi_shc::ShaderCompiler;
use psvi_shc::ir::LayoutVersion;
use psvi_shc_review::{
    Interface, OwnedRecipe, all_guarded, bindable, diff, interface, layout_diff, our_lists, reference_lists, reference_prefix,
    resource_diff, srt_parity, synthetic_word,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    if [arg("--recipes"), arg("--store"), arg("--modules"), arg("--out")].iter().any(Option::is_none) {
        eprintln!("usage: shc-override --recipes <file> --store <file> --modules <file|all> --out <dir> [--layout v0|v1] [--strict] [--bindable-only] [--source own|plan] [--ray-query-walks]");
        std::process::exit(2);
    }
    let strict = a.iter().any(|x| x == "--strict");
    let bindable_only = a.iter().any(|x| x == "--bindable-only");
    let plan_source = match arg("--source").as_deref() {
        None | Some("own") => false,
        Some("plan") => true,
        Some(o) => panic!("--source {o}: own or plan"),
    };
    let load = |addr: u64| Some(synthetic_word(addr));
    psvi_shader::WalkerGuard::scoped(all_guarded(), &load, || run(&a, strict, bindable_only, plan_source)).expect("walker guard");
}

#[allow(clippy::too_many_lines)]
fn run(a: &[String], strict: bool, bindable_only: bool, plan_source: bool) {
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let (Some(recipes), Some(store), Some(modules), Some(out)) =
        (arg("--recipes"), arg("--store"), arg("--modules"), arg("--out"))
    else {
        return;
    };
    let mut scratch = psvi_shader::WalkScratch::new().expect("walk scratch");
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
    let mut comp = ShaderCompiler::with_layout(layout);
    comp.options.ray_query_walks = a.iter().any(|x| x == "--ray-query-walks");
    let tmp = out.join(".tmp.spv");
    let mut report = String::from("stage\tprogram_hash\tmodule_id\tmodules_of_program\tresult\treason\n");
    let mut waves = String::from("module_id\twave_size\n");
    let mut summary: BTreeMap<(String, String), u64> = BTreeMap::new();
    let mut per_prog: HashMap<(u32, u64), u32> = HashMap::new();
    for i in 0..info.variant_count {
        if let Ok(r) = rec.get(i) {
            *per_prog.entry((r.key.stage, r.key.hash)).or_default() += 1;
        }
    }
    let mut done = HashSet::new();
    let mut same_spirv: HashMap<(u32, u64, u64), u32> = HashMap::new();
    let mut written: Vec<(u32, u64, u64, u64)> = Vec::new();
    let mut ready_ids: BTreeMap<&'static str, Vec<u64>> = BTreeMap::new();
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
        let owned = OwnedRecipe::from_recipe(&r);
        let blob = if plan_source { owned.stored_plan(&st) } else { None };
        let input = match &blob {
            Some(b) => owned.input_with(psvi_shc::ResourceSource::ReferencePlan(b.bytes())),
            None => owned.input(),
        };
        let compiled = if plan_source && blob.is_none() {
            Err("no stored plan".to_string())
        } else {
            comp.compile(&input).map(|(_, m)| m).map_err(|e| e.to_string())
        };
        if let Ok(m) = &compiled {
            *same_spirv.entry((r.key.stage, r.key.hash, xxh(&m.spirv))).or_default() += 1;
        }
        let (result, reason) = match compiled {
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
                        Ok(refm) => {
                            let (ours, theirs) = (interface(&m.spirv), interface(refm.spirv()));
                            let gate = if strict { diff(&ours, &theirs) } else { bindable(&ours, &theirs) };
                            let ready = if gate.is_some() || bindable_only {
                                Ok(())
                            } else {
                                readiness(&owned, &input, &st, &comp, &refm, &m, &mut scratch, plan_source)
                            };
                            match gate {
                                Some(d) => ("fail", format!("{}: {d}", if strict { "interface" } else { "not bindable" })),
                                None if ready.is_err() => ("fail", format!("not ready: {}", ready.err().unwrap_or_default())),
                                None => {
                                    fs::write(out.join(format!("{:016x}.spv", r.module_id)), &bytes).unwrap();
                                    // the guest wave size: pipelines must require it as the subgroup size (F3/F4)
                                    let wave = owned.input().wave_size;
                                    fs::write(out.join(format!("{:016x}.iface.txt", r.module_id)), format!("wave_size: {wave}\n{}", sidecar(&ours, &theirs))).unwrap();
                                    let _ = writeln!(waves, "{:016x}\t{wave}", r.module_id);
                                    written.push((r.key.stage, r.key.hash, xxh(&m.spirv), r.module_id));
                                    ready_ids.entry(psvi_shc_review::stage_class(r.key.stage)).or_default().push(r.module_id);
                                    ("written", String::new())
                                }
                            }
                        }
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
    fs::write(out.join("waves.tsv"), waves).unwrap();
    let mut rep = String::from("module_id\tstored_modules_with_identical_spirv\n");
    for (stage, hash, h, id) in &written {
        let _ = writeln!(rep, "{id:016x}\t{}", same_spirv.get(&(*stage, *hash, *h)).copied().unwrap_or(1));
    }
    fs::write(out.join("replaces.tsv"), rep).unwrap();
    for (stage, ids) in &ready_ids {
        let list: String = ids.iter().map(|id| format!("{id:016x}\n")).collect();
        fs::write(out.join(format!("ready_ids_{stage}.txt")), list).unwrap();
    }
    for ((s, c), n) in summary {
        println!("{n:7}  {s:12}  {c}");
    }
}

fn xxh(words: &[u32]) -> u64 {
    // FNV-1a over the words (identity of compiled modules within one run)
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in words {
        for b in w.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Every interface difference to the stored module, one per line (empty: equal).
fn sidecar(ours: &Interface, theirs: &Interface) -> String {
    let mut s = String::new();
    for (k, v) in &theirs.descriptors {
        match ours.descriptors.get(k) {
            None => {
                let _ = writeln!(s, "binding set {} binding {}: not declared (reference: {v})", k.0, k.1);
            }
            Some(o) if o != v => {
                let _ = writeln!(s, "binding set {} binding {}: {o} (reference: {v})", k.0, k.1);
            }
            _ => {}
        }
    }
    if ours.push != theirs.push {
        let _ = writeln!(s, "push block: {:?} (reference: {:?})", ours.push, theirs.push);
    }
    for (k, v) in &theirs.io {
        match ours.io.get(k) {
            None => {
                let _ = writeln!(s, "{k}: not declared (reference: {v})");
            }
            Some(o) if o != v => {
                let _ = writeln!(s, "{k}: {o} (reference: {v})");
            }
            _ => {}
        }
    }
    for (k, v) in &ours.io {
        if !theirs.io.contains_key(k) {
            let _ = writeln!(s, "{k}: {v} (not in the reference)");
        }
    }
    s
}

/// Why a bindable module is not READY to replace the stored one (see the module docs).
#[allow(clippy::too_many_arguments)]
fn readiness(
    r: &OwnedRecipe,
    input: &psvi_shc::TranslateInput<'_>,
    st: &psvi_shader::Store,
    comp: &ShaderCompiler,
    refm: &psvi_shader::Module,
    m: &psvi_shc::spirv::EmittedModule,
    scratch: &mut psvi_shader::WalkScratch,
    plan_source: bool,
) -> Result<(), String> {
    if r.stage == 4 {
        return Err("mesh modules are not written (mesh LDS gap; GPU rule)".into());
    }
    if r.stage == 2 || r.stage == 1 {
        let (a, b) = (psvi_shc_review::interface(&m.spirv), psvi_shc_review::interface(refm.spirv()));
        if let Some(d) = psvi_shc_review::pixel_io_diff(&a, &b) {
            return Err(d);
        }
    }
    if !m.gaps.is_empty() {
        return Err(format!("gaps: {}", m.gaps.join("; ")));
    }
    let prog = comp.compile(input).map_err(|e| e.to_string())?.0;
    let theirs = reference_prefix(&reference_lists(refm), &r.specialization);
    if let Some(d) = resource_diff(&our_lists(prog.ir()), &theirs) {
        return Err(format!("resource lists: {d}"));
    }
    let ri = refm.info().map_err(|e| e.to_string())?;
    if let Some(d) = layout_diff(m, &ri) {
        return Err(format!("shader-data layout: {d}"));
    }
    if plan_source {
        // every scalar read has the reference's slot (psvi_shc_ir::refplan::apply_srt)
        return Ok(());
    }
    let plan = st.find_program(&r.key).and_then(|ix| st.load_plan(ix)).map_err(|e| e.to_string())?;
    srt_parity(&plan, prog.ir(), scratch).map_err(|e| format!("flattened SRT: {e}"))
}
