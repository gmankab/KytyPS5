//! The proof that lets store modules onto a GPU: every module of the shader store goes through
//! the loop-fuel pass (`psvi_pipeline::fuel`), and the pass's output is checked from scratch
//! (`fuel::verify`): every reachable loop carries the cap, no other cycle, no recursion. CPU
//! only (no device). Needs KYTY_SHADER_LIB_DIR at build time and PSVI_SHADER_STORE at run time
//! (skipped with a message otherwise; `PSVI_FUEL_REQUIRE_STORE=1` makes the skip a failure).
//!
//! `PSVI_FUEL_DUMP=<dir>`: writes `<module id>.in.spv` / `.out.spv` of every module with a loop
//! (for spirv-val; see the commit message for the run over the whole store).

use std::path::PathBuf;

use psvi_pipeline::fuel::{self, FuelConfig, FuelError};
use psvi_pipeline::layout::Stage;
use psvi_shader::{RecordKind, Store, files};

fn store_dir() -> Option<PathBuf> {
    let require = std::env::var("PSVI_FUEL_REQUIRE_STORE").as_deref() == Ok("1");
    if !psvi_shader::available() {
        assert!(!require, "psvi-shader built against the stub");
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return None;
    }
    match std::env::var_os("PSVI_SHADER_STORE") {
        Some(p) => Some(PathBuf::from(p)),
        None => {
            assert!(!require, "PSVI_SHADER_STORE unset");
            eprintln!("SKIP: PSVI_SHADER_STORE unset");
            None
        }
    }
}

#[test]
fn every_store_module_is_bounded_after_the_pass() {
    let Some(dir) = store_dir() else { return };
    psvi_shader::init(false, true).unwrap();
    let store = Store::open(&files::locate_store(&dir).expect("no .shaders")).unwrap();
    let si = store.info().unwrap();
    let cap = fuel::DEFAULT_CAP;
    let dump = std::env::var_os("PSVI_FUEL_DUMP").map(PathBuf::from);
    if let Some(d) = &dump {
        std::fs::create_dir_all(d).unwrap();
    }
    let (mut modules, mut with_loops, mut loops, mut fueled, mut unreachable, mut in_header) =
        (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
    let (mut functions_max, mut loops_max, mut grown) = (0u32, 0u32, 0u64);
    let (mut bound_max, mut bound_id) = (0u64, 0u64);
    let mut bound_stage = [0u64; 16];
    let mut applied_refused = 0u32;
    let mut nested = 0u32;
    let mut by_stage = [[0u32; 2]; 16];
    let mut refused: Vec<(u64, FuelError)> = Vec::new();
    let mut unverified: Vec<(u64, FuelError)> = Vec::new();
    for i in 0..si.record_count {
        let r = store.record(i).unwrap();
        if r.kind != RecordKind::Module {
            continue;
        }
        let m = store.load_module(i).unwrap();
        let info = m.info().unwrap();
        let w = m.spirv();
        modules += 1;
        let group = Stage::from_raw(info.stage).map_or(0, Stage::binding_group);
        let cfg = FuelConfig {
            cap,
            report_binding: Some(fuel::REPORT_BINDING_BASE + group),
        };
        let st = &mut by_stage[(info.stage as usize).min(15)];
        st[0] += 1;
        // What ShaderModule::new does with the module agrees with the pass.
        let applied = fuel::apply(w);
        if applied.is_err() {
            applied_refused += 1;
        }
        match fuel::instrument(w, &cfg) {
            Err(e) => {
                assert!(
                    applied.is_err(),
                    "module {:016x} refused by the pass, accepted by apply",
                    r.module_id
                );
                refused.push((r.module_id, e));
            }
            Ok((out, s)) => {
                let (aw, a) =
                    applied.unwrap_or_else(|e| panic!("module {:016x}: apply: {e}", r.module_id));
                assert_eq!(a.fueled, s.fueled);
                assert_eq!(fuel::verify(&aw, cap).map(|v| v.fueled), Ok(s.fueled));
                let b = fuel::iteration_bound(&out, cap).unwrap();
                if b > bound_max {
                    (bound_max, bound_id) = (b, r.module_id);
                }
                let bs = &mut bound_stage[(info.stage as usize).min(15)];
                *bs = (*bs).max(b);
                assert_eq!(
                    fuel::has_loops(w),
                    s.loops != 0,
                    "module {:016x}",
                    r.module_id
                );
                if s.loops == 0 {
                    assert_eq!(out, w, "a module without loops is untouched");
                } else {
                    with_loops += 1;
                    st[1] += 1;
                    if let Some(d) = &dump {
                        let b =
                            |x: &[u32]| x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
                        std::fs::write(d.join(format!("{:016x}.in.spv", r.module_id)), b(w))
                            .unwrap();
                        std::fs::write(d.join(format!("{:016x}.out.spv", r.module_id)), b(&out))
                            .unwrap();
                    }
                }
                loops += s.loops;
                unreachable += s.unreachable;
                functions_max = functions_max.max(s.functions);
                loops_max = loops_max.max(s.loops);
                grown += (out.len() - w.len()) as u64;
                // The proof: the output parsed from scratch.
                match fuel::verify(&out, cap) {
                    Ok(v) => {
                        assert_eq!(
                            (v.loops, v.fueled, v.unreachable),
                            (s.loops, s.fueled, s.unreachable)
                        );
                        assert_eq!(
                            v.fueled + v.unreachable,
                            v.loops,
                            "module {:016x}",
                            r.module_id
                        );
                        fueled += v.fueled;
                        in_header += v.exit_in_header;
                        nested += v.nested_exit;
                    }
                    Err(e) => unverified.push((r.module_id, e)),
                }
                // The input of a module with a reachable loop does not pass the proof.
                if s.fueled != 0 {
                    assert!(
                        fuel::verify(w, u32::MAX).is_err(),
                        "module {:016x}",
                        r.module_id
                    );
                }
            }
        }
    }
    eprintln!(
        "fuel proof over {}: {modules} modules, {with_loops} with loops, {loops} loops: {fueled} carry the cap {cap} ({in_header} test in the header, {nested} exit inside selections), {unreachable} unreachable; most loops in a module {loops_max}, most functions {functions_max}; {grown} words added; refused by the pass {}, failed the proof {}",
        dir.display(),
        refused.len(),
        unverified.len()
    );
    eprintln!(
        "  most loop iterations one invocation can make: {bound_max} (module {bound_id:016x}); refused by ShaderModule::new's path {applied_refused}"
    );
    for (s, n) in by_stage.iter().enumerate().filter(|(_, n)| n[0] != 0) {
        eprintln!(
            "  stage {s}: {} modules, {} with loops, at most {} loop iterations per invocation",
            n[0], n[1], bound_stage[s]
        );
    }
    for (id, e) in refused.iter().take(40) {
        eprintln!("  refused {id:016x}: {e}");
    }
    for (id, e) in unverified.iter().take(40) {
        eprintln!("  NOT PROVEN {id:016x}: {e}");
    }
    assert!(modules > 0);
    // A module the pass refuses never reaches a driver (ShaderModule::new fails); a module the
    // pass accepted and the proof rejects would be a hole.
    assert!(
        unverified.is_empty(),
        "{} modules passed the pass and failed the proof",
        unverified.len()
    );
    // Refused modules are in no count (the pass fails before it counts).
    assert_eq!(fueled + unreachable, loops);
    assert_eq!(applied_refused as usize, refused.len());
}
