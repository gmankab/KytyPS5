//! Parity on the first ops of a real frame. Needs the library (KYTY_SHADER_LIB_DIR at build time)
//! and PSVI_CAPTURE, PSVI_ORACLE, PSVI_SHADER_STORE at run time; skips otherwise.

use psvi_resolve::oracle::Oracle;
use psvi_resolve::programs::Programs;
use psvi_resolve::run::{RunConfig, run_frame};
use std::path::PathBuf;

#[test]
fn first_ops_match_the_oracle() {
    if !psvi_shader::available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return;
    }
    let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(c), Some(o), Some(s)) = (get("PSVI_CAPTURE"), get("PSVI_ORACLE"), get("PSVI_SHADER_STORE")) else {
        eprintln!("SKIP: PSVI_CAPTURE / PSVI_ORACLE / PSVI_SHADER_STORE unset");
        return;
    };
    let _ = psvi_shader::init(false, true);
    let cap = psvi_capture::Capture::open(&c).unwrap();
    let oracle = Oracle::open(&o).unwrap();
    let programs = Programs::open(&s).unwrap();
    let cfg = RunConfig {
        frame: 0,
        max_ops: 500,
        timing_threads: Vec::new(),
        timing_repeats: 1,
        census: false,
        unstable: Default::default(),
        examples_per_class: 2,
        late_memory: true,
        late_slack: 0,
        probe_ops: Vec::new(),
        cp_writes: true,
    };
    let (rep, _) = run_frame(&cap, &oracle, &programs, &cfg).unwrap();
    eprintln!("stages {} exact {}", rep.stages_compared, rep.stages_exact);
    assert!(rep.stages_compared > 0);
    assert!(rep.stages_exact * 100 >= rep.stages_compared * 95, "{:?}", rep.classes);
}
