//! The contract output of a reference capture's first frame does not depend on the thread count
//! or on the post-pass variant: 1 thread and 6 threads give identical segment bytes and per-op
//! results (output index, checks, derive errors, GPU loads), and the serial post-pass of earlier
//! versions gives the same as the restructured one (the harness `--scale` passes compare all
//! three). Gated like `oracle_parity` (PSVI_CAPTURE, PSVI_ORACLE, PSVI_SHADER_STORE); runs the
//! walker `PSVI_WALK` names (default C).

use psvi_resolve::oracle::Oracle;
use psvi_resolve::programs::Programs;
use psvi_resolve::run::{RunConfig, run};
use std::path::PathBuf;

#[test]
fn one_and_six_threads_give_identical_output() {
    if !psvi_shader::available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return;
    }
    let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(c), Some(o), Some(s)) = (
        get("PSVI_CAPTURE"),
        get("PSVI_ORACLE"),
        get("PSVI_SHADER_STORE"),
    ) else {
        eprintln!("SKIP: PSVI_CAPTURE / PSVI_ORACLE / PSVI_SHADER_STORE unset");
        return;
    };
    let _ = psvi_shader::init(false, true);
    let cap = psvi_capture::Capture::open(&c).unwrap();
    let oracle = Oracle::open(&o).unwrap();
    let programs = Programs::open(&s).unwrap();
    let cfg = RunConfig {
        max_frames: Some(1),
        examples_per_class: 1,
        late_memory: false,
        timing_frame: Some(0),
        scale_threads: vec![1, 6],
        timing_repeats: 2,
        ..Default::default()
    };
    let rep = run(&cap, Some(&oracle), &programs, &cfg).unwrap();
    assert_eq!(
        rep.scale_identical,
        Some(true),
        "output differs between thread counts or post-pass variants"
    );
}
