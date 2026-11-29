//! Parity of the scan-driven resolve stage on the first ops of a real capture. Needs the library
//! (KYTY_SHADER_LIB_DIR at build time) and PSVI_CAPTURE, PSVI_ORACLE, PSVI_SHADER_STORE at run
//! time; skips otherwise.

use psvi_resolve::oracle::Oracle;
use psvi_resolve::programs::Programs;
use psvi_resolve::run::{RunConfig, run};
use std::path::PathBuf;

#[test]
fn first_ops_match_the_oracle() {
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
    // Whole first frame: parity ratchet (14460 of 14469 stages on the reference capture), then
    // the batched stage on 1 and 4 threads must give byte-identical output.
    let cfg = RunConfig {
        max_frames: Some(1),
        examples_per_class: 2,
        timing_frame: Some(0),
        scale_threads: vec![1, 4],
        timing_repeats: 1,
        ..Default::default()
    };
    let rep = run(&cap, Some(&oracle), &programs, &cfg).unwrap();
    let (mut compared, mut exact) = (0, 0);
    let (mut draws, mut keys) = (0, 0);
    for f in rep.frames.values() {
        compared += f.stages_compared;
        exact += f.stages_exact;
        draws += f.keys.draws;
        keys += f.keys.exact;
        eprintln!("{:?}", f.classes);
        eprintln!("{:?}", f.keys.fields);
    }
    // Pipeline keys from the resolved draw state (+ resolved module ids) vs the oracle's key
    // hash: 100% of the first frame's draws on both reference captures.
    eprintln!("pipeline keys {keys} of {draws}");
    assert!(draws > 0);
    assert!(
        keys * 1000 >= draws * 995,
        "pipeline keys {keys} of {draws}"
    );
    eprintln!("stages {compared} exact {exact}");
    assert!(compared > 0);
    // 99.93%: the measured level (99.94%) minus one stage of slack per ~1500.
    assert!(exact * 10000 >= compared * 9993, "{exact} of {compared}");
    assert_eq!(
        rep.scale_identical,
        Some(true),
        "parallel output differs from serial"
    );
}
