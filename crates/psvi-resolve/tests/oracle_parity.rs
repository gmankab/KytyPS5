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
    let cfg = RunConfig {
        max_frames: Some(1),
        max_ops: 500,
        examples_per_class: 2,
        ..Default::default()
    };
    let rep = run(&cap, Some(&oracle), &programs, &cfg).unwrap();
    let (mut compared, mut exact) = (0, 0);
    for f in rep.frames.values() {
        compared += f.stages_compared;
        exact += f.stages_exact;
        eprintln!("{:?}", f.classes);
    }
    eprintln!("stages {compared} exact {exact}");
    assert!(compared > 0);
    assert!(exact * 1000 >= compared * 995, "{exact} of {compared}");
}
