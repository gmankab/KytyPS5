//! `PSVI_WALK=verify` on a reference capture's first frame: every stage the Rust walker covers
//! must give the C walker's results (descriptors, flattened SRT, specialization, failure, loaded
//! byte ranges), and with `rust` the parity with the oracle must not change. Gated like
//! `oracle_parity` (PSVI_CAPTURE, PSVI_ORACLE, PSVI_SHADER_STORE).

use psvi_resolve::oracle::Oracle;
use psvi_resolve::programs::Programs;
use psvi_resolve::run::{RunConfig, run};
use psvi_resolve::rwalk::WalkMode;
use std::path::PathBuf;

#[test]
fn rust_walker_matches_the_c_walker() {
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
    let parity = |walk| {
        let cfg = RunConfig {
            max_frames: Some(1),
            examples_per_class: 1,
            walk: Some(walk),
            ..Default::default()
        };
        let rep = run(&cap, Some(&oracle), &programs, &cfg).unwrap();
        let (compared, exact) = rep.frames.values().fold((0, 0), |a, f| {
            (a.0 + f.stages_compared, a.1 + f.stages_exact)
        });
        (rep.counters, compared, exact)
    };
    let (v, ..) = parity(WalkMode::Verify);
    eprintln!(
        "verify: compared {} differing {} left to C {}",
        v.verify_compared, v.verify_diffs, v.rust_fallback
    );
    assert!(v.verify_compared > 0);
    assert_eq!(v.verify_diffs, 0, "stages where the Rust walk differs from the C walk");
    let (_, cc, ce) = parity(WalkMode::C);
    let (r, rc, re) = parity(WalkMode::Rust);
    eprintln!(
        "oracle parity: C {ce}/{cc}, Rust {re}/{rc} ({} Rust walks)",
        r.rust_walks
    );
    assert!(r.rust_walks > 0);
    assert_eq!((rc, re), (cc, ce), "oracle parity changes with the Rust walker");
}
