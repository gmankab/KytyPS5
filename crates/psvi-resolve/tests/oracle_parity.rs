//! Parity of the scan-driven resolve stage on the first ops of a real capture. Needs the library
//! (KYTY_SHADER_LIB_DIR at build time) and PSVI_CAPTURE, PSVI_ORACLE, PSVI_SHADER_STORE at run
//! time; skips otherwise.

use psvi_resolve::oracle::Oracle;
use psvi_resolve::programs::Programs;
use psvi_resolve::run::{RunConfig, run};
use std::path::{Path, PathBuf};

/// The capture name the oracle was recorded for (`header.json` "capture"), if readable.
fn oracle_capture(dir: &Path) -> Option<String> {
    let h = std::fs::read_to_string(dir.join("header.json")).ok()?;
    let rest = &h[h.find("\"capture\"")? + 9..];
    let rest = &rest[rest.find('"')? + 1..];
    Some(rest[..rest.find('"')?].to_string())
}

/// Per-capture ratchets of the first frame, in 1/10000: (stages exact, pipeline keys exact).
/// Measured levels minus about one stage of slack per 1500; captures not listed use the
/// strictest level (a new capture must be measured and added).
fn ratchet(capture: Option<&str>) -> (usize, usize) {
    match capture {
        // 14460 of 14469 stages, 5449 of 5449 keys.
        Some("bench-world") => (9993, 9990),
        // 11200 of 11227 stages, 3813 of 3813 keys.
        Some("rf-world-1") => (9969, 9990),
        // Golden sets (live oracles): stages that differ read memory an earlier GPU op of the
        // frame writes (see the harness `--why`); keys differ only in module ids. Indirect
        // dispatches whose arguments may be GPU-written are executed (and compared) since the
        // zero-work rule.
        // gold-1: 14261 of 16199 stages, 4101 of 4199 keys.
        Some("psvi-gold-1") => (8790, 9760),
        // gold-2: 6849 of 7180, 2124 of 2162.
        Some("psvi-gold-2") => (9530, 9815),
        // gold-3: 11882 of 12513, 4074 of 4075.
        Some("psvi-gold-3") => (9490, 9990),
        _ => (9993, 9990),
    }
}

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
    // Live oracles say "live": the capture directory names the set then.
    let capture = oracle_capture(&o)
        .filter(|n| n != "live")
        .or_else(|| c.file_name().map(|n| n.to_string_lossy().into_owned()));
    let (min_stages, min_keys) = ratchet(capture.as_deref());
    eprintln!("capture {capture:?}: ratchets stages {min_stages}, keys {min_keys} (1/10000)");
    let programs = Programs::open(&s).unwrap();
    // Whole first frame: parity ratchet per capture, then the batched stage on 1 and 4 threads
    // must give byte-identical output.
    let cfg = RunConfig {
        max_frames: Some(1),
        examples_per_class: 2,
        timing_frame: Some(0),
        scale_threads: vec![1, 4],
        timing_repeats: 1,
        late_check: true,
        ..Default::default()
    };
    let rep = run(&cap, Some(&oracle), &programs, &cfg).unwrap();
    let (mut compared, mut exact) = (0, 0);
    let (mut draws, mut keys) = (0, 0);
    let (mut late_ops, mut late_flagged, mut late_bad) = (0, 0, 0);
    let mut late_diff = 0;
    for f in rep.frames.values() {
        late_ops += f.late_ops;
        late_flagged += f.late_flagged;
        late_diff += f.late_unflagged_differ;
        late_bad += f.late_unflagged_differ_inexact;
        for e in &f.late_examples {
            eprintln!("late memory changes an unflagged op: {e}");
        }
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
        keys * 10000 >= draws * min_keys,
        "pipeline keys {keys} of {draws}"
    );
    eprintln!("stages {compared} exact {exact}");
    assert!(compared > 0);
    assert!(
        exact * 10000 >= compared * min_stages,
        "{exact} of {compared}"
    );
    // GPU dependence must be complete: no op left unflagged whose walk changes when its loads
    // read the frame-end / capture-end bytes (other than late CPU writes) AND whose release-time
    // result differs from the oracle. (Unflagged ops equal to the oracle may change later: a
    // descriptor ring the command processor rewrites after the op, known at release.)
    eprintln!(
        "GPU-dependent {late_flagged} of {late_ops} ops; unflagged with late changes {late_diff}, of them differing from the oracle {late_bad}"
    );
    assert_eq!(late_bad, 0, "unflagged ops whose late-memory walk differs");
    assert_eq!(
        rep.scale_identical,
        Some(true),
        "parallel output differs from serial"
    );
}
