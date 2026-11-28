//! The backend on a synthetic trace: counts are right, output is deterministic, stepping and
//! batching do not change results, and stages run on their serialised inputs.

use psvi_backend::stages::{IntakeStage, WalkJob, WalkStatsStage};
use psvi_backend::{Backend, Config, DynStage, StageCx};
use psvi_capture::Capture;
use psvi_host::{IntakeEvent, intake_event};
use psvi_trace::Trace;
use psvi_trace::convert::{self, ConvertOptions, PageMode};
use std::path::PathBuf;

fn synth_trace(name: &str) -> (Trace, psvi_trace::testing::SynthLayout) {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("psvi-backend-tests")
        .join(name);
    let _ = std::fs::remove_dir_all(&base);
    let layout = psvi_trace::testing::write_synth_capture(&base.join("capture")).unwrap();
    let cap = Capture::open_with(
        base.join("capture"),
        &psvi_capture::OpenOptions {
            cache_dir: None,
            ..Default::default()
        },
    )
    .unwrap();
    convert::convert(
        &cap,
        &base.join("trace"),
        &ConvertOptions {
            pages: PageMode::Walked,
            threads: 1,
            golden: false,
        },
    )
    .unwrap();
    (Trace::open(base.join("trace")).unwrap(), layout)
}

fn events(t: &Trace) -> Vec<IntakeEvent> {
    t.events().map(|e| intake_event(&e)).collect()
}

#[test]
fn counts_and_determinism() {
    let (t, layout) = synth_trace("determinism");
    let run = |segments: bool| {
        let mut b = Backend::new(Box::new(&t), Config { segments });
        b.feed(events(&t));
        b.run().unwrap();
        b.results()
    };
    let r1 = run(true);
    let r2 = run(true);
    assert_eq!(r1.counters, r2.counters);
    assert_eq!(r1.digest, r2.digest);
    assert_eq!(r1.segments, r2.segments);
    let c = &r1.counters;
    assert_eq!(c.draws, u64::from(layout.draws));
    assert_eq!(c.dispatches, u64::from(layout.dispatches));
    assert_eq!(c.walk_jobs, 3);
    assert_eq!(c.table_faults, 0);
    assert_eq!(
        c.walks_not_ending_at_rewind, 1,
        "only the last segment runs to its end"
    );
    let ends: Vec<&str> = r1.segments.iter().map(|s| s.end.as_str()).collect();
    assert_eq!(ends, ["rewind", "rewind", "done"]);
    // The register table changed between the first and last segment: different hashes.
    assert_ne!(r1.segments[0].reg_hash, r1.segments[2].reg_hash);
    // Without per-segment records the deterministic digest is unchanged.
    assert_eq!(run(false).digest, r1.digest);
}

#[test]
fn stepping_and_batching_do_not_change_results() {
    let (t, _) = synth_trace("stepping");
    let mut whole = Backend::new(Box::new(&t), Config::default());
    whole.feed(events(&t));
    whole.run().unwrap();
    let mut stepped = Backend::new(Box::new(&t), Config::default());
    for e in events(&t) {
        stepped.feed_bytes(&e.encode()).unwrap();
        assert_eq!(stepped.step(1).unwrap(), 1);
    }
    assert_eq!(stepped.step(10).unwrap(), 0);
    assert_eq!(whole.results().digest, stepped.results().digest);
    stepped.reset();
    assert_eq!(stepped.results().counters, Default::default());
    assert!(stepped.feed_bytes(&[0u8; 47]).is_err());
}

#[test]
fn stages_run_from_serialised_input() {
    let (t, layout) = synth_trace("dynstage");
    let cx = StageCx { memory: &t };
    let input: Vec<psvi_backend::stages::Event> = events(&t).into_iter().map(Into::into).collect();
    let mut intake = IntakeStage;
    let out = intake
        .run_json(&cx, &serde_json::to_vec(&input).unwrap())
        .unwrap();
    let jobs: psvi_backend::stages::IntakeOut = serde_json::from_slice(&out).unwrap();
    assert_eq!(jobs.jobs.len(), 3);
    let mut walk = WalkStatsStage::default();
    let out = walk
        .run_json(&cx, &serde_json::to_vec(&jobs.jobs).unwrap())
        .unwrap();
    let w: psvi_backend::stages::WalkOut = serde_json::from_slice(&out).unwrap();
    assert_eq!(
        w.segments.iter().map(|s| s.draws).sum::<u32>(),
        layout.draws
    );
    // A job pointing at memory that is not in the trace ends in a fault, not a panic.
    let bad = vec![WalkJob {
        seq: 0,
        frame: 0,
        queue: 0,
        release: false,
        addr: 0x1234_0000,
        dwords: 16,
    }];
    let out = walk
        .run_json(&cx, &serde_json::to_vec(&bad).unwrap())
        .unwrap();
    let w: psvi_backend::stages::WalkOut = serde_json::from_slice(&out).unwrap();
    assert!(w.segments[0].end.starts_with("fault"));
    assert!(walk.run_json(&cx, b"not json").is_err());
}
