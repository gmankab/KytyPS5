//! The backend on a synthetic trace: the scan stage's counts are right, output is
//! deterministic, stepping and batching do not change results, stages run on their serialised
//! inputs, and verification against an oracle dump runs in the loop.

use psvi_backend::stages::{IntakeOut, IntakeStage, ScanOut, ScanStage, ScanStageConfig};
use psvi_backend::{Backend, Config, DynStage, StageCx};
use psvi_capture::Capture;
use psvi_host::{IntakeEvent, intake_event};
use psvi_ir::{Op, SegmentEnd};
use psvi_scan::verify::{OPS_RECORD, opcode_of};
use psvi_trace::Trace;
use psvi_trace::convert::{self, ConvertOptions, PageMode};
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("psvi-backend-tests")
        .join(name);
    let _ = std::fs::remove_dir_all(&base);
    base
}

fn synth_trace(name: &str) -> (Trace, psvi_trace::testing::SynthLayout) {
    let base = scratch(name);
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

/// The verify configuration of the scan (production defaults have no verification outputs).
fn cfg(segments: bool) -> Config {
    Config {
        segments,
        scan: ScanStageConfig {
            hash_segments: true,
            self_containment: true,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn counts_and_determinism() {
    let (t, layout) = synth_trace("determinism");
    let run = |segments: bool| {
        let mut b = Backend::new(Box::new(&t), cfg(segments));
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
    assert_eq!(c["ops.draw"], u64::from(layout.draws));
    assert_eq!(c["ops.dispatch"], u64::from(layout.dispatches));
    assert_eq!(c["intake.walks"], 3);
    assert_eq!(c.get("ops.unsupported"), None);
    assert_eq!(c.get("releases.unmatched"), None);
    let ends: Vec<_> = r1.segments.iter().map(|s| s.end).collect();
    assert_eq!(
        ends,
        [
            Some(SegmentEnd::Suspended {
                rewind: layout.rewind1
            }),
            Some(SegmentEnd::Suspended {
                rewind: layout.rewind2
            }),
            Some(SegmentEnd::Done)
        ]
    );
    // Register hashes per segment: the register table changed between first and last.
    assert_ne!(r1.segments[0].reg_hashes, r1.segments[2].reg_hashes);
    assert_ne!(r1.segments[0].reg_hashes, Default::default());
    // Self-containment report.
    let sc = &r1.self_containment;
    assert!(sc.checked);
    assert_eq!(sc.segments, 3);
    assert!(sc.segments_with_ops >= 1 && sc.self_contained <= sc.segments_with_ops);
    assert_eq!(
        sc.reads_before_write,
        r1.segments
            .iter()
            .map(|s| s.read_before_write.len() as u64)
            .sum::<u64>()
    );
    assert!(r1.scan_ns_per_op > 0.0);
    assert!(r1.verify.is_none());
    // Without per-segment records the deterministic digest is unchanged.
    assert_eq!(run(false).digest, r1.digest);
    // Results are JSON-serialisable both ways.
    let j = serde_json::to_vec(&r1).unwrap();
    let back: psvi_backend::Results = serde_json::from_slice(&j).unwrap();
    assert_eq!(back.digest, r1.digest);
}

#[test]
fn verification_outputs_are_off_by_default() {
    let (t, layout) = synth_trace("switches");
    let mut b = Backend::new(
        Box::new(&t),
        Config {
            segments: true,
            ..Default::default()
        },
    );
    b.feed(events(&t));
    b.run().unwrap();
    let r = b.results();
    assert_eq!(r.counters["ops.draw"], u64::from(layout.draws));
    assert!(
        r.segments
            .iter()
            .all(|s| s.reg_hashes == Default::default())
    );
    assert!(r.segments.iter().all(|s| s.read_before_write.is_empty()));
    assert!(!r.self_containment.checked);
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
    stepped.reset().unwrap();
    assert!(stepped.results().counters.values().all(|v| *v == 0));
    assert!(stepped.feed_bytes(&[0u8; 47]).is_err());
}

#[test]
fn stages_run_from_serialised_input() {
    let (t, layout) = synth_trace("dynstage");
    let cx = StageCx { memory: &t };
    let input = events(&t);
    let mut intake = IntakeStage;
    let out = intake
        .run_json(&cx, &serde_json::to_vec(&input).unwrap())
        .unwrap();
    let io: IntakeOut = serde_json::from_slice(&out).unwrap();
    assert_eq!(io.walks, 3);
    assert_eq!(io.events.len(), input.len());
    let mut scan = ScanStage::new(
        ScanStageConfig {
            full_outputs: true,
            ..Default::default()
        },
        None,
    );
    let out = scan
        .run_json(&cx, &serde_json::to_vec(&io.events).unwrap())
        .unwrap();
    let s: ScanOut = serde_json::from_slice(&out).unwrap();
    assert_eq!(
        s.segments.iter().map(|s| s.draws).sum::<u32>(),
        layout.draws
    );
    assert_eq!(s.outputs.len(), s.segments.len());
    for o in &s.outputs {
        o.validate().unwrap();
    }
    // A submit pointing at memory that is not in the trace ends in a fault, not a panic.
    let mut scan = ScanStage::new(ScanStageConfig::default(), None);
    let bad = vec![IntakeEvent::submit(0, 0, 0, 0x1234_0000, 16)];
    let out = scan
        .run_json(&cx, &serde_json::to_vec(&bad).unwrap())
        .unwrap();
    let s: ScanOut = serde_json::from_slice(&out).unwrap();
    assert!(matches!(s.segments[0].end, Some(SegmentEnd::Fault { .. })));
    assert!(scan.run_json(&cx, b"not json").is_err());
    // Invalid events are dropped by intake, not passed to the scan.
    let mut unaligned = IntakeEvent::submit(1, 0, 0, 0x1000_0002, 4);
    unaligned.frame = 0;
    let out = intake
        .run_json(&cx, &serde_json::to_vec(&vec![unaligned]).unwrap())
        .unwrap();
    let io: IntakeOut = serde_json::from_slice(&out).unwrap();
    assert_eq!((io.invalid, io.events.len()), (1, 0));
}

/// Writes an oracle dump (ops.bin only) from the scan's own per-op hashes, optionally with one
/// hash changed.
fn write_oracle(dir: &Path, t: &Trace, corrupt: Option<usize>) -> usize {
    let mut scan = ScanStage::new(
        ScanStageConfig {
            hash_every_op: true,
            full_outputs: true,
            ..Default::default()
        },
        None,
    );
    let cx = StageCx { memory: t };
    use psvi_backend::Stage;
    let out = scan.run(&cx, events(t)).unwrap();
    let mut ops = Vec::new();
    let mut queues: Vec<u32> = Vec::new();
    for o in &out.outputs {
        for h in &o.verify.op_hashes {
            let op = &o.ops[h.op as usize];
            let q = match queues.iter().position(|&q| q == o.segment.queue) {
                Some(i) => i,
                None => {
                    queues.push(o.segment.queue);
                    queues.len() - 1
                }
            };
            ops.push((q as u32, opcode_of(op).unwrap(), op.packet(), h.hashes));
        }
    }
    std::fs::create_dir_all(dir).unwrap();
    let mut bytes = Vec::new();
    for (i, (q, opcode, packet, mut hs)) in ops.iter().copied().enumerate() {
        if corrupt == Some(i) {
            hs.sh ^= 1;
        }
        let mut r = vec![0u8; OPS_RECORD];
        r[0..8].copy_from_slice(&(i as u64).to_le_bytes());
        r[0x10..0x14].copy_from_slice(&q.to_le_bytes());
        r[0x14] = opcode;
        r[0x15] = 1;
        r[0x20..0x28].copy_from_slice(&packet.to_le_bytes());
        for (k, v) in [hs.cx, hs.sh, hs.uc, hs.written].iter().enumerate() {
            r[0x40 + 8 * k..0x48 + 8 * k].copy_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&r);
    }
    std::fs::write(dir.join("ops.bin"), bytes).unwrap();
    assert!(
        out.outputs
            .iter()
            .any(|o| o.ops.iter().any(Op::is_draw_or_dispatch))
    );
    ops.len()
}

#[test]
fn verify_oracle_in_the_loop() {
    let (t, _) = synth_trace("verify");
    let dir = scratch("verify-oracles");
    let n = write_oracle(&dir.join("good"), &t, None);
    assert!(n >= 2);
    let run = |oracle: &Path| {
        let mut b = Backend::try_new(
            Box::new(&t),
            Config {
                verify_oracle: Some(oracle.to_string_lossy().into_owned()),
                ..Default::default()
            },
        )
        .unwrap();
        b.feed(events(&t));
        b.run().unwrap();
        b.results().verify.unwrap()
    };
    let v = run(&dir.join("good"));
    assert!(v.ok, "{}", v.report);
    assert_eq!(v.ops_compared, n as u64);
    assert_eq!(v.oracle_ops, n as u64);
    // One op's SH hash differs: the first mismatch names it with a register diff.
    write_oracle(&dir.join("bad"), &t, Some(n - 1));
    let v = run(&dir.join("bad"));
    assert!(!v.ok);
    assert_eq!((v.ops_compared, v.op_mismatches), (n as u64, 1));
    assert!(v.report.contains("first op mismatch"), "{}", v.report);
    assert!(
        v.report.contains("differing hashes [\"sh\"]"),
        "{}",
        v.report
    );
    // A missing oracle is a config error, not a panic.
    assert!(
        Backend::try_new(
            Box::new(&t),
            Config {
                verify_oracle: Some(dir.join("absent").to_string_lossy().into_owned()),
                ..Default::default()
            },
        )
        .is_err()
    );
}
