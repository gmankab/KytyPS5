//! Scan over real KytyPS5 captures, referenced by path only. `PSVI_CAPTURE=<dir>[:<dir>...]`
//! selects them (a path list, `;` on Windows); skipped with a message when unset.
//! Run in release mode: `cargo test --release -p psvi-scan --test real_captures`.

use psvi_capture::Capture;
use psvi_ir::{Op, SegmentEnd, UnsupportedReason};
use psvi_scan::C;
use psvi_scan::capture::{RunOptions, run_capture};
use std::path::PathBuf;

fn captures() -> Vec<PathBuf> {
    let found: Vec<PathBuf> = std::env::var_os("PSVI_CAPTURE")
        .map(|v| std::env::split_paths(&v).collect::<Vec<_>>())
        .unwrap_or_default()
        .into_iter()
        .filter(|p| p.join("header.json").exists())
        .collect();
    if found.is_empty() {
        eprintln!("skipped: no real capture (set PSVI_CAPTURE=<capture dir>)");
    }
    found
}

#[test]
fn scan_over_real_captures() {
    for dir in captures() {
        let cap = Capture::open(&dir).unwrap();
        let opts = RunOptions {
            replay_repeat: 1,
            ..Default::default()
        };
        let mut errors = Vec::new();
        let mut segments = 0u64;
        let mut labelled = 0u64;
        let rep = run_capture(&cap, &opts, |_, out| {
            out.validate().unwrap();
            segments += 1;
            labelled += u64::from(out.segment.label.is_some());
            if let Some(e) = out.segment.end
                && !matches!(e, SegmentEnd::Suspended { .. } | SegmentEnd::Done)
            {
                errors.push(format!(
                    "segment {} on queue {:#x}: {e:?}",
                    out.segment.seq, out.segment.queue
                ));
            }
            // Drains wait on exactly the value they release.
            for op in &out.ops {
                if let Op::Drain {
                    release_packet,
                    wait_packet,
                    ..
                } = op
                {
                    assert!(wait_packet > release_packet);
                }
            }
        })
        .unwrap();
        let t = &rep.total;
        eprintln!(
            "{}: {} frames, {} segments ({} labelled), {} draws, {} dispatches, {} drains, scan {:?}, replay {:?}",
            dir.display(),
            rep.frames.len(),
            segments,
            labelled,
            t.get(C::Draws),
            t.get(C::Dispatches),
            t.get(C::Drains),
            rep.scan_time,
            rep.replay_time
        );
        assert!(errors.is_empty(), "{}: {errors:?}", dir.display());
        assert_eq!(
            t.get(C::Unsupported),
            0,
            "{}: {:?}",
            dir.display(),
            UnsupportedReason::ALL.map(|r| t.reason(r))
        );
        assert_eq!(t.get(C::ExpectedAbsentSeen), 0);
        assert_eq!(
            t.get(C::PlaceholderLabels),
            0,
            "a label placeholder was read: bytes read too early"
        );
        assert_eq!(t.get(C::ReleasesUnmatched) + t.get(C::ReleasesOnFaulted), 0);
        assert!(t.get(C::TableHits) > t.get(C::TableMisses));
        for f in rep.frames.iter().filter(|f| f.index.is_some()) {
            assert!(f.ops() > 1000, "frame {:?}: {} ops", f.index, f.ops());
            assert!(f.counters.get(C::Drains) > 100);
            assert_eq!(
                f.counters.get(C::Flips),
                1,
                "one flip block per frame (E3 §1)"
            );
        }
    }
}

/// `PSVI_ORACLE=<capture dir>:<oracle dir>[:<capture dir>:<oracle dir>...]` (path list):
/// the scan must match each KytyPS5 oracle dump with 0 diffs.
#[test]
fn scan_matches_oracle_dumps() {
    let list: Vec<PathBuf> = std::env::var_os("PSVI_ORACLE")
        .map(|v| std::env::split_paths(&v).collect())
        .unwrap_or_default();
    if list.len() < 2 {
        eprintln!("skipped: set PSVI_ORACLE=<capture dir>:<oracle dir>");
        return;
    }
    for pair in list.chunks_exact(2) {
        let cap = Capture::open(&pair[0]).unwrap();
        let oracle = psvi_scan::verify::OracleDump::open(&pair[1]).unwrap();
        let rep =
            psvi_scan::verify::verify_capture(&cap, &oracle, &psvi_scan::ScanConfig::default())
                .unwrap();
        eprintln!("{}:\n{}", pair[0].display(), rep.render());
        assert!(rep.ok(), "{}", rep.render());
        assert_eq!(rep.ops_compared, oracle.ops.len() as u64);
    }
}
