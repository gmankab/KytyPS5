//! The standing M2 regression check (ARCHITECTURE §14): the backend's scan over a PSVI trace
//! must match a KytyPS5 oracle dump with 0 diffs, and the trace must hold every page the scan
//! reads. Paths come only from the environment:
//!
//! `PSVI_ORACLE_TRACES=<trace dir>:<oracle dir>[:<trace dir>:<oracle dir>...]` (a path list,
//! `;` on Windows). Skipped with a message when unset. Run in release mode:
//! `cargo test --release -p psvi-backend --test oracle_regression -- --nocapture`.

use psvi_backend::{Backend, Config};
use psvi_host::{MemError, MemoryTimeline, intake_event};
use psvi_trace::Trace;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

#[test]
fn scan_over_traces_matches_oracle_dumps() {
    let list: Vec<PathBuf> = std::env::var_os("PSVI_ORACLE_TRACES")
        .map(|v| std::env::split_paths(&v).collect())
        .unwrap_or_default();
    if list.len() < 2 {
        eprintln!("skipped: set PSVI_ORACLE_TRACES=<trace dir>:<oracle dir>[:...]");
        return;
    }
    assert!(
        list.len() % 2 == 0,
        "PSVI_ORACLE_TRACES needs (trace, oracle) pairs"
    );
    for pair in list.chunks_exact(2) {
        let t0 = Instant::now();
        let trace = Trace::open(&pair[0]).unwrap();
        let host = Logged {
            trace: &trace,
            misses: Mutex::new(BTreeSet::new()),
        };
        let mut b = Backend::try_new(
            Box::new(&host),
            Config {
                verify_oracle: Some(pair[1].to_string_lossy().into_owned()),
                ..Default::default()
            },
        )
        .unwrap();
        b.feed(trace.events().map(|e| intake_event(&e)));
        b.run().unwrap();
        let r = b.results();
        let v = r.verify.expect("verify result");
        let misses = std::mem::take(&mut *host.misses.lock().unwrap());
        eprintln!(
            "{}: {} in {:?}; ops compared {}, boundaries compared {}, scan {:.0} ns/op (with per-op hashes), missed pages {}\n{}",
            pair[0].display(),
            if v.ok { "MATCH" } else { "MISMATCH" },
            t0.elapsed(),
            v.ops_compared,
            v.boundaries_compared,
            r.scan_ns_per_op,
            misses.len(),
            v.report
        );
        assert!(v.ok, "{}", v.report);
        assert_eq!(v.ops_compared, v.oracle_ops);
        assert!(misses.is_empty(), "trace lacks pages: {misses:x?}");
        assert_eq!(r.counters.get("ops.unsupported"), None);
    }
}

/// A trace's memory over time that logs the pages reads missed.
struct Logged<'t> {
    trace: &'t Trace,
    misses: Mutex<BTreeSet<u64>>,
}

impl Logged<'_> {
    fn note<T>(&self, r: Result<T, MemError>) -> Result<T, MemError> {
        if let Err(MemError::NotRecorded { addr } | MemError::Unmapped { addr }) = &r {
            self.misses.lock().unwrap().insert(addr & !0xfff);
        }
        r
    }
}

impl MemoryTimeline for Logged<'_> {
    fn read_at(&self, seq: u64, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        self.note(self.trace.read_at(seq, addr, out))
    }
    fn view_at(&self, seq: u64, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        self.note(self.trace.view_at(seq, addr, len))
    }
}
