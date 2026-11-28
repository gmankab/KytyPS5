//! In-process scan timing over a PSVI trace, without the replay server and its C boundary
//! (for profilers: symbols resolve directly). Counts guest-memory calls too.
//!
//! `cargo run --release -p psvi-backend --example scan_bench -- <trace dir> [--repeat N] [--config <JSON>] [--counters]`

use psvi_backend::{Backend, Config};
use psvi_host::{MemError, MemoryTimeline, intake_event};
use psvi_trace::Trace;
use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

struct Counted<'t> {
    trace: &'t Trace,
    views: AtomicU64,
    bytes: AtomicU64,
}

impl MemoryTimeline for Counted<'_> {
    fn read_at(&self, seq: u64, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        self.trace.read_at(seq, addr, out)
    }
    fn view_at(&self, seq: u64, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        self.views.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(len as u64, Ordering::Relaxed);
        self.trace.view_at(seq, addr, len)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(dir) = args.first() else {
        eprintln!("usage: scan_bench <trace dir> [--repeat N] [--config <JSON>]");
        std::process::exit(2);
    };
    let opt = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let repeat: usize = opt("--repeat").and_then(|s| s.parse().ok()).unwrap_or(20);
    let config = opt("--config").unwrap_or_else(|| "{}".into());
    let cfg = Config::from_json(config.as_bytes()).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    let trace = Trace::open(dir).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    let events: Vec<_> = trace.events().map(|e| intake_event(&e)).collect();
    let mut best = f64::MAX;
    let mut last = None;
    let mut calls = (0, 0);
    for _ in 0..repeat.max(1) {
        let mem = Counted {
            trace: &trace,
            views: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        };
        let mut b = Backend::try_new(Box::new(&mem), cfg.clone()).unwrap();
        b.feed(events.iter().copied());
        let t = Instant::now();
        b.run().unwrap();
        best = best.min(t.elapsed().as_secs_f64());
        last = Some(b.results());
        drop(b);
        calls = (mem.views.into_inner(), mem.bytes.into_inner());
    }
    let r = last.unwrap();
    let ops = r.counters.get("ops.draw").copied().unwrap_or(0)
        + r.counters.get("ops.dispatch").copied().unwrap_or(0);
    println!(
        "{} ops, {} segments: best {:.3} ms = {:.0} ns/op; memory views {} ({} bytes, {:.1} per op); digest {}",
        ops,
        r.counters.get("segments").copied().unwrap_or(0),
        best * 1e3,
        best * 1e9 / ops.max(1) as f64,
        calls.0,
        calls.1,
        calls.0 as f64 / ops.max(1) as f64,
        r.digest
    );
    if args.iter().any(|a| a == "--counters") {
        let frames = r.counters.get("intake.flips").copied().unwrap_or(0).max(1);
        for (k, v) in &r.counters {
            println!("  {k:<40} {v:>10} ({:.1}/frame)", *v as f64 / frames as f64);
        }
    }
}
