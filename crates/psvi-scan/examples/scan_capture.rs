//! Runs the scan over a KytyPS5 capture and prints per-frame figures next to the E3 evidence.
//!
//! `cargo run --release -p psvi-scan --example scan_capture -- <capture dir> [--frames N] [--hash]
//! [--no-measure] [--no-seg-hash] [--repeat N]` (the capture dir may also come from
//! `PSVI_CAPTURE`).

use psvi_capture::Capture;
use psvi_ir::UnsupportedReason;
use psvi_scan::capture::{RunOptions, run_capture};
use psvi_scan::{C, ScanConfig};

fn main() {
    let mut args = std::env::args().skip(1);
    let mut dir = std::env::var_os("PSVI_CAPTURE").map(std::path::PathBuf::from);
    let mut opts = RunOptions {
        scan: ScanConfig::default(),
        ..Default::default()
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--frames" => opts.max_frames = args.next().and_then(|v| v.parse().ok()),
            "--hash" => opts.scan.hash_every_op = true,
            "--no-seg-hash" => opts.scan.hash_segments = false,
            "--no-measure" => opts.measure = false,
            "--repeat" => {
                opts.replay_repeat = args.next().and_then(|v| v.parse().ok()).unwrap_or(3)
            }
            _ => dir = Some(a.into()),
        }
    }
    let Some(dir) = dir else {
        eprintln!("usage: scan_capture <capture dir> [--frames N] [--hash] [--no-measure]");
        std::process::exit(2);
    };
    let cap = Capture::open(&dir).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    let mut segs_with_rbw = 0u64;
    let mut rbw: std::collections::BTreeMap<(String, u16), u64> = Default::default();
    let mut rbw_queue: std::collections::BTreeMap<u32, (u64, u64)> = Default::default();
    let rep = run_capture(&cap, &opts, |_, out| {
        let e = rbw_queue.entry(out.segment.queue).or_default();
        e.0 += 1;
        if !out.verify.read_before_write.is_empty() {
            segs_with_rbw += 1;
            e.1 += 1;
        }
        for r in &out.verify.read_before_write {
            *rbw.entry((r.space.name().to_string(), r.offset))
                .or_default() += 1;
        }
    })
    .unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    println!(
        "{:>5} {:>7} {:>6} {:>6} {:>7} {:>6} {:>6} {:>5} {:>5} {:>7} {:>8} {:>9} {:>9} {:>8}",
        "frame",
        "packets",
        "draws",
        "disp",
        "ops",
        "ind%",
        "segs",
        "drain",
        "wait",
        "rt_chg",
        "regw",
        "scan_ms",
        "replay_ms",
        "ns/op"
    );
    for f in &rep.frames {
        let c = &f.counters;
        let ops = f.ops();
        let regw: u64 = [
            C::RegCxDirect,
            C::RegCxIndirect,
            C::RegShDirect,
            C::RegShIndirect,
            C::RegUcDirect,
            C::RegUcIndirect,
        ]
        .iter()
        .map(|k| c.get(*k))
        .sum();
        let draws = c.get(C::Draws);
        let ind = if draws > 0 {
            100.0 * c.get(C::DrawIndirect) as f64 / draws as f64
        } else {
            0.0
        };
        let replay = f.replay_time.map_or(0.0, |t| t.as_secs_f64() * 1e3);
        let nsop = if ops > 0 {
            f.replay_time.unwrap_or(f.scan_time).as_secs_f64() * 1e9 / ops as f64
        } else {
            0.0
        };
        println!(
            "{:>5} {:>7} {:>6} {:>6} {:>7} {:>6.1} {:>6} {:>5} {:>5} {:>7} {:>8} {:>9.2} {:>9.2} {:>8.0}",
            f.index.map_or("pre".to_string(), |i| i.to_string()),
            c.get(C::Packets),
            draws,
            c.get(C::Dispatches),
            ops,
            ind,
            c.get(C::Segments),
            c.get(C::Drains),
            c.get(C::Waits),
            f.rt_changes,
            regw,
            f.scan_time.as_secs_f64() * 1e3,
            replay,
            nsop
        );
    }
    println!(
        "events {}, table cache {} entries, recorded pages {:?}",
        rep.events, rep.table_cache_entries, rep.recorded_pages
    );
    println!("segments with read-before-write registers: {segs_with_rbw}");
    for (q, (n, w)) in &rbw_queue {
        println!("  queue {q:#x}: {w} of {n} segments");
    }
    let mut top: Vec<_> = rbw.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    println!("most frequent read-before-write registers (segments):");
    for ((space, off), n) in top.iter().take(24) {
        println!("  {space} {off:#05x}: {n}");
    }
    println!("unsupported by reason:");
    for r in UnsupportedReason::ALL {
        let n = rep.total.reason(r);
        if n > 0 {
            println!("  {r:?}: {n}");
        }
    }
    println!("totals:");
    for (k, v) in rep.total.entries() {
        println!("  {k} = {v}");
    }
}
