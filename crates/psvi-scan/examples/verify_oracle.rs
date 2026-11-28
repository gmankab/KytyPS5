//! Compares the scan of a capture with a KytyPS5 oracle dump (PSVIORACLE format v1).
//!
//! `cargo run --release -p psvi-scan --example verify_oracle -- <capture dir> <oracle dir> [--resets]`

use psvi_capture::Capture;
use psvi_scan::ScanConfig;
use psvi_scan::verify::{OracleDump, verify_capture};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if pos.len() < 2 {
        eprintln!("usage: verify_oracle <capture dir> <oracle dir> [--resets]");
        std::process::exit(2);
    }
    let cfg = ScanConfig {
        apply_resets: args.iter().any(|a| a == "--resets"),
        ..Default::default()
    };
    let cap = Capture::open(pos[0]).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    let oracle = OracleDump::open(pos[1]).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    println!(
        "oracle: {} ops, {} boundary records",
        oracle.ops.len(),
        oracle.segments.len()
    );
    let t = std::time::Instant::now();
    let rep = verify_capture(&cap, &oracle, &cfg).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    print!("{}", rep.render());
    println!(
        "{} in {:?}",
        if rep.ok() { "MATCH" } else { "MISMATCH" },
        t.elapsed()
    );
    std::process::exit(if rep.ok() { 0 } else { 1 });
}
