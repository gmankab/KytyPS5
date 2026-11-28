//! `psvi`: tools over KytyPS5 frame captures.

#![forbid(unsafe_code)]

mod drive;
mod dump;
mod stats;
mod verify;

use psvi_capture::{Call, CallKind, Capture, IndexSource, OpenOptions};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "\
usage:
  psvi capture info  <dir> [options]
  psvi capture stats <dir> [options]
  psvi capture dump  <dir> --frame N [--limit K] [--skip S] [options]
options:
  --rebuild-index   ignore the cached index and rebuild it
  --no-cache        do not read or write the index cache
  --cache-dir DIR   index cache directory (default: $PSVI_CACHE_DIR or target/psvi-cache)
The capture directory may also come from $PSVI_CAPTURE when <dir> is omitted.
verify (traces with gold sections; see psvi-verify):";

struct Args {
    cmd: String,
    dir: PathBuf,
    frame: Option<u32>,
    limit: u64,
    skip: u64,
    options: OpenOptions,
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    if it.next().as_deref() != Some("capture") {
        return Err(USAGE.into());
    }
    let cmd = it.next().ok_or(USAGE)?;
    if !["info", "stats", "dump"].contains(&cmd.as_str()) {
        return Err(format!("unknown command {cmd}\n{USAGE}"));
    }
    let mut a = Args {
        cmd,
        dir: PathBuf::new(),
        frame: None,
        limit: 200,
        skip: 0,
        options: OpenOptions::default(),
    };
    let mut dir = None;
    while let Some(arg) = it.next() {
        let mut num = |name: &str| -> Result<u64, String> {
            it.next()
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| format!("{name} needs a number"))
        };
        match arg.as_str() {
            "--frame" => a.frame = Some(num("--frame")? as u32),
            "--limit" => a.limit = num("--limit")?,
            "--skip" => a.skip = num("--skip")?,
            "--rebuild-index" => a.options.rebuild_index = true,
            "--no-cache" => a.options.cache_dir = None,
            "--cache-dir" => {
                a.options.cache_dir = Some(it.next().ok_or("--cache-dir needs a path")?.into())
            }
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n{USAGE}")),
            s => dir = Some(PathBuf::from(s)),
        }
    }
    a.dir = dir
        .or_else(|| std::env::var_os("PSVI_CAPTURE").map(PathBuf::from))
        .ok_or_else(|| format!("no capture directory\n{USAGE}"))?;
    Ok(a)
}

/// Peak resident set size in MiB (Linux; `None` elsewhere).
fn peak_rss_mib() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
        let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb / 1024.0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn mib(b: u64) -> f64 {
    b as f64 / (1u64 << 20) as f64
}

fn open(a: &Args) -> Result<Capture, String> {
    let t = Instant::now();
    let cap = Capture::open_with(&a.dir, &a.options).map_err(|e| e.to_string())?;
    let r = cap.open_report();
    eprintln!(
        "[time] open {:.1} ms (index {} in {:.1} ms{})",
        t.elapsed().as_secs_f64() * 1e3,
        match r.source {
            IndexSource::Cache => "from cache",
            IndexSource::Built => "built",
        },
        r.index_time.as_secs_f64() * 1e3,
        r.cache_error
            .as_ref()
            .map(|e| format!(", cache not written: {e}"))
            .unwrap_or_default()
    );
    Ok(cap)
}

fn info(cap: &Capture) -> Result<(), String> {
    let h = cap.header();
    println!("capture {}", cap.dir().display());
    println!(
        "  version {} start flip {} frames {} calls {} ranges {}",
        h.version, h.start_flip, h.frames, h.calls, h.ranges
    );
    println!(
        "  files: snapshot.bin {:.1} MiB, calls.bin {:.1} MiB; guest memory {:.1} MiB",
        mib(cap.snapshot_file_bytes()),
        mib(cap.calls_file_bytes()),
        mib(h.guest_bytes)
    );
    if let (Some(w), Some(hh)) = (h.reference_width, h.reference_height) {
        println!("  reference image {w}x{hh}");
    }
    let (chunks, zero) = cap.snapshot_chunks();
    println!("  snapshot chunks {chunks} ({zero} all-zero, not stored)");
    let mut by_type: BTreeMap<(&str, i32), (u64, u64)> = BTreeMap::new();
    for r in cap.ranges() {
        let e = by_type.entry((r.kind.name(), r.protection)).or_default();
        e.0 += 1;
        e.1 += r.size;
    }
    println!("  ranges by type/protection:");
    for ((k, p), (n, b)) in &by_type {
        println!(
            "    {k:<8} prot {p:#04x}: {n:>6} ranges {:>9.1} MiB",
            mib(*b)
        );
    }
    println!("  physical blocks {}", cap.physical_blocks().len());
    let (pieces, bytes, aliased) = cap.delta_stats();
    println!(
        "  memory deltas: {pieces} page pieces, {:.1} MiB; {aliased} distinct written physical pages are mapped more than once",
        mib(bytes)
    );
    let mut kinds: BTreeMap<CallKind, u64> = BTreeMap::new();
    let mut queues: BTreeMap<u32, u64> = BTreeMap::new();
    for c in cap.calls() {
        let c = c.map_err(|e| e.to_string())?;
        *kinds.entry(c.kind()).or_default() += 1;
        if let Call::Submit { queue, .. } = c.call() {
            *queues.entry(queue).or_default() += 1;
        }
    }
    let k: Vec<String> = kinds
        .iter()
        .map(|(k, v)| format!("{} {v}", k.name()))
        .collect();
    println!("  calls by kind: {}", k.join(", "));
    let q: Vec<String> = queues.iter().map(|(k, v)| format!("{k:#x}: {v}")).collect();
    println!("  submits by queue: {}", q.join(", "));
    println!("  frames (by {:?}):", cap.frame_boundary());
    for f in cap.frames() {
        let mut n: BTreeMap<CallKind, u64> = BTreeMap::new();
        for i in f.first_call..f.end_call {
            *n.entry(cap.call_kind(i).unwrap()).or_default() += 1;
        }
        let g = |k| n.get(&k).copied().unwrap_or(0);
        println!(
            "    frame {}: calls {}..{}: memory {} submit {} release-rewind {} flips {}",
            f.index,
            f.first_call,
            f.end_call,
            g(CallKind::Memory),
            g(CallKind::Submit),
            g(CallKind::ReleaseRewind),
            g(CallKind::FrameEnd)
        );
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let a = parse()?;
    let total = Instant::now();
    let cap = open(&a)?;
    match a.cmd.as_str() {
        "info" => {
            let t = Instant::now();
            info(&cap)?;
            eprintln!("[time] info {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        }
        "stats" => {
            let t = Instant::now();
            let mut sink = stats::StatsSink::default();
            let rep = drive::drive(&cap, cap.num_calls(), &mut sink).map_err(|e| e.to_string())?;
            let walk = t.elapsed();
            print!("{}", stats::report(&sink.frames));
            println!(
                "== chain: submits {} rewind releases {} (already walked {}, unmatched {}), rewinds pending at end {}",
                rep.submits,
                rep.releases,
                rep.releases_already_walked,
                rep.releases_unmatched,
                rep.pending_at_end
            );
            let ends: Vec<String> = rep.ends.iter().map(|(k, v)| format!("{k} {v}")).collect();
            println!("   walk ends: {}", ends.join(", "));
            for p in &rep.problems {
                println!("   problem: {p}");
            }
            let c = cap.cache_stats();
            eprintln!(
                "[time] walk+stats {:.1} ms; snapshot chunks decompressed {} (hits {}), delta blobs decompressed {} (hits {}), resident caches {:.0} MiB",
                walk.as_secs_f64() * 1e3,
                c.chunk_misses,
                c.chunk_hits,
                c.blob_misses,
                c.blob_hits,
                mib((c.chunk_resident + c.blob_resident) as u64)
            );
        }
        "dump" => {
            let frame = a.frame.ok_or("dump needs --frame N")?;
            let f = cap
                .frames()
                .get(frame as usize)
                .ok_or_else(|| format!("no frame {frame} ({} frames)", cap.frames().len()))?;
            let stdout = std::io::stdout();
            let mut sink = dump::DumpSink {
                out: std::io::BufWriter::new(stdout.lock()),
                frame,
                skip: a.skip,
                limit: a.limit,
                seen: 0,
                printed: 0,
                open: false,
            };
            drive::drive(&cap, f.end_call, &mut sink).map_err(|e| e.to_string())?;
        }
        _ => unreachable!(),
    }
    eprintln!(
        "[time] total {:.1} ms, peak RSS {}",
        total.elapsed().as_secs_f64() * 1e3,
        peak_rss_mib().map_or("n/a".into(), |m| format!("{m:.0} MiB"))
    );
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().map(String::as_str) == Some("verify") {
        return match verify::run(&argv[1..]) {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::FAILURE,
            Err(e) => {
                eprintln!("{e}");
                ExitCode::from(2)
            }
        };
    }
    if argv.is_empty() || argv[0] == "--help" {
        eprintln!("{USAGE}\n{}", verify::USAGE);
        return ExitCode::from(2);
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
