//! `psvi-trace`: convert KytyPS5 captures to PSVI traces, inspect, verify and extend traces.
//!
//! Paths come only from arguments (traces are large and never belong in the repository).

#![forbid(unsafe_code)]

use psvi_capture::Capture;
use psvi_trace::convert::{self, ConvertOptions, PageMode};
use psvi_trace::{OpenOptions, Trace};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage:
  psvi-trace convert --capture <capture dir> --out <new trace dir> [--pages walked|all-nonzero] [--threads N] [--no-golden (no golden data at all)] [--no-gold (no golden passes / GPU-state)]
  psvi-trace gold <trace dir> [--passes] [--images] [--lookup <guest addr> [--guest-format N] [--width N] [--height N] [--levels N] [--tile-mode N]]
  psvi-trace info <trace dir>
  psvi-trace events <trace dir> [--frame N] [--limit N]
  psvi-trace verify <trace dir>
  psvi-trace add-pages --capture <capture dir> --trace <trace dir> --pages-file <file with one address per line>";

struct Args {
    pos: Vec<String>,
    opts: BTreeMap<String, Option<String>>,
}

fn parse(args: &[String], flags: &[&str]) -> Args {
    let mut a = Args {
        pos: Vec::new(),
        opts: BTreeMap::new(),
    };
    let mut i = 0;
    while i < args.len() {
        let s = &args[i];
        if let Some(name) = s.strip_prefix("--") {
            if let Some((k, v)) = name.split_once('=') {
                a.opts.insert(k.into(), Some(v.into()));
            } else if flags.contains(&name) {
                a.opts.insert(name.into(), None);
            } else {
                a.opts.insert(name.into(), args.get(i + 1).cloned());
                i += 1;
            }
        } else {
            a.pos.push(s.clone());
        }
        i += 1;
    }
    a
}

impl Args {
    fn get(&self, k: &str) -> Option<&str> {
        self.opts.get(k).and_then(|v| v.as_deref())
    }
    fn path(&self, k: &str) -> Result<PathBuf, String> {
        self.get(k)
            .map(PathBuf::from)
            .ok_or_else(|| format!("missing --{k} <path>\n{USAGE}"))
    }
}

fn mib(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0)
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let r = match cmd.as_str() {
        "convert" => cmd_convert(&parse(&argv[1..], &["no-golden", "no-gold"])),
        "gold" => cmd_gold(&parse(&argv[1..], &["passes", "images"])),
        "info" => cmd_info(&parse(&argv[1..], &[])),
        "events" => cmd_events(&parse(&argv[1..], &[])),
        "verify" => cmd_verify(&parse(&argv[1..], &[])),
        "add-pages" => cmd_add_pages(&parse(&argv[1..], &[])),
        _ => Err(USAGE.to_string()),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("psvi-trace: {e}");
            ExitCode::FAILURE
        }
    }
}

fn open_capture(a: &Args) -> Result<Capture, String> {
    let dir = a.path("capture")?;
    // Conversion streams through the snapshot once; a small chunk cache is enough.
    let o = psvi_capture::OpenOptions {
        chunk_cache_bytes: 256 << 20,
        blob_cache_bytes: 512 << 20,
        ..Default::default()
    };
    Capture::open_with(&dir, &o).map_err(|e| e.to_string())
}

fn cmd_convert(a: &Args) -> Result<(), String> {
    let out = a.path("out")?;
    let mut opts = ConvertOptions::default();
    if let Some(p) = a.get("pages") {
        opts.pages =
            PageMode::parse(p).ok_or_else(|| format!("--pages: walked or all-nonzero, not {p}"))?;
    }
    if let Some(t) = a.get("threads") {
        opts.threads = t.parse().map_err(|_| "--threads: a number")?;
    }
    opts.golden = !a.opts.contains_key("no-golden");
    // `--no-golden` leaves out every golden datum (reference image, golden passes, GPU-state
    // images); `--no-gold` only the golden passes and GPU-state images. Before, `--no-golden`
    // dropped only the reference image and still stored the passes (15 GB for a daylight set).
    let no_gold = a.opts.contains_key("no-gold") || a.opts.contains_key("no-golden");
    let gold = (!no_gold).then(|| psvi_trace::gold_convert::GoldOptions {
        threads: opts.threads.max(1),
    });
    let t0 = Instant::now();
    let cap = open_capture(a)?;
    let t_open = t0.elapsed();
    let rep = convert::convert_with(&cap, &out, &opts, gold.as_ref()).map_err(|e| e.to_string())?;
    let total = t0.elapsed();
    println!(
        "converted in {:.2} s (capture open {:.2} s, events {:.2} s, walk {:.2} s, pages {:.2} s, deltas {:.2} s, finish {:.2} s)",
        total.as_secs_f64(),
        t_open.as_secs_f64(),
        rep.t_events.as_secs_f64(),
        rep.t_walk.as_secs_f64(),
        rep.t_pages.as_secs_f64(),
        rep.t_deltas.as_secs_f64(),
        rep.t_finish.as_secs_f64()
    );
    println!(
        "events {} (walked {}, packets {}), orphan releases {}, incomplete walks {}, suspended in call {}, walk read faults {}",
        rep.events,
        rep.walked_events,
        rep.packets,
        rep.orphan_releases,
        rep.incomplete_walks,
        rep.suspended_in_call,
        rep.walk_read_faults
    );
    println!(
        "pages {} ({} zero, walked set {}), deltas {} in {} groups, golden {}, size {:.1} MiB",
        rep.stats.pages,
        rep.stats.zero_pages,
        rep.walked_pages,
        rep.stats.deltas,
        rep.delta_groups,
        rep.golden,
        mib(rep.stats.bytes)
    );
    if let Some(g) = &rep.gold {
        println!(
            "gpu-state: {} images, {} subresources ({} without data), {} GPU-written buffer ranges, {:.1} MiB referenced, {:.1} MiB stored in {} blobs, {:.2} s",
            g.gpu_images,
            g.gpu_subresources,
            g.gpu_subresources_without_data,
            g.gpu_buffer_ranges,
            mib(g.gpu.referenced_bytes),
            mib(g.gpu.file_bytes),
            g.gpu.unique_blobs,
            g.t_gpu_state.as_secs_f64()
        );
        println!(
            "golden: {} passes + {} flips, {} targets ({} without data), {:.1} MiB referenced, {:.1} MiB stored in {} blobs, final frame {}, {:.2} s",
            g.passes,
            g.flips,
            g.targets,
            g.targets_without_data,
            mib(g.golden.referenced_bytes),
            mib(g.golden.file_bytes),
            g.golden.unique_blobs,
            g.final_frame,
            g.t_golden.as_secs_f64()
        );
    }
    Ok(())
}

fn cmd_gold(a: &Args) -> Result<(), String> {
    let t0 = Instant::now();
    let t = open_trace(a, false)?;
    let g = t.gold();
    println!(
        "opened in {:.1} ms: {} gpu-state images, {} golden entries, final frame {}",
        t0.elapsed().as_secs_f64() * 1e3,
        g.gpu_images().len(),
        g.passes().len(),
        g.final_target()
            .map_or("none".into(), |(p, _)| format!("pass {}", p.pass))
    );
    if a.opts.contains_key("images") {
        for (i, img) in g.gpu_images().iter().enumerate() {
            let k = &img.key;
            println!(
                "image {i:4} {:#014x}+{:#x} {}x{}x{} L{} A{} vk {} guest {} tile {} flags {:#x} subres {}",
                k.address,
                k.size,
                k.width,
                k.height,
                k.depth,
                k.levels,
                k.layers,
                img.backing.format,
                k.guest_format,
                k.tile_mode,
                img.flags,
                img.subresources.len()
            );
        }
    }
    if a.opts.contains_key("passes") {
        for p in g.passes() {
            let tg: Vec<String> = p
                .targets
                .iter()
                .map(|x| {
                    format!(
                        "{}{}:{}x{}:vk{}:{}",
                        &x.role.name()[..1],
                        x.slot,
                        x.layout.width,
                        x.layout.height,
                        x.format,
                        x.status.name()
                    )
                })
                .collect();
            println!(
                "pass {:4} f{} #{:<4} {:?} ops {}..{} end {} {}",
                p.pass,
                p.frame,
                p.frame_pass,
                p.kind,
                p.first_op,
                p.last_op,
                p.end.name(),
                tg.join(" ")
            );
        }
    }
    if let Some(addr) = a.get("lookup") {
        let addr = parse_num(addr).ok_or("--lookup: an address")?;
        let opt = |k: &str| a.get(k).and_then(parse_num).map(|v| v as u32);
        let q = psvi_trace::ImageQuery {
            guest_format: opt("guest-format"),
            width: opt("width"),
            height: opt("height"),
            levels: opt("levels"),
            tile_mode: opt("tile-mode"),
            ..Default::default()
        };
        let m = g.lookup(addr, &q);
        if m.is_empty() {
            println!("no gpu-state image covers {addr:#x}");
        }
        for m in m {
            let k = &g.gpu_images()[m.index].key;
            println!(
                "image {} at +{:#x}: {:#x}+{:#x} {}x{} guest format {} tile {} mismatching {:?}",
                m.index,
                m.offset,
                k.address,
                k.size,
                k.width,
                k.height,
                k.guest_format,
                k.tile_mode,
                m.mismatches
            );
        }
    }
    Ok(())
}

fn parse_num(s: &str) -> Option<u64> {
    match s.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

fn open_trace(a: &Args, verify: bool) -> Result<Trace, String> {
    let dir = a
        .pos
        .first()
        .ok_or_else(|| format!("missing trace dir\n{USAGE}"))?;
    Trace::open_with(
        dir,
        OpenOptions {
            verify_data: verify,
        },
    )
    .map_err(|e| e.to_string())
}

fn kind_name(k: u16) -> &'static str {
    use psvi_trace::format::kind::*;
    match k {
        SUBMIT => "submit",
        COMPUTE_SUBMIT => "compute-submit",
        RELEASE => "release",
        FLIP => "flip",
        SUSPEND_POINT => "suspend-point",
        SHADER => "shader",
        VIDEO_OUT => "video-out",
        START => "start",
        END => "end",
        _ => "other",
    }
}

fn cmd_info(a: &Args) -> Result<(), String> {
    let t0 = Instant::now();
    let t = open_trace(a, false)?;
    let h = t.header();
    println!("opened in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    println!(
        "version {} flags {:#x} source {}",
        h.version, h.flags, h.source_kind
    );
    println!(
        "events {}  pages {}  deltas {}  frames {}",
        h.event_count,
        h.page_count,
        h.delta_count,
        h.frames.len()
    );
    for f in &h.files {
        println!(
            "  {:<12} {:>12.2} MiB  hash {:016x}",
            f.name,
            mib(f.size),
            f.hash
        );
    }
    println!("  total        {:>12.2} MiB", mib(t.file_bytes()));
    for (i, f) in h.frames.iter().enumerate() {
        let mut kinds: BTreeMap<&str, u64> = BTreeMap::new();
        for s in f.first_seq..f.end_seq {
            if let Some(e) = t.event(s) {
                *kinds.entry(kind_name(e.kind)).or_default() += 1;
            }
        }
        println!(
            "frame {i} (source {}): events {}..{} {kinds:?}",
            f.source_index, f.first_seq, f.end_seq
        );
    }
    for (name, sec) in [("golden", t.golden()), ("gpu-state", t.gpu_state())] {
        let Some(sec) = sec else { continue };
        let mut by_kind: BTreeMap<u32, (u64, u64)> = BTreeMap::new();
        for r in sec.records() {
            let e = by_kind.entry(r.kind).or_default();
            e.0 += 1;
            e.1 += r.len;
        }
        for (k, (n, b)) in by_kind {
            println!("{name} records of kind {k}: {n} ({:.2} MiB)", mib(b));
        }
    }
    if let Some(g) = t.golden() {
        if let Some(img) = g.image(None) {
            println!(
                "golden image {}x{} (frame {})",
                img.width, img.height, img.frame
            );
        }
    }
    let g = t.gold();
    if !g.is_empty() {
        println!(
            "gold: {} gpu-state images ({} subresources), {} golden entries ({} targets), final frame {}",
            g.gpu_images().len(),
            g.gpu_images()
                .iter()
                .map(|i| i.subresources.len())
                .sum::<usize>(),
            g.passes().len(),
            g.passes().iter().map(|p| p.targets.len()).sum::<usize>(),
            g.final_target().is_some()
        );
    }
    println!("notes: {}", h.notes);
    Ok(())
}

fn cmd_events(a: &Args) -> Result<(), String> {
    let t = open_trace(a, false)?;
    let limit: u64 = a
        .get("limit")
        .map_or(Ok(u64::MAX), str::parse)
        .map_err(|_| "--limit: a number")?;
    let (first, end) = match a.get("frame") {
        Some(f) => {
            let i: usize = f.parse().map_err(|_| "--frame: a number")?;
            let fr = t.frames().get(i).ok_or("no such frame")?;
            (fr.first_seq, fr.end_seq)
        }
        None => (0, t.num_events()),
    };
    for s in (first..end).take(usize::try_from(limit).unwrap_or(usize::MAX)) {
        let Some(e) = t.event(s) else { break };
        println!(
            "{:>7} {:<14} q{:<3} flags {:#x} frame {} src {} addr {:#x} dw {} aux {:#x} payload {}",
            e.seq,
            kind_name(e.kind),
            e.queue,
            e.flags,
            e.frame as i64
                - if e.frame == u32::MAX {
                    u32::MAX as i64 + 1
                } else {
                    0
                },
            e.source,
            e.addr,
            e.dwords,
            e.aux,
            e.payload.len()
        );
    }
    Ok(())
}

fn cmd_verify(a: &Args) -> Result<(), String> {
    let t0 = Instant::now();
    let t = open_trace(a, true)?;
    println!(
        "ok: {} pages, {} deltas, {} gpu-state images, {} golden entries, {:.1} MiB verified in {:.2} s",
        t.num_pages(),
        t.num_deltas(),
        t.gold().gpu_images().len(),
        t.gold().passes().len(),
        mib(t.file_bytes()),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn cmd_add_pages(a: &Args) -> Result<(), String> {
    let trace = a.path("trace")?;
    let list = a.path("pages-file")?;
    let text = std::fs::read_to_string(&list).map_err(|e| format!("{}: {e}", list.display()))?;
    let pages = convert::parse_page_list(&text).map_err(|e| e.to_string())?;
    let cap = open_capture(a)?;
    let t0 = Instant::now();
    let r = convert::add_pages(&cap, &trace, &pages).map_err(|e| e.to_string())?;
    println!(
        "added {} pages ({} already present of {} requested), {} deltas in {:.2} s; trace now {:.1} MiB",
        r.added,
        r.already_present,
        r.requested,
        r.deltas,
        t0.elapsed().as_secs_f64(),
        mib(r.stats.bytes)
    );
    Ok(())
}
