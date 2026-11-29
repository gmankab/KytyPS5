//! `psvi-ffi-replay`: the observer runtime offline, over a PSVI trace: the same queue, scan
//! thread, backend pipeline, memory adapter and hardware counters as in the game, with the
//! trace as the host. Used to calibrate the replay against live recordings.
//!
//! ```text
//! psvi-ffi-replay run <trace> [--config JSON] [--pace] [--load N] [--repeat R]
//! psvi-ffi-replay compare <trace> [--config JSON] [--repeat R] [--load N] [--replay-json FILE] [--margin PCT]
//! ```
//!
//! `run` prints per-frame counters and instructions per op. `compare` reads the trace's
//! `live.json` (written by a live recording) and checks: per-frame op counts, register writes
//! and segment digests of an in-process backend replay IDENTICAL to the live ones, the
//! backend's end digest identical, and instructions per op of the runtime replay within the
//! margin of the live frames around the recording. Exit status 1 when an identity check fails,
//! 2 on usage errors, 3 when only the instruction margin is missed.

#![deny(unsafe_code)]

use psvi_backend::Backend;
use psvi_ffi::trace_host::{LineSink, TraceHost};
use psvi_ffi::{Config, FrameStat, Runtime, hash_segment, reg_writes};
use psvi_scan::C;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const USAGE: &str = "usage:
  psvi-ffi-replay run <trace> [--config JSON] [--pace] [--load N] [--repeat R] [--compare-buffers]
  psvi-ffi-replay compare <trace> [--config JSON] [--repeat R] [--load N] [--replay-json FILE] [--margin PCT]";

struct Args {
    cmd: String,
    trace: PathBuf,
    config: Option<String>,
    pace: bool,
    load: usize,
    repeat: usize,
    replay_json: Option<PathBuf>,
    margin: f64,
    compare_buffers: bool,
}

fn parse() -> Result<Args, String> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut it = v.into_iter();
    let cmd = it.next().ok_or(USAGE)?;
    let trace = PathBuf::from(it.next().ok_or(USAGE)?);
    let mut a = Args {
        cmd,
        trace,
        config: None,
        pace: false,
        load: 0,
        repeat: 3,
        replay_json: None,
        margin: 10.0,
        compare_buffers: false,
    };
    while let Some(k) = it.next() {
        let mut val = || it.next().ok_or(format!("{k} needs a value"));
        match k.as_str() {
            "--config" => a.config = Some(val()?),
            "--pace" => a.pace = true,
            "--load" => a.load = val()?.parse().map_err(|_| "--load N")?,
            "--repeat" => a.repeat = val()?.parse().map_err(|_| "--repeat R")?,
            "--replay-json" => a.replay_json = Some(PathBuf::from(val()?)),
            "--margin" => a.margin = val()?.parse().map_err(|_| "--margin PCT")?,
            "--compare-buffers" => a.compare_buffers = true,
            _ => return Err(format!("unknown argument {k}\n{USAGE}")),
        }
    }
    Ok(a)
}

/// Busy threads emulating the game's CPU load: each streams over its own 32 MiB buffer
/// (cache and memory-bandwidth pressure) with some arithmetic.
struct Load {
    stop: Arc<AtomicBool>,
    threads: Vec<std::thread::JoinHandle<u64>>,
}

impl Load {
    fn start(n: usize) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let threads = (0..n)
            .map(|i| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut buf = vec![i as u64; 4 << 20];
                    let mut acc = 0u64;
                    let mut k = 0usize;
                    while !stop.load(Ordering::Relaxed) {
                        for _ in 0..4096 {
                            k = (k + 8) & (buf.len() - 1);
                            acc = acc.wrapping_mul(6364136223846793005).wrapping_add(buf[k]);
                            buf[k] = acc;
                        }
                    }
                    acc
                })
            })
            .collect();
        Self { stop, threads }
    }

    fn stop(self) {
        self.stop.store(true, Ordering::Relaxed);
        for t in self.threads {
            let _ = t.join();
        }
    }
}

fn runtime_config(user: Option<&str>) -> Result<Config, String> {
    let mut v: Value = match user {
        Some(s) => serde_json::from_str(s).map_err(|e| format!("--config: {e}"))?,
        None => Value::Object(Default::default()),
    };
    let o = v.as_object_mut().ok_or("--config must be a JSON object")?;
    for (k, d) in [
        ("log_frames", Value::Bool(true)),
        ("resync", Value::Bool(false)),
        ("report_seconds", Value::from(3600.0)),
        ("json_every", Value::from(1)),
    ] {
        o.entry(k).or_insert(d);
    }
    Config::from_json(v.to_string().as_bytes()).map_err(|e| e.to_string())
}

extern "C" fn nd_label(_: *const std::ffi::c_void, _: u64, _: u64, _: u32) -> i32 {
    0
}
extern "C" fn nd_write(_: *const std::ffi::c_void, _: u64, _: *const u8, _: usize) -> i32 {
    0
}
extern "C" fn nd_clock(_: *const std::ffi::c_void) -> u64 {
    0
}
extern "C" fn nd_flip(_: *const std::ffi::c_void, _: u32, _: u32, _: i32, _: u32, _: u64) {}
extern "C" fn nd_wait(_: *const std::ffi::c_void, _: i32, _: u64) -> i32 {
    1
}

/// Display buffers for offline live rendering: `PSVI_FFI_REPLAY_FLIP=idx=0xADDR:W:H:VKFORMAT,...`
/// (the trace has no video-out registration table; the golden `final.json` names the buffers).
fn flip_table() -> Vec<(i32, psvi_ffi::drive::FlipBuffer)> {
    let Ok(v) = std::env::var("PSVI_FFI_REPLAY_FLIP") else {
        return Vec::new();
    };
    v.split(',')
        .filter_map(|e| {
            let (i, rest) = e.split_once('=')?;
            let mut p = rest.split(':');
            let a = p.next()?;
            let address = u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()?;
            let width = p.next()?.parse().ok()?;
            let height = p.next()?.parse().ok()?;
            let vk_format = p.next()?.parse().ok()?;
            Some((
                i.parse().ok()?,
                psvi_ffi::drive::FlipBuffer {
                    size: 48,
                    vk_format,
                    address,
                    width,
                    height,
                    bytes_per_element: 4,
                    ..Default::default()
                },
            ))
        })
        .collect()
}

extern "C" fn nd_flip_buffer(
    ctx: *const std::ffi::c_void,
    _: u32,
    index: i32,
    out: *mut psvi_ffi::drive::FlipBuffer,
) -> i32 {
    if ctx.is_null() || out.is_null() {
        return 0;
    }
    // SAFETY: `ctx` is the leaked flip table of `null_drive` (lives for the process).
    #[allow(unsafe_code)]
    let t = unsafe { &*ctx.cast::<Vec<(i32, psvi_ffi::drive::FlipBuffer)>>() };
    match t.iter().find(|(i, _)| *i == index) {
        Some((_, b)) => {
            // SAFETY: `out` is a valid slot (drive table contract).
            #[allow(unsafe_code)]
            unsafe {
                *out = *b
            };
            1
        }
        None => 0,
    }
}

/// A drive host that drops every guest-visible effect (offline drive-mode cost).
fn null_drive(mem: Arc<psvi_ffi::memory::LiveMemory>) -> psvi_ffi::drive::DriveHost {
    use psvi_ffi::drive::{DRIVE_TABLE_VERSION, DriveVTable};
    let table: &'static Vec<(i32, psvi_ffi::drive::FlipBuffer)> = Box::leak(Box::new(flip_table()));
    let vt = DriveVTable {
        size: size_of::<DriveVTable>() as u32,
        version: DRIVE_TABLE_VERSION,
        ctx: (table as *const Vec<(i32, psvi_ffi::drive::FlipBuffer)>).cast(),
        write_label: nd_label,
        wake: None,
        write: nd_write,
        gpu_clock: nd_clock,
        interrupt: None,
        flip: nd_flip,
        wait_flip_done: nd_wait,
        flip_buffer: Some(nd_flip_buffer),
    };
    // SAFETY: the callbacks are plain functions callable from any thread forever.
    #[allow(unsafe_code)]
    unsafe {
        psvi_ffi::drive::DriveHost::new(vt, mem)
    }
}

/// One runtime pass over the trace; returns the frame statistics and the final JSON.
fn runtime_pass(
    trace: &Path,
    cfg: &Config,
    pace: bool,
    load: usize,
) -> Result<(Vec<FrameStat>, Value, f64), String> {
    let mut host = TraceHost::open(trace)?;
    // PSVI_FFI_REPLAY_CAPTURE=<capture dir>: pages the trace lacks come from the capture.
    if let Some(c) = std::env::var_os("PSVI_FFI_REPLAY_CAPTURE") {
        host = host.with_capture(std::path::Path::new(&c))?;
    }
    // PSVI_FFI_REPLAY_ECHO=1: every runtime log line also to stderr (live-rendering runs).
    let sink = LineSink {
        echo: std::env::var("PSVI_FFI_REPLAY_ECHO").as_deref() == Ok("1"),
        ..Default::default()
    };
    // SAFETY: `host` and `sink` outlive the runtime (it is shut down and dropped below).
    #[allow(unsafe_code)]
    let (mem, log) = unsafe { (host.memory(cfg.view), sink.log()) };
    let events = host.events();
    let times: Vec<u64> = host.trace.events().map(|e| e.time_ns).collect();
    let load = (load > 0).then(|| Load::start(load));
    let mem = Arc::new(mem);
    // `"mode": "drive"` in the config: the complete stage runs too, against a host that
    // accepts every write and drops it (the trace's memory is immutable).
    let drive = (cfg.mode == psvi_ffi::Mode::Drive).then(|| null_drive(mem.clone()));
    let rt = Runtime::start_with(cfg.clone(), mem, log, drive).map_err(|e| e.to_string())?;
    // Interface v5 census of direct-memory mappings from the capture (memory identity).
    if let Some(c) = std::env::var_os("PSVI_FFI_REPLAY_CAPTURE")
        && let Ok(cap) = psvi_capture::Capture::open(std::path::Path::new(&c))
    {
        let v: Vec<psvi_ffi::abi::PsviPhysRange> = cap
            .ranges()
            .iter()
            .filter(|r| r.kind.is_physical() && r.size > 0)
            .map(|r| psvi_ffi::abi::PsviPhysRange {
                va: r.start,
                len: r.size,
                phys: r.offset,
                prot: 0,
                memory_type: 0,
            })
            .collect();
        rt.intake().phys_census(v);
    }
    // Interface v5 records from the trace (the converter keeps a shader call's arguments as the
    // event payload): the live renderer takes them when it reaches each registration event.
    for e in host.trace.events() {
        if e.kind == psvi_ffi::abi::kind::SHADER && e.payload.len() >= 56 {
            let a = |i: usize| i64::from_le_bytes(e.payload[i * 8..i * 8 + 8].try_into().unwrap_or([0; 8]));
            rt.intake().preload_shader_record(psvi_ffi::abi::PsviShaderRecord {
                size: 48,
                shader_type: a(1) as u32,
                code_address: a(0) as u64,
                user_data: a(2) as u64,
                input_semantics: a(3) as u64,
                num_input_semantics: a(4) as u32,
                code_size_bytes: a(5) as u32,
                scratch_size_dwords: a(6) as u32,
                reserved: 0,
            });
        }
    }
    let t0 = Instant::now();
    let base = times.first().copied().unwrap_or(0);
    for (ev, t) in events.into_iter().zip(times) {
        if pace {
            let due = Duration::from_nanos(t.saturating_sub(base));
            let el = t0.elapsed();
            if due > el {
                std::thread::sleep(due - el);
            }
        }
        rt.intake().push_event(ev);
    }
    // Live rendering is slower than the replay feeds events: let the scan thread finish the
    // queue before the bounded shutdown (PSVI_FFI_REPLAY_DRAIN_S, default 900 s).
    let drain_s: u64 = std::env::var("PSVI_FFI_REPLAY_DRAIN_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(900);
    let td = Instant::now();
    while td.elapsed() < Duration::from_secs(drain_s) {
        let c = rt.counters();
        if c.events_processed >= c.events_enqueued {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    rt.shutdown();
    let wall = t0.elapsed().as_secs_f64();
    drop(rt);
    if let Some(l) = load {
        l.stop();
    }
    let lines = sink.take();
    let mut frames = Vec::new();
    let mut last = Value::Null;
    for l in &lines {
        if let Some(j) = l.strip_prefix("PSVI-FRAME ") {
            let v: Value = serde_json::from_str(j).map_err(|e| e.to_string())?;
            frames.push(frame_from_json(&v));
        } else if let Some(j) = l.strip_prefix("PSVI-JSON ") {
            last = serde_json::from_str(j).unwrap_or(Value::Null);
        }
    }
    let misses = host.take_misses();
    if !misses.is_empty() {
        eprintln!(
            "note: {} trace pages missing (first {:#x})",
            misses.len(),
            misses.first().copied().unwrap_or(0)
        );
    }
    Ok((frames, last, wall))
}

fn frame_from_json(v: &Value) -> FrameStat {
    let u = |k: &str| v[k].as_u64().unwrap_or(0);
    let p = &v["perf"];
    FrameStat {
        live_frame: u("live_frame"),
        t: v["t"].as_f64().unwrap_or(0.0),
        events: u("events"),
        releases: u("releases"),
        segments: u("segments"),
        packets: u("packets"),
        dwords: u("dwords"),
        ops: u("ops"),
        draws: u("draws"),
        dispatches: u("dispatches"),
        label_writes: u("label_writes"),
        drains: u("drains"),
        reg_writes: u("reg_writes"),
        seg_digest: v["seg_digest"].as_str().unwrap_or("").to_string(),
        perf: psvi_ffi::perf::PerfSample {
            instructions: p["instructions"].as_u64().unwrap_or(0),
            cycles: p["cycles"].as_u64().unwrap_or(0),
            l1d_misses: p["l1d_misses"].as_u64().unwrap_or(0),
            llc_misses: p["llc_misses"].as_u64().unwrap_or(0),
        },
        busy_ns: u("busy_ns"),
        cpu_ns: u("cpu_ns"),
        views: u("views"),
        reads: u("reads"),
        recorded: v["recorded"].as_bool().unwrap_or(false),
        engine: u("engine") as u8,
        view: v["view"].as_bool().unwrap_or(false),
        verify: v["verify"].as_bool().unwrap_or(false),
    }
}

/// Sums over frames: (ops, instructions, cycles, l1d, llc, busy ns, cpu ns, views, reads).
fn totals(f: &[FrameStat]) -> [f64; 9] {
    let mut t = [0f64; 9];
    for x in f {
        for (i, v) in [
            x.ops,
            x.perf.instructions,
            x.perf.cycles,
            x.perf.l1d_misses,
            x.perf.llc_misses,
            x.busy_ns,
            x.cpu_ns,
            x.views,
            x.reads,
        ]
        .into_iter()
        .enumerate()
        {
            t[i] += v as f64;
        }
    }
    t
}

fn summary(label: &str, f: &[FrameStat]) -> Option<f64> {
    let t = totals(f);
    if t[0] == 0.0 {
        println!("{label:<28} (no ops)");
        return None;
    }
    let o = t[0];
    println!(
        "{label:<28} frames {:>3}  ops/f {:>6.0}  instr/op {:>6.0}  cyc/op {:>6.0}  ipc {:.2}  l1d/op {:>5.2}  llc/op {:.3}  busy ns/op {:>5.0}  cpu ns/op {:>5.0}  views/op {:.2}  reads/op {:.2}",
        f.len(),
        o / f.len() as f64,
        t[1] / o,
        t[2] / o,
        if t[2] > 0.0 { t[1] / t[2] } else { 0.0 },
        t[3] / o,
        t[4] / o,
        t[5] / o,
        t[6] / o,
        t[7] / o,
        t[8] / o
    );
    Some(t[1] / o)
}

fn print_frames(f: &[FrameStat]) {
    for x in f {
        let o = x.ops.max(1) as f64;
        println!(
            "  frame {:>5} t={:>6.1} ev {:>5} ops {:>6} draws {:>5} disp {:>5} regw {:>7} seg {:>5} digest {} instr/op {:>6.0} cyc/op {:>6.0} busy ns/op {:>5.0}{}",
            x.live_frame,
            x.t,
            x.events,
            x.ops,
            x.draws,
            x.dispatches,
            x.reg_writes,
            x.segments,
            x.seg_digest,
            x.perf.instructions as f64 / o,
            x.perf.cycles as f64 / o,
            x.busy_ns as f64 / o,
            if x.recorded { " (recorded)" } else { "" }
        );
    }
}

fn cmd_run(a: &Args) -> Result<i32, String> {
    let mut cfg = runtime_config(a.config.as_deref())?;
    if a.compare_buffers {
        cfg.gold_buffers = Some(a.trace.clone());
    }
    for i in 0..a.repeat.max(1) {
        let (frames, last, wall) = runtime_pass(&a.trace, &cfg, a.pace, a.load)?;
        println!(
            "pass {i}: {} frames, wall {:.1} ms, wakes {}, parks {}, batches {}",
            frames.len(),
            wall * 1e3,
            last["wakes"],
            last["parks"],
            last["batches"]
        );
        if i == 0 {
            print_frames(&frames);
        }
        summary("  runtime replay", &frames);
    }
    Ok(0)
}

/// Per-frame identity data of the in-process backend replay (the replay server's path).
fn backend_frames(trace: &Path, bcfg: &Value) -> Result<(Vec<FrameStat>, String, Value), String> {
    let host = TraceHost::open(trace)?;
    let cfg =
        psvi_backend::Config::from_json(bcfg.to_string().as_bytes()).map_err(|e| e.to_string())?;
    // SAFETY: `host` outlives the backend (dropped at the end of this function, after it).
    #[allow(unsafe_code)]
    let mem = unsafe { psvi_backend::ffi::VtTimeline::new(host.vtable()) };
    let mut b = Backend::try_new(Box::new(mem), cfg).map_err(|e| e.to_string())?;
    let events = host.events();
    let mut out = Vec::new();
    for (i, f) in host.trace.frames().iter().enumerate() {
        let before = b.scan_counters().clone();
        b.feed(
            events[f.first_seq as usize..(f.end_seq as usize).min(events.len())]
                .iter()
                .copied(),
        );
        b.run().map_err(|e| e.to_string())?;
        let c = b.scan_counters().since(&before);
        let mut h = xxhash_rust::xxh3::Xxh3::new();
        for s in b.take_segments() {
            hash_segment(&mut h, &s);
        }
        out.push(FrameStat {
            live_frame: i as u64,
            events: f.end_seq - f.first_seq,
            releases: c.get(C::EvRelease),
            segments: c.get(C::Segments),
            packets: c.get(C::Packets),
            dwords: c.get(C::Dwords),
            ops: c.get(C::Draws) + c.get(C::Dispatches),
            draws: c.get(C::Draws),
            dispatches: c.get(C::Dispatches),
            label_writes: c.get(C::LabelWrites),
            drains: c.get(C::Drains),
            reg_writes: reg_writes(&c),
            seg_digest: format!("{:016x}", h.digest()),
            ..Default::default()
        });
    }
    let r = b.results();
    let counters = serde_json::to_value(&r.counters).unwrap_or(Value::Null);
    drop(b);
    Ok((out, r.digest, counters))
}

fn frames_of(v: &Value) -> Vec<FrameStat> {
    v.as_array()
        .map(|a| a.iter().map(frame_from_json).collect())
        .unwrap_or_default()
}

fn cmd_compare(a: &Args) -> Result<i32, String> {
    let live: Value = serde_json::from_slice(
        &std::fs::read(a.trace.join("live.json")).map_err(|e| format!("live.json: {e}"))?,
    )
    .map_err(|e| format!("live.json: {e}"))?;
    let live_rec = frames_of(&live["frames"]);
    let before = frames_of(&live["frames_before"]);
    let after = frames_of(&live["frames_after"]);
    let bcfg = live["backend_config"].clone();
    println!("trace {}: backend config {bcfg}", a.trace.display());

    // 1. Identity: the backend over the trace vs what the live pipeline reported.
    let (rep, digest, counters) = backend_frames(&a.trace, &bcfg)?;
    let mut bad = 0;
    println!("frame | live ops/draws/disp/regw/seg/digest | replay | identical");
    for (i, r) in rep.iter().enumerate() {
        let l = live_rec.get(i);
        let same = l.is_some_and(|l| {
            (
                l.ops,
                l.draws,
                l.dispatches,
                l.reg_writes,
                l.segments,
                l.packets,
                l.dwords,
            ) == (
                r.ops,
                r.draws,
                r.dispatches,
                r.reg_writes,
                r.segments,
                r.packets,
                r.dwords,
            ) && l.seg_digest == r.seg_digest
        });
        bad += usize::from(!same);
        let lf = |l: Option<&FrameStat>| {
            l.map_or("-".into(), |l| {
                format!(
                    "{}/{}/{}/{}/{}/{}",
                    l.ops, l.draws, l.dispatches, l.reg_writes, l.segments, l.seg_digest
                )
            })
        };
        println!(
            "  {i:>3} | {} | {} | {}",
            lf(l),
            lf(Some(r)),
            if same { "yes" } else { "NO" }
        );
    }
    if live_rec.len() != rep.len() {
        println!(
            "frame count differs: live {} vs trace {}",
            live_rec.len(),
            rep.len()
        );
        bad += 1;
    }
    let live_digest = live["end_digest"].as_str().unwrap_or("");
    let dig_ok = live_digest == digest;
    println!(
        "backend digest: live {live_digest} replay {digest}: {}",
        if dig_ok { "identical" } else { "DIFFERENT" }
    );
    if !dig_ok {
        bad += 1;
        if let (Some(lc), Some(rc)) = (live["end_counters"].as_object(), counters.as_object()) {
            for (k, v) in rc {
                if lc.get(k) != Some(v) {
                    println!("  counter {k}: live {:?} replay {v}", lc.get(k));
                }
            }
            for (k, v) in lc {
                if !rc.contains_key(k) {
                    println!("  counter {k}: live {v} replay -");
                }
            }
        }
    }
    if let Some(p) = &a.replay_json {
        let r: Value = serde_json::from_slice(&std::fs::read(p).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let d = r["digest"].as_str().unwrap_or("");
        let ok = d == digest;
        println!(
            "psvi-replay digest {d}: {}",
            if ok {
                "identical"
            } else {
                "DIFFERENT (backend build or config differs?)"
            }
        );
        bad += usize::from(!ok);
        if let Some(pf) = r["per_frame"].as_array() {
            let mut instr = 0f64;
            let mut ops = 0f64;
            for (i, f) in pf.iter().enumerate() {
                instr += f["instructions_median"].as_f64().unwrap_or(0.0);
                ops += rep.get(i).map_or(0, |x| x.ops) as f64;
            }
            if ops > 0.0 {
                println!(
                    "{:<28} instr/op {:>6.0} (median per frame; replay server, backend run only)",
                    "psvi-replay",
                    instr / ops
                );
            }
        }
    }

    // 2. Cost: the runtime over the trace vs the live frames.
    println!("instructions per op (live frames run with the config in live.json):");
    let live_rec_ipo = summary("live, recorded frames", &live_rec);
    let around: Vec<FrameStat> = before.iter().chain(after.iter()).cloned().collect();
    let live_ipo = summary("live, frames around", &around);
    let verify = bcfg["scan"]["hash_segments"].as_bool().unwrap_or(false)
        || bcfg["scan"]["self_containment"].as_bool().unwrap_or(false);
    let user = match a.config.as_deref() {
        Some(s) => s.to_string(),
        None => serde_json::json!({
            "verify": verify,
            "hash_segments": bcfg["scan"]["hash_segments"],
            "self_containment": bcfg["scan"]["self_containment"],
        })
        .to_string(),
    };
    let cfg = runtime_config(Some(&user))?;
    let mut best: Option<f64> = None;
    for _ in 0..a.repeat.max(1) {
        for pace in [false, true] {
            let (frames, _, _) = runtime_pass(&a.trace, &cfg, pace, a.load)?;
            let label = if pace {
                "runtime replay, paced"
            } else {
                "runtime replay, unpaced"
            };
            if let Some(v) = summary(label, &frames)
                && pace
            {
                best = Some(best.map_or(v, |b: f64| b.min(v)));
            }
        }
    }
    // The same frames with the recorder on, as live: serve-from-copy, page hashing, trace
    // writes. Live recorded frames did exactly this work, so this is the like-for-like
    // instruction comparison for those frames.
    let mut rerec: Option<f64> = None;
    let mut rerec_frames = Vec::new();
    for i in 0..a.repeat.max(1) {
        let scratch = a.trace.with_extension(format!("rerecord-{i}"));
        let _ = std::fs::remove_dir_all(&scratch);
        std::fs::create_dir_all(&scratch).map_err(|e| e.to_string())?;
        let mut c = cfg.clone();
        c.record_dir = Some(scratch.display().to_string());
        c.record_frames = live_rec.len().max(1);
        c.record_frames_at_start = live_rec.len().max(1);
        c.record_context_frames = 0;
        let (frames, _, _) = runtime_pass(&a.trace, &c, true, a.load)?;
        let _ = std::fs::remove_dir_all(&scratch);
        let rec: Vec<FrameStat> = frames.into_iter().filter(|f| f.recorded).collect();
        if let Some(v) = summary("runtime re-recording, paced", &rec) {
            rerec = Some(rerec.map_or(v, |b: f64| b.min(v)));
        }
        rerec_frames = rec;
    }
    if let (Some(l), Some(r)) = (live_rec_ipo, rerec) {
        let d = (l - r) / r * 100.0;
        println!(
            "live recorded frames vs runtime re-recording (same frames, same work): {l:.0} vs {r:.0} instr/op = {d:+.1}% ({} the {:.0}% margin)",
            if d.abs() <= a.margin {
                "within"
            } else {
                "OUTSIDE"
            },
            a.margin
        );
        for (i, (lf, rf)) in live_rec.iter().zip(&rerec_frames).enumerate() {
            let o = lf.ops.max(1) as f64;
            println!(
                "  frame {i}: live {:.0} replay {:.0} instr/op ({:+.1}%), cyc/op live {:.0} replay {:.0}",
                lf.perf.instructions as f64 / o,
                rf.perf.instructions as f64 / o,
                (lf.perf.instructions as f64 - rf.perf.instructions as f64)
                    / rf.perf.instructions.max(1) as f64
                    * 100.0,
                lf.perf.cycles as f64 / o,
                rf.perf.cycles as f64 / o
            );
        }
    }
    let mut code = if bad > 0 { 1 } else { 0 };
    if let (Some(l), Some(r)) = (live_ipo, best) {
        let d = (l - r) / r * 100.0;
        let ok = d.abs() <= a.margin;
        println!(
            "live (frames around) vs paced runtime replay: {l:.0} vs {r:.0} instr/op = {d:+.1}% ({} the {:.0}% margin)",
            if ok { "within" } else { "OUTSIDE" },
            a.margin
        );
        if !ok && code == 0 {
            code = 3;
        }
    }
    if let (Some(l), Some(r)) = (live_rec_ipo, best) {
        println!(
            "live recorded frames vs paced runtime replay: {l:.0} vs {r:.0} instr/op = {:+.1}% (recorded frames include the page copies)",
            (l - r) / r * 100.0
        );
    }
    println!(
        "identity: {}",
        if bad == 0 {
            "all identical".to_string()
        } else {
            format!("{bad} difference(s)")
        }
    );
    Ok(code)
}

fn main() {
    let a = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let r = match a.cmd.as_str() {
        "run" => cmd_run(&a),
        "compare" => cmd_compare(&a),
        _ => Err(USAGE.to_string()),
    };
    match r {
        Ok(c) => std::process::exit(c),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}
