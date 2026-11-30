//! The scan thread: blocks on the queue (no polling), feeds the backend pipeline in batches,
//! keeps per-frame and per-interval statistics, records traces on request.
//!
//! Frames here are delimited by graphics submits (the title submits once per frame): a batch
//! never spans one, so per-frame counters, segment digests and hardware counters are exact.

use crate::Config;
use crate::abi::PsviFfiCounters;
use crate::cputime::thread_cpu_ns;
use crate::engine::{self, Engine};
use crate::hist::Hist;
use crate::host::HostLog;
use crate::intake::{Intake, Msg};
use crate::memory::{CopyEveryRead, LiveMemory};
use crate::perf::{Perf, PerfSample};
use crate::record::Recorder;
use psvi_backend::Backend;
use psvi_backend::stages::SegmentSummary;
use psvi_host::{EventKind, IntakeEvent, MemError, MemoryTimeline};
use psvi_ir::{RegRef, RegSpace};
use psvi_scan::{C, Counters};
use serde::Serialize;
use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{Ordering, Ordering::Relaxed, fence};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Dwords of a released REWIND (2) plus the chaining INDIRECT_BUFFER after it (4).
pub const REWIND_AND_CHAIN_DWORDS: u32 = 6;
/// `origin` of a submit the observer synthesised to resume the chain at a release.
pub const ORIGIN_RESYNC: u32 = 1;

/// What the scan thread publishes for readers on other threads.
#[derive(Default)]
pub struct Published {
    pub counters: PsviFfiCounters,
    pub json: String,
}

pub struct Worker {
    pub cfg: Config,
    pub rx: Receiver<Msg>,
    pub intake: Arc<Intake>,
    pub mem: Arc<LiveMemory>,
    pub log: HostLog,
    pub published: Arc<Mutex<Published>>,
    /// Drive mode: the emulator's callbacks.
    pub drive: Option<Arc<crate::drive::DriveHost>>,
    #[cfg(any(target_os = "linux", windows))]
    pub coh: Option<Arc<crate::coh_audit::CohAudit>>,
    /// Drive mode with `PSVI_RENDER=1`: the live renderer's settings and its device.
    #[cfg(feature = "render")]
    pub render: Option<(crate::render::RenderConfig, Arc<psvi_vk::Context>)>,
}

/// The backend owns its memory as a box; this shares the live adapter with the worker.
struct SharedMem(Arc<LiveMemory>);

impl MemoryTimeline for SharedMem {
    #[inline]
    fn read_at(&self, seq: u64, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        self.0.read_at(seq, addr, out)
    }
    #[inline]
    fn view_at(&self, seq: u64, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        self.0.view_at(seq, addr, len)
    }
}

enum Pipe {
    Backend(Box<Backend<'static>>),
    Legacy(Box<Engine>),
}

/// Statistics of one frame (graphics submit to graphics submit).
#[derive(Clone, Debug, Default, Serialize)]
pub struct FrameStat {
    pub live_frame: u64,
    pub t: f64,
    pub events: u64,
    pub releases: u64,
    pub segments: u64,
    pub packets: u64,
    pub dwords: u64,
    pub ops: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub label_writes: u64,
    pub drains: u64,
    /// Register writes (direct + indirect + user data, all files).
    pub reg_writes: u64,
    /// xxh3 over the frame's segment summaries (without event sequence numbers).
    pub seg_digest: String,
    pub perf: PerfSample,
    pub busy_ns: u64,
    pub cpu_ns: u64,
    pub views: u64,
    pub reads: u64,
    pub recorded: bool,
    pub engine: u8,
    pub view: bool,
    pub verify: bool,
}

/// Start-of-frame marks.
struct FrameMark {
    counters: Counters,
    perf: PerfSample,
    busy_ns: u64,
    cpu_ns: u64,
    events: u64,
    views: u64,
    reads: u64,
    digest: xxhash_rust::xxh3::Xxh3,
    t: f64,
}

/// A calibration capture around a recording: frames before, recorded, after.
struct Capture {
    before: Vec<FrameStat>,
    recorded: Vec<FrameStat>,
    after: Vec<FrameStat>,
    after_wanted: usize,
    end_digest: String,
    end_counters: BTreeMap<String, u64>,
    finish: serde_json::Value,
    /// The recording is still running (the recorder itself is attached to the memory).
    recording: bool,
    dir: std::path::PathBuf,
}

/// Cumulative statistics of the run.
#[derive(Clone, Debug, Default)]
struct Stats {
    processed: u64,
    invalid: u64,
    scan_errors: u64,
    resyncs: u64,
    resets: u64,
    busy_ns: u64,
    batches: u64,
    parks: u64,
    unmatched_in_batch: u64,
    rbw_segments: u64,
    lag_us: Hist,
}

/// Per-interval baseline.
#[derive(Default)]
struct Mark {
    counters: Counters,
    stats: Stats,
    cpu_ns: u64,
    perf: PerfSample,
    hook_samples: u64,
    hook_ns: u64,
    wakes: u64,
    views: u64,
    reads: u64,
    at_s: f64,
}

struct Run<'r> {
    pipe: Pipe,
    /// Counters of pipelines replaced by a reset.
    retired: Counters,
    engine: u8,
    verify: bool,
    batch_max: usize,
    start: Instant,
    cpu0: u64,
    perf: Option<Perf>,
    stats: Stats,
    depth_max: u64,
    lag_max_interval: u64,
    last: Mark,
    reports: u64,
    rbw: BTreeMap<RegRef, u64>,
    rbw_interval: BTreeMap<RegRef, u64>,
    /// After a reset, until a graphics submit was scanned: one event per step, resync checks.
    resync_watch: bool,
    frames: u64,
    frame: Option<FrameMark>,
    ring: VecDeque<FrameStat>,
    record_armed: usize,
    records: u64,
    capture: Option<Capture>,
    /// Drive mode: resolve + complete after each scanned batch.
    drive: Option<crate::drive_run::DriveRun<'r>>,
    affinity: crate::affinity::Affinity,
    /// Coherence audit: the chunk pool was found and sent.
    pool_sent: bool,
}

fn reg_name(r: &RegRef) -> String {
    let s = match r.space {
        RegSpace::Context => "cx",
        RegSpace::Sh => "sh",
        RegSpace::Uconfig => "uc",
    };
    format!("{s}:{:#06x}", r.offset)
}

fn per(x: u64, n: u64) -> f64 {
    if n == 0 {
        x as f64
    } else {
        x as f64 / n as f64
    }
}

pub fn reg_writes(c: &Counters) -> u64 {
    [
        C::RegCxDirect,
        C::RegCxIndirect,
        C::RegShDirect,
        C::RegShIndirect,
        C::RegUcDirect,
        C::RegUcIndirect,
        C::RegShUserData,
    ]
    .iter()
    .map(|k| c.get(*k))
    .sum()
}

fn is_frame_start(ev: &IntakeEvent) -> bool {
    ev.event_kind() == EventKind::Submit
}

pub fn hash_segment(h: &mut xxhash_rust::xxh3::Xxh3, s: &SegmentSummary) {
    for v in [
        u64::from(s.seq),
        u64::from(s.queue),
        s.addr,
        u64::from(s.packets),
        u64::from(s.dwords),
        u64::from(s.ops),
        u64::from(s.draws),
        u64::from(s.dispatches),
        s.reg_hashes.cx,
        s.reg_hashes.sh,
        s.reg_hashes.uc,
        s.reg_hashes.written,
        s.read_before_write.len() as u64,
    ] {
        h.update(&v.to_le_bytes());
    }
    h.update(format!("{:?}{:?}{:?}", s.start, s.end, s.label).as_bytes());
}

impl Worker {
    fn backend_config(&self, verify: bool) -> psvi_backend::Config {
        let mut c = psvi_backend::Config {
            segments: true,
            ..Default::default()
        };
        c.scan.hash_segments = verify && self.cfg.hash_segments;
        c.scan.self_containment = verify && self.cfg.self_containment;
        // Drive mode: the full outputs feed resolve and complete.
        c.scan.full_outputs = self.drive.is_some();
        c
    }

    fn new_pipe(&self, engine: u8, verify: bool) -> Pipe {
        if engine == 1 {
            Pipe::Legacy(Box::new(Engine::new(psvi_scan::ScanConfig {
                hash_segments: verify && self.cfg.hash_segments,
                self_containment: verify && self.cfg.self_containment,
                ..Default::default()
            })))
        } else {
            Pipe::Backend(Box::new(Backend::new(
                Box::new(SharedMem(self.mem.clone())),
                self.backend_config(verify),
            )))
        }
    }

    pub fn run(self) {
        let _ = self.intake.consumer.set(std::thread::current());
        #[cfg(feature = "render")]
        if let (Some(host), Some((rc, ctx))) = (self.drive.clone(), self.render.clone()) {
            // Live rendering: the device scope, the compile service, the walker guard and the
            // renderer live on this thread's stack for the whole loop.
            let r = crate::live::with_live(
                &rc,
                &ctx,
                host,
                self.intake.clone(),
                self.mem.clone(),
                self.log,
                |side| self.run_loop(side),
            );
            if let Err(e) = r {
                // Setup failed after the preflight passed: the title must not run unrendered
                // without saying so (fail loud, REVIEW-2 D5).
                let msg = format!("live rendering setup failed: {e}");
                self.log.line(&format!("PSVI-FATAL {msg}"));
                self.intake.set_fatal(msg);
            }
            return;
        }
        self.run_loop(None);
    }

    fn run_loop<'r>(&self, render: Option<Box<dyn crate::drive_run::RenderSide + 'r>>) {
        let perf = if self.cfg.perf { Perf::new() } else { None };
        let drive_mode = self.drive.is_some();
        // Drive mode: always the backend pipeline; verification outputs only if asked for.
        let engine = if drive_mode { 0 } else { self.cfg.engine };
        let verify = self.cfg.verify && !drive_mode;
        let mut r = Run {
            pipe: self.new_pipe(engine, verify),
            retired: Counters::default(),
            engine,
            verify,
            // Drive mode: small batches, so completion (labels) follows the scan closely.
            batch_max: if drive_mode {
                self.cfg.batch_max.clamp(1, self.cfg.drive_batch_max.max(1))
            } else {
                self.cfg.batch_max.max(1)
            },
            start: Instant::now(),
            cpu0: thread_cpu_ns().unwrap_or(0),
            perf,
            stats: Stats::default(),
            depth_max: 0,
            lag_max_interval: 0,
            last: Mark::default(),
            reports: 0,
            rbw: BTreeMap::new(),
            rbw_interval: BTreeMap::new(),
            resync_watch: true,
            frames: 0,
            frame: None,
            ring: VecDeque::new(),
            record_armed: self.cfg.record_frames_at_start,
            records: 0,
            capture: None,
            affinity: crate::affinity::Affinity::new(self.cfg.affinity),
            pool_sent: false,
            drive: self.drive.as_ref().map(|h| {
                let d = crate::drive_run::DriveRun::new(
                    h.clone(),
                    self.intake.gate.clone(),
                    self.cfg.complete.clone(),
                );
                match render {
                    Some(side) => d.with_render(side),
                    None => d,
                }
            }),
        };
        if drive_mode {
            let rendering = r.drive.as_ref().is_some_and(|d| d.rendering());
            self.log.line(if rendering {
                "PSVI: drive mode: PSVI completes the title's command stream and RENDERS it (PSVI_RENDER=1)"
            } else {
                "PSVI: drive mode: PSVI completes the title's command stream (null rendering)"
            });
        }
        r.last.perf = r.perf.as_ref().map(Perf::read).unwrap_or_default();
        let interval = Duration::from_secs_f64(self.cfg.report_seconds.max(0.5));
        let mut next_report = Instant::now() + interval;
        let mut held: Option<Msg> = None;
        let mut batch: Vec<(IntakeEvent, Instant)> = Vec::with_capacity(r.batch_max);
        loop {
            let m = match held.take() {
                Some(m) => m,
                None => match self.next_blocking(&mut r, &mut next_report, interval) {
                    Some(m) => m,
                    None => break,
                },
            };
            match m {
                Msg::Event { ev, .. } if ev.kind == crate::abi::kind::MEM_EVENT => {
                    self.mem_event(&mut r, &ev);
                }
                Msg::Event { ev, at } => {
                    let depth = self.intake.pending();
                    r.depth_max = r.depth_max.max(depth);
                    if is_frame_start(&ev) {
                        self.frame_boundary(&mut r);
                    }
                    let suspend = ev.event_kind() == EventKind::SuspendPoint;
                    batch.push((ev, at));
                    // Drive mode: a suspend point ends its batch (its marker follows the
                    // segments of the events before it).
                    if !self.single_step(&r) && !(drive_mode && suspend) {
                        while batch.len() < r.batch_max {
                            match self.rx.try_recv() {
                                Ok(Msg::Event { ev, .. })
                                    if ev.kind == crate::abi::kind::MEM_EVENT =>
                                {
                                    // In stream order: before the suspend point that ends
                                    // this batch (whose Tick is sent when it is processed).
                                    self.mem_event(&mut r, &ev);
                                }
                                Ok(Msg::Event { ev, at }) if !is_frame_start(&ev) => {
                                    let sp = ev.event_kind() == EventKind::SuspendPoint;
                                    batch.push((ev, at));
                                    if drive_mode && sp {
                                        break;
                                    }
                                }
                                Ok(other) => {
                                    held = Some(other);
                                    break;
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    self.process(&mut r, &mut batch);
                    if Instant::now() >= next_report {
                        self.report(&mut r, false);
                        next_report += interval;
                    }
                }
                Msg::Reset => self.reset(&mut r),
                Msg::Option { name, value } => self.set_option(&mut r, &name, value),
                Msg::Stop => break,
            }
        }
        // Close the running frame (a trace's last frame has no submit after it).
        self.close_frame(&mut r);
        if let Some(c) = r.capture.take() {
            self.finish_capture(&mut r, c, "shutdown");
        }
        self.report(&mut r, true);
    }

    /// Takes the next message, parking while the queue is empty (reports are due on time).
    fn next_blocking(
        &self,
        r: &mut Run,
        next_report: &mut Instant,
        interval: Duration,
    ) -> Option<Msg> {
        loop {
            match self.rx.try_recv() {
                Ok(m) => return Some(m),
                Err(TryRecvError::Disconnected) => return None,
                Err(TryRecvError::Empty) => {}
            }
            if let Some(d) = r.drive.as_mut()
                && let Some(w) = d.watchdog()
            {
                self.log.line(&w);
            }
            // Live rendering, queue empty: submit what the renderer holds, then wait (bounded)
            // for the GPU work the FIFO head's host ops are gated on.
            if let Some(d) = r.drive.as_mut()
                && d.rendering()
            {
                d.pump(true, false);
                if d.gpu_wait_value().is_some() {
                    d.wait_gpu(Duration::from_millis(2));
                    d.pump(true, false);
                    if Instant::now() >= *next_report {
                        self.report(r, false);
                        *next_report += interval;
                    }
                    continue;
                }
            }
            let now = Instant::now();
            if now >= *next_report {
                self.report(r, false);
                *next_report += interval;
                continue;
            }
            self.intake.parked.store(true, Ordering::SeqCst);
            fence(Ordering::SeqCst);
            match self.rx.try_recv() {
                Ok(m) => {
                    self.intake.parked.store(false, Relaxed);
                    return Some(m);
                }
                Err(TryRecvError::Disconnected) => return None,
                Err(TryRecvError::Empty) => {}
            }
            let mut limit = next_report.saturating_duration_since(now);
            let blocked = r.drive.as_ref().and_then(|d| d.park_limit());
            if let Some(b) = blocked {
                limit = limit.min(b);
            }
            let t = Instant::now();
            std::thread::park_timeout(limit);
            self.intake.parked.store(false, Relaxed);
            r.stats.parks += 1;
            if blocked.is_some()
                && let Some(d) = r.drive.as_mut()
            {
                // Retry the blocked head: woken by an event, or the back-off ran out.
                let by_timer = t.elapsed() >= limit;
                d.pump(true, by_timer);
            }
        }
    }

    fn single_step(&self, r: &Run) -> bool {
        r.resync_watch || self.mem.recording() || matches!(r.pipe, Pipe::Legacy(_))
    }

    fn counters(&self, r: &Run) -> Counters {
        let mut c = r.retired.clone();
        let cur = match &r.pipe {
            Pipe::Backend(b) => b.scan_counters().clone(),
            Pipe::Legacy(e) => e.stats().counters,
        };
        engine::add_counters(&mut c, &cur);
        c
    }

    fn unmatched(r: &Run) -> u64 {
        match &r.pipe {
            Pipe::Backend(b) => b.scan_counters().get(C::ReleasesUnmatched),
            Pipe::Legacy(_) => 0,
        }
    }

    /// Replaces the pipeline with a fresh one (scan state starts over; counters accumulate).
    fn reset(&self, r: &mut Run) {
        let cur = match &r.pipe {
            Pipe::Backend(b) => b.scan_counters().clone(),
            Pipe::Legacy(e) => e.stats().counters,
        };
        engine::add_counters(&mut r.retired, &cur);
        r.pipe = self.new_pipe(r.engine, r.verify);
        r.stats.resets += 1;
        r.resync_watch = true;
        // The frame's counter baseline belonged to the old pipeline.
        if r.frame.is_some() {
            r.frame = Some(self.mark(r));
        }
    }

    fn set_option(&self, r: &mut Run, name: &str, value: i64) {
        match name {
            "view" => self.mem.view_on.store(value != 0, Relaxed),
            "engine" => {
                let e = u8::from(value == 1);
                if e != r.engine {
                    r.engine = e;
                    self.reset(r);
                }
            }
            "verify" => {
                if (value != 0) != r.verify {
                    r.verify = value != 0;
                    self.reset(r);
                }
            }
            "record" => {
                if value > 0 && r.capture.is_none() {
                    r.record_armed = self.cfg.record_frames.max(1);
                }
            }
            "wake_min" => self
                .intake
                .wake_min_pending
                .store(value.max(1) as u64, Relaxed),
            "batch" => r.batch_max = value.clamp(1, 1 << 16) as usize,
            "reset" => self.reset(r),
            "affinity" => {
                r.affinity.on = value != 0;
                self.place(r);
            }
            #[cfg(any(target_os = "linux", windows))]
            "coherence" => {
                if let Some(c) = &self.coh {
                    c.send(crate::coh_audit::CohMsg::Mode(value.clamp(0, 4) as u8));
                }
            }
            #[cfg(any(target_os = "linux", windows))]
            "coh_e" => {
                if let Some(c) = &self.coh {
                    c.send(crate::coh_audit::CohMsg::ClassE(value != 0));
                }
            }
            _ => {}
        }
        self.log.line(&format!(
            "PSVI: option {name}={value} (engine={} verify={} view={} batch={})",
            r.engine,
            u8::from(r.verify),
            u8::from(self.mem.view_on.load(Relaxed)),
            r.batch_max
        ));
    }

    /// The title's command-chunk pool (base, bytes) from its globals, once set.
    #[cfg(any(target_os = "linux", windows))]
    fn read_pool(&self) -> Option<(u64, u64)> {
        use psvi_title::{POOL_GLOBALS as G, guest};
        let rd = |a: u64, n: usize| {
            let mut b = [0u8; 8];
            self.mem.read_at(0, guest(a), &mut b[..n]).ok()?;
            Some(u64::from_le_bytes(b))
        };
        let base = rd(G.base, 8)?;
        let total = rd(G.total_u64, 8)?;
        let count = rd(G.count_u32, 4)?;
        let size = rd(G.chunk_size_u32, 4)?;
        let bytes = if total != 0 { total } else { count * size };
        (base != 0 && bytes != 0 && bytes < (1 << 32)).then_some((base, bytes))
    }

    /// The title's bindless descriptor pools (base, slot bytes, count), read from their globals.
    fn read_descriptor_pools(&self) -> Vec<(u64, u32, u32)> {
        use psvi_title::{BUFFER_DESCRIPTOR_POOL, TEXTURE_DESCRIPTOR_POOL, guest};
        let rd = |a: u64, n: usize| {
            let mut b = [0u8; 8];
            self.mem.read_at(0, guest(a), &mut b[..n]).ok()?;
            Some(u64::from_le_bytes(b))
        };
        let mut v = Vec::new();
        for (g, want) in [(TEXTURE_DESCRIPTOR_POOL, 32u64), (BUFFER_DESCRIPTOR_POOL, 16)] {
            if let (Some(base), Some(el), Some(n)) =
                (rd(g.base_u64, 8), rd(g.element_u32, 4), rd(g.count_u32, 4))
                && base != 0
                && base % 8 == 0
                && el == want
                && n > 0
                && n <= 1 << 20
            {
                v.push((base, el as u32, n as u32));
            }
        }
        self.log.line(&format!("PSVI: descriptor pools {v:x?}"));
        v
    }

    /// Applies the placement policy to this (the scan) thread and logs it.
    fn place(&self, r: &mut Run) {
        let p = r.affinity.apply(&["psvi-"]);
        let t = r.start.elapsed().as_secs_f64();
        match p {
            Some(p) => self.log.line(&format!(
                "PSVI-AFF t={t:.1} on=1 cpus={:?} chosen_core_game_ms={:.0} busiest_core_game_ms={:.0} threads={}",
                p.cpus, p.chosen_load_ms, p.max_load_ms, p.threads_seen
            )),
            None => self.log.line(&format!("PSVI-AFF t={t:.1} on={}", u8::from(r.affinity.on))),
        }
    }

    fn mark(&self, r: &Run) -> FrameMark {
        FrameMark {
            counters: match &r.pipe {
                Pipe::Backend(b) => b.scan_counters().clone(),
                Pipe::Legacy(e) => e.stats().counters,
            },
            perf: r.perf.as_ref().map(Perf::read).unwrap_or_default(),
            busy_ns: r.stats.busy_ns,
            cpu_ns: thread_cpu_ns().unwrap_or(0),
            events: r.stats.processed,
            views: self.mem.counts.views.get(),
            reads: self.mem.counts.reads.get(),
            digest: xxhash_rust::xxh3::Xxh3::new(),
            t: r.start.elapsed().as_secs_f64(),
        }
    }

    /// Closes the running frame and opens the next one (before its graphics submit is
    /// scanned). Starts and stops recordings here, so recorded traces begin at a frame.
    fn frame_boundary(&self, r: &mut Run) {
        self.close_frame(r);
        r.frames += 1;
        // Recording: start, next frame, or stop.
        if self.mem.recording() {
            let live_frame = r.frames;
            let done = self
                .mem
                .with_recorder(|rec| {
                    rec.frame_boundary(live_frame);
                    rec.done()
                })
                .unwrap_or(true);
            if done
                && let Some(end) = self.stop_recording(r)
                && let Some(c) = r.capture.as_mut()
            {
                c.apply(end);
            }
        } else if r.record_armed > 0 && r.capture.is_none() {
            let n = std::mem::take(&mut r.record_armed);
            self.start_recording(r, n);
        }
        r.frame = Some(self.mark(r));
    }

    /// Closes the running frame's statistics, if one runs.
    fn close_frame(&self, r: &mut Run) {
        if let Some(m) = r.frame.take() {
            let now = match &r.pipe {
                Pipe::Backend(b) => b.scan_counters().clone(),
                Pipe::Legacy(e) => e.stats().counters,
            };
            let c = now.since(&m.counters);
            let p = r.perf.as_ref().map(Perf::read).unwrap_or_default();
            let fs = FrameStat {
                live_frame: r.frames,
                t: m.t,
                events: r.stats.processed - m.events,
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
                seg_digest: format!("{:016x}", m.digest.digest()),
                perf: p.since(&m.perf),
                busy_ns: r.stats.busy_ns - m.busy_ns,
                cpu_ns: thread_cpu_ns().unwrap_or(0).saturating_sub(m.cpu_ns),
                views: self.mem.counts.views.get() - m.views,
                reads: self.mem.counts.reads.get() - m.reads,
                recorded: self.mem.recording(),
                engine: r.engine,
                view: self.mem.view_on.load(Relaxed),
                verify: r.verify,
            };
            self.frame_done(r, fs);
        }
    }

    fn frame_done(&self, r: &mut Run, fs: FrameStat) {
        if self.cfg.log_frames {
            self.log.line(&format!(
                "PSVI-FRAME {}",
                serde_json::to_string(&fs).unwrap_or_default()
            ));
        }
        let ctx = self.cfg.record_context_frames;
        if let Some(c) = r.capture.as_mut() {
            if fs.recorded {
                c.recorded.push(fs.clone());
            } else if !c.recording {
                c.after.push(fs.clone());
            }
        }
        let finished = r
            .capture
            .as_ref()
            .is_some_and(|c| !c.recording && c.after.len() >= c.after_wanted);
        if finished && let Some(c) = r.capture.take() {
            self.finish_capture(r, c, "done");
        }
        r.ring.push_back(fs);
        while r.ring.len() > ctx {
            r.ring.pop_front();
        }
    }

    fn start_recording(&self, r: &mut Run, frames: usize) {
        let Some(base) = self.cfg.record_dir.as_deref() else {
            self.log
                .line("PSVI: record requested but no record_dir configured");
            return;
        };
        r.records += 1;
        let t = r.start.elapsed().as_secs_f64();
        let dir = std::path::Path::new(base).join(format!(
            "{}-{:02}-t{:03.0}",
            self.cfg.record_prefix, r.records, t
        ));
        // A fresh pipeline: the trace starts from an empty scan state, like its replay.
        if !matches!(r.pipe, Pipe::Backend(_)) {
            r.engine = 0;
        }
        self.reset(r);
        let notes = format!(
            "live recording by psvi-ffi: {frames} frames from live frame {}, t={t:.1}s; backend config {}",
            r.frames,
            serde_json::to_string(&self.backend_config(r.verify)).unwrap_or_default()
        );
        match Recorder::create(dir.clone(), frames, &notes) {
            Ok(mut rec) => {
                rec.frame_boundary(r.frames);
                self.mem.attach(rec);
                self.log.line(&format!(
                    "PSVI: recording {frames} frames to {} (live frame {}, t={t:.1})",
                    dir.display(),
                    r.frames
                ));
                r.capture = Some(Capture {
                    before: r.ring.iter().cloned().collect(),
                    recorded: Vec::new(),
                    after: Vec::new(),
                    after_wanted: self.cfg.record_context_frames,
                    end_digest: String::new(),
                    end_counters: BTreeMap::new(),
                    finish: serde_json::Value::Null,
                    recording: true,
                    dir,
                });
            }
            Err(e) => self
                .log
                .line(&format!("PSVI: cannot record to {}: {e}", dir.display())),
        }
    }

    /// Detaches and finishes the recorder; returns what the capture keeps.
    fn stop_recording(&self, r: &mut Run) -> Option<RecordingEnd> {
        let mut rec = self.mem.detach()?;
        let res = rec.finish();
        let (digest, counters) = match &r.pipe {
            Pipe::Backend(b) => {
                let res = b.results();
                (res.digest, res.counters)
            }
            Pipe::Legacy(_) => (String::new(), BTreeMap::new()),
        };
        let line = format!(
            "PSVI: recording {} finished: {} frames, {:?}, {:?}, error {:?}, digest {digest}",
            rec.dir.display(),
            rec.frames.len(),
            rec.stats,
            res,
            rec.error
        );
        self.log.line(&line);
        // The live frame stats of the recording's last frame are closed at this boundary
        // already; the frames after it run on the normal path again.
        let _ = r;
        Some(RecordingEnd {
            digest,
            counters,
            finish: serde_json::json!({
                "frames": rec.frames.len(),
                "live_frame0": rec.live_frame0,
                "stats": rec.stats,
                "write": res.as_ref().map(|s| format!("{s:?}")).unwrap_or_else(|e| e.clone()),
                "error": rec.error,
            }),
        })
    }

    fn finish_capture(&self, r: &mut Run, mut c: Capture, why: &str) {
        if c.recording
            && let Some(end) = self.stop_recording(r)
        {
            c.apply(end);
        }
        let v = serde_json::json!({
            "why": why,
            "backend_config": self.backend_config(r.verify),
            "end_digest": c.end_digest,
            "end_counters": c.end_counters,
            "recording": c.finish,
            "frames_before": c.before,
            "frames": c.recorded,
            "frames_after": c.after,
        });
        let path = c.dir.join("live.json");
        match std::fs::write(&path, v.to_string()) {
            Ok(()) => self.log.line(&format!("PSVI: wrote {}", path.display())),
            Err(e) => self
                .log
                .line(&format!("PSVI: cannot write {}: {e}", path.display())),
        }
    }

    /// Runs one batch through the pipeline (see the module comment for batching rules).
    /// A guest memory event from the ordered stream (interface v4): to the coherence thread.
    fn mem_event(&self, r: &mut Run, ev: &IntakeEvent) {
        #[cfg(any(target_os = "linux", windows))]
        if let Some(c) = &self.coh {
            c.send(crate::coh_audit::CohMsg::Mem(
                u32::from(ev.queue),
                ev.addr,
                ev.dwords,
            ));
        }
        let _ = ev;
        r.stats.processed += 1;
        self.intake.processed.store(r.stats.processed, Relaxed);
        self.intake.space_freed();
    }

    /// Drive mode: an error that loses labels is fatal (REVIEW-2 D5): recorded once with the
    /// event the scan thread was on, logged, and polled by the emulator (`psvi_ffi_fatal`).
    fn fail(&self, r: &Run, what: &str) {
        if r.drive.is_none() {
            return;
        }
        let msg = format!(
            "{what} at {} (t={:.1} s)",
            self.intake.last_event(),
            r.start.elapsed().as_secs_f64()
        );
        if self.intake.set_fatal(msg.clone()) {
            self.log.line(&format!("PSVI-FATAL {msg}"));
        }
    }

    fn process(&self, r: &mut Run, batch: &mut Vec<(IntakeEvent, Instant)>) {
        let t = Instant::now();
        let n = batch.len() as u64;
        self.intake.space_freed();
        if let Some((ev, _)) = batch.last() {
            self.intake.last_seq.store(ev.seq, Relaxed);
            self.intake.last_kind.store(u64::from(ev.kind), Relaxed);
            self.intake.last_addr.store(ev.addr, Relaxed);
        }
        r.stats.batches += 1;
        let mut segs: Vec<SegmentSummary> = Vec::new();
        match &mut r.pipe {
            Pipe::Legacy(e) => {
                for (ev, at) in batch.iter() {
                    e.process(ev, *at, &CopyEveryRead(&self.mem, ev.seq));
                }
            }
            Pipe::Backend(_) => {
                if self.single_step(r) {
                    for (ev, at) in batch.iter() {
                        self.step_one(r, *ev, *at, &mut segs);
                    }
                } else {
                    let before = Self::unmatched(r);
                    if let Pipe::Backend(b) = &mut r.pipe {
                        b.feed(batch.iter().map(|(e, _)| *e));
                        if let Err(e) = b.run() {
                            r.stats.scan_errors += 1;
                            self.fail(r, &format!("scan error {e:?}"));
                        }
                        if let Pipe::Backend(b) = &mut r.pipe {
                            segs = b.take_segments();
                        }
                    }
                    if Self::unmatched(r) > before {
                        self.fail(r, "release no walk waited for (labels lost)");
                        // Rare: resynchronise one event at a time from now on.
                        r.stats.unmatched_in_batch += 1;
                        r.resync_watch = true;
                    }
                }
            }
        }
        if let (Some(d), Pipe::Backend(b)) = (r.drive.as_mut(), &mut r.pipe) {
            let outs = b.take_outputs();
            let first = batch.first().map_or_else(Instant::now, |(_, at)| *at);
            if d.rendering() {
                // Registrations of this batch before its segments (registration is additive).
                for (e, _) in batch.iter() {
                    if e.event_kind() == EventKind::ShaderRegistration {
                        let rec = self.intake.shader_record_of(e.addr).unwrap_or(
                            crate::abi::PsviShaderRecord {
                                size: 48,
                                shader_type: u32::from(e.queue),
                                code_address: e.addr,
                                code_size_bytes: e.aux as u32,
                                ..Default::default()
                            },
                        );
                        d.shader(rec);
                    }
                }
            }
            d.push_segments(outs, first);
            let frame_end = batch
                .iter()
                .any(|(e, _)| e.event_kind() == EventKind::SuspendPoint);
            if frame_end {
                d.push_suspend();
            }
            d.pump(self.intake.pending() == 0, false);
            #[cfg(any(target_os = "linux", windows))]
            if let Some(c) = &self.coh {
                for (e, _) in batch.iter() {
                    if e.event_kind() == EventKind::ShaderRegistration {
                        c.send(crate::coh_audit::CohMsg::Shader(e.addr, e.aux));
                    }
                }
                if frame_end {
                    if !r.pool_sent && let Some((a, n)) = self.read_pool() {
                        // The descriptor pools are created by the same device init.
                        c.send(crate::coh_audit::CohMsg::Tables(self.read_descriptor_pools()));
                        c.send(crate::coh_audit::CohMsg::Pool(a, n));
                        r.pool_sent = true;
                    }
                    c.send(crate::coh_audit::CohMsg::Tick);
                }
            }
        }
        r.stats.busy_ns += t.elapsed().as_nanos() as u64;
        r.stats.processed += n;
        self.intake.processed.store(r.stats.processed, Relaxed);
        for (ev, at) in batch.iter() {
            if ev.exposes_commands() {
                let us = at.elapsed().as_micros() as u64;
                r.stats.lag_us.add(us);
                r.lag_max_interval = r.lag_max_interval.max(us);
            }
        }
        if let Some(m) = r.frame.as_mut() {
            for s in &segs {
                hash_segment(&mut m.digest, s);
            }
        }
        for s in &segs {
            if !s.read_before_write.is_empty() {
                r.stats.rbw_segments += 1;
                for reg in &s.read_before_write {
                    *r.rbw.entry(*reg).or_default() += 1;
                    *r.rbw_interval.entry(*reg).or_default() += 1;
                }
            }
        }
        if let Pipe::Legacy(e) = &mut r.pipe {
            for (reg, n) in e.take_read_before_write() {
                *r.rbw.entry(reg).or_default() += n;
                *r.rbw_interval.entry(reg).or_default() += n;
            }
        }
        batch.clear();
    }

    /// One event through the backend, with recording and resync.
    fn step_one(
        &self,
        r: &mut Run,
        mut ev: IntakeEvent,
        at: Instant,
        segs: &mut Vec<SegmentSummary>,
    ) {
        let Pipe::Backend(_) = &r.pipe else {
            return;
        };
        // Enqueue time (the hook's moment), so a paced replay reproduces the arrival pattern.
        let time_ns = at.saturating_duration_since(r.start).as_nanos() as u64;
        if self.mem.recording()
            && let Some(seq) = self.mem.with_recorder(|rec| rec.begin_event(&ev, time_ns))
        {
            ev.seq = seq;
        }
        let before = Self::unmatched(r);
        if let Pipe::Backend(b) = &mut r.pipe {
            b.feed([ev]);
            if let Err(e) = b.run() {
                r.stats.scan_errors += 1;
                self.fail(r, &format!("scan error {e:?}"));
            }
            if let Pipe::Backend(b) = &mut r.pipe {
                segs.extend(b.take_segments());
            }
        }
        if is_frame_start(&ev) {
            r.resync_watch = false;
        }
        if let psvi_host::IntakeKind::Release { rewind } = ev.intake_kind()
            && self.cfg.resync
            && Self::unmatched(r) > before
        {
            // A release no parked walk waits for (the submit that started the chain was
            // missed, e.g. after a reset): resume the chain at the released REWIND itself.
            r.stats.resyncs += 1;
            self.fail(r, "resynchronised after an unmatched release (labels lost)");
            let mut sub =
                IntakeEvent::submit(ev.seq, ORIGIN_RESYNC, 0, rewind, REWIND_AND_CHAIN_DWORDS);
            if self.mem.recording()
                && let Some(seq) = self.mem.with_recorder(|rec| rec.begin_event(&sub, time_ns))
            {
                sub.seq = seq;
            }
            if let Pipe::Backend(b) = &mut r.pipe {
                b.feed([sub]);
                let res = b.run();
                segs.extend(b.take_segments());
                if let Err(e) = res {
                    r.stats.scan_errors += 1;
                    self.fail(r, &format!("scan error {e:?}"));
                }
            }
        }
    }

    fn report(&self, r: &mut Run, last: bool) {
        r.reports += 1;
        let now_s = r.start.elapsed().as_secs_f64();
        let counters = self.counters(r);
        let cpu = thread_cpu_ns().unwrap_or(0).saturating_sub(r.cpu0);
        let perf = r.perf.as_ref().map(Perf::read).unwrap_or_default();
        let hs = self.intake.hook_samples.load(Relaxed);
        let hns = self.intake.hook_ns_total.load(Relaxed);
        let wakes = self.intake.wakes.load(Relaxed);
        let views = self.mem.counts.views.get();
        let reads = self.mem.counts.reads.get();
        let c = counters.since(&r.last.counters);
        let s = &r.stats;
        let l = &r.last.stats;
        let frames = c.get(C::EvSuspendPoint);
        let ops = c.get(C::Draws) + c.get(C::Dispatches);
        let dcpu = cpu.saturating_sub(r.last.cpu_ns);
        let dp = perf.since(&r.last.perf);
        let dhs = hs.saturating_sub(r.last.hook_samples);
        let dhns = hns.saturating_sub(r.last.hook_ns);
        let dbusy = s.busy_ns - l.busy_ns;
        let lag = s.lag_us.since(&l.lag_us);
        let on = u8::from(self.intake.enabled.load(Relaxed));
        let opsf = ops.max(1) as f64;
        let line = format!(
            "PSVI t={now_s:.1} dt={:.1} on={on} eng={} view={} verify={} wake={} rec={} frames={frames} ev={} rel/f={:.1} seg/f={:.1} draws/f={:.0} disp/f={:.0} \
             lbl/f={:.1} eop/f={:.1} drains/f={:.1} waits/f={:.1} unsup={} faults={} unk_op={} absent={} csub={} \
             rel_unmatched={} rel_walked={} seg_err={} tail_mism={} resync={} resets={} drop={} \
             qmax={} lag_us_p50={} p99={} max_interval={} scan_cpu_ms={:.1} scan_cpu_ms/f={:.3} busy_ms/f={:.3} busy_ns/op={:.0} cpu_ns/op={:.0} \
             instr/op={:.0} cyc/op={:.0} ipc={:.2} l1d/op={:.2} llc/op={:.3} views/op={:.2} reads/op={:.2} \
             batches/f={:.1} parks/f={:.1} wakes/f={:.1} hook_ns={:.0} rbw_seg/f={:.1}",
            now_s - r.last.at_s,
            r.engine,
            u8::from(self.mem.view_on.load(Relaxed)),
            u8::from(r.verify),
            self.intake.wake_min_pending.load(Relaxed),
            u8::from(self.mem.recording()),
            s.processed - l.processed,
            per(c.get(C::EvRelease), frames),
            per(c.get(C::Segments), frames),
            per(c.get(C::Draws), frames),
            per(c.get(C::Dispatches), frames),
            per(c.get(C::LabelWrites), frames),
            per(c.get(C::Labels), frames),
            per(c.get(C::Drains), frames),
            per(c.get(C::Waits), frames),
            c.get(C::Unsupported),
            c.get(C::TableFaults),
            c.unknown_opcodes.iter().sum::<u64>(),
            c.get(C::ExpectedAbsentSeen),
            c.get(C::EvComputeSubmit),
            c.get(C::ReleasesUnmatched),
            c.get(C::ReleasesAlreadyWalked),
            c.get(C::SegError),
            c.get(C::TailMismatch),
            s.resyncs - l.resyncs,
            s.resets - l.resets,
            self.intake.dropped.load(Relaxed),
            r.depth_max,
            lag.quantile(0.5),
            lag.quantile(0.99),
            std::mem::take(&mut r.lag_max_interval),
            dcpu as f64 / 1e6,
            per(dcpu, frames) / 1e6,
            per(dbusy, frames) / 1e6,
            dbusy as f64 / opsf,
            dcpu as f64 / opsf,
            dp.instructions as f64 / opsf,
            dp.cycles as f64 / opsf,
            if dp.cycles == 0 {
                0.0
            } else {
                dp.instructions as f64 / dp.cycles as f64
            },
            dp.l1d_misses as f64 / opsf,
            dp.llc_misses as f64 / opsf,
            (views - r.last.views) as f64 / opsf,
            (reads - r.last.reads) as f64 / opsf,
            per(s.batches - l.batches, frames),
            per(s.parks - l.parks, frames),
            per(wakes - r.last.wakes, frames),
            if dhs == 0 {
                0.0
            } else {
                dhns as f64 / dhs as f64
            },
            per(s.rbw_segments - l.rbw_segments, frames),
        );
        self.log.line(&line);
        // A label whose value is still the title's placeholder was released before the title
        // filled it in: in drive mode PSVI would write a wrong value (loud, every interval).
        let ph = c.get(C::PlaceholderLabels);
        if ph > 0 && r.drive.is_some() {
            self.log.line(&format!(
                "PSVI-ERROR labels.placeholder_value={ph} in this interval: labels released with the placeholder value (would be written wrong)"
            ));
        }
        if let Some(d) = r.drive.as_mut() {
            if let Ok(mut g) = d.host.diag.lock() {
                g.releases_per_frame = per(c.get(C::EvRelease), frames) as f32;
                g.ops_per_frame = per(ops, frames) as f32;
                g.labels_per_frame = per(c.get(C::LabelWrites) + c.get(C::Drains), frames) as f32;
                g.lag_ms = d.lag_p50_us_since_report() as f32 / 1000.0;
            }
            let l = d.report_line(now_s, now_s - r.last.at_s);
            self.log.line(&format!(
                "{l} full_waits={}",
                self.intake.full_waits.load(Relaxed)
            ));
            if let Some(rl) = d.render_line(now_s, now_s - r.last.at_s) {
                self.log.line(&rl);
            }
        }
        if !r.rbw_interval.is_empty() {
            let mut v: Vec<(RegRef, u64)> =
                std::mem::take(&mut r.rbw_interval).into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let top: Vec<String> = v
                .iter()
                .take(24)
                .map(|(reg, n)| format!("{}={n}", reg_name(reg)))
                .collect();
            self.log.line(&format!(
                "PSVI-RBW t={now_s:.1} regs={} {}",
                v.len(),
                top.join(" ")
            ));
        }
        let json = self.json(r, &counters, cpu, &perf, last);
        if last || r.reports % self.cfg.json_every.max(1) == 0 {
            self.log.line(&format!("PSVI-JSON {json}"));
        }
        if let Ok(mut p) = self.published.lock() {
            p.counters = self.published_counters(r, &counters, cpu, &perf);
            p.json = json;
        }
        if r.affinity.on {
            self.place(r);
        }
        #[cfg(any(target_os = "linux", windows))]
        if let Some(c) = &self.coh {
            let t = c.take();
            self.log.line(&t.line(now_s));
        }
        r.last = Mark {
            counters,
            stats: r.stats.clone(),
            cpu_ns: cpu,
            perf,
            hook_samples: hs,
            hook_ns: hns,
            wakes,
            views,
            reads,
            at_s: now_s,
        };
        r.depth_max = 0;
    }

    fn published_counters(
        &self,
        r: &Run,
        c: &Counters,
        cpu: u64,
        perf: &PerfSample,
    ) -> PsviFfiCounters {
        let offered = self.intake.seq.load(Relaxed);
        let dropped = self.intake.dropped.load(Relaxed);
        let s = &r.stats;
        PsviFfiCounters {
            events_enqueued: offered.saturating_sub(dropped),
            events_dropped: dropped,
            events_processed: s.processed,
            queue_depth: self.intake.pending(),
            queue_depth_max: r.depth_max,
            frames: c.get(C::EvSuspendPoint),
            releases: c.get(C::EvRelease),
            segments: c.get(C::Segments),
            draws: c.get(C::Draws),
            dispatches: c.get(C::Dispatches),
            unsupported_ops: c.get(C::Unsupported),
            unknown_opcodes: c.unknown_opcodes.iter().sum(),
            releases_unmatched: c.get(C::ReleasesUnmatched),
            segment_errors: c.get(C::SegError),
            resyncs: s.resyncs,
            hook_samples: self.intake.hook_samples.load(Relaxed),
            hook_ns_total: self.intake.hook_ns_total.load(Relaxed),
            hook_ns_max: self.intake.hook_ns_max.load(Relaxed),
            scan_thread_cpu_ns: cpu,
            scan_busy_ns: s.busy_ns,
            lag_us_max: s.lag_us.max,
            wakes: self.intake.wakes.load(Relaxed),
            parks: s.parks,
            scan_instructions: perf.instructions,
        }
    }

    fn json(&self, r: &Run, c: &Counters, cpu: u64, perf: &PerfSample, last: bool) -> String {
        let hook_hist: Vec<u64> = self
            .intake
            .hook_hist
            .iter()
            .map(|a| a.load(Relaxed))
            .collect();
        let mut rbw: Vec<(String, u64)> = r.rbw.iter().map(|(g, n)| (reg_name(g), *n)).collect();
        rbw.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let (fault_pages, fault_top) = self.mem.fault_pages(32);
        let fault_top: Vec<(String, u64)> = fault_top
            .into_iter()
            .map(|(p, n)| (format!("{p:#x}"), n))
            .collect();
        let s = &r.stats;
        serde_json::json!({
            "t": r.start.elapsed().as_secs_f64(),
            "final": last,
            "enabled": self.intake.enabled.load(Relaxed),
            "engine": r.engine,
            "verify": r.verify,
            "view": self.mem.view_on.load(Relaxed),
            "offered": self.intake.seq.load(Relaxed),
            "dropped": self.intake.dropped.load(Relaxed),
            "processed": s.processed,
            "invalid": s.invalid,
            "scan_errors": s.scan_errors,
            "resyncs": s.resyncs,
            "resets": s.resets,
            "unmatched_in_batch": s.unmatched_in_batch,
            "batches": s.batches,
            "parks": s.parks,
            "wakes": self.intake.wakes.load(Relaxed),
            "busy_ns": s.busy_ns,
            "scan_thread_cpu_ns": cpu,
            "perf": perf,
            "frames_graphics_submits": r.frames,
            "records": r.records,
            "read_fault_pages": fault_pages,
            "read_fault_top": fault_top,
            "rbw_segments": s.rbw_segments,
            "rbw_registers": rbw.len(),
            "rbw": rbw,
            "lag_us": s.lag_us,
            "hook_ns_hist_log2": hook_hist,
            "hook_samples": self.intake.hook_samples.load(Relaxed),
            "hook_ns_total": self.intake.hook_ns_total.load(Relaxed),
            "hook_ns_max": self.intake.hook_ns_max.load(Relaxed),
            "counters": c.entries(),
            "drive": r.drive.as_ref().map(|d| d.json()),
        })
        .to_string()
    }
}

/// What a finished recording leaves for its capture.
struct RecordingEnd {
    digest: String,
    counters: BTreeMap<String, u64>,
    finish: serde_json::Value,
}

impl Capture {
    fn apply(&mut self, e: RecordingEnd) {
        self.recording = false;
        self.end_digest = e.digest;
        self.end_counters = e.counters;
        self.finish = e.finish;
    }
}
