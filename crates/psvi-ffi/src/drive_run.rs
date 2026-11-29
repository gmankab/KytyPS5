//! The scan thread's "drive" part: scan outputs -> complete (`CompleteStage::run_scan`: the
//! non-draw ops converted exactly as resolve converts them, draws skipped), in publish order, with null rendering (a batch completes right after
//! it is scanned).
//!
//! Ordering: one FIFO of segments and suspend-point markers. The head runs until done or until
//! a general wait blocks it; nothing behind a blocked op runs (a GPU queue executes in order).
//! A blocked head is retried when the scan thread wakes for any reason (an intake event: every
//! guest action that could have written the awaited word is followed by a hook call on the
//! same frame) and on a back-off timer (50 µs doubling to 2 ms), counted separately so the run
//! tells who actually released each wait.
//!
//! Live rendering (`PSVI_RENDER=1`, a [`RenderSide`]): segments are handed to the renderer in
//! FIFO order as soon as they arrive (resolve + lowering, release-time memory), the renderer
//! accumulates them into a planning unit and submits it at a flush point (flip, GPU-side wait,
//! frame end, unit size, or an idle intake queue); each segment then carries the timeline value
//! of the unit that covers it, and its host ops (labels, memory writes, flips, waits) complete
//! only once the GPU reached that value. A segment holding a wait is a barrier: nothing behind
//! it is rendered before its host ops (the wait itself included) completed.

use crate::drive::DriveHost;
use crate::hist::Hist;
use psvi_backend::complete::{Blocker, CompleteConfig, CompleteStage, CompleteStats, Step};
use psvi_ir::SegmentOutput;
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Suspend-point hand-shake between the guest's frame-end hook and the scan thread (the
/// reference blocks `sceAgcSuspendPoint` until its command thread ran the previous point,
/// graphicsRun.cpp:243-252).
#[derive(Default)]
pub struct SuspendGate {
    pub issued: std::sync::atomic::AtomicU64,
    done: Mutex<u64>,
    cv: Condvar,
    pub waits: std::sync::atomic::AtomicU64,
    pub wait_ns: std::sync::atomic::AtomicU64,
    pub timeouts: std::sync::atomic::AtomicU64,
}

impl SuspendGate {
    /// The scan thread finished suspend point `n` (1-based).
    pub fn done(&self, n: u64) {
        if let Ok(mut d) = self.done.lock() {
            *d = (*d).max(n);
        }
        self.cv.notify_all();
    }

    /// Guest thread: blocks until point `n - 1` is done (or `timeout`).
    pub fn wait_previous(&self, n: u64, timeout: Duration) {
        if n <= 1 {
            return;
        }
        let t = Instant::now();
        let Ok(g) = self.done.lock() else { return };
        if *g >= n - 1 {
            return;
        }
        self.waits.fetch_add(1, Relaxed);
        let r = self.cv.wait_timeout_while(g, timeout, |d| *d < n - 1);
        if r.map(|(_, to)| to.timed_out()).unwrap_or(true) {
            self.timeouts.fetch_add(1, Relaxed);
        }
        self.wait_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// Completion gate of a segment (live rendering).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gate {
    /// Not handed to the renderer yet.
    Unrendered,
    /// In the renderer's open unit (not submitted).
    Held,
    /// Covered by work submitted with this timeline value.
    Value(u64),
}

enum Item {
    Seg {
        scan: Box<SegmentOutput>,
        at: Instant,
        gate: Gate,
        /// Holds a wait (rendering stops behind it until it completed).
        barrier: bool,
    },
    Suspend { n: u64, gate: Gate },
}

/// What the renderer says about one segment it took.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegRender {
    /// Flush the open unit now (flip, wait, urgent label).
    pub flush: bool,
    /// The segment holds a GPU-side wait: render nothing behind it before it completed.
    pub barrier: bool,
}

/// The live renderer as drive mode sees it (`crate::live` implements it).
pub trait RenderSide {
    /// A shader registration (interface v5 record, or the plain event's fields).
    fn shader(&mut self, rec: crate::abi::PsviShaderRecord);
    /// Resolves and lowers one segment into the open unit (memory as of now).
    fn segment(&mut self, scan: &SegmentOutput) -> SegRender;
    /// Ops in the open unit.
    fn pending(&self) -> usize;
    /// Largest unit (ops) before a flush.
    fn max_unit_ops(&self) -> usize;
    /// Submits the open unit (if any); returns the value covering everything handed over.
    fn flush(&mut self) -> u64;
    /// Timeline value the GPU reached.
    fn completed(&self) -> u64;
    /// Waits (bounded) for `value`; returns the value reached.
    fn wait(&self, value: u64, timeout: Duration) -> u64;
    /// The title's frame boundary (in stream order).
    fn suspend_point(&mut self);
    /// One `PSVI-RENDER` line for the interval since the last call.
    fn report_line(&mut self, now_s: f64, dt: f64) -> String;
    fn json(&self) -> serde_json::Value;
}

/// Rendering counters of the drive loop.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RenderGateStats {
    pub flushes: u64,
    pub idle_flushes: u64,
    pub size_flushes: u64,
    pub barrier_stalls: u64,
    /// Times the head waited for the GPU, and how long (scan thread blocked in a timeline wait).
    pub gpu_waits: u64,
    pub gpu_wait_ns: u64,
}

/// Cumulative drive counters (beside the complete stage's).
#[derive(Clone, Debug, Default, Serialize)]
pub struct DriveStats {
    pub segments: u64,
    pub suspend_points: u64,
    pub blocked_episodes: u64,
    pub blocked_ns: u64,
    pub blocked_max_us: u64,
    /// Blocked heads released on a wake-up by an intake event vs. by the back-off timer.
    pub released_by_event: u64,
    pub released_by_timer: u64,
    pub fifo_max: u64,
    pub resolve_errors: u64,
    pub complete_ns: u64,
    /// Enqueue of the batch's first event -> its segments completed (µs).
    pub lag_us: Hist,
    /// Seconds of the longest blocked episode and what it waited for.
    pub longest_block: String,
}

pub struct DriveRun<'r> {
    pub host: Arc<DriveHost>,
    pub gate: Arc<SuspendGate>,
    stage: CompleteStage,
    fifo: VecDeque<Item>,
    from: usize,
    blocked: Option<(Instant, Blocker)>,
    backoff: Duration,
    suspend_seen: u64,
    pub stats: DriveStats,
    last_stats: (DriveStats, CompleteStats, u64),
    /// When the watchdog last reported the current blocked episode.
    watchdog_at: Option<Instant>,
    /// Live rendering (None: null rendering, a batch completes once scanned).
    render: Option<Box<dyn RenderSide + 'r>>,
    /// Rendered barrier segments not yet completed.
    barriers: usize,
    pub gate_stats: RenderGateStats,
}

/// A blocked guest-visible wait is reported after this long, then every [`WATCHDOG_REPEAT`].
pub const WATCHDOG: Duration = Duration::from_secs(2);
pub const WATCHDOG_REPEAT: Duration = Duration::from_secs(10);

const BACKOFF_MIN: Duration = Duration::from_micros(50);
const BACKOFF_MAX: Duration = Duration::from_millis(2);

impl<'r> DriveRun<'r> {
    pub fn new(host: Arc<DriveHost>, gate: Arc<SuspendGate>, cfg: CompleteConfig) -> Self {
        Self {
            host,
            gate,
            stage: CompleteStage::new(cfg),
            fifo: VecDeque::new(),
            from: 0,
            blocked: None,
            backoff: BACKOFF_MIN,
            suspend_seen: 0,
            stats: DriveStats::default(),
            last_stats: Default::default(),
            watchdog_at: None,
            render: None,
            barriers: 0,
            gate_stats: RenderGateStats::default(),
        }
    }

    /// Renders through `r` (live rendering): host ops complete at their unit's timeline value.
    pub fn with_render(mut self, r: Box<dyn RenderSide + 'r>) -> Self {
        self.render = Some(r);
        self
    }

    pub fn rendering(&self) -> bool {
        self.render.is_some()
    }

    /// A shader registration for the renderer.
    pub fn shader(&mut self, rec: crate::abi::PsviShaderRecord) {
        if let Some(r) = self.render.as_mut() {
            r.shader(rec);
        }
    }

    fn initial_gate(&self) -> Gate {
        if self.render.is_some() {
            Gate::Unrendered
        } else {
            Gate::Value(0)
        }
    }

    /// Hands every arrived segment to the renderer (stops behind a barrier); flushes at flush
    /// points and at the unit size.
    pub fn render_ahead(&mut self) {
        let Some(r) = self.render.as_mut() else {
            return;
        };
        let max = r.max_unit_ops().max(1);
        let mut flush_now = false;
        for i in 0..self.fifo.len() {
            if self.barriers > 0 {
                self.gate_stats.barrier_stalls += 1;
                break;
            }
            match &mut self.fifo[i] {
                Item::Seg {
                    scan,
                    gate,
                    barrier,
                    ..
                } => {
                    if *gate != Gate::Unrendered {
                        continue;
                    }
                    let sr = r.segment(scan);
                    *barrier = sr.barrier;
                    *gate = Gate::Held;
                    if sr.barrier {
                        self.barriers += 1;
                    }
                    if sr.flush || sr.barrier {
                        flush_now = true;
                    } else if r.pending() >= max {
                        self.gate_stats.size_flushes += 1;
                        flush_now = true;
                    }
                }
                Item::Suspend { gate, .. } => {
                    if *gate != Gate::Unrendered {
                        continue;
                    }
                    r.suspend_point();
                    *gate = Gate::Held;
                    flush_now = true;
                }
            }
            if flush_now {
                Self::flush_into(r.as_mut(), &mut self.fifo, &mut self.gate_stats);
                flush_now = false;
            }
        }
    }

    fn flush_into(r: &mut dyn RenderSide, fifo: &mut VecDeque<Item>, st: &mut RenderGateStats) {
        let v = r.flush();
        st.flushes += 1;
        for it in fifo.iter_mut() {
            let g = match it {
                Item::Seg { gate, .. } | Item::Suspend { gate, .. } => gate,
            };
            if *g == Gate::Held {
                *g = Gate::Value(v);
            }
        }
    }

    /// Renders what arrived, flushes when `idle` (the intake queue is empty), completes what the
    /// GPU finished; repeats while a completed barrier lets more segments render.
    pub fn pump(&mut self, idle: bool, by_timer: bool) {
        if self.render.is_none() {
            self.drain(by_timer);
            return;
        }
        for _ in 0..16 {
            let before = (self.fifo.len(), self.barriers);
            self.render_ahead();
            if idle {
                self.idle_flush();
            }
            self.drain(by_timer);
            if (self.fifo.len(), self.barriers) == before {
                break;
            }
        }
    }

    /// The intake queue is empty: submit what the renderer holds (adaptive unit size).
    pub fn idle_flush(&mut self) {
        let Some(r) = self.render.as_mut() else {
            return;
        };
        let held = self.fifo.iter().any(|it| {
            matches!(
                it,
                Item::Seg {
                    gate: Gate::Held,
                    ..
                } | Item::Suspend {
                    gate: Gate::Held,
                    ..
                }
            )
        });
        if held {
            self.gate_stats.idle_flushes += 1;
            Self::flush_into(r.as_mut(), &mut self.fifo, &mut self.gate_stats);
        }
    }

    /// The timeline value the FIFO head waits for, when it waits for the GPU.
    pub fn gpu_wait_value(&self) -> Option<u64> {
        let r = self.render.as_ref()?;
        let v = match self.fifo.front()? {
            Item::Seg {
                gate: Gate::Value(v),
                ..
            }
            | Item::Suspend {
                gate: Gate::Value(v),
                ..
            } => *v,
            _ => return None,
        };
        (v > r.completed()).then_some(v)
    }

    /// Blocks (bounded) until the GPU reached the head's value, then completes what it can.
    pub fn wait_gpu(&mut self, timeout: Duration) {
        let Some(v) = self.gpu_wait_value() else {
            return;
        };
        let t = Instant::now();
        if let Some(r) = self.render.as_ref() {
            r.wait(v, timeout);
        }
        self.gate_stats.gpu_waits += 1;
        self.gate_stats.gpu_wait_ns += t.elapsed().as_nanos() as u64;
        self.drain(false);
    }

    /// The renderer's interval line (live rendering only).
    pub fn render_line(&mut self, now_s: f64, dt: f64) -> Option<String> {
        let g = &self.gate_stats;
        let tail = format!(
            " | gate flushes={} idle={} size={} barrier_stalls={} gpu_waits={} gpu_wait_ms={:.1}",
            g.flushes,
            g.idle_flushes,
            g.size_flushes,
            g.barrier_stalls,
            g.gpu_waits,
            g.gpu_wait_ns as f64 / 1e6
        );
        self.render
            .as_mut()
            .map(|r| r.report_line(now_s, dt) + &tail)
    }

    /// Queues the scan outputs of one batch (`at`: its first event's enqueue time).
    ///
    /// No resolve stage: with null rendering nothing reads bindings, and the complete stage
    /// converts the non-draw ops itself (linear; `ResolvedSegment::push_scan_op` is quadratic
    /// in the segment length through `SegmentOutput::op_id`, which cost the first live run
    /// ~40k instructions per op once segments grew to a frame).
    pub fn push_segments(&mut self, outs: Vec<SegmentOutput>, at: Instant) {
        let gate = self.initial_gate();
        for s in outs {
            self.stats.segments += 1;
            self.fifo.push_back(Item::Seg {
                scan: Box::new(s),
                at,
                gate,
                barrier: false,
            });
        }
    }

    /// Queues a suspend-point marker (after the segments of the events before it).
    pub fn push_suspend(&mut self) {
        self.suspend_seen += 1;
        let gate = self.initial_gate();
        self.fifo.push_back(Item::Suspend {
            n: self.suspend_seen,
            gate,
        });
    }

    pub fn is_blocked(&self) -> bool {
        self.blocked.is_some()
    }

    /// How long the scan thread may park before retrying a blocked head.
    pub fn park_limit(&self) -> Option<Duration> {
        self.blocked.map(|_| self.backoff)
    }

    /// Runs the FIFO until it is empty or its head blocks. `by_timer`: this call follows a
    /// timed-out park (statistics only).
    pub fn drain(&mut self, by_timer: bool) {
        self.stats.fifo_max = self.stats.fifo_max.max(self.fifo.len() as u64);
        let t = Instant::now();
        let reached = self.render.as_ref().map(|r| r.completed());
        while let Some(item) = self.fifo.front() {
            // Live rendering: host ops wait for the GPU work before them.
            if let Some(reached) = reached {
                let g = match item {
                    Item::Seg { gate, .. } | Item::Suspend { gate, .. } => *gate,
                };
                match g {
                    Gate::Value(v) if v <= reached => {}
                    _ => break,
                }
            }
            match item {
                Item::Suspend { n, .. } => {
                    self.gate.done(*n);
                    self.stats.suspend_points += 1;
                }
                Item::Seg {
                    scan, at, barrier, ..
                } => {
                    let barrier = *barrier;
                    match self.stage.run_scan(&*self.host, scan, self.from) {
                        Step::Done => {
                            self.stats.lag_us.add(at.elapsed().as_micros() as u64);
                            self.from = 0;
                            if barrier {
                                self.barriers = self.barriers.saturating_sub(1);
                            }
                            if let Some((since, w)) = self.blocked.take() {
                                let ns = since.elapsed().as_nanos() as u64;
                                self.stats.blocked_ns += ns;
                                let us = ns / 1000;
                                if us > self.stats.blocked_max_us {
                                    self.stats.blocked_max_us = us;
                                    self.stats.longest_block = format!("{w:?}");
                                }
                                if by_timer {
                                    self.stats.released_by_timer += 1;
                                } else {
                                    self.stats.released_by_event += 1;
                                }
                                self.backoff = BACKOFF_MIN;
                            }
                        }
                        Step::Blocked { op, wait } => {
                            self.from = op;
                            match self.blocked {
                                None => {
                                    self.stats.blocked_episodes += 1;
                                    self.blocked = Some((Instant::now(), wait));
                                    self.backoff = BACKOFF_MIN;
                                }
                                Some((since, _)) => {
                                    // Keep the latest evaluation (value read last) for reports.
                                    self.blocked = Some((since, wait));
                                    if by_timer {
                                        self.backoff = (self.backoff * 2).min(BACKOFF_MAX);
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
            }
            self.fifo.pop_front();
        }
        self.stats.complete_ns += t.elapsed().as_nanos() as u64;
    }

    /// Watchdog (REVIEW-2 D7): a line when the FIFO head has been blocked for [`WATCHDOG`]
    /// (then every [`WATCHDOG_REPEAT`]): what it waits for (address, function, reference, mask,
    /// the value read last), how long, the last label PSVI wrote, the FIFO depth.
    pub fn watchdog(&mut self) -> Option<String> {
        let Some((since, w)) = &self.blocked else {
            self.watchdog_at = None;
            return None;
        };
        let age = since.elapsed();
        let due = match self.watchdog_at {
            None => age >= WATCHDOG,
            Some(at) => at.elapsed() >= WATCHDOG_REPEAT,
        };
        if !due {
            return None;
        }
        self.watchdog_at = Some(Instant::now());
        let (la, lv) = self.host.last_label();
        Some(format!(
            "PSVI-WATCHDOG blocked {:.1} s on {w:?}; last label written {la:#x} = {lv:#x}; fifo={} suspend points done={}",
            age.as_secs_f64(),
            self.fifo.len(),
            self.stats.suspend_points
        ))
    }

    pub fn complete_stats(&self) -> &CompleteStats {
        &self.stage.stats
    }

    /// Median release-to-completion lag since the last report (µs).
    pub fn lag_p50_us_since_report(&self) -> u64 {
        self.stats.lag_us.since(&self.last_stats.0.lag_us).quantile(0.5)
    }

    /// One `PSVI-DRIVE` line for the interval since the last call.
    pub fn report_line(&mut self, now_s: f64, dt: f64) -> String {
        let (ld, lc, lflips) = &self.last_stats;
        let d = &self.stats;
        let c = &self.stage.stats;
        let flips = c.flips - lc.flips;
        let pf = |x: u64| if flips == 0 { x as f64 } else { x as f64 / flips as f64 };
        let lag = d.lag_us.since(&ld.lag_us);
        let g = &self.gate;
        let host_flips = self.host.flips.count.load(Relaxed);
        let line = format!(
            "PSVI-DRIVE t={now_s:.1} fps={:.1} flips={flips} per_flip: lbl64={:.1} lbl32={:.1} drains={:.1} ts={:.2} occl={:.1} \
             wdata={:.1} dma={:.2} mem_kb={:.1} gds={:.1} waits={:.2} wblk={:.2} flipwait={:.2} flipblk={:.2} int={:.2} unsup={} herr={} lreg={} \
             | blocked_ms={:.2} blk_max_us={} rel_ev={} rel_timer={} fifo_max={} lag_us p50={} p99={} max={} complete_ms/f={:.3} \
             | suspend waits={} wait_ms={:.1} timeouts={} host_flips={}",
            flips as f64 / dt.max(1e-3),
            pf(c.labels64 - lc.labels64),
            pf(c.labels32 - lc.labels32),
            pf(c.drains - lc.drains),
            pf(c.timestamps - lc.timestamps),
            pf(c.occlusion_dumps - lc.occlusion_dumps),
            pf(c.write_data - lc.write_data),
            pf(c.dma - lc.dma),
            pf(c.mem_bytes - lc.mem_bytes) / 1024.0,
            pf(c.gds_ops - lc.gds_ops),
            pf(c.waits - lc.waits),
            pf(c.waits_blocked - lc.waits_blocked),
            pf(c.flip_waits - lc.flip_waits),
            pf(c.flip_waits_blocked - lc.flip_waits_blocked),
            pf(c.interrupts - lc.interrupts),
            c.unsupported - lc.unsupported,
            c.host_errors - lc.host_errors,
            c.label_regressions - lc.label_regressions,
            (d.blocked_ns - ld.blocked_ns) as f64 / 1e6,
            d.blocked_max_us,
            d.released_by_event - ld.released_by_event,
            d.released_by_timer - ld.released_by_timer,
            d.fifo_max,
            lag.quantile(0.5),
            lag.quantile(0.99),
            lag.max,
            pf(d.complete_ns - ld.complete_ns) / 1e6,
            g.waits.load(Relaxed),
            g.wait_ns.load(Relaxed) as f64 / 1e6,
            g.timeouts.load(Relaxed),
            host_flips,
        );
        let _ = lflips;
        let line = match self.host.window.get() {
            Some(w) => format!(
                "{line} | window presented={} dropped={} recreated={} errors={} validation_errors={} {}x{}",
                w.stats.presented.load(Relaxed),
                w.stats.frames_dropped.load(Relaxed),
                w.stats.recreated.load(Relaxed),
                w.stats.errors.load(Relaxed),
                w.stats.validation_errors.load(Relaxed),
                w.stats.width.load(Relaxed),
                w.stats.height.load(Relaxed)
            ),
            None => line,
        };
        self.last_stats = (self.stats.clone(), self.stage.stats.clone(), host_flips);
        self.stats.fifo_max = 0;
        line
    }

    fn window_json(&self) -> serde_json::Value {
        match self.host.window.get() {
            None => serde_json::Value::Null,
            Some(w) => {
                let s = &w.stats;
                serde_json::json!({
                    "frames_in": s.frames_in.load(Relaxed),
                    "dropped": s.frames_dropped.load(Relaxed),
                    "presented": s.presented.load(Relaxed),
                    "recreated": s.recreated.load(Relaxed),
                    "errors": s.errors.load(Relaxed),
                    "validation_errors": s.validation_errors.load(Relaxed),
                    "width": s.width.load(Relaxed),
                    "height": s.height.load(Relaxed),
                    "device": w.info.device,
                    "format": w.info.format,
                    "present_mode": w.info.present_mode,
                })
            }
        }
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "render": self.render.as_ref().map(|r| r.json()),
            "render_gate": &self.gate_stats,
            "window": self.window_json(),
            "drive": &self.stats,
            "complete": &self.stage.stats,
            "suspend_waits": self.gate.waits.load(Relaxed),
            "suspend_wait_ns": self.gate.wait_ns.load(Relaxed),
            "suspend_timeouts": self.gate.timeouts.load(Relaxed),
        })
    }
}
