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

enum Item {
    Seg { scan: Box<SegmentOutput>, at: Instant },
    Suspend(u64),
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

pub struct DriveRun {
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
}

/// A blocked guest-visible wait is reported after this long, then every [`WATCHDOG_REPEAT`].
pub const WATCHDOG: Duration = Duration::from_secs(2);
pub const WATCHDOG_REPEAT: Duration = Duration::from_secs(10);

const BACKOFF_MIN: Duration = Duration::from_micros(50);
const BACKOFF_MAX: Duration = Duration::from_millis(2);

impl DriveRun {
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
        }
    }

    /// Queues the scan outputs of one batch (`at`: its first event's enqueue time).
    ///
    /// No resolve stage: with null rendering nothing reads bindings, and the complete stage
    /// converts the non-draw ops itself (linear; `ResolvedSegment::push_scan_op` is quadratic
    /// in the segment length through `SegmentOutput::op_id`, which cost the first live run
    /// ~40k instructions per op once segments grew to a frame).
    pub fn push_segments(&mut self, outs: Vec<SegmentOutput>, at: Instant) {
        for s in outs {
            self.stats.segments += 1;
            self.fifo.push_back(Item::Seg {
                scan: Box::new(s),
                at,
            });
        }
    }

    /// Queues a suspend-point marker (after the segments of the events before it).
    pub fn push_suspend(&mut self) {
        self.suspend_seen += 1;
        self.fifo.push_back(Item::Suspend(self.suspend_seen));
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
        while let Some(item) = self.fifo.front() {
            match item {
                Item::Suspend(n) => {
                    self.gate.done(*n);
                    self.stats.suspend_points += 1;
                }
                Item::Seg { scan, at } => {
                    match self.stage.run_scan(&*self.host, scan, self.from) {
                        Step::Done => {
                            self.stats.lag_us.add(at.elapsed().as_micros() as u64);
                            self.from = 0;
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
            "window": self.window_json(),
            "drive": &self.stats,
            "complete": &self.stage.stats,
            "suspend_waits": self.gate.waits.load(Relaxed),
            "suspend_wait_ns": self.gate.wait_ns.load(Relaxed),
            "suspend_timeouts": self.gate.timeouts.load(Relaxed),
        })
    }
}
