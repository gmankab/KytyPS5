//! The C interface the emulator links or loads (ARCHITECTURE §4.4 layer 4, milestone M6).
//!
//! PSVI runs as an **observer**: the emulator keeps doing everything it does (in practice with
//! its null GPU), and forwards the intake events to PSVI at the points E1 identifies: submit,
//! rewind release, compute submit, flip, suspend point, shader registration. PSVI runs the
//! backend pipeline (`psvi-backend`, the same code the replay server runs) on the live stream
//! and reports counters; it writes nothing to guest memory, so it cannot stall the game.
//!
//! One pipeline, two hosts: the emulator hands over the backend's own host table
//! (`psvi_host::abi::HostVTable`: read, zero-copy view, log), and the pipeline reads guest
//! memory through `psvi_backend::ffi::VtTimeline`, exactly as under `psvi-replayd`. The same
//! [`Runtime`] also runs offline over a trace ([`trace_host`], the `psvi-ffi-replay` tool), so
//! live and replay numbers come from identical code.
//!
//! Threads:
//! - **game threads** call the hooks ([`intake::Intake`]): build a 48-byte event, `try_send` it
//!   into a bounded queue, wake the scan thread only if it is parked. No guest reads, no locks.
//! - **the scan thread** (`worker`) blocks on the queue, feeds the pipeline in batches, logs a
//!   `PSVI ...` line per interval plus `PSVI-JSON` snapshots, records traces on request
//!   ([`record`]).
//!
//! **Drive mode** (interface version 3, `"mode": "drive"`): the emulator's command processor
//! does not run for the title's submissions; the scan thread also resolves and completes every
//! segment ([`drive_run`]), and the guest-visible effects go back through the emulator's
//! [`drive::DriveVTable`]. Hooks never drop events in drive mode (a lost release would corrupt
//! every later segment): a full queue makes the hook wait.
//!
//! All state hangs off the [`Runtime`] the C side holds; no statics. `unsafe` only at the FFI
//! edge (`ffi`, `host`, `cputime`, `perf`, `trace_host`, one cast in `memory`), each block
//! documented.

#![deny(unsafe_code)]

pub mod abi;
pub mod affinity;
#[cfg(any(target_os = "linux", windows))]
pub mod coh_audit;
mod cputime;
#[cfg(feature = "render")]
pub mod diag;
pub mod drive;
pub mod drive_run;
pub mod render;
#[cfg(feature = "render")]
pub mod cpu_write_diag;
#[cfg(feature = "render")]
pub mod live;
pub mod live_faults;
#[cfg(feature = "render")]
pub mod defer_deps;
#[cfg(feature = "render")]
pub mod diag_roots;
#[cfg(feature = "render")]
pub mod hostfacts;
#[cfg(feature = "render")]
pub mod callprog;
#[cfg(feature = "render")]
pub mod oracle_guard;
#[cfg(feature = "render")]
pub mod heap;
#[cfg(feature = "render")]
pub mod ubo_recheck;
#[cfg(feature = "render")]
pub mod tex_sources;
pub mod engine;
mod ffi;
pub mod hist;
pub mod host;
pub mod intake;
pub mod memory;
pub mod perf;
#[cfg(feature = "render")]
pub mod present_gpu;
pub mod present_trace;
pub mod mem_class;
pub mod record;
pub mod trace_host;
#[cfg(windows)]
pub mod win_writes;
#[cfg(target_os = "linux")]
pub mod lin_writes;
mod worker;

pub use worker::{FrameStat, ORIGIN_RESYNC, hash_segment, reg_writes};

use abi::PsviFfiCounters;
use host::HostLog;
use intake::{Intake, Msg};
use memory::LiveMemory;
use serde::{Deserialize, Serialize};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use worker::{Published, Worker};

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("bad config: {0}")]
    Config(String),
    #[error("thread: {0}")]
    Thread(String),
}

/// Who executes the title's command stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// The emulator does everything; PSVI scans and reports (versions 1-2 behaviour).
    #[default]
    Observe,
    /// PSVI provides labels, memory writes, timer queries, flips and waits (null rendering).
    Drive,
}

/// Configuration (JSON over the C interface; every field optional).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Queue slots between the hooks and the scan thread (events beyond are dropped).
    pub queue_capacity: usize,
    /// Seconds between `PSVI` report lines.
    pub report_seconds: f64,
    /// A `PSVI-JSON` snapshot every this many reports (and at shutdown).
    pub json_every: u64,
    /// Every 2^n-th hook call is timed.
    pub hook_sample_shift: u32,
    /// Verification outputs (option `verify`): register-file hashes after every segment and the
    /// self-containment check, each further gated by its own switch below.
    pub verify: bool,
    pub hash_segments: bool,
    pub self_containment: bool,
    /// Zero-copy reads through the host's view callback (option `view`).
    pub view: bool,
    /// 0 = backend pipeline, 1 = legacy engine (scanner driven directly, copy per read).
    pub engine: u8,
    /// Events per pipeline step at most (a step never spans a frame boundary).
    pub batch_max: usize,
    /// Wake a parked scan thread only when this many events wait (suspend points always do).
    pub wake_min_pending: u64,
    /// Synthesise a submit at a release no parked walk waits for (live: on; replaying a
    /// recorded trace: off, the trace holds the synthesised submits).
    pub resync: bool,
    /// Hardware counters of the scan thread (Linux perf_event).
    pub perf: bool,
    /// Start with the observer on (else it waits for `psvi_ffi_set_enabled(1)`).
    pub start_enabled: bool,
    /// Directory for live recordings (option `record`); nothing is recorded without it.
    pub record_dir: Option<String>,
    /// Name prefix of recording directories.
    pub record_prefix: String,
    /// Frames per recording.
    pub record_frames: usize,
    /// Frames logged before and after a recording (normal path) for the calibration.
    pub record_context_frames: usize,
    /// Start recording this many frames at the first frame (tests, offline tools).
    pub record_frames_at_start: usize,
    /// Log every frame's statistics as a `PSVI-FRAME {json}` line (offline tools).
    pub log_frames: bool,
    /// Observe (default) or drive.
    pub mode: Mode,
    /// Drive mode: complete-stage switches.
    pub complete: psvi_backend::complete::CompleteConfig,
    /// Drive mode: `sceAgcSuspendPoint` waits until PSVI completed the previous one (the
    /// reference's hand-shake); bounded by `suspend_wait_ms`.
    pub suspend_wait: bool,
    pub suspend_wait_ms: u64,
    /// Drive mode: events per pipeline step at most.
    pub drive_batch_max: usize,
    /// Pin the scan thread to the physical core with the least game load (option `affinity`).
    pub affinity: bool,
    /// Drive mode, Linux: coherence audit mode at start (0 off, 1 GPU-read set, 2 everything;
    /// option `coherence`).
    pub coherence: u8,
    /// Offline live-render replay: trace directory carrying `golden/buffers/` for the per-pass
    /// GPU buffer comparison (`psvi-ffi-replay run --compare-buffers`; the environment's
    /// `PSVI_RENDER_PASS_BUFFERS` wins). Needs `PSVI_RENDER_ORACLE` for the pass boundaries.
    pub gold_buffers: Option<std::path::PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            queue_capacity: 1 << 16,
            report_seconds: 5.0,
            json_every: 6,
            hook_sample_shift: 4,
            verify: true,
            hash_segments: true,
            self_containment: true,
            view: true,
            engine: 0,
            batch_max: 1024,
            wake_min_pending: 1,
            resync: true,
            perf: true,
            start_enabled: true,
            record_dir: None,
            record_prefix: "live".into(),
            record_frames: 8,
            record_context_frames: 24,
            record_frames_at_start: 0,
            log_frames: false,
            mode: Mode::Observe,
            complete: Default::default(),
            suspend_wait: true,
            suspend_wait_ms: 2000,
            drive_batch_max: 32,
            affinity: false,
            coherence: 0,
            gold_buffers: None,
        }
    }
}

impl Config {
    pub fn from_json(b: &[u8]) -> Result<Self, Error> {
        if b.iter().all(u8::is_ascii_whitespace) {
            return Ok(Self::default());
        }
        serde_json::from_slice(b).map_err(|e| Error::Config(e.to_string()))
    }
}

/// One PSVI observer: the queue, the scan thread and what it publishes.
pub struct Runtime {
    intake: Arc<Intake>,
    /// Drive mode: the emulator's side (window attach, host counters).
    pub drive: Option<Arc<drive::DriveHost>>,
    /// Drive mode, Linux and Windows: the coherence audit thread (on Windows only class E and
    /// the lock ring: its class B trackers need Linux).
    #[cfg(any(target_os = "linux", windows))]
    pub coh: Option<Arc<coh_audit::CohAudit>>,
    /// Drive mode with live rendering, Windows: the CPU-write source (page protection).
    #[cfg(windows)]
    pub win_writes: Option<Arc<win_writes::WinWrites>>,
    /// Drive mode with live rendering, Linux: the CPU-write source (asynchronous write-protect)
    /// unless coherence mode >= 2 brought the audit's source.
    #[cfg(target_os = "linux")]
    pub lin_writes: Option<Arc<lin_writes::LinWrites>>,
    log: HostLog,
    published: Arc<Mutex<Published>>,
    thread: Mutex<Option<JoinHandle<()>>>,
    /// The scan thread returned (normally or after a caught panic).
    done: Arc<std::sync::atomic::AtomicBool>,
}

impl Runtime {
    /// Starts the scan thread over `mem` (observe mode).
    pub fn start(cfg: Config, mem: LiveMemory, log: HostLog) -> Result<Self, Error> {
        Self::start_with(cfg, Arc::new(mem), log, None)
    }

    /// Starts the scan thread; `drive` is required in drive mode (the emulator's callbacks,
    /// over the same `mem`).
    pub fn start_with(
        mut cfg: Config,
        mem: Arc<LiveMemory>,
        log: HostLog,
        drive: Option<drive::DriveHost>,
    ) -> Result<Self, Error> {
        #[cfg(feature = "render")]
        let mut render_on: Option<(Box<render::RenderConfig>, Arc<psvi_vk::Context>)> = None;
        if cfg.mode == Mode::Drive {
            if drive.is_none() {
                return Err(Error::Config("drive mode needs the drive table".into()));
            }
            // Live rendering (PSVI_RENDER=1, off by default): fail loud unless every
            // precondition holds.
            match render::from_env().map_err(Error::Config)? {
                render::RenderSwitch::Off => {}
                render::RenderSwitch::On(mut rc) => {
                    if rc.gold_buffers.is_none() {
                        rc.gold_buffers = cfg.gold_buffers.clone();
                    }
                    if let Err(missing) = render::preflight(&rc) {
                        let msg = format!(
                            "PSVI_RENDER=1: live rendering cannot start; missing: {}",
                            missing.join(" | ")
                        );
                        log.line(&msg);
                        return Err(Error::Config(msg));
                    }
                    #[cfg(feature = "render")]
                    {
                        let ctx = live::make_context(&rc).map_err(|e| {
                            let msg = format!("PSVI_RENDER=1: rendering device: {e}");
                            log.line(&msg);
                            Error::Config(msg)
                        })?;
                        log.line(&format!(
                            "PSVI: live rendering ON: device {} ({}), validation {}, out {}",
                            ctx.caps().device_name,
                            ctx.caps().driver_name,
                            rc.validation,
                            rc.out.display()
                        ));
                        render_on = Some((rc, Arc::new(ctx)));
                    }
                }
            }
            // Drive mode must see every event from the first submit on.
            cfg.start_enabled = true;
            cfg.record_dir = None;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(cfg.queue_capacity.clamp(16, 1 << 24));
        let intake = Arc::new(Intake::new(tx, cfg.hook_sample_shift, cfg.wake_min_pending));
        intake.enabled.store(cfg.start_enabled, Relaxed);
        intake.blocking.store(cfg.mode == Mode::Drive, Relaxed);
        if cfg.mode == Mode::Drive && cfg.suspend_wait {
            intake
                .suspend_wait_ms
                .store(cfg.suspend_wait_ms.max(1), Relaxed);
        }
        mem.view_on.store(cfg.view, Relaxed);
        let published = Arc::new(Mutex::new(Published::default()));
        let drive = drive.map(Arc::new);
        #[cfg(feature = "render")]
        if let (Some(d), Some((_, ctx))) = (drive.as_ref(), render_on.as_ref()) {
            // The window presenter (attached later) presents from this device.
            let _ = d.render_ctx.set(Arc::clone(ctx));
        }
        #[cfg(any(target_os = "linux", windows))]
        let coh = drive
            .is_some()
            .then(|| coh_audit::CohAudit::start(cfg.coherence, drive.clone()).map(Arc::new))
            .flatten();
        // Coherence modes 2-4 (audits) bring their own CPU-write source for the renderer's arena,
        // texture cache and resolve's GPU-written set, unless the host brought one (a trace
        // replay's page versions). It is collected once per title frame (not before each
        // segment); without these modes `lin_writes` below is the source. Linux only: on Windows
        // the audit has no class B tracker, so an empty write list would claim "nothing changed".
        #[cfg(target_os = "linux")]
        if let Some(c) = &coh
            && cfg.coherence >= 2
            && !mem.has_write_source()
        {
            let sh = Arc::clone(&c.shared);
            mem.set_write_source(Box::new(move |_, _, out| out.extend(sh.take_written())));
            // Its window ends below the extended memory at 0x0800_0000_0000: pages there that a
            // copy must follow are watched by content (`live_faults`).
            mem.set_write_cover(Box::new(|lo, hi| lo >= coh_audit::WINDOW.start && hi <= coh_audit::WINDOW.end));
        }
        // Windows: page protection of what PSVI reads (the coherence thread is Linux-only).
        #[cfg(windows)]
        let win_writes = {
            #[cfg(feature = "render")]
            let on = render_on.is_some() && !mem.has_write_source();
            #[cfg(not(feature = "render"))]
            let on = false;
            if on { win_writes::start(&mem, log) } else { None }
        };
        // Linux: asynchronous write-protect of what PSVI reads (default with live rendering;
        // PSVI_WRITE_TRACK=0 off), the counterpart of Windows' page protection.
        #[cfg(target_os = "linux")]
        let lin_writes = {
            #[cfg(feature = "render")]
            let on = render_on.is_some() && !mem.has_write_source();
            #[cfg(not(feature = "render"))]
            let on = false;
            if on {
                let i = Arc::clone(&intake);
                lin_writes::start(&mem, Box::new(move || i.seq.load(Relaxed)), log)
            } else {
                None
            }
        };
        // Without a CPU-write source the persistent arena never re-reads guest memory the title
        // rewrites (per-frame constants, CPU-built vertex data): its GPU copies stay as first
        // read. Linux and Windows have one unless PSVI_WRITE_TRACK=0.
        #[cfg(feature = "render")]
        if let Some((rc, _)) = render_on.as_ref()
            && rc.arena_persist_mib > 0
            && !mem.has_write_source()
        {
            log.line(&format!(
                "PSVI: WARNING: persistent upload arena ({} MiB) with no CPU-write source \
                 (coherence {}, {}): guest memory the CPU rewrites after its first upload is NOT \
                 refreshed on the GPU (stale per-frame data); PSVI_RENDER_ARENA_PERSIST_MIB=0 \
                 re-reads every binding each frame",
                rc.arena_persist_mib,
                cfg.coherence,
                std::env::consts::OS
            ));
        }
        let cfg_drive = cfg.mode == Mode::Drive;
        let w = Worker {
            cfg,
            rx,
            intake: intake.clone(),
            mem,
            log,
            published: published.clone(),
            drive: drive.clone(),
            #[cfg(any(target_os = "linux", windows))]
            coh: coh.clone(),
            #[cfg(feature = "render")]
            render: render_on.map(|(rc, ctx)| (*rc, ctx)),
        };
        let (fi, flog, fdrive) = (intake.clone(), log, cfg_drive);
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done2 = done.clone();
        let thread = std::thread::Builder::new()
            .name("psvi-scan".into())
            .spawn(move || {
                // A panic must never leave the title waiting for labels silently (REVIEW-2 D5).
                if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w.run())) {
                    let what = p
                        .downcast_ref::<&str>()
                        .map(|s| s.to_string())
                        .or_else(|| p.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "non-string panic".into());
                    let msg = format!("scan thread panicked: {what} at {}", fi.last_event());
                    flog.line(&format!("PSVI-FATAL {msg}"));
                    if fdrive {
                        fi.set_fatal(msg);
                    }
                    fi.closed.store(true, Relaxed);
                }
                done2.store(true, Relaxed);
            })
            .map_err(|e| Error::Thread(e.to_string()))?;
        Ok(Self {
            intake,
            drive,
            #[cfg(any(target_os = "linux", windows))]
            coh,
            #[cfg(windows)]
            win_writes,
            #[cfg(target_os = "linux")]
            lin_writes,
            log,
            published,
            thread: Mutex::new(Some(thread)),
            done,
        })
    }

    /// A line through the host's log sink.
    pub fn log(&self, s: &str) {
        self.log.line(s);
    }

    /// The hooks.
    pub fn intake(&self) -> &Intake {
        &self.intake
    }

    /// Changes an option (applied by the scan thread between events, in queue order).
    /// Known: `view`, `engine`, `verify`, `record`, `wake_min`, `batch`, `reset`.
    pub fn set_option(&self, name: &str, value: i64) -> bool {
        // Drive mode: options that reset the scan state would lose the chain walk.
        if self.intake.blocking.load(Relaxed)
            && matches!(name, "engine" | "verify" | "record" | "reset")
        {
            return false;
        }
        if !matches!(
            name,
            "view" | "engine" | "verify" | "record" | "wake_min" | "batch" | "reset" | "affinity"
                | "coherence" | "coh_e"
        ) {
            return false;
        }
        self.intake.send_control_nowait(Msg::Option {
            name: name.to_string(),
            value,
        })
    }

    /// Counters as of the last report, with the live hook figures.
    pub fn counters(&self) -> PsviFfiCounters {
        let mut c = self
            .published
            .lock()
            .map(|p| p.counters)
            .unwrap_or_default();
        let i = &self.intake;
        let offered = i.seq.load(Relaxed);
        c.events_dropped = i.dropped.load(Relaxed);
        c.events_enqueued = offered.saturating_sub(c.events_dropped);
        c.events_processed = i.processed.load(Relaxed);
        c.queue_depth = c.events_enqueued.saturating_sub(c.events_processed);
        c.hook_samples = i.hook_samples.load(Relaxed);
        c.hook_ns_total = i.hook_ns_total.load(Relaxed);
        c.hook_ns_max = i.hook_ns_max.load(Relaxed);
        c.wakes = i.wakes.load(Relaxed);
        c
    }

    /// The last JSON snapshot.
    pub fn report_json(&self) -> String {
        self.published
            .lock()
            .map(|p| p.json.clone())
            .unwrap_or_default()
    }

    /// Stops accepting events, lets the scan thread finish the queue, writes the final report
    /// and joins the thread. Idempotent. Hooks called afterwards are no-ops.
    pub fn shutdown(&self) {
        if self.intake.closed.swap(true, Relaxed) {
            return;
        }
        // Bounded (REVIEW-2 D9): the scan thread may sit in an emulator callback (e.g. the
        // flip wait) while the emulator tears down. Stop is offered for up to 2 s, the join
        // waits up to 5 s; after that the thread is left detached and logged.
        let deadline = Instant::now() + Duration::from_secs(2);
        while !self.intake.send_control_nowait(Msg::Stop) {
            if Instant::now() >= deadline || self.done.load(Relaxed) {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.intake.gate.done(u64::MAX);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !self.done.load(Relaxed) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        let handle = self.thread.lock().ok().and_then(|mut t| t.take());
        if let Some(h) = handle {
            if self.done.load(Relaxed) {
                let _ = h.join();
            } else {
                self.log
                    .line("PSVI: shutdown: the scan thread did not stop within 5 s (left detached)");
            }
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.shutdown();
    }
}
