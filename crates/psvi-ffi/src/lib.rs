//! The C interface the emulator links or loads (ARCHITECTURE §4.4 layer 4, milestone M6 step 1).
//!
//! PSVI runs as an **observer**: the emulator keeps doing everything it does (in practice with
//! its null GPU), and forwards the intake events to PSVI at the points E1 identifies: submit,
//! rewind release, compute submit, flip, suspend point, shader registration. PSVI scans the live
//! command stream and reports counters; it writes nothing to guest memory, so it cannot stall
//! the game.
//!
//! Threads:
//! - **game threads** call the hooks ([`intake::Intake`]): build a 48-byte event, `try_send` it
//!   into a bounded queue, done. No guest reads, no locks, no wake-ups (the scan thread polls);
//!   a full queue drops the event and counts it.
//! - **the scan thread** ([`worker::Worker`]) drains the queue in order, reads guest memory only
//!   through the host's fault-free read callback ([`host::HostMemory`]), runs the scan stage
//!   ([`engine::Engine`]) and logs one `PSVI ...` line per interval plus `PSVI-JSON` snapshots.
//!
//! All state hangs off the [`Runtime`] the C side holds; no statics. `unsafe` only at the FFI
//! edge (`ffi`, `host`, `cputime`), each block documented.

#![deny(unsafe_code)]

pub mod abi;
mod cputime;
pub mod engine;
mod ffi;
pub mod hist;
pub mod host;
pub mod intake;
mod worker;

use abi::PsviFfiCounters;
use host::{HostLog, HostMemory};
use intake::{Intake, Msg};
use serde::{Deserialize, Serialize};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use worker::{Published, Worker};

/// Errors of this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("bad config: {0}")]
    Config(String),
    #[error("thread: {0}")]
    Thread(String),
}

/// Configuration (JSON over the C interface; every field optional).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Queue slots between the hooks and the scan thread (events beyond are dropped).
    pub queue_capacity: usize,
    /// Sleep of the scan thread when the queue is empty, µs.
    pub poll_us: u64,
    /// Seconds between `PSVI` report lines.
    pub report_seconds: f64,
    /// A `PSVI-JSON` snapshot every this many reports (and at shutdown).
    pub json_every: u64,
    /// Every 2^n-th hook call is timed.
    pub hook_sample_shift: u32,
    /// Register-file hashes after every segment (verify output; costs scan time).
    pub hash_segments: bool,
    /// Start with the observer on (else it waits for `psvi_ffi_set_enabled(1)`).
    pub start_enabled: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            queue_capacity: 1 << 16,
            poll_us: 100,
            report_seconds: 5.0,
            json_every: 6,
            hook_sample_shift: 4,
            hash_segments: false,
            start_enabled: true,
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

    pub fn scan_config(&self) -> psvi_scan::ScanConfig {
        psvi_scan::ScanConfig {
            hash_segments: self.hash_segments,
            ..Default::default()
        }
    }
}

/// One PSVI observer: the queue, the scan thread and what it publishes.
pub struct Runtime {
    intake: Arc<Intake>,
    published: Arc<Mutex<Published>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Runtime {
    /// Starts the scan thread.
    pub fn start(cfg: Config, mem: HostMemory, log: HostLog) -> Result<Self, Error> {
        let (tx, rx) = std::sync::mpsc::sync_channel(cfg.queue_capacity.clamp(16, 1 << 24));
        let intake = Arc::new(Intake::new(tx, cfg.hook_sample_shift));
        intake.enabled.store(cfg.start_enabled, Relaxed);
        let published = Arc::new(Mutex::new(Published::default()));
        let w = Worker {
            cfg,
            rx,
            intake: intake.clone(),
            mem,
            log,
            published: published.clone(),
        };
        let thread = std::thread::Builder::new()
            .name("psvi-scan".into())
            .spawn(move || w.run())
            .map_err(|e| Error::Thread(e.to_string()))?;
        Ok(Self {
            intake,
            published,
            thread: Mutex::new(Some(thread)),
        })
    }

    /// The hooks.
    pub fn intake(&self) -> &Intake {
        &self.intake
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
        self.intake.send_control(Msg::Stop);
        let handle = self.thread.lock().ok().and_then(|mut t| t.take());
        if let Some(h) = handle {
            let _ = h.join();
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.shutdown();
    }
}
