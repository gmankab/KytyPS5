//! The producer side: what runs on the game's threads. Each hook builds one plain event and
//! hands it to a bounded queue with `try_send`. No guest memory is read, no lock is held, and a
//! full queue drops the event (counted) instead of blocking the game: PSVI is an observer.
//! The scan thread polls the queue, so a hook never has to wake a sleeping thread.

use crate::abi::kind;
use crate::hist::bucket;
use psvi_host::IntakeEvent;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{SyncSender, TrySendError};
use std::time::Instant;

/// A queue message.
pub enum Msg {
    Event {
        ev: IntakeEvent,
        at: Instant,
    },
    /// Start over with a fresh scan state (sent when the observer is switched back on).
    Reset,
    /// Finish what is queued, then stop.
    Stop,
}

/// Producer state shared by every hook.
pub struct Intake {
    tx: SyncSender<Msg>,
    /// Sequence numbers handed out (= events offered while enabled).
    pub seq: AtomicU64,
    pub dropped: AtomicU64,
    /// Events the scan thread finished (written by the scan thread only).
    pub processed: AtomicU64,
    pub enabled: AtomicBool,
    pub closed: AtomicBool,
    /// Every 2^shift-th hook call is timed.
    sample_mask: u64,
    pub hook_samples: AtomicU64,
    pub hook_ns_total: AtomicU64,
    pub hook_ns_max: AtomicU64,
    pub hook_hist: [AtomicU64; crate::hist::BUCKETS],
}

impl Intake {
    pub fn new(tx: SyncSender<Msg>, sample_shift: u32) -> Self {
        Self {
            tx,
            seq: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            processed: AtomicU64::new(0),
            enabled: AtomicBool::new(true),
            closed: AtomicBool::new(false),
            sample_mask: (1u64 << sample_shift.min(20)) - 1,
            hook_samples: AtomicU64::new(0),
            hook_ns_total: AtomicU64::new(0),
            hook_ns_max: AtomicU64::new(0),
            hook_hist: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    /// The hook body. `kind` is one of [`crate::abi::kind`].
    #[inline]
    pub fn push(&self, kind: u16, queue: u16, addr: u64, dwords: u64, aux: u64) {
        if !self.enabled.load(Relaxed) || self.closed.load(Relaxed) {
            return;
        }
        let at = Instant::now();
        let seq = self.seq.fetch_add(1, Relaxed);
        let ev = IntakeEvent {
            seq,
            kind,
            queue,
            flags: 0,
            frame: u32::MAX,
            origin: 0,
            addr,
            dwords,
            aux,
        };
        if let Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) =
            self.tx.try_send(Msg::Event { ev, at })
        {
            self.dropped.fetch_add(1, Relaxed);
        }
        if seq & self.sample_mask == 0 {
            let ns = at.elapsed().as_nanos() as u64;
            self.hook_samples.fetch_add(1, Relaxed);
            self.hook_ns_total.fetch_add(ns, Relaxed);
            self.hook_ns_max.fetch_max(ns, Relaxed);
            self.hook_hist[bucket(ns)].fetch_add(1, Relaxed);
        }
    }

    pub fn submit(&self, queue: u32, addr: u64, dwords: u32) {
        let k = if queue == 0 {
            kind::SUBMIT
        } else {
            kind::COMPUTE_SUBMIT
        };
        self.push(k, queue as u16, addr, u64::from(dwords), 0);
    }

    pub fn release(&self, rewind: u64, exposed_dwords: u32) {
        self.push(kind::RELEASE, 0, rewind, u64::from(exposed_dwords), 0);
    }

    pub fn flip(&self, flip: u64) {
        self.push(kind::FLIP, 0, 0, 0, flip);
    }

    pub fn suspend_point(&self) {
        self.push(kind::SUSPEND_POINT, 0, 0, 0, 0);
    }

    pub fn shader(&self, addr: u64, shader_type: u32, code_bytes: u32) {
        self.push(
            kind::SHADER,
            shader_type as u16,
            addr,
            0,
            u64::from(code_bytes),
        );
    }

    /// Switches the observer on or off. Switching on resets the scan state first: events were
    /// missed, so the parked walks no longer describe the guest's chain.
    pub fn set_enabled(&self, on: bool) {
        let was = self.enabled.load(Relaxed);
        if on && !was && self.tx.try_send(Msg::Reset).is_err() {
            self.dropped.fetch_add(1, Relaxed);
        }
        self.enabled.store(on, Relaxed);
    }

    /// Blocking send of a control message (not used on game threads).
    pub fn send_control(&self, m: Msg) -> bool {
        self.tx.send(m).is_ok()
    }
}
