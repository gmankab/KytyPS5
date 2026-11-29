//! The producer side: what runs on the game's threads. Each hook builds one plain event and
//! hands it to a bounded queue with `try_send`. No guest memory is read, no lock is held, and a
//! full queue drops the event (counted) instead of blocking the game: PSVI is an observer.
//!
//! Waking: the scan thread blocks when the queue is empty (no polling, ARCHITECTURE §6). It
//! announces that in `parked` before it re-checks the queue and parks; a hook reads the flag
//! after its send (Dekker pattern, both sides SeqCst) and only then pays for a wake-up, a
//! system call. While the scan thread is busy, which is when events arrive in bursts, a hook
//! costs no system call. With `wake_min_pending > 1` a hook leaves a parked scan thread asleep
//! until that many events wait (suspend points always wake), trading lag for fewer calls.

use crate::abi::kind;
use crate::hist::bucket;
use psvi_host::IntakeEvent;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, Ordering::Relaxed, fence};
use std::sync::mpsc::{SyncSender, TrySendError};
use std::thread::Thread;
use std::time::Instant;

/// A queue message.
pub enum Msg {
    Event {
        ev: IntakeEvent,
        at: Instant,
    },
    /// Start over with a fresh scan state (sent when the observer is switched back on).
    Reset,
    /// An option change, applied by the scan thread between events.
    Option {
        name: String,
        value: i64,
    },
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
    /// The scan thread is parked or about to park (see the module comment).
    pub parked: AtomicBool,
    /// The scan thread, for wake-ups (set once it runs).
    pub consumer: OnceLock<Thread>,
    pub wakes: AtomicU64,
    /// Wake a parked scan thread only when this many events wait (suspend points always wake).
    pub wake_min_pending: AtomicU64,
    /// Every 2^shift-th hook call is timed.
    sample_mask: u64,
    pub hook_samples: AtomicU64,
    pub hook_ns_total: AtomicU64,
    pub hook_ns_max: AtomicU64,
    pub hook_hist: [AtomicU64; crate::hist::BUCKETS],
    /// Drive mode: never drop; a full queue makes the hook wait (REVIEW-1 F2).
    pub blocking: AtomicBool,
    /// Drive mode: hooks that found the queue full.
    pub full_waits: AtomicU64,
    /// Drive mode: suspend points wait for the previous one (0 = off), bounded by this many ms.
    pub suspend_wait_ms: AtomicU64,
    pub gate: std::sync::Arc<crate::drive_run::SuspendGate>,
}

impl Intake {
    pub fn new(tx: SyncSender<Msg>, sample_shift: u32, wake_min_pending: u64) -> Self {
        Self {
            tx,
            seq: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            processed: AtomicU64::new(0),
            enabled: AtomicBool::new(true),
            closed: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            consumer: OnceLock::new(),
            wakes: AtomicU64::new(0),
            wake_min_pending: AtomicU64::new(wake_min_pending.max(1)),
            sample_mask: (1u64 << sample_shift.min(20)) - 1,
            hook_samples: AtomicU64::new(0),
            hook_ns_total: AtomicU64::new(0),
            hook_ns_max: AtomicU64::new(0),
            hook_hist: std::array::from_fn(|_| AtomicU64::new(0)),
            blocking: AtomicBool::new(false),
            full_waits: AtomicU64::new(0),
            suspend_wait_ms: AtomicU64::new(0),
            gate: Default::default(),
        }
    }

    /// Events offered and not yet finished by the scan thread.
    pub fn pending(&self) -> u64 {
        self.seq
            .load(Relaxed)
            .saturating_sub(self.dropped.load(Relaxed))
            .saturating_sub(self.processed.load(Relaxed))
    }

    /// Wakes the scan thread if it is parked (and the policy wants it now).
    #[inline]
    fn maybe_wake(&self, urgent: bool) {
        // Pairs with the scan thread's SeqCst store of `parked` + fence before its last
        // queue check: either it sees our event, or we see `parked`.
        fence(Ordering::SeqCst);
        if !self.parked.load(Relaxed) {
            return;
        }
        if !urgent && self.pending() < self.wake_min_pending.load(Relaxed) {
            return;
        }
        if self.parked.swap(false, Ordering::AcqRel)
            && let Some(t) = self.consumer.get()
        {
            self.wakes.fetch_add(1, Relaxed);
            t.unpark();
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
        match self.tx.try_send(Msg::Event { ev, at }) {
            Ok(()) => self.maybe_wake(kind == kind::SUSPEND_POINT),
            Err(TrySendError::Full(m)) if self.blocking.load(Relaxed) => {
                self.full_waits.fetch_add(1, Relaxed);
                let mut m = m;
                loop {
                    self.maybe_wake(true);
                    match self.tx.try_send(m) {
                        Ok(()) => break,
                        Err(TrySendError::Full(back)) => {
                            m = back;
                            std::thread::yield_now();
                        }
                        Err(TrySendError::Disconnected(_)) => {
                            self.dropped.fetch_add(1, Relaxed);
                            break;
                        }
                    }
                }
            }
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Relaxed);
            }
        }
        if seq & self.sample_mask == 0 {
            let ns = at.elapsed().as_nanos() as u64;
            self.hook_samples.fetch_add(1, Relaxed);
            self.hook_ns_total.fetch_add(ns, Relaxed);
            self.hook_ns_max.fetch_max(ns, Relaxed);
            self.hook_hist[bucket(ns)].fetch_add(1, Relaxed);
        }
    }

    /// Offline hosts: an event with its flags, frame and origin as recorded (seq assigned
    /// here, as for the hooks).
    pub fn push_event(&self, mut ev: IntakeEvent) {
        if !self.enabled.load(Relaxed) || self.closed.load(Relaxed) {
            return;
        }
        let at = Instant::now();
        ev.seq = self.seq.fetch_add(1, Relaxed);
        let urgent = ev.kind == kind::SUSPEND_POINT;
        // Offline: block instead of dropping (the replay must see every event).
        let mut m = Msg::Event { ev, at };
        loop {
            match self.tx.try_send(m) {
                Ok(()) => {
                    self.maybe_wake(urgent);
                    return;
                }
                Err(TrySendError::Full(back)) => {
                    m = back;
                    self.maybe_wake(true);
                    std::thread::yield_now();
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.dropped.fetch_add(1, Relaxed);
                    return;
                }
            }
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
        let wait_ms = self.suspend_wait_ms.load(Relaxed);
        if wait_ms == 0 || !self.enabled.load(Relaxed) || self.closed.load(Relaxed) {
            self.push(kind::SUSPEND_POINT, 0, 0, 0, 0);
            return;
        }
        // Drive mode: like the reference, the guest's frame end waits until the previous
        // suspend point was executed (its segments completed).
        let n = self.gate.issued.fetch_add(1, Relaxed) + 1;
        self.push(kind::SUSPEND_POINT, 0, 0, 0, n);
        self.gate
            .wait_previous(n, std::time::Duration::from_millis(wait_ms));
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
        if self.blocking.load(Relaxed) {
            // Drive mode: PSVI is the GPU; it cannot be switched off.
            return;
        }
        let was = self.enabled.load(Relaxed);
        if on && !was {
            self.send_control_nowait(Msg::Reset);
        }
        self.enabled.store(on, Relaxed);
    }

    /// Non-blocking send of a control message (lost when the queue is full: returns false);
    /// wakes the scan thread.
    pub fn send_control_nowait(&self, m: Msg) -> bool {
        let ok = self.tx.try_send(m).is_ok();
        if ok {
            self.maybe_wake(true);
        }
        ok
    }

    /// Blocking send of a control message (not used on game threads).
    pub fn send_control(&self, m: Msg) -> bool {
        // Wake first: a full queue only drains if the scan thread runs.
        self.maybe_wake(true);
        let ok = self.tx.send(m).is_ok();
        self.maybe_wake(true);
        ok
    }
}
