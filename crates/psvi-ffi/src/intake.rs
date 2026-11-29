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
use std::sync::{Condvar, Mutex, OnceLock};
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
    /// Drive mode: hooks waiting for queue space park here (bounded waits) instead of
    /// spinning; the scan thread notifies after it took messages, only when `space_waiters`
    /// is non-zero (REVIEW-2 D6).
    space: (Mutex<()>, Condvar),
    pub space_waiters: AtomicU64,
    pub full_wait_ns: AtomicU64,
    /// Drive mode: a fatal error (scan-thread panic, scan error, lost release). Set once; the
    /// emulator polls it (`psvi_ffi_fatal`) and stops the run with this message (REVIEW-2 D5).
    pub fatal: OnceLock<String>,
    /// The last event the scan thread started on (seq, kind, addr): the fatal report names it.
    pub last_seq: AtomicU64,
    pub last_kind: AtomicU64,
    pub last_addr: AtomicU64,
    /// Interface v5: full shader registration records by code address (the 48-byte event has no
    /// room for them). Written by the registration hook (rare: shader creation), read by the
    /// scan thread when it reaches the registration event.
    pub shader_records: Mutex<std::collections::HashMap<u64, crate::abi::PsviShaderRecord>>,
    pub shader_records_in: AtomicU64,
    /// Interface v5: the latest census of direct-memory mappings (generation, ranges).
    pub phys_census: Mutex<(u64, Vec<crate::abi::PsviPhysRange>)>,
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
            space: (Mutex::new(()), Condvar::new()),
            space_waiters: AtomicU64::new(0),
            full_wait_ns: AtomicU64::new(0),
            fatal: OnceLock::new(),
            last_seq: AtomicU64::new(0),
            last_kind: AtomicU64::new(0),
            last_addr: AtomicU64::new(0),
            shader_records: Mutex::new(std::collections::HashMap::new()),
            shader_records_in: AtomicU64::new(0),
            phys_census: Mutex::new((0, Vec::new())),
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
            Err(TrySendError::Full(m)) if self.blocking.load(Relaxed) => self.wait_for_space(m),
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

    /// Drive mode, queue full: park on the space condition (1 ms bounded waits, re-checked)
    /// until the scan thread took messages; a dead scan thread (fatal / disconnected) ends it.
    #[cold]
    fn wait_for_space(&self, mut m: Msg) {
        self.full_waits.fetch_add(1, Relaxed);
        let t = Instant::now();
        self.space_waiters.fetch_add(1, Ordering::SeqCst);
        loop {
            self.maybe_wake(true);
            match self.tx.try_send(m) {
                Ok(()) => break,
                Err(TrySendError::Full(back)) => m = back,
                Err(TrySendError::Disconnected(_)) => {
                    self.dropped.fetch_add(1, Relaxed);
                    break;
                }
            }
            if self.fatal.get().is_some() || self.closed.load(Relaxed) {
                self.dropped.fetch_add(1, Relaxed);
                break;
            }
            if let Ok(g) = self.space.0.lock() {
                let _ = self
                    .space
                    .1
                    .wait_timeout(g, std::time::Duration::from_millis(1));
            }
        }
        self.space_waiters.fetch_sub(1, Ordering::SeqCst);
        self.full_wait_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }

    /// Scan thread: messages were taken; wakes hooks waiting for space (one atomic load when
    /// nobody waits).
    #[inline]
    pub fn space_freed(&self) {
        if self.space_waiters.load(Ordering::SeqCst) != 0 {
            let _g = self.space.0.lock();
            self.space.1.notify_all();
        }
    }

    /// Records a fatal error once (drive mode): later hooks stop waiting, the suspend gate
    /// stops blocking, the emulator's poll sees the message. Returns true for the first call.
    pub fn set_fatal(&self, msg: String) -> bool {
        let first = self.fatal.set(msg).is_ok();
        if first {
            self.suspend_wait_ms.store(0, Relaxed);
            self.gate.done(u64::MAX);
            self.space_freed();
        }
        first
    }

    /// The event the scan thread worked on last, for fatal reports.
    pub fn last_event(&self) -> String {
        format!(
            "seq={} kind={} addr={:#x}",
            self.last_seq.load(Relaxed),
            self.last_kind.load(Relaxed),
            self.last_addr.load(Relaxed)
        )
    }

    /// Interface v4: a guest memory event, ordered with the other hooks (one global sequence).
    pub fn mem_event(&self, kind: u32, addr: u64, len: u64) {
        self.push(crate::abi::kind::MEM_EVENT, kind as u16, addr, len, 0);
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

    /// Interface v5: a registration with its full record. The record is kept by code address
    /// (the scan thread takes it when it reaches the event); the event itself is the same as
    /// [`Self::shader`]'s, so ordering, recordings and v4 consumers are unchanged.
    pub fn shader_record(&self, r: crate::abi::PsviShaderRecord) {
        if let Ok(mut m) = self.shader_records.lock() {
            m.insert(r.code_address, r);
        }
        self.shader_records_in.fetch_add(1, Relaxed);
        self.shader(r.code_address, r.shader_type, r.code_size_bytes);
    }

    /// Interface v5: a full census of the guest's direct-memory mappings replaces the previous one.
    pub fn phys_census(&self, ranges: Vec<crate::abi::PsviPhysRange>) {
        if let Ok(mut c) = self.phys_census.lock() {
            c.0 += 1;
            c.1 = ranges;
        }
    }

    /// Offline hosts: a record known ahead of its registration event (no event is pushed).
    pub fn preload_shader_record(&self, r: crate::abi::PsviShaderRecord) {
        if let Ok(mut m) = self.shader_records.lock() {
            m.insert(r.code_address, r);
        }
    }

    /// The full record of the shader registered at `addr` (interface v5 hosts).
    pub fn shader_record_of(&self, addr: u64) -> Option<crate::abi::PsviShaderRecord> {
        self.shader_records.lock().ok()?.get(&addr).copied()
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    fn blocking_intake(cap: usize) -> (Arc<Intake>, std::sync::mpsc::Receiver<Msg>) {
        let (tx, rx) = std::sync::mpsc::sync_channel(cap);
        let i = Arc::new(Intake::new(tx, 0, 1));
        i.blocking.store(true, Relaxed);
        (i, rx)
    }

    /// Drive mode, full queue: the hook parks (no spinning) until the consumer takes a message.
    #[test]
    fn full_queue_parks_until_space() {
        let (i, rx) = blocking_intake(1);
        i.release(0x1000, 6);
        let p = {
            let i = i.clone();
            std::thread::spawn(move || i.release(0x2000, 6))
        };
        std::thread::sleep(Duration::from_millis(30));
        assert!(!p.is_finished());
        assert!(matches!(rx.recv(), Ok(Msg::Event { .. })));
        i.space_freed();
        p.join().unwrap();
        assert_eq!(i.full_waits.load(Relaxed), 1);
        assert_eq!(i.dropped.load(Relaxed), 0);
        assert!(i.full_wait_ns.load(Relaxed) >= 20_000_000);
        assert!(matches!(rx.try_recv(), Ok(Msg::Event { ev, .. }) if ev.addr == 0x2000));
    }

    /// A fatal error ends every wait: a hook on a full queue returns (event dropped), the
    /// suspend gate stops blocking.
    #[test]
    fn fatal_releases_waiters() {
        let (i, _rx) = blocking_intake(1);
        i.suspend_wait_ms.store(10_000, Relaxed);
        i.release(0x1000, 6);
        let p = {
            let i = i.clone();
            std::thread::spawn(move || i.release(0x2000, 6))
        };
        std::thread::sleep(Duration::from_millis(20));
        assert!(i.set_fatal("test".into()));
        assert!(!i.set_fatal("second".into()));
        p.join().unwrap();
        assert_eq!(i.dropped.load(Relaxed), 1);
        let t = Instant::now();
        i.gate.wait_previous(5, Duration::from_secs(10));
        assert!(t.elapsed() < Duration::from_secs(1));
        assert_eq!(i.fatal.get().map(String::as_str), Some("test"));
    }

    /// A v5 registration record is kept and its event is the plain registration event.
    #[test]
    fn shader_records_are_kept() {
        let (i, rx) = blocking_intake(8);
        let r = crate::abi::PsviShaderRecord {
            size: 48,
            shader_type: 1,
            code_address: 0x9000,
            user_data: 0x8800,
            input_semantics: 0x8900,
            num_input_semantics: 3,
            code_size_bytes: 256,
            scratch_size_dwords: 0,
            reserved: 0,
        };
        i.shader_record(r);
        assert_eq!(i.shader_record_of(0x9000), Some(r));
        assert_eq!(i.shader_record_of(0x9100), None);
        match rx.try_recv() {
            Ok(Msg::Event { ev, .. }) => {
                assert_eq!(ev.kind, kind::SHADER);
                assert_eq!((ev.addr, ev.queue, ev.aux), (0x9000, 1, 256));
            }
            _ => panic!("no event"),
        }
    }

    /// Memory events take the same sequence as the other hooks.
    #[test]
    fn mem_events_are_ordered() {
        let (i, rx) = blocking_intake(8);
        i.release(0x1000, 6);
        i.mem_event(2, 0x5000, 4096);
        i.suspend_point();
        let kinds: Vec<(u64, u16)> = rx
            .try_iter()
            .filter_map(|m| match m {
                Msg::Event { ev, .. } => Some((ev.seq, ev.kind)),
                _ => None,
            })
            .collect();
        assert_eq!(
            kinds,
            vec![(0, kind::RELEASE), (1, kind::MEM_EVENT), (2, kind::SUSPEND_POINT)]
        );
    }
}
