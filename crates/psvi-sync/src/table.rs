//! The label table and the completion loop (ARCHITECTURE §6).
//!
//! Producers (the submit stage) schedule guest label writes against a completion value of the
//! host queue. One completion thread runs [`LabelTable::run_completion`]: it blocks in the
//! [`CompletionSource`] until the oldest scheduled value is reached, applies every write with a
//! completion value `<=` the reached value through the [`GuestSyncSink`] in schedule order
//! (coalescing per address where the guest predicate permits), then wakes the waiters parked on
//! those addresses. Nothing polls.

use rustc_hash::FxHashMap as HashMap;
use std::collections::VecDeque;
use std::sync::Arc;

use crate::SyncError;
pub use psvi_ir::resolved::Width;
use crate::label::label_reached;
use crate::prims::{Condvar, Mutex, lock, wait};

/// Something that completes monotonically increasing 64-bit values (a timeline semaphore).
pub trait CompletionSource: Send + Sync {
    /// Error of the source (for example a lost device).
    type Error: std::fmt::Display;
    /// The value known to be complete now (non-blocking).
    fn completed(&self) -> Result<u64, Self::Error>;
    /// Blocks until at least `value` is complete and returns the complete value (`>= value`).
    fn wait_for(&self, value: u64) -> Result<u64, Self::Error>;
}

/// Receives the guest-visible effects of completion. Called only from the completion thread, with
/// no lock of this crate held.
///
/// Deprecated duplicate of [`psvi_host::GuestSync`] (REVIEW-1 F13): use
/// [`LabelTable::apply_through_host`] / [`LabelTable::run_completion_host`] with the host trait.
/// Kept (and implemented by [`HostSync`]) while other crates' tests still implement it.
#[deprecated(note = "implement psvi_host::GuestSync and use LabelTable::*_host")]
pub trait GuestSyncSink {
    /// Writes a 64-bit label value to guest memory (full 64 bits, id byte included).
    fn write_label(&mut self, address: u64, value: u64);
    /// Writes a 32-bit label value. Default: nothing is written (sinks that schedule only
    /// 64-bit labels); a 64-bit store would clobber the next guest dword.
    fn write_label32(&mut self, _address: u64, _value: u32) {}
    /// All host work up to `value` is complete (and all its label writes were issued).
    fn completion_reached(&mut self, _value: u64) {}
}

/// Adapts a [`psvi_host::GuestSync`] to the label table's sink: writes labels through the host
/// and wakes guest threads waiting on each written address. Write failures are counted.
pub struct HostSync<'a> {
    pub host: &'a dyn psvi_host::GuestSync,
    /// Label writes the host refused.
    pub failed: u64,
}

impl<'a> HostSync<'a> {
    pub fn new(host: &'a dyn psvi_host::GuestSync) -> Self {
        Self { host, failed: 0 }
    }
}

#[allow(deprecated)]
impl GuestSyncSink for HostSync<'_> {
    fn write_label(&mut self, address: u64, value: u64) {
        match self.host.write_label(address, value) {
            Ok(()) => self.host.wake(address),
            Err(_) => self.failed += 1,
        }
    }
    fn write_label32(&mut self, address: u64, value: u32) {
        match self.host.write_label32(address, value) {
            Ok(()) => self.host.wake(address),
            Err(_) => self.failed += 1,
        }
    }
}


/// One scheduled guest label write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LabelWrite {
    /// Guest address of the 64-bit label.
    pub address: u64,
    /// Value to write.
    pub value: u64,
}

/// Behaviour switches.
#[derive(Debug, Clone, Copy)]
pub struct LabelTableConfig {
    /// Write only the newest value per address within one completion batch. Legal because any
    /// later value satisfies every earlier target [K4 §1].
    pub coalesce: bool,
}

impl Default for LabelTableConfig {
    fn default() -> Self {
        Self { coalesce: true }
    }
}

/// Counters, for observability.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LabelStats {
    pub scheduled: u64,
    pub written: u64,
    pub coalesced: u64,
    pub batches: u64,
}

struct Sched {
    pending: VecDeque<(u64, LabelWrite, Width)>,
    last_completion: u64,
    last_value: HashMap<u64, u64>,
    shutdown: bool,
    stats: LabelStats,
}

struct AddrWait {
    cv: Arc<Condvar>,
    parked: usize,
}

struct Waits {
    /// Values written so far, per address.
    values: HashMap<u64, u64>,
    /// Condition variables of addresses with parked waiters.
    parked: HashMap<u64, AddrWait>,
    /// Highest completion value applied.
    completed: u64,
    /// Set when no more writes will come (shutdown drained or source failed).
    end: Option<SyncError>,
}

/// The label table. Share it with `Arc`; exactly one thread runs [`Self::run_completion`].
pub struct LabelTable {
    config: LabelTableConfig,
    sched: Mutex<Sched>,
    sched_cv: Condvar,
    waits: Mutex<Waits>,
    completion_cv: Condvar,
}

impl LabelTable {
    #[must_use]
    pub fn new(config: LabelTableConfig) -> Self {
        Self {
            config,
            sched: Mutex::new(Sched {
                pending: VecDeque::new(),
                last_completion: 0,
                last_value: HashMap::default(),
                shutdown: false,
                stats: LabelStats::default(),
            }),
            sched_cv: Condvar::new(),
            waits: Mutex::new(Waits {
                values: HashMap::default(),
                parked: HashMap::default(),
                completed: 0,
                end: None,
            }),
            completion_cv: Condvar::new(),
        }
    }

    /// Schedules `write` to happen once the source reaches `completion`. Completion values must be
    /// non-decreasing across calls, and per address the label value must not move backwards
    /// (wrap-aware 56-bit `>=`).
    pub fn schedule(&self, completion: u64, write: LabelWrite) -> Result<(), SyncError> {
        self.schedule_width(completion, write, Width::U64)
    }

    /// Schedules the contract's label (address, value, width): a 32-bit label is written with
    /// a 32-bit store of the low half (a 64-bit store would clobber the next guest dword).
    pub fn schedule_label(
        &self,
        completion: u64,
        label: psvi_ir::resolved::LabelTarget,
    ) -> Result<(), SyncError> {
        let value = match label.width {
            Width::U32 => label.value & 0xffff_ffff,
            Width::U64 => label.value,
        };
        let write = LabelWrite {
            address: label.address,
            value,
        };
        self.schedule_width(completion, write, label.width)
    }

    fn schedule_width(
        &self,
        completion: u64,
        write: LabelWrite,
        width: Width,
    ) -> Result<(), SyncError> {
        let mut g = lock(&self.sched);
        if g.shutdown {
            return Err(SyncError::Closed);
        }
        if completion < g.last_completion {
            return Err(SyncError::CompletionNotMonotonic {
                value: completion,
                previous: g.last_completion,
            });
        }
        // 32-bit labels (drain counters) are not 56-bit timeline values: no order check.
        if let Some(&previous) = g.last_value.get(&write.address)
            && width == Width::U64
            && !label_reached(write.value, previous)
        {
            return Err(SyncError::LabelNotMonotonic {
                address: write.address,
                value: write.value,
                previous,
            });
        }
        g.last_completion = completion;
        g.last_value.insert(write.address, write.value);
        g.stats.scheduled += 1;
        let was_empty = g.pending.is_empty();
        g.pending.push_back((completion, write, width));
        drop(g);
        if was_empty {
            self.sched_cv.notify_one();
        }
        Ok(())
    }

    /// Requests shutdown: the completion loop applies everything already scheduled, then ends and
    /// wakes all remaining waiters with [`SyncError::Closed`].
    pub fn shutdown(&self) {
        lock(&self.sched).shutdown = true;
        self.sched_cv.notify_all();
    }

    /// Counters so far.
    #[must_use]
    pub fn stats(&self) -> LabelStats {
        lock(&self.sched).stats
    }

    /// Blocks until a write is pending (returns its completion value) or shutdown is requested with
    /// nothing pending (returns `None`).
    pub fn next_target(&self) -> Option<u64> {
        let mut g = lock(&self.sched);
        loop {
            if let Some(&(c, _, _)) = g.pending.front() {
                return Some(c);
            }
            if g.shutdown {
                return None;
            }
            g = wait(&self.sched_cv, g);
        }
    }

    /// Applies all writes scheduled with completion `<= reached`, in order, then wakes waiters.
    /// Returns the number of label writes issued to the sink.
    pub fn apply_through<K: GuestSyncSink + ?Sized>(&self, reached: u64, sink: &mut K) -> usize {
        let mut batch: Vec<(LabelWrite, Width)> = Vec::new();
        {
            let mut g = lock(&self.sched);
            while let Some(&(c, w, width)) = g.pending.front() {
                if c > reached {
                    break;
                }
                g.pending.pop_front();
                batch.push((w, width));
            }
            let n = batch.len();
            if self.config.coalesce && n > 1 {
                // Keep the last write per address, at the position of its last occurrence.
                let mut seen: HashMap<u64, ()> =
                    HashMap::with_capacity_and_hasher(n, Default::default());
                let mut keep = vec![false; n];
                for i in (0..n).rev() {
                    if seen.insert(batch[i].0.address, ()).is_none() {
                        keep[i] = true;
                    }
                }
                let mut i = 0;
                batch.retain(|_| {
                    let k = keep[i];
                    i += 1;
                    k
                });
            }
            g.stats.coalesced += (n - batch.len()) as u64;
            g.stats.written += batch.len() as u64;
            g.stats.batches += 1;
        }
        // Guest writes happen with no lock held.
        for (w, width) in &batch {
            match width {
                Width::U64 => sink.write_label(w.address, w.value),
                Width::U32 => sink.write_label32(w.address, w.value as u32),
            }
        }
        sink.completion_reached(reached);
        let mut g = lock(&self.waits);
        if reached > g.completed {
            g.completed = reached;
        }
        for (w, _) in &batch {
            g.values.insert(w.address, w.value);
            if let Some(p) = g.parked.get(&w.address) {
                p.cv.notify_all();
            }
        }
        drop(g);
        self.completion_cv.notify_all();
        batch.len()
    }

    /// [`Self::apply_through`] with the host's guest-sync interface as the sink. Returns the
    /// number of label writes issued.
    pub fn apply_through_host(&self, reached: u64, host: &dyn psvi_host::GuestSync) -> usize {
        let mut sink = HostSync::new(host);
        #[allow(deprecated)]
        self.apply_through(reached, &mut sink)
    }

    /// [`Self::run_completion`] with the host's guest-sync interface as the sink.
    pub fn run_completion_host<S>(
        &self,
        source: &S,
        host: &dyn psvi_host::GuestSync,
    ) -> Result<(), SyncError>
    where
        S: CompletionSource + ?Sized,
    {
        let mut sink = HostSync::new(host);
        #[allow(deprecated)]
        self.run_completion(source, &mut sink)
    }

    /// The completion loop. Runs until shutdown is requested and everything scheduled is applied,
    /// or until the source fails (then all waiters are woken with [`SyncError::SourceFailed`]).
    pub fn run_completion<S, K>(&self, source: &S, sink: &mut K) -> Result<(), SyncError>
    where
        S: CompletionSource + ?Sized,
        K: GuestSyncSink + ?Sized,
    {
        let result = loop {
            let Some(target) = self.next_target() else {
                break Ok(());
            };
            match source.wait_for(target) {
                Ok(reached) => {
                    self.apply_through(reached.max(target), sink);
                }
                Err(e) => break Err(SyncError::SourceFailed(e.to_string())),
            }
        };
        let end = match &result {
            Ok(()) => SyncError::Closed,
            Err(e) => e.clone(),
        };
        if result.is_err() {
            lock(&self.sched).shutdown = true;
        }
        let mut g = lock(&self.waits);
        g.end = Some(end);
        for p in g.parked.values() {
            p.cv.notify_all();
        }
        drop(g);
        self.completion_cv.notify_all();
        result
    }

    /// The value last written to `address` by this table.
    #[must_use]
    pub fn current_label(&self, address: u64) -> Option<u64> {
        lock(&self.waits).values.get(&address).copied()
    }

    /// The highest completion value applied so far.
    #[must_use]
    pub fn completed(&self) -> u64 {
        lock(&self.waits).completed
    }

    /// Parks the calling thread until the label at `address` reaches `target` (the guest's
    /// predicate) and returns the value that satisfied it. Fails if the table ends first.
    pub fn wait_label(&self, address: u64, target: u64) -> Result<u64, SyncError> {
        let mut g = lock(&self.waits);
        if let Some(&v) = g.values.get(&address) {
            if label_reached(v, target) {
                return Ok(v);
            }
        }
        if let Some(e) = &g.end {
            return Err(e.clone());
        }
        let cv = {
            let entry = g.parked.entry(address).or_insert_with(|| AddrWait {
                cv: Arc::new(Condvar::new()),
                parked: 0,
            });
            entry.parked += 1;
            Arc::clone(&entry.cv)
        };
        let result = loop {
            g = wait(&cv, g);
            if let Some(&v) = g.values.get(&address) {
                if label_reached(v, target) {
                    break Ok(v);
                }
            }
            if let Some(e) = &g.end {
                break Err(e.clone());
            }
        };
        if let Some(entry) = g.parked.get_mut(&address) {
            entry.parked -= 1;
            if entry.parked == 0 {
                g.parked.remove(&address);
            }
        }
        result
    }

    /// Parks until completion value `value` has been applied (for example chunk-reuse permission).
    pub fn wait_completion(&self, value: u64) -> Result<u64, SyncError> {
        let mut g = lock(&self.waits);
        loop {
            if g.completed >= value {
                return Ok(g.completed);
            }
            if let Some(e) = &g.end {
                return Err(e.clone());
            }
            g = wait(&self.completion_cv, g);
        }
    }

    /// Number of addresses with parked waiters (diagnostics and tests).
    #[must_use]
    pub fn parked_addresses(&self) -> usize {
        lock(&self.waits).parked.len()
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use crate::label::{LABEL_COUNTER_MASK, make_label, next_label};

    #[derive(Default)]
    struct VecSink(Vec<(u64, u64)>, Vec<u64>);
    impl GuestSyncSink for VecSink {
        fn write_label(&mut self, a: u64, v: u64) {
            self.0.push((a, v));
        }
        fn completion_reached(&mut self, v: u64) {
            self.1.push(v);
        }
    }

    #[test]
    fn applies_in_order_and_coalesces() {
        let t = LabelTable::new(LabelTableConfig::default());
        t.schedule(
            1,
            LabelWrite {
                address: 0x100,
                value: 1,
            },
        )
        .unwrap();
        t.schedule(
            2,
            LabelWrite {
                address: 0x200,
                value: 7,
            },
        )
        .unwrap();
        t.schedule(
            2,
            LabelWrite {
                address: 0x100,
                value: 2,
            },
        )
        .unwrap();
        t.schedule(
            5,
            LabelWrite {
                address: 0x100,
                value: 3,
            },
        )
        .unwrap();
        let mut s = VecSink::default();
        assert_eq!(t.apply_through(2, &mut s), 2);
        assert_eq!(s.0, vec![(0x200, 7), (0x100, 2)]);
        assert_eq!(t.current_label(0x100), Some(2));
        assert_eq!(t.stats().coalesced, 1);
        t.apply_through(5, &mut s);
        assert_eq!(s.0.last(), Some(&(0x100, 3)));
        assert_eq!(s.1, vec![2, 5]);
    }

    #[test]
    fn no_coalescing_writes_everything() {
        let t = LabelTable::new(LabelTableConfig { coalesce: false });
        for v in 1..=4 {
            t.schedule(
                v,
                LabelWrite {
                    address: 8,
                    value: v,
                },
            )
            .unwrap();
        }
        let mut s = VecSink::default();
        assert_eq!(t.apply_through(10, &mut s), 4);
        assert_eq!(
            s.0.iter().map(|x| x.1).collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
    }

    #[test]
    fn rejects_backwards() {
        let t = LabelTable::new(LabelTableConfig::default());
        t.schedule(
            3,
            LabelWrite {
                address: 8,
                value: 10,
            },
        )
        .unwrap();
        assert!(matches!(
            t.schedule(
                2,
                LabelWrite {
                    address: 9,
                    value: 1
                }
            ),
            Err(SyncError::CompletionNotMonotonic { .. })
        ));
        assert!(matches!(
            t.schedule(
                3,
                LabelWrite {
                    address: 8,
                    value: 9
                }
            ),
            Err(SyncError::LabelNotMonotonic { .. })
        ));
    }

    #[test]
    fn wraparound_values_are_accepted_and_satisfy_waiters() {
        let t = LabelTable::new(LabelTableConfig::default());
        let near = make_label(0, LABEL_COUNTER_MASK - 1);
        let mut v = near;
        for c in 1..=4 {
            t.schedule(
                c,
                LabelWrite {
                    address: 8,
                    value: v,
                },
            )
            .unwrap();
            v = next_label(v);
        }
        let mut s = VecSink::default();
        t.apply_through(4, &mut s);
        let last = t.current_label(8).unwrap();
        assert_eq!(last, make_label(0, 1));
        assert_eq!(
            t.wait_label(8, near),
            Ok(last),
            "wrapped value satisfies the pre-wrap target"
        );
    }

    #[test]
    fn waiter_fails_on_end() {
        let t = LabelTable::new(LabelTableConfig::default());
        struct Src;
        impl CompletionSource for Src {
            type Error = String;
            fn completed(&self) -> Result<u64, String> {
                Ok(0)
            }
            fn wait_for(&self, _: u64) -> Result<u64, String> {
                Err("device lost".into())
            }
        }
        t.schedule(
            1,
            LabelWrite {
                address: 8,
                value: 1,
            },
        )
        .unwrap();
        std::thread::scope(|sc| {
            let h = sc.spawn(|| t.wait_label(8, 1));
            let r = t.run_completion(&Src, &mut VecSink::default());
            assert!(matches!(r, Err(SyncError::SourceFailed(_))));
            assert!(matches!(h.join().unwrap(), Err(SyncError::SourceFailed(_))));
        });
    }
}
