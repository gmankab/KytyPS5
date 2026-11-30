//! Ownership classes A-E (ARCHITECTURE §7) and the per-frame change epochs.
//!
//! Two halves:
//! - [`ChangeTable`] (shared, `Sync`, lock-free): [`ChangeTable::changed`] answers "was any byte of
//!   this range written by the CPU after epoch E" for the caches, from a per-page table
//!   (`state << 56 | epoch`) with a per-2-MiB summary so large clean textures are answered with a
//!   few loads. Unknown pages answer "changed" and are queued for tracking (lazy registration),
//!   so the tracked set converges to what the GPU actually reads.
//! - [`FrameDriver`] (one owner thread, the frame boundary): applies declarations, arms queued
//!   ranges, runs the write tracker once per frame, stamps written pages with the new epoch,
//!   reports slot-granular descriptor-table changes, drains class E fetches, advances the epoch.
//!
//! Epoch rule: [`FrameDriver::begin_frame`] returns the new epoch `F`; caches read guest bytes
//! during frame `F` and remember `F`. Writes detected at the start of frame `F + 1` (they
//! happened after the collect at the start of `F`) are stamped `F + 1`, and
//! `changed(range, F)` is `stamp > F`. Newly armed pages are stamped with the epoch of the
//! frame they were armed in, so a read made before tracking started is re-done once.
//!
//! Class -> mechanism:
//!
//! | Class | Mechanism | `changed()` |
//! |---|---|---|
//! | A per-frame (chunk pool) | none (uploaded per released segment) | always true |
//! | B long-lived | write tracker (async write-protect scan; fallback: protection faults) | stamp > epoch |
//! | B hot (small, written every frame) | content hash compare at the frame boundary | stamp > epoch |
//! | C GPU-only | none | false |
//! | D sync words | none (written by the complete stage) | false |
//! | E GPU-written, CPU-read | inaccessible + fetch on fault ([`crate::gpu_owned`]) | false until fetched, then B |
//!
//! No path reachable from a game thread takes a lock: game threads never call into this module
//! (only the tracker's fault hook, which is lock-free, and the in-kernel write-protect path).

// OS interface module: unsafe allowed for forwards the register contract (declare, first sightings) and allocates zeroed atomic tables; each block states its contract.
#![allow(unsafe_code)]

use crate::descriptor::{DescriptorTable, TableView};
#[cfg(any(unix, windows))]
use crate::gpu_owned::GpuOwned;
use crate::hash::HashTracker;
use crate::ranges::{RangeSet, page_align};
use crate::tracker::{CollectStats, TrackerKind, WriteTracker};
use crate::util::{thread_cpu_ns, zeroed_u64};
use crate::{Error, PAGE, Result};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

/// Ownership class of a guest range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    /// CPU-written per frame (command-chunk pool).
    A,
    /// CPU-written, long-lived: write tracking.
    B,
    /// CPU-written, long-lived, small and written nearly every frame: hashing.
    BHot,
    /// GPU-written, GPU-read.
    C,
    /// Sync words.
    D,
    /// GPU-written, CPU-read.
    E,
}

const S_UNKNOWN: u64 = 0;
const S_REQUESTED: u64 = 1;
const S_B: u64 = 2;
const S_BHOT: u64 = 3;
const S_A: u64 = 4;
const S_C: u64 = 5;
const S_D: u64 = 6;
const S_E: u64 = 7;
const EPOCH_MASK: u64 = (1 << 56) - 1;
const BLOCK_PAGES: u64 = 512;

fn state_of(c: Class) -> u64 {
    match c {
        Class::A => S_A,
        Class::B => S_B,
        Class::BHot => S_BHOT,
        Class::C => S_C,
        Class::D => S_D,
        Class::E => S_E,
    }
}

/// States whose answer needs no per-page look when the block's newest stamp is old.
fn fast_ok(s: u64) -> bool {
    matches!(s, S_B | S_BHOT | S_C | S_D | S_E)
}

enum Msg {
    Declare(Range<u64>, Class),
    Track(Range<u64>),
    Forget(Range<u64>),
    Written(Range<u64>),
}

/// Query-side counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct QueryCounters {
    pub queries: u64,
    pub changed: u64,
    pub pages_checked: u64,
    pub blocks_skipped: u64,
    pub outside_window: u64,
    pub track_requests: u64,
}

/// The shared, lock-free query side.
pub struct ChangeTable {
    base: u64,
    pages: u64,
    page: Box<[AtomicU64]>,
    block_epoch: Box<[AtomicU64]>,
    block_ok: Box<[AtomicU32]>,
    epoch: AtomicU64,
    /// `mpsc::Sender` is `Sync` and lock-free on send (no mutex on the query path).
    tx: Sender<Msg>,
    queries: AtomicU64,
    changed_n: AtomicU64,
    pages_checked: AtomicU64,
    blocks_skipped: AtomicU64,
    outside: AtomicU64,
    requests: AtomicU64,
}

impl ChangeTable {
    /// The epoch of the current frame.
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    #[inline]
    fn idx(&self, addr: u64) -> Option<u64> {
        let p = addr.checked_sub(self.base)? / PAGE;
        (p < self.pages).then_some(p)
    }

    /// True if any byte of `range` may have been written by the CPU after `epoch` (the frame in
    /// which the caller last read it). Lock-free; safe to call from any number of threads.
    pub fn changed(&self, range: Range<u64>, epoch: u64) -> bool {
        self.queries.fetch_add(1, Ordering::Relaxed);
        if range.is_empty() {
            return false;
        }
        let r = page_align(range);
        let (Some(first), Some(last)) = (self.idx(r.start), self.idx(r.end - 1)) else {
            self.outside.fetch_add(1, Ordering::Relaxed);
            self.changed_n.fetch_add(1, Ordering::Relaxed);
            return true;
        };
        let mut changed = false;
        let mut req_start: Option<u64> = None;
        let mut checked = 0u64;
        let mut skipped = 0u64;
        let mut p = first;
        while p <= last {
            let b = p / BLOCK_PAGES;
            let b_end = ((b + 1) * BLOCK_PAGES).min(last + 1);
            if p % BLOCK_PAGES == 0
                && b_end - p == BLOCK_PAGES
                && self.block_ok[b as usize].load(Ordering::Acquire) as u64 == BLOCK_PAGES
                && self.block_epoch[b as usize].load(Ordering::Acquire) <= epoch
            {
                skipped += 1;
                if let Some(s) = req_start.take() {
                    self.request(s, p);
                }
                p = b_end;
                continue;
            }
            checked += 1;
            let w = self.page[p as usize].load(Ordering::Acquire);
            let st = w >> 56;
            match st {
                S_UNKNOWN => {
                    changed = true;
                    if self.page[p as usize]
                        .compare_exchange(w, S_REQUESTED << 56, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        req_start.get_or_insert(p);
                    } else if let Some(s) = req_start.take() {
                        self.request(s, p);
                    }
                }
                S_REQUESTED | S_A => {
                    changed = true;
                    if let Some(s) = req_start.take() {
                        self.request(s, p);
                    }
                }
                S_B | S_BHOT => {
                    if w & EPOCH_MASK > epoch {
                        changed = true;
                    }
                    if let Some(s) = req_start.take() {
                        self.request(s, p);
                    }
                }
                _ => {
                    if let Some(s) = req_start.take() {
                        self.request(s, p);
                    }
                }
            }
            p += 1;
        }
        if let Some(s) = req_start {
            self.request(s, last + 1);
        }
        self.pages_checked.fetch_add(checked, Ordering::Relaxed);
        self.blocks_skipped.fetch_add(skipped, Ordering::Relaxed);
        if changed {
            self.changed_n.fetch_add(1, Ordering::Relaxed);
        }
        changed
    }

    fn request(&self, first: u64, end: u64) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let r = self.base + first * PAGE..self.base + end * PAGE;
        let _ = self.tx.send(Msg::Track(r));
    }

    /// Queues a class declaration (applied at the next frame boundary). Callable from any
    /// non-game thread.
    pub fn declare(&self, range: Range<u64>, class: Class) {
        let _ = self.tx.send(Msg::Declare(range, class));
    }

    /// Queues "this range was unmapped or re-mapped": tracking state is dropped.
    pub fn forget(&self, range: Range<u64>) {
        let _ = self.tx.send(Msg::Forget(range));
    }

    /// Queues "these bytes were (or are about to be) rewritten by a writer no page tracker sees"
    /// (streamed data landing through the backing alias, a dynamic-resource lock): at the next
    /// frame boundary its tracked pages are stamped with the new epoch, exactly like pages the
    /// tracker found written. Pages not tracked yet already answer "changed".
    ///
    /// Epoch rule: an event sent during frame `F` is stamped `F + 1` at the boundary, so a cache
    /// that read the range in frame `F` (before or after the write) re-reads it once.
    pub fn written(&self, range: Range<u64>) {
        let _ = self.tx.send(Msg::Written(range));
    }

    /// Class of the page holding `addr` (None: unknown or not yet armed).
    pub fn class_of(&self, addr: u64) -> Option<Class> {
        let p = self.idx(addr)?;
        Some(match self.page[p as usize].load(Ordering::Acquire) >> 56 {
            S_A => Class::A,
            S_B => Class::B,
            S_BHOT => Class::BHot,
            S_C => Class::C,
            S_D => Class::D,
            S_E => Class::E,
            _ => return None,
        })
    }

    pub fn query_counters(&self) -> QueryCounters {
        QueryCounters {
            queries: self.queries.load(Ordering::Relaxed),
            changed: self.changed_n.load(Ordering::Relaxed),
            pages_checked: self.pages_checked.load(Ordering::Relaxed),
            blocks_skipped: self.blocks_skipped.load(Ordering::Relaxed),
            outside_window: self.outside.load(Ordering::Relaxed),
            track_requests: self.requests.load(Ordering::Relaxed),
        }
    }

    /// Sets the state of pages `[first, end)`; driver only. `stamp`: new epoch for B pages.
    fn set_state(&self, first: u64, end: u64, st: u64, stamp: u64) {
        for p in first..end {
            let old = self.page[p as usize].load(Ordering::Acquire);
            let new = st << 56 | (stamp & EPOCH_MASK);
            self.page[p as usize].store(new, Ordering::Release);
            let b = (p / BLOCK_PAGES) as usize;
            match (fast_ok(old >> 56), fast_ok(st)) {
                (false, true) => {
                    self.block_ok[b].fetch_add(1, Ordering::AcqRel);
                }
                (true, false) => {
                    self.block_ok[b].fetch_sub(1, Ordering::AcqRel);
                }
                _ => {}
            }
            if st == S_B || st == S_BHOT {
                self.block_epoch[b].fetch_max(stamp, Ordering::AcqRel);
            }
        }
    }

    /// Stamps written pages (only tracked states change).
    fn stamp(&self, first: u64, end: u64, stamp: u64) -> u64 {
        let mut n = 0;
        let mut last_block = u64::MAX;
        for p in first..end {
            let w = self.page[p as usize].load(Ordering::Acquire);
            let st = w >> 56;
            if st == S_B || st == S_BHOT {
                self.page[p as usize].store(st << 56 | (stamp & EPOCH_MASK), Ordering::Release);
                n += 1;
                let b = p / BLOCK_PAGES;
                if b != last_block {
                    self.block_epoch[b as usize].fetch_max(stamp, Ordering::AcqRel);
                    last_block = b;
                }
            }
        }
        n
    }
}

impl crate::oracle::Coherence for ChangeTable {
    fn changed(&self, range: Range<u64>, epoch: u64) -> bool {
        ChangeTable::changed(self, range, epoch)
    }
}

/// Which mechanism tracks class B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BMechanism {
    /// Asynchronous userfaultfd write-protect + PAGEMAP_SCAN, falling back to protection faults.
    Auto,
    UffdAsync,
    /// Protection faults; the host must route SIGSEGV to [`FrameDriver::fault_hooks`].
    Mprotect,
    /// Content hashing for everything (portable fallback; only for small working sets).
    Hash,
}

/// Construction parameters.
#[derive(Clone, Debug)]
pub struct Config {
    /// Guest address window covered by the page table.
    pub window: Range<u64>,
    pub b_mechanism: BMechanism,
    /// Gaps up to this many bytes between a new class B range and an already tracked one are
    /// tracked too (if their pages are still unclassified), so registrations do not split the
    /// mapping into many VMAs: the write-protect scan costs ~1 us per VMA but only ~1 ms per
    /// GiB of pages (measured), so fewer, larger ranges are much cheaper. 0 disables.
    pub coalesce_gap: u64,
}

impl Config {
    /// Defaults: [`BMechanism::Auto`], 256 KiB coalescing.
    pub fn new(window: Range<u64>) -> Self {
        Self {
            window,
            b_mechanism: BMechanism::Auto,
            coalesce_gap: 256 << 10,
        }
    }
}

/// One frame boundary's work.
#[derive(Clone, Debug, Default)]
pub struct FrameReport {
    /// Epoch of the frame that starts now.
    pub epoch: u64,
    pub tracker: Option<TrackerKind>,
    /// Class B (tracker) collect cost.
    pub collect: CollectStats,
    /// Class B hot (hash) collect cost.
    pub hashed: CollectStats,
    /// Pages whose stamp moved to `epoch`.
    pub stamped_pages: u64,
    /// Bytes newly armed this frame (declarations and first sightings).
    pub armed_bytes: u64,
    /// Ranges that could not be armed (left "always changed").
    pub arm_failures: u64,
    /// CPU time of this call on the driver thread.
    pub cpu_ns: u64,
    /// Protection faults delivered so far (only the fault mechanism).
    pub signal_faults_total: u64,
    /// Changed descriptor slots per table (`(table index, slots)`).
    pub table_changes: Vec<(usize, Vec<u32>)>,
    /// Class E ranges fetched by the CPU since the last frame.
    pub fetched: Vec<Range<u64>>,
    /// [`ChangeTable::written`] events applied and the tracked pages they stamped.
    pub written_events: u64,
    pub written_pages: u64,
    /// [`ChangeTable::forget`] events applied.
    pub forgets: u64,
    /// Class B bytes still queued for arming (see [`FrameDriver::set_arm_budget`]).
    pub pending_arm_bytes: u64,
    /// Wall time spent arming (registration + write-protect system calls) in this call.
    pub arm_wall_ns: u64,
}

/// The frame-boundary owner.
pub struct FrameDriver {
    shared: Arc<ChangeTable>,
    rx: Receiver<Msg>,
    /// Class B trackers in order of preference: a range goes to the first that accepts it
    /// (e.g. async write-protect refuses `VM_PFNMAP` mappings such as an exported dma-buf;
    /// those fall back to protection faults).
    trackers: Vec<(Box<dyn WriteTracker>, RangeSet)>,
    hot: HashTracker,
    hooks: Vec<Arc<dyn crate::signal::FaultHook>>,
    hot_set: RangeSet,
    tables: Vec<DescriptorTable>,
    #[cfg(any(unix, windows))]
    gpu: Option<GpuOwned>,
    runs: Vec<Range<u64>>,
    coalesce_gap: u64,
    /// Class B declarations waiting to be armed (bounded work per frame).
    pending: std::collections::VecDeque<Range<u64>>,
    arm_budget: u64,
    /// Memory identity ([`Self::set_aliases`]): a write seen at one guest address of aliased
    /// memory also stamps the other guest addresses of the same physical pages.
    aliases: Option<Arc<psvi_ir::alias::AliasMap>>,
}

impl FrameDriver {
    /// Builds the registry. With [`BMechanism::Mprotect`] (or `Auto` falling back to it) the
    /// host must route faults to [`Self::fault_hooks`] before the first frame.
    pub fn new(cfg: Config) -> Result<Self> {
        let base = cfg.window.start & !(PAGE - 1);
        let pages = cfg.window.end.saturating_sub(base).div_ceil(PAGE);
        if pages == 0 || pages > (1 << 32) {
            return Err(Error::Invalid(format!("window {:#x?}", cfg.window)));
        }
        let blocks = pages.div_ceil(BLOCK_PAGES) as usize;
        let (tx, rx) = channel();
        let shared = Arc::new(ChangeTable {
            base,
            pages,
            page: zeroed_u64(pages as usize),
            block_epoch: zeroed_u64(blocks),
            block_ok: (0..blocks).map(|_| AtomicU32::new(0)).collect(),
            epoch: AtomicU64::new(1),
            tx,
            queries: AtomicU64::new(0),
            changed_n: AtomicU64::new(0),
            pages_checked: AtomicU64::new(0),
            blocks_skipped: AtomicU64::new(0),
            outside: AtomicU64::new(0),
            requests: AtomicU64::new(0),
        });
        let window = base..base + pages * PAGE;
        let (trackers, hooks) = make_tracker(cfg.b_mechanism, window)?;
        let trackers = trackers.into_iter().map(|t| (t, RangeSet::new())).collect();
        Ok(Self {
            shared,
            rx,
            trackers,
            hot: HashTracker::new(),
            hooks,
            hot_set: RangeSet::new(),
            tables: Vec::new(),
            #[cfg(any(unix, windows))]
            gpu: None,
            runs: Vec::new(),
            coalesce_gap: cfg.coalesce_gap,
            pending: Default::default(),
            arm_budget: 0,
            aliases: None,
        })
    }

    /// The guest's memory identity (from the host's mapping events; replace it on every
    /// mapping change). Writes collected or declared at one guest address of an aliased page are
    /// stamped at every guest address of that page, so a cache asking through another address
    /// sees the change.
    pub fn set_aliases(&mut self, aliases: Option<Arc<psvi_ir::alias::AliasMap>>) {
        self.aliases = aliases.filter(|m| !m.is_identity());
    }

    /// Stamps the other guest addresses of the pages of `r` (aliased memory only).
    fn stamp_aliases(&self, r: &Range<u64>, stamp: u64) -> u64 {
        let Some(m) = &self.aliases else { return 0 };
        if r.is_empty() || !m.may_alias(r.start, r.end - r.start) {
            return 0;
        }
        let mut n = 0;
        let mut al = Vec::new();
        let mut p = r.start & !(PAGE - 1);
        while p < r.end {
            m.aliases(p, &mut al);
            for &a in al.iter().skip(1) {
                n += self.stamp_range(a..a + PAGE, stamp);
            }
            p += PAGE;
        }
        n
    }

    /// The shared query side.
    pub fn coherence(&self) -> Arc<ChangeTable> {
        Arc::clone(&self.shared)
    }

    /// Fault hooks the host's SIGSEGV handler must call: the protection-fault fallback
    /// tracker (only ever faults on ranges the write-protect scan refused) and class E.
    pub fn fault_hooks(&self) -> Vec<Arc<dyn crate::signal::FaultHook>> {
        #[allow(unused_mut)]
        let mut v = self.hooks.clone();
        #[cfg(any(unix, windows))]
        if let Some(g) = &self.gpu {
            v.push(g.hook());
        }
        v
    }

    pub fn tracker_kind(&self) -> TrackerKind {
        self.trackers[0].0.kind()
    }

    /// Enables class E with the host's fetch callback (see [`crate::gpu_owned`]). Call before
    /// [`Self::fault_hooks`].
    #[cfg(any(unix, windows))]
    pub fn enable_gpu_owned(&mut self, alias_offset: i64, fetch: Box<crate::gpu_owned::FetchFn>) {
        self.gpu = Some(GpuOwned::new(alias_offset, fetch));
    }

    /// Declares a class now (frame thread). Equivalent to [`ChangeTable::declare`] + the next
    /// frame boundary, but immediate.
    ///
    /// # Safety
    /// For classes B, B hot and E the range must be mapped guest memory owned by the host, and
    /// nobody else may change its protection or userfaultfd registration.
    pub unsafe fn declare(&mut self, range: Range<u64>, class: Class) -> Result<u64> {
        let e = self.shared.epoch();
        // SAFETY: forwarded contract.
        unsafe { self.apply(range, class, e) }
    }

    unsafe fn apply(&mut self, range: Range<u64>, class: Class, stamp: u64) -> Result<u64> {
        let r = page_align(range);
        let (Some(first), Some(_)) = (
            self.shared.idx(r.start),
            self.shared.idx(r.end.saturating_sub(1)),
        ) else {
            return Err(Error::OutOfWindow(r));
        };
        let end = first + (r.end - r.start) / PAGE;
        // Leave the previous mechanism.
        self.disarm(r.clone());
        let mut armed = 0;
        match class {
            Class::B => {
                // SAFETY: forwarded contract.
                unsafe { self.arm_b(r.clone(), stamp)? };
                armed = r.end - r.start;
            }
            Class::BHot => {
                // SAFETY: forwarded contract.
                unsafe { self.hot.register(r.clone())? };
                self.hot_set.insert(r.clone());
                armed = r.end - r.start;
            }
            #[cfg(not(any(unix, windows)))]
            Class::E => {
                return Err(Error::Unsupported(
                    "class E needs a fault handler port".into(),
                ));
            }
            #[cfg(any(unix, windows))]
            Class::E => {
                let g = self
                    .gpu
                    .as_ref()
                    .ok_or_else(|| Error::Unsupported("class E not enabled".into()))?;
                // SAFETY: forwarded contract.
                unsafe { g.mark(r.clone())? };
            }
            Class::A | Class::C | Class::D => {}
        }
        self.shared.set_state(first, end, state_of(class), stamp);
        Ok(armed)
    }

    /// Bounds the class B arming work per [`Self::begin_frame`] to `bytes` (0: unbounded, the
    /// default). Registering a large range write-protects every page table entry under the
    /// address-space lock, which stalls guest threads that fault or map memory meanwhile
    /// (5.4 GiB at once stalled the title for 0.3-1.4 s); queued class B declarations are armed
    /// in slices instead. Pages waiting in the queue keep answering "changed".
    pub fn set_arm_budget(&mut self, bytes: u64) {
        self.arm_budget = bytes;
    }

    /// Class B bytes still queued for arming.
    pub fn pending_arm_bytes(&self) -> u64 {
        self.pending.iter().map(|r| r.end - r.start).sum()
    }

    /// Stamps the tracked pages of `range` with the epoch of the next frame boundary, now
    /// (owner thread). Same rule as [`ChangeTable::written`].
    pub fn note_written(&mut self, range: Range<u64>) -> u64 {
        let new = self.shared.epoch() + 1;
        self.stamp_range(range.clone(), new) + self.stamp_aliases(&range, new)
    }

    fn stamp_range(&self, range: Range<u64>, stamp: u64) -> u64 {
        if range.is_empty() {
            return 0;
        }
        let r = page_align(range);
        let base = self.shared.base;
        let end_win = base + self.shared.pages * PAGE;
        let (s, e) = (r.start.max(base), r.end.min(end_win));
        if s >= e {
            return 0;
        }
        let first = (s - base) / PAGE;
        self.shared.stamp(first, first + (e - s) / PAGE, stamp)
    }

    /// Registers a descriptor table (`count` slots of `slot_size` bytes at `base`, 8-aligned)
    /// for slot-granular change reports; its range becomes class B. Returns the table index and
    /// the lock-free view.
    ///
    /// # Safety
    /// As [`Self::declare`] for class B.
    pub unsafe fn register_table(
        &mut self,
        base: u64,
        slot_size: u32,
        count: u32,
    ) -> Result<(usize, Arc<TableView>)> {
        let t = DescriptorTable::new(base, slot_size, count)?;
        let view = t.view();
        // SAFETY: forwarded contract.
        unsafe { self.declare(t.range(), Class::B)? };
        self.tables.push(t);
        Ok((self.tables.len() - 1, view))
    }

    /// The frame boundary: apply queued declarations and first sightings, collect writes, stamp
    /// them, compute descriptor slot changes, drain class E fetches, advance the epoch.
    pub fn begin_frame(&mut self) -> Result<FrameReport> {
        let c0 = thread_cpu_ns();
        let new = self.shared.epoch() + 1;
        let mut rep = FrameReport {
            epoch: new,
            tracker: Some(self.trackers[0].0.kind()),
            ..Default::default()
        };
        // Class E ranges the CPU fetched become class B (stamped: CPU may write them now).
        #[cfg(any(unix, windows))]
        if let Some(g) = &self.gpu {
            g.take_fetched(&mut rep.fetched);
        }
        let fetched = rep.fetched.clone();
        for r in fetched {
            // SAFETY: the range was declared class E under the same contract.
            match unsafe { self.apply(r, Class::B, new) } {
                Ok(n) => rep.armed_bytes += n,
                Err(_) => rep.arm_failures += 1,
            }
        }
        // Queued messages.
        let mut written: Vec<Range<u64>> = Vec::new();
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Written(r) => {
                    rep.written_events += 1;
                    written.push(r);
                }
                Msg::Declare(r, Class::B) if self.arm_budget > 0 => {
                    self.pending.push_back(page_align(r));
                }
                Msg::Declare(r, c) => {
                    // SAFETY: declarations come from the host, which owns guest memory; the
                    // contract is the one of `ChangeTable::declare`.
                    match unsafe { self.apply(r, c, new) } {
                        Ok(n) => rep.armed_bytes += n,
                        Err(_) => rep.arm_failures += 1,
                    }
                }
                Msg::Track(r) => {
                    // First sightings: only still-requested pages become B.
                    let r = page_align(r);
                    let Some(first) = self.shared.idx(r.start) else {
                        continue;
                    };
                    let n = (r.end - r.start) / PAGE;
                    let mut p = first;
                    while p < first + n {
                        if self.shared.page[p as usize].load(Ordering::Acquire) >> 56 != S_REQUESTED
                        {
                            p += 1;
                            continue;
                        }
                        let s = p;
                        while p < first + n
                            && self.shared.page[p as usize].load(Ordering::Acquire) >> 56
                                == S_REQUESTED
                        {
                            p += 1;
                        }
                        let run = self.shared.base + s * PAGE..self.shared.base + p * PAGE;
                        // SAFETY: first sightings are ranges a cache read as guest memory;
                        // guest memory is owned by the host for the process lifetime unless
                        // `forget` says otherwise. A failing registration (unmapped, foreign
                        // mapping) leaves the pages "always changed" (class A semantics).
                        match unsafe { self.arm_b(run.clone(), new) } {
                            Ok(()) => {
                                self.shared.set_state(s, p, S_B, new);
                                rep.armed_bytes += run.end - run.start;
                            }
                            Err(_) => {
                                self.shared.set_state(s, p, S_A, new);
                                rep.arm_failures += 1;
                            }
                        }
                    }
                }
                Msg::Forget(r) => {
                    rep.forgets += 1;
                    let r = page_align(r);
                    self.disarm(r.clone());
                    if let Some(first) = self.shared.idx(r.start) {
                        let end = (first + (r.end - r.start) / PAGE).min(self.shared.pages);
                        self.shared.set_state(first, end, S_UNKNOWN, 0);
                    }
                }
            }
        }
        // Bounded arming of queued class B declarations.
        if self.arm_budget > 0 && !self.pending.is_empty() {
            let w0 = std::time::Instant::now();
            let mut budget = self.arm_budget;
            while budget > 0 {
                let Some(r) = self.pending.pop_front() else {
                    break;
                };
                let take = (r.end - r.start).min(budget);
                let piece = r.start..r.start + take;
                if piece.end < r.end {
                    self.pending.push_front(piece.end..r.end);
                }
                budget -= take;
                // SAFETY: queued declarations carry the `ChangeTable::declare` contract.
                match unsafe { self.apply(piece, Class::B, new) } {
                    Ok(n) => rep.armed_bytes += n,
                    Err(_) => rep.arm_failures += 1,
                }
            }
            rep.arm_wall_ns = w0.elapsed().as_nanos() as u64;
        }
        rep.pending_arm_bytes = self.pending_arm_bytes();
        // Collect.
        self.runs.clear();
        for (t, _) in &mut self.trackers {
            rep.collect += t.collect(&mut self.runs)?;
        }
        rep.hashed = self.hot.collect(&mut self.runs)?;
        for r in &self.runs {
            let Some(first) = self.shared.idx(r.start) else {
                continue;
            };
            let end = (first + (r.end - r.start) / PAGE).min(self.shared.pages);
            rep.stamped_pages += self.shared.stamp(first, end, new);
        }
        for r in &self.runs {
            rep.stamped_pages += self.stamp_aliases(r, new);
        }
        // Writes no tracker sees (declared by the host).
        for r in written {
            rep.written_pages += self.stamp_range(r.clone(), new);
            rep.written_pages += self.stamp_aliases(&r, new);
        }
        // Descriptor tables: compare dirty slots with the shadow.
        for (i, t) in self.tables.iter_mut().enumerate() {
            let mut slots = Vec::new();
            t.update(&self.runs, new, &mut slots);
            if !slots.is_empty() {
                rep.table_changes.push((i, slots));
            }
        }
        rep.signal_faults_total = self.trackers.iter().map(|(t, _)| t.signal_faults()).sum();
        self.shared.epoch.store(new, Ordering::Release);
        rep.cpu_ns = thread_cpu_ns() - c0;
        Ok(rep)
    }

    /// The page runs the last [`Self::begin_frame`] found written (merged per tracker,
    /// ascending per tracker): audits split them by region.
    pub fn last_runs(&self) -> &[Range<u64>] {
        &self.runs
    }

    /// Bytes tracked by the write trackers and by hashing.
    pub fn tracked_bytes(&self) -> (u64, u64) {
        let b = self.trackers.iter().map(|(_, s)| s.len_bytes()).sum();
        (b, self.hot_set.len_bytes())
    }

    /// Bytes per class B tracker kind.
    pub fn tracked_by_kind(&self) -> Vec<(TrackerKind, u64)> {
        self.trackers
            .iter()
            .map(|(t, s)| (t.kind(), s.len_bytes()))
            .collect()
    }

    /// Registers `r` with the first tracker that accepts it.
    ///
    /// # Safety
    /// As [`WriteTracker::register`].
    unsafe fn arm_b(&mut self, r: Range<u64>, stamp: u64) -> Result<()> {
        // Coalesce with a nearby range of the primary tracker across unclassified gap pages.
        if self.coalesce_gap > 0 {
            let set = &self.trackers[0].1;
            let gap = self.coalesce_gap;
            let mut ext = r.clone();
            if let Some(prev) = set.ranges().iter().rev().find(|x| x.end <= r.start) {
                if r.start - prev.end <= gap && self.gap_free(prev.end..r.start) {
                    ext.start = prev.end;
                }
            }
            if let Some(next) = set.ranges().iter().find(|x| x.start >= r.end) {
                if next.start - r.end <= gap && self.gap_free(r.end..next.start) {
                    ext.end = next.start;
                }
            }
            if ext != r {
                // SAFETY: forwarded contract; gap pages lie between tracked guest ranges and are
                // only adopted when unclassified. On failure (gap not mapped) fall through.
                if unsafe { self.trackers[0].0.register(ext.clone()) }.is_ok() {
                    self.trackers[0].1.insert(ext.clone());
                    for g in [ext.start..r.start, r.end..ext.end] {
                        if let (Some(a), false) = (self.shared.idx(g.start), g.is_empty()) {
                            self.shared
                                .set_state(a, a + (g.end - g.start) / PAGE, S_B, stamp);
                        }
                    }
                    return Ok(());
                }
            }
        }
        let mut last = None;
        for (t, set) in &mut self.trackers {
            // SAFETY: forwarded contract.
            match unsafe { t.register(r.clone()) } {
                Ok(()) => {
                    set.insert(r);
                    return Ok(());
                }
                Err(e) => last = Some(e),
            }
        }
        Err(last.unwrap_or(Error::Unsupported("no class B tracker".into())))
    }

    /// True if every page of `g` is unclassified (unknown or only requested).
    fn gap_free(&self, g: Range<u64>) -> bool {
        let Some(a) = self.shared.idx(g.start) else {
            return false;
        };
        let n = (g.end - g.start) / PAGE;
        (a..a + n).all(|p| {
            let st = self.shared.page[p as usize].load(Ordering::Acquire) >> 56;
            st == S_UNKNOWN || st == S_REQUESTED
        })
    }

    /// Removes `r` from every tracker and from hashing.
    fn disarm(&mut self, r: Range<u64>) {
        for (t, set) in &mut self.trackers {
            for part in set.remove(r.clone()) {
                let _ = t.unregister(part);
            }
        }
        for part in self.hot_set.remove(r) {
            let _ = self.hot.unregister(part);
        }
    }
}

impl Drop for FrameDriver {
    fn drop(&mut self) {
        for (t, set) in &mut self.trackers {
            for r in set.ranges().to_vec() {
                let _ = t.unregister(r);
            }
        }
    }
}

type Hooks = Vec<Arc<dyn crate::signal::FaultHook>>;
type Trackers = Vec<Box<dyn WriteTracker>>;

#[cfg(target_os = "linux")]
fn make_tracker(m: BMechanism, window: Range<u64>) -> Result<(Trackers, Hooks)> {
    use crate::mprotect::MprotectTracker;
    use crate::uffd::UffdTracker;
    let mp = |window| {
        let t = MprotectTracker::new(window);
        let h: Arc<dyn crate::signal::FaultHook> = t.hook();
        (Box::new(t) as Box<dyn WriteTracker>, h)
    };
    Ok(match m {
        BMechanism::Auto => {
            let (fb, h) = mp(window);
            match UffdTracker::new() {
                Ok(t) => (vec![Box::new(t), fb], vec![h]),
                Err(_) => (vec![fb], vec![h]),
            }
        }
        BMechanism::UffdAsync => (vec![Box::new(UffdTracker::new()?)], Vec::new()),
        BMechanism::Mprotect => {
            let (t, h) = mp(window);
            (vec![t], vec![h])
        }
        BMechanism::Hash => (vec![Box::new(HashTracker::new())], Vec::new()),
    })
}

#[cfg(not(target_os = "linux"))]
fn make_tracker(m: BMechanism, _window: Range<u64>) -> Result<(Trackers, Hooks)> {
    match m {
        BMechanism::Auto | BMechanism::Hash => Ok((vec![Box::new(HashTracker::new())], Vec::new())),
        _ => Err(Error::Unsupported("mechanism needs Linux".into())),
    }
}
