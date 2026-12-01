//! Windows: page protection + the host's vectored exception handler (the `VirtualProtect` port
//! of [`crate::mprotect`] on Linux, and the mechanism the old emulator's own Windows renderer
//! uses: PageManager write watchers, a 64 KiB fault window).
//!
//! Why not `MEM_WRITE_WATCH`: it exists only for private memory allocated with that flag. The
//! emulator maps guest direct memory as views of one section (`MapViewOfFile3` into
//! placeholders), which cannot carry it (see [`crate::writewatch`]).
//!
//! Model (per 4 KiB page, lock-free bit tables shared with the fault hook):
//!
//! - `known`: the tracker has looked at the page (armed it, or found it cannot be armed).
//! - `armed`: the tracker owns the page's write protection: read-only (`PAGE_READONLY` or
//!   `PAGE_EXECUTE_READ`, after `exec`) while clean, writable after a write fault until the
//!   next [`ProtectTracker::collect`] re-protects it.
//! - `dirty`: unprotected by the fault hook (reported, then re-protected by collect).
//! - `written`: reported only (declared writes, mapping and protection changes).
//!
//! Only committed, writable (`PAGE_READWRITE` / `PAGE_EXECUTE_READWRITE`) section views
//! (`MEM_MAPPED`) are armed: guest direct memory. Private memory (stacks, program image,
//! flexible memory) is never protected: the host's own system calls write into it without a
//! fault path. Sighted writable pages that cannot be armed, and ranges the owner excludes
//! ([`ProtectTracker::exclude`]), are *volatile*: every collect reports them, so a consumer
//! re-reads them instead of trusting an old copy. Read-only pages are neither (a write needs a
//! protection change first, which the host brackets).
//!
//! Race-freedom (as in [`crate::mprotect`]): the hook makes a page writable *before* setting its
//! dirty bit (it also sets it once before, which only adds a spurious report), and collect
//! takes the bit *before* re-protecting. So whenever an armed page is writable its bit is set or
//! will be set by the hook that unprotected it. A write that lands between collect taking the
//! bit and re-protecting the page is in a page that collect reports in the same call, and the
//! consumer reads the page after collect returned. Arming sets `armed` before protecting and
//! disarming restores protection before clearing `armed`, so a fault on a read-only page the
//! tracker protected always finds its bit.
//!
//! Mapping and protection changes made by others: [`ProtectTracker::begin_op`] (before; the
//! whole allocations the range touches are disarmed and their known pages reported) and
//! [`ProtectTracker::end_op`] (after) bracket them; pages inside an open operation are never
//! armed or re-protected, and their bits wait for the end. [`ProtectTracker::disarm`] alone
//! covers hosts that only announce an unmap.
//!
//! Watched pages ([`ProtectTracker::demote`]): an armed page the owner knows the CPU rewrites
//! steadily (every frame) can leave the fault path: its content is copied, it is made writable
//! again (copy first, then unprotect: a write in between faults and is reported) and from then
//! on every collect compares it with the copy and reports it when it differs. No fault on the
//! title's threads, no re-protect per frame. A write of the bytes a page already holds is not
//! reported: the owner demotes only pages whose consumer copies can never differ from guest
//! memory other than by a CPU write (memory the GPU cannot write). [`ProtectTracker::promote`]
//! arms a watched page again (armed and protected first, then compared: a write before is seen
//! by the compare, one after faults); collect promotes pages that stayed unchanged for
//! [`ProtectTracker::set_watch_cold`] collects; operations and disarming drop watched pages like
//! armed ones (reported as known pages). Collect compares in place (the host brackets every
//! unmap, so a watched page stays mapped while the owner's lock is held); demotion and promotion
//! read with `ReadProcessMemory`, and a page they cannot read is reported and forgotten.
//!
//! Address-space queries: `VirtualQuery` sizes the uniform-protection run by walking the page
//! table entries from the address, so a query inside a large view costs O(rest of the view)
//! (sighting 2.17 GiB in 10,000 ranges of a 4 GiB section took minutes). Allocation (view)
//! boundaries come from `QueryVirtualMemoryInformation(MemoryRegionInfo)` instead, which reads
//! the allocation's descriptor. Protection still needs `VirtualQuery`, but the armable regions
//! it returns (writable section views) are kept per view and reused for the pages of the region
//! not looked at yet: their protection changes only through the tracker (which restores it
//! exactly) or through operations, which drop the regions they touch, and every use checks
//! that the allocation is still the same view.

// OS interface module: unsafe allowed for VirtualProtect / VirtualQuery / QueryVirtualMemoryInformation on guest pages the host owns (owner thread and fault hook); each block states its contract.
#![allow(unsafe_code)]

use crate::signal::{FaultAction, FaultHook};
use crate::tracker::{CollectStats, TrackerKind, WriteTracker};
use crate::util::zeroed_u64;
use crate::{Error, PAGE, Result, ranges::RangeSet};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
/// PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE.
const PAGE_MODIFIERS: u32 = 0x700;
pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_PRIVATE: u32 = 0x2_0000;
pub const MEM_MAPPED: u32 = 0x4_0000;

#[repr(C)]
#[derive(Clone, Copy)]
struct MemoryBasicInformation {
    base_address: *mut c_void,
    allocation_base: *mut c_void,
    allocation_protect: u32,
    partition_id: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    kind: u32,
}

/// WIN32_MEMORY_REGION_INFORMATION: the whole allocation holding an address.
#[repr(C)]
#[derive(Clone, Copy)]
struct MemoryRegionInformation {
    allocation_base: *mut c_void,
    allocation_protect: u32,
    /// Bit 0: private memory (placeholders and reservations too); 3: pagefile-backed view.
    flags: u32,
    /// Size of the whole allocation.
    region_size: usize,
    /// Committed bytes (private memory; 0 for section views).
    commit_size: usize,
}

/// WIN32_MEMORY_INFORMATION_CLASS::MemoryRegionInfo.
const MEMORY_REGION_INFO: i32 = 0;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualProtect(addr: *mut c_void, size: usize, new: u32, old: *mut u32) -> i32;
    fn VirtualQuery(addr: *const c_void, info: *mut MemoryBasicInformation, len: usize) -> usize;
}

#[link(name = "kernelbase", kind = "raw-dylib")]
unsafe extern "system" {
    fn QueryVirtualMemoryInformation(
        process: *mut c_void,
        addr: *const c_void,
        class: i32,
        info: *mut c_void,
        size: usize,
        returned: *mut usize,
    ) -> i32;
}

/// One `VirtualQuery` region clipped to the queried range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub range: Range<u64>,
    /// Start of the allocation (section view or private allocation) holding the region.
    pub allocation_base: u64,
    pub committed: bool,
    /// `MEM_MAPPED` (section view: guest direct memory), `MEM_PRIVATE`, or 0 (free / reserved).
    pub kind: u32,
    pub protect: u32,
}

impl Region {
    /// Committed and writable (whatever kind).
    fn writable(&self) -> bool {
        self.committed && matches!(self.protect & 0xff, 0x04 | 0x08 | 0x40 | 0x80)
    }

    /// Writable section view the tracker may arm; `Some(exec)`.
    fn armable(&self) -> Option<bool> {
        if !self.committed || self.kind != MEM_MAPPED || self.protect & PAGE_MODIFIERS != 0 {
            return None;
        }
        match self.protect & 0xff {
            PAGE_READWRITE => Some(false),
            PAGE_EXECUTE_READWRITE => Some(true),
            _ => None,
        }
    }
}

fn query(addr: u64) -> Option<MemoryBasicInformation> {
    // SAFETY: zeroed MEMORY_BASIC_INFORMATION is a valid out buffer; VirtualQuery only reads
    // the address space description.
    let mut info: MemoryBasicInformation = unsafe { std::mem::zeroed() };
    let n = unsafe {
        VirtualQuery(
            addr as *const c_void,
            &mut info,
            size_of::<MemoryBasicInformation>(),
        )
    };
    (n != 0).then_some(info)
}

/// The `VirtualQuery` regions covering `range` (clipped to it), in address order.
pub fn regions(range: Range<u64>) -> Vec<Region> {
    let mut v = Vec::new();
    let mut a = range.start;
    while a < range.end {
        let Some(i) = query(a) else { break };
        let lo = i.base_address as u64;
        let hi = lo.saturating_add(i.region_size as u64);
        if hi <= a {
            break;
        }
        v.push(Region {
            range: a..hi.min(range.end),
            allocation_base: i.allocation_base as u64,
            committed: i.state == MEM_COMMIT,
            kind: i.kind,
            protect: i.protect,
        });
        a = hi;
    }
    v
}

/// The allocation holding `addr`, from its descriptor (cheap at any size, unlike `VirtualQuery`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Allocation {
    range: Range<u64>,
    /// Private memory, placeholders and reservations (not a section view).
    private: bool,
    /// Committed bytes (private memory only).
    committed: u64,
}

/// None for free memory.
fn allocation(addr: u64) -> Option<Allocation> {
    // SAFETY: zeroed WIN32_MEMORY_REGION_INFORMATION is a valid out buffer (integers and a
    // pointer); the call only reads the address space description of the current process
    // (pseudo-handle -1, GetCurrentProcess()).
    let mut info: MemoryRegionInformation = unsafe { std::mem::zeroed() };
    let ok = unsafe {
        QueryVirtualMemoryInformation(
            usize::MAX as *mut c_void,
            addr as *const c_void,
            MEMORY_REGION_INFO,
            (&raw mut info).cast(),
            size_of::<MemoryRegionInformation>(),
            std::ptr::null_mut(),
        )
    };
    let base = info.allocation_base as u64;
    let end = base.saturating_add(info.region_size as u64);
    (ok != 0 && base <= addr && addr < end).then_some(Allocation {
        range: base..end,
        private: info.flags & 1 != 0,
        committed: info.commit_size as u64,
    })
}

/// The allocation (whole section view or private allocation) holding the committed page at
/// `addr`, or None when `addr` is not committed (free, a reservation or a placeholder: those can
/// span terabytes and hold nothing the tracker knows).
pub fn allocation_span(addr: u64) -> Option<Range<u64>> {
    allocation_span_with(addr, |_| false)
}

/// [`allocation_span`]; `known_committed(allocation)` may vouch for the page at `addr` (skips
/// `VirtualQuery`).
fn allocation_span_with(
    addr: u64,
    known_committed: impl Fn(&Range<u64>) -> bool,
) -> Option<Range<u64>> {
    let a = allocation(addr)?;
    let size = a.range.end - a.range.start;
    if a.private && a.committed == 0 {
        return None;
    }
    if (a.private && a.committed >= size) || (!a.private && known_committed(&a.range)) {
        return Some(a.range);
    }
    // A section view (no commit count) or partly committed private memory: the page's state.
    (query(addr)?.state == MEM_COMMIT).then_some(a.range)
}

fn protect_raw(r: &Range<u64>, prot: u32) -> bool {
    let mut old = 0u32;
    // SAFETY: callers pass page-aligned ranges of guest memory the host lets the tracker
    // protect (the tracker's own armed pages); VirtualProtect validates the range itself.
    unsafe { VirtualProtect(r.start as *mut c_void, (r.end - r.start) as usize, prot, &mut old) != 0 }
}

fn prot_ro(exec: bool) -> u32 {
    if exec { PAGE_EXECUTE_READ } else { PAGE_READONLY }
}

fn prot_rw(exec: bool) -> u32 {
    if exec { PAGE_EXECUTE_READWRITE } else { PAGE_READWRITE }
}

#[inline]
fn bit(t: &[AtomicU64], p: u64) -> bool {
    t[(p / 64) as usize].load(Ordering::Acquire) & (1 << (p % 64)) != 0
}

/// Masks of the words of pages `[first, last)`: (word, mask).
fn words(first: u64, last: u64) -> impl Iterator<Item = (usize, u64)> {
    let mut p = first;
    std::iter::from_fn(move || {
        if p >= last {
            return None;
        }
        let w = p / 64;
        let lo = p % 64;
        let hi = (last - w * 64).min(64);
        let mask = if hi == 64 { !0u64 } else { (1u64 << hi) - 1 } & (!0u64 << lo);
        p = w * 64 + hi;
        Some((w as usize, mask))
    })
}

fn set_bits(t: &[AtomicU64], first: u64, last: u64) {
    for (w, m) in words(first, last) {
        t[w].fetch_or(m, Ordering::AcqRel);
    }
}

fn clear_bits(t: &[AtomicU64], first: u64, last: u64) {
    for (w, m) in words(first, last) {
        t[w].fetch_and(!m, Ordering::AcqRel);
    }
}

/// Runs `[s, e)` of armed pages inside `[first, last)` with one exec bit each: (s, e, exec).
/// Skips clear words.
fn armed_runs(t: &ProtectTable, first: u64, last: u64) -> Vec<(u64, u64, bool)> {
    let mut v: Vec<(u64, u64, bool)> = Vec::new();
    for (w, m) in words(first, last) {
        let mut a = t.armed[w].load(Ordering::Acquire) & m;
        if a == 0 {
            continue;
        }
        let x = t.exec[w].load(Ordering::Acquire);
        while a != 0 {
            let i = a.trailing_zeros() as u64;
            a &= a - 1;
            let p = w as u64 * 64 + i;
            let e = x & (1 << i) != 0;
            match v.last_mut() {
                Some((_, end, ex)) if *end == p && *ex == e => *end = p + 1,
                _ => v.push((p, p + 1, e)),
            }
        }
    }
    v
}

/// Per-page bits for a fixed address window, shared with the fault hook.
pub struct ProtectTable {
    base: u64,
    pages: u64,
    /// Fault window in pages (power of two): a write fault unprotects the armed pages around it
    /// inside the aligned window, so sequential writes do not fault every 4 KiB.
    window_pages: u64,
    /// Pages `[lo, hi)` with their own (wider) fault window: (lo, hi, window pages).
    wide: (u64, u64, u64),
    known: Box<[AtomicU64]>,
    armed: Box<[AtomicU64]>,
    exec: Box<[AtomicU64]>,
    dirty: Box<[AtomicU64]>,
    written: Box<[AtomicU64]>,
    /// One bit per word of `dirty` / `written` that may be nonzero.
    summary: Box<[AtomicU64]>,
    /// Bumped after every change collect must look at.
    epoch: AtomicU64,
    faults: AtomicU64,
    fault_pages: AtomicU64,
    fault_failures: AtomicU64,
}

impl ProtectTable {
    fn new(window: Range<u64>, fault_window: u64) -> Self {
        let base = window.start & !(PAGE - 1);
        let pages = window.end.saturating_sub(base).div_ceil(PAGE);
        let words = pages.div_ceil(64) as usize;
        Self {
            base,
            pages,
            window_pages: (fault_window / PAGE).max(1).next_power_of_two(),
            wide: (0, 0, 1),
            known: zeroed_u64(words),
            armed: zeroed_u64(words),
            exec: zeroed_u64(words),
            dirty: zeroed_u64(words),
            written: zeroed_u64(words),
            summary: zeroed_u64(words.div_ceil(64)),
            epoch: AtomicU64::new(0),
            faults: AtomicU64::new(0),
            fault_pages: AtomicU64::new(0),
            fault_failures: AtomicU64::new(0),
        }
    }

    #[inline]
    fn page(&self, addr: u64) -> Option<u64> {
        let p = addr.checked_sub(self.base)? / PAGE;
        (p < self.pages).then_some(p)
    }

    /// Pages of `range` inside the window: `[first, last)`.
    fn span(&self, range: &Range<u64>) -> Option<(u64, u64)> {
        let lo = range.start.max(self.base) & !(PAGE - 1);
        let hi = range.end.min(self.base + self.pages * PAGE).div_ceil(PAGE) * PAGE;
        (lo < hi).then(|| ((lo - self.base) / PAGE, (hi - self.base) / PAGE))
    }

    fn addr(&self, p: u64) -> u64 {
        self.base + p * PAGE
    }

    fn mark(&self, t: &[AtomicU64], first: u64, last: u64) {
        set_bits(t, first, last);
        for (w, _) in words(first, last) {
            self.summary[w / 64].fetch_or(1 << (w % 64), Ordering::AcqRel);
        }
    }

    /// Lock-free: true when every page of `range` inside the window was looked at already (a
    /// reader may use its bytes without telling the tracker first).
    pub fn all_known(&self, range: Range<u64>) -> bool {
        let Some((first, last)) = self.span(&range) else {
            return true;
        };
        words(first, last).all(|(w, m)| self.known[w].load(Ordering::Acquire) & m == m)
    }

    /// The window the table covers.
    pub fn window(&self) -> Range<u64> {
        self.base..self.base + self.pages * PAGE
    }

    /// Write faults resolved, pages they unprotected, faults on armed pages that could not be
    /// unprotected (left to the next handler).
    pub fn fault_counts(&self) -> (u64, u64, u64) {
        (
            self.faults.load(Ordering::Relaxed),
            self.fault_pages.load(Ordering::Relaxed),
            self.fault_failures.load(Ordering::Relaxed),
        )
    }
}

impl FaultHook for ProtectTable {
    /// Vectored-exception context on the faulting thread: atomics and `VirtualProtect` only.
    fn on_fault(&self, addr: u64, write: bool) -> FaultAction {
        let Some(p) = self.page(addr) else {
            return FaultAction::NotMine;
        };
        if !write || !bit(&self.armed, p) {
            return FaultAction::NotMine;
        }
        let e = bit(&self.exec, p);
        let (lo, hi) = if self.wide.0 <= p && p < self.wide.1 {
            let lo = p & !(self.wide.2 - 1);
            (lo.max(self.wide.0), (lo + self.wide.2).min(self.wide.1))
        } else {
            let lo = p & !(self.window_pages - 1);
            (lo, (lo + self.window_pages).min(self.pages))
        };
        let mut first = p;
        while first > lo && bit(&self.armed, first - 1) && bit(&self.exec, first - 1) == e {
            first -= 1;
        }
        let mut last = p + 1;
        while last < hi && bit(&self.armed, last) && bit(&self.exec, last) == e {
            last += 1;
        }
        // Marked before and after unprotecting (module docs): the first mark only adds a
        // spurious report when a collect runs in between.
        self.mark(&self.dirty, first, last);
        let mut run = self.addr(first)..self.addr(last);
        if !protect_raw(&run, prot_rw(e)) {
            // The window spans two allocations or a transiently unmapped neighbour.
            run = self.addr(p)..self.addr(p + 1);
            (first, last) = (p, p + 1);
            if !protect_raw(&run, prot_rw(e)) {
                // Unmapped meanwhile (a survivor of an unmap being re-mapped): the next handler
                // waits for it and the retried write faults here again.
                self.fault_failures.fetch_add(1, Ordering::Relaxed);
                return FaultAction::NotMine;
            }
        }
        self.mark(&self.dirty, first, last);
        self.faults.fetch_add(1, Ordering::Relaxed);
        self.fault_pages.fetch_add(last - first, Ordering::Relaxed);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        FaultAction::Handled
    }
}

/// Owner-side counters (cumulative).
#[derive(Clone, Copy, Debug, Default)]
pub struct ProtectStats {
    /// Pages armed (first sightings and re-arms after an operation).
    pub armed_pages: u64,
    /// Pages looked at that cannot be armed (private, read-only, not committed).
    pub unarmable_pages: u64,
    /// Of those: private memory (never tracked: stacks, program image, flexible memory).
    pub private_pages: u64,
    /// Pages currently armed.
    pub armed_now: u64,
    /// `VirtualProtect` calls by the owner (arming, re-protecting, disarming).
    pub protect_calls: u64,
    pub protect_failures: u64,
    /// Collects that scanned (the others found nothing new and returned at once).
    pub scans: u64,
    pub collects: u64,
    pub reported_pages: u64,
    pub reprotected_pages: u64,
    /// Mapping / protection operations bracketed by begin / end.
    pub ops: u64,
    /// Writable pages that cannot be armed (private memory, excluded ranges), reported as
    /// written by every collect, and the pages those reports covered.
    pub volatile_now: u64,
    pub volatile_reported: u64,
    /// Sightings skipped because an operation was open over them.
    pub skipped_sightings: u64,
    pub disarmed_pages: u64,
    /// Watched pages now ([`ProtectTracker::demote`]), pages demoted and promoted in all, pages
    /// compared by collects, of those reported changed, and the ns the compares took.
    pub watched_now: u64,
    pub demoted_pages: u64,
    pub promoted_pages: u64,
    pub compared_pages: u64,
    pub compare_changed: u64,
    pub compare_ns: u64,
}

struct Op {
    range: Range<u64>,
    expanded: Range<u64>,
    /// Ranges read while the operation was open (reported at its end).
    skipped: Vec<Range<u64>>,
}

/// The page-protection tracker over a fixed address window. One owner at a time (wrap it in a
/// mutex when several threads sight, collect and bracket operations); the hook is lock-free.
pub struct ProtectTracker {
    table: Arc<ProtectTable>,
    ops: Vec<Op>,
    seen_gen: u64,
    rescan: bool,
    stats: ProtectStats,
    /// Writable pages the tracker cannot see writes to: every collect reports them (the
    /// consumer re-reads them each time instead of trusting a copy).
    volatile: RangeSet,
    /// Ranges never armed (treated as volatile when sighted).
    excluded: Vec<Range<u64>>,
    /// Armable `VirtualQuery` regions by start (module docs: valid for the region's pages not
    /// looked at yet; dropped by operations).
    armable: BTreeMap<u64, CachedRegion>,
    /// Watched pages by address: the content last seen and the collects since it changed.
    watched: BTreeMap<u64, Watch>,
    /// Collects a watched page may stay unchanged before it is armed again.
    watch_cold: u32,
}

/// A watched page ([`ProtectTracker::demote`]).
#[derive(Debug)]
struct Watch {
    seen: Box<[u8]>,
    quiet: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn ReadProcessMemory(
        process: *mut c_void,
        base: *const c_void,
        buf: *mut c_void,
        size: usize,
        read: *mut usize,
    ) -> i32;
}

/// Copies guest bytes without touching them through a pointer: false when some page of the
/// range is not readable (unmapped meanwhile) instead of an access violation.
fn read_guest(addr: u64, out: &mut [u8]) -> bool {
    let mut n = 0usize;
    // SAFETY: the current process (pseudo-handle -1); `out` is valid for `out.len()` bytes; the
    // kernel validates the source range.
    unsafe {
        ReadProcessMemory(
            usize::MAX as *mut c_void,
            addr as *const c_void,
            out.as_mut_ptr().cast(),
            out.len(),
            &mut n,
        ) != 0
            && n == out.len()
    }
}

/// Threads for comparing many watched pages: `PSVI_WATCH_THREADS` (1-8), default 1 (the compare
/// is bound by memory bandwidth: four threads gained 0-35% over one on the i5-10500).
fn compare_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("PSVI_WATCH_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|n| (1..=8).contains(n))
            .unwrap_or(1)
    })
}

/// Consecutive page addresses of `keys` (ascending) as runs `[start, end)`, at most `max` bytes
/// each.
fn page_runs(keys: impl Iterator<Item = u64>, max: u64) -> Vec<Range<u64>> {
    let mut v: Vec<Range<u64>> = Vec::new();
    for k in keys {
        match v.last_mut() {
            Some(r) if r.end == k && r.end - r.start < max => r.end = k + PAGE,
            _ => v.push(k..k + PAGE),
        }
    }
    v
}

/// An armable region of a section view as `VirtualQuery` returned it.
#[derive(Clone, Debug)]
struct CachedRegion {
    end: u64,
    /// The view holding it (checked against the allocation at every use).
    view: Range<u64>,
    protect: u32,
}

impl ProtectTracker {
    /// Tracks pages inside `window`; a write fault unprotects up to `fault_window` bytes (aligned)
    /// of armed pages around it. Route the host's write faults to [`Self::hook`] before the first
    /// page is armed.
    pub fn new(window: Range<u64>, fault_window: u64) -> Self {
        Self {
            table: Arc::new(ProtectTable::new(window, fault_window)),
            ops: Vec::new(),
            seen_gen: 0,
            rescan: false,
            stats: ProtectStats::default(),
            volatile: RangeSet::new(),
            excluded: Vec::new(),
            armable: BTreeMap::new(),
            watched: BTreeMap::new(),
            watch_cold: 64,
        }
    }

    /// The cached armable region holding `a` (clipped to start there), if its view is still
    /// mapped there; a stale entry is dropped.
    fn cached_region(&mut self, a: u64) -> Option<Region> {
        let (&start, c) = self.armable.range(..=a).next_back()?;
        if a >= c.end {
            return None;
        }
        let ok = allocation(a).is_some_and(|al| !al.private && al.range == c.view);
        if !ok {
            self.armable.remove(&start);
            return None;
        }
        Some(Region {
            range: a..c.end,
            allocation_base: c.view.start,
            committed: true,
            kind: MEM_MAPPED,
            protect: c.protect,
        })
    }

    /// Drops the cached regions overlapping `r`.
    fn forget_regions(&mut self, r: &Range<u64>) {
        let stale: Vec<u64> = self
            .armable
            .range(..r.end)
            .rev()
            .take_while(|(_, c)| c.end > r.start)
            .map(|(&s, _)| s)
            .collect();
        for s in stale {
            self.armable.remove(&s);
        }
    }

    /// [`regions`] for sighting: armable regions come from the cache when it has them, and the
    /// ones `VirtualQuery` returns are cached whole (not clipped to `range`).
    fn sight_regions(&mut self, range: Range<u64>) -> Vec<Region> {
        let mut v = Vec::new();
        let mut a = range.start;
        while a < range.end {
            if let Some(mut g) = self.cached_region(a) {
                a = g.range.end;
                g.range.end = g.range.end.min(range.end);
                v.push(g);
                continue;
            }
            let Some(i) = query(a) else { break };
            let lo = i.base_address as u64;
            let hi = lo.saturating_add(i.region_size as u64);
            if hi <= a {
                break;
            }
            let g = Region {
                range: a..hi.min(range.end),
                allocation_base: i.allocation_base as u64,
                committed: i.state == MEM_COMMIT,
                kind: i.kind,
                protect: i.protect,
            };
            if g.armable().is_some()
                && let Some(al) = allocation(a)
                && !al.private
                && al.range.start == g.allocation_base
            {
                let r = a..hi.min(al.range.end);
                self.forget_regions(&r);
                self.armable.insert(
                    a,
                    CachedRegion {
                        end: r.end,
                        view: al.range,
                        protect: g.protect,
                    },
                );
            }
            v.push(g);
            a = hi;
        }
        v
    }

    /// Never arms `range`: when sighted, its pages are volatile (reported by every collect).
    pub fn exclude(&mut self, range: Range<u64>) {
        self.excluded.push(range);
    }

    /// The volatile ranges (see [`Self::exclude`] and [`ProtectStats::volatile_now`]).
    pub fn volatile(&self) -> &[Range<u64>] {
        self.volatile.ranges()
    }

    fn add_volatile(&mut self, r: Range<u64>) {
        self.volatile.insert(r);
        self.stats.volatile_now = self.volatile.len_bytes() / PAGE;
    }

    /// Gives `range` its own fault window (before the hook is shared): for memory where a report
    /// of unwritten neighbours is harmless (CPU-only data) and writes are sequential, so fewer
    /// faults. Faults inside never unprotect pages outside it.
    pub fn with_wide_window(mut self, range: Range<u64>, fault_window: u64) -> Self {
        let t = Arc::get_mut(&mut self.table).expect("with_wide_window before hook()");
        if let Some((first, last)) = t.span(&range) {
            t.wide = (first, last, (fault_window / PAGE).max(1).next_power_of_two());
        }
        self
    }

    /// The fault hook (lock-free); also answers [`ProtectTable::all_known`].
    pub fn hook(&self) -> Arc<ProtectTable> {
        Arc::clone(&self.table)
    }

    pub fn stats(&self) -> ProtectStats {
        self.stats
    }

    fn in_op(&self, first: u64, last: u64) -> bool {
        let t = &self.table;
        let r = t.addr(first)..t.addr(last);
        self.ops.iter().any(|o| o.expanded.start < r.end && r.start < o.expanded.end)
    }

    fn protect(&mut self, r: &Range<u64>, prot: u32) -> bool {
        self.stats.protect_calls += 1;
        if protect_raw(r, prot) {
            return true;
        }
        // Spans allocations: one call per allocation, and per region of committed memory only
        // inside an allocation that is not committed throughout.
        let mut ok = true;
        let mut a = r.start;
        while a < r.end {
            let Some(al) = allocation(a) else {
                // Free: skip to the next allocation.
                ok = false;
                match query(a) {
                    Some(i) if (i.base_address as u64 + i.region_size as u64) > a => {
                        a = i.base_address as u64 + i.region_size as u64;
                        continue;
                    }
                    _ => break,
                }
            };
            let piece = a..al.range.end.min(r.end);
            a = piece.end;
            if al.private && al.committed == 0 {
                ok = false;
                continue;
            }
            self.stats.protect_calls += 1;
            if protect_raw(&piece, prot) {
                continue;
            }
            for g in regions(piece) {
                if !g.committed {
                    ok = false;
                    continue;
                }
                self.stats.protect_calls += 1;
                ok &= protect_raw(&g.range, prot);
            }
        }
        if !ok {
            self.stats.protect_failures += 1;
        }
        ok
    }

    /// Looks at the pages of `range` not looked at yet and arms the writable section views among
    /// them (before the caller reads them: writes after this call fault). Pages inside an open
    /// operation are left alone (the operation's end reports `range`). Returns the pages armed.
    ///
    /// # Safety
    /// The window's section views must be guest memory the host lets the tracker protect, and
    /// the host must route write faults to [`Self::hook`] and bracket its own mapping and
    /// protection changes with [`Self::begin_op`] / [`Self::end_op`].
    pub unsafe fn sight(&mut self, range: Range<u64>) -> u64 {
        let t = Arc::clone(&self.table);
        let Some((first, last)) = t.span(&range) else {
            return 0;
        };
        if words(first, last).all(|(w, m)| t.known[w].load(Ordering::Acquire) & m == m) {
            return 0;
        }
        if self.in_op(first, last) {
            self.stats.skipped_sightings += 1;
            let r = t.addr(first)..t.addr(last);
            for o in &mut self.ops {
                if o.expanded.start < r.end && r.start < o.expanded.end {
                    o.skipped.push(r.clone());
                }
            }
            return 0;
        }
        // Excluded pages: known and volatile, never armed.
        for x in self.excluded.clone() {
            if let Some((xf, xl)) = t.span(&x) {
                let (xf, xl) = (xf.max(first), xl.min(last));
                if xf < xl {
                    self.add_volatile(t.addr(xf)..t.addr(xl));
                    set_bits(&t.known, xf, xl);
                }
            }
        }
        let mut armed = 0;
        for g in self.sight_regions(t.addr(first)..t.addr(last)) {
            let (gf, gl) = ((g.range.start - t.base) / PAGE, (g.range.end - t.base) / PAGE);
            // Runs of not yet known pages.
            let mut p = gf;
            while p < gl {
                if bit(&t.known, p) {
                    p += 1;
                    continue;
                }
                let s = p;
                while p < gl && !bit(&t.known, p) {
                    p += 1;
                }
                let n = p - s;
                match g.armable() {
                    Some(exec) => {
                        if exec {
                            set_bits(&t.exec, s, p);
                        } else {
                            clear_bits(&t.exec, s, p);
                        }
                        set_bits(&t.armed, s, p);
                        if self.protect(&(t.addr(s)..t.addr(p)), prot_ro(exec)) {
                            armed += n;
                            self.stats.armed_now += n;
                        } else {
                            clear_bits(&t.armed, s, p);
                            self.stats.unarmable_pages += n;
                            // Not what the cached region said any more: query it again next time.
                            self.forget_regions(&(t.addr(s)..t.addr(p)));
                        }
                        set_bits(&t.known, s, p);
                    }
                    // Free or reserved: looked at again at the next sighting (it may be mapped by
                    // then).
                    None if !g.committed => self.stats.unarmable_pages += n,
                    None => {
                        self.stats.unarmable_pages += n;
                        if g.kind == MEM_PRIVATE {
                            self.stats.private_pages += n;
                        }
                        if g.writable() {
                            self.add_volatile(t.addr(s)..t.addr(p));
                        }
                        set_bits(&t.known, s, p);
                    }
                }
            }
        }
        self.stats.armed_pages += armed;
        armed
    }

    /// Gives the armed pages of `range` their writable protection back, forgets every page of it
    /// (a later sighting looks again) and reports the pages that were known. Returns the pages
    /// disarmed.
    pub fn disarm(&mut self, range: Range<u64>) -> u64 {
        // The host changes `range` (or announced it did): what `VirtualQuery` said is stale.
        self.forget_regions(&range);
        self.disarm_pages(range)
    }

    /// [`Self::disarm`] for the tracker's own unregistration: protection goes back to what the
    /// cached regions say, so they stay.
    fn disarm_pages(&mut self, range: Range<u64>) -> u64 {
        let t = Arc::clone(&self.table);
        let Some((first, last)) = t.span(&range) else {
            return 0;
        };
        let mut n = 0;
        for (s, e, x) in armed_runs(&t, first, last) {
            // Writable first, then not armed (module docs).
            self.protect(&(t.addr(s)..t.addr(e)), prot_rw(x));
            clear_bits(&t.armed, s, e);
            n += e - s;
        }
        if !self.volatile.is_empty() {
            self.volatile.remove(t.addr(first)..t.addr(last));
            self.stats.volatile_now = self.volatile.len_bytes() / PAGE;
        }
        // Watched pages are writable already; known, so reported below like the armed ones.
        if !self.watched.is_empty() {
            let gone: Vec<u64> =
                self.watched.range(t.addr(first)..t.addr(last)).map(|(&a, _)| a).collect();
            for a in &gone {
                self.watched.remove(a);
            }
            self.stats.watched_now = self.watched.len() as u64;
        }
        // Report what was looked at (cached copies may exist), then forget it.
        for (w, m) in words(first, last) {
            let k = t.known[w].fetch_and(!m, Ordering::AcqRel) & m;
            if k != 0 {
                t.written[w].fetch_or(k, Ordering::AcqRel);
                t.summary[w / 64].fetch_or(1 << (w % 64), Ordering::AcqRel);
            }
        }
        t.epoch.fetch_add(1, Ordering::AcqRel);
        self.stats.armed_now = self.stats.armed_now.saturating_sub(n);
        self.stats.disarmed_pages += n;
        n
    }

    /// Reports `range` (its known pages) as written at the next collect, without touching its
    /// protection: writes no fault reveals (declared by the host).
    pub fn mark_written(&mut self, range: Range<u64>) {
        let t = &self.table;
        let Some((first, last)) = t.span(&range) else {
            return;
        };
        for (w, m) in words(first, last) {
            let k = t.known[w].load(Ordering::Acquire) & m;
            if k != 0 {
                t.written[w].fetch_or(k, Ordering::AcqRel);
                t.summary[w / 64].fetch_or(1 << (w % 64), Ordering::AcqRel);
            }
        }
        t.epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// A mapping or protection change of `range` is about to happen (the host's thread): the
    /// allocations it touches are disarmed and reported, and stay untouched until
    /// [`Self::end_op`] with the same range.
    pub fn begin_op(&mut self, range: Range<u64>) {
        let mut expanded = range.clone();
        if !range.is_empty() {
            // A page inside a cached region is committed (views are never decommitted).
            let cached = |at: u64, view: &Range<u64>| {
                self.armable
                    .range(..=at)
                    .next_back()
                    .is_some_and(|(_, c)| at < c.end && c.view == *view)
            };
            if let Some(a) = allocation_span_with(range.start, |v| cached(range.start, v)) {
                expanded.start = expanded.start.min(a.start);
                expanded.end = expanded.end.max(a.end);
            }
            if let Some(a) = allocation_span_with(range.end - 1, |v| cached(range.end - 1, v)) {
                expanded.start = expanded.start.min(a.start);
                expanded.end = expanded.end.max(a.end);
            }
        }
        self.stats.ops += 1;
        self.disarm(expanded.clone());
        self.ops.push(Op {
            range,
            expanded,
            skipped: Vec::new(),
        });
    }

    /// The change [`Self::begin_op`] announced is done: the range is open for sightings again
    /// and what was read meanwhile is reported. An end without a begin disarms the range (the
    /// host announced nothing before).
    pub fn end_op(&mut self, range: Range<u64>) {
        match self.ops.iter().rposition(|o| o.range == range) {
            Some(i) => {
                let o = self.ops.swap_remove(i);
                // Nothing was armed meanwhile; this forgets pages looked at as unarmable.
                self.disarm(o.expanded.clone());
                for r in o.skipped {
                    self.mark_skipped(r);
                }
            }
            None => {
                self.disarm(range);
            }
        }
    }

    fn mark_skipped(&mut self, r: Range<u64>) {
        let t = &self.table;
        if let Some((first, last)) = t.span(&r) {
            t.mark(&t.written, first, last);
            t.epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Operations announced and not ended yet.
    pub fn open_ops(&self) -> usize {
        self.ops.len()
    }

    fn collect_into(&mut self, out: &mut Vec<Range<u64>>) -> CollectStats {
        let mut st = CollectStats::default();
        self.stats.collects += 1;
        if !self.watched.is_empty() {
            self.compare_watched(out, &mut st);
        }
        let t = Arc::clone(&self.table);
        let g = t.epoch.load(Ordering::Acquire);
        if g == self.seen_gen && !self.rescan {
            self.report_volatile(out, &mut st);
            return st;
        }
        self.seen_gen = g;
        self.rescan = false;
        self.stats.scans += 1;
        let ops: Vec<Range<u64>> = self.ops.iter().map(|o| o.expanded.clone()).collect();
        let mut report: Option<Range<u64>> = None;
        let mut prot: Option<(Range<u64>, bool)> = None;
        let mut reprotect: Vec<(Range<u64>, bool)> = Vec::new();
        for sw in 0..t.summary.len() {
            if t.summary[sw].load(Ordering::Relaxed) == 0 {
                continue;
            }
            let mut s = t.summary[sw].swap(0, Ordering::AcqRel);
            while s != 0 {
                let w = sw * 64 + s.trailing_zeros() as usize;
                s &= s - 1;
                st.pages_scanned += 64;
                let mut d = t.dirty[w].swap(0, Ordering::AcqRel);
                let mut wr = t.written[w].swap(0, Ordering::AcqRel);
                if d | wr == 0 {
                    continue;
                }
                // Pages inside an open operation keep their bits until it ends.
                if !ops.is_empty() {
                    let lo = t.addr(w as u64 * 64);
                    let mut keep = 0u64;
                    for o in &ops {
                        if o.end <= lo || o.start >= lo + 64 * PAGE {
                            continue;
                        }
                        let a = (o.start.max(lo) - lo) / PAGE;
                        let b = (o.end.min(lo + 64 * PAGE) - lo).div_ceil(PAGE);
                        keep |= if b - a == 64 { !0 } else { ((1u64 << (b - a)) - 1) << a };
                    }
                    if (d | wr) & keep != 0 {
                        t.dirty[w].fetch_or(d & keep, Ordering::AcqRel);
                        t.written[w].fetch_or(wr & keep, Ordering::AcqRel);
                        t.summary[sw].fetch_or(1 << (w % 64), Ordering::AcqRel);
                        self.rescan = true;
                        d &= !keep;
                        wr &= !keep;
                    }
                }
                let armed = t.armed[w].load(Ordering::Acquire);
                let mut b = d | wr;
                while b != 0 {
                    let i = b.trailing_zeros() as u64;
                    b &= b - 1;
                    let p = w as u64 * 64 + i;
                    let a = t.addr(p);
                    st.dirty_pages += 1;
                    match &mut report {
                        Some(r) if r.end == a => r.end = a + PAGE,
                        _ => {
                            if let Some(r) = report.replace(a..a + PAGE) {
                                out.push(r);
                            }
                        }
                    }
                    if d & armed & (1 << i) != 0 {
                        let e = bit(&t.exec, p);
                        match &mut prot {
                            Some((r, pe)) if r.end == a && *pe == e => r.end = a + PAGE,
                            _ => {
                                if let Some(x) = prot.replace((a..a + PAGE, e)) {
                                    reprotect.push(x);
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(r) = report {
            out.push(r);
        }
        if let Some(x) = prot {
            reprotect.push(x);
        }
        for (r, e) in reprotect {
            st.syscalls += 1;
            self.stats.reprotected_pages += (r.end - r.start) / PAGE;
            if !self.protect(&r, prot_ro(e)) {
                // Not committed any more (unmapped without an announcement): forget it.
                let (f, l) = ((r.start - t.base) / PAGE, (r.end - t.base) / PAGE);
                self.forget_regions(&r);
                for g in regions(r.clone()) {
                    if !g.committed {
                        let (gf, gl) = ((g.range.start - t.base) / PAGE, (g.range.end - t.base) / PAGE);
                        clear_bits(&t.armed, gf.max(f), gl.min(l));
                        clear_bits(&t.known, gf.max(f), gl.min(l));
                    }
                }
            }
        }
        self.stats.reported_pages += st.dirty_pages;
        self.report_volatile(out, &mut st);
        st
    }

    /// Collects a watched page may stay unchanged before collect arms it again (default 64).
    pub fn set_watch_cold(&mut self, collects: u32) {
        self.watch_cold = collects.max(1);
    }

    /// The watched pages as merged ranges, ascending.
    pub fn watched_ranges(&self) -> Vec<Range<u64>> {
        page_runs(self.watched.keys().copied(), u64::MAX)
    }

    /// Is the page at `addr` watched?
    pub fn is_watched(&self, addr: u64) -> bool {
        self.watched.contains_key(&(addr & !(PAGE - 1)))
    }

    /// Takes the armed pages of `range` off the fault path: their content is copied, they are
    /// made writable again and every collect compares them with the copy from now on (module
    /// docs: only for memory the consumer's copies cannot hold other bytes of). Pages inside an
    /// open operation, not armed, or not readable are left as they are. Returns the pages
    /// demoted.
    ///
    /// # Safety
    /// [`Self::sight`]'s contract, and collects compare watched pages in place: the host must
    /// not unmap or decommit them except inside a [`Self::begin_op`] / [`Self::end_op`] bracket
    /// (operations drop watched pages first, under the owner's lock).
    pub unsafe fn demote(&mut self, range: Range<u64>) -> u64 {
        let t = Arc::clone(&self.table);
        let Some((first, last)) = t.span(&range) else {
            return 0;
        };
        if self.in_op(first, last) {
            return 0;
        }
        let mut n = 0;
        for (s, e, x) in armed_runs(&t, first, last) {
            let r = t.addr(s)..t.addr(e);
            // The copy first: the pages are read-only (or writable with their dirty bit set by
            // the hook), so a write after the copy faults or shows in the compare.
            let mut buf = vec![0u8; (r.end - r.start) as usize];
            if !read_guest(r.start, &mut buf) {
                continue;
            }
            // Writable first, then not armed (module docs).
            if !self.protect(&r, prot_rw(x)) {
                // Some pages may be writable now: report the run (collect re-protects it).
                t.mark(&t.dirty, s, e);
                t.epoch.fetch_add(1, Ordering::AcqRel);
                continue;
            }
            clear_bits(&t.armed, s, e);
            for (i, c) in buf.chunks(PAGE as usize).enumerate() {
                self.watched.insert(
                    r.start + i as u64 * PAGE,
                    Watch {
                        seen: c.into(),
                        quiet: 0,
                    },
                );
            }
            n += e - s;
        }
        self.stats.armed_now = self.stats.armed_now.saturating_sub(n);
        self.stats.demoted_pages += n;
        self.stats.watched_now = self.watched.len() as u64;
        n
    }

    /// Arms the watched pages of `range` again: armed and protected first, then compared with
    /// their copy (a write before the protection shows in the compare and is reported at the
    /// next collect; one after it faults). A page that cannot be protected or read any more is
    /// reported and forgotten (a later sighting looks at it again). Returns the pages promoted.
    pub fn promote(&mut self, range: Range<u64>) -> u64 {
        if range.end <= range.start || self.watched.is_empty() {
            return 0;
        }
        let t = Arc::clone(&self.table);
        let keys: Vec<u64> = self.watched.range(range).map(|(&a, _)| a).collect();
        let mut n = 0;
        // Runs of one exec bit.
        let mut runs: Vec<(Range<u64>, bool)> = Vec::new();
        for k in keys {
            let Some(p) = t.page(k) else { continue };
            let e = bit(&t.exec, p);
            match runs.last_mut() {
                Some((r, x)) if r.end == k && *x == e => r.end = k + PAGE,
                _ => runs.push((k..k + PAGE, e)),
            }
        }
        let mut cur = Vec::new();
        for (r, x) in runs {
            let (s, e) = ((r.start - t.base) / PAGE, (r.end - t.base) / PAGE);
            set_bits(&t.armed, s, e);
            let ok = self.protect(&r, prot_ro(x));
            cur.clear();
            cur.resize((r.end - r.start) as usize, 0);
            let read = ok && read_guest(r.start, &mut cur);
            if !read {
                // Not protectable or not readable any more: protection given back, the pages
                // reported and forgotten (a later sighting looks at them again).
                let _ = self.protect(&r, prot_rw(x));
                clear_bits(&t.armed, s, e);
                clear_bits(&t.known, s, e);
                t.mark(&t.written, s, e);
                t.epoch.fetch_add(1, Ordering::AcqRel);
                self.forget_regions(&r);
                let mut a = r.start;
                while a < r.end {
                    self.watched.remove(&a);
                    a += PAGE;
                }
                continue;
            }
            let mut changed = false;
            for (i, c) in cur.chunks(PAGE as usize).enumerate() {
                let a = r.start + i as u64 * PAGE;
                if let Some(w) = self.watched.remove(&a)
                    && w.seen[..] != c[..]
                {
                    t.mark(&t.written, s + i as u64, s + i as u64 + 1);
                    changed = true;
                }
            }
            if changed {
                t.epoch.fetch_add(1, Ordering::AcqRel);
            }
            n += e - s;
        }
        self.stats.armed_now += n;
        self.stats.promoted_pages += n;
        self.stats.watched_now = self.watched.len() as u64;
        n
    }

    /// Compares every watched page with its copy: changed ones go to `out` (merged runs) and
    /// their copy is updated; pages unchanged for `watch_cold` collects are armed again.
    ///
    /// The pages are compared in place (no copy of the guest bytes first: a third less memory
    /// traffic than a copy and a compare); on [`compare_threads`] threads when many are watched.
    fn compare_watched(&mut self, out: &mut Vec<Range<u64>>, st: &mut CollectStats) {
        let t0 = std::time::Instant::now();
        let cold_after = self.watch_cold;
        let mut pages: Vec<(&u64, &mut Watch)> = self.watched.iter_mut().collect();
        let n = pages.len();
        let threads = if n >= 1024 { compare_threads() } else { 1 };
        // One page: Some(changed) (the copy updated), counted quiet otherwise.
        let one = |a: u64, w: &mut Watch| -> bool {
            // SAFETY: a watched page is a committed section view outside every open operation
            // (operations drop watched pages under the owner's lock, which the caller holds), so
            // it stays mapped and readable for the compare (`demote`'s contract); concurrent
            // writes by the title's threads only make the compare see old or new bytes, and a
            // byte changed after it is seen at the next collect (the copy keeps what was read).
            let g = unsafe { std::slice::from_raw_parts(a as *const u8, PAGE as usize) };
            if w.seen[..] == g[..] {
                w.quiet += 1;
                false
            } else {
                w.seen.copy_from_slice(g);
                w.quiet = 0;
                true
            }
        };
        let mut changed_at: Vec<u64> = Vec::new();
        if threads <= 1 {
            for (a, w) in pages.iter_mut() {
                if one(**a, w) {
                    changed_at.push(**a);
                }
            }
        } else {
            let per = n.div_ceil(threads);
            let parts: Vec<Vec<u64>> = std::thread::scope(|s| {
                let hs: Vec<_> = pages
                    .chunks_mut(per)
                    .map(|c| {
                        s.spawn(move || {
                            let mut v = Vec::new();
                            for (a, w) in c.iter_mut() {
                                if one(**a, w) {
                                    v.push(**a);
                                }
                            }
                            v
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
            });
            for p in parts {
                changed_at.extend(p);
            }
        }
        let cold: Vec<u64> = pages
            .iter()
            .filter(|(_, w)| w.quiet >= cold_after)
            .map(|(a, _)| **a)
            .collect();
        drop(pages);
        let changed = changed_at.len() as u64;
        st.dirty_pages += changed;
        out.extend(page_runs(changed_at.into_iter(), u64::MAX));
        for r in page_runs(cold.into_iter(), u64::MAX) {
            self.promote(r);
        }
        self.stats.compared_pages += n as u64;
        self.stats.compare_changed += changed;
        self.stats.reported_pages += changed;
        self.stats.watched_now = self.watched.len() as u64;
        self.stats.compare_ns += t0.elapsed().as_nanos() as u64;
    }

    /// Volatile ranges go out with every collect (after the merged runs).
    fn report_volatile(&mut self, out: &mut Vec<Range<u64>>, st: &mut CollectStats) {
        for r in self.volatile.ranges() {
            let n = (r.end - r.start) / PAGE;
            st.dirty_pages += n;
            self.stats.volatile_reported += n;
            out.push(r.clone());
        }
    }
}

impl WriteTracker for ProtectTracker {
    fn kind(&self) -> TrackerKind {
        TrackerKind::VirtualProtect
    }

    /// Arms the writable section views of `range` (see [`Self::sight`]); other pages stay
    /// unarmed.
    unsafe fn register(&mut self, range: Range<u64>) -> Result<()> {
        if self.table.span(&range).is_none() {
            return Err(Error::OutOfWindow(range));
        }
        // SAFETY: forwarded contract.
        unsafe { self.sight(range) };
        Ok(())
    }

    fn unregister(&mut self, range: Range<u64>) -> Result<()> {
        let t = Arc::clone(&self.table);
        self.disarm_pages(range.clone());
        // A deliberate unregistration reports nothing.
        if let Some((first, last)) = t.span(&range) {
            clear_bits(&t.written, first, last);
            clear_bits(&t.dirty, first, last);
        }
        Ok(())
    }

    fn collect(&mut self, out: &mut Vec<Range<u64>>) -> Result<CollectStats> {
        Ok(self.collect_into(out))
    }

    fn registered_bytes(&self) -> u64 {
        self.stats.armed_now * PAGE
    }

    fn signal_faults(&self) -> u64 {
        self.table.faults.load(Ordering::Relaxed)
    }
}

impl Drop for ProtectTracker {
    /// Every armed page gets its writable protection back.
    fn drop(&mut self) {
        let t = Arc::clone(&self.table);
        let words = t.armed.len() as u64;
        let mut w = 0;
        while w < words {
            if t.armed[w as usize].load(Ordering::Acquire) == 0 {
                w += 1;
                continue;
            }
            let s = w;
            while w < words && t.armed[w as usize].load(Ordering::Acquire) != 0 {
                w += 1;
            }
            let r = t.addr(s * 64)..t.addr((w * 64).min(t.pages));
            self.disarm_pages(r);
        }
    }
}
