//! Coherence in drive mode (null rendering: nothing is GPU-cached, so the registry only
//! measures). A thread of its own owns a `psvi_coherence::registry::FrameDriver` with the
//! asynchronous userfaultfd write-protect tracker and runs `begin_frame` once per title frame
//! (suspend point). Modes (option `coherence`, toggles `psvi_coh`, `psvi_coh_all`, `psvi_cohm`):
//!
//! - 0: off (driver dropped: the userfaultfd is closed, every registration ends). The
//!   dynamic-resource lock ring is still drained and counted.
//! - 1: audit of the long-lived GPU-read set: the persistent indirect-register-table range
//!   (`psvi_title::observed::TABLE_RANGE`) and every registered shader's code range.
//! - 2: audit of everything: every guest direct-memory mapping (`memfd:KytyDirectMemory` in
//!   `/proc/self/maps`) except the command-chunk pool, armed at once.
//! - 3: PRODUCTION: no page scanning except the two descriptor pools (`register_table`: exact
//!   changed slots per frame); dynamic-resource locks (the emulator's lock ring) and AMPR
//!   events (streamed data landed, commit / unmap) become `written` / `forget` declarations.
//! - 4: production + AUDIT NET: every other direct mapping is armed incrementally (bounded bytes
//!   per frame) and each dirty page is classified as explained by (a) the chunk pool, (b) an
//!   AMPR event, (c) a dynamic-resource lock, (d) a descriptor pool, (e) a mapping without GPU
//!   access, or unexplained (bucketed by mapping and 2 MiB block).
//!
//! Option `coh_e` 1: synthetic class E (GPU-written, CPU-read): the page of the latest timer-query
//! result PSVI wrote is made inaccessible each frame; the CPU's read faults into PSVI's hook
//! (through the emulator's fault handler, `psvi_ffi_fault`), which "fetches" it (copies the page
//! through the backing alias) and gives it back.
//!
//! Platforms: Linux has everything. Windows builds the same module so that class E, the
//! lock ring and `psvi_ffi_fault` work there (the emulator's vectored exception handler calls
//! `psvi_ffi_fault` first; the hook uses `VirtualProtect`); modes 1-4 need the Linux class B
//! tracker (asynchronous userfaultfd) and `/proc/self/maps`: on Windows `FrameDriver::new`
//! refuses that mechanism, the mode counts one error and stays without a driver.

#![allow(unsafe_code)]

use crate::perf::Perf;
use psvi_coherence::gpu_owned::{GpuOwned, GpuOwnedTable};
use psvi_coherence::ranges::RangeSet;
use psvi_coherence::registry::{BMechanism, Class, Config, FrameDriver};
use psvi_coherence::signal::{FaultAction, FaultHook};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

pub enum CohMsg {
    Mode(u8),
    Shader(u64, u64),
    /// The chunk pool (class A; excluded from tracking).
    Pool(u64, u64),
    /// Descriptor pools: (base, slot bytes, count).
    Tables(Vec<(u64, u32, u32)>),
    /// A title frame ended.
    Tick,
    /// Host memory events (`psvi_ffi_mem_event`): kind 1 unmap, 2 streamed-in (AMPR read
    /// completed), 3 commit / unmap of streamed pages.
    Mem(u32, u64, u64),
    /// Guest range census (`psvi_ffi_mem_region`).
    Region(Region),
    /// Synthetic class E on / off.
    ClassE(bool),
    /// Synthetic class E on a fixed page (guest address, its backing-alias address) instead of
    /// the latest timer-query result (tests, hosts without a drive table).
    ClassEAt(u64, u64),
    Stop,
}

/// One guest virtual range as the emulator describes it.
#[derive(Clone, Debug)]
pub struct Region {
    pub start: u64,
    pub len: u64,
    pub prot: u32,
    /// Low 16 bits memory type; bits 16..: 1 flexible, 2 direct, 4 stack, 8 pooled,
    /// 16 committed, 32 GPU PRT, 64 AMM.
    pub type_kind: u32,
    pub name: String,
}

impl Region {
    fn gpu_visible(&self) -> bool {
        self.prot & 0x30 != 0
    }
    fn label(&self) -> String {
        let k = self.type_kind >> 16;
        let mut kinds = String::new();
        for (bit, n) in [
            (1, "flex"),
            (2, "direct"),
            (4, "stack"),
            (8, "pooled"),
            (32, "prt"),
            (64, "amm"),
        ] {
            if k & bit != 0 {
                if !kinds.is_empty() {
                    kinds.push('+');
                }
                kinds.push_str(n);
            }
        }
        format!(
            "{kinds} type={} prot={:#x} {}",
            self.type_kind & 0xffff,
            self.prot,
            if self.name.is_empty() { "-" } else { &self.name }
        )
    }
}

/// Interval totals (reset by [`CohAudit::take`]).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct CohTotals {
    pub mode: u8,
    pub frames: u64,
    /// Production work on the coherence thread: ring drain + event application + `begin_frame`.
    pub cpu_ns: u64,
    pub instructions: u64,
    /// `begin_frame` alone.
    pub frame_cpu_ns: u64,
    pub frame_cpu_ns_max: u64,
    pub syscalls: u64,
    pub pages_scanned: u64,
    pub dirty_pages: u64,
    // Modes 1/2 split.
    pub dirty_tables: u64,
    pub dirty_shaders: u64,
    pub dirty_streamed: u64,
    pub dirty_other: u64,
    pub armed_bytes: u64,
    pub arm_failures: u64,
    pub arm_wall_ns_max: u64,
    pub pending_arm_mb: f64,
    pub tracked_bytes: u64,
    // AMPR / memory events.
    pub streamed_bytes: u64,
    pub streamed_events: u64,
    pub unmaps: u64,
    pub unmap_bytes: u64,
    pub written_events: u64,
    pub written_pages: u64,
    pub forgets: u64,
    // Dynamic-resource locks.
    pub lock_calls: u64,
    pub lock_bytes: u64,
    pub lock_lost: u64,
    pub lock_textures: u64,
    pub lock_buffers: u64,
    pub lock_other: u64,
    pub lock_distinct: u64,
    /// Locked buffers whose pages were seen written by the next collect (mode 4 only).
    pub lock_ranges_dirty: u64,
    pub lock_ranges_checked: u64,
    /// Top callers (eboot va of the return address) with calls this interval.
    pub lock_callers: Vec<(String, u64)>,
    // Descriptor pools.
    pub slots_changed: [u64; 2],
    pub slots_changed_max: [u64; 2],
    pub table_dirty_pages: u64,
    // Audit net (mode 4): dirty pages by explanation.
    pub ex_pool: u64,
    pub ex_ampr: u64,
    pub ex_lock: u64,
    pub ex_table: u64,
    pub ex_cpu_only: u64,
    pub unexplained: u64,
    pub unexplained_known_gpu: u64,
    pub unexplained_top: Vec<(String, u64)>,
    pub unexplained_blocks: Vec<(String, u64)>,
    pub audit_ns: u64,
    // Class E.
    pub e_marks: u64,
    pub e_fetches: u64,
    pub e_faults: u64,
    pub e_fault_ns: u64,
    pub e_fault_ns_max: u64,
    pub e_page: String,
    // Stalls: title frame interval as seen by the coherence thread.
    pub tick_gap_ms_max: f64,
    pub errors: u64,
}

impl CohTotals {
    /// One log line (`PSVI-COH t=.. {json}`).
    pub fn line(&self, now_s: f64) -> String {
        format!(
            "PSVI-COH t={now_s:.1} {}",
            serde_json::to_string(self).unwrap_or_default()
        )
    }
}

/// The emulator's dynamic-resource lock ring (`psvi_ffi_lock_ring`; layout in the header,
/// `PsviLockRing`: a u64 write index at +0, 64-byte entries from +64).
#[derive(Clone, Copy)]
struct RingRef {
    base: usize,
    capacity: u64,
}

/// What the FFI threads share with the coherence thread (lock-free on the fault path).
#[derive(Default)]
pub struct CohShared {
    ring: OnceLock<RingRef>,
    gpu: OnceLock<Arc<GpuOwnedTable>>,
    fault_calls: AtomicU64,
    fault_handled: AtomicU64,
    fault_ns: AtomicU64,
    fault_ns_max: AtomicU64,
    /// Alias address of the page currently marked class E (0 = none).
    e_alias: Arc<AtomicU64>,
    /// Guest ranges the CPU wrote (dirty runs of each frame, declared writes), drained by the
    /// live renderer ([`Self::take_written`]); bounded (overflow collapses to one range).
    written: Mutex<Vec<(u64, u64)>>,
}

impl CohShared {
    /// The CPU-written ranges collected since the last call.
    pub fn take_written(&self) -> Vec<(u64, u64)> {
        self.written
            .lock()
            .map(|mut w| std::mem::take(&mut *w))
            .unwrap_or_default()
    }

    fn add_written(&self, r: impl IntoIterator<Item = Range<u64>>) {
        if let Ok(mut w) = self.written.lock() {
            w.extend(r.into_iter().map(|r| (r.start, r.end)));
            if w.len() > 1 << 20 {
                let lo = w.iter().map(|x| x.0).min().unwrap_or(0);
                let hi = w.iter().map(|x| x.1).max().unwrap_or(0);
                w.clear();
                w.push((lo, hi));
            }
        }
    }
}

impl CohShared {
    /// `psvi_ffi_lock_ring`.
    ///
    /// # Safety
    /// `ring` must point to a ring of `capacity` (power of two) 64-byte entries after a 64-byte
    /// header, valid for the process lifetime.
    pub unsafe fn set_ring(&self, ring: *const u8, capacity: u32) -> bool {
        if ring.is_null() || !capacity.is_power_of_two() || capacity < 16 {
            return false;
        }
        self.ring
            .set(RingRef {
                base: ring as usize,
                capacity: u64::from(capacity),
            })
            .is_ok()
    }

    /// `psvi_ffi_fault`: async-signal-safe (atomics, `clock_gettime`, the hooks' `mprotect`).
    pub fn fault(&self, addr: u64, write: bool) -> bool {
        self.fault_calls.fetch_add(1, Ordering::Relaxed);
        let Some(g) = self.gpu.get() else {
            return false;
        };
        let t0 = Instant::now();
        if g.on_fault(addr, write) == FaultAction::Handled {
            let ns = t0.elapsed().as_nanos() as u64;
            self.fault_handled.fetch_add(1, Ordering::Relaxed);
            self.fault_ns.fetch_add(ns, Ordering::Relaxed);
            self.fault_ns_max.fetch_max(ns, Ordering::Relaxed);
            return true;
        }
        false
    }
}

pub struct CohAudit {
    /// `mpsc::Sender` is `Sync`: no mutex on the senders' side.
    pub tx: Sender<CohMsg>,
    pub shared: Arc<CohShared>,
    totals: Arc<Mutex<CohTotals>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

/// Guest window covered by the page table (lazily zeroed memory, only touched pages count).
pub(crate) const WINDOW: Range<u64> = 0x2_0000_0000..0x40_0000_0000;
/// Audit arming budget per frame (mode 4).
const ARM_BUDGET: u64 = 128 << 20;

fn direct_mappings() -> Vec<Range<u64>> {
    let Ok(s) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    let mut v: Vec<Range<u64>> = Vec::new();
    for l in s.lines() {
        if !l.contains("memfd:KytyDirectMemory") {
            continue;
        }
        let Some(r) = l.split(' ').next() else { continue };
        let mut it = r.split('-').filter_map(|x| u64::from_str_radix(x, 16).ok());
        if let (Some(a), Some(b)) = (it.next(), it.next())
            && a >= WINDOW.start
            && b <= WINDOW.end
        {
            match v.last_mut() {
                Some(last) if last.end == a => last.end = b,
                _ => v.push(a..b),
            }
        }
    }
    v
}

fn minus(r: &Range<u64>, cut: &Range<u64>) -> Vec<Range<u64>> {
    if cut.end <= r.start || cut.start >= r.end {
        return vec![r.clone()];
    }
    let mut v = Vec::new();
    if cut.start > r.start {
        v.push(r.start..cut.start);
    }
    if cut.end < r.end {
        v.push(cut.end..r.end);
    }
    v
}

fn intersect(a: &[Range<u64>], b: &Range<u64>) -> Vec<Range<u64>> {
    a.iter()
        .filter_map(|r| {
            let s = r.start.max(b.start);
            let e = r.end.min(b.end);
            (s < e).then_some(s..e)
        })
        .collect()
}

fn overlaps(set: &[Range<u64>], a: u64) -> bool {
    set.iter().any(|r| r.start <= a && a < r.end)
}

fn add_top(top: &mut Vec<(String, u64)>, items: impl IntoIterator<Item = (String, u64)>, keep: usize) {
    for (k, n) in items {
        match top.iter_mut().find(|(x, _)| *x == k) {
            Some(e) => e.1 += n,
            None => top.push((k, n)),
        }
    }
    top.sort_by_key(|x| std::cmp::Reverse(x.1));
    top.truncate(keep);
}

/// One drained lock: the range the CPU is about to rewrite.
struct Lock {
    range: Range<u64>,
    /// Generous range for the audit (address range plus the object's base range).
    wide: Range<u64>,
    kind: u32,
    caller: u64,
}

struct State {
    shared: Arc<CohShared>,
    drive: Option<Arc<crate::drive::DriveHost>>,
    driver: Option<FrameDriver>,
    mode: u8,
    shaders: Vec<Range<u64>>,
    pool: Option<Range<u64>>,
    tables: Vec<(u64, u32, u32)>,
    table_ranges: Vec<Range<u64>>,
    /// Ranges streamed (AMPR read) this frame (modes 1/2 split).
    streamed: Vec<Range<u64>>,
    /// Everything AMPR touched since the audit started (explanation b).
    ampr_set: RangeSet,
    /// Every locked range since the audit started (explanation c).
    lock_set: RangeSet,
    /// Locks of the previous frame (checked against this frame's dirty pages).
    last_locks: Vec<Range<u64>>,
    regions: Vec<Region>,
    ring_read: u64,
    perf: Option<Perf>,
    gpu: Option<GpuOwned>,
    e_on: bool,
    e_marked: Option<Range<u64>>,
    e_at: Option<(u64, u64)>,
    last_tick: Option<Instant>,
}

impl State {
    fn declare_tables(&mut self, d: &mut FrameDriver, t: &mut CohTotals) {
        self.table_ranges.clear();
        for &(base, slot, count) in &self.tables {
            // SAFETY: the pools are guest memory the title allocated once at device init and
            // never frees; the emulator owns the mapping; nobody else changes its protection
            // or userfaultfd registration (null rendering: no emulator page tracking).
            match unsafe { d.register_table(base, slot, count) } {
                Ok(_) => self
                    .table_ranges
                    .push(base..base + u64::from(slot) * u64::from(count)),
                Err(_) => t.errors += 1,
            }
        }
    }

    fn set_mode(&mut self, m: u8, t: &mut CohTotals) {
        self.driver = None;
        self.table_ranges.clear();
        self.mode = m;
        t.mode = m;
        if m == 0 {
            return;
        }
        let mut d = match FrameDriver::new(Config {
            b_mechanism: BMechanism::UffdAsync,
            ..Config::new(WINDOW)
        }) {
            Ok(d) => d,
            Err(_) => {
                t.errors += 1;
                return;
            }
        };
        let tc = d.coherence();
        if let Some(p) = &self.pool {
            tc.declare(p.clone(), Class::A);
        }
        let maps = if matches!(m, 1 | 2 | 4) {
            direct_mappings()
        } else {
            Vec::new()
        };
        let table = psvi_title::observed::TABLE_RANGE;
        let table = table.0..table.0 + table.1;
        let mut ranges: Vec<Range<u64>> = match m {
            1 => {
                let mut v = intersect(&maps, &table);
                for s in &self.shaders {
                    v.extend(intersect(&maps, s));
                }
                v
            }
            2 | 4 => maps.clone(),
            _ => Vec::new(),
        };
        if matches!(m, 3 | 4) {
            self.declare_tables(&mut d, t);
            self.ampr_set = RangeSet::new();
            self.lock_set = RangeSet::new();
        }
        if m == 4 {
            d.set_arm_budget(ARM_BUDGET);
            for tr in &self.table_ranges {
                ranges = ranges.iter().flat_map(|r| minus(r, tr)).collect();
            }
        }
        if let Some(p) = &self.pool {
            ranges = ranges.iter().flat_map(|r| minus(r, p)).collect();
        }
        for r in ranges {
            tc.declare(r, Class::B);
        }
        // Arm now (the first begin_frame applies the declarations).
        let w0 = Instant::now();
        match d.begin_frame() {
            Ok(r) => {
                t.armed_bytes += r.armed_bytes;
                t.arm_failures += r.arm_failures;
            }
            Err(_) => t.errors += 1,
        }
        t.arm_wall_ns_max = t.arm_wall_ns_max.max(w0.elapsed().as_nanos() as u64);
        self.driver = Some(d);
    }

    /// Reads the new lock entries (lock-free ring, seqlock-style tags).
    fn drain_ring(&mut self, t: &mut CohTotals, out: &mut Vec<Lock>) {
        let Some(r) = self.shared.ring.get().copied() else {
            return;
        };
        // SAFETY: `set_ring` contract: header and entries are valid for the process lifetime;
        // all accesses are atomic word loads (the hook writes them with plain stores; x86 TSO).
        let word = |off: usize| unsafe { &*((r.base + off) as *const AtomicU64) };
        let w = word(0).load(Ordering::Acquire);
        let mut i = self.ring_read;
        if w.saturating_sub(i) > r.capacity {
            t.lock_lost += w - i - r.capacity;
            i = w - r.capacity;
        }
        while i < w {
            let e = 64 + ((i & (r.capacity - 1)) as usize) * 64;
            let tag = word(e + 32).load(Ordering::Acquire);
            if tag < i + 1 {
                break; // claimed, not written yet: next frame
            }
            let addr = word(e).load(Ordering::Acquire);
            let st = word(e + 8).load(Ordering::Acquire);
            let base = word(e + 16).load(Ordering::Acquire);
            let caller = word(e + 24).load(Ordering::Acquire);
            if word(e + 32).load(Ordering::Acquire) != i + 1 {
                t.lock_lost += 1; // overwritten (writer lapped the reader)
                i += 1;
                continue;
            }
            i += 1;
            let size = st & 0xffff_ffff;
            let kind = (st >> 32) as u32;
            if addr == 0 || size == 0 || size > (1 << 30) {
                continue;
            }
            let range = addr..addr.saturating_add(size);
            let wide = if base != 0 && base <= addr {
                base..range.end.max(base.saturating_add(size))
            } else {
                range.clone()
            };
            out.push(Lock {
                range,
                wide,
                kind,
                caller,
            });
        }
        self.ring_read = i;
    }

    fn region_of(&self, a: u64) -> Option<&Region> {
        let i = self.regions.partition_point(|r| r.start <= a);
        let r = self.regions.get(i.checked_sub(1)?)?;
        (a < r.start + r.len).then_some(r)
    }

    fn class_e(&mut self, t: &mut CohTotals) {
        let Some(g) = self.gpu.as_ref() else { return };
        let mut fetched = Vec::new();
        g.take_fetched(&mut fetched);
        t.e_fetches += fetched.len() as u64;
        if !fetched.is_empty() {
            self.e_marked = None;
        }
        if !self.e_on {
            if let Some(r) = self.e_marked.take() {
                let _ = g.release(r);
            }
            return;
        }
        if self.e_marked.is_some() {
            return; // not read since the last mark
        }
        let (page, alias) = match (self.e_at, self.drive.as_ref()) {
            (Some(x), _) => x,
            (None, Some(d)) => {
                let ts = d.last_timestamp_dst.load(Ordering::Relaxed);
                if ts == 0 {
                    return;
                }
                let page = ts & !(psvi_coherence::PAGE - 1);
                let Some(alias) = d.view_ptr(page, psvi_coherence::PAGE as usize) else {
                    return;
                };
                (page, alias)
            }
            _ => return,
        };
        self.shared.e_alias.store(alias, Ordering::Release);
        let r = page..page + psvi_coherence::PAGE;
        // SAFETY: a page of guest direct memory the title owns; the hook is installed (the
        // emulator calls `psvi_ffi_fault` first in its handler); the fetch callback needs no
        // lock; PSVI's own writes go through the backing alias (no fault).
        match unsafe { g.mark(r.clone()) } {
            Ok(()) => {
                t.e_marks += 1;
                t.e_page = format!("{page:#x}");
                self.e_marked = Some(r);
            }
            Err(_) => t.errors += 1,
        }
    }

    fn tick(&mut self, t: &mut CohTotals) {
        let now = Instant::now();
        if let Some(l) = self.last_tick {
            t.tick_gap_ms_max = t.tick_gap_ms_max.max(now.duration_since(l).as_secs_f64() * 1e3);
        }
        self.last_tick = Some(now);
        self.class_e(t);
        let c0 = crate::cputime::thread_cpu_ns().unwrap_or(0);
        let p0 = self.perf.as_ref().map(Perf::read).unwrap_or_default();
        let mut locks = Vec::new();
        self.drain_ring(t, &mut locks);
        t.lock_calls += locks.len() as u64;
        if let Some(d) = &self.driver
            && self.mode >= 3
        {
            let tc = d.coherence();
            for l in &locks {
                tc.written(l.range.clone());
            }
        }
        let rep = match self.driver.as_mut().map(FrameDriver::begin_frame) {
            None => None,
            Some(Ok(r)) => Some(r),
            Some(Err(_)) => {
                t.errors += 1;
                None
            }
        };
        let p1 = self.perf.as_ref().map(Perf::read).unwrap_or_default();
        t.cpu_ns += crate::cputime::thread_cpu_ns().unwrap_or(0).saturating_sub(c0);
        t.instructions += p1.since(&p0).instructions;
        // Lock statistics.
        let mut callers: HashMap<u64, u64> = HashMap::new();
        let mut distinct: Vec<u64> = locks.iter().map(|l| l.range.start).collect();
        distinct.sort_unstable();
        distinct.dedup();
        t.lock_distinct += distinct.len() as u64;
        for l in &locks {
            t.lock_bytes += l.range.end - l.range.start;
            match l.kind {
                0x980 => t.lock_textures += 1,
                0x1600 => t.lock_buffers += 1,
                _ => t.lock_other += 1,
            }
            *callers
                .entry(l.caller.wrapping_sub(psvi_title::EBOOT_GUEST_BASE))
                .or_default() += 1;
        }
        add_top(
            &mut t.lock_callers,
            callers.into_iter().map(|(c, n)| (format!("{c:#x}"), n)),
            48,
        );
        let Some(r) = rep else {
            self.streamed.clear();
            self.last_locks = locks.into_iter().map(|l| l.wide).collect();
            return;
        };
        t.frames += 1;
        t.frame_cpu_ns += r.cpu_ns;
        t.frame_cpu_ns_max = t.frame_cpu_ns_max.max(r.cpu_ns);
        t.syscalls += r.collect.syscalls;
        t.pages_scanned += r.collect.pages_scanned;
        t.dirty_pages += r.collect.dirty_pages;
        t.armed_bytes += r.armed_bytes;
        t.arm_failures += r.arm_failures;
        t.arm_wall_ns_max = t.arm_wall_ns_max.max(r.arm_wall_ns);
        t.pending_arm_mb = r.pending_arm_bytes as f64 / 1048576.0;
        t.written_events += r.written_events;
        t.written_pages += r.written_pages;
        t.forgets += r.forgets;
        for (i, slots) in &r.table_changes {
            if let Some(k) = t.slots_changed.get_mut(*i) {
                *k += slots.len() as u64;
                t.slots_changed_max[*i] = t.slots_changed_max[*i].max(slots.len() as u64);
            }
        }
        let Some(d) = self.driver.as_ref() else { return };
        t.tracked_bytes = d.tracked_bytes().0;
        let a0 = Instant::now();
        let runs = d.last_runs().to_vec();
        // For the live renderer: what the CPU wrote this frame.
        self.shared.add_written(runs.iter().cloned());
        if self.mode >= 3 {
            self.shared.add_written(locks.iter().map(|l| l.range.clone()));
        }
        match self.mode {
            1 | 2 => self.split_runs(&runs, t),
            _ => self.audit(&runs, &locks, t),
        }
        t.audit_ns += a0.elapsed().as_nanos() as u64;
        self.streamed.clear();
        self.last_locks = locks.into_iter().map(|l| l.wide).collect();
    }

    fn split_runs(&self, runs: &[Range<u64>], t: &mut CohTotals) {
        let table = psvi_title::observed::TABLE_RANGE;
        let mut other: BTreeMap<u64, u64> = Default::default();
        for run in runs {
            let mut a = run.start;
            while a < run.end {
                if a >= table.0 && a < table.0 + table.1 {
                    t.dirty_tables += 1;
                } else if overlaps(&self.shaders, a) {
                    t.dirty_shaders += 1;
                } else if overlaps(&self.streamed, a) {
                    t.dirty_streamed += 1;
                } else {
                    t.dirty_other += 1;
                    *other.entry(a & !((2 << 20) - 1)).or_default() += 1;
                }
                a += psvi_coherence::PAGE;
            }
        }
        let mut top: Vec<(u64, u64)> = other.into_iter().collect();
        top.sort_by_key(|x| std::cmp::Reverse(x.1));
        add_top(
            &mut t.unexplained_blocks,
            top.into_iter().take(4).map(|(b, n)| (format!("{b:#x}"), n)),
            8,
        );
    }

    /// Modes 3/4: classify every dirty page.
    fn audit(&mut self, runs: &[Range<u64>], locks: &[Lock], t: &mut CohTotals) {
        for l in locks {
            self.lock_set.insert(l.wide.clone());
        }
        // Did last frame's locked buffers get written (validates the hook's ranges)?
        if self.mode == 4 {
            for l in &self.last_locks {
                t.lock_ranges_checked += 1;
                if runs.iter().any(|r| r.start < l.end && l.start < r.end) {
                    t.lock_ranges_dirty += 1;
                }
            }
        }
        let table = psvi_title::observed::TABLE_RANGE;
        let mut buckets: HashMap<String, u64> = HashMap::new();
        let mut blocks: BTreeMap<u64, u64> = Default::default();
        for run in runs {
            let mut a = run.start;
            while a < run.end {
                let page = a..a + psvi_coherence::PAGE;
                if self.table_ranges.iter().any(|r| r.start < page.end && page.start < r.end) {
                    t.table_dirty_pages += 1;
                    t.ex_table += 1;
                } else if self.pool.as_ref().is_some_and(|p| p.contains(&a)) {
                    t.ex_pool += 1;
                } else if self.ampr_set.contains(a) {
                    t.ex_ampr += 1;
                } else if self.lock_set.contains(a) {
                    t.ex_lock += 1;
                } else if self.region_of(a).is_some_and(|r| !r.gpu_visible()) {
                    t.ex_cpu_only += 1;
                } else {
                    t.unexplained += 1;
                    let known_gpu =
                        (a >= table.0 && a < table.0 + table.1) || overlaps(&self.shaders, a);
                    if overlaps(&self.shaders, a) {
                        t.unexplained_known_gpu += 1;
                    }
                    let label = match self.region_of(a) {
                        Some(r) => r.label(),
                        None => "no region".to_string(),
                    };
                    let label = if known_gpu && a >= table.0 && a < table.0 + table.1 {
                        format!("{label} [type-11 heap]")
                    } else {
                        label
                    };
                    *buckets.entry(label).or_default() += 1;
                    *blocks.entry(a & !((2 << 20) - 1)).or_default() += 1;
                }
                a += psvi_coherence::PAGE;
            }
        }
        add_top(&mut t.unexplained_top, buckets, 12);
        let mut top: Vec<(u64, u64)> = blocks.into_iter().collect();
        top.sort_by_key(|x| std::cmp::Reverse(x.1));
        add_top(
            &mut t.unexplained_blocks,
            top.into_iter().take(8).map(|(b, n)| (format!("{b:#x}"), n)),
            16,
        );
    }
}

impl CohAudit {
    pub fn start(mode: u8, drive: Option<Arc<crate::drive::DriveHost>>) -> Option<Self> {
        let (tx, rx) = channel();
        let totals = Arc::new(Mutex::new(CohTotals::default()));
        let shared = Arc::new(CohShared::default());
        // Class E: one table for the process lifetime (the fault hook must never dangle). The
        // fetch "copies the GPU's bytes" of the marked page through the backing alias: with
        // null rendering the bytes are already there, so it re-writes the page in place (the
        // copy cost without a GPU wait).
        let alias = shared.e_alias.clone();
        let fetch: Box<psvi_coherence::gpu_owned::FetchFn> = Box::new(move |r, _| {
            let a = alias.load(Ordering::Acquire);
            if a == 0 {
                return;
            }
            let n = ((r.end - r.start) as usize / 8).min(512);
            for i in 0..n {
                // SAFETY: `a` is the backing-alias address of the marked page (looked up when it
                // was marked; the alias stays mapped for the whole run and never faults).
                unsafe {
                    let p = (a as *mut u64).add(i);
                    std::ptr::write_volatile(p, std::ptr::read_volatile(p));
                }
            }
        });
        let gpu = GpuOwned::new(0, fetch);
        let _ = shared.gpu.set(gpu.hook());
        let tt = totals.clone();
        let sh = shared.clone();
        let thread = std::thread::Builder::new()
            .name("psvi-coh".into())
            .spawn(move || run(rx, tt, mode, sh, drive, gpu))
            .ok()?;
        Some(Self {
            tx,
            shared,
            totals,
            thread: Mutex::new(Some(thread)),
        })
    }

    pub fn send(&self, m: CohMsg) {
        let _ = self.tx.send(m);
    }

    /// The interval's totals (and resets them).
    pub fn take(&self) -> CohTotals {
        let mut out = self
            .totals
            .lock()
            .map(|mut t| {
                let mode = t.mode;
                let tracked = t.tracked_bytes;
                let pending = t.pending_arm_mb;
                let out = std::mem::take(&mut *t);
                t.mode = mode;
                t.tracked_bytes = tracked;
                t.pending_arm_mb = pending;
                out
            })
            .unwrap_or_default();
        let s = &self.shared;
        out.e_faults = s.fault_handled.swap(0, Ordering::Relaxed);
        out.e_fault_ns = s.fault_ns.swap(0, Ordering::Relaxed);
        out.e_fault_ns_max = s.fault_ns_max.swap(0, Ordering::Relaxed);
        let _ = s.fault_calls.swap(0, Ordering::Relaxed);
        out
    }

    pub fn stop(&self) {
        self.send(CohMsg::Stop);
        if let Some(h) = self.thread.lock().ok().and_then(|mut t| t.take()) {
            let _ = h.join();
        }
    }
}

impl Drop for CohAudit {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run(
    rx: Receiver<CohMsg>,
    totals: Arc<Mutex<CohTotals>>,
    mode: u8,
    shared: Arc<CohShared>,
    drive: Option<Arc<crate::drive::DriveHost>>,
    gpu: GpuOwned,
) {
    let mut st = State {
        shared,
        drive,
        driver: None,
        mode: 0,
        shaders: Vec::new(),
        pool: None,
        tables: Vec::new(),
        table_ranges: Vec::new(),
        streamed: Vec::new(),
        ampr_set: RangeSet::new(),
        lock_set: RangeSet::new(),
        last_locks: Vec::new(),
        regions: Vec::new(),
        ring_read: 0,
        perf: Perf::new(),
        gpu: Some(gpu),
        e_on: false,
        e_marked: None,
        e_at: None,
        last_tick: None,
    };
    let mut pending_mode = Some(mode);
    while let Ok(m) = rx.recv() {
        let Ok(mut t) = totals.lock() else { return };
        // The pool (and the descriptor pools) must be known before a mode arms anything.
        match m {
            CohMsg::Mode(x) => {
                if st.pool.is_some() || x == 0 {
                    st.set_mode(x, &mut t);
                    pending_mode = None;
                } else {
                    pending_mode = Some(x);
                }
            }
            CohMsg::Shader(a, n) => {
                if n > 0 {
                    st.shaders.push(a..a.saturating_add(n));
                    if st.mode == 1
                        && let Some(d) = &st.driver
                    {
                        d.coherence().declare(a..a.saturating_add(n), Class::B);
                    }
                }
            }
            CohMsg::Pool(a, n) => {
                st.pool = Some(a..a.saturating_add(n));
                if let Some(x) = pending_mode.take() {
                    st.set_mode(x, &mut t);
                }
            }
            CohMsg::Tables(v) => st.tables = v,
            CohMsg::Region(r) => {
                if st.regions.last().is_some_and(|l| l.start >= r.start) {
                    st.regions.clear(); // a new census starts
                }
                st.regions.push(r);
            }
            CohMsg::ClassE(on) => st.e_on = on,
            CohMsg::ClassEAt(page, alias) => {
                st.e_at = Some((page, alias));
                st.e_on = true;
            }
            CohMsg::Tick => st.tick(&mut t),
            CohMsg::Mem(kind, a, n) => {
                let r = a..a.saturating_add(n);
                match kind {
                    1 | 3 => {
                        t.unmaps += 1;
                        t.unmap_bytes += n;
                        if st.mode >= 3 {
                            st.ampr_set.insert(r.clone());
                        }
                        if let Some(d) = &st.driver {
                            d.coherence().forget(r.clone());
                            // The audit keeps covering re-mapped memory (bounded re-arm).
                            if st.mode == 4 {
                                d.coherence().declare(r, Class::B);
                            }
                        }
                    }
                    2 => {
                        t.streamed_bytes += n;
                        t.streamed_events += 1;
                        st.streamed.push(r.clone());
                        if st.mode >= 3 {
                            st.ampr_set.insert(r.clone());
                            if let Some(d) = &st.driver {
                                d.coherence().written(r);
                            }
                        }
                    }
                    _ => {}
                }
            }
            CohMsg::Stop => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The audit arms every `KytyDirectMemory` mapping of the process: one test at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// Shared memory mapped twice: the guest view at `base` (memfd named like the emulator's
    /// direct memory on Linux; a pagefile-backed section view on Windows, as the emulator maps
    /// it) and an alias elsewhere. Returns the alias, `None` if `base` is taken.
    #[cfg(target_os = "linux")]
    fn map_twice(base: u64, len: usize) -> Option<u64> {
        // SAFETY: a fresh memfd mapped at an unused fixed address (NOREPLACE) and once more.
        unsafe {
            let fd = libc::memfd_create(c"KytyDirectMemory".as_ptr(), 0);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            let rw = libc::PROT_READ | libc::PROT_WRITE;
            let p = libc::mmap(base as *mut _, len, rw, libc::MAP_SHARED | libc::MAP_FIXED_NOREPLACE, fd, 0);
            let a = libc::mmap(std::ptr::null_mut(), len, rw, libc::MAP_SHARED, fd, 0);
            libc::close(fd);
            (p as u64 == base).then_some(a as u64)
        }
    }

    #[cfg(target_os = "linux")]
    fn unmap_twice(base: u64, alias: u64, len: usize) {
        // SAFETY: both mapped by `map_twice`; nothing uses them any more.
        unsafe {
            libc::munmap(base as *mut _, len);
            libc::munmap(alias as *mut _, len);
        }
    }

    #[cfg(windows)]
    fn map_twice(base: u64, len: usize) -> Option<u64> {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, MapViewOfFile3, PAGE_READWRITE,
            SEC_COMMIT,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh section; views at a free address (MapViewOfFile3 fails if taken) and
        // wherever the system puts the alias. The views keep the section alive.
        unsafe {
            let s = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!s.is_null());
            let p = MapViewOfFile3(
                s,
                GetCurrentProcess(),
                base as *const _,
                0,
                len,
                0,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            let a = MapViewOfFile(s, FILE_MAP_WRITE, 0, 0, len);
            CloseHandle(s);
            assert!(!a.Value.is_null());
            (p.Value as u64 == base).then_some(a.Value as u64)
        }
    }

    #[cfg(windows)]
    fn unmap_twice(base: u64, alias: u64, _len: usize) {
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        // SAFETY: both mapped by `map_twice`; nothing uses them any more.
        unsafe {
            for v in [base, alias] {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: v as *mut _,
                });
            }
        }
    }

    /// Windows: the class B modes need the Linux tracker; the mode is taken, one error is
    /// counted, no driver runs (class E stays available, see `class_e_fetch_on_read`).
    #[cfg(windows)]
    #[test]
    fn modes_without_linux_tracker_count_an_error() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let a = CohAudit::start(3, None).unwrap();
        a.send(CohMsg::Pool(0x3c_0000_0000, 8 * 4096));
        a.send(CohMsg::Tick);
        std::thread::sleep(std::time::Duration::from_millis(60));
        let t = a.take();
        a.stop();
        assert_eq!(t.mode, 3);
        assert_eq!(t.errors, 1, "{t:?}");
        assert_eq!(t.frames, 0);
    }

    #[cfg(target_os = "linux")]
    fn memfd_at(base: u64, len: usize) -> bool {
        // SAFETY: a fresh memfd mapped at an unused fixed address (NOREPLACE).
        unsafe {
            let fd = libc::memfd_create(c"KytyDirectMemory".as_ptr(), 0);
            assert!(fd >= 0);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            let p = libc::mmap(
                base as *mut _,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED_NOREPLACE,
                fd,
                0,
            );
            libc::close(fd);
            p as u64 == base
        }
    }

    #[cfg(target_os = "linux")]
    fn settle(a: &CohAudit) -> CohTotals {
        std::thread::sleep(std::time::Duration::from_millis(60));
        a.take()
    }

    /// A memfd named like the emulator's direct memory, mapped shared inside the window:
    /// mode 2 tracks it (minus the pool), writes show up as dirty pages per tick.
    #[cfg(target_os = "linux")]
    #[test]
    fn memfd_mapping_is_tracked_and_pool_excluded() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let base: u64 = 0x3f_0000_0000;
        let len: usize = 64 * 4096;
        if !memfd_at(base, len) {
            eprintln!("SKIP: cannot map the test range");
            return;
        }
        let a = CohAudit::start(2, None).unwrap();
        a.send(CohMsg::Pool(base, 8 * 4096));
        a.send(CohMsg::Tick);
        let t0 = settle(&a);
        if t0.errors > 0 {
            eprintln!("SKIP: userfaultfd unavailable ({t0:?})");
            // SAFETY: mapped above.
            unsafe { libc::munmap(base as *mut _, len) };
            return;
        }
        // SAFETY: writes into the mapping made above.
        unsafe {
            for page in [1usize, 2, 20, 21, 22] {
                *((base as usize + page * 4096) as *mut u8) = 7;
            }
        }
        a.send(CohMsg::Mem(2, base + 21 * 4096, 4096));
        a.send(CohMsg::Tick);
        let t = settle(&a);
        a.stop();
        // SAFETY: mapped above; the audit thread has stopped.
        unsafe { libc::munmap(base as *mut _, len) };
        eprintln!("{t:?}");
        assert_eq!(t.mode, 2);
        assert_eq!(t.dirty_pages, 3, "pool pages 1, 2 are not tracked");
        assert_eq!(t.dirty_streamed, 1);
        assert_eq!(t.dirty_other, 2);
        assert!(t.tracked_bytes >= 56 * 4096);
    }

    /// Class E through the fault path: the marked page faults on the CPU's read, the hook
    /// fetches it through the alias and the read sees the bytes; re-marked every frame.
    #[test]
    fn class_e_fetch_on_read() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        struct Fwd(Arc<CohShared>);
        impl FaultHook for Fwd {
            fn on_fault(&self, addr: u64, write: bool) -> FaultAction {
                if self.0.fault(addr, write) {
                    FaultAction::Handled
                } else {
                    FaultAction::NotMine
                }
            }
        }
        let base: u64 = 0x3d_0000_0000;
        let len: usize = 4 * 4096;
        let Some(alias) = map_twice(base, len) else {
            eprintln!("SKIP: cannot map the test range");
            return;
        };
        let a = CohAudit::start(0, None).unwrap();
        let router = psvi_coherence::signal::install().unwrap();
        let id = router.add(Arc::new(Fwd(a.shared.clone()))).unwrap();
        let page = base + 4096;
        // SAFETY: the alias maps the same bytes; "the GPU" writes 42 there.
        unsafe { *((alias + 4096 + 8) as *mut u64) = 42 };
        a.send(CohMsg::ClassEAt(page, alias + 4096));
        let mut seen = Vec::new();
        for _ in 0..3 {
            a.send(CohMsg::Tick);
            std::thread::sleep(std::time::Duration::from_millis(30));
            // SAFETY: the guest view; the first access faults into the hook.
            seen.push(unsafe { std::ptr::read_volatile((page + 8) as *const u64) });
        }
        let t = a.take();
        router.remove(id);
        a.stop();
        unmap_twice(base, alias, len);
        eprintln!("{t:?}");
        assert_eq!(seen, vec![42, 42, 42]);
        assert_eq!(t.e_marks, 3);
        assert_eq!(t.e_faults, 3);
        assert_eq!(t.e_fetches, 2, "the third fetch is collected at the next tick");
        assert!(t.e_fault_ns > 0);
    }

    /// Production + audit (mode 4): descriptor-pool slot changes, a lock ring entry, an AMPR
    /// event, a CPU-only mapping and an unexplained write are classified as such.
    #[cfg(target_os = "linux")]
    #[test]
    fn production_and_audit_classify() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let base: u64 = 0x3e_0000_0000;
        let len: usize = 256 * 4096;
        if !memfd_at(base, len) {
            eprintln!("SKIP: cannot map the test range");
            return;
        }
        // Layout (pages): 0..8 pool, 8..16 descriptor table (32-byte slots), 40.. lock buffer,
        // 60.. AMPR target, 100.. CPU-only region, 200 unexplained.
        let ring: Box<[AtomicU64]> = (0..(8 + 16 * 8)).map(|_| AtomicU64::new(0)).collect();
        let a = CohAudit::start(0, None).unwrap();
        // SAFETY: the ring lives until the end of the test (after stop()).
        assert!(unsafe { a.shared.set_ring(ring.as_ptr() as *const u8, 16) });
        a.send(CohMsg::Pool(base, 8 * 4096));
        a.send(CohMsg::Tables(vec![(base + 8 * 4096, 32, 8 * 4096 / 32)]));
        a.send(CohMsg::Region(Region {
            start: base,
            len: 100 * 4096,
            prot: 0x33,
            type_kind: 3 | (2 << 16),
            name: String::new(),
        }));
        a.send(CohMsg::Region(Region {
            start: base + 100 * 4096,
            len: 100 * 4096,
            prot: 0x3,
            type_kind: 3 | (2 << 16),
            name: "cpu".into(),
        }));
        a.send(CohMsg::Region(Region {
            start: base + 200 * 4096,
            len: 56 * 4096,
            prot: 0x33,
            type_kind: 3 | (2 << 16),
            name: "heap".into(),
        }));
        a.send(CohMsg::Mode(4));
        a.send(CohMsg::Tick);
        a.send(CohMsg::Tick);
        let t0 = settle(&a);
        if t0.errors > 0 {
            eprintln!("SKIP: userfaultfd unavailable ({t0:?})");
            a.stop();
            // SAFETY: mapped above.
            unsafe { libc::munmap(base as *mut _, len) };
            return;
        }
        assert_eq!(t0.mode, 4);
        // A lock entry for pages 40..42 (index 0, tag 1).
        let e = 8; // entry 0 starts at byte 64 = word 8
        ring[e].store(base + 40 * 4096, Ordering::Relaxed);
        ring[e + 1].store((2 * 4096) | (0x1600 << 32), Ordering::Relaxed);
        ring[e + 2].store(base + 40 * 4096, Ordering::Relaxed);
        ring[e + 3].store(psvi_title::EBOOT_GUEST_BASE + 0x1234, Ordering::Relaxed);
        ring[e + 4].store(1, Ordering::Release);
        ring[0].store(1, Ordering::Release);
        a.send(CohMsg::Mem(2, base + 60 * 4096, 4096));
        a.send(CohMsg::Tick);
        let t1 = settle(&a);
        assert_eq!(t1.lock_calls, 1);
        assert_eq!(t1.lock_buffers, 1);
        assert_eq!(t1.lock_callers, vec![("0x1234".to_string(), 1)]);
        assert_eq!(t1.streamed_events, 1);
        // SAFETY: writes into the mapping made above.
        unsafe {
            *((base + 9 * 4096 + 64) as *mut u8) = 1; // descriptor slot 130
            *((base + 41 * 4096) as *mut u8) = 1; // locked buffer
            *((base + 60 * 4096) as *mut u8) = 1; // AMPR target
            *((base + 120 * 4096) as *mut u8) = 1; // CPU-only mapping
            *((base + 210 * 4096) as *mut u8) = 1; // unexplained
        }
        a.send(CohMsg::Tick);
        let t = settle(&a);
        a.stop();
        // SAFETY: mapped above; the audit thread has stopped.
        unsafe { libc::munmap(base as *mut _, len) };
        eprintln!("{t:?}");
        assert_eq!(t.slots_changed[0], 1);
        assert_eq!(t.ex_table, 1);
        assert_eq!(t.ex_lock, 1);
        assert_eq!(t.ex_ampr, 1);
        assert_eq!(t.ex_cpu_only, 1);
        assert_eq!(t.unexplained, 1);
        assert_eq!(t.lock_ranges_checked, 1);
        assert_eq!(t.lock_ranges_dirty, 1);
        assert!(t.unexplained_top[0].0.contains("heap"), "{:?}", t.unexplained_top);
    }
}
