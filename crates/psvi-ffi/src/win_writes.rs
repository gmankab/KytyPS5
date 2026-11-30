//! Drive mode, Windows: the live CPU-write source (the Linux path's coherence thread is
//! Linux-only). Page protection through [`psvi_coherence::vprotect`], the mechanism the old
//! emulator's own Windows renderer uses for its write watchers.
//!
//! - **What is tracked**: what PSVI reads. Every guest read through [`LiveMemory`] first
//!   *sights* its range (lock-free check; pages not seen yet are write-protected before the
//!   read). Writable direct memory (section views) is armed; writable memory that cannot be
//!   armed (private memory) is reported as rewritten at every collect (re-read: see the
//!   tracker's volatile ranges), logged once.
//! - **Writes**: a write to an armed page faults; the emulator's exception handler asks PSVI
//!   first (`psvi_ffi_fault`), the hook unprotects the page's fault window and marks it.
//! - **Collect**: synchronously, per segment, in the renderer's `apply_cpu_writes` (the write
//!   source): reported pages are re-protected and handed to the arena, texture cache and
//!   resolve.
//! - **Mapping and protection changes** (mem events from the emulator, synchronous on the
//!   calling thread): 4 = begin, 5 = end of a map / unmap / protect of `[addr, addr + len)`;
//!   6 = the emulator announces them (sent once, before the guest runs). Nothing is armed before
//!   event 6: without the announcements an unmap that re-maps survivors could leave a page
//!   writable that the tracker thinks is protected (missed writes). 1-3 (unmap, streamed data,
//!   AMM) and the emulator's file reads (2) mark the range written.
//!
//! The command-chunk pool (0x104ae00000 + 27 MiB: command chunks, and the 64-byte per-instance
//! records the game writes downward from each chunk's end, which shaders read through device
//! addresses from the flattened SRT) is write-protected like any other direct memory PSVI read:
//! the arena's extents over it are refreshed after each CPU write (fault window 64 KiB there: CPU-only data, so a wider report is harmless). This does not depend on the
//! emulator's own write watchers (they do not run in drive mode, and with KYTY_CHUNK_SNAPSHOT
//! they never covered the pool).
//!
//! Environment: `PSVI_WRITE_TRACK=0` (off), `PSVI_WRITE_TRACK_WINDOW_KIB` (fault window, default
//! 4: a report is exactly the pages written. The emulator's watchers use 64 KiB, which costs
//! fewer faults but reports up to 15 unwritten neighbours per fault, and a reported page is
//! re-read from guest memory by the arena and no longer GPU-written for resolve: wrong next to
//! GPU-written data), `PSVI_WRITE_TRACK_POOL=reread` (the pool is re-read at every segment
//! instead of write-protected: 27 MiB of re-reads per segment, diagnostics only).

// OS interface module: unsafe allowed for arming guest pages (ProtectTracker::sight) and the test's exception handler; each block states its contract.
#![allow(unsafe_code)]

use crate::host::HostLog;
use crate::memory::LiveMemory;
use psvi_coherence::tracker::WriteTracker;
use psvi_coherence::vprotect::{ProtectTable, ProtectTracker};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Guest range the tracker covers: every address the emulator can hand to the title for a
/// mapping it did not place in the low system range. Bounds from the emulator's address-space
/// layout (kyty src/kernel): the start is GUEST_DEFAULT_MAP_BASE (memory.cpp: hint-less guest
/// mappings are at or above 0x2_0000_0000), the end is HOST_USER_MAX + 1 = 0xfc_0000_0000
/// (memoryAddressSpace.inc; FindGuestFreeRange never returns a range beyond it, and the PRT
/// aperture ends there too). That holds the title's direct and flexible memory, the heap tables,
/// the command-chunk pool, and the title's own heap of direct memory, which it reserves at the
/// top (GTA VI: 0xfb2c3d0000 + 0xd3c30000, direct memory mapped in 64 KiB pieces; the intro
/// movie's frames and most loading-screen data are read from there).
///
/// The window used to end at 0x40_0000_0000 (the Linux audit's window): a read above it was
/// uploaded once and never refreshed (the intro movie showed one frame for its whole length).
/// The tables are zeroed lazily and collect scans them through their summary, so the wide window
/// costs only the pages touched. Reads outside are counted (`outside_reads`, with the first, the
/// lowest and the highest address): a remaining gap shows in the status line at once.
pub const WINDOW: std::ops::Range<u64> = 0x2_0000_0000..0xfc_0000_0000;

/// The second range guest mappings can be in: the emulator's extended memory (kyty
/// src/kernel/memory.h: kExtendedMemoryBase 0x0800_0000_0000, kExtendedMemorySize 512 GiB; the
/// third region ReserveGuestRegions reserves). The title's automatic memory (libAmpr AMM
/// commands: MapAutomaticMemory -> MapDirectMemory -> MapBacking) is mapped there: streamed
/// mesh and instance data (GTA VI: 0x804_0000_0000..0x806_07a1_c000 seen). It is direct memory
/// like the user range's (section views of the same backing store, mapped and unmapped through
/// MapBacking / UnmapBacking, which the emulator brackets with mem events 4 / 5 at any address;
/// AMPR file reads into it send event 2, AMM map / unmap event 3), so it is tracked the same
/// way, by a tracker of its own (one bit table per window: a table from 0x2_0000_0000 to the
/// end of this range would be eight times the size). Translated shaders read it by pointer
/// through the page table ([`crate::live_faults`]), and resolved accesses name it too.
pub const WINDOW_EXT: std::ops::Range<u64> = 0x0800_0000_0000..0x0880_0000_0000;

/// Fault window inside the command-chunk pool.
pub const POOL_FAULT_WINDOW: u64 = 64 << 10;

/// Mem event kinds handled here (psvi_ffi.h).
pub mod kind {
    pub const UNMAPPED: u32 = 1;
    pub const STREAMED: u32 = 2;
    pub const AMM: u32 = 3;
    pub const OP_BEGIN: u32 = 4;
    pub const OP_END: u32 = 5;
    pub const OPS_ANNOUNCED: u32 = 6;
}

#[derive(Default)]
struct Counters {
    collects: AtomicU64,
    reported_bytes: AtomicU64,
    collect_ns: AtomicU64,
    sightings: AtomicU64,
    sight_ns: AtomicU64,
    armed_by_sight: AtomicU64,
    outside_reads: AtomicU64,
    first_outside: AtomicU64,
    /// Lowest start (stored inverted, so 0 = none) and highest end of the reads outside.
    outside_lo_inv: AtomicU64,
    outside_hi: AtomicU64,
    marked: AtomicU64,
}

pub struct WinWrites {
    table: Arc<ProtectTable>,
    tracker: Mutex<ProtectTracker>,
    /// The tracker of [`WINDOW_EXT`] (never locked together with `tracker`).
    ext_table: Arc<ProtectTable>,
    ext_tracker: Mutex<ProtectTracker>,
    /// The emulator announced its mapping changes (event 6): arming may start.
    active: AtomicBool,
    warned_inactive: AtomicBool,
    warned_volatile: AtomicBool,
    pool_reread: bool,
    fault_window: u64,
    log: HostLog,
    n: Counters,
    last_log: Mutex<Instant>,
}

/// Starts the source over `mem` (drive mode with live rendering): installs the read hook and the
/// write source. None when `PSVI_WRITE_TRACK=0`.
pub fn start(mem: &LiveMemory, log: HostLog) -> Option<Arc<WinWrites>> {
    if std::env::var("PSVI_WRITE_TRACK").is_ok_and(|v| v == "0") {
        log.line("PSVI: CPU-write source: off (PSVI_WRITE_TRACK=0)");
        return None;
    }
    let kib = std::env::var("PSVI_WRITE_TRACK_WINDOW_KIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|k| (4..=1024).contains(k))
        .unwrap_or(4);
    let pool_reread = std::env::var("PSVI_WRITE_TRACK_POOL").is_ok_and(|v| v == "reread");
    let w = Arc::new(WinWrites::new(WINDOW, kib << 10, pool_reread, log));
    let s = Arc::clone(&w);
    mem.set_read_hook(Box::new(move |lo, hi| s.sight(lo, hi)));
    let s = Arc::clone(&w);
    mem.set_write_source(Box::new(move |_, _, out| s.collect(out)));
    let s = Arc::clone(&w);
    mem.set_write_cover(Box::new(move |lo, hi| s.covers(lo, hi)));
    log.line(&format!(
        "PSVI: CPU-write source: virtual-protect (Windows page protection of what PSVI reads, \
         fault window {kib} KiB ({} KiB in the pool), windows {:#x}..{:#x} and {:#x}..{:#x} (extended memory), command-chunk pool {}); arming starts when \
         the emulator announces its mapping changes (mem event 6)",
        POOL_FAULT_WINDOW >> 10,
        WINDOW.start,
        WINDOW.end,
        WINDOW_EXT.start,
        WINDOW_EXT.end,
        if pool_reread { "re-read every segment" } else { "write-protected" }
    ));
    Some(w)
}

impl WinWrites {
    pub fn new(window: std::ops::Range<u64>, fault_window: u64, pool_reread: bool, log: HostLog) -> Self {
        use psvi_title::observed::{POOL_BYTES, POOL_GUEST_BASE};
        let pool = POOL_GUEST_BASE..POOL_GUEST_BASE + POOL_BYTES;
        // The pool is CPU-only data (resolve's cpu_only) written in sequential records: a 64 KiB
        // window there (2 faults per 128 KiB chunk instead of 32) reports only CPU data.
        let mut t = ProtectTracker::new(window, fault_window).with_wide_window(pool.clone(), POOL_FAULT_WINDOW);
        if pool_reread {
            t.exclude(pool);
        }
        let e = ProtectTracker::new(WINDOW_EXT, fault_window);
        Self {
            table: t.hook(),
            tracker: Mutex::new(t),
            ext_table: e.hook(),
            ext_tracker: Mutex::new(e),
            active: AtomicBool::new(false),
            warned_inactive: AtomicBool::new(false),
            warned_volatile: AtomicBool::new(false),
            pool_reread,
            fault_window,
            log,
            n: Counters::default(),
            last_log: Mutex::new(Instant::now()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ProtectTracker> {
        self.tracker.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lock_ext(&self) -> MutexGuard<'_, ProtectTracker> {
        self.ext_tracker.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Are CPU writes to `[lo, hi)` reported once the range was read (sighted)? True when the
    /// source is active and one of the two windows holds the whole range (armed section views
    /// fault; private memory there is reported at every collect).
    pub fn covers(&self, lo: u64, hi: u64) -> bool {
        self.active()
            && ((lo >= WINDOW.start && hi <= WINDOW.end) || (lo >= WINDOW_EXT.start && hi <= WINDOW_EXT.end))
    }

    pub fn active(&self) -> bool {
        self.active.load(Relaxed)
    }

    /// The emulator's exception handler (any thread, lock-free): true when the fault was a write
    /// to an armed page, now writable again (retry the access).
    #[inline]
    pub fn fault(&self, addr: u64, write: bool) -> bool {
        use psvi_coherence::signal::{FaultAction, FaultHook};
        write
            && (self.table.on_fault(addr, write) == FaultAction::Handled
                || self.ext_table.on_fault(addr, write) == FaultAction::Handled)
    }

    /// Before a read of `[lo, hi)` (PSVI's threads): pages not seen yet are armed first.
    #[inline]
    pub fn sight(&self, lo: u64, hi: u64) {
        if hi <= lo || !self.active.load(Relaxed) {
            return;
        }
        let ext = lo >= WINDOW_EXT.start && hi <= WINDOW_EXT.end;
        if !ext && (lo < WINDOW.start || hi > WINDOW.end) {
            if self.n.outside_reads.fetch_add(1, Relaxed) == 0 {
                self.n.first_outside.store(lo, Relaxed);
            }
            self.n.outside_lo_inv.fetch_max(!lo, Relaxed);
            self.n.outside_hi.fetch_max(hi, Relaxed);
            if hi <= WINDOW.start || lo >= WINDOW.end {
                return;
            }
        }
        if if ext { self.ext_table.all_known(lo..hi) } else { self.table.all_known(lo..hi) } {
            return;
        }
        let t0 = Instant::now();
        let armed = {
            let mut t = if ext { self.lock_ext() } else { self.lock() };
            // SAFETY: guest memory owned by the emulator, which routes write faults to
            // `fault` (psvi_ffi_fault) and brackets its mapping changes (event 6 seen).
            unsafe { t.sight(lo..hi) }
        };
        self.n.sightings.fetch_add(1, Relaxed);
        self.n.armed_by_sight.fetch_add(armed, Relaxed);
        self.n.sight_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }

    /// The write source: ranges written since the previous call (render thread, per segment).
    pub fn collect(&self, out: &mut Vec<(u64, u64)>) {
        if !self.active.load(Relaxed) {
            if !self.warned_inactive.swap(true, Relaxed) {
                self.log.line(
                    "PSVI: WARNING: CPU-write source virtual-protect inactive: the emulator did not \
                     announce its mapping changes (mem event 6; kyty fix/psvi-windows-write-tracking); \
                     guest memory the CPU rewrites after its first upload is NOT refreshed",
                );
            }
            return;
        }
        let t0 = Instant::now();
        let mut v = Vec::new();
        let (mut volatile_pages, mut first_volatile) = {
            let mut t = self.lock();
            let _ = t.collect(&mut v);
            (t.stats().volatile_now, t.volatile().first().map(|r| r.start))
        };
        {
            let mut t = self.lock_ext();
            let _ = t.collect(&mut v);
            volatile_pages += t.stats().volatile_now;
            first_volatile = first_volatile.or(t.volatile().first().map(|r| r.start));
        }
        let mut bytes = 0;
        for r in &v {
            bytes += r.end - r.start;
            out.push((r.start, r.end));
        }
        self.n.collects.fetch_add(1, Relaxed);
        self.n.reported_bytes.fetch_add(bytes, Relaxed);
        self.n.collect_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        if volatile_pages > 0 && !self.warned_volatile.swap(true, Relaxed) {
            self.log.line(&format!(
                "PSVI: CPU-write source: {:.2} MiB PSVI reads cannot be write-protected (private \
                 memory{}; first at {:#x}): reported rewritten at every segment (re-read)",
                (volatile_pages * 4096) as f64 / (1 << 20) as f64,
                if self.pool_reread { " or the command-chunk pool" } else { "" },
                first_volatile.unwrap_or(0)
            ));
        }
        self.maybe_log();
    }

    /// Synchronous mem events (the emulator's thread). True when the event is consumed here
    /// (not forwarded to the ordered intake, which does nothing with them on Windows).
    pub fn mem_event(&self, kind: u32, addr: u64, len: u64) -> bool {
        let r = addr..addr.saturating_add(len);
        // The tracker(s) whose window the range touches (the same for an operation's begin and
        // end: they carry the same range).
        let main = r.start < WINDOW.end && r.end > WINDOW.start;
        let ext = r.start < WINDOW_EXT.end && r.end > WINDOW_EXT.start;
        match kind {
            kind::OPS_ANNOUNCED => {
                if !self.active.swap(true, Relaxed) {
                    self.log.line("PSVI: CPU-write source virtual-protect active (the emulator brackets its mapping changes)");
                }
                true
            }
            kind::OP_BEGIN => {
                if ext {
                    self.lock_ext().begin_op(r.clone());
                }
                if main || !ext {
                    self.lock().begin_op(r);
                }
                true
            }
            kind::OP_END => {
                if ext {
                    self.lock_ext().end_op(r.clone());
                }
                if main || !ext {
                    self.lock().end_op(r);
                }
                true
            }
            kind::UNMAPPED | kind::STREAMED | kind::AMM => {
                self.n.marked.fetch_add(1, Relaxed);
                if ext {
                    self.lock_ext().mark_written(r.clone());
                }
                if main {
                    self.lock().mark_written(r);
                }
                // The Windows scan thread has no other use for them (the coherence thread is
                // Linux-only): a file read per event would only cost queue slots.
                true
            }
            _ => false,
        }
    }

    /// One status line (also logged every 5 s from collect).
    pub fn status(&self) -> String {
        let (st, open, faults) = {
            let t = self.lock();
            (t.stats(), t.open_ops(), t.signal_faults())
        };
        let (est, eopen, efaults) = {
            let t = self.lock_ext();
            (t.stats(), t.open_ops(), t.signal_faults())
        };
        let (_, fpages, fleft) = self.table.fault_counts();
        let (_, efpages, efleft) = self.ext_table.fault_counts();
        let mib = |p: u64| (p * 4096) as f64 / (1 << 20) as f64;
        format!(
            "PSVI-WRITES active={} faults={faults} fault_pages={fpages} fault_left={fleft} \
             armed_mib={:.2} volatile_mib={:.2} private_mib={:.2} collects={} scans={} \
             reported_mib={:.2} reprotected_mib={:.2} protect_calls={} protect_failures={} \
             ops={} open_ops={open} skipped_sightings={} marked={} sightings={} armed_by_sight_mib={:.2} \
             outside_reads={} first_outside={:#x} outside_lo={:#x} outside_hi={:#x} collect_ms={:.1} \
             sight_ms={:.1} window_kib={} | ext faults={efaults} fault_pages={efpages} ext_fault_left={efleft} \
             armed_mib={:.2} volatile_mib={:.2} private_mib={:.2} reprotected_mib={:.2} protect_failures={} \
             ops={} open_ops={eopen} skipped_sightings={}",
            u8::from(self.active()),
            mib(st.armed_now),
            mib(st.volatile_now),
            mib(st.private_pages),
            self.n.collects.load(Relaxed),
            st.scans,
            self.n.reported_bytes.load(Relaxed) as f64 / (1 << 20) as f64,
            mib(st.reprotected_pages),
            st.protect_calls,
            st.protect_failures,
            st.ops,
            st.skipped_sightings,
            self.n.marked.load(Relaxed),
            self.n.sightings.load(Relaxed),
            mib(self.n.armed_by_sight.load(Relaxed)),
            self.n.outside_reads.load(Relaxed),
            self.n.first_outside.load(Relaxed),
            match self.n.outside_lo_inv.load(Relaxed) {
                0 => 0,
                v => !v,
            },
            self.n.outside_hi.load(Relaxed),
            self.n.collect_ns.load(Relaxed) as f64 / 1e6,
            self.n.sight_ns.load(Relaxed) as f64 / 1e6,
            self.fault_window >> 10,
            mib(est.armed_now),
            mib(est.volatile_now),
            mib(est.private_pages),
            mib(est.reprotected_pages),
            est.protect_failures,
            est.ops,
            est.skipped_sightings,
        )
    }

    fn maybe_log(&self) {
        let Ok(mut last) = self.last_log.try_lock() else {
            return;
        };
        if last.elapsed() < Duration::from_secs(5) {
            return;
        }
        *last = Instant::now();
        drop(last);
        self.log.line(&self.status());
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    //! The source on a real section view, faults routed by a vectored exception handler the way
    //! the emulator's handler calls `psvi_ffi_fault`.
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::AtomicPtr;

    type Handle = *mut c_void;

    #[repr(C)]
    struct ExceptionRecord {
        code: u32,
        flags: u32,
        record: *mut ExceptionRecord,
        address: *mut c_void,
        nparams: u32,
        info: [usize; 15],
    }

    #[repr(C)]
    struct ExceptionPointers {
        record: *mut ExceptionRecord,
        context: *mut c_void,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(f: Handle, a: *mut c_void, p: u32, hi: u32, lo: u32, n: *const u16) -> Handle;
        fn MapViewOfFileEx(m: Handle, acc: u32, hi: u32, lo: u32, len: usize, base: *mut c_void) -> *mut c_void;
        fn UnmapViewOfFile(base: *const c_void) -> i32;
        fn CloseHandle(h: Handle) -> i32;
        fn VirtualAlloc(a: *mut c_void, n: usize, ty: u32, p: u32) -> *mut c_void;
        fn VirtualFree(a: *mut c_void, n: usize, ty: u32) -> i32;
        fn AddVectoredExceptionHandler(first: u32, h: unsafe extern "system" fn(*mut ExceptionPointers) -> i32) -> *mut c_void;
    }

    static SOURCE: AtomicPtr<WinWrites> = AtomicPtr::new(std::ptr::null_mut());

    unsafe extern "system" fn veh(p: *mut ExceptionPointers) -> i32 {
        // SAFETY: the OS passes valid exception pointers.
        let r = unsafe { &*(*p).record };
        let s = SOURCE.load(Relaxed);
        if r.code != 0xC000_0005 || r.nparams < 2 || s.is_null() {
            return 0;
        }
        // SAFETY: the source outlives the test that installed it.
        if unsafe { &*s }.fault(r.info[1] as u64, r.info[0] == 1) { -1 } else { 0 }
    }

    /// A section view at a fixed address inside the window (the emulator's guest addresses).
    fn view_at(len: u64) -> (Handle, u64) {
        view_at_from(len, 0x30_0000_0000, WINDOW.end)
    }

    fn view_at_from(len: u64, from: u64, end: u64) -> (Handle, u64) {
        // SAFETY: pagefile-backed section; probing for a free 64 KiB-aligned address in the window.
        unsafe {
            let h = CreateFileMappingW(usize::MAX as Handle, std::ptr::null_mut(), 0x40, 0, len as u32, std::ptr::null());
            assert!(!h.is_null());
            let mut a = from;
            loop {
                let p = MapViewOfFileEx(h, 0x2, 0, 0, len as usize, a as *mut c_void);
                if p as u64 == a {
                    return (h, a);
                }
                a += 1 << 30;
                assert!(a < end, "no free address in the window");
            }
        }
    }

    fn write(addr: u64, v: u64) {
        // SAFETY: mapped test memory; the store may fault into the source.
        unsafe { (*(addr as *const AtomicU64)).store(v, Relaxed) };
    }

    #[test]
    fn live_source_end_to_end() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        // SAFETY: registering a valid handler.
        ONCE.call_once(|| unsafe {
            AddVectoredExceptionHandler(1, veh);
        });
        let len = 1u64 << 20;
        let (h, b) = view_at(len);
        let w = Arc::new(WinWrites::new(WINDOW, 64 << 10, false, HostLog::new(None, std::ptr::null())));
        SOURCE.store(Arc::as_ptr(&w) as *mut WinWrites, Relaxed);
        let mut out = Vec::new();
        // Inactive until the announcement: nothing armed, nothing reported.
        w.sight(b, b + len);
        write(b, 1);
        w.collect(&mut out);
        assert!(out.is_empty());
        assert!(w.mem_event(kind::OPS_ANNOUNCED, 0, 0));
        assert!(w.active());
        // Sighted, written, collected once.
        w.sight(b, b + len);
        write(b + 3 * 4096, 2);
        w.collect(&mut out);
        assert_eq!(out, vec![(b, b + (64 << 10))]);
        out.clear();
        w.collect(&mut out);
        assert!(out.is_empty());
        // Unmap + re-map bracketed by events 4 / 5: reported, then armed again on sight.
        assert!(w.mem_event(kind::OP_BEGIN, b + 8192, 4096));
        // SAFETY: our own view, re-mapped at the same address.
        unsafe {
            UnmapViewOfFile(b as *const c_void);
            assert_eq!(MapViewOfFileEx(h, 0x2, 0, 0, len as usize, b as *mut c_void) as u64, b);
        }
        assert!(w.mem_event(kind::OP_END, b + 8192, 4096));
        w.collect(&mut out);
        assert_eq!(out, vec![(b, b + len)]);
        out.clear();
        w.sight(b + 4096, b + 8192);
        write(b + 4096, 3);
        write(b + 5 * 4096, 4); // not sighted again yet: not armed
        w.collect(&mut out);
        assert_eq!(out, vec![(b + 4096, b + 8192)], "the fault window covers only armed pages");
        out.clear();
        // Streamed data (event 2) marks known pages only.
        assert!(w.mem_event(kind::STREAMED, b, len));
        w.collect(&mut out);
        assert_eq!(out, vec![(b + 4096, b + 8192)]);
        out.clear();
        // Private memory in the window: re-read at every collect.
        // SAFETY: plain private allocation at a probed address.
        let pv = unsafe { VirtualAlloc((b + (16 << 20)) as *mut c_void, 65536, 0x3000, 0x04) } as u64;
        assert_eq!(pv, b + (16 << 20));
        w.sight(pv, pv + 8192);
        w.collect(&mut out);
        assert_eq!(out, vec![(pv, pv + 8192)]);
        out.clear();
        w.collect(&mut out);
        assert_eq!(out, vec![(pv, pv + 8192)]);
        // The extended range (the emulator's automatic memory at 0x0800_0000_0000): tracked by
        // its own table, the same way.
        let (eh, eb) = view_at_from(len, WINDOW_EXT.start + (4 << 30), WINDOW_EXT.end);
        assert!(w.covers(eb, eb + len) && w.covers(b, b + len));
        assert!(!w.covers(WINDOW.end, WINDOW.end + 4096) && !w.covers(0x1_0000_0000, 0x1_0000_4000));
        let outside = |s: &str| s.split("outside_reads=").nth(1).and_then(|x| x.split(' ').next().map(str::to_owned));
        let before = outside(&w.status());
        w.sight(eb, eb + 16384);
        assert_eq!(outside(&w.status()), before, "a read in the extended range is not an outside read");
        write(eb + 4096, 5);
        write(eb + 5 * 4096, 6); // not sighted: not armed, not reported
        out.clear();
        w.collect(&mut out);
        assert!(out.contains(&(eb, eb + 16384)), "{out:x?}");
        assert!(!out.iter().any(|&(a, e)| a < eb + 6 * 4096 && e > eb + 5 * 4096), "{out:x?}");
        // An unmap + re-map there (events 4 / 5) reports what was read and forgets it.
        assert!(w.mem_event(kind::OP_BEGIN, eb, len));
        // SAFETY: our own view, re-mapped at the same address.
        unsafe {
            UnmapViewOfFile(eb as *const c_void);
            assert_eq!(MapViewOfFileEx(eh, 0x2, 0, 0, len as usize, eb as *mut c_void) as u64, eb);
        }
        assert!(w.mem_event(kind::OP_END, eb, len));
        out.clear();
        w.collect(&mut out);
        assert!(out.contains(&(eb, eb + 16384)), "{out:x?}");
        // Streamed data landing there (event 2) marks the pages PSVI read since.
        w.sight(eb, eb + 4096);
        out.clear();
        w.collect(&mut out);
        assert!(w.mem_event(kind::STREAMED, eb, len));
        out.clear();
        w.collect(&mut out);
        assert!(out.contains(&(eb, eb + 4096)), "{out:x?}");
        let s = w.status();
        eprintln!("{s}");
        assert!(s.contains("active=1") && s.contains(" fault_left=0") && s.contains("ext_fault_left=0"));
        SOURCE.store(std::ptr::null_mut(), Relaxed);
        drop(w);
        // SAFETY: freeing our own view.
        unsafe {
            UnmapViewOfFile(eb as *const c_void);
            CloseHandle(eh);
        }
        // SAFETY: freeing our own allocations.
        unsafe {
            VirtualFree(pv as *mut c_void, 0, 0x8000);
            UnmapViewOfFile(b as *const c_void);
            CloseHandle(h);
        }
    }
}
