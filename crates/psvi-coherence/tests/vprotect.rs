//! The Windows page-protection tracker on real section views (the emulator maps guest direct
//! memory the same way: views of one section, `MapViewOfFile3` into placeholders), with a
//! vectored exception handler standing in for the emulator's.
#![cfg(windows)]
#![allow(unsafe_code)]

use psvi_coherence::signal::{FaultAction, FaultHook};
use psvi_coherence::tracker::WriteTracker;
use psvi_coherence::vprotect::{
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READONLY, PAGE_READWRITE, ProtectTable,
    ProtectTracker, regions,
};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const PAGE: u64 = 4096;
const KIB64: u64 = 64 << 10;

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
    fn CreateFileMappingW(
        file: Handle,
        attrs: *mut c_void,
        protect: u32,
        hi: u32,
        lo: u32,
        name: *const u16,
    ) -> Handle;
    fn MapViewOfFile(map: Handle, access: u32, hi: u32, lo: u32, len: usize) -> *mut c_void;
    fn MapViewOfFileEx(
        map: Handle,
        access: u32,
        hi: u32,
        lo: u32,
        len: usize,
        base: *mut c_void,
    ) -> *mut c_void;
    fn UnmapViewOfFile(base: *const c_void) -> i32;
    fn CloseHandle(h: Handle) -> i32;
    fn VirtualFree(addr: *mut c_void, size: usize, ty: u32) -> i32;
    fn VirtualProtect(addr: *mut c_void, size: usize, new: u32, old: *mut u32) -> i32;
    fn AddVectoredExceptionHandler(
        first: u32,
        handler: unsafe extern "system" fn(*mut ExceptionPointers) -> i32,
    ) -> *mut c_void;
}

#[link(name = "kernelbase", kind = "raw-dylib")]
unsafe extern "system" {
    fn VirtualAlloc2(
        process: Handle,
        base: *mut c_void,
        size: usize,
        ty: u32,
        protect: u32,
        params: *mut c_void,
        count: u32,
    ) -> *mut c_void;
    fn MapViewOfFile3(
        map: Handle,
        process: Handle,
        base: *mut c_void,
        offset: u64,
        size: usize,
        ty: u32,
        protect: u32,
        params: *mut c_void,
        count: u32,
    ) -> *mut c_void;
}

const FILE_MAP_WRITE: u32 = 0x2;
const FILE_MAP_EXECUTE: u32 = 0x20;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
const PAGE_NOACCESS: u32 = 0x01;

// ---- the stand-in for the emulator's vectored exception handler ----

static HOOK: AtomicPtr<ProtectTable> = AtomicPtr::new(std::ptr::null_mut());
static SERIAL: Mutex<()> = Mutex::new(());

unsafe extern "system" fn veh(p: *mut ExceptionPointers) -> i32 {
    // SAFETY: the OS passes valid exception pointers.
    let r = unsafe { &*(*p).record };
    if r.code != 0xC000_0005 || r.nparams < 2 {
        return 0;
    }
    let h = HOOK.load(Ordering::Acquire);
    if h.is_null() {
        return 0;
    }
    // SAFETY: the table outlives its installation (uninstalled before the tracker drops).
    let t = unsafe { &*h };
    if t.on_fault(r.info[1] as u64, r.info[0] == 1) == FaultAction::Handled {
        -1 // EXCEPTION_CONTINUE_EXECUTION
    } else {
        0
    }
}

/// Serialises the tests: one global hook, and no test maps memory while another unmaps a view
/// and maps it again at the same address (that test's re-map would fail, and its `Section` drop
/// would unmap the other test's view). Taken first in every test, before any mapping, and held
/// until the test's sections are gone (declared before them, so dropped after them).
fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Installs `t` as the hook for the value's life (the caller holds [`serial`]).
struct Installed {
    _t: Arc<ProtectTable>,
}

fn install(t: &ProtectTracker) -> Installed {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: registering a handler with a valid function pointer.
        unsafe { AddVectoredExceptionHandler(1, veh) };
    });
    let a = t.hook();
    HOOK.store(Arc::as_ptr(&a) as *mut ProtectTable, Ordering::Release);
    Installed { _t: a }
}

impl Drop for Installed {
    fn drop(&mut self) {
        HOOK.store(std::ptr::null_mut(), Ordering::Release);
    }
}

// ---- section views ----

struct Section {
    map: Handle,
    views: Vec<u64>,
    placeholder: bool,
}

fn section(len: u64) -> Handle {
    // SAFETY: pagefile-backed section, PAGE_EXECUTE_READWRITE like the emulator's direct memory.
    let h = unsafe {
        CreateFileMappingW(
            usize::MAX as Handle,
            std::ptr::null_mut(),
            PAGE_EXECUTE_READWRITE,
            (len >> 32) as u32,
            len as u32,
            std::ptr::null(),
        )
    };
    assert!(!h.is_null(), "CreateFileMappingW");
    h
}

impl Section {
    /// One view of a new section, writable (and executable with `exec`).
    fn new(len: u64, exec: bool) -> Self {
        let map = section(len);
        let access = FILE_MAP_WRITE | if exec { FILE_MAP_EXECUTE } else { 0 };
        // SAFETY: mapping the whole section.
        let p = unsafe { MapViewOfFile(map, access, 0, 0, len as usize) };
        assert!(!p.is_null(), "MapViewOfFile");
        Self {
            map,
            views: vec![p as u64],
            placeholder: false,
        }
    }

    /// `n` adjacent views (separate allocations) of one section, mapped into placeholders the
    /// way the emulator maps guest direct memory.
    fn adjacent(n: u64, each: u64) -> Self {
        let map = section(n * each);
        // SAFETY: placeholder reservation, split, then views replacing each piece.
        unsafe {
            let base = VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                (n * each) as usize,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as u64;
            assert!(base != 0, "VirtualAlloc2");
            for i in 0..n - 1 {
                let ok = VirtualFree(
                    (base + i * each) as *mut c_void,
                    each as usize,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                assert!(ok != 0, "split placeholder");
            }
            let mut views = Vec::new();
            for i in 0..n {
                let v = MapViewOfFile3(
                    map,
                    usize::MAX as Handle,
                    (base + i * each) as *mut c_void,
                    i * each,
                    each as usize,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                ) as u64;
                assert_eq!(v, base + i * each, "MapViewOfFile3");
                views.push(v);
            }
            Self {
                map,
                views,
                placeholder: true,
            }
        }
    }

    fn base(&self) -> u64 {
        self.views[0]
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        // SAFETY: unmapping our own views and closing our handle.
        unsafe {
            for v in &self.views {
                UnmapViewOfFile(*v as *const c_void);
            }
            CloseHandle(self.map);
        }
        let _ = self.placeholder;
    }
}

fn write_u64(addr: u64, v: u64) {
    // SAFETY: test memory, mapped; the store may fault into the hook.
    unsafe { (*(addr as *const AtomicU64)).store(v, Ordering::Relaxed) };
}

fn read_u64(addr: u64) -> u64 {
    // SAFETY: test memory, mapped readable.
    unsafe { (*(addr as *const AtomicU64)).load(Ordering::Relaxed) }
}

fn prot(addr: u64) -> u32 {
    regions(addr..addr + PAGE)[0].protect
}

fn collect(t: &mut ProtectTracker) -> Vec<Range<u64>> {
    let mut v = Vec::new();
    t.collect(&mut v).unwrap();
    v
}

fn pages(base: u64, r: Range<u64>) -> Range<u64> {
    base + r.start * PAGE..base + r.end * PAGE
}

// ---- tests ----

#[test]
fn exactly_the_written_pages_once() {
    let _serial = serial();
    let s = Section::new(1 << 20, false);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + (1 << 20), PAGE);
    let _i = install(&t);
    assert_eq!(unsafe { t.sight(b..b + (1 << 20)) }, 256);
    assert!(collect(&mut t).is_empty(), "arming reports nothing");
    assert_eq!(prot(b), PAGE_READONLY);
    write_u64(b + 3 * PAGE + 8, 1);
    write_u64(b + 4 * PAGE, 2);
    write_u64(b + 4 * PAGE + 16, 3); // second write to a page already unprotected
    write_u64(b + 100 * PAGE + 4088, 4);
    assert_eq!(prot(b + 3 * PAGE), PAGE_READWRITE);
    assert_eq!(prot(b + 5 * PAGE), PAGE_READONLY);
    assert_eq!(collect(&mut t), vec![pages(b, 3..5), pages(b, 100..101)]);
    assert_eq!(prot(b + 3 * PAGE), PAGE_READONLY, "collect re-protects");
    assert!(collect(&mut t).is_empty(), "reported once");
    write_u64(b + 3 * PAGE, 5);
    assert_eq!(collect(&mut t), vec![pages(b, 3..4)], "re-armed");
    assert_eq!(read_u64(b + 3 * PAGE), 5);
    assert_eq!(read_u64(b + 100 * PAGE + 4088), 4);
    assert_eq!(t.signal_faults(), 4);
    // Reads never fault.
    let h = t.hook();
    assert_eq!(h.on_fault(b + 7 * PAGE, false), FaultAction::NotMine);
    assert_eq!(h.on_fault(b + (2 << 20), true), FaultAction::NotMine);
}

#[test]
fn fault_window_unprotects_armed_neighbours() {
    let _serial = serial();
    let s = Section::new(1 << 20, false);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + (1 << 20), KIB64);
    let _i = install(&t);
    unsafe { t.sight(b..b + (1 << 20)) };
    // Sequential writes over 64 KiB fault once.
    for p in 16..32 {
        write_u64(b + p * PAGE, p);
    }
    assert_eq!(t.signal_faults(), 1);
    assert_eq!(collect(&mut t), vec![pages(b, 16..32)]);
    // The window stops at pages that are not armed.
    t.unregister(pages(b, 40..41)).unwrap();
    write_u64(b + 33 * PAGE, 1);
    assert_eq!(collect(&mut t), vec![pages(b, 32..40)]);
    assert_eq!(prot(b + 40 * PAGE), PAGE_READWRITE);
    assert_eq!(prot(b + 41 * PAGE), PAGE_READONLY);
}

#[test]
fn unregister_restores_protection_and_reports_nothing() {
    let _serial = serial();
    let s = Section::new(256 << 10, false);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + (256 << 10), PAGE);
    let _i = install(&t);
    unsafe { t.sight(b..b + (256 << 10)) };
    write_u64(b, 1);
    t.unregister(b..b + (256 << 10)).unwrap();
    assert_eq!(prot(b), PAGE_READWRITE);
    assert_eq!(prot(b + PAGE), PAGE_READWRITE);
    assert!(collect(&mut t).is_empty());
    assert_eq!(t.registered_bytes(), 0);
    write_u64(b + PAGE, 2); // no fault, not reported
    assert!(collect(&mut t).is_empty());
    // Registered again: clean.
    unsafe { t.register(b..b + (256 << 10)).unwrap() };
    assert!(collect(&mut t).is_empty());
    write_u64(b + 2 * PAGE, 3);
    assert_eq!(collect(&mut t), vec![pages(b, 2..3)]);
}

#[test]
fn drop_restores_protection_exec_too() {
    let _serial = serial();
    let s = Section::new(128 << 10, true);
    let b = s.base();
    assert_eq!(prot(b), PAGE_EXECUTE_READWRITE);
    {
        let mut t = ProtectTracker::new(b..b + (128 << 10), KIB64);
        let _i = install(&t);
        unsafe { t.sight(b..b + (128 << 10)) };
        assert_eq!(prot(b), PAGE_EXECUTE_READ);
        write_u64(b + PAGE, 1);
        assert_eq!(prot(b + PAGE), PAGE_EXECUTE_READWRITE);
        assert_eq!(collect(&mut t), vec![pages(b, 0..16)]);
        assert_eq!(prot(b + PAGE), PAGE_EXECUTE_READ);
    }
    assert_eq!(prot(b), PAGE_EXECUTE_READWRITE);
    assert_eq!(prot(b + 20 * PAGE), PAGE_EXECUTE_READWRITE);
}

#[test]
fn private_and_read_only_memory_is_not_armed() {
    let _serial = serial();
    let v = vec![0u64; 4 * 4096];
    let pv = v.as_ptr() as u64;
    let pr = (pv + PAGE - 1) & !(PAGE - 1);
    let mut tp = ProtectTracker::new(pr..pr + 4 * PAGE, PAGE);
    assert_eq!(unsafe { tp.sight(pr..pr + 4 * PAGE) }, 0, "private heap memory");
    assert_eq!(tp.stats().private_pages, 4);
    // Writable but unprotectable: reported by every collect (re-read), until disarmed.
    assert_eq!(collect(&mut tp), vec![pr..pr + 4 * PAGE]);
    assert_eq!(collect(&mut tp), vec![pr..pr + 4 * PAGE]);
    tp.disarm(pr..pr + 2 * PAGE);
    assert_eq!(collect(&mut tp), vec![pr..pr + 2 * PAGE, pr + 2 * PAGE..pr + 4 * PAGE]);
    assert_eq!(collect(&mut tp), vec![pr + 2 * PAGE..pr + 4 * PAGE]);
    drop(tp);
    drop(v);
    let s = Section::new(64 << 10, false);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + (64 << 10), PAGE);
    let _i = install(&t);
    let mut old = 0;
    unsafe { VirtualProtect(b as *mut c_void, 4096, PAGE_READONLY, &mut old) };
    assert_eq!(unsafe { t.sight(b..b + 2 * PAGE) }, 1, "the read-only page stays alone");
    assert!(t.hook().all_known(b..b + 2 * PAGE));
    assert!(collect(&mut t).is_empty(), "read-only pages are not volatile");
    unsafe { VirtualProtect(b as *mut c_void, 4096, PAGE_READWRITE, &mut old) };
}

#[test]
fn excluded_ranges_are_volatile() {
    let _serial = serial();
    let s = Section::new(256 << 10, false);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + (256 << 10), KIB64);
    let _i = install(&t);
    t.exclude(b + KIB64..b + 2 * KIB64);
    assert_eq!(unsafe { t.sight(b..b + (256 << 10)) }, 48);
    assert_eq!(prot(b + KIB64), PAGE_READWRITE, "excluded pages are never protected");
    write_u64(b + KIB64, 1);
    write_u64(b, 2);
    assert_eq!(collect(&mut t), vec![b..b + KIB64, b + KIB64..b + 2 * KIB64]);
    assert_eq!(collect(&mut t), vec![b + KIB64..b + 2 * KIB64]);
}

#[test]
fn large_ranges() {
    let _serial = serial();
    const LEN: u64 = 512 << 20;
    let s = Section::new(LEN, false);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + LEN, KIB64);
    let _i = install(&t);
    let t0 = Instant::now();
    assert_eq!(unsafe { t.sight(b..b + LEN) }, LEN / PAGE);
    let arm = t0.elapsed();
    let t0 = Instant::now();
    assert!(collect(&mut t).is_empty());
    let idle = t0.elapsed();
    // One write per MiB.
    for m in 0..LEN >> 20 {
        write_u64(b + (m << 20) + 5 * PAGE, m);
    }
    let t0 = Instant::now();
    let got = collect(&mut t);
    let sparse = t0.elapsed();
    let want: Vec<_> = (0..LEN >> 20).map(|m| b + (m << 20)..b + (m << 20) + KIB64).collect();
    assert_eq!(got, want);
    // Every page.
    let t0 = Instant::now();
    for p in 0..LEN / PAGE {
        write_u64(b + p * PAGE, p);
    }
    let fill = t0.elapsed();
    let t0 = Instant::now();
    let got = collect(&mut t);
    let full = t0.elapsed();
    assert_eq!(got, vec![b..b + LEN]);
    assert_eq!(prot(b + LEN - PAGE), PAGE_READONLY);
    let (faults, fpages, fail) = t.hook().fault_counts();
    assert_eq!(fail, 0);
    eprintln!(
        "512 MiB: arm {arm:?}, idle collect {idle:?}, 512 sparse writes collect {sparse:?}, \
         fill {fill:?} ({} faults, {fpages} pages), full collect {full:?}",
        faults - 512
    );
}

#[test]
fn wide_window_only_inside_its_range() {
    let _serial = serial();
    let s = Section::new(512 << 10, false);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + (512 << 10), PAGE)
        .with_wide_window(b + (128 << 10)..b + (256 << 10), KIB64);
    let _i = install(&t);
    unsafe { t.sight(b..b + (512 << 10)) };
    write_u64(b + (128 << 10) + 5 * PAGE, 1); // inside: its 64 KiB window
    write_u64(b + (256 << 10) - 8, 2); // last page inside: stops at the range's end
    write_u64(b + (256 << 10), 3); // just outside: one page
    write_u64(b + 3 * PAGE, 4);
    assert_eq!(prot(b + 4 * PAGE), PAGE_READONLY, "outside: exact window");
    assert_eq!(prot(b + 31 * PAGE), PAGE_READONLY);
    assert_eq!(prot(b + 47 * PAGE), PAGE_READWRITE);
    assert_eq!(prot(b + 65 * PAGE), PAGE_READONLY, "the wide window stops at its range");
    assert_eq!(t.signal_faults(), 4);
    assert_eq!(collect(&mut t), vec![pages(b, 3..4), pages(b, 32..65)]);
}

/// Cost of the exact (4 KiB) fault window on committed, touched pages: one fault per written
/// page, and the collect's re-protection of scattered pages (one call per run).
#[test]
fn fault_and_reprotect_cost() {
    let _serial = serial();
    const LEN: u64 = 64 << 20;
    let s = Section::new(LEN, false);
    let b = s.base();
    for p in 0..LEN / PAGE {
        write_u64(b + p * PAGE, 0); // demand-zero faults before tracking
    }
    let mut t = ProtectTracker::new(b..b + LEN, PAGE);
    let _i = install(&t);
    unsafe { t.sight(b..b + LEN) };
    let n = LEN / PAGE;
    let t0 = Instant::now();
    for p in 0..n {
        write_u64(b + p * PAGE + 64, p);
    }
    let seq = t0.elapsed();
    let t0 = Instant::now();
    assert_eq!(collect(&mut t), vec![b..b + LEN]);
    let one_run = t0.elapsed();
    let t0 = Instant::now();
    for p in (0..n).step_by(2) {
        write_u64(b + p * PAGE + 64, p);
    }
    let scattered = t0.elapsed();
    let t0 = Instant::now();
    assert_eq!(collect(&mut t).len() as u64, n / 2);
    let runs = t0.elapsed();
    // 64-byte records written downward from the end of 128 KiB chunks (the command-chunk pool's
    // per-instance data): one fault per 4 KiB page.
    let t0 = Instant::now();
    for c in 0..64u64 {
        let end = b + (c + 1) * (128 << 10);
        for r in 1..=2048u64 {
            write_u64(end - r * 64, r);
        }
    }
    let records = t0.elapsed();
    let (faults, _, left) = t.hook().fault_counts();
    assert_eq!(left, 0);
    eprintln!(
        "exact window: {n} sequential page faults {seq:?} ({:.2} us each), collect one run {one_run:?}; \
         {} scattered faults {scattered:?}, collect {} runs {runs:?} ({:.2} us per run); \
         64 chunks x 2048 records {records:?}; faults {faults}",
        seq.as_secs_f64() * 1e6 / n as f64,
        n / 2,
        n / 2,
        runs.as_secs_f64() * 1e6 / (n / 2) as f64
    );
}

#[test]
fn runs_across_adjacent_views_are_split() {
    let _serial = serial();
    let s = Section::adjacent(3, KIB64);
    let b = s.base();
    let len = 3 * KIB64;
    let mut t = ProtectTracker::new(b..b + len, PAGE);
    let _i = install(&t);
    assert_eq!(regions(b..b + len).len(), 3);
    assert_eq!(unsafe { t.sight(b..b + len) }, len / PAGE);
    for p in 14..19 {
        write_u64(b + p * PAGE, p);
    }
    write_u64(b + 47 * PAGE, 1);
    assert_eq!(collect(&mut t), vec![pages(b, 14..19), pages(b, 47..48)]);
    for p in [14, 15, 16, 17, 18, 47] {
        assert_eq!(prot(b + p * PAGE), PAGE_READONLY, "page {p}");
    }
    assert_eq!(t.stats().protect_failures, 0);
}

#[test]
fn operations_disarm_and_rearm() {
    let _serial = serial();
    let len = 256 << 10;
    let s = Section::new(len, false);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + len, PAGE);
    let _i = install(&t);
    unsafe { t.sight(b..b + 8 * PAGE) };
    // The host unmaps the view and maps a new one at the same address (the emulator's
    // UnmapOne re-maps survivors that way).
    t.begin_op(b + 2 * PAGE..b + 3 * PAGE);
    assert_eq!(prot(b), PAGE_READWRITE, "whole view disarmed");
    unsafe {
        UnmapViewOfFile(b as *const c_void);
        let p = MapViewOfFileEx(s.map, FILE_MAP_WRITE, 0, 0, len as usize, b as *mut c_void);
        assert_eq!(p as u64, b);
    }
    // Sightings while the operation is open are reported at its end.
    assert_eq!(unsafe { t.sight(b + 20 * PAGE..b + 21 * PAGE) }, 0);
    assert!(collect(&mut t).is_empty(), "bits wait for the end");
    t.end_op(b + 2 * PAGE..b + 3 * PAGE);
    assert_eq!(t.open_ops(), 0);
    assert_eq!(collect(&mut t), vec![pages(b, 0..8), pages(b, 20..21)]);
    assert!(!t.hook().all_known(b..b + PAGE));
    unsafe { t.sight(b..b + 8 * PAGE) };
    write_u64(b + PAGE, 1);
    assert_eq!(collect(&mut t), vec![pages(b, 1..2)]);
    // Guest protection change to read-only: stays unarmed afterwards.
    t.begin_op(b..b + PAGE);
    let mut old = 0;
    unsafe { VirtualProtect(b as *mut c_void, 4096, PAGE_READONLY, &mut old) };
    t.end_op(b..b + PAGE);
    collect(&mut t);
    assert_eq!(unsafe { t.sight(b..b + 2 * PAGE) }, 1);
    assert_eq!(t.hook().on_fault(b, true), FaultAction::NotMine, "guest read-only page");
    unsafe { VirtualProtect(b as *mut c_void, 4096, PAGE_READWRITE, &mut old) };
    // Marked writes report known pages only.
    t.mark_written(b..b + len);
    let got = collect(&mut t);
    assert_eq!(got, vec![pages(b, 0..2)]);
}

/// A shadow copy refreshed only over reported pages stays equal to memory while writers run,
/// with operations bracketing disarms in between.
#[test]
fn no_missed_write_under_concurrency() {
    let _serial = serial();
    const LEN: u64 = 16 << 20;
    let s = Section::new(LEN, false);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + LEN, KIB64);
    let _i = install(&t);
    unsafe { t.sight(b..b + LEN) };
    let words = (LEN / 8) as usize;
    let mut shadow = vec![0u64; words];
    let stop = Arc::new(AtomicBool::new(false));
    let writes = Arc::new(AtomicU64::new(0));
    let writers: Vec<_> = (0..6u64)
        .map(|id| {
            let stop = stop.clone();
            let writes = writes.clone();
            std::thread::spawn(move || {
                let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ id;
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    // Hot pages most of the time, cold ones otherwise.
                    let page = if x % 4 == 0 { x % (LEN / PAGE) } else { x % 64 };
                    let w = (x >> 20) % 512;
                    write_u64(b + page * PAGE + w * 8, x);
                    n += 1;
                }
                writes.fetch_add(n, Ordering::Relaxed);
            })
        })
        .collect();
    let t0 = Instant::now();
    let mut rounds = 0u64;
    let mut reported = 0u64;
    let refresh = |shadow: &mut [u64], got: &[Range<u64>]| {
        for r in got {
            let (lo, hi) = (((r.start - b) / 8) as usize, ((r.end - b) / 8) as usize);
            for (i, w) in shadow[lo..hi].iter_mut().enumerate() {
                *w = read_u64(r.start + i as u64 * 8);
            }
        }
    };
    while t0.elapsed() < Duration::from_millis(1500) {
        rounds += 1;
        if rounds % 50 == 0 {
            // Re-sight first (the consumer's order: sight, collect, read).
            let r = b + (rounds % 64) * KIB64..b + (rounds % 64 + 1) * KIB64;
            t.begin_op(r.clone());
            t.end_op(r);
        }
        unsafe { t.sight(b..b + LEN) };
        let got = collect(&mut t);
        reported += got.iter().map(|r| (r.end - r.start) / PAGE).sum::<u64>();
        refresh(&mut shadow, &got);
    }
    stop.store(true, Ordering::Relaxed);
    for w in writers {
        w.join().unwrap();
    }
    unsafe { t.sight(b..b + LEN) };
    let got = collect(&mut t);
    refresh(&mut shadow, &got);
    let mut missed = 0;
    for (i, w) in shadow.iter().enumerate() {
        if *w != read_u64(b + i as u64 * 8) {
            missed += 1;
        }
    }
    let (faults, fpages, fail) = t.hook().fault_counts();
    eprintln!(
        "concurrency: {} writes, {rounds} collects, {reported} pages reported, {faults} faults \
         ({fpages} pages, {fail} left), stats {:?}",
        writes.load(Ordering::Relaxed),
        t.stats()
    );
    assert!(writes.load(Ordering::Relaxed) > 100_000);
    assert_eq!(missed, 0, "words differing from the shadow");
}

/// Sightings reuse what `VirtualQuery` said about a view's armable pages: across unregistration
/// (exec protection given back exactly), not across operations, and not once the view is gone.
#[test]
fn cached_regions_follow_the_view() {
    let _serial = serial();
    let len = 1 << 20;
    let s = Section::new(len, true);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + len, PAGE);
    let _i = install(&t);
    assert_eq!(unsafe { t.sight(b..b + 4 * PAGE) }, 4);
    assert_eq!(unsafe { t.sight(b + 10 * PAGE..b + 12 * PAGE) }, 2);
    t.unregister(b + 10 * PAGE..b + 12 * PAGE).unwrap();
    assert_eq!(prot(b + 10 * PAGE), PAGE_EXECUTE_READWRITE);
    assert_eq!(unsafe { t.sight(b + 8 * PAGE..b + 16 * PAGE) }, 8);
    assert_eq!(prot(b + 10 * PAGE), PAGE_EXECUTE_READ);
    // A bracketed protection change inside the region is seen.
    t.begin_op(b + 100 * PAGE..b + 101 * PAGE);
    let mut old = 0;
    unsafe { VirtualProtect((b + 100 * PAGE) as *mut c_void, 4096, PAGE_READONLY, &mut old) };
    t.end_op(b + 100 * PAGE..b + 101 * PAGE);
    assert_eq!(unsafe { t.sight(b + 99 * PAGE..b + 102 * PAGE) }, 2);
    assert_eq!(prot(b + 100 * PAGE), PAGE_READONLY);
    assert_eq!(prot(b + 101 * PAGE), PAGE_EXECUTE_READ);
    let rwx = PAGE_EXECUTE_READWRITE;
    unsafe { VirtualProtect((b + 100 * PAGE) as *mut c_void, 4096, rwx, &mut old) };
    // The view replaced by a smaller read-only one, unannounced: the allocation check catches it.
    t.unregister(b..b + len).unwrap();
    unsafe {
        UnmapViewOfFile(b as *const c_void);
        let p = MapViewOfFileEx(s.map, 0x4, 0, 0, (len / 2) as usize, b as *mut c_void);
        assert_eq!(p as u64, b, "FILE_MAP_READ view");
    }
    assert_eq!(unsafe { t.sight(b + 120 * PAGE..b + 122 * PAGE) }, 0);
    assert_eq!(t.stats().protect_failures, 0);
    assert!(t.hook().all_known(b + 120 * PAGE..b + 122 * PAGE));
}

/// Title-scale cost (ignored: maps and touches a 4 GiB section). The guest's direct memory as
/// the emulator maps it (two placeholder views of one pagefile-backed section), 2.17 GiB sighted
/// in 10,000 ranges in address order, one write fault per range, a collect, an operation over
/// each view, unregistration. `cargo test -p psvi-coherence --test vprotect -- --ignored
/// --nocapture title_scale_cost`
#[test]
#[ignore]
fn title_scale_cost() {
    let _serial = serial();
    const VIEW: u64 = 2 << 30;
    const RANGES: u64 = 10_000;
    let s = Section::adjacent(2, VIEW);
    let b = s.base();
    let len = 2 * VIEW;
    let t0 = Instant::now();
    for p in 0..len / PAGE {
        write_u64(b + p * PAGE, 0); // demand-zero faults before tracking
    }
    let touch = t0.elapsed();
    let stride = len / RANGES / PAGE * PAGE;
    let each = (2_330_000_000 / RANGES).div_ceil(PAGE) * PAGE; // 2.17 GiB in all
    let ranges: Vec<Range<u64>> =
        (0..RANGES).map(|i| b + i * stride..b + i * stride + each).collect();
    let mut t = ProtectTracker::new(b..b + len, PAGE);
    let _i = install(&t);
    let t0 = Instant::now();
    let mut armed = 0;
    for r in &ranges {
        armed += unsafe { t.sight(r.clone()) };
    }
    let sight = t0.elapsed();
    assert_eq!(armed, RANGES * each / PAGE);
    // Sighting again: known pages, no system call.
    let t0 = Instant::now();
    for r in &ranges {
        unsafe { t.sight(r.clone()) };
    }
    let again = t0.elapsed();
    let mut lat: Vec<Duration> = ranges
        .iter()
        .map(|r| {
            let t0 = Instant::now();
            write_u64(r.start + each / 2, 1);
            t0.elapsed()
        })
        .collect();
    lat.sort();
    let q = |f: f64| lat[((lat.len() - 1) as f64 * f) as usize].as_secs_f64() * 1e6;
    let t0 = Instant::now();
    assert_eq!(collect(&mut t).len() as u64, RANGES);
    let collect_t = t0.elapsed();
    // An operation over a few pages of each view (disarms and reports the whole view).
    let t0 = Instant::now();
    for v in &s.views {
        let r = v + 7 * PAGE..v + 8 * PAGE;
        t.begin_op(r.clone());
        t.end_op(r);
    }
    let ops = t0.elapsed();
    assert_eq!(t.stats().armed_now, 0);
    collect(&mut t);
    let t0 = Instant::now();
    for r in &ranges {
        unsafe { t.sight(r.clone()) };
    }
    let resight = t0.elapsed();
    let t0 = Instant::now();
    for r in &ranges {
        t.unregister(r.clone()).unwrap();
    }
    let unreg = t0.elapsed();
    let (faults, _, left) = t.hook().fault_counts();
    assert_eq!(left, 0);
    assert_eq!(t.stats().protect_failures, 0);
    eprintln!(
        "title scale (4 GiB, 2 views, {RANGES} ranges of {} KiB = {:.2} GiB): touch {touch:?}; \
         sight {sight:?} ({:.1} us per range), sight again {again:?}; {faults} faults p50 {:.1} \
         p90 {:.1} p99 {:.1} us; collect {collect_t:?}; 2 ops {ops:?}; re-sight {resight:?}; \
         unregister {unreg:?}; stats {:?}",
        each >> 10,
        (RANGES * each) as f64 / (1u64 << 30) as f64,
        sight.as_secs_f64() * 1e6 / RANGES as f64,
        q(0.5),
        q(0.9),
        q(0.99),
        t.stats()
    );
}

// ---- watched pages (steady CPU-written memory off the fault path) ----

/// Demoted pages: writable, no faults, every collect reports exactly the pages whose content
/// changed; promoted pages fault again; cold pages are promoted by collect; operations drop
/// watched pages and report them like armed ones.
#[test]
fn watched_pages_compare_instead_of_faulting() {
    let _serial = serial();
    let len = 1 << 20;
    let s = Section::new(len, false);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + len, PAGE);
    let _i = install(&t);
    unsafe { t.sight(b..b + len) };
    write_u64(b + 3 * PAGE, 1);
    write_u64(b + 4 * PAGE, 2);
    assert_eq!(collect(&mut t), vec![pages(b, 3..5)]);
    // Page 3 is written (dirty, writable) again before the demotion: still reported once.
    write_u64(b + 3 * PAGE + 8, 7);
    assert_eq!(unsafe { t.demote(pages(b, 0..8)) }, 8);
    assert_eq!(t.stats().watched_now, 8);
    assert_eq!(prot(b + 4 * PAGE), PAGE_READWRITE);
    assert_eq!(collect(&mut t), vec![pages(b, 3..4)], "the dirty bit of before");
    let f0 = t.signal_faults();
    write_u64(b + 3 * PAGE, 11); // changed
    write_u64(b + 5 * PAGE, read_u64(b + 5 * PAGE)); // the same bytes: nothing to report
    write_u64(b + 6 * PAGE + 4000, 12); // changed
    assert_eq!(t.signal_faults(), f0, "no fault on watched pages");
    assert_eq!(collect(&mut t), vec![pages(b, 3..4), pages(b, 6..7)]);
    assert!(collect(&mut t).is_empty(), "reported once");
    // Armed pages next to them still fault.
    write_u64(b + 10 * PAGE, 3);
    assert_eq!(collect(&mut t), vec![pages(b, 10..11)]);
    // A write just before the promotion is seen by its compare; one after faults.
    write_u64(b + 2 * PAGE, 13);
    assert_eq!(t.promote(pages(b, 0..8)), 8);
    assert_eq!(prot(b + 2 * PAGE), PAGE_READONLY);
    assert_eq!(t.stats().watched_now, 0);
    write_u64(b + 4 * PAGE, 14);
    assert_eq!(collect(&mut t), vec![pages(b, 2..3), pages(b, 4..5)]);
    // Cold pages go back to the fault path by themselves.
    t.set_watch_cold(2);
    assert_eq!(unsafe { t.demote(pages(b, 20..24)) }, 4);
    assert!(collect(&mut t).is_empty());
    assert!(collect(&mut t).is_empty());
    assert_eq!(t.stats().watched_now, 0, "promoted after two quiet collects");
    assert_eq!(prot(b + 20 * PAGE), PAGE_READONLY);
    write_u64(b + 21 * PAGE, 15);
    assert_eq!(collect(&mut t), vec![pages(b, 21..22)]);
    // An operation drops watched pages; they are reported with the view's known pages.
    t.set_watch_cold(64);
    assert_eq!(unsafe { t.demote(pages(b, 30..32)) }, 2);
    assert!(collect(&mut t).is_empty());
    t.begin_op(b + 30 * PAGE..b + 31 * PAGE);
    t.end_op(b + 30 * PAGE..b + 31 * PAGE);
    assert_eq!(t.stats().watched_now, 0);
    let got = collect(&mut t);
    assert_eq!(got, vec![b..b + len], "the whole view was known");
    assert!(!t.is_watched(b + 30 * PAGE));
    // Not armed (forgotten), so not demoted; sighted again, armed again.
    assert_eq!(unsafe { t.demote(pages(b, 30..32)) }, 0);
    unsafe { t.sight(b..b + len) };
    write_u64(b + 30 * PAGE, 16);
    assert_eq!(collect(&mut t), vec![pages(b, 30..31)]);
    let st = t.stats();
    assert_eq!((st.demoted_pages, st.promoted_pages), (14, 12));
    assert_eq!(t.hook().fault_counts().2, 0);
}

/// The concurrency test with the hot pages watched: demoted, promoted and demoted again while
/// six writers run; a shadow refreshed only over reported pages stays equal to memory.
#[test]
fn no_missed_write_with_watched_pages() {
    let _serial = serial();
    const LEN: u64 = 16 << 20;
    let s = Section::new(LEN, false);
    let b = s.base();
    let mut t = ProtectTracker::new(b..b + LEN, PAGE);
    t.set_watch_cold(3);
    let _i = install(&t);
    unsafe { t.sight(b..b + LEN) };
    let words = (LEN / 8) as usize;
    let mut shadow = vec![0u64; words];
    let stop = Arc::new(AtomicBool::new(false));
    let writes = Arc::new(AtomicU64::new(0));
    let writers: Vec<_> = (0..6u64)
        .map(|id| {
            let stop = stop.clone();
            let writes = writes.clone();
            std::thread::spawn(move || {
                let mut x = 0x2545_f491_4f6c_dd1du64 ^ (id << 7);
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let page = if x % 4 == 0 { x % (LEN / PAGE) } else { x % 128 };
                    let w = (x >> 20) % 512;
                    write_u64(b + page * PAGE + w * 8, x);
                    n += 1;
                }
                writes.fetch_add(n, Ordering::Relaxed);
            })
        })
        .collect();
    let refresh = |shadow: &mut [u64], got: &[Range<u64>]| {
        for r in got {
            let (lo, hi) = (((r.start - b) / 8) as usize, ((r.end - b) / 8) as usize);
            for (i, w) in shadow[lo..hi].iter_mut().enumerate() {
                *w = read_u64(r.start + i as u64 * 8);
            }
        }
    };
    let t0 = Instant::now();
    let mut rounds = 0u64;
    while t0.elapsed() < Duration::from_millis(1500) {
        rounds += 1;
        if rounds % 7 == 0 {
            unsafe { t.demote(b..b + 128 * PAGE) };
        }
        if rounds % 23 == 0 {
            t.promote(b + 32 * PAGE..b + 96 * PAGE);
        }
        if rounds % 50 == 0 {
            let r = b + (rounds % 64) * KIB64..b + (rounds % 64 + 1) * KIB64;
            t.begin_op(r.clone());
            t.end_op(r);
        }
        unsafe { t.sight(b..b + LEN) };
        let got = collect(&mut t);
        refresh(&mut shadow, &got);
    }
    stop.store(true, Ordering::Relaxed);
    for w in writers {
        w.join().unwrap();
    }
    unsafe { t.sight(b..b + LEN) };
    let got = collect(&mut t);
    refresh(&mut shadow, &got);
    let mut missed = 0;
    for (i, w) in shadow.iter().enumerate() {
        if *w != read_u64(b + i as u64 * 8) {
            missed += 1;
        }
    }
    let st = t.stats();
    eprintln!(
        "watched concurrency: {} writes, {rounds} collects, faults {}, stats {st:?}",
        writes.load(Ordering::Relaxed),
        t.signal_faults()
    );
    assert!(st.demoted_pages > 0 && st.compare_changed > 0);
    assert_eq!(missed, 0, "words differing from the shadow");
}

/// Cost per steadily rewritten page and frame: fault + re-protect against compare (2,048 of
/// 4,096 pages rewritten per round, scattered: separate runs).
#[test]
fn watched_against_fault_cost() {
    let _serial = serial();
    const N: u64 = 4096;
    const ROUNDS: u64 = 20;
    let s = Section::new(N * PAGE, false);
    let b = s.base();
    for p in 0..N {
        write_u64(b + p * PAGE, 0);
    }
    let mut t = ProtectTracker::new(b..b + N * PAGE, PAGE);
    let _i = install(&t);
    unsafe { t.sight(b..b + N * PAGE) };
    let round = |t: &mut ProtectTracker, k: u64| {
        let t0 = Instant::now();
        for p in (0..N).step_by(2) {
            write_u64(b + p * PAGE + 128, k * N + p + 1);
        }
        let w = t0.elapsed();
        let t0 = Instant::now();
        let got = collect(t);
        (w, t0.elapsed(), got.len())
    };
    let (mut fw, mut fc) = (Duration::ZERO, Duration::ZERO);
    for k in 0..ROUNDS {
        let (w, c, n) = round(&mut t, k);
        assert_eq!(n as u64, N / 2);
        fw += w;
        fc += c;
    }
    assert_eq!(unsafe { t.demote(b..b + N * PAGE) }, N);
    let (mut ww, mut wc) = (Duration::ZERO, Duration::ZERO);
    let f0 = t.signal_faults();
    for k in ROUNDS..2 * ROUNDS {
        let (w, c, n) = round(&mut t, k);
        assert_eq!(n as u64, N / 2);
        ww += w;
        wc += c;
    }
    assert_eq!(t.signal_faults(), f0);
    let us = |d: Duration| d.as_secs_f64() * 1e6 / (ROUNDS * N / 2) as f64;
    eprintln!(
        "per written page: faulting writes {:.2} us + collect {:.2} us; watched writes {:.3} us + \
         collect (compare of {N} pages) {:.2} us; collect per round {:.2} ms vs {:.2} ms",
        us(fw),
        us(fc),
        us(ww),
        us(wc),
        fc.as_secs_f64() * 1e3 / ROUNDS as f64,
        wc.as_secs_f64() * 1e3 / ROUNDS as f64
    );
}
