//! Drive mode, Linux: the live CPU-write source (the counterpart of [`crate::win_writes`]).
//! Asynchronous userfaultfd write-protect ([`psvi_coherence::uffd`]): a write to a protected
//! page is resolved inside the kernel (no signal, no handler, nothing in the emulator), the page
//! loses its protection bit, and `PAGEMAP_SCAN` reports and re-protects it atomically.
//!
//! - **What is tracked**: what PSVI reads. Every guest read through [`LiveMemory`] first
//!   *sights* its range (lock-free bitmap check of 2 MiB chunks; a chunk not seen yet is armed
//!   before the read: every mapping in it not yet registered is registered for asynchronous
//!   write-protect and protected). Memory that cannot be registered is reported as rewritten at
//!   every collect (re-read), logged once.
//! - **Collect**: synchronously, per segment, in the renderer's `apply_cpu_writes` (the write
//!   source): one `PAGEMAP_SCAN` per window over the armed span reports the pages written since
//!   the previous collect (4 KiB exact: guest memory is memfd/shmem without huge pages) and
//!   write-protects them again; they go to the arena, the texture cache and resolve.
//! - **Mappings that replace armed ones** (unmap + map, AMM commit): a new VMA does not inherit
//!   the registration, so its writes would go unseen. The emulator's mem events 1 (unmap) and 3
//!   (AMM map / unmap) mark their range written and queue it for a registration check at the next
//!   collect; every armed chunk is checked again at least every `PSVI_WRITE_TRACK_CHECK_MS`
//!   (default 250; 0 = every collect) for mappings no event announced. A mapping found
//!   unregistered is registered, protected and reported written.
//! - **PSVI's own writes** (labels, GPU write-backs) go through the emulator's backing alias
//!   (another VMA): never reported.
//!
//! Costs: the title's first write to a protected page after each collect takes one minor fault
//! resolved in the kernel; collect is one ioctl per window plus one per armed island when the
//! registration check runs. The status line (`PSVI-WRITES-LINUX`, every 5 s) has the totals and
//! the process's minor faults.
//!
//! Environment: `PSVI_WRITE_TRACK=0` (off: no source; the UBO recheck and the content watch stay
//! the fallbacks), `PSVI_WRITE_TRACK_CHECK_MS`.

// OS interface module: unsafe allowed for registering guest ranges with userfaultfd (the
// emulator owns the mappings) and the test's mappings; each block states its contract.
#![allow(unsafe_code)]

use crate::host::HostLog;
use crate::memory::LiveMemory;
use psvi_coherence::ranges::RangeSet;
use psvi_coherence::uffd::UffdTracker;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Guest range of the title's mappings outside the low system range (the same bounds as
/// [`crate::win_writes`]: GUEST_DEFAULT_MAP_BASE up to HOST_USER_MAX + 1).
pub const WINDOW: Range<u64> = 0x2_0000_0000..0xfc_0000_0000;
/// The emulator's extended memory (automatic memory of the title's streaming).
pub const WINDOW_EXT: Range<u64> = 0x0800_0000_0000..0x0880_0000_0000;
/// Arming granularity (one page table).
pub const CHUNK: u64 = 2 << 20;

/// Mem event kinds handled here (psvi_ffi.h).
pub mod kind {
    pub const UNMAPPED: u32 = 1;
    pub const STREAMED: u32 = 2;
    pub const AMM: u32 = 3;
}

/// One bit per chunk of a window (set = armed).
struct Bits {
    window: Range<u64>,
    words: Box<[AtomicU64]>,
}

impl Bits {
    fn new(window: Range<u64>) -> Self {
        let chunks = (window.end - window.start).div_ceil(CHUNK);
        let words = (0..chunks.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        Self { window, words }
    }

    fn holds(&self, lo: u64, hi: u64) -> bool {
        lo >= self.window.start && hi <= self.window.end
    }

    fn index(&self, a: u64) -> usize {
        ((a - self.window.start) / CHUNK) as usize
    }

    fn get(&self, i: usize) -> bool {
        self.words.get(i / 64).is_some_and(|w| w.load(Acquire) & (1 << (i % 64)) != 0)
    }

    fn set(&self, i: usize) {
        if let Some(w) = self.words.get(i / 64) {
            w.fetch_or(1 << (i % 64), Release);
        }
    }

    /// The chunks of `[lo, hi)` (inside the window) not armed yet.
    fn missing(&self, lo: u64, hi: u64) -> Vec<usize> {
        let (a, b) = (self.index(lo), self.index(hi - 1));
        (a..=b).filter(|&i| !self.get(i)).collect()
    }

    fn chunk(&self, i: usize) -> Range<u64> {
        let s = self.window.start + i as u64 * CHUNK;
        s..(s + CHUNK).min(self.window.end)
    }
}

#[derive(Default)]
struct Counters {
    collects: AtomicU64,
    skipped: AtomicU64,
    collect_ns: AtomicU64,
    collect_ns_max: AtomicU64,
    reported_bytes: AtomicU64,
    scan_reported_bytes: AtomicU64,
    scan_calls: AtomicU64,
    checks: AtomicU64,
    check_calls: AtomicU64,
    check_ns: AtomicU64,
    rearmed_bytes: AtomicU64,
    sightings: AtomicU64,
    sight_ns: AtomicU64,
    armed_chunks: AtomicU64,
    arm_failures: AtomicU64,
    outside_reads: AtomicU64,
    first_outside: AtomicU64,
    events: AtomicU64,
    errors: AtomicU64,
}

/// Ranges from mem events: (written, to check for a lost registration).
type EventRanges = (Vec<Range<u64>>, Vec<Range<u64>>);

struct Inner {
    uffd: UffdTracker,
    /// Armed chunks (both windows).
    armed: RangeSet,
    /// Parts of armed chunks that could not be registered: reported at every collect.
    volatile: RangeSet,
    last_full_check: Instant,
}

pub struct LinWrites {
    bits: [Bits; 2],
    inner: Mutex<Inner>,
    /// From the emulator's thread (mem events): (written, recheck) ranges, drained by collect.
    events: Mutex<EventRanges>,
    events_any: AtomicBool,
    check_every: Duration,
    /// The host's event counter (the next event's sequence number), read before each scan.
    events_offered: Box<dyn Fn() -> u64 + Send + Sync>,
    /// Every event below this was offered before the last scan started: a segment at or below
    /// it was submitted before that scan, so the writes its ops may read are already reported.
    covered: AtomicU64,
    warned_volatile: AtomicBool,
    log: HostLog,
    n: Counters,
    last_log: Mutex<(Instant, u64, u64)>,
}

/// Starts the source over `mem` (drive mode with live rendering): installs the read hook, the
/// write source and its cover. None when `PSVI_WRITE_TRACK=0` or userfaultfd is unavailable.
pub fn start(
    mem: &LiveMemory,
    events_offered: Box<dyn Fn() -> u64 + Send + Sync>,
    log: HostLog,
) -> Option<Arc<LinWrites>> {
    if std::env::var("PSVI_WRITE_TRACK").is_ok_and(|v| v.trim() == "0") {
        log.line("PSVI: CPU-write source: off (PSVI_WRITE_TRACK=0)");
        return None;
    }
    let check_ms = std::env::var("PSVI_WRITE_TRACK_CHECK_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(250);
    let w = match LinWrites::new(Duration::from_millis(check_ms), events_offered, log) {
        Ok(w) => Arc::new(w),
        Err(e) => {
            log.line(&format!(
                "PSVI: WARNING: CPU-write source uffd-async unavailable ({e}): guest memory the CPU \
                 rewrites after its first upload is NOT refreshed"
            ));
            return None;
        }
    };
    let s = Arc::clone(&w);
    mem.set_read_hook(Box::new(move |lo, hi| s.sight(lo, hi)));
    let s = Arc::clone(&w);
    mem.set_write_source(Box::new(move |_, upto, out| s.collect(upto, out)));
    mem.set_write_cover(Box::new(LinWrites::covers));
    log.line(&format!(
        "PSVI: CPU-write source: uffd-async (Linux asynchronous write-protect of what PSVI reads, \
         2 MiB chunks, windows {:#x}..{:#x} and {:#x}..{:#x}, registration check every {check_ms} ms \
         and after unmap / AMM events; PSVI_WRITE_TRACK=0 turns it off)",
        WINDOW.start, WINDOW.end, WINDOW_EXT.start, WINDOW_EXT.end
    ));
    Some(w)
}

fn minflt() -> u64 {
    // SAFETY: getrusage fills the struct it is given.
    unsafe {
        let mut u: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut u) == 0 {
            u.ru_minflt as u64
        } else {
            0
        }
    }
}

impl LinWrites {
    pub fn new(
        check_every: Duration,
        events_offered: Box<dyn Fn() -> u64 + Send + Sync>,
        log: HostLog,
    ) -> psvi_coherence::Result<Self> {
        Self::with_windows(WINDOW, WINDOW_EXT, check_every, events_offered, log)
    }

    fn with_windows(
        main: Range<u64>,
        ext: Range<u64>,
        check_every: Duration,
        events_offered: Box<dyn Fn() -> u64 + Send + Sync>,
        log: HostLog,
    ) -> psvi_coherence::Result<Self> {
        let uffd = UffdTracker::new()?;
        Ok(Self {
            bits: [Bits::new(main), Bits::new(ext)],
            inner: Mutex::new(Inner {
                uffd,
                armed: RangeSet::new(),
                volatile: RangeSet::new(),
                last_full_check: Instant::now(),
            }),
            events: Mutex::new((Vec::new(), Vec::new())),
            events_any: AtomicBool::new(false),
            check_every,
            events_offered,
            covered: AtomicU64::new(0),
            warned_volatile: AtomicBool::new(false),
            log,
            n: Counters::default(),
            last_log: Mutex::new((Instant::now(), minflt(), 0)),
        })
    }

    /// Are CPU writes to `[lo, hi)` reported once the range was read? True inside the windows.
    pub fn covers(lo: u64, hi: u64) -> bool {
        (lo >= WINDOW.start && hi <= WINDOW.end) || (lo >= WINDOW_EXT.start && hi <= WINDOW_EXT.end)
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Before a read of `[lo, hi)` (PSVI's threads): chunks not armed yet are armed first.
    #[inline]
    pub fn sight(&self, lo: u64, hi: u64) {
        if hi <= lo {
            return;
        }
        let Some(b) = self.bits.iter().find(|b| b.holds(lo, hi)) else {
            if self.n.outside_reads.fetch_add(1, Relaxed) == 0 {
                self.n.first_outside.store(lo, Relaxed);
            }
            return;
        };
        // Fast path: every chunk armed (one or two bit tests for a typical read).
        let (a, z) = (b.index(lo), b.index(hi - 1));
        if (a..=z).all(|i| b.get(i)) {
            return;
        }
        let t0 = Instant::now();
        let mut g = self.lock();
        for i in b.missing(lo, hi) {
            let c = b.chunk(i);
            let _ = self.arm(&mut g, c, false, &mut Vec::new());
            self.n.armed_chunks.fetch_add(1, Relaxed);
            b.set(i);
        }
        drop(g);
        self.n.sightings.fetch_add(1, Relaxed);
        self.n.sight_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }

    /// Registers and protects every mapping in `range` not registered yet. `rearm`: the range was
    /// armed before (a mapping replaced a registered one): what is registered now is reported
    /// written. Returns the bytes registered.
    fn arm(&self, g: &mut Inner, range: Range<u64>, rearm: bool, written: &mut Vec<Range<u64>>) -> u64 {
        let mut un = Vec::new();
        if g.uffd.scan_unregistered(range.clone(), &mut un).is_err() {
            self.n.errors.fetch_add(1, Relaxed);
        }
        let mut bytes = 0;
        for u in un {
            // SAFETY: guest memory the emulator mapped for the title; the emulator registers no
            // userfaultfd of its own and its page tracker does not run in drive mode. Async
            // write-protect resolves the title's writes in the kernel (no handler needed).
            let ok = unsafe { g.uffd.register_vma_only(u.clone()) }.is_ok()
                && g.uffd.set_writeprotect(u.clone(), true).is_ok();
            if ok {
                bytes += u.end - u.start;
                if rearm {
                    written.push(u);
                }
            } else {
                self.n.arm_failures.fetch_add(1, Relaxed);
                g.volatile.insert(u);
            }
        }
        g.armed.insert(range);
        bytes
    }

    /// The write source: ranges written since the previous call (render thread, per segment
    /// `upto`, the event that ends it). The scan is skipped when the segment was submitted before
    /// the previous scan started (a renderer behind the title catches up without a scan per
    /// segment); the events' ranges and the volatile ranges are reported every time.
    pub fn collect(&self, upto: u64, out: &mut Vec<(u64, u64)>) {
        let t0 = Instant::now();
        let scan = upto >= self.covered.load(Relaxed);
        let (ev_written, ev_check) = if self.events_any.swap(false, Acquire) {
            let mut e = self.events.lock().unwrap_or_else(|e| e.into_inner());
            (std::mem::take(&mut e.0), std::mem::take(&mut e.1))
        } else {
            (Vec::new(), Vec::new())
        };
        let mut w: Vec<Range<u64>> = Vec::new();
        let mut g = self.lock();
        if scan {
            // Read before the scan: every write made before these events is in the page tables.
            self.covered.store((self.events_offered)(), Relaxed);
        } else {
            self.n.skipped.fetch_add(1, Relaxed);
        }
        // Registration check: everything armed when due, else the ranges events named.
        let full = scan && g.last_full_check.elapsed() >= self.check_every;
        let check: Vec<Range<u64>> = if full {
            g.last_full_check = Instant::now();
            g.armed.ranges().to_vec()
        } else {
            ev_check.iter().flat_map(|r| g.armed.clip(r.clone()).collect::<Vec<_>>()).collect()
        };
        if !check.is_empty() {
            let c0 = Instant::now();
            let mut un = Vec::new();
            for r in check {
                match g.uffd.scan_unregistered(r, &mut un) {
                    Ok(c) => {
                        self.n.check_calls.fetch_add(c, Relaxed);
                    }
                    Err(_) => {
                        self.n.errors.fetch_add(1, Relaxed);
                    }
                }
            }
            let vol: Vec<Range<u64>> = g.volatile.ranges().to_vec();
            for u in un {
                // Known volatile parts stay volatile (reported below anyway).
                if vol.iter().any(|v| v.start <= u.start && u.end <= v.end) {
                    continue;
                }
                let b = self.arm(&mut g, u, true, &mut w);
                self.n.rearmed_bytes.fetch_add(b, Relaxed);
            }
            self.n.checks.fetch_add(1, Relaxed);
            self.n.check_ns.fetch_add(c0.elapsed().as_nanos() as u64, Relaxed);
        }
        // The written pages of each window's armed span, re-protected.
        for b in self.bits.iter().filter(|_| scan) {
            let mut span: Option<Range<u64>> = None;
            for r in g.armed.ranges() {
                if r.start >= b.window.start && r.end <= b.window.end {
                    span = Some(match span {
                        None => r.clone(),
                        Some(s) => s.start..r.end,
                    });
                }
            }
            let Some(span) = span else { continue };
            let mut runs = Vec::new();
            match g.uffd.collect_written(span, &mut runs) {
                Ok(c) => {
                    self.n.scan_calls.fetch_add(c, Relaxed);
                }
                Err(_) => {
                    self.n.errors.fetch_add(1, Relaxed);
                }
            }
            for r in runs {
                for c in g.armed.clip(r) {
                    // Each page reported by the scan cost the title one write fault.
                    self.n.scan_reported_bytes.fetch_add(c.end - c.start, Relaxed);
                    w.push(c);
                }
            }
        }
        let vol_bytes = g.volatile.len_bytes();
        w.extend(g.volatile.ranges().iter().cloned());
        let first_vol = g.volatile.ranges().first().map(|r| r.start);
        // Event ranges only where PSVI read (an unmap or AMM event can name gigabytes; whatever
        // PSVI never read holds no copy to refresh, and a later read arms it first).
        for r in ev_written {
            w.extend(g.armed.clip(r));
        }
        drop(g);
        let mut bytes = 0;
        for r in &w {
            bytes += r.end - r.start;
            out.push((r.start, r.end));
        }
        let ns = t0.elapsed().as_nanos() as u64;
        self.n.collects.fetch_add(1, Relaxed);
        self.n.collect_ns.fetch_add(ns, Relaxed);
        self.n.collect_ns_max.fetch_max(ns, Relaxed);
        self.n.reported_bytes.fetch_add(bytes, Relaxed);
        if vol_bytes > 0 && !self.warned_volatile.swap(true, Relaxed) {
            self.log.line(&format!(
                "PSVI: CPU-write source: {:.2} MiB PSVI reads cannot be write-protected (first at \
                 {:#x}): reported rewritten at every segment (re-read)",
                vol_bytes as f64 / (1 << 20) as f64,
                first_vol.unwrap_or(0)
            ));
        }
        self.maybe_log();
    }

    /// Mem events (the emulator's thread; never blocks on a collect): 1 / 3 mark the range
    /// written and queue it for the registration check, 2 marks it written.
    pub fn mem_event(&self, kind: u32, addr: u64, len: u64) {
        if len == 0 || !matches!(kind, kind::UNMAPPED | kind::STREAMED | kind::AMM) {
            return;
        }
        let r = addr..addr.saturating_add(len);
        let Some(b) = self.bits.iter().find(|b| r.start < b.window.end && r.end > b.window.start) else {
            return;
        };
        let r = r.start.max(b.window.start)..r.end.min(b.window.end);
        self.n.events.fetch_add(1, Relaxed);
        let mut e = self.events.lock().unwrap_or_else(|e| e.into_inner());
        if kind != kind::STREAMED {
            let c = (r.start & !(CHUNK - 1))..r.end.next_multiple_of(CHUNK);
            e.1.push(c);
        }
        e.0.push(r);
        if e.0.len() > 1 << 16 {
            // Bounded: collapse (a wide re-read once is harmless).
            let lo = e.0.iter().map(|x| x.start).min().unwrap_or(0);
            let hi = e.0.iter().map(|x| x.end).max().unwrap_or(0);
            e.0.clear();
            e.0.push(lo..hi);
        }
        if e.1.len() > 1 << 16 {
            e.1.clear();
            // The full check covers everything.
            self.lock().last_full_check = Instant::now() - self.check_every - Duration::from_secs(1);
        }
        drop(e);
        self.events_any.store(true, Release);
    }

    /// One status line (also logged every 5 s from collect).
    pub fn status(&self) -> String {
        let (armed, islands, vol) = {
            let g = self.lock();
            (g.armed.len_bytes(), g.armed.ranges().len(), g.volatile.len_bytes())
        };
        let mib = |b: u64| b as f64 / (1 << 20) as f64;
        let ms = |ns: u64| ns as f64 / 1e6;
        let n = &self.n;
        format!(
            "PSVI-WRITES-LINUX armed_mib={:.0} islands={islands} volatile_mib={:.2} collects={} \
             scans_skipped={} collect_ms={:.1} collect_us_max={} reported_mib={:.2} scan_reported_mib={:.2} scan_calls={} checks={} \
             check_calls={} check_ms={:.1} rearmed_mib={:.2} sightings={} sight_ms={:.1} \
             armed_chunks={} arm_failures={} events={} outside_reads={} first_outside={:#x} errors={} \
             minflt_total={}",
            mib(armed),
            mib(vol),
            n.collects.load(Relaxed),
            n.skipped.load(Relaxed),
            ms(n.collect_ns.load(Relaxed)),
            n.collect_ns_max.load(Relaxed) / 1000,
            mib(n.reported_bytes.load(Relaxed)),
            mib(n.scan_reported_bytes.load(Relaxed)),
            n.scan_calls.load(Relaxed),
            n.checks.load(Relaxed),
            n.check_calls.load(Relaxed),
            ms(n.check_ns.load(Relaxed)),
            mib(n.rearmed_bytes.load(Relaxed)),
            n.sightings.load(Relaxed),
            ms(n.sight_ns.load(Relaxed)),
            n.armed_chunks.load(Relaxed),
            n.arm_failures.load(Relaxed),
            n.events.load(Relaxed),
            n.outside_reads.load(Relaxed),
            n.first_outside.load(Relaxed),
            n.errors.load(Relaxed),
            minflt(),
        )
    }

    fn maybe_log(&self) {
        let Ok(mut last) = self.last_log.try_lock() else {
            return;
        };
        if last.0.elapsed() < Duration::from_secs(5) {
            return;
        }
        let secs = last.0.elapsed().as_secs_f64();
        let (f, c) = (minflt(), self.n.collect_ns.load(Relaxed) + self.n.sight_ns.load(Relaxed));
        let line = format!(
            "{} | interval minflt/s={:.0} source_ms/s={:.2}",
            self.status(),
            f.saturating_sub(last.1) as f64 / secs,
            c.saturating_sub(last.2) as f64 / 1e6 / secs
        );
        *last = (Instant::now(), f, c);
        drop(last);
        self.log.line(&line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test at a time: they map fixed addresses.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// A memfd mapped shared at `base` (like the emulator's direct memory) and once more
    /// elsewhere (the backing alias). None if `base` is taken.
    fn map_twice(base: u64, len: usize) -> Option<(u64, i32)> {
        // SAFETY: a fresh memfd mapped at an unused fixed address (NOREPLACE) and once more.
        unsafe {
            let fd = libc::memfd_create(c"KytyDirectMemory".as_ptr(), 0);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            let rw = libc::PROT_READ | libc::PROT_WRITE;
            let p = libc::mmap(base as *mut _, len, rw, libc::MAP_SHARED | libc::MAP_FIXED_NOREPLACE, fd, 0);
            let a = libc::mmap(std::ptr::null_mut(), len, rw, libc::MAP_SHARED, fd, 0);
            (p as u64 == base).then_some((a as u64, fd))
        }
    }

    fn poke(a: u64, v: u8) {
        // SAFETY: the tests only poke their own mappings.
        unsafe { std::ptr::write_volatile(a as *mut u8, v) };
    }

    fn collect(w: &LinWrites) -> Vec<(u64, u64)> {
        let mut v = Vec::new();
        w.collect(u64::MAX, &mut v);
        v.sort_unstable();
        v
    }

    fn source(base: u64, check: Duration) -> Option<LinWrites> {
        match LinWrites::with_windows(base..base + (64 << 20), WINDOW_EXT, check, Box::new(|| 0), HostLog::new(None, std::ptr::null())) {
            Ok(w) => Some(w),
            Err(e) => {
                eprintln!("SKIP: userfaultfd unavailable ({e})");
                None
            }
        }
    }

    /// Writes after the read are reported page-exact; writes through the alias (PSVI's own) and
    /// to chunks never read are not; a second collect is empty.
    #[test]
    fn reports_cpu_writes_after_sight() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let base: u64 = 0x3c_0000_0000;
        let len = 8 << 20;
        let Some((alias, fd)) = map_twice(base, len) else {
            eprintln!("SKIP: cannot map the test range");
            return;
        };
        let Some(w) = source(base, Duration::from_secs(3600)) else { return };
        poke(base + 0x1000, 1); // before the sight: not reported
        w.sight(base, base + 0x3000);
        assert!(collect(&w).is_empty());
        poke(base + 0x2000, 2);
        poke(base + 0x2001, 3);
        poke(base + 0x1f_f000, 4); // same chunk, not read itself: still reported (exact page)
        poke(base + (4 << 20), 5); // chunk never sighted
        poke(alias + 0x5000, 6); // backing alias
        assert_eq!(collect(&w), vec![(base + 0x2000, base + 0x3000), (base + 0x1f_f000, base + 0x20_0000)]);
        assert!(collect(&w).is_empty());
        poke(base + 0x2000, 7);
        assert_eq!(collect(&w), vec![(base + 0x2000, base + 0x3000)]);
        drop(w);
        // SAFETY: mapped above; the source is gone.
        unsafe {
            libc::munmap(base as *mut _, len);
            libc::munmap(alias as *mut _, len);
            libc::close(fd);
        }
    }

    /// A segment submitted before the previous scan started needs no scan of its own: its
    /// writes were reported then. The next segment past the scan's mark scans again.
    #[test]
    fn segments_behind_the_last_scan_skip_it() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let base: u64 = 0x3a_0000_0000;
        let len = 2 << 20;
        let Some((alias, fd)) = map_twice(base, len) else {
            eprintln!("SKIP: cannot map the test range");
            return;
        };
        let offered = Arc::new(AtomicU64::new(10));
        let o = Arc::clone(&offered);
        let Ok(w) = LinWrites::with_windows(
            base..base + (64 << 20),
            WINDOW_EXT,
            Duration::from_secs(3600),
            Box::new(move || o.load(Relaxed)),
            HostLog::new(None, std::ptr::null()),
        ) else {
            eprintln!("SKIP: userfaultfd unavailable");
            return;
        };
        w.sight(base, base + 0x1000);
        let at = |upto: u64| {
            let mut v = Vec::new();
            w.collect(upto, &mut v);
            v
        };
        assert!(at(3).is_empty()); // scans; events below 10 are covered now
        offered.store(20, Relaxed);
        poke(base + 0x3000, 1);
        assert!(at(9).is_empty(), "submitted before the scan: skipped");
        assert_eq!(w.n.skipped.load(Relaxed), 1);
        assert_eq!(at(10), vec![(base + 0x3000, base + 0x4000)]);
        // Events are reported even when the scan is skipped.
        w.mem_event(kind::STREAMED, base + 0x8000, 0x100);
        // ... where PSVI read: the part of an event outside the armed chunks is not reported.
        w.mem_event(kind::UNMAPPED, base + (4 << 20), 1 << 30);
        assert_eq!(at(15), vec![(base + 0x8000, base + 0x8100)]);
        drop(w);
        // SAFETY: mapped above; the source is gone.
        unsafe {
            libc::munmap(base as *mut _, len);
            libc::munmap(alias as *mut _, len);
            libc::close(fd);
        }
    }

    /// A mapping that replaces an armed one is unregistered: the unmap event's check finds it,
    /// reports it written and arms it, so later writes are reported again. Without an event the
    /// periodic check does the same.
    #[test]
    fn replaced_mapping_is_rearmed() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let base: u64 = 0x3b_0000_0000;
        let len = 2 << 20;
        let Some((alias, fd)) = map_twice(base, len) else {
            eprintln!("SKIP: cannot map the test range");
            return;
        };
        let Some(w) = source(base, Duration::from_secs(3600)) else { return };
        w.sight(base, base + 0x1000);
        assert!(collect(&w).is_empty());
        let remap = |off: u64| {
            // SAFETY: replaces part of the test mapping with a fresh anonymous one (MAP_FIXED).
            let p = unsafe {
                libc::mmap(
                    (base + off) as *mut _,
                    0x4000,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                    -1,
                    0,
                )
            };
            assert_eq!(p as u64, base + off);
        };
        // Announced: event 1 before the remap.
        w.mem_event(kind::UNMAPPED, base + 0x10000, 0x4000);
        remap(0x10000);
        let r = collect(&w);
        assert_eq!(r, vec![(base + 0x10000, base + 0x14000), (base + 0x10000, base + 0x14000)]);
        poke(base + 0x11000, 1);
        assert_eq!(collect(&w), vec![(base + 0x11000, base + 0x12000)]);
        // Unannounced: the periodic check (forced due) finds it.
        remap(0x40000);
        poke(base + 0x41000, 2);
        assert!(collect(&w).is_empty(), "not checked yet: missed until the check");
        w.lock().last_full_check = Instant::now() - Duration::from_secs(7200);
        assert_eq!(collect(&w), vec![(base + 0x40000, base + 0x44000)]);
        poke(base + 0x42000, 3);
        assert_eq!(collect(&w), vec![(base + 0x42000, base + 0x43000)]);
        assert!(LinWrites::covers(WINDOW.start, WINDOW.start + 8));
        assert!(!LinWrites::covers(0x1000, 0x2000));
        drop(w);
        // SAFETY: mapped above; the source is gone.
        unsafe {
            libc::munmap(base as *mut _, len);
            libc::munmap(alias as *mut _, len);
            libc::close(fd);
        }
    }
    /// Cost of a collect over a large armed span (populated, nothing written) and of the full
    /// registration check: `cargo test -p psvi-ffi --lib lin_writes_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "measurement"]
    fn lin_writes_cost() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let base: u64 = 0x30_0000_0000;
        let len: usize = 1 << 30;
        let Some((alias, fd)) = map_twice(base, len) else { return };
        // Populate every page (through the alias: the guest view's PTEs stay empty) and through
        // the guest view for the first half.
        for p in (0..len as u64).step_by(4096) {
            poke(alias + p, 1);
            if p < len as u64 / 2 {
                poke(base + p, 1);
            }
        }
        let Ok(w) = LinWrites::with_windows(base..base + (4 << 30), WINDOW_EXT, Duration::from_secs(3600), Box::new(|| 0), HostLog::new(None, std::ptr::null())) else { return };
        let t = Instant::now();
        // Islands: every other chunk sighted (256 islands).
        for c in (0..len as u64).step_by(2 * CHUNK as usize) {
            w.sight(base + c, base + c + 8);
        }
        eprintln!("arm 256 chunks: {:?}", t.elapsed());
        let _ = collect(&w);
        let t = Instant::now();
        for _ in 0..100 {
            let _ = collect(&w);
        }
        eprintln!("collect (scan only): {:?} each", t.elapsed() / 100);
        let t = Instant::now();
        for _ in 0..100 {
            w.lock().last_full_check = Instant::now() - Duration::from_secs(7200);
            let _ = collect(&w);
        }
        eprintln!("collect + full check: {:?} each", t.elapsed() / 100);
        for c in (0..len as u64).step_by(2 * CHUNK as usize) {
            for p in (0..CHUNK).step_by(4096 * 8) {
                poke(base + c + p, 2);
            }
        }
        let t = Instant::now();
        let n = collect(&w).len();
        eprintln!("collect of {n} written pages: {:?}", t.elapsed());
        eprintln!("{}", w.status());
        drop(w);
        // SAFETY: mapped above; the source is gone.
        unsafe {
            libc::munmap(base as *mut _, len);
            libc::munmap(alias as *mut _, len);
            libc::close(fd);
        }
    }
}
