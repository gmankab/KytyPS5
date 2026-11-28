//! Synthetic model of the title's write pattern, shared by the benchmark binary and the tests.
//!
//! One mapping holds a *registered area* (many ranges with gaps, like class B allocations) and
//! an *unregistered heap*. Writer threads ("game threads") work in frames: each frame every
//! writer writes its share of a few hundred random registered pages, its share of a hot set of
//! registered pages written every frame, and a large volume of unregistered memory in 64 KiB
//! chunks. A driver thread asks the tracker once per frame (on a fixed clock, or lock-step as
//! fast as possible) and checks every report against a ground-truth log of the tracked writes.
//!
//! Ground truth: before a tracked write a writer reads the collect generation `g`, after it
//! `g2`; collect `k` runs while the generation is `k` and publishes `k + 1` afterwards. The
//! write must appear in one of the reports `g ..= g2 + 1` (missed write otherwise); a reported
//! page with no write whose window contains that report is a false positive.

// OS interface module: unsafe allowed for benchmark mappings (mmap, memfd) and raw guest writes; each block states its contract.
#![allow(unsafe_code)]

use crate::mprotect::MprotectTracker;
use crate::signal;
use crate::softdirty::{SoftDirtyRead, SoftDirtyTracker};
use crate::tracker::{CollectStats, WriteTracker};
use crate::uffd::UffdTracker;
use crate::util::{PerfCounter, thread_cpu_ns, thread_minor_faults};
use crate::{Error, PAGE, Result, hash::HashTracker};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Mechanism under test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mech {
    None,
    Mprotect,
    Uffd,
    SoftDirtyPagemap,
    SoftDirtyScan,
    Hash,
}

impl Mech {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "none" => Self::None,
            "mprotect" => Self::Mprotect,
            "uffd" => Self::Uffd,
            "softdirty" | "softdirty-pagemap" => Self::SoftDirtyPagemap,
            "softdirty-scan" => Self::SoftDirtyScan,
            "hash" => Self::Hash,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Mprotect => "mprotect",
            Self::Uffd => "uffd",
            Self::SoftDirtyPagemap => "softdirty-pagemap",
            Self::SoftDirtyScan => "softdirty-scan",
            Self::Hash => "hash",
        }
    }
}

/// Backing of the test mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    /// Private anonymous, transparent huge pages disabled for the mapping.
    Anon,
    /// Private anonymous with `MADV_HUGEPAGE`.
    AnonThp,
    /// memfd (shmem), `MAP_SHARED`, like the old emulator's guest backing.
    Memfd,
}

impl Backing {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "anon" => Self::Anon,
            "anon-thp" => Self::AnonThp,
            "memfd" => Self::Memfd,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub mech: Mech,
    pub backing: Backing,
    /// Whole mapping.
    pub total_bytes: u64,
    /// Target bytes registered (spread over `ranges` ranges with gaps).
    pub registered_bytes: u64,
    pub ranges: usize,
    pub writers: usize,
    /// Random registered pages written per frame (all writers together).
    pub cold_pages_per_frame: usize,
    /// Registered pages written every frame (all writers together).
    pub hot_pages: usize,
    /// Unregistered bytes written per frame (all writers together).
    pub unregistered_bytes_per_frame: u64,
    /// Frame clock; `None` = lock-step, as fast as possible.
    pub hz: Option<f64>,
    pub duration: Duration,
    pub verify: bool,
    pub seed: u64,
    /// Register neighbouring ranges as one span when the gap is at most this (bytes).
    pub coalesce_gap: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mech: Mech::Uffd,
            backing: Backing::Anon,
            total_bytes: 64 << 20,
            registered_bytes: 32 << 20,
            ranges: 64,
            writers: 3,
            cold_pages_per_frame: 300,
            hot_pages: 64,
            unregistered_bytes_per_frame: 4 << 20,
            hz: None,
            duration: Duration::from_millis(500),
            verify: true,
            seed: 1,
            coalesce_gap: 0,
        }
    }
}

/// Per-run results.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub frames: u64,
    pub register_ms: f64,
    pub registered_bytes: u64,
    pub ranges: usize,
    /// Tracker CPU per collect (ns), one per frame.
    pub collect_cpu_ns: Vec<u64>,
    /// Tracker instructions / cycles per collect (user + kernel; empty without perf access).
    pub collect_instr: Vec<u64>,
    pub collect_cycles: Vec<u64>,
    pub collect_wall_ns: Vec<u64>,
    pub collect_stats: CollectStats,
    /// Per tracked write latency (ns), all writers.
    pub write_lat_ns: Vec<u32>,
    /// Per 64 KiB unregistered chunk latency (ns), all writers.
    pub chunk_lat_ns: Vec<u32>,
    /// Writer CPU per frame quota (ns), all writers.
    pub writer_frame_cpu_ns: Vec<u64>,
    /// Writer instructions per frame quota (user + kernel).
    pub writer_frame_instr: Vec<u64>,
    pub writer_minor_faults: u64,
    pub writer_frames: u64,
    pub signal_faults: u64,
    pub tracked_writes: u64,
    pub missed: u64,
    pub false_positive_pages: u64,
    pub reported_pages: u64,
    pub notes: Vec<String>,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }
}

/// The test mapping; unmapped on drop.
pub struct Mapping {
    pub base: u64,
    pub len: u64,
}

impl Mapping {
    pub fn new(len: u64, backing: Backing) -> Result<Self> {
        // SAFETY: fresh mappings chosen by the kernel; every page is populated by writing it.
        unsafe {
            let p = match backing {
                Backing::Anon | Backing::AnonThp => libc::mmap(
                    std::ptr::null_mut(),
                    len as usize,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                    -1,
                    0,
                ),
                Backing::Memfd => {
                    let fd =
                        libc::memfd_create(c"psvi-coherence-bench".as_ptr(), libc::MFD_CLOEXEC);
                    if fd < 0 {
                        return Err(Error::Os("memfd_create", std::io::Error::last_os_error()));
                    }
                    if libc::ftruncate(fd, len as i64) != 0 {
                        libc::close(fd);
                        return Err(Error::Os("ftruncate", std::io::Error::last_os_error()));
                    }
                    let p = libc::mmap(
                        std::ptr::null_mut(),
                        len as usize,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        fd,
                        0,
                    );
                    libc::close(fd);
                    p
                }
            };
            if p == libc::MAP_FAILED {
                return Err(Error::Os("mmap", std::io::Error::last_os_error()));
            }
            let advice = match backing {
                Backing::AnonThp => libc::MADV_HUGEPAGE,
                _ => libc::MADV_NOHUGEPAGE,
            };
            libc::madvise(p, len as usize, advice);
            let base = p as u64;
            let mut a = base;
            while a < base + len {
                (*(a as *const AtomicU64)).store(1, Ordering::Relaxed);
                a += PAGE;
            }
            Ok(Self { base, len })
        }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: unmapping our own mapping; nothing references it after the run.
        unsafe { libc::munmap(self.base as *mut libc::c_void, self.len as usize) };
    }
}

/// Layout of registered ranges inside the mapping.
pub struct Layout {
    pub ranges: Vec<Range<u64>>,
    /// Page indices (from the mapping base) of registered pages.
    pub reg_pages: Vec<u32>,
    pub hot: Vec<u32>,
    /// Unregistered heap (bytes from base).
    pub heap: Range<u64>,
}

pub fn layout(cfg: &Config, base: u64) -> Layout {
    let mut rng = Rng(cfg.seed | 1);
    // Ranges fill on average 62.5% of their slot.
    let area =
        ((cfg.registered_bytes as f64 / 0.625) as u64).min(cfg.total_bytes * 7 / 8) & !(PAGE - 1);
    let n = cfg.ranges.max(1) as u64;
    let slot = (area / n) & !(PAGE - 1);
    let mut ranges = Vec::new();
    let mut reg_pages = Vec::new();
    for i in 0..n {
        let slot_pages = slot / PAGE;
        if slot_pages == 0 {
            break;
        }
        let min = (slot_pages / 4).max(1);
        let len = min + rng.below(slot_pages - min + 1);
        let len = len.min(slot_pages);
        let s = i * slot;
        ranges.push(base + s..base + s + len * PAGE);
        for p in 0..len {
            reg_pages.push((s / PAGE + p) as u32);
        }
    }
    let mut hot = Vec::new();
    for _ in 0..cfg.hot_pages.min(reg_pages.len()) {
        hot.push(reg_pages[rng.below(reg_pages.len() as u64) as usize]);
    }
    hot.sort_unstable();
    hot.dedup();
    let heap = (n * slot)..cfg.total_bytes;
    Layout {
        ranges,
        reg_pages,
        hot,
        heap,
    }
}

type Hook = Arc<dyn signal::FaultHook>;
type Made = (Option<Box<dyn WriteTracker>>, Option<Hook>);

fn make_tracker(cfg: &Config, map: &Mapping) -> Result<Made> {
    Ok(match cfg.mech {
        Mech::None => (None, None),
        Mech::Mprotect => {
            let t = MprotectTracker::new(map.base..map.base + map.len);
            let h: Hook = t.hook();
            (Some(Box::new(t)), Some(h))
        }
        Mech::Uffd => (Some(Box::new(UffdTracker::new()?)), None),
        Mech::SoftDirtyPagemap => (
            Some(Box::new(SoftDirtyTracker::new(SoftDirtyRead::Pagemap)?)),
            None,
        ),
        Mech::SoftDirtyScan => (
            Some(Box::new(SoftDirtyTracker::new(SoftDirtyRead::Scan)?)),
            None,
        ),
        Mech::Hash => (Some(Box::new(HashTracker::new())), None),
    })
}

struct Shared {
    frame: AtomicU64,
    generation: AtomicU64,
    done: AtomicU64,
    stop: AtomicBool,
    started: AtomicUsize,
}

#[derive(Default)]
struct WriterOut {
    log: Vec<(u32, u32, u32)>,
    write_lat: Vec<u32>,
    chunk_lat: Vec<u32>,
    frame_cpu: Vec<u64>,
    frame_instr: Vec<u64>,
    minflt: u64,
    frames: u64,
}

const MAX_SAMPLES: usize = 2_000_000;
const MAX_LOG: usize = 20_000_000;

#[allow(clippy::too_many_arguments)]
fn writer(id: usize, cfg: &Config, base: u64, lay: &Layout, sh: &Shared) -> WriterOut {
    let mut out = WriterOut::default();
    let mut rng = Rng((cfg.seed ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(id as u64 + 1))) | 1);
    let w = cfg.writers.max(1);
    let cold = cfg.cold_pages_per_frame / w + usize::from(id < cfg.cold_pages_per_frame % w);
    let hot: Vec<u32> = lay.hot.iter().copied().skip(id).step_by(w).collect();
    let chunk = 64 * 1024u64;
    let chunks = (cfg.unregistered_bytes_per_frame / w as u64).div_ceil(chunk);
    let heap_chunks = (lay.heap.end - lay.heap.start) / chunk;
    let mut counter = (id as u64) << 48;
    let mut last_frame = u64::MAX;
    let flt0 = thread_minor_faults();
    let perf = PerfCounter::for_this_thread();
    sh.started.fetch_add(1, Ordering::SeqCst);
    // Tracked targets of one frame, shuffled into the chunk writes.
    let mut targets: Vec<u32> = Vec::with_capacity(cold + hot.len());
    loop {
        // Wait for a new frame.
        let f = loop {
            if sh.stop.load(Ordering::Acquire) {
                out.minflt = thread_minor_faults() - flt0;
                return out;
            }
            let f = sh.frame.load(Ordering::Acquire);
            if f != last_frame {
                break f;
            }
            if cfg.hz.is_some() {
                std::thread::sleep(Duration::from_micros(200));
            } else {
                std::hint::spin_loop();
                std::thread::yield_now();
            }
        };
        last_frame = f;
        let cpu0 = thread_cpu_ns();
        let in0 = perf.as_ref().map_or(0, |p| p.read().0);
        targets.clear();
        for _ in 0..cold {
            targets.push(lay.reg_pages[rng.below(lay.reg_pages.len() as u64) as usize]);
        }
        targets.extend_from_slice(&hot);
        let n_t = targets.len() as u64;
        let total = n_t + chunks;
        let mut ti = 0usize;
        let mut ci = 0u64;
        for step in 0..total {
            // Interleave evenly: tracked write when its share of steps is due.
            let do_tracked =
                ti < targets.len() && (ci >= chunks || (ti as u64) * total <= step * n_t);
            if do_tracked {
                let pg = targets[ti];
                ti += 1;
                counter += 1;
                let addr = base + pg as u64 * PAGE + (rng.below(PAGE / 8) * 8);
                let g = sh.generation.load(Ordering::SeqCst);
                let t0 = Instant::now();
                // SAFETY: address inside the mapping, 8-byte aligned; atomic store keeps
                // concurrent hashing reads defined.
                unsafe { (*(addr as *const AtomicU64)).store(counter, Ordering::Relaxed) };
                let dt = t0.elapsed().as_nanos() as u32;
                let g2 = sh.generation.load(Ordering::SeqCst);
                if out.write_lat.len() < MAX_SAMPLES {
                    out.write_lat.push(dt);
                }
                if cfg.verify && out.log.len() < MAX_LOG {
                    out.log.push((pg, g as u32, g2 as u32));
                }
            } else {
                ci += 1;
                if heap_chunks == 0 {
                    continue;
                }
                let c = rng.below(heap_chunks);
                let a = base + lay.heap.start + c * chunk;
                let t0 = Instant::now();
                let mut p = a;
                while p < a + chunk {
                    // SAFETY: inside the mapping's unregistered heap, aligned.
                    unsafe { (*(p as *const AtomicU64)).store(counter, Ordering::Relaxed) };
                    p += 64;
                }
                if out.chunk_lat.len() < MAX_SAMPLES {
                    out.chunk_lat.push(t0.elapsed().as_nanos() as u32);
                }
            }
        }
        out.frame_cpu.push(thread_cpu_ns() - cpu0);
        if let Some(p) = &perf {
            out.frame_instr.push(p.read().0 - in0);
        }
        out.frames += 1;
        sh.done.fetch_add(1, Ordering::AcqRel);
    }
}

/// Runs one configuration.
pub fn run(cfg: &Config) -> Result<Report> {
    let map = Mapping::new(cfg.total_bytes, cfg.backing)?;
    let lay = layout(cfg, map.base);
    let mut reg_ranges: Vec<Range<u64>> = Vec::new();
    for r in &lay.ranges {
        match reg_ranges.last_mut() {
            Some(l) if cfg.coalesce_gap > 0 && r.start - l.end <= cfg.coalesce_gap => l.end = r.end,
            _ => reg_ranges.push(r.clone()),
        }
    }
    let mut rep = Report {
        ranges: lay.ranges.len(),
        ..Default::default()
    };
    let (mut tracker, fault_hook) = make_tracker(cfg, &map)?;
    let mut hook = None;
    let router = if fault_hook.is_some() {
        Some(signal::install()?)
    } else {
        None
    };
    if let (Some(r), Some(h)) = (router, fault_hook) {
        hook = Some(r.add(h)?);
    }
    // Register.
    let t0 = Instant::now();
    if let Some(t) = tracker.as_mut() {
        for r in &reg_ranges {
            // SAFETY: ranges inside our own mapping, nobody else changes their protection.
            unsafe { t.register(r.clone())? };
        }
        rep.registered_bytes = t.registered_bytes();
    }
    rep.register_ms = t0.elapsed().as_secs_f64() * 1e3;

    let sh = Shared {
        frame: AtomicU64::new(0),
        generation: AtomicU64::new(0),
        done: AtomicU64::new(0),
        stop: AtomicBool::new(false),
        started: AtomicUsize::new(0),
    };
    let mut reports: Vec<Vec<u32>> = Vec::new();
    let mut runs = Vec::new();
    let outs: Vec<WriterOut> = std::thread::scope(|s| -> Result<Vec<WriterOut>> {
        let handles: Vec<_> = (0..cfg.writers)
            .map(|i| {
                let (lay, sh) = (&lay, &sh);
                let base = map.base;
                s.spawn(move || writer(i, cfg, base, lay, sh))
            })
            .collect();
        while sh.started.load(Ordering::SeqCst) < cfg.writers {
            std::thread::yield_now();
        }
        let perf = PerfCounter::for_this_thread();
        let start = Instant::now();
        let period = cfg.hz.map(|h| Duration::from_secs_f64(1.0 / h));
        let mut frame = 0u64;
        let mut res = Ok(());
        // Frame 0 starts now.
        sh.frame.store(1, Ordering::Release);
        frame += 1;
        while start.elapsed() < cfg.duration {
            match period {
                Some(p) => {
                    let due = start + p * frame as u32;
                    let now = Instant::now();
                    if due > now {
                        std::thread::sleep(due - now);
                    }
                }
                None => {
                    while sh.done.load(Ordering::Acquire) < frame * cfg.writers as u64 {
                        std::thread::yield_now();
                    }
                }
            }
            // Collect.
            if let Some(t) = tracker.as_mut() {
                runs.clear();
                let c0 = thread_cpu_ns();
                let p0 = perf.as_ref().map(|p| p.read());
                let w0 = Instant::now();
                match t.collect(&mut runs) {
                    Ok(st) => {
                        rep.collect_cpu_ns.push(thread_cpu_ns() - c0);
                        if let (Some(p), Some((i0, y0))) = (&perf, p0) {
                            let (i1, y1) = p.read();
                            rep.collect_instr.push(i1 - i0);
                            rep.collect_cycles.push(y1 - y0);
                        }
                        rep.collect_wall_ns.push(w0.elapsed().as_nanos() as u64);
                        rep.collect_stats += st;
                    }
                    Err(e) => {
                        res = Err(e);
                        break;
                    }
                }
                sh.generation.fetch_add(1, Ordering::SeqCst);
                if cfg.verify {
                    let mut v = Vec::new();
                    for r in &runs {
                        let mut a = r.start.max(map.base);
                        while a < r.end.min(map.base + map.len) {
                            v.push(((a - map.base) / PAGE) as u32);
                            a += PAGE;
                        }
                    }
                    v.sort_unstable();
                    v.dedup();
                    rep.reported_pages += v.len() as u64;
                    reports.push(v);
                }
            }
            sh.frame.fetch_add(1, Ordering::AcqRel);
            frame += 1;
        }
        // In lock-step mode let the writers finish the last frame before stopping.
        if period.is_none() {
            while sh.done.load(Ordering::Acquire) < frame.saturating_sub(1) * cfg.writers as u64 {
                std::thread::yield_now();
            }
        }
        rep.frames = frame - 1;
        sh.stop.store(true, Ordering::Release);
        let outs = handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect();
        res.map(|_| outs)
    })?;
    if let Some(t) = tracker.as_ref() {
        rep.signal_faults = t.signal_faults();
    }
    // Final collect so writes of the last frame can be checked too.
    if let Some(t) = tracker.as_mut() {
        runs.clear();
        t.collect(&mut runs)?;
        if cfg.verify {
            let mut v: Vec<u32> = Vec::new();
            for r in &runs {
                let mut a = r.start.max(map.base);
                while a < r.end.min(map.base + map.len) {
                    v.push(((a - map.base) / PAGE) as u32);
                    a += PAGE;
                }
            }
            v.sort_unstable();
            v.dedup();
            reports.push(v);
        }
        // Unregister everything before the mapping goes away.
        for r in &reg_ranges {
            t.unregister(r.clone())?;
        }
    }
    if let (Some(r), Some(h)) = (router, hook) {
        r.remove(h);
    }
    for o in &outs {
        rep.write_lat_ns.extend_from_slice(&o.write_lat);
        rep.chunk_lat_ns.extend_from_slice(&o.chunk_lat);
        rep.writer_frame_cpu_ns.extend_from_slice(&o.frame_cpu);
        rep.writer_frame_instr.extend_from_slice(&o.frame_instr);
        rep.writer_minor_faults += o.minflt;
        rep.writer_frames += o.frames;
        rep.tracked_writes += o.write_lat.len() as u64;
    }
    if cfg.verify && tracker.is_some() {
        verify(&outs, &reports, &mut rep);
    }
    Ok(rep)
}

fn verify(outs: &[WriterOut], reports: &[Vec<u32>], rep: &mut Report) {
    let nrep = reports.len();
    let mut expected: Vec<Vec<u32>> = vec![Vec::new(); nrep];
    for o in outs {
        for &(pg, g, g2) in &o.log {
            let (g, g2) = (g as usize, g2 as usize);
            let mut found = false;
            for k in g..=(g2 + 1).min(nrep.saturating_sub(1)) {
                if k < nrep {
                    expected[k].push(pg);
                    if reports[k].binary_search(&pg).is_ok() {
                        found = true;
                    }
                }
            }
            if !found && g < nrep {
                rep.missed += 1;
            }
        }
    }
    for (k, e) in expected.iter_mut().enumerate() {
        e.sort_unstable();
        e.dedup();
        rep.false_positive_pages += reports[k]
            .iter()
            .filter(|p| e.binary_search(p).is_err())
            .count() as u64;
    }
}

/// Median, 10th and 90th percentile.
pub fn quantiles<T: Copy + Ord + Default>(v: &[T], qs: &[f64]) -> Vec<T> {
    if v.is_empty() {
        return qs.iter().map(|_| T::default()).collect();
    }
    let mut s = v.to_vec();
    s.sort_unstable();
    qs.iter()
        .map(|q| s[((s.len() - 1) as f64 * q).round() as usize])
        .collect()
}
