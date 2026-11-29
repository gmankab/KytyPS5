//! Coherence AUDIT in drive mode (null rendering: nothing is GPU-cached, so the tracker only
//! measures). A thread of its own owns a `psvi_coherence::registry::FrameDriver` with the
//! asynchronous userfaultfd write-protect tracker only (never the protection-fault fallback:
//! the emulator's fault handler does not route to PSVI yet), and runs `begin_frame` once per
//! title frame (suspend point). Modes (option `coherence`, toggle `psvi_coh`):
//!
//! - 0: off (driver dropped: the userfaultfd is closed, every registration ends);
//! - 1: the long-lived GPU-read set: the persistent indirect-register-table range
//!   (`psvi_title::observed::TABLE_RANGE`) and every registered shader's code range;
//! - 2: everything: every guest direct-memory mapping (`memfd:KytyDirectMemory` in
//!   `/proc/self/maps`) except the command-chunk pool (class A, read from the title's pool
//!   globals), i.e. the full dirty-page census.
//!
//! Per frame it reports pages written (split: register-table range, shader code, ranges the
//! emulator reported as streamed-in (AMPR reads), everything else), collect system calls and
//! the thread's CPU time and instructions.

use crate::perf::Perf;
use psvi_coherence::registry::{BMechanism, Class, Config, FrameDriver};
use std::ops::Range;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

pub enum CohMsg {
    Mode(u8),
    Shader(u64, u64),
    /// The chunk pool (class A; excluded from mode 2).
    Pool(u64, u64),
    /// A title frame ended.
    Tick,
    /// Host memory events (`psvi_ffi_mem_event`): kind 1 unmap, 2 streamed-in (AMPR read
    /// completed), 3 commit / unmap of streamed pages.
    Mem(u32, u64, u64),
    Stop,
}

/// Interval totals (reset by [`CohAudit::take`]).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct CohTotals {
    pub mode: u8,
    pub frames: u64,
    pub cpu_ns: u64,
    pub instructions: u64,
    pub syscalls: u64,
    pub pages_scanned: u64,
    pub dirty_pages: u64,
    pub dirty_tables: u64,
    pub dirty_shaders: u64,
    pub dirty_streamed: u64,
    pub dirty_other: u64,
    pub armed_bytes: u64,
    pub arm_failures: u64,
    pub tracked_bytes: u64,
    pub streamed_bytes: u64,
    pub unmaps: u64,
    pub errors: u64,
    /// Top "other" dirty 2 MiB blocks this interval (address, pages).
    pub top_other: Vec<(String, u64)>,
}

pub struct CohAudit {
    pub tx: Mutex<Sender<CohMsg>>,
    totals: Arc<Mutex<CohTotals>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

/// Guest window covered by the page table (lazily zeroed memory, only touched pages count).
const WINDOW: Range<u64> = 0x2_0000_0000..0x40_0000_0000;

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

struct State {
    driver: Option<FrameDriver>,
    mode: u8,
    shaders: Vec<Range<u64>>,
    pool: Option<Range<u64>>,
    streamed: Vec<Range<u64>>,
    perf: Option<Perf>,
}

impl State {
    fn set_mode(&mut self, m: u8, t: &mut CohTotals) {
        self.driver = None;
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
        let maps = direct_mappings();
        let tc = d.coherence();
        if let Some(p) = &self.pool {
            tc.declare(p.clone(), Class::A);
        }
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
            _ => maps.clone(),
        };
        if let Some(p) = &self.pool {
            ranges = ranges.iter().flat_map(|r| minus(r, p)).collect();
        }
        for r in ranges {
            tc.declare(r, Class::B);
        }
        // Arm now (the first begin_frame applies the declarations).
        match d.begin_frame() {
            Ok(r) => {
                t.armed_bytes += r.armed_bytes;
                t.arm_failures += r.arm_failures;
            }
            Err(_) => t.errors += 1,
        }
        self.driver = Some(d);
    }

    fn tick(&mut self, t: &mut CohTotals) {
        let Some(d) = self.driver.as_mut() else {
            self.streamed.clear();
            return;
        };
        let p0 = self.perf.as_ref().map(Perf::read).unwrap_or_default();
        let r = match d.begin_frame() {
            Ok(r) => r,
            Err(_) => {
                t.errors += 1;
                return;
            }
        };
        let p1 = self.perf.as_ref().map(Perf::read).unwrap_or_default();
        t.frames += 1;
        t.cpu_ns += r.cpu_ns;
        t.instructions += p1.since(&p0).instructions;
        t.syscalls += r.collect.syscalls;
        t.pages_scanned += r.collect.pages_scanned;
        t.dirty_pages += r.collect.dirty_pages;
        t.armed_bytes += r.armed_bytes;
        t.arm_failures += r.arm_failures;
        t.tracked_bytes = d.tracked_bytes().0;
        let table = psvi_title::observed::TABLE_RANGE;
        let mut other: std::collections::BTreeMap<u64, u64> = Default::default();
        for run in d.last_runs() {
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
        for (blk, n) in top.into_iter().take(4) {
            match t.top_other.iter_mut().find(|(k, _)| *k == format!("{blk:#x}")) {
                Some(e) => e.1 += n,
                None => t.top_other.push((format!("{blk:#x}"), n)),
            }
        }
        t.top_other.sort_by_key(|x| std::cmp::Reverse(x.1));
        t.top_other.truncate(8);
        self.streamed.clear();
    }
}

impl CohAudit {
    pub fn start(mode: u8) -> Option<Self> {
        let (tx, rx) = channel();
        let totals = Arc::new(Mutex::new(CohTotals::default()));
        let tt = totals.clone();
        let thread = std::thread::Builder::new()
            .name("psvi-coh".into())
            .spawn(move || run(rx, tt, mode))
            .ok()?;
        Some(Self {
            tx: Mutex::new(tx),
            totals,
            thread: Mutex::new(Some(thread)),
        })
    }

    pub fn send(&self, m: CohMsg) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(m);
        }
    }

    /// The interval's totals (and resets them).
    pub fn take(&self) -> CohTotals {
        self.totals
            .lock()
            .map(|mut t| {
                let mode = t.mode;
                let tracked = t.tracked_bytes;
                let out = std::mem::take(&mut *t);
                t.mode = mode;
                t.tracked_bytes = tracked;
                out
            })
            .unwrap_or_default()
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

fn run(rx: Receiver<CohMsg>, totals: Arc<Mutex<CohTotals>>, mode: u8) {
    let mut st = State {
        driver: None,
        mode: 0,
        shaders: Vec::new(),
        pool: None,
        streamed: Vec::new(),
        perf: Perf::new(),
    };
    let mut pending_mode = Some(mode);
    while let Ok(m) = rx.recv() {
        let Ok(mut t) = totals.lock() else { return };
        // The pool must be known before mode 2 arms anything: modes wait for it (or a tick).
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
            CohMsg::Tick => st.tick(&mut t),
            CohMsg::Mem(kind, a, n) => match kind {
                1 | 3 => {
                    t.unmaps += 1;
                    if let Some(d) = &st.driver {
                        d.coherence().forget(a..a.saturating_add(n));
                    }
                }
                2 => {
                    t.streamed_bytes += n;
                    st.streamed.push(a..a.saturating_add(n));
                }
                _ => {}
            },
            CohMsg::Stop => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A memfd named like the emulator's direct memory, mapped shared inside the window:
    /// mode 2 tracks it (minus the pool), writes show up as dirty pages per tick.
    #[test]
    #[allow(unsafe_code)]
    fn memfd_mapping_is_tracked_and_pool_excluded() {
        let base: u64 = 0x3f_0000_0000;
        let len: usize = 64 * 4096;
        // SAFETY: a fresh memfd mapped at an unused fixed address (NOREPLACE), unmapped below.
        let p = unsafe {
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
            p
        };
        if p as u64 != base {
            eprintln!("SKIP: cannot map the test range");
            return;
        }
        let a = CohAudit::start(2).unwrap();
        // Pool = pages 0..8 (excluded).
        a.send(CohMsg::Pool(base, 8 * 4096));
        a.send(CohMsg::Tick);
        std::thread::sleep(std::time::Duration::from_millis(50));
        let t0 = a.take();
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
        std::thread::sleep(std::time::Duration::from_millis(50));
        let t = a.take();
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
}
