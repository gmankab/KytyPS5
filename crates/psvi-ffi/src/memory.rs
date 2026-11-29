//! Guest memory as the pipeline sees it on the live path: the backend's own host adapter
//! ([`psvi_backend::ffi::VtTimeline`], the same one the replay server's calls go through) plus
//! three live-only switches:
//!
//! - **view** (on by default): zero-copy reads through the host's `view` callback (a borrowed
//!   page, as the replay server lends trace pages). Off: every read is a copy through `read`
//!   (the observer's first version; kept as a factor for the live/replay comparison).
//! - **failed reads** are counted per 4 KiB page (the failure path only).
//! - **recording**: while a [`crate::record::Recorder`] is attached, every read is served from
//!   a per-event page copy that the recorder also writes to the trace, so the replay sees
//!   exactly the bytes the live scan saw.

use crate::record::Recorder;
use psvi_backend::ffi::VtTimeline;
use psvi_host::{MemError, MemoryTimeline, PAGE_BYTES};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Single-writer counter (the scan thread): a load and a store, no locked add.
#[derive(Default)]
pub struct Count(AtomicU64);

impl Count {
    #[inline]
    pub fn add(&self, n: u64) {
        self.0.store(self.0.load(Relaxed).wrapping_add(n), Relaxed);
    }
    pub fn get(&self) -> u64 {
        self.0.load(Relaxed)
    }
}

/// Memory-call counters (for "calls per op" in the factor table).
#[derive(Default)]
pub struct MemCounts {
    pub views: Count,
    pub view_bytes: Count,
    pub reads: Count,
    pub read_bytes: Count,
}

pub struct LiveMemory {
    inner: VtTimeline,
    pub view_on: AtomicBool,
    recording: AtomicBool,
    recorder: Mutex<Option<Recorder>>,
    faults: Mutex<BTreeMap<u64, u64>>,
    pub counts: MemCounts,
    /// Bytes written back by the renderer where the host's memory is immutable (the offline
    /// replay's trace): disjoint `address -> bytes`, laid over every read. Live hosts take the
    /// writes themselves (their memory is the guest's) and never enable it.
    overlay: Mutex<BTreeMap<u64, Vec<u8>>>,
    overlay_on: AtomicBool,
    overlay_any: AtomicBool,
    /// Where CPU writes come from (live: the host's write detection; a trace replay: the
    /// trace's page versions): `(after, upto, out)` appends the guest byte ranges `[lo, hi)`
    /// the CPU wrote at events `after < seq <= upto`.
    write_source: Mutex<Option<Box<WriteSource>>>,
    /// Called with `[lo, hi)` before every read (a write source that protects pages on first
    /// sight, so writes after the read fault: Windows, [`crate::win_writes`]).
    read_hook: std::sync::OnceLock<Box<ReadHook>>,
}

/// See [`LiveMemory::set_write_source`].
pub type WriteSource = dyn Fn(u64, u64, &mut Vec<(u64, u64)>) + Send + Sync;

/// See [`LiveMemory::set_read_hook`].
pub type ReadHook = dyn Fn(u64, u64) + Send + Sync;

impl LiveMemory {
    pub fn new(inner: VtTimeline, view_on: bool) -> Self {
        Self {
            inner,
            view_on: AtomicBool::new(view_on),
            recording: AtomicBool::new(false),
            recorder: Mutex::new(None),
            faults: Mutex::new(BTreeMap::new()),
            counts: MemCounts::default(),
            overlay: Mutex::new(BTreeMap::new()),
            overlay_on: AtomicBool::new(false),
            overlay_any: AtomicBool::new(false),
            write_source: Mutex::new(None),
            read_hook: std::sync::OnceLock::new(),
        }
    }

    /// Installs the hook run before every read (once; later calls are ignored).
    pub fn set_read_hook(&self, f: Box<ReadHook>) {
        let _ = self.read_hook.set(f);
    }

    #[inline]
    fn before_read(&self, addr: u64, len: usize) {
        if let Some(h) = self.read_hook.get() {
            h(addr, addr.saturating_add(len as u64));
        }
    }

    /// Installs the source of CPU-write ranges ([`Self::cpu_writes`]).
    pub fn set_write_source(&self, f: Box<WriteSource>) {
        if let Ok(mut g) = self.write_source.lock() {
            *g = Some(f);
        }
    }

    pub fn has_write_source(&self) -> bool {
        self.write_source.lock().is_ok_and(|g| g.is_some())
    }

    /// Guest ranges the CPU wrote at events `after < seq <= upto`; false without a source.
    pub fn cpu_writes(&self, after: u64, upto: u64, out: &mut Vec<(u64, u64)>) -> bool {
        match self.write_source.lock() {
            Ok(g) => match g.as_ref() {
                Some(f) => {
                    f(after, upto, out);
                    true
                }
                None => false,
            },
            Err(_) => false,
        }
    }

    /// Drops overlay bytes inside `[lo, hi)` (the CPU wrote them later than the GPU).
    pub fn overlay_clear(&self, lo: u64, hi: u64) {
        if hi <= lo || !self.overlay_any.load(Relaxed) {
            return;
        }
        let Ok(mut ov) = self.overlay.lock() else { return };
        let hit: Vec<u64> = ov
            .range(..hi)
            .rev()
            .take_while(|(s, v)| **s + v.len() as u64 > lo)
            .map(|(s, _)| *s)
            .collect();
        for s in hit {
            let Some(v) = ov.remove(&s) else { continue };
            let e = s + v.len() as u64;
            if s < lo {
                ov.insert(s, v[..(lo - s) as usize].to_vec());
            }
            if e > hi {
                ov.insert(hi, v[(hi - s) as usize..].to_vec());
            }
        }
    }

    /// Write-backs go to the overlay (hosts whose memory cannot be written: trace replays).
    pub fn enable_overlay(&self) {
        self.overlay_on.store(true, Relaxed);
    }

    pub fn overlay_enabled(&self) -> bool {
        self.overlay_on.load(Relaxed)
    }

    /// Lays `data` over `[addr, addr + len)` for every later read (replaces older overlay bytes).
    pub fn overlay_write(&self, addr: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let Ok(mut ov) = self.overlay.lock() else { return };
        let end = addr.saturating_add(data.len() as u64);
        let hit: Vec<u64> = ov
            .range(..end)
            .rev()
            .take_while(|(s, v)| **s + v.len() as u64 > addr)
            .map(|(s, _)| *s)
            .collect();
        for s in hit {
            let Some(v) = ov.remove(&s) else { continue };
            let e = s + v.len() as u64;
            if s < addr {
                ov.insert(s, v[..(addr - s) as usize].to_vec());
            }
            if e > end {
                ov.insert(end, v[(end - s) as usize..].to_vec());
            }
        }
        ov.insert(addr, data.to_vec());
        self.overlay_any.store(true, Relaxed);
    }

    /// Copies the overlay bytes inside `[addr, addr + out.len())` into `out`; true if any.
    fn apply_overlay(&self, addr: u64, out: &mut [u8]) -> bool {
        if !self.overlay_any.load(Relaxed) {
            return false;
        }
        let Ok(ov) = self.overlay.lock() else { return false };
        let end = addr.saturating_add(out.len() as u64);
        let mut any = false;
        for (&s, v) in ov
            .range(..end)
            .rev()
            .take_while(|(s, v)| **s + v.len() as u64 > addr)
        {
            let (lo, hi) = (s.max(addr), (s + v.len() as u64).min(end));
            out[(lo - addr) as usize..(hi - addr) as usize]
                .copy_from_slice(&v[(lo - s) as usize..(hi - s) as usize]);
            any = true;
        }
        any
    }

    fn overlay_hits(&self, addr: u64, len: usize) -> bool {
        if !self.overlay_any.load(Relaxed) {
            return false;
        }
        let Ok(ov) = self.overlay.lock() else { return false };
        let end = addr.saturating_add(len as u64);
        ov.range(..end)
            .next_back()
            .is_some_and(|(s, v)| *s + v.len() as u64 > addr)
    }

    fn note_fault(&self, e: &MemError, addr: u64) {
        let a = match *e {
            MemError::Unmapped { addr }
            | MemError::NotRecorded { addr }
            | MemError::NotContiguous { addr } => addr,
            MemError::Corrupt(_) => addr,
        };
        if let Ok(mut f) = self.faults.lock()
            && (f.len() < 4096 || f.contains_key(&(a & !0xfff)))
        {
            *f.entry(a & !0xfff).or_default() += 1;
        }
    }

    /// Pages whose reads failed, most frequent first: (distinct pages, [(page, failed reads)]).
    pub fn fault_pages(&self, max: usize) -> (usize, Vec<(u64, u64)>) {
        let Ok(f) = self.faults.lock() else {
            return (0, Vec::new());
        };
        let mut v: Vec<(u64, u64)> = f.iter().map(|(p, n)| (*p, *n)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(max);
        (f.len(), v)
    }

    /// Attaches a recorder (reads are served from its copies from now on).
    pub fn attach(&self, r: Recorder) {
        if let Ok(mut g) = self.recorder.lock() {
            *g = Some(r);
            self.recording.store(true, Relaxed);
        }
    }

    /// Detaches the recorder.
    pub fn detach(&self) -> Option<Recorder> {
        self.recording.store(false, Relaxed);
        self.recorder.lock().ok().and_then(|mut g| g.take())
    }

    /// Runs `f` on the attached recorder.
    pub fn with_recorder<T>(&self, f: impl FnOnce(&mut Recorder) -> T) -> Option<T> {
        self.recorder.lock().ok()?.as_mut().map(f)
    }

    /// One whole page straight from the host (the recorder's source).
    pub fn host_page(&self, seq: u64, page: u64, out: &mut [u8]) -> Result<(), MemError> {
        self.inner.read_at(seq, page, out)
    }

    pub fn recording(&self) -> bool {
        self.recording.load(Relaxed)
    }
}

impl MemoryTimeline for LiveMemory {
    fn read_at(&self, seq: u64, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        self.counts.reads.add(1);
        self.counts.read_bytes.add(out.len() as u64);
        self.before_read(addr, out.len());
        let r = if self.recording.load(Relaxed) {
            match self.recorder.lock() {
                Ok(mut g) => match g.as_mut() {
                    Some(rec) => rec.read(self, seq, addr, out),
                    None => self.inner.read_at(seq, addr, out),
                },
                Err(_) => self.inner.read_at(seq, addr, out),
            }
        } else {
            self.inner.read_at(seq, addr, out)
        };
        if let Err(e) = &r {
            self.note_fault(e, addr);
        } else {
            self.apply_overlay(addr, out);
        }
        r
    }

    fn view_at(&self, seq: u64, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        self.counts.views.add(1);
        self.counts.view_bytes.add(len as u64);
        if self.view_on.load(Relaxed) && !self.recording.load(Relaxed) && !self.overlay_hits(addr, len)
        {
            self.before_read(addr, len);
            let r = self.inner.view_at(seq, addr, len);
            if let Err(e) = &r {
                self.note_fault(e, addr);
            }
            return r;
        }
        let mut v = vec![0u8; len];
        self.read_at(seq, addr, &mut v)?;
        Ok(Cow::Owned(v))
    }
}

/// Splits `[addr, addr + len)` into per-page pieces: (page, offset in page, offset in range, len).
pub fn page_pieces(addr: u64, len: usize) -> impl Iterator<Item = (u64, usize, usize, usize)> {
    let mut at = 0usize;
    std::iter::from_fn(move || {
        if at >= len {
            return None;
        }
        let a = addr.wrapping_add(at as u64);
        let page = a & !(PAGE_BYTES - 1);
        let off = (a - page) as usize;
        let n = (PAGE_BYTES as usize - off).min(len - at);
        let piece = (page, off, at, n);
        at += n;
        Some(piece)
    })
}

/// The legacy engine's memory (the observer's first version): every walker read is one copy
/// through the host's read callback, nothing borrowed. Kept as a factor for the live/replay
/// comparison (`engine = 1`).
/// (memory, event seq: a live host ignores it, a trace host needs it).
pub struct CopyEveryRead<'a>(pub &'a LiveMemory, pub u64);

#[cfg(target_endian = "big")]
compile_error!("psvi-ffi reads guest dwords as host-endian bytes: little-endian hosts only");

#[allow(unsafe_code)]
impl psvi_pm4::walk::CommandMemory for CopyEveryRead<'_> {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), psvi_pm4::walk::MemFault> {
        let len = out
            .len()
            .checked_mul(4)
            .ok_or(psvi_pm4::walk::MemFault { addr })?;
        // SAFETY: `out` is valid for `out.len() * 4` bytes; u32 has no invalid bit patterns, its
        // alignment is stricter than u8's, and the host is little-endian like the guest.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), len) };
        self.0
            .read_at(self.1, addr, bytes)
            .map_err(|_| psvi_pm4::walk::MemFault { addr })
    }
}
