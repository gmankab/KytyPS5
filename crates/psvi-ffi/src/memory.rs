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
}

impl LiveMemory {
    pub fn new(inner: VtTimeline, view_on: bool) -> Self {
        Self {
            inner,
            view_on: AtomicBool::new(view_on),
            recording: AtomicBool::new(false),
            recorder: Mutex::new(None),
            faults: Mutex::new(BTreeMap::new()),
            counts: MemCounts::default(),
        }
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
        }
        r
    }

    fn view_at(&self, seq: u64, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        self.counts.views.add(1);
        self.counts.view_bytes.add(len as u64);
        if self.view_on.load(Relaxed) && !self.recording.load(Relaxed) {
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
