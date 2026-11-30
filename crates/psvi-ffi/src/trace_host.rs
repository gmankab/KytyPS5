//! A PSVI trace as the host of a [`crate::Runtime`]: the offline twin of the emulator. The
//! callbacks behave like the replay server's (`psvi-replayd`'s `host_read` / `host_view`):
//! memory as of the event's seq, borrowed views into the trace mapping, misses recorded.
//! FFI edge: the callbacks are `extern "C"` and receive raw pointers.

#![allow(unsafe_code)]

use crate::memory::LiveMemory;
use psvi_host::abi::{self, HostVTable, mem_status};
use psvi_host::{IntakeEvent, MemError};
use psvi_trace::Trace;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::Mutex;

pub struct TraceHost {
    pub trace: Trace,
    misses: Mutex<BTreeSet<u64>>,
    /// Optional fallback for pages the trace did not record (offline live rendering: shader
    /// code and resources the scan never read): the source capture's memory at the event's call.
    capture: Option<psvi_capture::Capture>,
    /// Capture call index of each trace event (by seq).
    sources: Vec<u32>,
    pub capture_reads: std::sync::atomic::AtomicU64,
}

impl TraceHost {
    pub fn open(dir: &std::path::Path) -> Result<Self, String> {
        Ok(Self {
            trace: Trace::open(dir).map_err(|e| e.to_string())?,
            misses: Mutex::new(BTreeSet::new()),
            capture: None,
            sources: Vec::new(),
            capture_reads: Default::default(),
        })
    }

    /// Serves pages the trace lacks from the capture the trace was converted from.
    pub fn with_capture(mut self, dir: &std::path::Path) -> Result<Self, String> {
        let c = psvi_capture::Capture::open(dir).map_err(|e| e.to_string())?;
        self.sources = self.trace.events().map(|e| e.source).collect();
        self.capture = Some(c);
        Ok(self)
    }

    fn capture_read(&self, seq: u64, addr: u64, out: &mut [u8]) -> bool {
        let Some(c) = &self.capture else {
            return false;
        };
        let src = self
            .sources
            .get(seq as usize)
            .or(self.sources.last())
            .copied()
            .unwrap_or(0);
        // PSVI_FFI_REPLAY_CAPTURE_LIMIT=<call> (diagnostics): never read the capture past this
        // call (e.g. the first GPU write-back call of a frame: its records are GPU results, not
        // CPU memory at release).
        let src = match std::env::var("PSVI_FFI_REPLAY_CAPTURE_LIMIT").ok().and_then(|v| v.parse::<u32>().ok()) {
            Some(l) => src.min(l),
            None => src,
        };
        let ok = c.memory_at(src).read(addr, out).is_ok();
        if ok {
            self.capture_reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        ok
    }

    pub fn take_misses(&self) -> BTreeSet<u64> {
        std::mem::take(&mut *self.misses.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn miss(&self, addr: u64) {
        self.misses
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(addr & !(psvi_host::PAGE_BYTES - 1));
    }

    /// The host table over this trace.
    pub fn vtable(&self) -> HostVTable {
        HostVTable {
            size: std::mem::size_of::<HostVTable>() as u32,
            abi_version: abi::ABI_VERSION,
            ctx: (self as *const TraceHost).cast(),
            read: host_read,
            view: Some(host_view),
            log: None,
        }
    }

    /// The pipeline memory over this trace.
    ///
    /// # Safety
    /// `self` must stay alive (and not move) while the returned value or any runtime using it
    /// lives.
    pub unsafe fn memory(&self, view: bool) -> LiveMemory {
        // SAFETY: the caller keeps `self` (the vtable's ctx and the trace mapping its views
        // point into) alive and in place for the lifetime of the memory.
        let m = LiveMemory::new(
            unsafe { psvi_backend::ffi::VtTimeline::new(self.vtable()) },
            view,
        );
        // The trace's memory is immutable: the renderer's write-backs (deferred resolve) are
        // laid over it instead.
        m.enable_overlay();
        // CPU writes are the trace's page versions: the bytes each delta changed.
        let sched = std::sync::Arc::new(self.write_schedule());
        m.set_write_source(Box::new(move |after, upto, out| {
            let i = sched.partition_point(|w| w.0 <= after);
            for &(seq, a, n) in &sched[i..] {
                if seq > upto {
                    break;
                }
                let b = a + u64::from(n);
                match out.last_mut() {
                    Some(l) if l.1 >= a && l.0 <= a => l.1 = l.1.max(b),
                    _ => out.push((a, b)),
                }
            }
        }));
        // The schedule is every write there is (pages the trace lacks are served from a capture
        // that never changes): no copy needs a content watch.
        m.set_write_cover(Box::new(|_, _| true));
        m
    }

    /// Every page version of the trace as the byte runs it changed: (seq, address, bytes),
    /// sorted by seq (runs closer than 64 bytes merged).
    pub fn write_schedule(&self) -> Vec<(u64, u64, u32)> {
        let t = &self.trace;
        let mut out = Vec::new();
        for i in 0..t.num_deltas() {
            let Some(d) = t.delta_entry(i) else { continue };
            let (Ok(prev), Ok(cur)) = (
                t.memory_at(d.seq.saturating_sub(1)).page(d.page),
                t.memory_at(d.seq).page(d.page),
            ) else {
                continue;
            };
            let mut j = 0usize;
            while j < cur.len() {
                if prev.get(j) == Some(&cur[j]) {
                    j += 1;
                    continue;
                }
                let (s0, mut last) = (j, j);
                while j < cur.len() && j - last < 64 {
                    if prev.get(j) != Some(&cur[j]) {
                        last = j;
                    }
                    j += 1;
                }
                out.push((d.seq, d.page + s0 as u64, (last + 1 - s0) as u32));
                j = last + 1;
            }
        }
        out.sort_unstable();
        out
    }

    /// The trace's intake events in order, as the replay server feeds them.
    pub fn events(&self) -> Vec<IntakeEvent> {
        self.trace
            .events()
            .map(|e| IntakeEvent {
                seq: e.seq,
                kind: e.kind,
                queue: e.queue,
                flags: e.flags,
                frame: e.frame,
                origin: e.source,
                addr: e.addr,
                dwords: e.dwords,
                aux: e.aux,
            })
            .collect()
    }
}

/// # Safety
/// Called by the backend with `ctx` = a live `TraceHost` and valid buffers (ABI).
unsafe extern "C" fn host_read(
    ctx: *const c_void,
    seq: u64,
    addr: u64,
    out: *mut u8,
    len: usize,
    fault: *mut u64,
) -> i32 {
    let r = std::panic::catch_unwind(|| {
        // SAFETY: `ctx` is the TraceHost that outlives the runtime (see `memory`).
        let host = unsafe { &*ctx.cast::<TraceHost>() };
        if out.is_null() && len != 0 {
            return (mem_status::CORRUPT, addr);
        }
        let buf: &mut [u8] = if len == 0 {
            &mut []
        } else {
            // SAFETY: ABI: `out` has `len` writable bytes.
            unsafe { std::slice::from_raw_parts_mut(out, len) }
        };
        match host.trace.memory_at(seq).read(addr, buf) {
            Ok(()) => (mem_status::OK, 0),
            Err(_) if host.capture_read(seq, addr, buf) => (mem_status::OK, 0),
            Err(e) => {
                host.miss(e.addr);
                abi::mem_error_code(&MemError::NotRecorded { addr: e.addr })
            }
        }
    });
    let (c, a) = r.unwrap_or((mem_status::CORRUPT, addr));
    if c != mem_status::OK && !fault.is_null() {
        // SAFETY: ABI: `fault` is null or valid.
        unsafe { *fault = a };
    }
    c
}

/// # Safety
/// As [`host_read`]; `out` is a valid slot.
unsafe extern "C" fn host_view(
    ctx: *const c_void,
    seq: u64,
    addr: u64,
    len: usize,
    out: *mut *const u8,
    fault: *mut u64,
) -> i32 {
    let r = std::panic::catch_unwind(|| {
        // SAFETY: as in host_read.
        let host = unsafe { &*ctx.cast::<TraceHost>() };
        match host.trace.memory_at(seq).view(addr, len) {
            // Borrowed slices point into the trace mapping, which outlives the runtime.
            Ok(std::borrow::Cow::Borrowed(s)) => (mem_status::OK, s.as_ptr(), 0),
            Ok(std::borrow::Cow::Owned(_)) => (mem_status::NOT_CONTIGUOUS, std::ptr::null(), 0),
            // Let the reader copy (the capture fallback serves reads only).
            Err(_) if host.capture.is_some() => (mem_status::NOT_CONTIGUOUS, std::ptr::null(), 0),
            Err(e) => {
                host.miss(e.addr);
                let (c, a) = abi::mem_error_code(&MemError::NotRecorded { addr: e.addr });
                (c, std::ptr::null(), a)
            }
        }
    });
    let (c, p, a) = r.unwrap_or((mem_status::CORRUPT, std::ptr::null(), addr));
    if !out.is_null() {
        // SAFETY: ABI: `out` is a valid slot.
        unsafe { *out = p };
    }
    if c != mem_status::OK && !fault.is_null() {
        // SAFETY: ABI.
        unsafe { *fault = a };
    }
    c
}

/// Collects log lines (for offline tools that parse the runtime's output).
#[derive(Default)]
pub struct LineSink {
    pub lines: Mutex<Vec<String>>,
    /// Also print each line to stderr.
    pub echo: bool,
}

impl LineSink {
    /// The runtime's log over this sink.
    ///
    /// # Safety
    /// `self` must stay alive (and not move) while the returned log or any runtime using it
    /// lives.
    pub unsafe fn log(&self) -> crate::host::HostLog {
        crate::host::HostLog::new(Some(sink_log), (self as *const LineSink).cast())
    }

    pub fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.lines.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

/// # Safety
/// `ctx` is a live `LineSink`; `msg` valid for `len` bytes.
unsafe extern "C" fn sink_log(ctx: *const c_void, msg: *const u8, len: usize) {
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: caller contract (see `LineSink::log`).
        let sink = unsafe { &*ctx.cast::<LineSink>() };
        // SAFETY: caller contract.
        let b = unsafe { std::slice::from_raw_parts(msg, len) };
        let s = String::from_utf8_lossy(b).into_owned();
        if sink.echo {
            eprintln!("{s}");
        }
        sink.lines.lock().unwrap_or_else(|e| e.into_inner()).push(s);
    });
}
