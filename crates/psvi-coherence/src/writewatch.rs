//! Windows: `MEM_WRITE_WATCH` + `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` (sketch, compile-checked
//! with `--target x86_64-pc-windows-gnu`, not run).
//!
//! The kernel keeps a written bit per page of memory allocated with
//! `VirtualAlloc(MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH)`; `GetWriteWatch` with the reset
//! flag returns the written pages and clears them in one call (atomic per call, like
//! `PAGEMAP_SCAN` with `PM_SCAN_WP_MATCHING`); no exception reaches the writing thread.
//!
//! Limits to resolve before relying on it: write-watch exists only for private memory
//! allocated with that flag; the old emulator maps guest memory as section views into
//! placeholders (`VirtualAlloc2` + `MapViewOfFile3`), which cannot carry `MEM_WRITE_WATCH`.
//! So on Windows either class B guest ranges become private write-watched allocations (losing
//! the aliasing the section provides), or the protection mechanism (vectored exception
//! handler) stays. Open; measured only once a Windows host exists.

// OS interface module: unsafe allowed for Windows VirtualAlloc / GetWriteWatch; each block states its contract.
#![allow(unsafe_code)]

use crate::tracker::{CollectStats, TrackerKind, WriteTracker};
use crate::{Error, PAGE, Result, ranges::RangeSet};
use std::ffi::c_void;
use std::ops::Range;

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_WRITE_WATCH: u32 = 0x0020_0000;
const PAGE_READWRITE: u32 = 0x04;
const WRITE_WATCH_FLAG_RESET: u32 = 1;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut c_void, size: usize, ty: u32, protect: u32) -> *mut c_void;
    fn GetWriteWatch(
        flags: u32,
        base: *mut c_void,
        size: usize,
        addrs: *mut *mut c_void,
        count: *mut usize,
        granularity: *mut u32,
    ) -> u32;
    fn ResetWriteWatch(base: *mut c_void, size: usize) -> u32;
}

/// Allocates `len` bytes of write-watched private memory (at `addr` if nonzero).
pub fn alloc_watched(addr: u64, len: usize) -> Result<u64> {
    // SAFETY: plain allocation call.
    let p = unsafe {
        VirtualAlloc(
            addr as *mut c_void,
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    };
    if p.is_null() {
        return Err(Error::Os(
            "VirtualAlloc(MEM_WRITE_WATCH)",
            std::io::Error::last_os_error(),
        ));
    }
    Ok(p as u64)
}

pub struct WriteWatchTracker {
    set: RangeSet,
    buf: Vec<*mut c_void>,
}

// SAFETY: the raw pointers in `buf` are scratch output addresses, never dereferenced.
unsafe impl Send for WriteWatchTracker {}

impl WriteWatchTracker {
    pub fn new() -> Self {
        Self {
            set: RangeSet::new(),
            buf: vec![std::ptr::null_mut(); 65536],
        }
    }
}

impl Default for WriteWatchTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl WriteTracker for WriteWatchTracker {
    fn kind(&self) -> TrackerKind {
        TrackerKind::WriteWatch
    }

    /// The range must lie in memory from [`alloc_watched`].
    unsafe fn register(&mut self, range: Range<u64>) -> Result<()> {
        for part in self.set.insert(range) {
            // SAFETY: range inside a write-watched allocation (caller contract).
            unsafe { ResetWriteWatch(part.start as *mut c_void, (part.end - part.start) as usize) };
        }
        Ok(())
    }

    fn unregister(&mut self, range: Range<u64>) -> Result<()> {
        self.set.remove(range);
        Ok(())
    }

    fn collect(&mut self, out: &mut Vec<Range<u64>>) -> Result<CollectStats> {
        let mut st = CollectStats::default();
        for r in self.set.ranges().to_vec() {
            st.pages_scanned += (r.end - r.start) / PAGE;
            loop {
                let mut count = self.buf.len();
                let mut gran = 0u32;
                // SAFETY: output buffer of `count` entries; range inside a watched allocation.
                let rc = unsafe {
                    GetWriteWatch(
                        WRITE_WATCH_FLAG_RESET,
                        r.start as *mut c_void,
                        (r.end - r.start) as usize,
                        self.buf.as_mut_ptr(),
                        &mut count,
                        &mut gran,
                    )
                };
                st.syscalls += 1;
                if rc != 0 {
                    return Err(Error::Os("GetWriteWatch", std::io::Error::last_os_error()));
                }
                for a in &self.buf[..count] {
                    let a = *a as u64;
                    st.dirty_pages += 1;
                    crate::ranges::push_page_run(out, a..a + u64::from(gran.max(PAGE as u32)));
                }
                if count < self.buf.len() {
                    break;
                }
            }
        }
        Ok(st)
    }

    fn registered_bytes(&self) -> u64 {
        self.set.len_bytes()
    }
}
