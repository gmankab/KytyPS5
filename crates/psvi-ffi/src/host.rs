//! The host traits of `psvi-host` on top of the emulator's callbacks. FFI edge: the only place
//! besides `ffi` and `cputime` that calls foreign code.
//!
//! Guest memory in KytyPS5 is identity-mapped (a guest address is a host pointer), but pages may
//! be write- or read-protected by the GPU page tracker, and a fault there needs the GPU thread
//! (the AGCNATIVE hang, E1 §4.3). PSVI therefore never dereferences guest addresses: every read
//! goes through the host's [`ReadFn`], which KytyPS5 implements with the fault-free backing
//! alias. Reads happen only on PSVI's scan thread and never under a lock the emulator shares.

#![allow(unsafe_code)]

use crate::abi::{LogFn, ReadFn};
use psvi_host::{GuestMemory, MemError, MemoryTimeline};
use psvi_pm4::walk::{CommandMemory, MemFault};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;

#[cfg(target_endian = "big")]
compile_error!("psvi-ffi reads guest dwords as host-endian bytes: little-endian hosts only");

/// Guest memory through the host's read callback. Failed reads are recorded per 4 KiB page
/// (the failure path only; the scan thread is the only reader).
pub struct HostMemory {
    read: ReadFn,
    ctx: *const c_void,
    faults: Mutex<BTreeMap<u64, u64>>,
}

// SAFETY: the interface contract (include/psvi_ffi.h) requires `read` to be callable from any
// thread with this `ctx` until `psvi_ffi_destroy` returns, and the callback is fault-free and
// does not mutate guest memory.
unsafe impl Send for HostMemory {}
// SAFETY: as above; `HostMemory` has no interior state.
unsafe impl Sync for HostMemory {}

impl HostMemory {
    pub fn new(read: ReadFn, ctx: *const c_void) -> Self {
        Self {
            read,
            ctx,
            faults: Mutex::new(BTreeMap::new()),
        }
    }

    fn note_fault(&self, addr: u64) {
        if let Ok(mut f) = self.faults.lock()
            && (f.len() < 4096 || f.contains_key(&(addr & !0xfff)))
        {
            *f.entry(addr & !0xfff).or_default() += 1;
        }
    }

    /// Pages whose reads failed, most frequent first: (page, failed reads).
    pub fn fault_pages(&self, max: usize) -> (usize, Vec<(u64, u64)>) {
        let Ok(f) = self.faults.lock() else {
            return (0, Vec::new());
        };
        let mut v: Vec<(u64, u64)> = f.iter().map(|(p, n)| (*p, *n)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(max);
        (f.len(), v)
    }

    /// Fills `len` bytes at `out` from guest `addr`.
    ///
    /// # Safety
    /// `out` must be valid for `len` bytes of writes.
    unsafe fn read_raw(&self, addr: u64, out: *mut u8, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        if addr.checked_add(len as u64).is_none() {
            return false;
        }
        // SAFETY: caller guarantees `out`/`len`; the host contract guarantees the callback
        // writes at most `len` bytes and never faults.
        let ok = unsafe { (self.read)(self.ctx, addr, out, len) == 0 };
        if !ok {
            self.note_fault(addr);
        }
        ok
    }
}

impl GuestMemory for HostMemory {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        // SAFETY: `out` is a valid mutable byte slice.
        if unsafe { self.read_raw(addr, out.as_mut_ptr(), out.len()) } {
            Ok(())
        } else {
            Err(MemError::Unmapped { addr })
        }
    }
}

/// A live host has only "now": `seq` is ignored.
impl MemoryTimeline for HostMemory {
    fn read_at(&self, _seq: u64, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        GuestMemory::read(self, addr, out)
    }
}

/// The scan's memory interface, without the intermediate byte buffer of `psvi_host::PmMemory`.
impl CommandMemory for HostMemory {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), MemFault> {
        let len = out.len().checked_mul(4).ok_or(MemFault { addr })?;
        // SAFETY: `out` is valid for `out.len() * 4` bytes; u32 has no invalid bit patterns and
        // the host is little-endian (compile-time check above), like the guest.
        if unsafe { self.read_raw(addr, out.as_mut_ptr().cast::<u8>(), len) } {
            Ok(())
        } else {
            Err(MemFault { addr })
        }
    }
}

/// The host's log sink (stderr when the host gave none).
#[derive(Clone, Copy)]
pub struct HostLog {
    log: Option<LogFn>,
    ctx: *const c_void,
}

// SAFETY: the interface contract requires `log` to be callable from any thread until destroy.
unsafe impl Send for HostLog {}
// SAFETY: as above.
unsafe impl Sync for HostLog {}

impl HostLog {
    pub fn new(log: Option<LogFn>, ctx: *const c_void) -> Self {
        Self { log, ctx }
    }

    pub fn line(&self, s: &str) {
        match self.log {
            // SAFETY: `s` is valid UTF-8 for `s.len()` bytes; the host copies it.
            Some(f) => unsafe { f(self.ctx, s.as_ptr(), s.len()) },
            None => eprintln!("{s}"),
        }
    }
}
