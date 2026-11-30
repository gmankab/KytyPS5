//! Class E (GPU-written, CPU-read): the minimal model.
//!
//! A range marked GPU-owned is made inaccessible (`PROT_NONE` / `PAGE_NOACCESS`). The first CPU
//! access faults; the hook calls the host's blocking *fetch* callback (copy the GPU's bytes into
//! guest memory through the fault-free backing alias), makes the range accessible again and lets
//! the access retry. Concurrent faulting threads wait until the fetch finished. Fetched ranges
//! are handed to the frame driver ([`GpuOwned::take_fetched`]), which moves them to class B
//! tracking (the CPU may write them afterwards).
//!
//! The callback runs **in fault context on the faulting thread** (a SIGSEGV handler on unix, a
//! vectored exception handler on Windows): it must be async-signal-safe in practice (post the
//! request to a worker thread and wait on a futex/semaphore/event; no allocation, no locks a
//! game thread may hold). A vectored handler is ordinary user code on the faulting thread, so
//! Windows is not stricter than unix here, but the same deadlock rule applies: the faulting
//! thread may hold the heap lock, the loader lock or any emulator lock. The bytes are written
//! through the alias because the guest view must stay inaccessible until they are complete,
//! otherwise another thread could read stale bytes without faulting.
//!
//! One code path for both OS families; the OS calls are [`crate::os::protect`] and
//! [`crate::os::yield_cpu`]. On Windows the guest view must be mapped read/write (a section view
//! mapped `PAGE_READWRITE`): `VirtualProtect` cannot raise a view above its maximum protection.
//! A range spanning several separately mapped views is split at view boundaries.
//!
//! Cost: one fault + two protection changes + the fetch (GPU wait and copy) per fetched range;
//! the known CPU readers (timer queries, a debug ring, one fog readback) make this a few events
//! per frame at most. Measured by the `fetch_on_read` test (see the crate report).

// OS interface module: unsafe allowed for the protection changes and the fetch call in the fault hook; each block states its contract.
#![allow(unsafe_code)]

use crate::os;
use crate::signal::{FaultAction, FaultHook};
use crate::{Error, PAGE, Result};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Range slots (the known readers need a handful).
pub const CAPACITY: usize = 256;

const FREE: u32 = 0;
const OWNED: u32 = 1;
const FETCHING: u32 = 2;
const FETCHED: u32 = 3;

/// Host callback: fill `range` (guest addresses) by writing to `alias_start ..` (the same bytes
/// through the fault-free alias). Blocking; called in fault context (see the module documentation).
pub type FetchFn = dyn Fn(Range<u64>, u64) + Send + Sync;

struct Slot {
    start: AtomicU64,
    end: AtomicU64,
    state: AtomicU32,
}

pub struct GpuOwnedTable {
    slots: Box<[Slot]>,
    alias_offset: i64,
    fetch: Box<FetchFn>,
    fetches: AtomicU64,
    faults: AtomicU64,
}

impl FaultHook for GpuOwnedTable {
    fn on_fault(&self, addr: u64, _write: bool) -> FaultAction {
        for s in self.slots.iter() {
            let st = s.state.load(Ordering::Acquire);
            if st == FREE {
                continue;
            }
            let (a, b) = (
                s.start.load(Ordering::Acquire),
                s.end.load(Ordering::Acquire),
            );
            if addr < a || addr >= b {
                continue;
            }
            self.faults.fetch_add(1, Ordering::Relaxed);
            match st {
                OWNED => {
                    if s.state
                        .compare_exchange(OWNED, FETCHING, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        (self.fetch)(a..b, a.wrapping_add_signed(self.alias_offset));
                        // SAFETY: the range was marked by the owner of the memory; restoring
                        // read/write access. Plain system calls, fault-context safe. Should
                        // it fail the retried access faults again into the FETCHED arm and
                        // the process sees the fault loop, as with a failing mprotect before.
                        let _ = unsafe { os::protect(a..b, true) };
                        self.fetches.fetch_add(1, Ordering::Relaxed);
                        s.state.store(FETCHED, Ordering::Release);
                        return FaultAction::Handled;
                    }
                    return self.wait(s);
                }
                FETCHING => return self.wait(s),
                // Raced with the fetch's protection change: just retry the access.
                _ => return FaultAction::Handled,
            }
        }
        FaultAction::NotMine
    }
}

impl GpuOwnedTable {
    fn wait(&self, s: &Slot) -> FaultAction {
        while s.state.load(Ordering::Acquire) == FETCHING {
            os::yield_cpu();
        }
        FaultAction::Handled
    }
}

/// Owner side of the class E table.
pub struct GpuOwned {
    table: Arc<GpuOwnedTable>,
}

impl GpuOwned {
    /// `alias_offset`: alias address minus guest address of the backing alias.
    pub fn new(alias_offset: i64, fetch: Box<FetchFn>) -> Self {
        let slots = (0..CAPACITY)
            .map(|_| Slot {
                start: AtomicU64::new(0),
                end: AtomicU64::new(0),
                state: AtomicU32::new(FREE),
            })
            .collect();
        Self {
            table: Arc::new(GpuOwnedTable {
                slots,
                alias_offset,
                fetch,
                fetches: AtomicU64::new(0),
                faults: AtomicU64::new(0),
            }),
        }
    }

    /// The fault hook to install in the process handler.
    pub fn hook(&self) -> Arc<GpuOwnedTable> {
        Arc::clone(&self.table)
    }

    /// Marks `range` GPU-owned: CPU access faults and fetches it.
    ///
    /// # Safety
    /// `range` must be page-aligned guest memory owned by the caller, with the hook installed;
    /// no code may hold a lock that the fetch callback needs while touching it.
    pub unsafe fn mark(&self, range: Range<u64>) -> Result<()> {
        if range.start % PAGE != 0 || range.end % PAGE != 0 || range.is_empty() {
            return Err(Error::Invalid(format!(
                "unaligned GPU-owned range {range:#x?}"
            )));
        }
        let s = self
            .table
            .slots
            .iter()
            .find(|s| s.state.load(Ordering::Acquire) == FREE)
            .ok_or(Error::Capacity("GPU-owned slots"))?;
        s.start.store(range.start, Ordering::Release);
        s.end.store(range.end, Ordering::Release);
        s.state.store(OWNED, Ordering::Release);
        // SAFETY: caller contract; the slot is published before the protection change, so any
        // fault finds it.
        if let Err(e) = unsafe { os::protect(range.clone(), false) } {
            // Pieces already protected (Windows, several views) are given back first.
            // SAFETY: same memory, restoring read/write.
            let _ = unsafe { os::protect(range, true) };
            s.state.store(FREE, Ordering::Release);
            return Err(Error::Os("protect(no access)", e));
        }
        Ok(())
    }

    /// Gives `range` back to the CPU without fetching (e.g. the CPU overwrites it whole).
    pub fn release(&self, range: Range<u64>) -> Result<()> {
        for s in self.table.slots.iter() {
            if s.state.load(Ordering::Acquire) == OWNED
                && s.start.load(Ordering::Acquire) == range.start
                && s.end.load(Ordering::Acquire) == range.end
                && s.state
                    .compare_exchange(OWNED, FETCHING, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                // SAFETY: restoring access to memory the caller marked.
                let r = unsafe { os::protect(range, true) };
                s.state.store(FREE, Ordering::Release);
                return r.map_err(|e| Error::Os("protect(read/write)", e));
            }
        }
        Err(Error::Invalid(format!("{range:#x?} is not GPU-owned")))
    }

    /// Ranges fetched since the last call (now CPU-accessible); their slots become free.
    pub fn take_fetched(&self, out: &mut Vec<Range<u64>>) {
        for s in self.table.slots.iter() {
            if s.state.load(Ordering::Acquire) == FETCHED {
                out.push(s.start.load(Ordering::Acquire)..s.end.load(Ordering::Acquire));
                s.state.store(FREE, Ordering::Release);
            }
        }
    }

    /// (faults, fetches) so far.
    pub fn counters(&self) -> (u64, u64) {
        (
            self.table.faults.load(Ordering::Relaxed),
            self.table.fetches.load(Ordering::Relaxed),
        )
    }
}
