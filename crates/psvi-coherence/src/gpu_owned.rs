//! Class E (GPU-written, CPU-read): the minimal model.
//!
//! A range marked GPU-owned is made inaccessible (`PROT_NONE`). The first CPU access faults; the
//! hook calls the host's blocking *fetch* callback (copy the GPU's bytes into guest memory
//! through the fault-free backing alias), makes the range accessible again and lets the access
//! retry. Concurrent faulting threads wait until the fetch finished. Fetched ranges are handed to
//! the frame driver ([`GpuOwned::take_fetched`]), which moves them to class B tracking (the CPU
//! may write them afterwards).
//!
//! The callback runs **in signal context on the faulting thread**: it must be async-signal-safe
//! in practice (post the request to a worker thread and wait on a futex/semaphore; no
//! allocation, no locks a game thread may hold). The bytes are written through the alias
//! because the guest view must stay inaccessible until they are complete, otherwise another
//! thread could read stale bytes without faulting.
//!
//! Cost: one signal + two `mprotect` + the fetch (GPU wait and copy) per fetched range; the known
//! CPU readers (timer queries, a debug ring, one fog readback) make this a few events per frame
//! at most. Measured by the `fetch_on_read` test (see the crate report).

// OS interface module: unsafe allowed for mprotect(PROT_NONE / RW) and the fetch call in the fault hook; each block states its contract.
#![allow(unsafe_code)]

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
/// through the fault-free alias). Blocking; called in signal context.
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
                        // read/write access. async-signal-safe system call.
                        unsafe {
                            libc::mprotect(
                                a as *mut libc::c_void,
                                (b - a) as usize,
                                libc::PROT_READ | libc::PROT_WRITE,
                            )
                        };
                        self.fetches.fetch_add(1, Ordering::Relaxed);
                        s.state.store(FETCHED, Ordering::Release);
                        return FaultAction::Handled;
                    }
                    return self.wait(s);
                }
                FETCHING => return self.wait(s),
                // Raced with the fetch's mprotect: just retry the access.
                _ => return FaultAction::Handled,
            }
        }
        FaultAction::NotMine
    }
}

impl GpuOwnedTable {
    fn wait(&self, s: &Slot) -> FaultAction {
        while s.state.load(Ordering::Acquire) == FETCHING {
            // SAFETY: sched_yield is async-signal-safe.
            unsafe { libc::sched_yield() };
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
        let rc = unsafe {
            libc::mprotect(
                range.start as *mut libc::c_void,
                (range.end - range.start) as usize,
                libc::PROT_NONE,
            )
        };
        if rc != 0 {
            s.state.store(FREE, Ordering::Release);
            return Err(Error::Os(
                "mprotect(PROT_NONE)",
                std::io::Error::last_os_error(),
            ));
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
                unsafe {
                    libc::mprotect(
                        range.start as *mut libc::c_void,
                        (range.end - range.start) as usize,
                        libc::PROT_READ | libc::PROT_WRITE,
                    )
                };
                s.state.store(FREE, Ordering::Release);
                return Ok(());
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
