//! The write-detection interface every candidate mechanism implements.

// OS interface module: unsafe allowed for declares the unsafe register contract (callers vouch for ownership of the range); each block states its contract.
#![allow(unsafe_code)]

use crate::Result;
use std::ops::Range;

/// Which mechanism a tracker uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrackerKind {
    /// `mprotect` read-only + SIGSEGV handler that marks the page and unprotects it.
    Mprotect,
    /// userfaultfd write-protect in asynchronous mode + `PAGEMAP_SCAN` (Linux >= 6.7).
    UffdAsync,
    /// Soft-dirty PTE bits (`/proc/self/clear_refs` is process-wide).
    SoftDirty,
    /// No tracking: per-page content hash compared at collect time.
    Hash,
    /// Windows `MEM_WRITE_WATCH` + `GetWriteWatch`.
    WriteWatch,
    /// Windows `VirtualProtect` read-only + the host's vectored exception handler.
    VirtualProtect,
}

impl TrackerKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Mprotect => "mprotect",
            Self::UffdAsync => "uffd-async",
            Self::SoftDirty => "soft-dirty",
            Self::Hash => "hash",
            Self::WriteWatch => "write-watch",
            Self::VirtualProtect => "virtual-protect",
        }
    }
}

/// Cost of one [`WriteTracker::collect`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CollectStats {
    /// Registered pages examined.
    pub pages_scanned: u64,
    /// Pages reported written.
    pub dirty_pages: u64,
    /// System calls issued (scans, protection changes, file reads).
    pub syscalls: u64,
}

impl std::ops::AddAssign for CollectStats {
    fn add_assign(&mut self, o: Self) {
        self.pages_scanned += o.pages_scanned;
        self.dirty_pages += o.dirty_pages;
        self.syscalls += o.syscalls;
    }
}

/// "Which pages of my registered ranges were written since I last asked."
///
/// All methods are called from one owner thread (the frame driver); the writing threads never
/// call into the tracker. Ranges are page-aligned (callers round with
/// [`crate::ranges::page_align`]).
///
/// Ordering contract of [`WriteTracker::collect`]: every write that completes before `collect`
/// starts is reported by this call or was reported earlier; a write that races with `collect`
/// is reported by this call or the next one. Content read after `collect` returns therefore
/// never misses a write that is not reported later. (Soft-dirty cannot keep this contract; see
/// [`crate::softdirty`].)
pub trait WriteTracker: Send {
    fn kind(&self) -> TrackerKind;

    /// Starts tracking `range`; all its pages count as clean from now on.
    ///
    /// # Safety
    /// `range` must be mapped, owned by the caller (guest memory), and nobody else may change its
    /// protection or userfaultfd registration while it is registered. Mechanisms that change page
    /// protection make writes fault, so a fault hook for the range must be installed first
    /// ([`crate::signal`]).
    unsafe fn register(&mut self, range: Range<u64>) -> Result<()>;

    /// Stops tracking `range` and restores normal access.
    fn unregister(&mut self, range: Range<u64>) -> Result<()>;

    /// Appends the page runs written since the previous call (merged, ascending) to `out` and
    /// re-arms them.
    fn collect(&mut self, out: &mut Vec<Range<u64>>) -> Result<CollectStats>;

    /// Bytes currently registered.
    fn registered_bytes(&self) -> u64;

    /// Write faults delivered to writing threads as signals (only the protection mechanism).
    fn signal_faults(&self) -> u64 {
        0
    }
}
