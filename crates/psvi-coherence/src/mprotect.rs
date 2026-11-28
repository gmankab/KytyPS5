//! Baseline mechanism (what the old emulator does): registered pages are made read-only; the
//! first write faults, the SIGSEGV hook marks the page dirty and makes it writable again;
//! [`MprotectTracker::collect`] reports the marked pages and makes them read-only again.
//!
//! Cost model: one signal on the writing thread per first write per page per frame, plus two
//! `mprotect` calls (fault + re-arm) per dirty page run, each taking the process `mmap_lock` for
//! writing and splitting/merging VMAs; protection at page granularity fragments the mapping
//! into up to one VMA per page.
//!
//! Race-freedom: the hook makes the page writable *before* setting its dirty bit, and collect
//! takes the bit *before* re-protecting. So whenever a page is writable, its bit is set or will
//! be set by the hook that unprotected it; no write is missed (a racing re-arm costs one extra
//! fault and at most one spurious report).

// OS interface module: unsafe allowed for mprotect on registered guest pages (owner thread and fault hook); each block states its contract.
#![allow(unsafe_code)]

use crate::signal::{FaultAction, FaultHook};
use crate::tracker::{CollectStats, TrackerKind, WriteTracker};
use crate::util::zeroed_u64;
use crate::{Error, PAGE, Result, ranges::RangeSet};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Per-page bits for a fixed address window, shared with the fault hook.
pub struct FaultTable {
    base: u64,
    pages: u64,
    registered: Box<[AtomicU64]>,
    dirty: Box<[AtomicU64]>,
    faults: AtomicU64,
}

impl FaultTable {
    fn new(window: Range<u64>) -> Self {
        let base = window.start & !(PAGE - 1);
        let pages = (window.end.saturating_sub(base)).div_ceil(PAGE);
        let words = pages.div_ceil(64) as usize;
        Self {
            base,
            pages,
            registered: zeroed_u64(words),
            dirty: zeroed_u64(words),
            faults: AtomicU64::new(0),
        }
    }

    #[inline]
    fn page(&self, addr: u64) -> Option<u64> {
        let p = addr.checked_sub(self.base)? / PAGE;
        (p < self.pages).then_some(p)
    }

    fn set_bits(t: &[AtomicU64], first: u64, last: u64, on: bool) {
        for p in first..last {
            let (w, b) = ((p / 64) as usize, 1u64 << (p % 64));
            if on {
                t[w].fetch_or(b, Ordering::Release);
            } else {
                t[w].fetch_and(!b, Ordering::Release);
            }
        }
    }
}

impl FaultHook for FaultTable {
    fn on_fault(&self, addr: u64, write: bool) -> FaultAction {
        let Some(p) = self.page(addr) else {
            return FaultAction::NotMine;
        };
        let (w, b) = ((p / 64) as usize, 1u64 << (p % 64));
        if self.registered[w].load(Ordering::Acquire) & b == 0 || !write {
            return FaultAction::NotMine;
        }
        let page = self.base + p * PAGE;
        // Unprotect first, then mark (see module docs).
        // SAFETY: the page is registered guest memory; making it writable restores its normal
        // protection. mprotect is async-signal-safe.
        let r = unsafe {
            libc::mprotect(
                page as *mut libc::c_void,
                PAGE as usize,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        if r != 0 {
            return FaultAction::NotMine;
        }
        self.dirty[w].fetch_or(b, Ordering::AcqRel);
        self.faults.fetch_add(1, Ordering::Relaxed);
        FaultAction::Handled
    }
}

/// The mprotect + SIGSEGV tracker over a fixed address window.
pub struct MprotectTracker {
    table: Arc<FaultTable>,
    set: RangeSet,
}

impl MprotectTracker {
    /// Tracks pages inside `window` only. Install [`Self::hook`] in the process fault handler
    /// (or [`crate::signal::install`]) before registering anything.
    pub fn new(window: Range<u64>) -> Self {
        Self {
            table: Arc::new(FaultTable::new(window)),
            set: RangeSet::new(),
        }
    }

    /// The fault hook to install.
    pub fn hook(&self) -> Arc<FaultTable> {
        Arc::clone(&self.table)
    }

    fn protect(r: &Range<u64>, prot: libc::c_int) -> Result<()> {
        // SAFETY: caller of register guaranteed ownership of the registered ranges.
        let rc = unsafe {
            libc::mprotect(
                r.start as *mut libc::c_void,
                (r.end - r.start) as usize,
                prot,
            )
        };
        if rc != 0 {
            return Err(Error::Os("mprotect", std::io::Error::last_os_error()));
        }
        Ok(())
    }
}

impl WriteTracker for MprotectTracker {
    fn kind(&self) -> TrackerKind {
        TrackerKind::Mprotect
    }

    unsafe fn register(&mut self, range: Range<u64>) -> Result<()> {
        let t = &self.table;
        let (Some(_), Some(_)) = (t.page(range.start), t.page(range.end.saturating_sub(1))) else {
            return Err(Error::OutOfWindow(range));
        };
        for part in self.set.insert(range) {
            let (pf, pl) = ((part.start - t.base) / PAGE, (part.end - t.base) / PAGE);
            FaultTable::set_bits(&t.registered, pf, pl, true);
            FaultTable::set_bits(&t.dirty, pf, pl, false);
            Self::protect(&part, libc::PROT_READ)?;
        }
        Ok(())
    }

    fn unregister(&mut self, range: Range<u64>) -> Result<()> {
        let t = &self.table;
        for part in self.set.remove(range) {
            Self::protect(&part, libc::PROT_READ | libc::PROT_WRITE)?;
            let (pf, pl) = ((part.start - t.base) / PAGE, (part.end - t.base) / PAGE);
            FaultTable::set_bits(&t.registered, pf, pl, false);
            FaultTable::set_bits(&t.dirty, pf, pl, false);
        }
        Ok(())
    }

    fn collect(&mut self, out: &mut Vec<Range<u64>>) -> Result<CollectStats> {
        let t = &self.table;
        let mut st = CollectStats::default();
        let mut run: Option<Range<u64>> = None;
        let flush = |run: &mut Option<Range<u64>>,
                     out: &mut Vec<Range<u64>>,
                     st: &mut CollectStats|
         -> Result<()> {
            if let Some(r) = run.take() {
                Self::protect(&r, libc::PROT_READ)?;
                st.syscalls += 1;
                st.dirty_pages += (r.end - r.start) / PAGE;
                out.push(r);
            }
            Ok(())
        };
        for r in self.set.ranges() {
            let (pf, pl) = ((r.start - t.base) / PAGE, (r.end - t.base) / PAGE);
            st.pages_scanned += pl - pf;
            let mut p = pf;
            while p < pl {
                let w = (p / 64) as usize;
                let lo = p % 64;
                let hi = (pl - (p - lo)).min(64);
                let mask = if hi == 64 { !0u64 } else { (1u64 << hi) - 1 } & (!0u64 << lo);
                if t.dirty[w].load(Ordering::Relaxed) & mask != 0 {
                    let bits = t.dirty[w].fetch_and(!mask, Ordering::AcqRel) & mask;
                    let mut b = bits;
                    while b != 0 {
                        let i = b.trailing_zeros() as u64;
                        b &= b - 1;
                        let a = t.base + ((p - lo) + i) * PAGE;
                        match &mut run {
                            Some(x) if x.end == a => x.end = a + PAGE,
                            _ => {
                                flush(&mut run, out, &mut st)?;
                                run = Some(a..a + PAGE);
                            }
                        }
                    }
                }
                p = p - lo + hi;
            }
        }
        flush(&mut run, out, &mut st)?;
        Ok(st)
    }

    fn registered_bytes(&self) -> u64 {
        self.set.len_bytes()
    }

    fn signal_faults(&self) -> u64 {
        self.table.faults.load(Ordering::Relaxed)
    }
}
