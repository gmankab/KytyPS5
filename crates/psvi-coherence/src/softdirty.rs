//! Soft-dirty PTE bits: writing `4` to `/proc/self/clear_refs` clears the soft-dirty bit of
//! **every** page of the process and write-protects every PTE; the next write to any page takes
//! an in-kernel minor fault and sets the bit again. Collect reads the bits of the registered
//! ranges (from `/proc/self/pagemap`, 8 bytes per page, or with `PAGEMAP_SCAN` and
//! `PAGE_IS_SOFT_DIRTY`), then clears all bits again.
//!
//! Two defects make it unsuitable as the production mechanism, both visible in the benchmark:
//! - **Process-wide clearing**: every frame, every written page of the process (unregistered
//!   guest heap, game stacks, the emulator's own heap) takes one extra kernel fault on its first
//!   write after the clear.
//! - **Lost writes**: reading the bits and clearing them are two steps; a write to a page that
//!   was read as clean, landing before the clear, is erased by it. There is no atomic
//!   read-and-clear for soft-dirty. This tracker breaks the [`crate::tracker::WriteTracker`]
//!   ordering contract; the ground-truth test counts the misses.

// OS interface module: unsafe allowed for viewing the pagemap buffer as bytes; implements the unsafe register contract; each block states its contract.
#![allow(unsafe_code)]

use crate::tracker::{CollectStats, TrackerKind, WriteTracker};
use crate::uffd::{PAGE_IS_SOFT_DIRTY, PageRegion, pagemap_scan};
use crate::{Error, PAGE, Result, ranges::RangeSet};
use std::fs::File;
use std::io::Write;
use std::ops::Range;
use std::os::unix::fs::FileExt;

/// How the bits are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoftDirtyRead {
    /// `pread` of `/proc/self/pagemap` (bit 55 of each 8-byte entry).
    Pagemap,
    /// `PAGEMAP_SCAN` with category `PAGE_IS_SOFT_DIRTY` (Linux >= 6.7; returns runs).
    Scan,
}

pub struct SoftDirtyTracker {
    pagemap: File,
    clear_refs: File,
    set: RangeSet,
    read: SoftDirtyRead,
    entries: Vec<u64>,
    regions: Vec<PageRegion>,
}

impl SoftDirtyTracker {
    pub fn new(read: SoftDirtyRead) -> Result<Self> {
        let pagemap = File::open("/proc/self/pagemap").map_err(|e| Error::Os("open pagemap", e))?;
        let clear_refs = std::fs::OpenOptions::new()
            .write(true)
            .open("/proc/self/clear_refs")
            .map_err(|e| Error::Os("open clear_refs", e))?;
        Ok(Self {
            pagemap,
            clear_refs,
            set: RangeSet::new(),
            read,
            entries: vec![0; 16384],
            regions: vec![PageRegion::default(); 4096],
        })
    }

    fn clear(&mut self) -> Result<()> {
        self.clear_refs
            .write_all(b"4")
            .map_err(|e| Error::Os("clear_refs", e))
    }
}

impl WriteTracker for SoftDirtyTracker {
    fn kind(&self) -> TrackerKind {
        TrackerKind::SoftDirty
    }

    unsafe fn register(&mut self, range: Range<u64>) -> Result<()> {
        // No clear here (it is process-wide and costs ~1 ms): pages written before the next
        // collect are reported once by it, which is conservative.
        self.set.insert(range);
        Ok(())
    }

    fn unregister(&mut self, range: Range<u64>) -> Result<()> {
        self.set.remove(range);
        Ok(())
    }

    fn collect(&mut self, out: &mut Vec<Range<u64>>) -> Result<CollectStats> {
        let mut st = CollectStats::default();
        let first = out.len();
        let ranges = self.set.ranges().to_vec();
        for r in &ranges {
            st.pages_scanned += (r.end - r.start) / PAGE;
            match self.read {
                SoftDirtyRead::Scan => {
                    st.syscalls += pagemap_scan(
                        &self.pagemap,
                        r.clone(),
                        0,
                        PAGE_IS_SOFT_DIRTY,
                        PAGE_IS_SOFT_DIRTY,
                        &mut self.regions,
                        out,
                    )?;
                }
                SoftDirtyRead::Pagemap => {
                    let mut p = r.start / PAGE;
                    let end = r.end / PAGE;
                    while p < end {
                        let n = ((end - p) as usize).min(self.entries.len());
                        let buf = &mut self.entries[..n];
                        // SAFETY: viewing an initialised u64 buffer as bytes for the read.
                        let bytes = unsafe {
                            std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, n * 8)
                        };
                        self.pagemap
                            .read_exact_at(bytes, p * 8)
                            .map_err(|e| Error::Os("pagemap read", e))?;
                        st.syscalls += 1;
                        for (i, e) in buf.iter().enumerate() {
                            if e & (1 << 55) != 0 {
                                let a = (p + i as u64) * PAGE;
                                crate::ranges::push_page_run(out, a..a + PAGE);
                            }
                        }
                        p += n as u64;
                    }
                }
            }
        }
        self.clear()?;
        st.syscalls += 1;
        st.dirty_pages = out[first..].iter().map(|r| (r.end - r.start) / PAGE).sum();
        Ok(st)
    }

    fn registered_bytes(&self) -> u64 {
        self.set.len_bytes()
    }
}
