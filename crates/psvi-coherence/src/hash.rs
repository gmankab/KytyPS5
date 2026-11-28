//! No tracking: every registered page is hashed (xxh3 over a copy made with relaxed atomic
//! loads) at collect time and compared with the previous hash. No fault, no system call, no
//! effect on writing threads; cost is linear in registered bytes (memory bandwidth), so it is
//! only for small hot ranges. Reports content changes, not writes: a write that stores the same
//! bytes is not reported (which is what a cache needs).

// OS interface module: unsafe allowed for reads registered guest pages; implements the unsafe register contract; each block states its contract.
#![allow(unsafe_code)]

use crate::tracker::{CollectStats, TrackerKind, WriteTracker};
use crate::util::hash_page;
use crate::{PAGE, Result};
use std::collections::BTreeMap;
use std::ops::Range;

#[derive(Default)]
pub struct HashTracker {
    /// Range start -> (end, page hashes).
    ranges: BTreeMap<u64, (u64, Vec<u64>)>,
}

impl HashTracker {
    pub fn new() -> Self {
        Self::default()
    }
}

impl WriteTracker for HashTracker {
    fn kind(&self) -> TrackerKind {
        TrackerKind::Hash
    }

    unsafe fn register(&mut self, range: Range<u64>) -> Result<()> {
        // Drop overlapping registrations first (re-registration replaces).
        self.unregister(range.clone())?;
        let pages = (range.end - range.start) / PAGE;
        let h = (0..pages)
            // SAFETY: the caller guarantees the range is mapped and readable (trait contract).
            .map(|i| unsafe { hash_page(range.start + i * PAGE) })
            .collect();
        self.ranges.insert(range.start, (range.end, h));
        Ok(())
    }

    fn unregister(&mut self, range: Range<u64>) -> Result<()> {
        let keys: Vec<u64> = self
            .ranges
            .range(..range.end)
            .filter(|(s, (e, _))| **s < range.end && *e > range.start)
            .map(|(s, _)| *s)
            .collect();
        for k in keys {
            if let Some((e, h)) = self.ranges.remove(&k) {
                // Keep the parts outside `range`.
                if k < range.start {
                    let n = ((range.start - k) / PAGE) as usize;
                    self.ranges.insert(k, (range.start, h[..n].to_vec()));
                }
                if e > range.end {
                    let off = ((range.end - k) / PAGE) as usize;
                    self.ranges.insert(range.end, (e, h[off..].to_vec()));
                }
            }
        }
        Ok(())
    }

    fn collect(&mut self, out: &mut Vec<Range<u64>>) -> Result<CollectStats> {
        let mut st = CollectStats::default();
        for (s, (_, hashes)) in self.ranges.iter_mut() {
            for (i, h) in hashes.iter_mut().enumerate() {
                let a = s + i as u64 * PAGE;
                // SAFETY: registered ranges are mapped and readable (trait contract).
                let n = unsafe { hash_page(a) };
                st.pages_scanned += 1;
                if n != *h {
                    *h = n;
                    st.dirty_pages += 1;
                    crate::ranges::push_page_run(out, a..a + PAGE);
                }
            }
        }
        Ok(st)
    }

    fn registered_bytes(&self) -> u64 {
        self.ranges.iter().map(|(s, (e, _))| e - s).sum()
    }
}
