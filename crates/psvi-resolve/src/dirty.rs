//! GPU-written guest ranges (memory class C, ARCHITECTURE §7) as the resolve stage learns them
//! from the write sets of the ops it resolved: a range a dispatch or draw writes is GPU-owned
//! until the CPU writes its page again. The old renderer asks the same question
//! (`BufferCache::HasGpuDirtyBytes`) before it reads indirect dispatch arguments on the CPU.

use std::collections::BTreeMap;

const PAGE: u64 = 4096;

/// Disjoint, coalesced byte ranges `[start, end)`.
#[derive(Clone, Debug, Default)]
pub struct GpuDirty {
    ranges: BTreeMap<u64, u64>,
}

impl GpuDirty {
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// The coalesced ranges (start, end).
    pub fn ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.ranges.iter().map(|(&a, &b)| (a, b))
    }

    /// Marks `[start, start + bytes)` GPU-written.
    pub fn add(&mut self, start: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut s = start;
        let mut e = start.saturating_add(bytes);
        // Merge with every range that touches [s, e].
        let touching: Vec<(u64, u64)> = self
            .ranges
            .range(..=e)
            .rev()
            .take_while(|(_, re)| **re >= s)
            .map(|(&a, &b)| (a, b))
            .collect();
        for (a, b) in touching {
            self.ranges.remove(&a);
            s = s.min(a);
            e = e.max(b);
        }
        self.ranges.insert(s, e);
    }

    /// Marks `[start, start + bytes)` GPU-written except the parts inside `holes` (sorted or
    /// not; `(start, end)` pairs).
    pub fn add_clipped(&mut self, start: u64, bytes: u64, holes: &[(u64, u64)]) {
        let end = start.saturating_add(bytes);
        if holes.iter().all(|&(a, b)| b <= start || a >= end) {
            self.add(start, bytes);
            return;
        }
        let mut parts = vec![(start, end)];
        for &(a, b) in holes {
            let mut next = Vec::with_capacity(parts.len() + 1);
            for (s, e) in parts {
                if b <= s || a >= e {
                    next.push((s, e));
                    continue;
                }
                if s < a {
                    next.push((s, a));
                }
                if b < e {
                    next.push((b, e));
                }
            }
            parts = next;
        }
        for (s, e) in parts {
            self.add(s, e - s);
        }
    }

    /// Removes `[start, start + bytes)`.
    pub fn remove(&mut self, start: u64, bytes: u64) {
        if bytes == 0 || self.ranges.is_empty() {
            return;
        }
        let end = start.saturating_add(bytes);
        let hit: Vec<(u64, u64)> = self
            .ranges
            .range(..end)
            .rev()
            .take_while(|(_, re)| **re > start)
            .map(|(&a, &b)| (a, b))
            .collect();
        for (a, b) in hit {
            self.ranges.remove(&a);
            if a < start {
                self.ranges.insert(a, start);
            }
            if b > end {
                self.ranges.insert(end, b);
            }
        }
    }

    /// The CPU wrote these pages (4 KiB page addresses): they are CPU-owned again.
    pub fn cpu_wrote_pages(&mut self, pages: &[u64]) {
        if self.ranges.is_empty() {
            return;
        }
        for &p in pages {
            self.remove(p, PAGE);
        }
    }

    /// Any byte of `[start, start + bytes)` GPU-written?
    pub fn overlaps(&self, start: u64, bytes: u64) -> bool {
        let end = start.saturating_add(bytes);
        self.ranges
            .range(..end)
            .next_back()
            .is_some_and(|(_, &re)| re > start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipped_adds_leave_holes() {
        let mut d = GpuDirty::default();
        d.add_clipped(0x1000, 0x4000, &[(0x2000, 0x3000)]);
        assert!(d.overlaps(0x1000, 4));
        assert!(!d.overlaps(0x2000, 0x1000));
        assert!(d.overlaps(0x3000, 4));
        assert!(d.overlaps(0x4ffc, 4));
        d.add_clipped(0x8000, 0x100, &[(0, 0x10000)]);
        assert!(!d.overlaps(0x8000, 0x100));
    }

    #[test]
    fn add_merge_remove() {
        let mut d = GpuDirty::default();
        d.add(100, 50);
        d.add(150, 10);
        d.add(10, 5);
        assert_eq!(d.len(), 2);
        assert!(d.overlaps(159, 1));
        assert!(!d.overlaps(160, 100));
        assert!(!d.overlaps(15, 85));
        d.remove(120, 10);
        assert!(d.overlaps(110, 10));
        assert!(!d.overlaps(120, 10));
        assert!(d.overlaps(125, 10));
        d.cpu_wrote_pages(&[0]);
        assert!(d.is_empty());
    }
}
