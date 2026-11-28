//! Page-aligned range sets and helpers.

use crate::PAGE;
use std::ops::Range;

/// Rounds `r` outward to whole pages.
pub fn page_align(r: Range<u64>) -> Range<u64> {
    let s = r.start & !(PAGE - 1);
    let e = r.end.saturating_add(PAGE - 1) & !(PAGE - 1);
    s..e.max(s)
}

/// Sorted, merged, non-overlapping set of ranges.
#[derive(Clone, Debug, Default)]
pub struct RangeSet {
    v: Vec<Range<u64>>,
}

impl RangeSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn ranges(&self) -> &[Range<u64>] {
        &self.v
    }

    pub fn len_bytes(&self) -> u64 {
        self.v.iter().map(|r| r.end - r.start).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.v.is_empty()
    }

    /// Inserts `r`, merging with touching ranges. Returns the parts of `r` that were not
    /// already present.
    pub fn insert(&mut self, r: Range<u64>) -> Vec<Range<u64>> {
        if r.is_empty() {
            return Vec::new();
        }
        let new = self.missing(r.clone());
        // First range whose end >= r.start (touching counts).
        let i = self.v.partition_point(|x| x.end < r.start);
        let mut j = i;
        let mut s = r.start;
        let mut e = r.end;
        while j < self.v.len() && self.v[j].start <= r.end {
            s = s.min(self.v[j].start);
            e = e.max(self.v[j].end);
            j += 1;
        }
        self.v.splice(i..j, std::iter::once(s..e));
        new
    }

    /// Removes `r`. Returns the parts of `r` that were present.
    pub fn remove(&mut self, r: Range<u64>) -> Vec<Range<u64>> {
        let mut removed = Vec::new();
        if r.is_empty() {
            return removed;
        }
        let i = self.v.partition_point(|x| x.end <= r.start);
        let mut j = i;
        let mut keep = Vec::new();
        while j < self.v.len() && self.v[j].start < r.end {
            let x = self.v[j].clone();
            if x.start < r.start {
                keep.push(x.start..r.start);
            }
            if x.end > r.end {
                keep.push(r.end..x.end);
            }
            removed.push(x.start.max(r.start)..x.end.min(r.end));
            j += 1;
        }
        self.v.splice(i..j, keep);
        removed
    }

    /// Parts of `r` not covered by the set.
    pub fn missing(&self, r: Range<u64>) -> Vec<Range<u64>> {
        let mut out = Vec::new();
        let mut cur = r.start;
        let i = self.v.partition_point(|x| x.end <= r.start);
        for x in &self.v[i..] {
            if x.start >= r.end {
                break;
            }
            if x.start > cur {
                out.push(cur..x.start);
            }
            cur = cur.max(x.end);
        }
        if cur < r.end {
            out.push(cur..r.end);
        }
        out
    }

    /// Parts of `r` covered by the set.
    pub fn clip(&self, r: Range<u64>) -> impl Iterator<Item = Range<u64>> + '_ {
        let i = self.v.partition_point(|x| x.end <= r.start);
        self.v[i..]
            .iter()
            .take_while(move |x| x.start < r.end)
            .map(move |x| x.start.max(r.start)..x.end.min(r.end))
    }

    pub fn contains(&self, addr: u64) -> bool {
        let i = self.v.partition_point(|x| x.end <= addr);
        i < self.v.len() && self.v[i].start <= addr
    }
}

/// Appends page `p` (address) to `out`, merging with the last run when adjacent.
pub fn push_page_run(out: &mut Vec<Range<u64>>, r: Range<u64>) {
    if let Some(last) = out.last_mut() {
        if last.end == r.start {
            last.end = r.end;
            return;
        }
    }
    out.push(r);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_remove() {
        let mut s = RangeSet::new();
        assert_eq!(s.insert(10..20), vec![10..20]);
        assert_eq!(s.insert(30..40), vec![30..40]);
        assert_eq!(s.insert(15..35), vec![20..30]);
        assert_eq!(s.ranges().to_vec(), vec![10..40]);
        assert_eq!(s.remove(20..25), vec![20..25]);
        assert_eq!(s.ranges(), &[10..20, 25..40]);
        assert!(s.contains(10) && !s.contains(20) && s.contains(39) && !s.contains(40));
        assert_eq!(s.insert(20..25), vec![20..25]);
        assert_eq!(s.ranges().to_vec(), vec![10..40]);
        assert_eq!(s.remove(0..100), vec![10..40]);
        assert!(s.is_empty());
        assert_eq!(page_align(1..4097), 0..8192);
    }
}
