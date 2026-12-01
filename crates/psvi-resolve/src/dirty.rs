//! GPU-written guest ranges (memory class C, ARCHITECTURE §7) as the resolve stage learns them
//! from the write sets of the ops it resolved: a range a dispatch or draw writes is GPU-owned
//! until the CPU writes its page again. The old renderer asks the same question
//! (`BufferCache::HasGpuDirtyBytes`) before it reads indirect dispatch arguments on the CPU.
//!
//! With an alias map ([`GpuDirty::set_aliases`]) the set holds **canonical** ranges
//! (`psvi_ir::alias`): every method takes guest addresses and translates them, so a write
//! through one guest address of aliased memory is seen by a query through another.

use psvi_ir::alias::AliasMap;
use std::collections::BTreeMap;
use std::sync::Arc;

const PAGE: u64 = 4096;

/// Disjoint, coalesced byte ranges `[start, end)`.
///
/// Wildcards (the reach of a device-address writer whose targets are unknown,
/// [`Self::add_wildcard_canonical`]) are part of the set like any range. From the first one on the
/// set also keeps the ranges without them ([`Self::overlaps_ranges_with`]), so a caller can tell
/// a load that only a wildcard covers from one a known write range covers (a diagnostic split;
/// the GPU dependence decision uses the whole set).
#[derive(Clone, Debug, Default)]
pub struct GpuDirty {
    ranges: BTreeMap<u64, u64>,
    /// The set without wildcards (`None`: no wildcard was ever added, the set is its ranges).
    plain: Option<BTreeMap<u64, u64>>,
    aliases: Option<Arc<AliasMap>>,
}

impl GpuDirty {
    /// Keys the set by canonical address from now on (call before the first add; ranges added
    /// earlier stay as they were).
    pub fn set_aliases(&mut self, aliases: Option<Arc<AliasMap>>) {
        self.aliases = aliases.filter(|m| !m.is_identity());
    }

    /// Calls `f` with each canonical piece of a guest range.
    #[inline]
    fn pieces(&self, start: u64, bytes: u64, mut f: impl FnMut(u64, u64) -> bool) -> bool {
        match &self.aliases {
            Some(m) if m.may_alias(start, bytes) => {
                let mut v = Vec::new();
                m.canonical(start, bytes, &mut v);
                v.into_iter().any(|(a, n)| f(a, n))
            }
            _ => f(start, bytes),
        }
    }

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
        match self.aliases.clone() {
            Some(m) if m.may_alias(start, bytes) => {
                let mut v = Vec::new();
                m.canonical(start, bytes, &mut v);
                for (a, n) in v {
                    self.raw_add(a, n);
                }
            }
            _ => self.raw_add(start, bytes),
        }
    }

    fn raw_add(&mut self, start: u64, bytes: u64) {
        map_add(&mut self.ranges, start, bytes);
        if let Some(p) = &mut self.plain {
            map_add(p, start, bytes);
        }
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
        match self.aliases.clone() {
            Some(m) if m.may_alias(start, bytes) => {
                let mut v = Vec::new();
                m.canonical(start, bytes, &mut v);
                for (a, n) in v {
                    self.raw_remove(a, n);
                }
            }
            _ => self.raw_remove(start, bytes),
        }
    }

    fn raw_remove(&mut self, start: u64, bytes: u64) {
        map_remove(&mut self.ranges, start, bytes);
        if let Some(p) = &mut self.plain {
            map_remove(p, start, bytes);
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

    /// The canonical pieces `(start, bytes)` that [`Self::add_clipped`] would insert for a guest
    /// range, appended to `out` (zero-length pieces left out), without changing the set.
    pub fn clipped_pieces(
        aliases: Option<&AliasMap>,
        start: u64,
        bytes: u64,
        holes: &[(u64, u64)],
        out: &mut Vec<(u64, u64)>,
    ) {
        let one = |s: u64, n: u64, out: &mut Vec<(u64, u64)>| match aliases {
            Some(m) if m.may_alias(s, n) => {
                let k = out.len();
                m.canonical(s, n, out);
                let mut j = k;
                for i in k..out.len() {
                    if out[i].1 != 0 {
                        out[j] = out[i];
                        j += 1;
                    }
                }
                out.truncate(j);
            }
            _ => {
                if n != 0 {
                    out.push((s, n));
                }
            }
        };
        let end = start.saturating_add(bytes);
        if holes.iter().all(|&(a, b)| b <= start || a >= end) {
            one(start, bytes, out);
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
            one(s, e - s, out);
        }
    }

    /// Inserts a canonical range as it is (no translation; see [`Self::clipped_pieces`]).
    pub fn add_canonical(&mut self, start: u64, bytes: u64) {
        self.raw_add(start, bytes);
    }

    /// Any byte of the canonical range `[start, start + bytes)` in the set (no translation)?
    pub fn overlaps_canonical(&self, start: u64, bytes: u64) -> bool {
        !self.ranges.is_empty() && self.raw_overlaps(start, bytes)
    }

    /// [`Self::overlaps`] with a caller-provided scratch vector (no allocation in aliased memory).
    pub fn overlaps_with(&self, start: u64, bytes: u64, scratch: &mut Vec<(u64, u64)>) -> bool {
        if self.ranges.is_empty() {
            return false;
        }
        match &self.aliases {
            Some(m) if m.may_alias(start, bytes) => {
                scratch.clear();
                m.canonical(start, bytes, scratch);
                scratch.iter().any(|&(a, n)| self.raw_overlaps(a, n))
            }
            _ => self.raw_overlaps(start, bytes),
        }
    }

    /// Any byte of `[start, start + bytes)` GPU-written?
    pub fn overlaps(&self, start: u64, bytes: u64) -> bool {
        if self.ranges.is_empty() {
            return false;
        }
        self.pieces(start, bytes, |a, n| self.raw_overlaps(a, n))
    }

    /// The GPU-written parts of `[start, start + bytes)` as guest ranges `(start, end)`, appended
    /// to `out`. Returns false (nothing appended) when the range lies in aliased memory, where
    /// the set's canonical pieces are not guest addresses of this range.
    pub fn intersect(&self, start: u64, bytes: u64, out: &mut Vec<(u64, u64)>) -> bool {
        if self.aliases.as_ref().is_some_and(|m| m.may_alias(start, bytes)) {
            return false;
        }
        let end = start.saturating_add(bytes);
        let first = self
            .ranges
            .range(..=start)
            .next_back()
            .map_or(start, |(&a, _)| a);
        for (&a, &b) in self.ranges.range(first..end) {
            let (s, e) = (a.max(start), b.min(end));
            if s < e {
                out.push((s, e));
            }
        }
        true
    }

    /// The alias map the set is keyed under (`None`: guest addresses are canonical).
    pub fn aliases(&self) -> Option<&Arc<AliasMap>> {
        self.aliases.as_ref()
    }

    /// The GPU-written parts of the canonical range `[start, start + bytes)` (no translation)
    /// as canonical ranges `(start, end)`, appended to `out`.
    pub fn intersect_canonical(&self, start: u64, bytes: u64, out: &mut Vec<(u64, u64)>) {
        let end = start.saturating_add(bytes);
        let first = self
            .ranges
            .range(..=start)
            .next_back()
            .map_or(start, |(&a, _)| a);
        for (&a, &b) in self.ranges.range(first..end) {
            let (s, e) = (a.max(start), b.min(end));
            if s < e {
                out.push((s, e));
            }
        }
    }

    fn raw_overlaps(&self, start: u64, bytes: u64) -> bool {
        map_overlaps(&self.ranges, start, bytes)
    }

    /// Adds a wildcard piece (canonical, no translation): the unknown reach of a device-address
    /// writer. It counts like any range for every query except [`Self::overlaps_ranges_with`] /
    /// [`Self::overlaps_ranges_canonical`].
    pub fn add_wildcard_canonical(&mut self, start: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        if self.plain.is_none() {
            self.plain = Some(self.ranges.clone());
        }
        map_add(&mut self.ranges, start, bytes);
    }

    /// A wildcard was ever added (the ranges-only view differs from the set).
    pub fn has_wildcard(&self) -> bool {
        self.plain.is_some()
    }

    /// [`Self::overlaps_with`] against the set without wildcards (the known write ranges).
    pub fn overlaps_ranges_with(
        &self,
        start: u64,
        bytes: u64,
        scratch: &mut Vec<(u64, u64)>,
    ) -> bool {
        let Some(p) = &self.plain else {
            return self.overlaps_with(start, bytes, scratch);
        };
        if p.is_empty() {
            return false;
        }
        match &self.aliases {
            Some(m) if m.may_alias(start, bytes) => {
                scratch.clear();
                m.canonical(start, bytes, scratch);
                scratch.iter().any(|&(a, n)| map_overlaps(p, a, n))
            }
            _ => map_overlaps(p, start, bytes),
        }
    }

    /// [`Self::overlaps_canonical`] against the set without wildcards.
    pub fn overlaps_ranges_canonical(&self, start: u64, bytes: u64) -> bool {
        match &self.plain {
            Some(p) => map_overlaps(p, start, bytes),
            None => self.overlaps_canonical(start, bytes),
        }
    }
}

/// Inserts `[start, start + bytes)` into disjoint coalesced ranges.
fn map_add(ranges: &mut BTreeMap<u64, u64>, start: u64, bytes: u64) {
    if bytes == 0 {
        return;
    }
    let mut s = start;
    let mut e = start.saturating_add(bytes);
    // Merge with every range that touches [s, e] (one at a time: no allocation).
    while let Some((&a, &b)) = ranges.range(..=e).next_back() {
        if b < s {
            break;
        }
        ranges.remove(&a);
        s = s.min(a);
        e = e.max(b);
    }
    ranges.insert(s, e);
}

/// Removes `[start, start + bytes)` from disjoint ranges (partly covered ones keep the rest).
fn map_remove(ranges: &mut BTreeMap<u64, u64>, start: u64, bytes: u64) {
    if bytes == 0 || ranges.is_empty() {
        return;
    }
    let end = start.saturating_add(bytes);
    let hit: Vec<(u64, u64)> = ranges
        .range(..end)
        .rev()
        .take_while(|(_, re)| **re > start)
        .map(|(&a, &b)| (a, b))
        .collect();
    for (a, b) in hit {
        ranges.remove(&a);
        if a < start {
            ranges.insert(a, start);
        }
        if b > end {
            ranges.insert(end, b);
        }
    }
}

fn map_overlaps(ranges: &BTreeMap<u64, u64>, start: u64, bytes: u64) -> bool {
    let end = start.saturating_add(bytes);
    ranges
        .range(..end)
        .next_back()
        .is_some_and(|(_, &re)| re > start)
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
    fn aliased_writes_seen_through_every_address() {
        use psvi_ir::alias::{AliasMap, PhysMapping};
        let g = 0x1_0000u64;
        let m = AliasMap::from_mappings([
            PhysMapping {
                va: 0xfb00_0000,
                len: 2 * g,
                phys: 0,
            },
            PhysMapping {
                va: 0xfc00_0000,
                len: g,
                phys: g,
            },
        ]);
        let mut d = GpuDirty::default();
        d.set_aliases(Some(Arc::new(m)));
        d.add(0xfc00_0010, 0x10);
        assert!(d.overlaps(0xfb00_0000 + g + 0x18, 4));
        assert!(!d.overlaps(0xfb00_0000, 4));
        // A CPU write through the other address makes it CPU-owned again.
        d.cpu_wrote_pages(&[0xfb00_0000 + g]);
        assert!(!d.overlaps(0xfc00_0010, 0x10));
        // Clipped adds straddling the pool edge.
        d.add_clipped(0xfaff_fff0, 0x20, &[]);
        assert!(d.overlaps(0xfaff_fff8, 1));
        assert!(d.overlaps(0xfb00_0004, 1));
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

    #[test]
    fn intersect_clips_to_written_parts() {
        let mut d = GpuDirty::default();
        d.add(100, 50);
        d.add(200, 10);
        let mut v = Vec::new();
        assert!(d.intersect(120, 100, &mut v));
        assert_eq!(v, vec![(120, 150), (200, 210)]);
        v.clear();
        assert!(d.intersect(150, 50, &mut v));
        assert!(v.is_empty());
        assert!(d.intersect(90, 20, &mut v));
        assert_eq!(v, vec![(100, 110)]);
    }

    #[test]
    fn canonical_intersect_works_in_aliased_memory() {
        use psvi_ir::alias::{AliasMap, PhysMapping};
        let g = 0x1_0000u64;
        let m = AliasMap::from_mappings([
            PhysMapping { va: 0xfb00_0000, len: g, phys: 0 },
            PhysMapping { va: 0xfc00_0000, len: g, phys: 0 },
        ]);
        let mut d = GpuDirty::default();
        d.set_aliases(Some(Arc::new(m)));
        // Written through the second address: the set holds the home (lowest) address.
        d.add(0xfc00_0010, 0x10);
        let mut v = Vec::new();
        assert!(!d.intersect(0xfc00_0000, 0x40, &mut v), "guest ranges: refused in aliased memory");
        let m = d.aliases().cloned().unwrap();
        let mut c = Vec::new();
        m.canonical(0xfc00_0000, 0x40, &mut c);
        assert_eq!(c, vec![(0xfb00_0000, 0x40)]);
        d.intersect_canonical(c[0].0, c[0].1, &mut v);
        assert_eq!(v, vec![(0xfb00_0010, 0xfb00_0020)]);
    }
}
