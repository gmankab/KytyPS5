//! One identity for guest memory used by GPU resources (memory aliasing).
//!
//! The title maps one physical (direct-memory) page at several guest virtual addresses at the
//! same time: a fixed GPU-only pool of 64 KiB pages whose ~700 MiB are mapped 2-9 times each
//! (a transient-resource heap), plus a few CPU+GPU ranges. A resource keyed by guest address
//! then has several identities, and a GPU write through one address is invisible to state
//! keyed by another (dependencies, GPU-written sets, caches).
//!
//! [`AliasMap`] gives every guest byte a **canonical address**: for a page whose physical memory
//! is mapped once (almost all memory) it is the guest address itself; for an aliased page it is
//! the lowest guest address mapping the same physical page (its "home"). Canonical addresses are
//! guest addresses, so they stay readable, comparable with the reference and usable as keys in
//! every existing address-keyed structure; only aliased pages change key.
//!
//! [`AliasMap::canonical`] turns a guest range into canonical ranges (a range that crosses pages
//! of different homes splits). Lookups outside the aliased windows cost two compares; inside,
//! one table load per page (flat table over each window). The map is rebuilt from its mapping
//! list on every change ([`AliasMap::map`], [`AliasMap::unmap`]) and the [`AliasMap::generation`]
//! counts the rebuilds whose canonical answers changed: keys taken under an older generation must
//! be re-derived (offline captures map everything at start, so the generation stays 1).

use std::collections::{BTreeMap, HashMap};

/// Smallest supported granule (4 KiB).
pub const MIN_SHIFT: u32 = 12;
/// Largest granule used (64 KiB, the pool's page size).
pub const MAX_SHIFT: u32 = 16;
/// Aliased pages closer than this many granules share one window (table entries in between are
/// identity entries).
const WINDOW_GAP: u64 = 64;

/// One guest mapping of physical memory: `len` bytes at guest `va` showing physical `phys..`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PhysMapping {
    pub va: u64,
    pub len: u64,
    pub phys: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Window {
    lo: u64,
    hi: u64,
    /// Per granule: canonical address of the granule (its own address when not aliased).
    home: Vec<u64>,
    /// Per granule: end (granule index, exclusive) of the run of granules from it on whose homes
    /// stay contiguous (`home[j + 1] == home[j] + granule`): a range is translated per run, not
    /// per granule.
    run_end: Vec<u32>,
}

/// Guest address -> canonical address of the same memory (see the module docs).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AliasMap {
    generation: u64,
    shift: u32,
    /// Bounds of all windows (fast reject).
    lo: u64,
    hi: u64,
    windows: Vec<Window>,
    /// Source of truth: physical mappings by guest start (disjoint).
    mappings: BTreeMap<u64, (u64, u64)>,
    /// Home granule -> every guest granule showing it (aliased granules only, home first).
    sets: HashMap<u64, Vec<u64>>,
    aliased_granules: u64,
}

/// Counters of a built map.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AliasStats {
    pub mappings: usize,
    pub windows: usize,
    pub granule: u64,
    /// Guest granules that show memory another guest granule also shows.
    pub aliased_granules: u64,
    /// Distinct physical granules mapped more than once.
    pub alias_sets: usize,
    pub table_entries: usize,
}

impl AliasMap {
    /// A map with no aliasing (every address is its own canonical address).
    pub fn identity() -> Self {
        Self::default()
    }

    /// Builds the map from every physical mapping (direct / pooled memory) of the guest.
    pub fn from_mappings(maps: impl IntoIterator<Item = PhysMapping>) -> Self {
        let mut m = Self::default();
        for p in maps {
            if p.len > 0 {
                m.insert_mapping(p);
            }
        }
        m.rebuild();
        m
    }

    /// Current generation (0: never had aliasing; bumped when canonical answers change).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// True when no guest byte has another canonical address than itself.
    pub fn is_identity(&self) -> bool {
        self.windows.is_empty()
    }

    /// Granule size in bytes (0 for an identity map).
    pub fn granule(&self) -> u64 {
        if self.windows.is_empty() {
            0
        } else {
            1 << self.shift
        }
    }

    /// Guest span covering every aliased granule (`lo..hi`; empty for an identity map).
    pub fn aliased_span(&self) -> (u64, u64) {
        (self.lo, self.hi)
    }

    pub fn stats(&self) -> AliasStats {
        AliasStats {
            mappings: self.mappings.len(),
            windows: self.windows.len(),
            granule: self.granule(),
            aliased_granules: self.aliased_granules,
            alias_sets: self.sets.len(),
            table_entries: self.windows.iter().map(|w| w.home.len()).sum(),
        }
    }

    /// A physical mapping appeared (replaces whatever was mapped at those guest addresses).
    pub fn map(&mut self, p: PhysMapping) {
        self.remove_range(p.va, p.len);
        if p.len > 0 {
            self.insert_mapping(p);
        }
        self.rebuild();
    }

    /// Guest addresses `va..va+len` were unmapped (or remapped to non-physical memory).
    pub fn unmap(&mut self, va: u64, len: u64) {
        if self.remove_range(va, len) {
            self.rebuild();
        }
    }

    /// Canonical address of one guest byte.
    #[inline]
    pub fn canonical_addr(&self, addr: u64) -> u64 {
        if addr < self.lo || addr >= self.hi {
            return addr;
        }
        match self.window(addr) {
            Some(w) => {
                let i = ((addr - w.lo) >> self.shift) as usize;
                w.home[i] | (addr & ((1 << self.shift) - 1))
            }
            None => addr,
        }
    }

    /// True when `addr..addr+len` touches an aliased window (its canonical ranges may differ).
    #[inline]
    pub fn may_alias(&self, addr: u64, len: u64) -> bool {
        len != 0 && addr < self.hi && addr.saturating_add(len) > self.lo
    }

    /// Appends the canonical ranges `(start, len)` of guest `addr..addr+len` to `out`, in guest
    /// order, merging neighbours that stay contiguous. An empty range appends nothing.
    pub fn canonical(&self, addr: u64, len: u64, out: &mut Vec<(u64, u64)>) {
        if len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        if !self.may_alias(addr, len) {
            out.push((addr, end - addr));
            return;
        }
        let g = 1u64 << self.shift;
        let mut a = addr;
        while a < end {
            // Next stop: the end of this run of contiguous homes inside a window, or the next
            // window start.
            let (c, stop) = match self.window_at_or_after(a) {
                Some(w) if w.lo <= a => {
                    let i = ((a - w.lo) >> self.shift) as usize;
                    let rend = w.run_end.get(i).map_or(i + 1, |&e| e as usize);
                    let gend = w
                        .lo
                        .checked_add((rend as u64) << self.shift)
                        .filter(|&x| x > a)
                        .unwrap_or(end);
                    (w.home[i] | (a & (g - 1)), gend.min(end))
                }
                Some(w) => (a, w.lo.min(end)),
                None => (a, end),
            };
            let n = stop - a;
            match out.last_mut() {
                Some(l) if l.0.checked_add(l.1) == Some(c) => l.1 += n,
                _ => out.push((c, n)),
            }
            a = stop;
        }
    }

    /// Every guest address showing the same byte as `addr` (itself first; just itself when it
    /// is not aliased).
    pub fn aliases(&self, addr: u64, out: &mut Vec<u64>) {
        out.clear();
        out.push(addr);
        if !self.may_alias(addr, 1) {
            return;
        }
        let mask = (1u64 << self.shift) - 1;
        let home = self.canonical_addr(addr) & !mask;
        if let Some(set) = self.sets.get(&home) {
            for &v in set {
                let a = v | (addr & mask);
                if a != addr {
                    out.push(a);
                }
            }
        }
    }

    fn window(&self, addr: u64) -> Option<&Window> {
        let i = self
            .windows
            .partition_point(|w| w.lo <= addr)
            .checked_sub(1)?;
        let w = &self.windows[i];
        (addr < w.hi).then_some(w)
    }

    fn window_at_or_after(&self, addr: u64) -> Option<&Window> {
        let i = self.windows.partition_point(|w| w.hi <= addr);
        self.windows.get(i)
    }

    fn insert_mapping(&mut self, p: PhysMapping) {
        // Untrusted input: a mapping that wraps the address space is ignored.
        if p.va.checked_add(p.len).is_none() || p.phys.checked_add(p.len).is_none() {
            return;
        }
        self.mappings.insert(p.va, (p.len, p.phys));
    }

    /// Removes guest `va..va+len` from the mapping list (splitting mappings). True if anything
    /// was removed.
    fn remove_range(&mut self, va: u64, len: u64) -> bool {
        let end = va.saturating_add(len);
        let hit: Vec<(u64, (u64, u64))> = self
            .mappings
            .range(..end)
            .rev()
            .take_while(|(s, (l, _))| s.saturating_add(*l) > va)
            .map(|(s, v)| (*s, *v))
            .collect();
        for &(s, (l, ph)) in &hit {
            self.mappings.remove(&s);
            if s < va {
                self.mappings.insert(s, (va - s, ph));
            }
            let e = s + l;
            if e > end {
                self.mappings.insert(end, (e - end, ph + (end - s)));
            }
        }
        !hit.is_empty()
    }

    fn rebuild(&mut self) {
        let before = (self.windows.clone(), self.shift);
        // Physical intervals sorted by start; sweep for overlaps.
        let mut by_phys: Vec<(u64, u64, u64)> = self
            .mappings
            .iter()
            .map(|(&va, &(len, ph))| (ph, ph.saturating_add(len), va))
            .collect();
        by_phys.sort_unstable();
        let mut involved: Vec<usize> = Vec::new();
        let mut active: Vec<usize> = Vec::new();
        let mut flag = vec![false; by_phys.len()];
        for i in 0..by_phys.len() {
            let s = by_phys[i].0;
            active.retain(|&j| by_phys[j].1 > s);
            for &j in &active {
                flag[j] = true;
                flag[i] = true;
            }
            active.push(i);
        }
        for (i, f) in flag.iter().enumerate() {
            if *f {
                involved.push(i);
            }
        }
        // Granule: the coarsest power of two that every involved mapping is aligned to.
        let mut bits = 0u64;
        for &i in &involved {
            let (ph, e, va) = by_phys[i];
            bits |= ph | (e - ph) | va;
        }
        let shift = if bits == 0 {
            MAX_SHIFT
        } else {
            bits.trailing_zeros().clamp(MIN_SHIFT, MAX_SHIFT)
        };
        // Physical granule -> guest granules.
        let mut phys: HashMap<u64, Vec<u64>> = HashMap::new();
        for &i in &involved {
            let (ph, e, va) = by_phys[i];
            let mut o = 0u64;
            while ph + o < e {
                phys.entry((ph + o) >> shift)
                    .or_default()
                    .push((va + o) >> shift << shift);
                o += 1 << shift;
            }
        }
        let mut homes: Vec<(u64, u64)> = Vec::new(); // (guest granule, home)
        self.sets.clear();
        for (_, mut vas) in phys {
            vas.sort_unstable();
            vas.dedup();
            if vas.len() < 2 {
                continue;
            }
            let home = vas[0];
            for &v in &vas {
                homes.push((v, home));
            }
            self.sets.insert(home, vas);
        }
        homes.sort_unstable();
        self.aliased_granules = homes.len() as u64;
        self.windows.clear();
        let g = 1u64 << shift;
        for &(v, h) in &homes {
            match self.windows.last_mut() {
                Some(w) if v >= w.hi && (v - w.hi) / g <= WINDOW_GAP => {
                    let mut a = w.hi;
                    while a < v {
                        w.home.push(a);
                        a += g;
                    }
                    w.home.push(h);
                    w.hi = v + g;
                }
                _ => self.windows.push(Window {
                    lo: v,
                    hi: v + g,
                    home: vec![h],
                    run_end: Vec::new(),
                }),
            }
        }
        for w in &mut self.windows {
            let n = w.home.len();
            w.run_end = vec![0; n];
            let mut end = n as u32;
            for i in (0..n).rev() {
                if i + 1 < n && w.home[i].checked_add(g) != Some(w.home[i + 1]) {
                    end = i as u32 + 1;
                }
                w.run_end[i] = end;
            }
        }
        self.shift = shift;
        self.lo = self.windows.first().map_or(0, |w| w.lo);
        self.hi = self.windows.last().map_or(0, |w| w.hi);
        if (self.windows.clone(), self.shift) != before
            && !(self.windows.is_empty() && before.0.is_empty())
        {
            self.generation += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 0x1_0000;

    fn pm(va: u64, len: u64, phys: u64) -> PhysMapping {
        PhysMapping { va, len, phys }
    }

    fn canon(m: &AliasMap, a: u64, n: u64) -> Vec<(u64, u64)> {
        let mut v = Vec::new();
        m.canonical(a, n, &mut v);
        v
    }

    #[test]
    fn identity_without_aliases() {
        let m = AliasMap::from_mappings([pm(0x10_0000, 4 * G, 0), pm(0x20_0000, 4 * G, 4 * G)]);
        assert!(m.is_identity());
        assert_eq!(m.generation(), 0);
        assert_eq!(canon(&m, 0x10_0010, 0x100), vec![(0x10_0010, 0x100)]);
        assert_eq!(m.canonical_addr(0x20_0004), 0x20_0004);
        let mut al = Vec::new();
        m.aliases(0x10_0000, &mut al);
        assert_eq!(al, vec![0x10_0000]);
    }

    #[test]
    fn pool_pages_take_the_lowest_address() {
        // Physical page P0 at 0xfb00_0000 and 0xfc00_0000; P1 only once; P2 at three VAs.
        let m = AliasMap::from_mappings([
            pm(0xfb00_0000, G, 0x100 * G),
            pm(0xfb00_0000 + G, G, 0x101 * G),
            pm(0xfc00_0000, G, 0x100 * G),
            pm(0xfd00_0000, G, 0x102 * G),
            pm(0xfc00_0000 + G, G, 0x102 * G),
            pm(0xfe00_0000, G, 0x102 * G),
        ]);
        assert_eq!(m.generation(), 1);
        assert_eq!(m.granule(), G);
        assert_eq!(m.canonical_addr(0xfc00_0123), 0xfb00_0123);
        assert_eq!(m.canonical_addr(0xfb00_0123), 0xfb00_0123);
        assert_eq!(m.canonical_addr(0xfe00_0008), 0xfc00_0000 + G + 8);
        assert_eq!(m.canonical_addr(0xfd00_0008), 0xfc00_0000 + G + 8);
        assert_eq!(m.canonical_addr(0xfb00_0000 + G + 4), 0xfb00_0000 + G + 4);
        // A range straddling two granules of different homes splits.
        assert_eq!(
            canon(&m, 0xfc00_0000 + G - 0x10, 0x20),
            vec![(0xfb00_0000 + G - 0x10, 0x10), (0xfc00_0000 + G, 0x10)]
        );
        // Straddling a window edge: the outside part is identity.
        assert_eq!(
            canon(&m, 0xfbff_fff0, 0x20),
            vec![(0xfbff_fff0, 0x10), (0xfb00_0000, 0x10)]
        );
        let mut al = Vec::new();
        m.aliases(0xfd00_0004, &mut al);
        al.sort_unstable();
        assert_eq!(al, vec![0xfc00_0000 + G + 4, 0xfd00_0004, 0xfe00_0004]);
        let s = m.stats();
        assert_eq!(s.alias_sets, 2);
        assert_eq!(s.aliased_granules, 5);
    }

    /// Byte-by-granule reference of `canonical` (piece per granule, merged when contiguous).
    fn naive(m: &AliasMap, a: u64, n: u64) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        let end = a + n;
        let step = 0x1000u64;
        let mut x = a;
        while x < end {
            let stop = ((x / step) + 1) * step;
            let stop = stop.min(end);
            let c = m.canonical_addr(x);
            match out.last_mut() {
                Some(l) if l.0 + l.1 == c => l.1 += stop - x,
                _ => out.push((c, stop - x)),
            }
            x = stop;
        }
        out
    }

    #[test]
    fn runs_match_the_per_granule_translation() {
        // Contiguous homes, a reversed pair, identity fill inside a window, two windows.
        let m = AliasMap::from_mappings([
            pm(0xfb00_0000, 4 * G, 0x100 * G),
            pm(0xfc00_0000, 2 * G, 0x101 * G),
            pm(0xfc00_0000 + 2 * G, G, 0x100 * G),
            pm(0xfc00_0000 + 5 * G, 3 * G, 0x100 * G),
            pm(0xfe00_0000, G, 0x103 * G),
        ]);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..4000 {
            let base = [0xfaff_0000u64, 0xfb00_0000, 0xfc00_0000, 0xfdff_0000][(next() % 4) as usize];
            let a = base + (next() % (12 * G)) / 4 * 4;
            let n = 1 + next() % (16 * G);
            assert_eq!(canon(&m, a, n), naive(&m, a, n), "{a:#x}+{n:#x}");
        }
    }

    #[test]
    fn contiguous_homes_merge() {
        // Two-page mapping aliased as a whole: canonical stays one range.
        let m = AliasMap::from_mappings([pm(0x5000_0000, 2 * G, 0), pm(0x6000_0000, 2 * G, 0)]);
        assert_eq!(canon(&m, 0x6000_0000, 2 * G), vec![(0x5000_0000, 2 * G)]);
        assert_eq!(canon(&m, 0x5000_0000, 2 * G), vec![(0x5000_0000, 2 * G)]);
        // Range covering identity memory, the window, identity memory again.
        let v = canon(&m, 0x5fff_0000, 4 * G);
        assert_eq!(
            v,
            vec![
                (0x5fff_0000, G),
                (0x5000_0000, 2 * G),
                (0x6000_0000 + 2 * G, G)
            ]
        );
        assert_eq!(v.iter().map(|x| x.1).sum::<u64>(), 4 * G);
    }

    #[test]
    fn map_and_unmap_bump_the_generation() {
        let mut m = AliasMap::from_mappings([pm(0x5000_0000, G, 0)]);
        assert_eq!(m.generation(), 0);
        m.map(pm(0x6000_0000, G, 0));
        assert_eq!(m.generation(), 1);
        assert_eq!(m.canonical_addr(0x6000_0010), 0x5000_0010);
        // Unrelated mapping: answers unchanged, generation unchanged.
        m.map(pm(0x7000_0000, G, 5 * G));
        assert_eq!(m.generation(), 1);
        // The home goes away: the remaining mapping is its own canonical address again.
        m.unmap(0x5000_0000, G);
        assert_eq!(m.generation(), 2);
        assert_eq!(m.canonical_addr(0x6000_0010), 0x6000_0010);
        assert!(m.is_identity());
        // Remap over part of a mapping splits it.
        m.map(pm(0x8000_0000, 2 * G, 0x10 * G));
        m.map(pm(0x8000_0000 + G, G, 5 * G));
        assert_eq!(m.canonical_addr(0x8000_0000 + G + 4), 0x7000_0004);
        assert_eq!(m.canonical_addr(0x8000_0004), 0x8000_0004);
    }

    #[test]
    fn small_granules_and_hostile_input() {
        // 4 KiB-aligned aliases use 4 KiB granules.
        let m = AliasMap::from_mappings([pm(0x1000, 0x1000, 0x3000), pm(0x9000, 0x2000, 0x3000)]);
        assert_eq!(m.granule(), 0x1000);
        assert_eq!(m.canonical_addr(0x9010), 0x1010);
        assert_eq!(m.canonical_addr(0xa010), 0xa010);
        // Huge lengths and addresses near the top do not panic.
        let mut v = Vec::new();
        m.canonical(u64::MAX - 4, 100, &mut v);
        m.canonical(0, u64::MAX, &mut v);
        let top = (u64::MAX >> 12 << 12) - 0x1000;
        let m2 = AliasMap::from_mappings([pm(top, 0x1000, 0), pm(0x1000, 0x1000, 0)]);
        assert_eq!(m2.canonical_addr(top + 4), 0x1004);
        m2.canonical(top, 0x1000, &mut v);
        let m3 = AliasMap::from_mappings([pm(u64::MAX - 4, 0x1000, 0), pm(0x1000, 0x1000, 0)]);
        assert!(m3.is_identity());
    }
}
