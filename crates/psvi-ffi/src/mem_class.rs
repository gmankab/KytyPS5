//! Guest memory classes by owner and use, from the emulator's census of direct-memory mappings
//! (interface v5, `psvi_ffi_phys_census`: guest address, length, direct-memory offset, PS5
//! protection, memory type) and the mapping operations it brackets (mem events 4 / 5).
//!
//! The class that matters for the CPU-write source: **CPU-written memory the GPU cannot write**.
//! A mapping without `PROT_GPU_WRITE` (0x20) cannot be written by the PS5's GPU (shaders, the
//! command processor and DMA go through the GPU's page tables); when no other mapping of the same
//! direct memory has it either, no GPU-side copy of those bytes (the arena, the texture cache)
//! can ever hold anything but what the CPU wrote. Such pages may leave the fault path and be
//! followed by content (`psvi_coherence::vprotect::ProtectTracker::demote`): a CPU write of
//! identical bytes changes nothing any copy holds.
//!
//! **Exactness of the census.** The census is taken a few times per run (the emulator's frames
//! 1, 30 and every 600), on its suspend-point thread, while other threads may be changing
//! mappings. A mapping is trusted only when no operation over its guest range, nor over any
//! other mapping of the same direct memory, ended after the census before the latest one was
//! delivered, and none is open: census N starts after census N-1 was delivered (one thread),
//! so it reflects every operation that ended before that delivery. A new alias created later is
//! not in the memory identity the renderer uses (it is built from the same census) until a
//! census lists it, and that census is applied here first (the FFI call hands it to the write
//! source before the renderer can read it).
//!
//! Classes for the diagnostics ([`Class`]): by the protection of the mapping holding the
//! address; memory no census entry holds (flexible and private memory, mappings newer than the
//! census) is [`Class::Unknown`].

use std::collections::BTreeMap;
use std::ops::Range;

/// PS5 protection bits (kyty src/kernel/memory.cpp).
pub const PROT_GPU_READ: u32 = 0x10;
pub const PROT_GPU_WRITE: u32 = 0x20;

/// The use of guest memory by its mapping's protection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    /// Not in the census (private / flexible memory, or mapped after the census).
    Unknown = 0,
    /// Direct memory without GPU access.
    CpuOnly = 1,
    /// GPU read, no GPU write.
    GpuRead = 2,
    /// GPU write.
    GpuWrite = 3,
}

impl Class {
    pub const ALL: [Class; 4] = [Class::Unknown, Class::CpuOnly, Class::GpuRead, Class::GpuWrite];

    pub fn name(self) -> &'static str {
        match self {
            Class::Unknown => "unknown",
            Class::CpuOnly => "cpu_only",
            Class::GpuRead => "gpu_ro",
            Class::GpuWrite => "gpu_rw",
        }
    }

    fn of(prot: u32) -> Self {
        if prot & PROT_GPU_WRITE != 0 {
            Class::GpuWrite
        } else if prot & PROT_GPU_READ != 0 {
            Class::GpuRead
        } else {
            Class::CpuOnly
        }
    }
}

/// One census mapping.
#[derive(Clone, Debug)]
struct Map {
    va: u64,
    end: u64,
    prot: u32,
    memory_type: u32,
    /// No mapping of this direct memory (this one included) has GPU write.
    gpu_never_writes: bool,
    /// Other mappings of overlapping direct memory (indices into `maps`).
    aliases: Vec<u32>,
}

/// The census and the operations since (see the module docs).
#[derive(Debug, Default)]
pub struct MemClasses {
    maps: Vec<Map>,
    /// Censuses received.
    gens: u64,
    /// Operations ended so far, and that count at the previous and the latest census delivery.
    ends: u64,
    ends_prev: u64,
    ends_latest: u64,
    /// Guest ranges of ended operations with the count at their end: disjoint, by start.
    last_end: BTreeMap<u64, (u64, u64)>,
    /// Operations begun and not ended.
    open: Vec<Range<u64>>,
}

impl MemClasses {
    pub fn new() -> Self {
        Self::default()
    }

    /// Censuses received.
    pub fn generations(&self) -> u64 {
        self.gens
    }

    pub fn mappings(&self) -> usize {
        self.maps.len()
    }

    /// A new census (replaces the previous one): `(va, len, phys, prot, memory_type)`.
    pub fn census(&mut self, ranges: impl IntoIterator<Item = (u64, u64, u64, u32, u32)>) {
        let mut maps: Vec<(Map, u64)> = ranges
            .into_iter()
            .filter(|r| r.1 != 0)
            .map(|(va, len, phys, prot, memory_type)| {
                (
                    Map {
                        va,
                        end: va.saturating_add(len),
                        prot,
                        memory_type,
                        gpu_never_writes: prot & PROT_GPU_WRITE == 0,
                        aliases: Vec::new(),
                    },
                    phys,
                )
            })
            .collect();
        maps.sort_by_key(|(m, _)| m.va);
        // Aliases: mappings whose direct-memory ranges overlap (a sweep in direct-memory order).
        let mut by_phys: Vec<(u64, u64, u32)> = maps
            .iter()
            .enumerate()
            .map(|(i, (m, p))| (*p, p.saturating_add(m.end - m.va), i as u32))
            .collect();
        by_phys.sort_unstable();
        let mut active: Vec<(u64, u32)> = Vec::new(); // (phys end, index)
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for &(lo, hi, i) in &by_phys {
            active.retain(|&(e, _)| e > lo);
            for &(_, j) in &active {
                pairs.push((i, j));
            }
            active.push((hi, i));
        }
        for (i, j) in pairs {
            let (i, j) = (i as usize, j as usize);
            maps[i].0.aliases.push(j as u32);
            maps[j].0.aliases.push(i as u32);
        }
        let never: Vec<bool> = (0..maps.len())
            .map(|i| {
                maps[i].0.gpu_never_writes
                    && maps[i].0.aliases.iter().all(|&j| maps[j as usize].0.gpu_never_writes)
            })
            .collect();
        for (m, n) in maps.iter_mut().zip(never) {
            m.0.gpu_never_writes = n;
        }
        self.maps = maps.into_iter().map(|(m, _)| m).collect();
        self.gens += 1;
        self.ends_prev = self.ends_latest;
        self.ends_latest = self.ends;
        // Ends at or before the previous delivery can never make a mapping untrusted again.
        let keep = self.ends_prev;
        self.last_end.retain(|_, (_, c)| *c > keep);
    }

    /// A mapping or protection change of `range` begins (mem event 4).
    pub fn op_begin(&mut self, range: Range<u64>) {
        self.open.push(range);
    }

    /// The change of `range` ended (mem event 5).
    pub fn op_end(&mut self, range: Range<u64>) {
        if let Some(i) = self.open.iter().rposition(|r| *r == range) {
            self.open.swap_remove(i);
        }
        self.ends += 1;
        let (lo, hi) = (range.start, range.end);
        if hi <= lo {
            return;
        }
        let hit: Vec<(u64, (u64, u64))> = self
            .last_end
            .range(..hi)
            .rev()
            .take_while(|(_, (h, _))| *h > lo)
            .map(|(l, v)| (*l, *v))
            .collect();
        for (l, (h, c)) in hit {
            self.last_end.remove(&l);
            if l < lo {
                self.last_end.insert(l, (lo, c));
            }
            if h > hi {
                self.last_end.insert(hi, (h, c));
            }
        }
        self.last_end.insert(lo, (hi, self.ends));
    }

    /// No operation over `r` is open, and every one over it ended before the previous census
    /// was delivered.
    fn quiet(&self, r: &Range<u64>) -> bool {
        if self.open.iter().any(|o| o.start < r.end && r.start < o.end) {
            return false;
        }
        self.last_end
            .range(..r.end)
            .rev()
            .take_while(|(_, (h, _))| *h > r.start)
            .all(|(_, (_, c))| *c <= self.ends_prev)
    }

    /// Index of the census mapping holding `addr`.
    fn find(&self, addr: u64) -> Option<usize> {
        let i = self.maps.partition_point(|m| m.va <= addr).checked_sub(1)?;
        (addr < self.maps[i].end).then_some(i)
    }

    /// The class of the memory at `addr` (diagnostics).
    pub fn class(&self, addr: u64) -> Class {
        self.find(addr).map_or(Class::Unknown, |i| Class::of(self.maps[i].prot))
    }

    /// The census memory type at `addr` (diagnostics; `None` outside the census).
    pub fn memory_type(&self, addr: u64) -> Option<u32> {
        self.find(addr).map(|i| self.maps[i].memory_type)
    }

    /// Can the CPU-write source follow the page at `addr` by content instead of by faults? True
    /// only when a trusted census (module docs) says no mapping of its direct memory has GPU
    /// write: then no GPU-side copy of the page can hold other bytes than the CPU wrote.
    pub fn gpu_never_writes(&self, addr: u64) -> bool {
        if self.gens < 2 {
            return false;
        }
        let Some(i) = self.find(addr) else {
            return false;
        };
        let m = &self.maps[i];
        m.gpu_never_writes
            && self.quiet(&(m.va..m.end))
            && m.aliases.iter().all(|&j| {
                let a = &self.maps[j as usize];
                self.quiet(&(a.va..a.end))
            })
    }

    /// Why [`Self::gpu_never_writes`] is false for `addr` (diagnostics): 0 it is true,
    /// 1 no trusted census yet / not in the census, 2 GPU-writable (itself or an alias),
    /// 3 an operation over it or an alias is open or too recent.
    pub fn why_not(&self, addr: u64) -> u8 {
        if self.gens < 2 {
            return 1;
        }
        let Some(i) = self.find(addr) else {
            return 1;
        };
        if !self.maps[i].gpu_never_writes {
            return 2;
        }
        if self.gpu_never_writes(addr) { 0 } else { 3 }
    }

    /// Guest ranges of the other mappings of the direct memory that `range` maps (the census'
    /// mappings overlapping `range` and their aliases, minus those): an operation over `range`
    /// may change what the GPU can write there.
    pub fn alias_ranges(&self, range: &Range<u64>) -> Vec<Range<u64>> {
        let mut out = Vec::new();
        let mut i = self.maps.partition_point(|m| m.end <= range.start);
        while i < self.maps.len() && self.maps[i].va < range.end {
            for &j in &self.maps[i].aliases {
                let a = &self.maps[j as usize];
                if !(a.va < range.end && range.start < a.end) {
                    out.push(a.va..a.end);
                }
            }
            i += 1;
        }
        out.sort_by_key(|r| r.start);
        out.dedup();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RO: u32 = 0x3 | PROT_GPU_READ; // CPU RW + GPU read
    const RW: u32 = 0x3 | PROT_GPU_READ | PROT_GPU_WRITE;

    fn two(c: &mut MemClasses, v: &[(u64, u64, u64, u32, u32)]) {
        c.census(v.iter().copied());
        c.census(v.iter().copied());
    }

    #[test]
    fn classes_by_protection() {
        let mut c = MemClasses::new();
        two(&mut c, &[(0x1000_0000, 0x10000, 0, RO, 3), (0x2000_0000, 0x10000, 0x10000, RW, 1), (0x3000_0000, 0x1000, 0x20000, 0x3, 0)]);
        assert_eq!(c.class(0x1000_8000), Class::GpuRead);
        assert_eq!(c.class(0x2000_0000), Class::GpuWrite);
        assert_eq!(c.class(0x3000_0000), Class::CpuOnly);
        assert_eq!(c.class(0x3000_1000), Class::Unknown);
        assert_eq!(c.memory_type(0x1000_0000), Some(3));
        assert!(c.gpu_never_writes(0x1000_8000));
        assert!(!c.gpu_never_writes(0x2000_0000));
        assert!(c.gpu_never_writes(0x3000_0000), "no GPU access at all");
        assert!(!c.gpu_never_writes(0x3000_1000), "outside the census");
        assert_eq!(c.why_not(0x2000_0000), 2);
    }

    #[test]
    fn one_census_is_not_trusted() {
        let mut c = MemClasses::new();
        c.census([(0x1000_0000, 0x10000, 0, RO, 0)]);
        assert!(!c.gpu_never_writes(0x1000_0000));
        assert_eq!(c.why_not(0x1000_0000), 1);
        c.census([(0x1000_0000, 0x10000, 0, RO, 0)]);
        assert!(c.gpu_never_writes(0x1000_0000));
    }

    /// A GPU-writable mapping of the same direct memory makes the read-only one ineligible.
    #[test]
    fn a_gpu_writable_alias_counts() {
        let mut c = MemClasses::new();
        two(&mut c, &[(0x1000_0000, 0x10000, 0x40000, RO, 0), (0x5000_0000, 0x4000, 0x48000, RW, 0), (0x6000_0000, 0x4000, 0x50000, RO, 0)]);
        assert!(!c.gpu_never_writes(0x1000_0000));
        assert_eq!(c.why_not(0x1000_0000), 2);
        assert!(c.gpu_never_writes(0x6000_0000));
        assert_eq!(c.alias_ranges(&(0x1000_0000..0x1000_1000)), vec![0x5000_0000..0x5000_4000]);
        assert_eq!(c.alias_ranges(&(0x5000_0000..0x5000_1000)), vec![0x1000_0000..0x1001_0000]);
        assert!(c.alias_ranges(&(0x6000_0000..0x6000_1000)).is_empty());
    }

    /// Operations: open ones and ones that ended after the previous census delivery make the
    /// mapping (and its aliases) untrusted until two more censuses.
    #[test]
    fn operations_need_two_censuses() {
        let mut c = MemClasses::new();
        let v = [(0x1000_0000u64, 0x10000u64, 0u64, RO, 0u32), (0x7000_0000, 0x10000, 0, RO, 0)];
        two(&mut c, &v);
        assert!(c.gpu_never_writes(0x1000_0000) && c.gpu_never_writes(0x7000_0000));
        c.op_begin(0x1000_4000..0x1000_5000);
        assert!(!c.gpu_never_writes(0x1000_0000), "open");
        assert!(!c.gpu_never_writes(0x7000_0000), "an alias is open");
        assert_eq!(c.why_not(0x7000_0000), 3);
        c.op_end(0x1000_4000..0x1000_5000);
        assert!(!c.gpu_never_writes(0x1000_0000), "ended after the previous delivery");
        c.census(v);
        assert!(!c.gpu_never_writes(0x1000_0000), "the census may have run during it");
        c.census(v);
        assert!(c.gpu_never_writes(0x1000_0000));
        assert!(c.gpu_never_writes(0x7000_0000));
        // Operations elsewhere do not matter.
        c.op_begin(0x9000_0000..0x9001_0000);
        c.op_end(0x9000_0000..0x9001_0000);
        assert!(c.gpu_never_writes(0x1000_0000));
    }
}
