//! Cache of decoded indirect register tables, keyed by (guest address, register file, contents).
//!
//! 92-94% of table uses point at persistent objects and 1.9-2.5k distinct tables are used per
//! frame (K3 §2, E3 §2). Addresses can be reused for new contents (ref-counted state blocks,
//! K3 §2), so contents are part of the key: a table is always read at scan time; a hit requires
//! the exact same dwords at the same address as a cached entry (a full comparison, stronger than
//! a hash). The XXH3-64 content hash is computed once per new entry and, with the address,
//! identifies the table. What is cached is the decoding: offset normalisation, NOP / sentinel
//! filtering and the set of state groups the table touches.

use psvi_pm4::regs::{self, RegSpace};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// A small multiplicative hasher for integer keys (deterministic).
#[derive(Default, Clone, Copy)]
pub struct IntHasher(u64);

impl Hasher for IntHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v));
    }
}

pub type IntMap<K, V> = HashMap<K, V, BuildHasherDefault<IntHasher>>;

/// One decoded table: `len` (offset, value) writes from `start` in the pair arena.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub addr: u64,
    /// The register file the table was decoded for (NOP-register filtering depends on it).
    pub space: RegSpace,
    /// XXH3-64 of the table's bytes (little-endian dwords).
    pub hash: u64,
    raw_start: u32,
    raw_len: u32,
    pub start: u32,
    pub len: u32,
    /// Entries skipped (sentinel / NOP register) and beyond the register file.
    pub skipped: u32,
    pub out_of_range: u32,
    /// Bit mask of the state groups the table writes.
    pub groups: u16,
    /// Writes to registers outside every group (user data, user config outside the window).
    pub ungrouped: u32,
    /// The registers written, as (bitset word, mask) pairs in the mask arena.
    pub masks_start: u32,
    pub masks_len: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    Hit,
    /// Not cached; `changed`: the address held other contents before.
    Miss {
        changed: bool,
    },
}

pub struct TableCache {
    by_addr: IntMap<u64, Vec<u32>>,
    entries: Vec<Entry>,
    raw_arena: Vec<u32>,
    /// Decoded writes of all cached tables.
    pub pairs: Vec<(u32, u32)>,
    /// Written-register bitset words of all cached tables.
    pub masks: Vec<(u32, u64)>,
    /// Raw table dwords of the current lookup (filled by the caller).
    pub raw: Vec<u32>,
    bytes: Vec<u8>,
    max_entries: usize,
    max_pairs: usize,
}

impl TableCache {
    pub fn new(max_entries: usize, max_pairs: usize) -> Self {
        Self {
            by_addr: IntMap::default(),
            entries: Vec::new(),
            raw_arena: Vec::new(),
            pairs: Vec::new(),
            masks: Vec::new(),
            raw: Vec::new(),
            bytes: Vec::new(),
            max_entries,
            max_pairs,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn raw_hash(&mut self) -> u64 {
        self.bytes.clear();
        for d in &self.raw {
            self.bytes.extend_from_slice(&d.to_le_bytes());
        }
        xxhash_rust::xxh3::xxh3_64(&self.bytes)
    }

    /// Looks up (or decodes and inserts) the table at `addr` whose dwords are in `self.raw`.
    /// `group_of(offset)` gives a register's group index (0xff: none). Returns the entry, how
    /// the lookup went, and whether the cache had to be reset first.
    pub fn lookup(
        &mut self,
        space: RegSpace,
        addr: u64,
        group_of: impl Fn(u32) -> u8,
    ) -> (Entry, Lookup, bool) {
        let mut changed = false;
        if let Some(ids) = self.by_addr.get(&addr) {
            for &i in ids.iter().rev() {
                let e = self.entries[i as usize];
                let r = &self.raw_arena[e.raw_start as usize..(e.raw_start + e.raw_len) as usize];
                if e.space == space && *r == *self.raw {
                    return (e, Lookup::Hit, false);
                }
            }
            changed = true;
        }
        let mut reset = false;
        if self.entries.len() >= self.max_entries
            || self.pairs.len() + self.raw.len() / 2 > self.max_pairs
            || self.raw_arena.len() + self.raw.len() > 2 * self.max_pairs
        {
            self.by_addr.clear();
            self.entries.clear();
            self.raw_arena.clear();
            self.pairs.clear();
            self.masks.clear();
            reset = true;
        }
        let hash = self.raw_hash();
        let start = self.pairs.len() as u32;
        let raw_start = self.raw_arena.len() as u32;
        self.raw_arena.extend_from_slice(&self.raw);
        let (mut skipped, mut out_of_range, mut groups, mut ungrouped) = (0, 0, 0u16, 0);
        for pair in self.raw.chunks_exact(2) {
            let raw = pair[0];
            let o = regs::normalize_offset(raw);
            if raw == u32::MAX || o == space.nop_offset() {
                skipped += 1;
            } else if (o as usize) < space.size() {
                self.pairs.push((o, pair[1]));
                match group_of(o) {
                    0xff => ungrouped += 1,
                    g => groups |= 1 << g,
                }
            } else {
                out_of_range += 1;
            }
        }
        let masks_start = self.masks.len() as u32;
        for &(o, _) in &self.pairs[start as usize..] {
            let (w, m) = (o / 64, 1u64 << (o % 64));
            match self.masks[masks_start as usize..]
                .iter_mut()
                .find(|(x, _)| *x == w)
            {
                Some((_, bits)) => *bits |= m,
                None => self.masks.push((w, m)),
            }
        }
        let e = Entry {
            addr,
            space,
            hash,
            raw_start,
            raw_len: self.raw.len() as u32,
            start,
            len: self.pairs.len() as u32 - start,
            skipped,
            out_of_range,
            groups,
            ungrouped,
            masks_start,
            masks_len: self.masks.len() as u32 - masks_start,
        };
        let id = self.entries.len() as u32;
        self.entries.push(e);
        let ids = self.by_addr.entry(addr).or_default();
        if ids.len() >= 8 {
            ids.remove(0);
        }
        ids.push(id);
        (e, Lookup::Miss { changed }, reset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hits_need_equal_contents_at_the_same_address() {
        let mut c = TableCache::new(4, 1 << 10);
        let g = |o: u32| if o < 0x10 { 0 } else { 0xff };
        c.raw = vec![1, 10, 0x2000_0002, 20, u32::MAX, 0, 0x5000, 1];
        let (e, how, _) = c.lookup(RegSpace::Context, 0x100, g);
        assert_eq!(how, Lookup::Miss { changed: false });
        assert_eq!((e.len, e.skipped, e.out_of_range, e.groups), (2, 1, 1, 1));
        assert_eq!(&c.pairs[e.start as usize..][..2], &[(1, 10), (2, 20)]);
        assert_eq!(c.lookup(RegSpace::Context, 0x100, g).1, Lookup::Hit);
        // Same contents elsewhere: a different table.
        assert_eq!(
            c.lookup(RegSpace::Context, 0x200, g).1,
            Lookup::Miss { changed: false }
        );
        // New contents at the same address.
        c.raw[1] = 11;
        let (e2, how, _) = c.lookup(RegSpace::Context, 0x100, g);
        assert_eq!(how, Lookup::Miss { changed: true });
        assert_ne!(e2.hash, e.hash);
        // The old contents are still cached.
        c.raw[1] = 10;
        assert_eq!(c.lookup(RegSpace::Context, 0x100, g).1, Lookup::Hit);
        // The same bytes as an SH table: another entry (0x...DB is the context NOP register).
        assert_eq!(
            c.lookup(RegSpace::Sh, 0x100, g).1,
            Lookup::Miss { changed: true }
        );
        // Budget: the fifth entry resets the cache.
        c.raw[1] = 13;
        let (_, _, reset) = c.lookup(RegSpace::Context, 0x100, g);
        assert!(reset);
        assert_eq!(c.len(), 1);
    }
}
