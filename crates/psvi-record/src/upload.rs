//! The upload arena: one host-visible storage buffer per planning frame that holds every byte the
//! CPU hands to the GPU for the frame's ops (guest buffer copies, flattened SRTs, shader data,
//! indices, indirect records, texel data). Ops reference it by offset; the device buffer is
//! written before the batch that first uses a range is submitted.
//!
//! Guest ranges are copied once per arena: a later op binding a range inside an earlier copy gets
//! the same bytes, so a GPU write of one op reaches later readers of the same guest range (class
//! C data stays on the GPU within the arena's lifetime).
//!
//! Moved from the offline harness (psvi-firstpix `bind::Arena`) unchanged in behaviour; the
//! guest-copy lookup is an interval index instead of a linear scan (same answer: the earliest
//! copy that contains the range).

use std::collections::BTreeMap;

/// The per-frame upload arena (CPU side; the device buffer is owned by the renderer).
#[derive(Debug, Default)]
pub struct Arena {
    pub bytes: Vec<u8>,
    pub align: u64,
    /// Guest ranges copied so far: (address, bytes, arena offset), in copy order.
    guest: Vec<(u64, u64, u64)>,
    /// Copy start address -> indices into `guest` (copy order).
    by_start: BTreeMap<u64, Vec<u32>>,
    /// Longest guest copy (bounds the interval search).
    max_len: u64,
    /// Bytes `[0, flushed)` are already in the device buffer.
    pub flushed: u64,
}

impl Arena {
    pub fn new(align: u64) -> Self {
        Self {
            align: align.max(16),
            ..Default::default()
        }
    }

    /// Empties the arena (capacity kept): a new planning frame.
    pub fn reset(&mut self) {
        self.bytes.clear();
        self.guest.clear();
        self.by_start.clear();
        self.max_len = 0;
        self.flushed = 0;
    }

    /// Appends `data` at an aligned offset (at least 16 bytes reserved); returns (offset, range).
    pub fn put(&mut self, data: &[u8]) -> (u64, u64) {
        let off = (self.bytes.len() as u64).next_multiple_of(self.align);
        let range = (data.len() as u64).max(16);
        self.bytes.resize((off + range) as usize, 0);
        self.bytes[off as usize..off as usize + data.len()].copy_from_slice(data);
        (off, range)
    }

    /// Appends `n` zero bytes at an aligned offset and returns (offset, writable slice).
    pub fn put_zeroed(&mut self, n: usize) -> (u64, &mut [u8]) {
        let off = (self.bytes.len() as u64).next_multiple_of(self.align);
        let range = (n as u64).max(16);
        self.bytes.resize((off + range) as usize, 0);
        (off, &mut self.bytes[off as usize..off as usize + n])
    }

    /// The earliest copy containing `[address, address + n)`: (copy address, copy offset).
    fn containing(&self, address: u64, n: u64) -> Option<(u64, u64)> {
        let end = address.checked_add(n)?;
        let lo = address.saturating_sub(self.max_len);
        let mut best: Option<u32> = None;
        for (_, idx) in self.by_start.range(lo..=address) {
            for &i in idx {
                let (a, l, _) = self.guest[i as usize];
                if address >= a && end <= a.saturating_add(l) && best.is_none_or(|b| i < b) {
                    best = Some(i);
                }
            }
        }
        best.map(|i| {
            let (a, _, o) = self.guest[i as usize];
            (a, o)
        })
    }

    /// Copies guest bytes once: a range inside an earlier copied range shares its bytes.
    /// Returns (offset, bytes, shared).
    pub fn put_guest(&mut self, address: u64, data: &[u8]) -> (u64, u64, bool) {
        let n = data.len() as u64;
        if let Some((a, o)) = self.containing(address, n) {
            let off = o + (address - a);
            return (off, n.max(16).min((self.bytes.len() as u64) - off), true);
        }
        let (off, range) = self.put(data);
        self.by_start
            .entry(address)
            .or_default()
            .push(self.guest.len() as u32);
        self.guest.push((address, n, off));
        self.max_len = self.max_len.max(n);
        (off, range, false)
    }

    /// The guest copies: (guest address, bytes, arena offset).
    pub fn guest_copies(&self) -> &[(u64, u64, u64)] {
        &self.guest
    }

    /// Arena offset of a guest range that is already in the arena.
    pub fn find_guest(&self, address: u64, len: u64) -> Option<u64> {
        self.containing(address, len)
            .map(|(a, o)| o + (address - a))
    }

    /// Copies the union of guest `ranges` (address, bytes; merged where they overlap or touch,
    /// each clamped to readable memory by `readable`) before any op of a planning unit binds
    /// them, so every later binding inside one of them shares one copy: GPU writes through one
    /// binding reach every reader of the same bytes, and the page table maps each page to that
    /// copy. Ranges already inside a copy are skipped; groups over `cap` are left to the
    /// per-binding path. Returns (new copies, bytes).
    pub fn reserve_union(
        &mut self,
        ranges: &mut [(u64, u64)],
        cap: u64,
        mut readable: impl FnMut(u64, u64) -> u64,
        mut read: impl FnMut(u64, &mut [u8]) -> bool,
    ) -> (usize, u64) {
        ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for &(a, n) in ranges.iter() {
            if a == 0 || n == 0 {
                continue;
            }
            let n = readable(a, n);
            if n == 0 {
                continue;
            }
            match merged.last_mut() {
                Some((b, m)) if a <= *b + *m => *m = (*m).max(a + n - *b),
                _ => merged.push((a, n)),
            }
        }
        let (mut copies, mut bytes) = (0, 0);
        let mut data = Vec::new();
        for &(a, n) in &merged {
            if n > cap || self.containing(a, n).is_some() {
                continue;
            }
            data.clear();
            data.resize(n as usize, 0);
            if read(a, &mut data) {
                self.put_guest(a, &data);
                copies += 1;
                bytes += n;
            }
        }
        (copies, bytes)
    }

    pub fn put_words(&mut self, w: &[u32]) -> (u64, u64) {
        let (off, dst) = self.put_zeroed(w.len() * 4);
        for (d, x) in dst.chunks_exact_mut(4).zip(w) {
            d.copy_from_slice(&x.to_le_bytes());
        }
        (off, (w.len() as u64 * 4).max(16))
    }

    /// Bytes not yet written to the device buffer: (offset, bytes); marks them flushed.
    pub fn take_unflushed(&mut self) -> (u64, &[u8]) {
        let s = self.flushed as usize;
        self.flushed = self.bytes.len() as u64;
        (s as u64, &self.bytes[s..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_and_pads() {
        let mut a = Arena::new(256);
        assert_eq!(a.put(&[1, 2, 3]), (0, 16));
        assert_eq!(a.put_words(&[7; 8]), (256, 32));
        assert_eq!(&a.bytes[256..260], &7u32.to_le_bytes());
    }

    #[test]
    fn guest_copies_are_shared_by_the_earliest_container() {
        let mut a = Arena::new(16);
        let (o1, _, s1) = a.put_guest(0x1000, &[1u8; 64]);
        assert!(!s1);
        let (o2, n2, s2) = a.put_guest(0x1010, &[0u8; 16]);
        assert!(s2);
        assert_eq!(o2, o1 + 0x10);
        assert_eq!(n2, 16);
        // A larger range overlapping the first is a new copy; a range inside both resolves to
        // the earlier one.
        let (o3, _, s3) = a.put_guest(0x0ff0, &[2u8; 128]);
        assert!(!s3);
        assert_eq!(a.find_guest(0x1020, 8), Some(o1 + 0x20));
        assert_eq!(a.find_guest(0x0ff0, 8), Some(o3));
        assert_eq!(a.find_guest(0x2000, 8), None);
    }

    #[test]
    fn unflushed_tail() {
        let mut a = Arena::new(16);
        a.put(&[1; 20]);
        let (o, b) = a.take_unflushed();
        assert_eq!((o, b.len()), (0, 20));
        a.put(&[2; 4]);
        let (o, b) = a.take_unflushed();
        // Aligned start 32, 16 bytes reserved: the tail is [20, 48).
        assert_eq!((o, b.len()), (20, 28));
    }
}
