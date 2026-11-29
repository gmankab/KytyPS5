//! Slot-word buffers as ranges of one device buffer (a [`SlotStore`] that needs no device).
//!
//! The reference gives every view its own buffer with room for the table to double
//! (`SlotBuffer`, imageHeap.cpp:267-275). Here views get ranges of one arena whose device address
//! is fixed, so the mirror can hand out slot addresses on the resolve thread without touching
//! Vulkan. Ranges are freed only after the GPU completed the batch that retired them
//! ([`crate::mirror::Mirror::gpu_completed`]).

use std::collections::BTreeMap;

use crate::mirror::{SlotBuffer, SlotStore};

/// Alignment of a view's range (bytes).
pub const ALIGN: u64 = 256;

/// First-fit allocator over `[base, base + size)` device addresses.
#[derive(Debug)]
pub struct SlotArena {
    base: u64,
    size: u64,
    /// Free ranges: offset -> length.
    free: BTreeMap<u64, u64>,
    next_id: u32,
    pub used: u64,
    pub peak: u64,
}

impl SlotArena {
    pub fn new(base: u64, size: u64) -> Self {
        let mut free = BTreeMap::new();
        if size != 0 {
            free.insert(0, size);
        }
        Self {
            base,
            size,
            free,
            next_id: 1,
            used: 0,
            peak: 0,
        }
    }

    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn size(&self) -> u64 {
        self.size
    }
}

/// Bytes of a view's range for a table: room to double while tables are small (they grow a
/// little on most frames), the exact size rounded to 64 KiB for large ones.
pub fn range_bytes(slot_bytes: u64) -> u64 {
    if slot_bytes <= 1 << 20 {
        slot_bytes.next_power_of_two().max(ALIGN)
    } else {
        slot_bytes.next_multiple_of(64 << 10)
    }
}

impl SlotStore for SlotArena {
    fn create(&mut self, bytes: u64) -> Option<SlotBuffer> {
        let want = range_bytes(bytes).next_multiple_of(ALIGN);
        let (&off, &len) = self.free.iter().find(|&(_, &len)| len >= want)?;
        self.free.remove(&off);
        if len > want {
            self.free.insert(off + want, len - want);
        }
        self.used += want;
        self.peak = self.peak.max(self.used);
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        Some(SlotBuffer {
            id,
            address: self.base + off,
            bytes: want,
        })
    }

    fn free(&mut self, b: SlotBuffer) {
        let Some(mut off) = b.address.checked_sub(self.base) else {
            return;
        };
        let mut len = b.bytes;
        if off + len > self.size {
            return;
        }
        self.used = self.used.saturating_sub(len);
        // Merge with the neighbours.
        if let Some((&po, &pl)) = self.free.range(..off).next_back()
            && po + pl == off
        {
            self.free.remove(&po);
            off = po;
            len += pl;
        }
        if let Some(&nl) = self.free.get(&(off + len)) {
            self.free.remove(&(off + len));
            len += nl;
        }
        self.free.insert(off, len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_aligned_and_merges() {
        let mut a = SlotArena::new(0x1000_0000, 1 << 24);
        let x = a.create(4 * 1024 * 1024 + 4).unwrap();
        let y = a.create(100).unwrap();
        assert_eq!(x.address % ALIGN, 0);
        assert_eq!(y.address % ALIGN, 0);
        assert!(x.bytes >= 4 * 1024 * 1024 + 4);
        assert!(y.address >= x.address + x.bytes);
        a.free(x);
        a.free(y);
        assert_eq!(a.used, 0);
        assert_eq!(a.free.len(), 1);
        assert!(a.create(1 << 24).is_some());
        assert!(a.create(4).is_none());
    }
}
