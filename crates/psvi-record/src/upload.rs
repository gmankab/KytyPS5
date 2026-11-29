//! The upload arena: one host-visible storage buffer that holds every byte the CPU hands to the
//! GPU for the ops (guest buffer copies, flattened SRTs, shader data, indices, indirect records,
//! texel data). Ops reference it by offset (absolute in the device buffer).
//!
//! Two modes:
//!
//! - **Per frame** ([`Arena::new`]): everything lives in the frame's bytes and is dropped at the
//!   next frame (the device half creates one buffer per frame). The offline harness's model.
//! - **Persistent guest copies** ([`Arena::with_regions`], ARCHITECTURE section 7, class B): the
//!   buffer is `[persistent region | frame region 0 | frame region 1]`. Guest copies are
//!   allocated once in the persistent region and kept across frames; a copy is read from guest
//!   memory again only where [`Arena::memory_changed`] reported CPU writes (re-staged through
//!   the frame region and copied in queue order, [`Arena::refresh`]), so GPU-written bytes are
//!   never overwritten from the CPU unless the CPU wrote them later. Per-frame data (SRTs,
//!   shader data, staging; guest ranges declared class A with [`Arena::set_transient_ranges`])
//!   goes to the frame region of the frame's parity (the device waits for the frame two back
//!   before rewriting it). When the persistent region runs full, the overflow goes to the frame
//!   region and the persistent region is emptied at the next frame ([`Arena::persist_epoch`]:
//!   the device waits for all submitted work first).
//!
//! Guest ranges are copied once: a later op binding a range inside an earlier copy gets the same
//! bytes, so a GPU write of one op reaches later readers of the same guest range (class C data
//! stays on the GPU). A new copy that overlaps copies of EARLIER frames retires them and takes
//! their bytes over by a queue-ordered copy ([`Arena::take_gpu_copies`]); copies of the same
//! frame keep the harness's rule (the earliest copy that contains a range serves it).

use std::collections::BTreeMap;

/// One guest copy.
#[derive(Clone, Copy, Debug)]
struct GuestCopy {
    address: u64,
    len: u64,
    offset: u64,
    /// Frame (arena generation of resets) the copy was made in.
    frame: u64,
    live: bool,
    /// In the frame region (dropped at the next frame).
    transient: bool,
}

/// A queue-ordered copy inside the arena buffer (refresh from the frame region's staging bytes,
/// or a retired copy's bytes moved into the copy that replaces it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaCopy {
    pub src: u64,
    pub dst: u64,
    pub len: u64,
}

/// Upload counters of one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaStats {
    /// Bytes of the frame region written (SRTs, shader data, staging, transient guest copies).
    pub frame_bytes: u64,
    /// New guest copies in the persistent region: count, bytes.
    pub guest_new: u64,
    pub guest_new_bytes: u64,
    /// Guest bytes read again after `memory_changed` (staged in the frame region).
    pub refreshes: u64,
    pub refresh_bytes: u64,
    /// Bytes moved on the GPU from retired copies into the copies replacing them.
    pub migrated_bytes: u64,
    pub retired: u64,
    /// Guest copies that went to the frame region because the persistent region was full.
    pub overflow_bytes: u64,
    /// Persistent-region resets (all copies dropped).
    pub resets: u64,
    /// Guest bindings served by an existing copy.
    pub shared: u64,
}

impl ArenaStats {
    /// Bytes the CPU writes into the device buffer for the frame.
    pub fn upload_bytes(&self) -> u64 {
        self.frame_bytes + self.guest_new_bytes
    }
}

/// The upload arena (CPU side; the device buffer is owned by the renderer).
#[derive(Debug, Default)]
pub struct Arena {
    /// Bytes of the open frame's region (absolute offset = [`Self::frame_base`] + index).
    pub bytes: Vec<u8>,
    pub align: u64,
    /// Frame-region bytes `[0, flushed)` are already in the device buffer.
    pub flushed: u64,
    persist_cap: u64,
    frame_cap: u64,
    half: u64,
    pnext: u64,
    frame: u64,
    copies: Vec<GuestCopy>,
    /// Copy start address -> indices into `copies` (live copies only, copy order).
    by_start: BTreeMap<u64, Vec<u32>>,
    /// Longest guest copy (bounds the interval search).
    max_len: u64,
    /// Live copies: (guest address, bytes, arena offset), in copy order.
    live: Vec<(u64, u64, u64)>,
    /// New persistent copies not yet in the device buffer: (offset, bytes).
    pending: Vec<(u64, Vec<u8>)>,
    gpu_copies: Vec<ArenaCopy>,
    /// Guest ranges reported changed, not yet re-read.
    dirty: Vec<(u64, u64)>,
    /// Class A guest ranges (copies go to the frame region), sorted.
    transient_ranges: Vec<(u64, u64)>,
    /// Bumps whenever a live copy is dropped or retired (the page table is rebuilt).
    pub generation: u64,
    /// Bumps when the persistent region is emptied.
    pub persist_epoch: u64,
    full: bool,
    pub stats: ArenaStats,
}

impl Arena {
    /// Per-frame arena (everything dropped at [`Self::reset`]).
    pub fn new(align: u64) -> Self {
        Self {
            align: align.max(16),
            ..Default::default()
        }
    }

    /// Persistent guest copies in `[0, persist_cap)`, two frame regions of `frame_cap` bytes
    /// after it (both rounded up to 64 KiB). `persist_cap == 0`: per-frame arena.
    pub fn with_regions(align: u64, persist_cap: u64, frame_cap: u64) -> Self {
        let r = |x: u64| x.next_multiple_of(64 << 10);
        let mut a = Self::new(align);
        if persist_cap > 0 {
            a.persist_cap = r(persist_cap);
            a.frame_cap = r(frame_cap.max(1 << 20));
        }
        a
    }

    /// Guest copies persist across frames.
    pub fn persistent(&self) -> bool {
        self.persist_cap > 0
    }

    /// Size of the device buffer the persistent mode needs (`None`: per-frame mode).
    pub fn capacity(&self) -> Option<u64> {
        self.persistent()
            .then(|| self.persist_cap + 2 * self.frame_cap)
    }

    /// Capacity of one frame region (`None`: per-frame mode, unbounded here).
    pub fn frame_capacity(&self) -> Option<u64> {
        self.persistent().then_some(self.frame_cap)
    }

    /// Parity of the open frame's region.
    pub fn frame_half(&self) -> u64 {
        self.half
    }

    /// Absolute offset of the open frame's region.
    pub fn frame_base(&self) -> u64 {
        if self.persistent() {
            self.persist_cap + self.half * self.frame_cap
        } else {
            0
        }
    }

    /// End of the bytes in use (absolute): offsets below it are valid arena offsets.
    pub fn end(&self) -> u64 {
        self.frame_base() + self.bytes.len() as u64
    }

    /// Length an access "the whole arena" covers.
    pub fn whole_len(&self) -> u64 {
        self.capacity().unwrap_or(self.bytes.len() as u64).max(256)
    }

    /// The range holding the frame's CPU data (offset, bytes): the open frame region, or the
    /// whole arena in per-frame mode.
    pub fn cpu_region(&self) -> (u64, u64) {
        if self.persistent() {
            (self.frame_base(), self.frame_cap)
        } else {
            (0, self.whole_len())
        }
    }

    /// Class A guest ranges (address, bytes): copies starting inside them are per frame.
    pub fn set_transient_ranges(&mut self, mut ranges: Vec<(u64, u64)>) {
        ranges.retain(|r| r.1 > 0);
        ranges.sort_unstable();
        self.transient_ranges = ranges;
    }

    fn is_transient(&self, address: u64) -> bool {
        let i = self.transient_ranges.partition_point(|r| r.0 <= address);
        i > 0 && {
            let (a, n) = self.transient_ranges[i - 1];
            address < a.saturating_add(n)
        }
    }

    /// Starts a new frame (capacity kept). Per-frame mode: everything is dropped. Persistent
    /// mode: the other frame region is used, transient copies are dropped, and a persistent
    /// region that ran full is emptied.
    pub fn reset(&mut self) {
        self.bytes.clear();
        self.flushed = 0;
        self.frame += 1;
        self.gpu_copies.clear();
        if !self.persistent() || self.full {
            if !self.live.is_empty() {
                self.generation += 1;
            }
            if self.persistent() {
                self.persist_epoch += 1;
                self.stats.resets += 1;
            }
            self.copies.clear();
            self.by_start.clear();
            self.live.clear();
            self.pending.clear();
            self.dirty.clear();
            self.max_len = 0;
            self.pnext = 0;
            self.full = false;
        } else if self.copies.iter().any(|c| c.live && c.transient) {
            for i in 0..self.copies.len() {
                if self.copies[i].live && self.copies[i].transient {
                    self.retire(i as u32);
                }
            }
            self.rebuild_live();
        }
        if self.persistent() {
            self.half ^= 1;
        }
    }

    /// Returns the open frame's counters and starts new ones.
    pub fn take_stats(&mut self) -> ArenaStats {
        let mut s = std::mem::take(&mut self.stats);
        s.frame_bytes = self.bytes.len() as u64;
        s
    }

    fn alloc_frame(&mut self, n: usize) -> u64 {
        let local = (self.bytes.len() as u64).next_multiple_of(self.align);
        let range = (n as u64).max(16);
        self.bytes.resize((local + range) as usize, 0);
        local
    }

    /// Appends `data` at an aligned offset (at least 16 bytes reserved); returns (offset, range).
    pub fn put(&mut self, data: &[u8]) -> (u64, u64) {
        let local = self.alloc_frame(data.len());
        self.bytes[local as usize..local as usize + data.len()].copy_from_slice(data);
        (self.frame_base() + local, (data.len() as u64).max(16))
    }

    /// Appends `n` zero bytes at an aligned offset and returns (offset, writable slice).
    pub fn put_zeroed(&mut self, n: usize) -> (u64, &mut [u8]) {
        let local = self.alloc_frame(n);
        let base = self.frame_base();
        (base + local, &mut self.bytes[local as usize..local as usize + n])
    }

    /// Live copies overlapping `[lo, hi)` (indices into `copies`).
    fn overlapping(&self, lo: u64, hi: u64, out: &mut Vec<u32>) {
        out.clear();
        let from = lo.saturating_sub(self.max_len);
        for (_, idx) in self.by_start.range(from..hi) {
            for &i in idx {
                let c = &self.copies[i as usize];
                if c.address < hi && lo < c.address.saturating_add(c.len) {
                    out.push(i);
                }
            }
        }
    }

    /// The earliest live copy containing `[address, address + n)`.
    fn containing_idx(&self, address: u64, n: u64) -> Option<u32> {
        let end = address.checked_add(n)?;
        let lo = address.saturating_sub(self.max_len);
        let mut best: Option<u32> = None;
        for (_, idx) in self.by_start.range(lo..=address) {
            for &i in idx {
                let c = &self.copies[i as usize];
                if address >= c.address
                    && end <= c.address.saturating_add(c.len)
                    && best.is_none_or(|b| i < b)
                {
                    best = Some(i);
                }
            }
        }
        best
    }

    fn retire(&mut self, i: u32) {
        let c = &mut self.copies[i as usize];
        if !c.live {
            return;
        }
        c.live = false;
        let a = c.address;
        if let Some(v) = self.by_start.get_mut(&a) {
            v.retain(|&x| x != i);
            if v.is_empty() {
                self.by_start.remove(&a);
            }
        }
        self.generation += 1;
        self.stats.retired += 1;
    }

    fn rebuild_live(&mut self) {
        self.live = self
            .copies
            .iter()
            .filter(|c| c.live)
            .map(|c| (c.address, c.len, c.offset))
            .collect();
    }

    /// Copies guest bytes once: a range inside an earlier copied range shares its bytes.
    /// Returns (offset, bytes, shared).
    pub fn put_guest(&mut self, address: u64, data: &[u8]) -> (u64, u64, bool) {
        let n = data.len() as u64;
        if let Some(i) = self.containing_idx(address, n) {
            let c = self.copies[i as usize];
            let off = c.offset + (address - c.address);
            self.stats.shared += 1;
            return (off, n.max(16).min(self.end().max(off) - off), true);
        }
        let range = n.max(16);
        let mut transient = !self.persistent() || self.is_transient(address);
        let mut off = 0;
        if !transient {
            off = self.pnext.next_multiple_of(self.align);
            if off + range > self.persist_cap {
                self.full = true;
                self.stats.overflow_bytes += n;
                transient = true;
            }
        }
        if transient {
            off = self.put(data).0;
        } else {
            self.pnext = off + range;
            self.pending.push((off, data.to_vec()));
            self.stats.guest_new += 1;
            self.stats.guest_new_bytes += n;
        }
        // Copies of earlier frames overlapping the new one: their bytes move over (GPU writes
        // included), then they retire (latest first, so the earliest copy's bytes win where
        // earlier copies overlap each other: the rule that served them).
        if self.persistent() {
            let mut ov = Vec::new();
            self.overlapping(address, address.saturating_add(n), &mut ov);
            ov.retain(|&i| self.copies[i as usize].frame != self.frame);
            ov.sort_unstable();
            for &i in ov.iter().rev() {
                let c = self.copies[i as usize];
                let lo = c.address.max(address);
                let hi = c.address.saturating_add(c.len).min(address + n);
                if hi > lo {
                    self.gpu_copies.push(ArenaCopy {
                        src: c.offset + (lo - c.address),
                        dst: off + (lo - address),
                        len: hi - lo,
                    });
                    self.stats.migrated_bytes += hi - lo;
                }
                self.retire(i);
            }
            if !ov.is_empty() {
                self.rebuild_live();
            }
        }
        let idx = self.copies.len() as u32;
        self.copies.push(GuestCopy {
            address,
            len: n,
            offset: off,
            frame: self.frame,
            live: true,
            transient,
        });
        self.by_start.entry(address).or_default().push(idx);
        self.live.push((address, n, off));
        self.max_len = self.max_len.max(n);
        (off, range, false)
    }

    /// The live guest copies: (guest address, bytes, arena offset), in copy order.
    pub fn guest_copies(&self) -> &[(u64, u64, u64)] {
        &self.live
    }

    /// Arena offset of a guest range that is already in the arena.
    pub fn find_guest(&self, address: u64, len: u64) -> Option<u64> {
        self.containing_idx(address, len).map(|i| {
            let c = &self.copies[i as usize];
            c.offset + (address - c.address)
        })
    }

    /// Guest memory `[lo, hi)` was written by the CPU: copies over it are read again at the
    /// next [`Self::refresh`]. Ranges no copy overlaps are ignored.
    pub fn memory_changed(&mut self, lo: u64, hi: u64) {
        if hi <= lo || self.live.is_empty() {
            return;
        }
        let mut ov = Vec::new();
        self.overlapping(lo, hi, &mut ov);
        if !ov.is_empty() {
            self.dirty.push((lo, hi));
        }
    }

    /// Changed ranges are waiting for [`Self::refresh`].
    pub fn has_dirty(&self) -> bool {
        !self.dirty.is_empty()
    }

    /// Reads the changed parts of every live copy again (staged in the frame region, copied
    /// into the copy in queue order: [`Self::take_gpu_copies`]). Returns the bytes re-read.
    pub fn refresh(&mut self, mut read: impl FnMut(u64, &mut [u8]) -> bool) -> u64 {
        if self.dirty.is_empty() {
            return 0;
        }
        let mut d = std::mem::take(&mut self.dirty);
        d.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(d.len());
        for (lo, hi) in d {
            match merged.last_mut() {
                Some((_, h)) if lo <= *h => *h = (*h).max(hi),
                _ => merged.push((lo, hi)),
            }
        }
        let mut ov = Vec::new();
        let mut data = Vec::new();
        let mut total = 0;
        for (lo, hi) in merged {
            self.overlapping(lo, hi, &mut ov);
            for &i in &ov {
                let c = self.copies[i as usize];
                let a = c.address.max(lo);
                let b = c.address.saturating_add(c.len).min(hi);
                if b <= a {
                    continue;
                }
                data.clear();
                data.resize((b - a) as usize, 0);
                if !read(a, &mut data) {
                    continue;
                }
                let (src, _) = self.put(&data);
                self.gpu_copies.push(ArenaCopy {
                    src,
                    dst: c.offset + (a - c.address),
                    len: b - a,
                });
                self.stats.refreshes += 1;
                self.stats.refresh_bytes += b - a;
                total += b - a;
            }
        }
        total
    }

    /// Queue-ordered copies inside the arena queued since the last call (refreshes,
    /// migrations): the renderer records them before the next op.
    pub fn take_gpu_copies(&mut self) -> Vec<ArenaCopy> {
        std::mem::take(&mut self.gpu_copies)
    }

    /// New persistent copies to write into the device buffer: (offset, bytes). Persistent
    /// space is never reused while it may be in flight, so they are written directly.
    pub fn take_pending(&mut self) -> Vec<(u64, Vec<u8>)> {
        std::mem::take(&mut self.pending)
    }

    /// Marks everything written (dry runs without a device).
    pub fn mark_uploaded(&mut self) {
        self.flushed = self.bytes.len() as u64;
        self.pending.clear();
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
            if n > cap || self.containing_idx(a, n).is_some() {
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

    /// Frame-region bytes not yet written to the device buffer: (absolute offset, bytes);
    /// marks them flushed.
    pub fn take_unflushed(&mut self) -> (u64, &[u8]) {
        let s = self.flushed as usize;
        self.flushed = self.bytes.len() as u64;
        (self.frame_base() + s as u64, &self.bytes[s..])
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
        a.reset();
        assert_eq!(a.find_guest(0x1020, 8), None);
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

    const P: u64 = 1 << 20;

    #[test]
    fn persistent_copies_survive_frames_and_frame_bytes_alternate() {
        let mut a = Arena::with_regions(256, P, P);
        let (g, _, _) = a.put_guest(0x1000, &[1u8; 64]);
        assert!(g < P);
        let (t, _) = a.put(&[9; 8]);
        assert_eq!(t, P);
        assert_eq!(a.take_pending().len(), 1);
        let s = a.take_stats();
        assert_eq!((s.guest_new_bytes, s.frame_bytes), (64, 16));
        a.reset();
        // Same guest range next frame: no upload, same offset; frame bytes in the other half.
        let (g2, _, shared) = a.put_guest(0x1000, &[1u8; 64]);
        assert!(shared);
        assert_eq!(g2, g);
        assert_eq!(a.put(&[9; 8]).0, 2 * P);
        assert!(a.take_pending().is_empty());
        assert_eq!(a.take_stats().guest_new_bytes, 0);
        a.reset();
        assert_eq!(a.put(&[9; 8]).0, P);
    }

    #[test]
    fn changed_memory_is_staged_and_copied_in_queue_order() {
        let mut a = Arena::with_regions(256, P, P);
        let (g, _, _) = a.put_guest(0x1000, &[1u8; 0x2000]);
        a.reset();
        // Outside every copy: ignored.
        a.memory_changed(0x8000, 0x9000);
        assert!(!a.has_dirty());
        a.memory_changed(0x1800, 0x1900);
        a.memory_changed(0x0, 0x1010);
        let n = a.refresh(|_, out| {
            out.fill(7);
            true
        });
        assert_eq!(n, 0x100 + 0x10);
        let c = a.take_gpu_copies();
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].dst, g);
        assert_eq!(c[0].len, 0x10);
        assert_eq!(c[1].dst, g + 0x800);
        assert!(c.iter().all(|x| x.src >= 2 * P));
        assert_eq!(a.bytes[(c[1].src - 2 * P) as usize], 7);
    }

    #[test]
    fn a_larger_copy_takes_over_copies_of_earlier_frames_only() {
        let mut a = Arena::with_regions(256, P, P);
        let (o1, _, _) = a.put_guest(0x1000, &[1u8; 64]);
        // Same frame: the harness's rule (two copies, no migration).
        let (o2, _, _) = a.put_guest(0x0ff0, &[2u8; 128]);
        assert!(a.take_gpu_copies().is_empty());
        assert_eq!(a.guest_copies().len(), 2);
        a.reset();
        let g0 = a.generation;
        let (o3, _, s) = a.put_guest(0x0f00, &[3u8; 0x400]);
        assert!(!s);
        let c = a.take_gpu_copies();
        // Latest first, earliest last (its bytes win where both overlap).
        assert_eq!(
            c,
            vec![
                ArenaCopy {
                    src: o2,
                    dst: o3 + 0xf0,
                    len: 128
                },
                ArenaCopy {
                    src: o1,
                    dst: o3 + 0x100,
                    len: 64
                },
            ]
        );
        assert!(a.generation > g0);
        assert_eq!(a.guest_copies(), &[(0x0f00, 0x400, o3)]);
        assert_eq!(a.find_guest(0x1010, 4), Some(o3 + 0x110));
    }

    #[test]
    fn transient_ranges_and_overflow_use_the_frame_region() {
        let mut a = Arena::with_regions(256, 64 << 10, P);
        a.set_transient_ranges(vec![(0x10_0000, 0x1000)]);
        let (t, _, _) = a.put_guest(0x10_0010, &[1u8; 32]);
        assert!(t >= 64 << 10);
        let (p, _, _) = a.put_guest(0x2000, &[1u8; 32]);
        assert!(p < 64 << 10);
        // Larger than the persistent region: overflow, then the region is emptied next frame.
        let (o, _, _) = a.put_guest(0x9_0000, &vec![0u8; 128 << 10]);
        assert!(o >= 64 << 10);
        assert_eq!(a.take_stats().overflow_bytes, 128 << 10);
        let e = a.persist_epoch;
        a.reset();
        assert_eq!(a.persist_epoch, e + 1);
        assert!(a.guest_copies().is_empty());
    }
}
