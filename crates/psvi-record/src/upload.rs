//! The upload arena: one storage buffer that holds every byte the CPU hands to the GPU for the
//! ops (guest memory, flattened SRTs, shader data, indices, indirect records, texel data). Ops
//! reference it by offset (absolute in the device buffer).
//!
//! # Guest memory: one copy, address-indexed (ARCHITECTURE section 7)
//!
//! Guest memory lives on the GPU at exactly one place: the arena keeps **extents**, disjoint
//! ranges of canonical guest addresses ([`psvi_ir::alias::AliasMap`]: aliased physical pages
//! have one identity), each contiguous in the arena and aligned to [`GRANULE`] on both sides.
//! A binding of guest range `[a, a + n)` becomes an offset into the extent that contains it; a
//! binding no extent contains creates an extent over its granules, and extents it overlaps are
//! merged into the new one: their bytes (GPU writes included) move over by a queue-ordered GPU
//! copy ([`Arena::take_gpu_copies`]) and they retire. So a GPU write through any binding is seen
//! through every other binding of the same bytes, and the page table maps every guest page to
//! its single place.
//!
//! Only granules not taken over from an older extent are read from guest memory (unreadable
//! granules are zero). Later CPU writes reach the GPU only where [`Arena::memory_changed`]
//! reports them (re-staged through the frame region and copied in queue order,
//! [`Arena::refresh`]): GPU-written bytes are never overwritten from the CPU unless the CPU
//! wrote them later.
//!
//! # Layout
//!
//! - **Persistent** ([`Arena::with_regions`]): `[extent region | frame region 0 | frame region
//!   1]`. Extents are kept across frames; their space is allocated first-fit from a free list and
//!   a retired extent's space is reused two frames later (the device waits for the frame two back
//!   before it reuses that frame's region, so nothing in flight still reads it). Per-frame data
//!   (SRTs, shader data, staging) goes to the frame region of the frame's parity.
//! - **Per frame** ([`Arena::new`]): extents live in the frame's bytes and everything is dropped
//!   at [`Arena::reset`] (the harness's model).
//!
//! When the extent region is full, the new extent goes to the frame region (counted as
//! overflow) and every extent is dropped at the next frame ([`Arena::persist_epoch`]: the device
//! waits for all submitted work first).

use std::collections::BTreeMap;
use std::sync::Arc;

use psvi_ir::alias::AliasMap;

/// Extent granule in guest and arena space (the alias map's page; a multiple of the page
/// table's 16 KiB pages, so every page-table page maps contiguous arena bytes).
pub const GRANULE: u64 = 64 << 10;
/// Requests of at least this size are rounded to [`BIG_ROUND`] (bindings that shift by a few
/// bytes from batch to batch keep landing in the same extent instead of growing it each time).
const BIG: u64 = 64 << 20;
const BIG_ROUND: u64 = 16 << 20;

/// One extent: canonical guest range `[lo, hi)` at arena offset `off`.
#[derive(Clone, Copy, Debug)]
struct Extent {
    lo: u64,
    hi: u64,
    off: u64,
    live: bool,
    /// In the frame region (dropped at the next frame).
    transient: bool,
}

/// A queue-ordered copy inside the arena buffer (refresh from the frame region's staging bytes,
/// or a retired extent's bytes moved into the extent that replaces it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaCopy {
    pub src: u64,
    pub dst: u64,
    pub len: u64,
}

/// Upload counters of one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaStats {
    /// Bytes of the frame region written (SRTs, shader data, staging, transient extents).
    pub frame_bytes: u64,
    /// New extents: count, bytes read from guest memory for them (granules not taken over).
    pub guest_new: u64,
    pub guest_new_bytes: u64,
    /// Granules of new extents that were unreadable (zero-filled), bytes.
    pub zero_bytes: u64,
    /// Guest bytes read again after `memory_changed` (staged in the frame region).
    pub refreshes: u64,
    pub refresh_bytes: u64,
    /// Bytes moved on the GPU from retired extents into the extents replacing them.
    pub migrated_bytes: u64,
    pub retired: u64,
    /// Extents that went to the frame region because the extent region was full.
    pub overflow_bytes: u64,
    /// Extent-region resets (all extents dropped).
    pub resets: u64,
    /// Guest bindings served by an existing extent.
    pub shared: u64,
    /// Bindings whose canonical ranges are not contiguous (aliased memory showing pages of
    /// several homes): kept at their guest addresses, made coherent with the homes by copies
    /// (homes into the binding before the op, a written binding back into its homes after).
    pub alias_split: u64,
    /// Bytes of those coherence copies: homes into alias-split bindings, and back.
    pub alias_sync_in_bytes: u64,
    pub alias_sync_out_bytes: u64,
    /// Extents grown in place (merges without a copy of the largest extent).
    pub grown_in_place: u64,
    /// Extents retired while ops of the open unit were prepared (hazard for page-table readers
    /// earlier in the unit; hosts reserve ahead or flush first).
    pub mid_unit_retires: u64,
}

impl ArenaStats {
    /// Bytes the CPU writes into the device buffer for the frame.
    pub fn upload_bytes(&self) -> u64 {
        self.frame_bytes + self.guest_new_bytes + self.zero_bytes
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
    frame: u64,
    extents: Vec<Extent>,
    /// Live extents by `lo` (disjoint).
    by_lo: BTreeMap<u64, u32>,
    /// Live extents: (guest address, bytes, arena offset), in creation order.
    live: Vec<(u64, u64, u64)>,
    /// Extent region: free space (offset -> bytes), the high-water mark, and space of retired
    /// extents waiting until the device passed their frame: (frame, offset, bytes).
    free: BTreeMap<u64, u64>,
    pnext: u64,
    retiring: Vec<(u64, u64, u64)>,
    /// New extent bytes not yet in the device buffer: (offset, bytes). Extent space is never
    /// reused while it may be in flight, so they are written directly.
    pending: Vec<(u64, Vec<u8>)>,
    gpu_copies: Vec<ArenaCopy>,
    /// Canonical guest ranges reported changed, not yet re-read.
    dirty: Vec<(u64, u64)>,
    /// Guest ranges re-read at the first use of every frame (class A), sorted.
    transient_ranges: Vec<(u64, u64)>,
    aliases: Option<Arc<AliasMap>>,
    /// Ops of the open unit are prepared (set by the host; see [`ArenaStats::mid_unit_retires`]).
    pub unit_open: bool,
    /// Bumps whenever a live extent is dropped or retired (the page table is rebuilt).
    pub generation: u64,
    /// Bumps when the extent region is emptied.
    pub persist_epoch: u64,
    full: bool,
    pub stats: ArenaStats,
    scratch: Vec<(u64, u64)>,
    /// Undo record of the op being prepared ([`Self::begin_op`]).
    journal: Option<Box<Journal>>,
    /// Alias-split bindings made since [`Self::take_split_writebacks`]: (guest address,
    /// bytes, written by the op).
    split_bound: Vec<(u64, u64, bool)>,
    /// Ranges [`Self::reserve_union`] left unmapped because the extent region had no room and
    /// a transient extent would have filled the frame region past 7/8, and their bytes
    /// (cumulative; the ops binding them map them, or are refused, on their own).
    pub reserve_skipped: u64,
    pub reserve_skipped_bytes: u64,
    /// Changed bytes whose re-read [`Self::refresh`] left to a later frame because the frame
    /// region had no room (cumulative).
    pub refresh_deferred_bytes: u64,
}

/// What [`Arena::rollback_op`] restores: the state at [`Arena::begin_op`] (lengths of the
/// append-only parts, the extent-region allocator, extents changed since, counters).
#[derive(Debug)]
struct Journal {
    bytes: usize,
    flushed: u64,
    extents: usize,
    pending: usize,
    gpu_copies: usize,
    split_bound: usize,
    retiring: usize,
    pnext: u64,
    full: bool,
    stats: ArenaStats,
    /// Extents that existed at the mark and changed since: their state at the mark.
    touched: Vec<(u32, Extent)>,
    /// The free list at the mark, taken at its first change.
    free: Option<BTreeMap<u64, u64>>,
}

fn round_down(x: u64, g: u64) -> u64 {
    x & !(g - 1)
}

fn round_up(x: u64, g: u64) -> u64 {
    x.checked_add(g - 1).map_or(!(g - 1), |v| v & !(g - 1))
}

impl Arena {
    /// Per-frame arena (everything dropped at [`Self::reset`]).
    pub fn new(align: u64) -> Self {
        Self {
            align: align.max(16),
            ..Default::default()
        }
    }

    /// Persistent extents in `[0, persist_cap)`, two frame regions of `frame_cap` bytes after
    /// it (both rounded up to 64 KiB). `persist_cap == 0`: per-frame arena.
    pub fn with_regions(align: u64, persist_cap: u64, frame_cap: u64) -> Self {
        let r = |x: u64| x.next_multiple_of(GRANULE);
        let mut a = Self::new(align);
        if persist_cap > 0 {
            a.persist_cap = r(persist_cap);
            a.frame_cap = r(frame_cap.max(1 << 20));
        }
        a
    }

    /// The memory identity used for keys (aliased pages under their home address).
    pub fn set_aliases(&mut self, aliases: Option<Arc<AliasMap>>) {
        let changed = match (&self.aliases, &aliases) {
            (None, None) => false,
            (Some(a), Some(b)) => a.generation() != b.generation() || !Arc::ptr_eq(a, b),
            _ => true,
        };
        self.aliases = aliases;
        if changed && !self.live.is_empty() {
            // Keys taken under another identity: start over at the next frame.
            self.full = true;
        }
    }

    pub fn aliases(&self) -> Option<&Arc<AliasMap>> {
        self.aliases.as_ref()
    }

    /// Extents persist across frames.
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

    /// Bytes of the extent region in use (live extents, retiring space included).
    pub fn extent_bytes(&self) -> u64 {
        self.live.iter().map(|e| e.1).sum()
    }

    /// High-water mark of the extent region.
    pub fn extent_high_water(&self) -> u64 {
        self.pnext
    }

    /// Class A guest ranges (address, bytes): re-read at the first use of every frame.
    pub fn set_transient_ranges(&mut self, mut ranges: Vec<(u64, u64)>) {
        ranges.retain(|r| r.1 > 0);
        ranges.sort_unstable();
        self.transient_ranges = ranges;
    }

    /// Starts a new frame (capacity kept). Per-frame mode: everything is dropped. Persistent
    /// mode: the other frame region is used, transient extents are dropped, space retired two
    /// frames ago is reused, class A ranges are re-read, and a region that ran full is emptied.
    pub fn reset(&mut self) {
        self.journal = None;
        self.bytes.clear();
        self.flushed = 0;
        self.frame += 1;
        self.gpu_copies.clear();
        self.split_bound.clear();
        if !self.persistent() || self.full {
            if !self.live.is_empty() {
                self.generation += 1;
            }
            if self.persistent() {
                self.persist_epoch += 1;
                self.stats.resets += 1;
            }
            self.extents.clear();
            self.by_lo.clear();
            self.live.clear();
            self.pending.clear();
            self.dirty.clear();
            self.free.clear();
            self.retiring.clear();
            self.pnext = 0;
            self.full = false;
        } else {
            if self.extents.iter().any(|e| e.live && e.transient) {
                for i in 0..self.extents.len() {
                    if self.extents[i].live && self.extents[i].transient {
                        self.retire(i as u32, false);
                    }
                }
                self.rebuild_live();
            }
            let f = self.frame;
            let mut k = 0;
            while k < self.retiring.len() {
                if self.retiring[k].0 + 2 <= f {
                    let (_, off, len) = self.retiring.swap_remove(k);
                    self.free_space(off, len);
                } else {
                    k += 1;
                }
            }
            let tr = self.transient_ranges.clone();
            for (a, n) in tr {
                self.memory_changed(a, a.saturating_add(n));
            }
        }
        if self.persistent() {
            self.half ^= 1;
        }
        // Extents are recreated from the extent list: drop retired entries.
        if self.extents.len() > 4 * self.live.len().max(64) {
            let live: Vec<Extent> = self.extents.iter().filter(|e| e.live).copied().collect();
            self.extents = live;
            self.by_lo = self
                .extents
                .iter()
                .enumerate()
                .map(|(i, e)| (e.lo, i as u32))
                .collect();
            self.rebuild_live();
        }
    }

    /// Returns the open frame's counters and starts new ones.
    pub fn take_stats(&mut self) -> ArenaStats {
        let mut s = std::mem::take(&mut self.stats);
        s.frame_bytes = self.bytes.len() as u64;
        s
    }

    fn alloc_frame(&mut self, n: usize, align: u64) -> u64 {
        let local = (self.bytes.len() as u64).next_multiple_of(align);
        let range = (n as u64).max(16);
        self.bytes.resize((local + range) as usize, 0);
        local
    }

    /// Appends `data` at an aligned offset (at least 16 bytes reserved); returns (offset, range).
    pub fn put(&mut self, data: &[u8]) -> (u64, u64) {
        let local = self.alloc_frame(data.len(), self.align);
        self.bytes[local as usize..local as usize + data.len()].copy_from_slice(data);
        (self.frame_base() + local, (data.len() as u64).max(16))
    }

    /// Appends `n` zero bytes at an aligned offset and returns (offset, writable slice).
    pub fn put_zeroed(&mut self, n: usize) -> (u64, &mut [u8]) {
        let local = self.alloc_frame(n, self.align);
        let base = self.frame_base();
        (base + local, &mut self.bytes[local as usize..local as usize + n])
    }

    pub fn put_words(&mut self, w: &[u32]) -> (u64, u64) {
        let (off, dst) = self.put_zeroed(w.len() * 4);
        for (d, x) in dst.chunks_exact_mut(4).zip(w) {
            d.copy_from_slice(&x.to_le_bytes());
        }
        (off, (w.len() as u64 * 4).max(16))
    }

    // ---- undo of one op ----

    /// Starts recording what the next guest bindings and frame-region writes change, so that
    /// [`Self::rollback_op`] can take them back (an op refused after it was staged). Ends with
    /// [`Self::commit_op`] or [`Self::rollback_op`]; a second call restarts the record.
    pub fn begin_op(&mut self) {
        self.journal = Some(Box::new(Journal {
            bytes: self.bytes.len(),
            flushed: self.flushed,
            extents: self.extents.len(),
            pending: self.pending.len(),
            gpu_copies: self.gpu_copies.len(),
            split_bound: self.split_bound.len(),
            retiring: self.retiring.len(),
            pnext: self.pnext,
            full: self.full,
            stats: self.stats,
            touched: Vec::new(),
            free: None,
        }));
    }

    /// Keeps everything since [`Self::begin_op`].
    pub fn commit_op(&mut self) {
        self.journal = None;
    }

    /// Frame-region bytes written since [`Self::begin_op`] (0 without a record).
    pub fn op_frame_bytes(&self) -> u64 {
        self.journal
            .as_ref()
            .map_or(0, |j| (self.bytes.len() as u64).saturating_sub(j.bytes as u64))
    }

    /// Takes back everything since [`Self::begin_op`]: frame-region bytes, extents created
    /// (transient ones in the frame region and new ones in the extent region, whose bytes were
    /// not written yet), extents merged into them (live again at their old place), queued
    /// copies and the extent-region allocator. Returns the frame-region bytes released. The
    /// page table is rebuilt (generation bump). Without a record nothing changes.
    pub fn rollback_op(&mut self) -> u64 {
        let Some(j) = self.journal.take() else {
            return 0;
        };
        let released = (self.bytes.len() as u64).saturating_sub(j.bytes as u64);
        self.bytes.truncate(j.bytes);
        self.flushed = j.flushed.min(self.bytes.len() as u64);
        self.extents.truncate(j.extents);
        for &(i, e) in j.touched.iter().rev() {
            self.extents[i as usize] = e;
        }
        self.pending.truncate(j.pending);
        self.gpu_copies.truncate(j.gpu_copies);
        self.split_bound.truncate(j.split_bound);
        self.retiring.truncate(j.retiring);
        self.pnext = j.pnext;
        if let Some(f) = j.free {
            self.free = f;
        }
        // An extent that did not fit the extent region still empties it at the next frame.
        self.full = j.full || self.stats.overflow_bytes > j.stats.overflow_bytes;
        let generation = self.generation;
        self.stats = j.stats;
        self.by_lo = self
            .extents
            .iter()
            .enumerate()
            .filter(|(_, e)| e.live)
            .map(|(i, e)| (e.lo, i as u32))
            .collect();
        self.rebuild_live();
        self.generation = generation + 1;
        released
    }

    /// Records extent `i`'s state before its first change in the open op.
    fn journal_touch(&mut self, i: u32) {
        if let Some(j) = self.journal.as_mut()
            && (i as usize) < j.extents
            && !j.touched.iter().any(|t| t.0 == i)
        {
            j.touched.push((i, self.extents[i as usize]));
        }
    }

    /// Records the free list before its first change in the open op.
    fn journal_free(&mut self) {
        if let Some(j) = self.journal.as_mut()
            && j.free.is_none()
        {
            j.free = Some(self.free.clone());
        }
    }

    // ---- extent region space ----

    fn free_space(&mut self, off: u64, len: u64) {
        self.journal_free();
        let (mut o, mut n) = (off, len);
        if let Some((&po, &pn)) = self.free.range(..o).next_back()
            && po + pn == o
        {
            self.free.remove(&po);
            o = po;
            n += pn;
        }
        if let Some(&nn) = self.free.get(&(o + n)) {
            self.free.remove(&(o + n));
            n += nn;
        }
        if o + n == self.pnext {
            self.pnext = o;
        } else {
            self.free.insert(o, n);
        }
    }

    fn alloc_extent_space(&mut self, len: u64) -> Option<u64> {
        self.journal_free();
        // Large extents go to the top (room to grow upward in place); small ones first-fit.
        if len >= BIG && self.pnext + len <= self.persist_cap {
            let o = self.pnext;
            self.pnext = o + len;
            return Some(o);
        }
        if let Some((&o, &n)) = self.free.iter().find(|(_, n)| **n >= len) {
            self.free.remove(&o);
            if n > len {
                self.free.insert(o + len, n - len);
            }
            return Some(o);
        }
        let o = self.pnext;
        (o + len <= self.persist_cap).then(|| {
            self.pnext = o + len;
            o
        })
    }

    /// Is arena space `[a, b)` free (free list or above the high-water mark)?
    fn space_free(&self, a: u64, b: u64) -> bool {
        if a >= b {
            return true;
        }
        if b > self.persist_cap {
            return false;
        }
        let mut at = a;
        while at < b {
            if at >= self.pnext {
                return true;
            }
            match self.free.range(..=at).next_back() {
                Some((&o, &n)) if o + n > at => at = o + n,
                _ => return false,
            }
        }
        true
    }

    /// Takes free space `[a, b)` (checked with [`Self::space_free`]).
    fn take_space(&mut self, a: u64, b: u64) {
        if a >= b {
            return;
        }
        self.journal_free();
        let pieces: Vec<(u64, u64)> = self
            .free
            .range(..b)
            .filter(|(o, n)| **o + **n > a)
            .map(|(o, n)| (*o, *n))
            .collect();
        for (o, n) in pieces {
            self.free.remove(&o);
            if o < a {
                self.free.insert(o, a - o);
            }
            if o + n > b {
                self.free.insert(b, o + n - b);
            }
        }
        if b > self.pnext {
            if a > self.pnext {
                self.free.insert(self.pnext, a - self.pnext);
            }
            self.pnext = b;
        }
    }

    // ---- lookups ----

    /// The live extent containing canonical `[c, c + n)`.
    fn containing(&self, c: u64, n: u64) -> Option<u32> {
        let end = c.checked_add(n.max(1))?;
        let (_, &i) = self.by_lo.range(..=c).next_back()?;
        let e = &self.extents[i as usize];
        (e.lo <= c && end <= e.hi).then_some(i)
    }

    /// Live extents overlapping canonical `[lo, hi)`.
    fn overlapping(&self, lo: u64, hi: u64, out: &mut Vec<u32>) {
        out.clear();
        if let Some((_, &i)) = self.by_lo.range(..lo).next_back()
            && self.extents[i as usize].hi > lo
        {
            out.push(i);
        }
        for (_, &i) in self.by_lo.range(lo..hi) {
            out.push(i);
        }
    }

    /// Canonical key of guest `[address, address + n)`: Some(address') when the range is one
    /// canonical range, None when it splits over several homes.
    fn canonical(&mut self, address: u64, n: u64) -> Option<u64> {
        match &self.aliases {
            Some(m) if m.may_alias(address, n) => {
                self.scratch.clear();
                m.canonical(address, n.max(1), &mut self.scratch);
                (self.scratch.len() == 1).then(|| self.scratch[0].0)
            }
            _ => Some(address),
        }
    }

    fn retire(&mut self, i: u32, reuse: bool) {
        self.journal_touch(i);
        let e = &mut self.extents[i as usize];
        if !e.live {
            return;
        }
        e.live = false;
        let (lo, off, len, transient) = (e.lo, e.off, e.hi - e.lo, e.transient);
        if self.by_lo.get(&lo) == Some(&i) {
            self.by_lo.remove(&lo);
        }
        if reuse && !transient && self.persistent() {
            self.retiring.push((self.frame, off, len));
        }
        self.generation += 1;
        self.stats.retired += 1;
        if self.unit_open {
            self.stats.mid_unit_retires += 1;
        }
    }

    fn rebuild_live(&mut self) {
        self.live = self
            .extents
            .iter()
            .filter(|e| e.live)
            .map(|e| (e.lo, e.hi - e.lo, e.off))
            .collect();
    }

    /// The arena range of guest bytes `[address, address + n)`: an offset into the extent that
    /// holds them, creating or growing the extent (granules not yet on the GPU are read with
    /// `read`, unreadable ones are zero). Returns (offset, range, shared).
    pub fn guest(
        &mut self,
        address: u64,
        n: u64,
        read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    ) -> (u64, u64, bool) {
        let n = n.max(16);
        let key = match self.canonical(address, n) {
            Some(c) => c,
            None => {
                self.stats.alias_split += 1;
                return self.guest_split(address, n, read);
            }
        };
        if let Some(i) = self.containing(key, n) {
            let e = self.extents[i as usize];
            self.stats.shared += 1;
            return (e.off + (key - e.lo), n, true);
        }
        let e = self.create(key, n, read);
        (e.off + (key - e.lo), n, false)
    }

    /// The pieces of alias-split guest `[address, address + n)` whose home is elsewhere:
    /// (offset in the range, home address, bytes).
    fn split_homes(&self, address: u64, n: u64) -> Vec<(u64, u64, u64)> {
        let mut pieces = Vec::new();
        if let Some(m) = &self.aliases {
            m.canonical(address, n, &mut pieces);
        }
        let mut out = Vec::new();
        let mut g = 0u64;
        for (h, l) in pieces {
            if address.checked_add(g) != Some(h) {
                out.push((g, h, l));
            }
            g += l;
        }
        out
    }

    /// Arena offset of canonical `[c, c + n)` when one live extent holds it.
    fn held(&self, c: u64, n: u64) -> Option<u64> {
        self.containing(c, n).map(|i| {
            let e = &self.extents[i as usize];
            e.off + (c - e.lo)
        })
    }

    /// [`Self::guest`] of a range whose canonical form is split over several homes. The
    /// binding needs contiguous bytes, so its extent is keyed by the guest address; the
    /// pieces shown from homes elsewhere are a second copy of those bytes. The homes get
    /// extents of their own (every other binding of the same bytes uses them, and the page
    /// table maps the pages there), and the second copy is refreshed from them before the op
    /// (queue-ordered copies). A binding the op writes is copied back into the homes after the
    /// op ([`Self::split_written`], [`Self::take_split_writebacks`]). Without this an op
    /// writing an alias-split range and a later op reading the same bytes through a binding
    /// of one home saw two different copies (the reader got the guest memory's old bytes).
    fn guest_split(
        &mut self,
        address: u64,
        n: u64,
        read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    ) -> (u64, u64, bool) {
        let homes = self.split_homes(address, n);
        // Homes first: the binding's own extent, made after them, takes over any home that
        // overlaps its key range (keys agree there: a home address shows itself).
        for &(_, h, l) in &homes {
            self.guest(h, l, read);
        }
        let (off, shared) = match self.held(address, n) {
            Some(o) => {
                self.stats.shared += 1;
                (o, true)
            }
            None => {
                let e = self.create(address, n, read);
                (e.off + (address - e.lo), false)
            }
        };
        for &(g, h, l) in &homes {
            if let Some(src) = self.held(h, l)
                && src != off + g
            {
                self.gpu_copies.push(ArenaCopy {
                    src,
                    dst: off + g,
                    len: l,
                });
                self.stats.alias_sync_in_bytes += l;
            }
        }
        self.split_bound.push((address, n, false));
        (off, n, shared)
    }

    /// The op being prepared writes through its binding of guest `[address, ..)`: when that
    /// binding was alias-split, its bytes go back into their homes after the op.
    pub fn split_written(&mut self, address: u64) {
        for b in self.split_bound.iter_mut().filter(|b| b.0 == address) {
            b.2 = true;
        }
    }

    /// The copies that bring the alias-split bindings the op wrote back into their homes
    /// (queue-ordered, after the op), clearing the record of the op's alias-split bindings.
    /// Call once per op after it was prepared; a refused op's copies are dropped by the caller.
    pub fn take_split_writebacks(&mut self) -> Vec<ArenaCopy> {
        let bound = std::mem::take(&mut self.split_bound);
        let mut out = Vec::new();
        let mut done: Vec<(u64, u64)> = Vec::new();
        for (address, n, written) in bound {
            if !written || done.contains(&(address, n)) {
                continue;
            }
            done.push((address, n));
            let Some(off) = self.held(address, n) else {
                continue;
            };
            for (g, h, l) in self.split_homes(address, n) {
                if let Some(dst) = self.held(h, l)
                    && dst != off + g
                {
                    out.push(ArenaCopy {
                        src: off + g,
                        dst,
                        len: l,
                    });
                    self.stats.alias_sync_out_bytes += l;
                }
            }
        }
        out
    }

    /// Creates the extent over `[c, c + n)` merged with every extent it overlaps.
    fn create(&mut self, c: u64, n: u64, read: &mut dyn FnMut(u64, &mut [u8]) -> bool) -> Extent {
        let end = c.saturating_add(n);
        let (mut lo, mut hi) = if n >= BIG {
            (round_down(c, BIG_ROUND), round_up(end, BIG_ROUND))
        } else {
            (round_down(c, GRANULE), round_up(end, GRANULE))
        };
        let mut ov = Vec::new();
        // Grow until no live extent overlaps the borders (merging may reach further ones).
        loop {
            self.overlapping(lo, hi, &mut ov);
            let (l2, h2) = ov.iter().fold((lo, hi), |(l, h), &i| {
                let e = &self.extents[i as usize];
                (l.min(e.lo), h.max(e.hi))
            });
            if (l2, h2) == (lo, hi) {
                break;
            }
            (lo, hi) = (l2, h2);
        }
        let len = hi - lo;
        let mut transient = !self.persistent();
        let mut off = 0;
        // Growth in place: the largest extent merged keeps its bytes where they are when the
        // space before and after it is free (no copy, no second copy held while it retires).
        let mut in_place: Option<u32> = None;
        if !transient
            && let Some(&big) = ov.iter().max_by_key(|&&i| {
                let e = &self.extents[i as usize];
                e.hi - e.lo
            })
            && !self.extents[big as usize].transient
        {
            let e = self.extents[big as usize];
            if let Some(o) = e.off.checked_sub(e.lo - lo)
                && self.space_free(o, e.off)
                && self.space_free(e.off + (e.hi - e.lo), o + len)
            {
                self.take_space(o, e.off);
                self.take_space(e.off + (e.hi - e.lo), o + len);
                off = o;
                in_place = Some(big);
            }
        }
        if in_place.is_none() && !transient {
            match self.alloc_extent_space(len) {
                Some(o) => off = o,
                None => {
                    self.full = true;
                    self.stats.overflow_bytes += len;
                    transient = true;
                }
            }
        }
        if transient {
            // Frame region: aligned to the granule so page-table pages map contiguous bytes.
            let local = self.alloc_frame(len as usize, GRANULE);
            off = self.frame_base() + local;
        }
        // Older extents: bytes move over on the GPU, then they retire.
        ov.sort_by_key(|&i| self.extents[i as usize].lo);
        let mut covered: Vec<(u64, u64)> = Vec::with_capacity(ov.len());
        for &i in &ov {
            let e = self.extents[i as usize];
            if in_place == Some(i) {
                // Its space becomes part of the new extent (not freed).
                covered.push((e.lo, e.hi));
                self.journal_touch(i);
                self.extents[i as usize].transient = true; // retire without freeing
                self.retire(i, true);
                self.stats.grown_in_place += 1;
                continue;
            }
            self.gpu_copies.push(ArenaCopy {
                src: e.off,
                dst: off + (e.lo - lo),
                len: e.hi - e.lo,
            });
            self.stats.migrated_bytes += e.hi - e.lo;
            covered.push((e.lo, e.hi));
            self.retire(i, true);
        }
        // The rest from guest memory, in runs between the taken-over extents.
        let mut at = lo;
        let mut gaps = Vec::new();
        for &(a, b) in &covered {
            if a > at {
                gaps.push((at, a));
            }
            at = at.max(b);
        }
        if at < hi {
            gaps.push((at, hi));
        }
        for (a, b) in gaps {
            self.upload_run(a, b, off + (a - lo), transient, read);
        }
        let e = Extent {
            lo,
            hi,
            off,
            live: true,
            transient,
        };
        let idx = self.extents.len() as u32;
        self.extents.push(e);
        self.by_lo.insert(lo, idx);
        if ov.is_empty() {
            self.live.push((lo, len, off));
        } else {
            self.rebuild_live();
        }
        self.stats.guest_new += 1;
        e
    }

    /// Reads guest `[a, b)` (granule aligned) into arena offset `dst`: whole runs where
    /// readable, granule by granule otherwise (unreadable granules zero).
    fn upload_run(
        &mut self,
        a: u64,
        b: u64,
        dst: u64,
        transient: bool,
        read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    ) {
        const CHUNK: u64 = 16 << 20;
        let mut x = a;
        while x < b {
            let y = (x + CHUNK).min(b);
            let mut data = vec![0u8; (y - x) as usize];
            let mut read_bytes = y - x;
            if !read(x, &mut data) {
                read_bytes = 0;
                let mut g = x;
                while g < y {
                    let s = (g - x) as usize;
                    let piece = &mut data[s..s + GRANULE as usize];
                    if read(g, piece) {
                        read_bytes += GRANULE;
                    } else {
                        piece.fill(0);
                    }
                    g += GRANULE;
                }
            }
            self.stats.guest_new_bytes += read_bytes;
            self.stats.zero_bytes += (y - x) - read_bytes;
            let o = dst + (x - a);
            if transient {
                let base = self.frame_base();
                let l = (o - base) as usize;
                self.bytes[l..l + data.len()].copy_from_slice(&data);
            } else {
                self.pending.push((o, data));
            }
            x = y;
        }
    }

    /// Copies guest bytes once (data already read; bytes of the extent's other granules come
    /// from `read`). Compatibility form of [`Self::guest`]. Returns (offset, range, shared).
    pub fn put_guest(&mut self, address: u64, data: &[u8]) -> (u64, u64, bool) {
        let n = data.len() as u64;
        self.guest(address, n, &mut |a, out| {
            // Serve what `data` covers, zero elsewhere (callers without memory access).
            let end = a + out.len() as u64;
            out.fill(0);
            let lo = a.max(address);
            let hi = end.min(address + n);
            if lo < hi {
                out[(lo - a) as usize..(hi - a) as usize]
                    .copy_from_slice(&data[(lo - address) as usize..(hi - address) as usize]);
            }
            true
        })
    }

    /// The live extents: (canonical guest address, bytes, arena offset), in creation order.
    pub fn guest_copies(&self) -> &[(u64, u64, u64)] {
        &self.live
    }

    /// Arena offset of a guest range that is already in the arena (one extent). The key is the
    /// one [`Self::guest`] used: the canonical address, or the guest address itself for a range
    /// whose canonical form is split over several pieces.
    pub fn find_guest(&self, address: u64, len: u64) -> Option<u64> {
        let key = match &self.aliases {
            Some(m) if m.may_alias(address, len) => {
                let mut v = Vec::new();
                m.canonical(address, len.max(1), &mut v);
                if v.len() == 1 { v[0].0 } else { address }
            }
            _ => address,
        };
        self.containing(key, len).map(|i| {
            let e = &self.extents[i as usize];
            e.off + (key - e.lo)
        })
    }

    /// The arena pieces of guest `[address, address + len)` in guest order: (offset, bytes).
    /// A range over several adjacent extents (extents that touch are not merged) comes back
    /// in one piece per extent. `None` when some byte is in no extent.
    pub fn locate(&self, address: u64, len: u64) -> Option<Vec<(u64, u64)>> {
        let mut pieces = Vec::new();
        match &self.aliases {
            Some(m) if m.may_alias(address, len) => m.canonical(address, len, &mut pieces),
            _ => pieces.push((address, len)),
        }
        let mut out = Vec::with_capacity(pieces.len());
        for (c, n) in pieces {
            if let Some(i) = self.containing(c, n) {
                let e = &self.extents[i as usize];
                out.push((e.off + (c - e.lo), n));
                continue;
            }
            let end = c.checked_add(n)?;
            let mut x = c;
            while x < end {
                let e = &self.extents[self.containing(x, 1)? as usize];
                let k = e.hi.min(end) - x;
                out.push((e.off + (x - e.lo), k));
                x += k;
            }
        }
        Some(out)
    }

    /// Bytes of guest `[address, address + len)` that live extents hold (diagnostics: why
    /// [`Self::locate`] found no place for a range).
    pub fn covered(&self, address: u64, len: u64) -> u64 {
        let mut pieces = Vec::new();
        match &self.aliases {
            Some(m) if m.may_alias(address, len) => m.canonical(address, len, &mut pieces),
            _ => pieces.push((address, len)),
        }
        let mut ov = Vec::new();
        let mut n = 0;
        for (c, k) in pieces {
            let end = c.saturating_add(k);
            self.overlapping(c, end, &mut ov);
            for &i in &ov {
                let e = &self.extents[i as usize];
                n += e.hi.min(end).saturating_sub(e.lo.max(c));
            }
        }
        n
    }

    /// Guest memory `[lo, hi)` was written by the CPU: extents over it are read again at the
    /// next [`Self::refresh`]. Ranges no extent overlaps are ignored.
    pub fn memory_changed(&mut self, lo: u64, hi: u64) {
        if hi <= lo || self.live.is_empty() {
            return;
        }
        let mut pieces = Vec::new();
        match &self.aliases {
            Some(m) if m.may_alias(lo, hi - lo) => m.canonical(lo, hi - lo, &mut pieces),
            _ => pieces.push((lo, hi - lo)),
        }
        let mut ov = Vec::new();
        for (c, n) in pieces {
            self.overlapping(c, c + n, &mut ov);
            if !ov.is_empty() {
                self.dirty.push((c, c + n));
            }
        }
    }

    /// Changed ranges are waiting for [`Self::refresh`].
    pub fn has_dirty(&self) -> bool {
        !self.dirty.is_empty()
    }

    /// A changed range waiting for [`Self::refresh`] overlaps canonical `[lo, hi)`
    /// (diagnostics).
    #[must_use]
    pub fn dirty_overlaps(&self, lo: u64, hi: u64) -> bool {
        self.dirty.iter().any(|&(a, b)| a < hi && lo < b)
    }

    /// Reads the changed parts of every live extent again (staged in the frame region, copied
    /// into the extent in queue order: [`Self::take_gpu_copies`]). Returns the bytes re-read.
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
                let e = self.extents[i as usize];
                let a = e.lo.max(lo);
                let b = e.hi.min(hi);
                if b <= a {
                    continue;
                }
                // Staging that would fill the frame region past fifteen sixteenths waits for the
                // next frame's region (the bytes reach the GPU a frame late, the unit does not
                // fail at upload time).
                if self.persistent()
                    && self.bytes.len() as u64 + (b - a) > self.frame_cap - self.frame_cap / 16
                {
                    self.dirty.push((a, b));
                    self.refresh_deferred_bytes += b - a;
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
                    dst: e.off + (a - e.lo),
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

    /// New extent bytes to write into the device buffer: (offset, bytes).
    pub fn take_pending(&mut self) -> Vec<(u64, Vec<u8>)> {
        std::mem::take(&mut self.pending)
    }

    /// Marks everything written (dry runs without a device).
    pub fn mark_uploaded(&mut self) {
        self.flushed = self.bytes.len() as u64;
        self.pending.clear();
    }

    /// Would mapping these guest ranges retire a live extent (merge or grow)? Hosts flush the
    /// open unit first when it would (page-table readers earlier in the unit).
    pub fn would_retire(&mut self, ranges: &[(u64, u64)]) -> bool {
        let mut ov = Vec::new();
        for &(a, n) in ranges {
            if a == 0 || n == 0 {
                continue;
            }
            let key = self.canonical(a, n.max(16)).unwrap_or(a);
            if self.containing(key, n.max(16)).is_some() {
                continue;
            }
            let end = key.saturating_add(n.max(16));
            let (lo, hi) = if n >= BIG {
                (round_down(key, BIG_ROUND), round_up(end, BIG_ROUND))
            } else {
                (round_down(key, GRANULE), round_up(end, GRANULE))
            };
            self.overlapping(lo, hi, &mut ov);
            if !ov.is_empty() {
                return true;
            }
        }
        false
    }

    /// Maps the union of guest `ranges` (address, bytes; merged where they overlap or touch,
    /// each clamped to readable memory by `readable`) before any op of a planning unit binds
    /// them. A range a live extent already holds is not probed again (its bytes are on the GPU;
    /// probing it read guest memory once per 64 KiB on every segment). Returns (new extents,
    /// bytes they cover).
    pub fn reserve_union(
        &mut self,
        ranges: &mut [(u64, u64)],
        mut readable: impl FnMut(u64, u64) -> u64,
        mut read: impl FnMut(u64, &mut [u8]) -> bool,
    ) -> (usize, u64) {
        ranges.sort_unstable();
        // Ranges mapped ahead are no op's bindings: nothing of them is written back.
        let split_mark = self.split_bound.len();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for &(a, n) in ranges.iter() {
            if a == 0 || n == 0 {
                continue;
            }
            let held = self
                .canonical(a, n.max(16))
                .is_some_and(|c| self.containing(c, n.max(16)).is_some());
            let n = if held { n } else { readable(a, n) };
            if n == 0 {
                continue;
            }
            match merged.last_mut() {
                Some((b, m)) if a <= *b + *m => *m = (*m).max(a + n - *b),
                _ => merged.push((a, n)),
            }
        }
        let (mut made, mut bytes) = (0, 0);
        for &(a, n) in &merged {
            // A range the extent region has no room for would become a transient extent in the
            // frame region: it is left to the ops that bind it (each refused on its own when it
            // does not fit) unless the frame region keeps an eighth free with it.
            let guarded = self.persistent() && self.journal.is_none();
            if guarded {
                self.begin_op();
            }
            let (_, _, shared) = self.guest(a, n, &mut read);
            if guarded {
                if self.bytes.len() as u64 > self.frame_cap - self.frame_cap / 8 {
                    self.rollback_op();
                    self.reserve_skipped += 1;
                    self.reserve_skipped_bytes += n;
                    continue;
                }
                self.commit_op();
            }
            if !shared {
                made += 1;
                bytes += n;
            }
        }
        self.split_bound.truncate(split_mark);
        (made, bytes)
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
    use psvi_ir::alias::PhysMapping;

    const G: u64 = GRANULE;

    fn mem(a: u64, out: &mut [u8]) -> bool {
        for (i, b) in out.iter_mut().enumerate() {
            *b = ((a + i as u64) >> 4) as u8;
        }
        true
    }

    #[test]
    fn aligns_and_pads() {
        let mut a = Arena::new(256);
        assert_eq!(a.put(&[1, 2, 3]), (0, 16));
        assert_eq!(a.put_words(&[7; 8]), (256, 32));
        assert_eq!(&a.bytes[256..260], &7u32.to_le_bytes());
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

    const P: u64 = 64 << 20;

    #[test]
    fn one_place_per_guest_byte_and_merges_move_bytes_on_the_gpu() {
        let mut a = Arena::with_regions(256, P, 1 << 20);
        let (o1, _, s1) = a.guest(0x10_1000, 0x100, &mut mem);
        assert!(!s1);
        // Extent over the granule: offset of the byte inside it.
        assert_eq!(o1 % G, 0x1000);
        let (o2, _, s2) = a.guest(0x10_2000, 0x40, &mut mem);
        assert!(s2);
        assert_eq!(o2, o1 + 0x1000);
        // A range crossing into the next granule merges: one extent; the old one grows in
        // place (free space after it), so no copy.
        let (o3, _, s3) = a.guest(0x10_f000, 0x2000, &mut mem);
        assert!(!s3);
        assert!(a.take_gpu_copies().is_empty());
        assert_eq!(a.guest_copies().len(), 1);
        let (lo, len, off) = a.guest_copies()[0];
        assert_eq!((lo, len), (0x10_0000, 2 * G));
        assert_eq!(o3, off + 0xf000);
        assert_eq!(a.find_guest(0x10_1000, 4), Some(off + 0x1000));
        // An extent below; a range over both: the larger cannot grow downward (no space
        // before it), so both move into a new extent.
        let (_, _, _) = a.guest(0x0e_0000, 16, &mut mem);
        let (_, _, _) = a.guest(0x0e_0000, 0x2_1000, &mut mem);
        let c = a.take_gpu_copies();
        assert_eq!(c.len(), 2);
        let s = a.take_stats();
        assert_eq!(s.grown_in_place, 1);
        assert_eq!(s.migrated_bytes, 3 * G);
        assert_eq!(a.guest_copies().len(), 1);
    }

    /// A range a live extent already holds is not probed for readability again (the live host
    /// probes guest memory per 64 KiB: re-probing every segment's bindings cost about 14 % of
    /// the render thread in a GTA VI scene); new ranges still are, and the mapping is the same.
    #[test]
    fn reserve_union_probes_only_ranges_not_held() {
        let mut a = Arena::with_regions(256, P, 1 << 20);
        let mut probes: Vec<(u64, u64)> = Vec::new();
        let mut r = vec![(0x10_0000u64, 3 * G)];
        let (k, bytes) = a.reserve_union(&mut r, |x, n| { probes.push((x, n)); n }, mem);
        assert_eq!((k, bytes), (1, 3 * G));
        assert_eq!(probes, vec![(0x10_0000, 3 * G)]);
        let off = a.find_guest(0x10_0000, 16).expect("mapped");
        // Again, a part of it, and a new range: only the new one is probed.
        probes.clear();
        let mut r = vec![(0x10_0000, 3 * G), (0x10_8000, 0x100), (0x40_0000, G)];
        let (k, bytes) = a.reserve_union(&mut r, |x, n| { probes.push((x, n)); n }, mem);
        assert_eq!((k, bytes), (1, G));
        assert_eq!(probes, vec![(0x40_0000, G)]);
        assert_eq!(a.find_guest(0x10_0000, 16), Some(off), "held extent kept its place");
        assert_eq!(a.find_guest(0x10_8000, 16), Some(off + 0x8000));
        // A held range that overlaps a new one still merges with it (the new part probed).
        probes.clear();
        let mut r = vec![(0x10_0000, 3 * G), (0x10_0000 + 2 * G, 2 * G)];
        let (k, _) = a.reserve_union(&mut r, |x, n| { probes.push((x, n)); n }, mem);
        assert_eq!(k, 1);
        assert_eq!(probes, vec![(0x10_0000 + 2 * G, 2 * G)]);
        assert!(a.find_guest(0x10_0000, 4 * G).is_some(), "one extent over both");
    }

    #[test]
    fn extents_survive_frames_and_retired_space_is_reused_two_frames_later() {
        let mut a = Arena::with_regions(256, 4 * G, 1 << 20);
        let (g, _, _) = a.guest(0x1000, 64, &mut mem);
        assert!(g < 4 * G);
        let (t, _) = a.put(&[9; 8]);
        assert_eq!(t, 4 * G);
        assert_eq!(a.take_pending().len(), 1);
        a.reset();
        let (g2, _, shared) = a.guest(0x1000, 64, &mut mem);
        assert!(shared);
        assert_eq!(g2, g);
        // A merge that copies: the retired extent's space is reused only two frames later.
        a.guest(0x3_0000, 16, &mut mem); // extent at G, below nothing free
        a.guest(0x2_0000, 16, &mut mem); // extent at 2G
        // Merging 0x2_0000..0x4_0000: the larger (equal) one grows in place only if the space
        // around it is free; here the other copies over and retires.
        a.guest(0x2_fff0, 0x20, &mut mem);
        let hw = a.extent_high_water();
        a.reset();
        a.reset();
        let (o, _, _) = a.guest(0x100_0000, 16, &mut mem);
        assert!(o < hw, "a retired granule is free again");
    }

    #[test]
    fn changed_memory_is_staged_and_copied_in_queue_order() {
        let mut a = Arena::with_regions(256, P, 1 << 20);
        let (g, _, _) = a.guest(0x1_0000, 0x2000, &mut mem);
        a.reset();
        a.memory_changed(0x80_0000, 0x80_1000);
        assert!(!a.has_dirty());
        a.memory_changed(0x1_0800, 0x1_0900);
        let n = a.refresh(|_, out| {
            out.fill(7);
            true
        });
        assert_eq!(n, 0x100);
        let c = a.take_gpu_copies();
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].dst, g + 0x800);
        assert!(c[0].src >= P);
    }

    #[test]
    fn aliased_pages_share_one_extent() {
        // Physical 0x100000.. shown at 0x1000_0000 (home, lower) and 0x2000_0000.
        let m = AliasMap::from_mappings([
            PhysMapping {
                va: 0x1000_0000,
                len: 4 * G,
                phys: 0x10_0000,
            },
            PhysMapping {
                va: 0x2000_0000,
                len: 4 * G,
                phys: 0x10_0000,
            },
        ]);
        let mut a = Arena::with_regions(256, P, 1 << 20);
        a.set_aliases(Some(Arc::new(m)));
        let (o1, _, _) = a.guest(0x2000_0100, 0x100, &mut mem);
        let (o2, _, s) = a.guest(0x1000_0100, 0x100, &mut mem);
        assert!(s);
        assert_eq!(o1, o2);
        assert_eq!(a.locate(0x2000_0100, 0x10), Some(vec![(o1, 0x10)]));
    }

    /// Extents that only touch are not merged: a range over the seam is found in two pieces,
    /// and a range past the last extent is not found (only partly covered).
    #[test]
    fn locate_spans_adjacent_extents() {
        let mut a = Arena::with_regions(256, P, 1 << 20);
        let mut m = mem;
        let (o1, _, _) = a.guest(0x10_0000, G, &mut m);
        let (o2, _, _) = a.guest(0x10_0000 + G, G, &mut m);
        assert_eq!(a.locate(0x10_0000 + G - 8, 16), Some(vec![(o1 + G - 8, 8), (o2, 8)]));
        assert_eq!(a.locate(0x10_0000 + 2 * G - 8, 16), None);
        assert_eq!(a.covered(0x10_0000 + 2 * G - 8, 16), 8);
        assert_eq!(a.covered(0x50_0000, 16), 0);
    }

    #[test]
    fn alias_split_ranges_are_found_where_guest_put_them() {
        // 0x2000_0000.. shows two physical pieces whose homes are not adjacent: its canonical
        // form is split, so `guest` keys the extent by the guest address.
        let m = AliasMap::from_mappings([
            PhysMapping {
                va: 0x1000_0000,
                len: G,
                phys: 0x10_0000,
            },
            PhysMapping {
                va: 0x0800_0000,
                len: G,
                phys: 0x90_0000,
            },
            PhysMapping {
                va: 0x2000_0000,
                len: G,
                phys: 0x10_0000,
            },
            PhysMapping {
                va: 0x2000_0000 + G,
                len: G,
                phys: 0x90_0000,
            },
        ]);
        let mut a = Arena::with_regions(256, P, 1 << 20);
        a.set_aliases(Some(Arc::new(m)));
        let (o, _, _) = a.guest(0x2000_0000, 2 * G, &mut mem);
        assert_eq!(a.take_stats().alias_split, 1);
        assert_eq!(a.find_guest(0x2000_0000, 2 * G), Some(o));
    }

    /// Two homes (0x0800_0000, 0x1000_0000) shown contiguously at 0x2000_0000: the
    /// alias-split binding's extent and the homes' extents are kept coherent by queue-ordered
    /// copies (gold-1d pass 34: op 2106 wrote an alias-split vertex range, op 2257 read one
    /// home of it and got the guest memory's zeros).
    #[test]
    fn alias_split_bindings_copy_from_and_back_to_their_homes() {
        let m = AliasMap::from_mappings([
            PhysMapping {
                va: 0x1000_0000,
                len: G,
                phys: 0x10_0000,
            },
            PhysMapping {
                va: 0x0800_0000,
                len: G,
                phys: 0x90_0000,
            },
            PhysMapping {
                va: 0x2000_0000,
                len: G,
                phys: 0x10_0000,
            },
            PhysMapping {
                va: 0x2000_0000 + G,
                len: G,
                phys: 0x90_0000,
            },
        ]);
        let mut a = Arena::with_regions(256, 64 * G, 1 << 20);
        a.set_aliases(Some(Arc::new(m)));
        // A home already on the GPU (an op may have written it).
        let (h1, _, _) = a.guest(0x1000_0000, G, &mut mem);
        assert!(a.take_gpu_copies().is_empty());
        let (o, _, _) = a.guest(0x2000_0000, 2 * G, &mut mem);
        // The other home got its own extent; both are copied into the binding before the op.
        let h2 = a.find_guest(0x0800_0000, G).expect("second home mapped");
        let mut c = a.take_gpu_copies();
        c.sort_by_key(|c| c.dst);
        assert_eq!(
            c,
            vec![
                ArenaCopy { src: h1, dst: o, len: G },
                ArenaCopy { src: h2, dst: o + G, len: G },
            ]
        );
        // Read only: nothing goes back.
        assert!(a.take_split_writebacks().is_empty());
        // Written: both pieces go back after the op.
        a.guest(0x2000_0000, 2 * G, &mut mem);
        a.split_written(0x2000_0000);
        let mut w = a.take_split_writebacks();
        w.sort_by_key(|c| c.src);
        assert_eq!(
            w,
            vec![
                ArenaCopy { src: o, dst: h1, len: G },
                ArenaCopy { src: o + G, dst: h2, len: G },
            ]
        );
        assert!(a.take_split_writebacks().is_empty());
        // A reader of one home reads the home's extent (where the write-back lands).
        assert_eq!(a.find_guest(0x1000_0000, 0x3000), Some(h1));
        // Ranges mapped ahead are no op's bindings.
        a.guest(0x2000_0000, 2 * G, &mut mem);
        let _ = a.take_split_writebacks();
        a.reserve_union(&mut [(0x2000_0000, 2 * G)], |_, n| n, mem);
        a.split_written(0x2000_0000);
        assert!(a.take_split_writebacks().is_empty());
    }

    #[test]
    fn overflow_goes_to_the_frame_region_and_empties_the_region_next_frame() {
        let mut a = Arena::with_regions(256, G, 4 << 20);
        let (o, _, _) = a.guest(0x9_0000, 2 * G, &mut mem);
        assert!(o >= G);
        assert_eq!(a.take_stats().overflow_bytes, 2 * G);
        let e = a.persist_epoch;
        a.reset();
        assert_eq!(a.persist_epoch, e + 1);
        assert!(a.guest_copies().is_empty());
    }

    #[test]
    fn would_retire_sees_merges() {
        let mut a = Arena::with_regions(256, P, 1 << 20);
        a.guest(0x1_0000, 16, &mut mem);
        assert!(!a.would_retire(&[(0x1_0010, 16), (0x5_0000, 16)]));
        assert!(a.would_retire(&[(0x1_fff0, 0x20)]));
    }

    /// An op refused after staging takes back its frame-region bytes, the transient extent it
    /// made (with the extent merged into it live again) and its new extent-region extent.
    #[test]
    fn rollback_op_restores_frame_bytes_and_extents() {
        let mut a = Arena::with_regions(256, 4 * G, 8 << 20);
        let (o0, _, _) = a.guest(0x10_0000, 16, &mut mem);
        a.put(&[1; 100]);
        let before = (a.bytes.len(), a.guest_copies().to_vec(), a.extent_high_water());
        a.begin_op();
        a.put(&[2; 5000]);
        // A new extent in the extent region, then one that does not fit there (overflow into
        // the frame region) and swallows the first extent.
        a.guest(0x40_0000, 16, &mut mem);
        a.guest(0x10_0000, 8 * G, &mut mem);
        assert!(a.op_frame_bytes() >= 8 * G);
        assert!(a.take_stats().overflow_bytes > 0);
        let released = a.rollback_op();
        assert!(released >= 8 * G);
        assert_eq!(a.bytes.len(), before.0);
        assert_eq!(a.guest_copies(), &before.1[..]);
        assert_eq!(a.extent_high_water(), before.2);
        assert!(a.take_gpu_copies().is_empty());
        assert_eq!(a.find_guest(0x10_0000, 16), Some(o0));
        assert_eq!(a.find_guest(0x40_0000, 16), None);
        // A committed op keeps its bytes; without a record rollback changes nothing.
        a.begin_op();
        a.put(&[3; 10]);
        a.commit_op();
        let n = a.bytes.len();
        assert_eq!(a.rollback_op(), 0);
        assert_eq!(a.bytes.len(), n);
    }

    /// A reserved range the extent region has no room for is not put into a frame region it
    /// would fill past 7/8; the region still empties at the next frame.
    #[test]
    fn reserve_union_leaves_overflow_that_fills_the_frame_region_to_the_ops() {
        // Frame regions of 1 MiB (16 granules).
        let mut a = Arena::with_regions(256, G, 16 * G);
        let mut r = [(0x10_0000, 15 * G)];
        let (k, _) = a.reserve_union(&mut r, |_, n| n, mem);
        assert_eq!(k, 0);
        assert_eq!((a.reserve_skipped, a.reserve_skipped_bytes), (1, 15 * G));
        assert!(a.bytes.is_empty() && a.guest_copies().is_empty());
        // A small one still fits.
        let mut r = [(0x40_0000, G / 2)];
        assert_eq!(a.reserve_union(&mut r, |_, n| n, mem).0, 1);
        let e = a.persist_epoch;
        a.reset();
        assert_eq!(a.persist_epoch, e + 1, "the region that ran full is emptied");
    }

    /// Changed bytes that do not fit the frame region any more are re-read in a later frame.
    #[test]
    fn refresh_without_room_waits_for_the_next_frame() {
        let mut a = Arena::with_regions(256, 64 * G, 16 * G);
        a.guest(0x10_0000, 8 * G, &mut mem);
        a.put(&vec![0u8; (10 * G) as usize]);
        a.memory_changed(0x10_0000, 0x10_0000 + 8 * G);
        assert_eq!(a.refresh(mem), 0);
        assert_eq!(a.refresh_deferred_bytes, 8 * G);
        assert!(a.has_dirty());
        a.reset();
        assert_eq!(a.refresh(mem), 8 * G);
    }
}
