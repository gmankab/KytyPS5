//! Image-heap and heap-row sources for the walk.
//!
//! The image heap (KytyPS5 `renderer/pipeline/imageHeap.cpp`, ARCHITECTURE §10 item 1): a sampled
//! root that selects T#s by a GPU-computed byte offset into a big descriptor table (`base`,
//! `size`, `step`, `first`, `count`) is answered with the device address of one slot word per
//! table dword, the slot count (table bytes / 4) and `kinds`: one representative T# per kind, in
//! the order the kinds were first seen by the table's view. The walk appends the kinds to the
//! image list and their specializations, so kinds and their order decide the module.
//!
//! [`HeapState`] reproduces the old renderer's bookkeeping, which is history dependent:
//! - a *memory* per table base (a table that idled a frame moves to a new base of the same size;
//!   tables leave after 1 idle frame, or 32 for tables of 64 KiB and more);
//! - the table is refreshed once per draw (`begin_draw`), diffed against the resident copy;
//! - a *view* per (step, first, probe limit, root key); kinds only grow; a probe whose entry
//!   changed is re-classified with the translator's `ImageHeapKind` (C interface ABI 1.1).
//!
//! It is also the CPU-side prototype of the persistent descriptor-pool mirror: the resident copy
//! of each table is updated from the pages the capture's memory records (and command-processor
//! writes) touched (`note_written`), not by re-reading the table per draw.
//!
//! Not modelled: "buried" words (the host's texture cache retiring an element nulls its slots
//! until the descriptor changes), which only the GPU-side image cache produces.
//!
//! Heap rows (KytyPS5 `HeapRows`): a root gets a contiguous range of report bits on first
//! acquisition (`first` = next free bit, in acquisition order over the whole run, capacity 2^24);
//! the rows the GPU reported come back on later walks. A CPU-only run reports none.

use psvi_shader::{Descriptor, HeapRowSource, ImageHeapRequest, ImageHeapSource, ImageHeapView};
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Fake device address of the slot words (host specific; masked when comparing).
pub const FAKE_SLOTS: u64 = 0x5107_0000_0000;

const MIN_TABLE_BYTES: u64 = 64 * 1024;
const LARGE_TABLE_IDLE_FRAMES: u32 = 32;
const PAGE: u64 = 4096;

/// Table reads for the heap (guest memory as of the op).
pub trait TableReader {
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool;
    fn mapped(&self, address: u64, bytes: u64) -> bool;
}

fn probes(size: u64, first: u64, step: u64) -> u64 {
    if size >= first + 4 {
        (size - first - 4) / step + 1
    } else {
        0
    }
}

fn widen(r: &mut (u64, u64), first: u64, last: u64) {
    if r.0 == r.1 {
        *r = (first, last);
    } else {
        r.0 = r.0.min(first);
        r.1 = r.1.max(last);
    }
}

struct View {
    step: u64,
    first: u64,
    count: u64,
    limit: u64,
    root: u32,
    kind_keys: Vec<u32>,
    kinds: Arc<[Descriptor]>,
    /// Byte range of the table that changed since this view last took changes.
    changed: (u64, u64),
}

struct Memory {
    base: u64,
    size: u64,
    words: Vec<u32>,
    /// Draw that last refreshed it.
    draw: u64,
    idle: u32,
    views: Vec<View>,
    /// Pages (index from the table's first page) written since the last refresh.
    dirty: BTreeSet<u64>,
    all_dirty: bool,
}

/// Counters of the heap model (per run).
#[derive(Clone, Copy, Debug, Default)]
pub struct HeapCounters {
    pub acquires: u64,
    /// Time inside `acquire` (table refresh, probe classification, view lookup).
    pub acquire_ns: u64,
    pub refreshes: u64,
    pub refresh_dwords_read: u64,
    pub probes_updated: u64,
    pub views_created: u64,
    pub memories_created: u64,
    pub memories_moved: u64,
    pub memories_dropped: u64,
}

/// The persistent image-heap state of a run (one per GPU-thread order).
#[derive(Default)]
pub struct HeapState {
    draw: u64,
    suspend_draw: u64,
    memories: Vec<Memory>,
    pub counters: HeapCounters,
    /// Re-read whole tables per draw instead of using the written-page notifications (the old
    /// renderer's per-draw refresh, for timing comparisons).
    pub full_refresh: bool,
    scratch: Vec<u32>,
}

impl HeapState {
    pub fn new() -> Self {
        Self {
            draw: 1,
            ..Default::default()
        }
    }

    /// `ImageHeap::BeginDraw`: one per draw or dispatch.
    pub fn begin_draw(&mut self) {
        self.draw += 1;
    }

    /// `ImageHeap::RunGarbageCollector`, at every suspend point the GPU thread processes.
    pub fn suspend_point(&mut self) {
        let sd = self.suspend_draw;
        let before = self.memories.len();
        self.memories.retain_mut(|m| {
            m.idle = if m.draw > sd { 0 } else { m.idle + 1 };
            m.idle
                < if m.size < MIN_TABLE_BYTES {
                    1
                } else {
                    LARGE_TABLE_IDLE_FRAMES
                }
        });
        self.counters.memories_dropped += (before - self.memories.len()) as u64;
        self.suspend_draw = self.draw;
    }

    /// Guest pages (4 KiB page addresses) written since the last call: marks resident tables.
    pub fn note_written(&mut self, pages: &[u64]) {
        if self.memories.is_empty() {
            return;
        }
        for m in &mut self.memories {
            let origin = m.base & !(PAGE - 1);
            let end = m.base + m.size;
            for &p in pages {
                if p + PAGE > m.base && p < end {
                    m.dirty.insert((p - origin) / PAGE);
                }
            }
        }
    }

    /// A byte range written (command-processor writes).
    pub fn note_range(&mut self, address: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let first = address & !(PAGE - 1);
        let last = (address + bytes - 1) & !(PAGE - 1);
        let pages: Vec<u64> = (0..=(last - first) / PAGE)
            .map(|i| first + i * PAGE)
            .collect();
        self.note_written(&pages);
    }

    fn resize(m: &mut Memory, base: u64, size: u64) {
        m.base = base;
        m.size = size;
        m.all_dirty = true;
        m.dirty.clear();
        m.words.resize((size / 4) as usize, 0);
        for v in &mut m.views {
            let count = v.limit.min(probes(size, v.first, v.step));
            v.count = count;
        }
    }

    /// Page runs (indices from the table's first page) a refresh reads.
    fn page_runs(m: &Memory, full: bool) -> Vec<(u64, u64)> {
        let origin = m.base & !(PAGE - 1);
        let pages_total = (m.base + m.size).div_ceil(PAGE) - origin / PAGE;
        if m.all_dirty || full {
            return vec![(0, pages_total)];
        }
        let mut r: Vec<(u64, u64)> = Vec::new();
        for &p in &m.dirty {
            match r.last_mut() {
                Some(l) if l.1 == p => l.1 = p + 1,
                _ => r.push((p, p + 1)),
            }
        }
        r
    }

    /// The guest byte ranges `acquire(request)` would read now (to read them before taking the
    /// state lock: no lock is held across guest-memory reads).
    pub fn reads_for(&self, request: &ImageHeapRequest) -> Vec<(u64, u64)> {
        let size = request.size & !3;
        let m = self.memories.iter().find(|m| m.base == request.base);
        match m {
            Some(m) if m.size == size && m.draw == self.draw => Vec::new(),
            Some(m) if m.size == size => {
                let origin = m.base & !(PAGE - 1);
                Self::page_runs(m, self.full_refresh)
                    .into_iter()
                    .map(|(b, e)| {
                        (
                            m.base.max(origin + b * PAGE),
                            (m.base + m.size).min(origin + e * PAGE),
                        )
                    })
                    .filter(|(a, e)| e > a)
                    .collect()
            }
            _ if size > 0 => vec![(request.base, request.base + size)],
            _ => Vec::new(),
        }
    }

    fn refresh(
        m: &mut Memory,
        reader: &dyn TableReader,
        scratch: &mut Vec<u32>,
        full: bool,
        counters: &mut HeapCounters,
    ) -> bool {
        counters.refreshes += 1;
        let origin = m.base & !(PAGE - 1);
        let runs = Self::page_runs(m, full);
        m.all_dirty = false;
        m.dirty.clear();
        for (b, e) in runs {
            let address = m.base.max(origin + b * PAGE);
            let end = (m.base + m.size).min(origin + e * PAGE);
            if end <= address {
                continue;
            }
            let n = ((end - address) / 4) as usize;
            scratch.resize(n, 0);
            if !reader.read_dwords(address, &mut scratch[..n]) {
                m.all_dirty = true;
                return false;
            }
            counters.refresh_dwords_read += n as u64;
            let off = ((address - m.base) / 4) as usize;
            let words = &mut m.words[off..off + n];
            let mut first = 0;
            let mut last = n;
            while first < last && words[first] == scratch[first] {
                first += 1;
            }
            while first < last && words[last - 1] == scratch[last - 1] {
                last -= 1;
            }
            if first == last {
                continue;
            }
            words[first..last].copy_from_slice(&scratch[first..last]);
            let o = address - m.base;
            for v in &mut m.views {
                widen(&mut v.changed, o + first as u64 * 4, o + last as u64 * 4);
            }
        }
        true
    }

    fn update_probes(
        v: &mut View,
        words: &[u32],
        begin: u64,
        end: u64,
        counters: &mut HeapCounters,
    ) {
        let r128 = v.root & (1 << 10) != 0;
        let bytes = if r128 { 16 } else { 32 };
        let mut probe = if begin < v.first + bytes {
            0
        } else {
            (begin - v.first - bytes) / v.step + 1
        };
        let mut new_kinds: Option<Vec<Descriptor>> = None;
        while probe < v.count && v.first + probe * v.step < end {
            counters.probes_updated += 1;
            let offset = ((v.first + probe * v.step) / 4) as usize;
            let mut d = Descriptor {
                dwords: [0; 8],
                dword_count: 8,
            };
            let n = (if r128 { 4 } else { 8 }).min(words.len().saturating_sub(offset));
            d.dwords[..n].copy_from_slice(&words[offset..offset + n]);
            let kind = psvi_shader::image_heap_kind(v.root, &mut d);
            if kind != 0 && !v.kind_keys.contains(&kind) {
                v.kind_keys.push(kind);
                new_kinds.get_or_insert_with(|| v.kinds.to_vec()).push(d);
            }
            probe += 1;
        }
        if let Some(k) = new_kinds {
            v.kinds = k.into();
        }
    }

    /// `ImageHeap::Acquire`: `(slot_count, kinds)` or `None` when the table is not resident.
    pub fn acquire(
        &mut self,
        request: &ImageHeapRequest,
        reader: &dyn TableReader,
    ) -> Option<(u32, Arc<[Descriptor]>)> {
        let t = std::time::Instant::now();
        let r = self.acquire_inner(request, reader);
        self.counters.acquire_ns += t.elapsed().as_nanos() as u64;
        r
    }

    fn acquire_inner(
        &mut self,
        request: &ImageHeapRequest,
        reader: &dyn TableReader,
    ) -> Option<(u32, Arc<[Descriptor]>)> {
        self.counters.acquires += 1;
        let size = request.size & !3;
        if request.count == 0
            || request.step == 0
            || (request.base | request.first | request.step) & 3 != 0
        {
            return None;
        }
        if request.root_key & psvi_shader::HEAP_ROOT_VALID == 0 {
            return None;
        }
        let draw = self.draw;
        let mut mi = self.memories.iter().position(|m| m.base == request.base);
        if mi.is_none_or(|i| self.memories[i].size != size && self.memories[i].draw != draw) {
            if !reader.mapped(request.base, size) {
                return None;
            }
            if mi.is_none() {
                let sd = self.suspend_draw;
                mi = self
                    .memories
                    .iter()
                    .position(|m| m.size == size && m.idle != 0 && m.draw <= sd);
                if mi.is_some() {
                    self.counters.memories_moved += 1;
                }
            }
            if mi.is_none() {
                self.memories.push(Memory {
                    base: 0,
                    size: 0,
                    words: Vec::new(),
                    draw: 0,
                    idle: 0,
                    views: Vec::new(),
                    dirty: BTreeSet::new(),
                    all_dirty: true,
                });
                self.counters.memories_created += 1;
                mi = Some(self.memories.len() - 1);
            }
            Self::resize(&mut self.memories[mi?], request.base, size);
        }
        let i = mi?;
        let full = self.full_refresh;
        let (memories, scratch, counters) =
            (&mut self.memories, &mut self.scratch, &mut self.counters);
        let m = &mut memories[i];
        if m.draw != draw {
            if !Self::refresh(m, reader, scratch, full, counters) {
                return None;
            }
            m.draw = draw;
        }
        let bytes = m.size;
        let probe_n = probes(size, request.first, request.step);
        let limit = if request.count < probe_n {
            request.count
        } else {
            u64::MAX
        };
        let first = if limit == u64::MAX {
            request.first % request.step
        } else {
            request.first
        };
        let root = request.root_key;
        let vi = match m.views.iter().position(|v| {
            v.step == request.step && v.first == first && v.limit == limit && v.root == root
        }) {
            Some(vi) => {
                let (b, e) = std::mem::take(&mut m.views[vi].changed);
                Self::update_probes(&mut m.views[vi], &m.words, b, e, counters);
                vi
            }
            None => {
                let count = limit.min(probes(bytes, first, request.step));
                let mut v = View {
                    step: request.step,
                    first,
                    count,
                    limit,
                    root,
                    kind_keys: Vec::new(),
                    kinds: Arc::from(Vec::new()),
                    changed: (0, 0),
                };
                Self::update_probes(&mut v, &m.words, 0, bytes, counters);
                counters.views_created += 1;
                m.views.push(v);
                m.views.len() - 1
            }
        };
        Some(((bytes / 4) as u32, m.views[vi].kinds.clone()))
    }
}

/// Table bytes read before the state lock was taken.
struct Prefetched {
    mapped: bool,
    runs: Vec<(u64, Vec<u32>)>,
}

impl TableReader for Prefetched {
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        let end = address + out.len() as u64 * 4;
        for (a, buf) in &self.runs {
            let e = a + buf.len() as u64 * 4;
            if address >= *a && end <= e {
                let o = ((address - a) / 4) as usize;
                out.copy_from_slice(&buf[o..o + out.len()]);
                return true;
            }
        }
        false
    }
    fn mapped(&self, _address: u64, _bytes: u64) -> bool {
        self.mapped
    }
}

/// Image-heap source for one walk over a shared [`HeapState`] (serial use).
pub struct HeapWalk<'a> {
    state: &'a Mutex<HeapState>,
    reader: &'a (dyn TableReader + Sync),
    slots: [OnceLock<(u32, Arc<[Descriptor]>)>; 8],
    next: AtomicUsize,
    /// Acquire calls made by this walk.
    pub acquired: AtomicU32,
}

impl<'a> HeapWalk<'a> {
    pub fn new(state: &'a Mutex<HeapState>, reader: &'a (dyn TableReader + Sync)) -> Self {
        Self {
            state,
            reader,
            slots: Default::default(),
            next: AtomicUsize::new(0),
            acquired: AtomicU32::new(0),
        }
    }
}

impl HeapWalk<'_> {
    /// The answers this walk got, in acquisition order.
    pub fn answers(&self) -> Vec<(u32, Arc<[Descriptor]>)> {
        let n = self.next.load(Ordering::Relaxed).min(self.slots.len());
        self.slots[..n]
            .iter()
            .filter_map(|c| c.get().cloned())
            .collect()
    }
}

impl ImageHeapSource for HeapWalk<'_> {
    fn acquire(&self, request: &ImageHeapRequest) -> Option<ImageHeapView<'_>> {
        self.acquired.fetch_add(1, Ordering::Relaxed);
        // Read what the refresh needs before taking the lock (no lock across guest reads).
        let ranges = self.state.lock().ok()?.reads_for(request);
        let mut pre = Prefetched {
            mapped: self.reader.mapped(request.base, request.size & !3),
            runs: Vec::with_capacity(ranges.len()),
        };
        for (a, e) in ranges {
            let mut buf = vec![0u32; ((e - a) / 4) as usize];
            if !self.reader.read_dwords(a, &mut buf) {
                return None;
            }
            pre.runs.push((a, buf));
        }
        let (slot_count, kinds) = self.state.lock().ok()?.acquire(request, &pre)?;
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        let cell = self.slots.get(i)?;
        let _ = cell.set((slot_count, kinds));
        let k = cell.get()?;
        Some(ImageHeapView {
            slots: FAKE_SLOTS,
            slot_count: k.0,
            kinds: &k.1,
        })
    }
}

/// Next free bit, and the first bit per (shader, source, count) root.
type RowState = (u32, HashMap<(u64, u32, u64), u32>);

/// Heap-row report bits, allocated in first-acquisition order (no GPU reports).
#[derive(Default)]
pub struct HeapRows {
    inner: Mutex<RowState>,
}

pub const HEAP_ROW_BITS: u64 = 1 << 24;

impl HeapRowSource for HeapRows {
    fn acquire(&self, shader: u64, source: u32, count: u64) -> Option<(u32, &[u32])> {
        let mut g = self.inner.lock().ok()?;
        let (next, roots) = &mut *g;
        let first = match roots.get(&(shader, source, count)) {
            Some(f) => *f,
            None => {
                let f = if count <= HEAP_ROW_BITS - u64::from(*next) {
                    let f = *next;
                    *next += count as u32;
                    f
                } else {
                    u32::MAX
                };
                roots.insert((shader, source, count), f);
                f
            }
        };
        (first != u32::MAX).then_some((first, &[][..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mem(Vec<u32>, u64);
    impl TableReader for Mem {
        fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
            let o = ((address - self.1) / 4) as usize;
            match self.0.get(o..o + out.len()) {
                Some(s) => {
                    out.copy_from_slice(s);
                    true
                }
                None => false,
            }
        }
        fn mapped(&self, address: u64, bytes: u64) -> bool {
            address >= self.1 && address + bytes <= self.1 + self.0.len() as u64 * 4
        }
    }

    #[test]
    fn requests_are_validated_and_rows_allocate_in_order() {
        let mut s = HeapState::new();
        let m = Mem(vec![0; 1024], 0x10000);
        let bad = ImageHeapRequest {
            base: 0x10000,
            size: 4096,
            step: 0,
            first: 0,
            count: 1,
            root_image: 0,
            root_key: psvi_shader::HEAP_ROOT_VALID,
        };
        assert!(s.acquire(&bad, &m).is_none());
        let no_key = ImageHeapRequest {
            step: 32,
            root_key: 0,
            ..bad
        };
        assert!(s.acquire(&no_key, &m).is_none());
        let unmapped = ImageHeapRequest {
            base: 0x90000,
            step: 32,
            ..bad
        };
        assert!(s.acquire(&unmapped, &m).is_none());
        let rows = HeapRows::default();
        assert_eq!(rows.acquire(1, 0, 10).map(|r| r.0), Some(0));
        assert_eq!(rows.acquire(2, 0, 5).map(|r| r.0), Some(10));
        assert_eq!(rows.acquire(1, 0, 10).map(|r| r.0), Some(0));
    }

    #[test]
    fn idle_tables_leave_at_suspend_points() {
        let mut s = HeapState::new();
        let m = Mem(vec![0; 1024], 0x10000);
        let r = ImageHeapRequest {
            base: 0x10000,
            size: 4096,
            step: 32,
            first: 0,
            count: 128,
            root_image: 0,
            root_key: psvi_shader::HEAP_ROOT_VALID | 2,
        };
        let got = s.acquire(&r, &m);
        if !psvi_shader::available() {
            // Stub library: classification is unavailable but bookkeeping still works.
        }
        assert_eq!(got.map(|g| g.0), Some(1024));
        assert_eq!(s.memories.len(), 1);
        s.begin_draw();
        s.suspend_point(); // used this frame
        assert_eq!(s.memories.len(), 1);
        s.suspend_point(); // idle one frame, small table
        assert_eq!(s.memories.len(), 0);
    }
}
