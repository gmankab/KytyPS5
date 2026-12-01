//! Image-heap and heap-row sources for the walk.
//!
//! The image heap (KytyPS5 `renderer/pipeline/imageHeap.cpp`, ARCHITECTURE §10 item 1): a sampled
//! root that selects T#s by a GPU-computed byte offset into a big descriptor table (`base`,
//! `size`, `step`, `first`, `count`) is answered with the device address of one slot word per
//! table dword, the slot count (table bytes / 4) and `kinds`: one representative T# per kind, in
//! the order the kinds were first seen by the table's view. The walk appends the kinds to the
//! image list and their specializations, so kinds and their order decide the module.
//!
//! The stage answers walks with `psvi-imageheap-core`'s `Mirror` (the real heap: [`HeapSource`],
//! [`placeholder_mirror`]; `ResolveStage::set_heap` takes one with a device slot store).
//! [`HeapState`] is the earlier parity model (kept for its tests and as a reference); it
//! reproduces the old renderer's bookkeeping, which is history dependent:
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
use rustc_hash::FxHashMap;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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

/// Every field of a request (the key of the latest-answer map).
pub type HeapKey = (u64, u64, u64, u64, u64, u32, u32);

pub fn heap_key(r: &ImageHeapRequest) -> HeapKey {
    (
        r.base,
        r.size,
        r.step,
        r.first,
        r.count,
        r.root_image,
        r.root_key,
    )
}

/// A recorded image-heap answer: (slot count, kinds).
pub type HeapAnswer = (u32, Arc<[Descriptor]>);

/// The latest answer per request (with the slot-word address it came with), as the serial
/// post-pass last confirmed it. Parallel walks read it instead of the order-dependent heap; the
/// post-pass replays every acquisition on the real heap in op order and re-walks an op serially
/// when an answer differs.
pub type HeapAnswers = FxHashMap<HeapKey, (HeapAnswer, u64)>;

/// Two answers are the same for the walk (same slot count, same kind descriptors in order).
pub fn same_answer(a: Option<&HeapAnswer>, b: Option<&HeapAnswer>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.0 == y.0 && (Arc::ptr_eq(&x.1, &y.1) || x.1[..] == y.1[..]),
        _ => false,
    }
}

/// One acquisition a walk made and what it got (`slots`: the slot-word device address the
/// answer carried).
#[derive(Clone, Debug)]
pub struct HeapEntry {
    pub request: ImageHeapRequest,
    pub answer: Option<HeapAnswer>,
    pub slots: u64,
}

/// Guest memory as the image heap reads it.
pub struct Tables<'a>(pub &'a (dyn TableReader + Sync));

impl psvi_imageheap_core::TableSource for Tables<'_> {
    fn mapped(&self, address: u64, bytes: u64) -> bool {
        self.0.mapped(address, bytes)
    }
    fn read(&self, address: u64, out: &mut [u32]) -> bool {
        self.0.read_dwords(address, out)
    }
}

/// Slot buffers of a heap whose slot words nobody uploads (harnesses, a CPU-only stage): every
/// view gets [`FAKE_SLOTS`] (the placeholder consumers patch with their device heap's address).
#[derive(Debug, Default)]
pub struct PlaceholderSlots {
    ids: u32,
}

impl psvi_imageheap_core::SlotStore for PlaceholderSlots {
    fn create(&mut self, bytes: u64) -> Option<psvi_imageheap_core::mirror::SlotBuffer> {
        self.ids += 1;
        Some(psvi_imageheap_core::mirror::SlotBuffer {
            id: self.ids,
            address: FAKE_SLOTS,
            bytes,
        })
    }
}

/// The stage's default heap: translator classification, placeholder slot addresses.
pub fn placeholder_mirror() -> psvi_imageheap_core::Mirror {
    psvi_imageheap_core::Mirror::new(
        Box::new(psvi_imageheap_core::mirror::TranslatorClassifier),
        Box::new(PlaceholderSlots::default()),
        psvi_imageheap_core::mirror::CAPACITY,
    )
}

/// Where a walk's image-heap answers come from.
#[derive(Clone, Copy)]
pub enum HeapSource<'a> {
    /// Read-only latest answers (parallel walks).
    Frozen(&'a HeapAnswers),
    /// The real heap (serial walks, in op order).
    Live(
        &'a Mutex<psvi_imageheap_core::Mirror>,
        &'a (dyn TableReader + Sync),
    ),
}

/// Most acquisitions one walk records (more: the op is redone serially).
pub const MAX_WALK_ACQUIRES: usize = 8;

/// Image-heap source for one walk that records every acquisition in order.
pub struct RecordingHeap<'a> {
    src: HeapSource<'a>,
    slots: [OnceLock<HeapEntry>; MAX_WALK_ACQUIRES],
    next: AtomicUsize,
    overflow: AtomicBool,
    /// An acquisition the walk's op cannot keep: a frozen answer that is missing, or one more
    /// than can be recorded. Either makes the caller redo the op serially (`work.rs`).
    redo: AtomicBool,
}

impl<'a> RecordingHeap<'a> {
    pub fn new(src: HeapSource<'a>) -> Self {
        Self {
            src,
            slots: Default::default(),
            next: AtomicUsize::new(0),
            overflow: AtomicBool::new(false),
            redo: AtomicBool::new(false),
        }
    }

    /// True once an acquisition made the op's walk one the caller discards and redoes
    /// serially: a [`HeapSource::Frozen`] answer that is missing, or an acquisition past
    /// [`MAX_WALK_ACQUIRES`] (the conditions `work.rs` sets `WorkOp::serial` on).
    pub fn redo_needed(&self) -> bool {
        self.redo.load(Ordering::Relaxed)
    }

    /// The acquisitions in order; `false` when more were made than could be recorded.
    pub fn drain(&mut self, out: &mut Vec<HeapEntry>) -> bool {
        let n = (*self.next.get_mut()).min(MAX_WALK_ACQUIRES);
        out.extend(self.slots[..n].iter_mut().filter_map(|c| c.take()));
        !*self.overflow.get_mut()
    }

    pub fn acquired(&self) -> usize {
        self.next.load(Ordering::Relaxed)
    }
}

impl ImageHeapSource for RecordingHeap<'_> {
    fn acquire(&self, request: &ImageHeapRequest) -> Option<ImageHeapView<'_>> {
        let (answer, slots) = match self.src {
            HeapSource::Frozen(m) => match m.get(&heap_key(request)) {
                Some((a, s)) => (Some(a.clone()), *s),
                None => (None, 0),
            },
            HeapSource::Live(heap, reader) => {
                let a = heap.lock().ok()?.acquire(request, &Tables(reader));
                match a {
                    Some(a) => (Some((a.slot_count, a.kinds)), a.slots),
                    None => (None, 0),
                }
            }
        };
        if answer.is_none() && matches!(self.src, HeapSource::Frozen(_)) {
            self.redo.store(true, Ordering::Relaxed);
        }
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        let Some(cell) = self.slots.get(i) else {
            self.overflow.store(true, Ordering::Relaxed);
            self.redo.store(true, Ordering::Relaxed);
            return None;
        };
        let _ = cell.set(HeapEntry {
            request: *request,
            answer,
            slots,
        });
        let e = cell.get()?;
        let (n, kinds) = e.answer.as_ref()?;
        Some(ImageHeapView {
            slots: e.slots,
            slot_count: *n,
            kinds,
        })
    }
}

/// Heap-row report bits, allocated in first-acquisition order (no GPU reports).
#[derive(Clone, Debug, Default)]
pub struct RowState {
    next: u32,
    roots: FxHashMap<(u64, u32, u64), u32>,
}

pub const HEAP_ROW_BITS: u64 = 1 << 24;

impl RowState {
    /// `HeapRows::Acquire`: the first bit of the root (`u32::MAX`: no room).
    pub fn acquire(&mut self, shader: u64, source: u32, count: u64) -> u32 {
        let next = &mut self.next;
        *self
            .roots
            .entry((shader, source, count))
            .or_insert_with(|| {
                if count <= HEAP_ROW_BITS - u64::from(*next) {
                    let f = *next;
                    *next += count as u32;
                    f
                } else {
                    u32::MAX
                }
            })
    }

    /// The first bit of a known root, `None` when the root is new.
    pub fn peek(&self, shader: u64, source: u32, count: u64) -> Option<u32> {
        self.roots.get(&(shader, source, count)).copied()
    }
}

/// One heap-row acquisition of a walk: the root and the first bit it got (`u32::MAX`: none;
/// `None`: the root was not known to the frozen state).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowEntry {
    pub shader: u64,
    pub source: u32,
    pub count: u64,
    pub first: Option<u32>,
}

#[derive(Clone, Copy)]
pub enum RowSource<'a> {
    Frozen(&'a RowState),
    Live(&'a Mutex<RowState>),
}

/// Heap-row source for one walk that records every acquisition.
pub struct RecordingRows<'a> {
    src: RowSource<'a>,
    slots: [OnceLock<RowEntry>; MAX_WALK_ACQUIRES],
    next: AtomicUsize,
    overflow: AtomicBool,
}

impl<'a> RecordingRows<'a> {
    pub fn new(src: RowSource<'a>) -> Self {
        Self {
            src,
            slots: Default::default(),
            next: AtomicUsize::new(0),
            overflow: AtomicBool::new(false),
        }
    }

    pub fn drain(&mut self, out: &mut Vec<RowEntry>) -> bool {
        let n = (*self.next.get_mut()).min(MAX_WALK_ACQUIRES);
        out.extend(self.slots[..n].iter_mut().filter_map(|c| c.take()));
        !*self.overflow.get_mut()
    }
}

impl HeapRowSource for RecordingRows<'_> {
    fn acquire(&self, shader: u64, source: u32, count: u64) -> Option<(u32, &[u32])> {
        let first = match self.src {
            RowSource::Frozen(s) => s.peek(shader, source, count),
            RowSource::Live(s) => Some(s.lock().ok()?.acquire(shader, source, count)),
        };
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        let Some(cell) = self.slots.get(i) else {
            self.overflow.store(true, Ordering::Relaxed);
            return None;
        };
        let _ = cell.set(RowEntry {
            shader,
            source,
            count,
            first,
        });
        match first {
            Some(f) if f != u32::MAX => Some((f, &[][..])),
            _ => None,
        }
    }
}

/// Heap rows for walks outside the stage (timing replays): allocation through a lock.
#[derive(Default)]
pub struct HeapRows {
    inner: Mutex<RowState>,
}

impl HeapRowSource for HeapRows {
    fn acquire(&self, shader: u64, source: u32, count: u64) -> Option<(u32, &[u32])> {
        let f = self.inner.lock().ok()?.acquire(shader, source, count);
        (f != u32::MAX).then_some((f, &[][..]))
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

    /// `redo_needed` is set exactly when `work.rs` redoes the op serially: a frozen answer that
    /// is missing, or an acquisition past `MAX_WALK_ACQUIRES` (a frozen hit, a declined live
    /// acquisition and a recorded one do not set it).
    #[test]
    fn redo_needed_matches_the_serial_redo_conditions() {
        let r = ImageHeapRequest {
            base: 0x10000,
            size: 4096,
            step: 32,
            first: 0,
            count: 128,
            root_image: 0,
            root_key: psvi_shader::HEAP_ROOT_VALID | 2,
        };
        let mut answers = HeapAnswers::default();
        answers.insert(heap_key(&r), ((1024, Arc::from(Vec::new())), 0));
        let frozen = RecordingHeap::new(HeapSource::Frozen(&answers));
        assert!(frozen.acquire(&r).is_some());
        assert!(!frozen.redo_needed());
        let other = ImageHeapRequest { base: 0x20000, ..r };
        assert!(frozen.acquire(&other).is_none());
        assert!(frozen.redo_needed());

        let m = Mem(vec![0; 1024], 0x10000);
        let live_heap = Mutex::new(placeholder_mirror());
        let live = RecordingHeap::new(HeapSource::Live(&live_heap, &m));
        // Declined by the live heap (unmapped): the walk's own answer, not a redo.
        let unmapped = ImageHeapRequest { base: 0x90000, ..r };
        assert!(live.acquire(&unmapped).is_none());
        assert!(!live.redo_needed());
        for _ in 1..MAX_WALK_ACQUIRES {
            let _ = live.acquire(&r);
        }
        assert!(!live.redo_needed());
        assert!(live.acquire(&r).is_none(), "past the recording bound");
        assert!(live.redo_needed());
    }
}
