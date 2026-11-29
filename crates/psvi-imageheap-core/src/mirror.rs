//! The host mirror of the title's image tables (pure CPU state, one writer).
//!
//! Port of the reference renderer's `ImageHeap` bookkeeping (`renderer/pipeline/imageHeap.cpp`,
//! cited as `ih:LINE`), with one change of design: tables are updated when they change
//! ([`Mirror::apply_written`], [`Mirror::apply_words`]), not refreshed per draw (`ih:357-360`,
//! `Refresh` `ih:407-445`). Everything a shader can observe follows the reference:
//!
//! - a *memory* per table base, following the descriptor's size; a table that idled a frame moves
//!   to a new base of the same size unless it buried words (`ih:349-356`); tables leave after one
//!   idle frame, or [`LARGE_TABLE_IDLE_FRAMES`] for tables of [`MIN_TABLE_BYTES`] and more
//!   (`ih:1357-1368`);
//! - a *view* per (step, lattice-reduced first, probe limit, root key) owning one slot word per
//!   table dword plus a trailing null slot (`ih:363-391`); its kinds only grow, in the order they
//!   are first seen (`Intern`, `ih:618-635`); a view takes table changes when it is next acquired
//!   (`ih:392-395`), so its kinds are those of the table at its acquisitions;
//! - a slot word is `arm << 20 | element`: `arm` = position of the probe's kind in the view's
//!   kinds, `element` = an index into the bindless array shared by all views, one per distinct
//!   [`ElementKey`] (descriptor dwords as the root reads them, dimension, r128, depth view);
//!   element 0 is the null image (`ih:290-292`); entries the translator classifies as kind 0 and
//!   slots no probe reads select it;
//! - an element whose image was replaced is *stale*: its slots move to a new element of the same
//!   descriptor; an element whose memory was unmapped is *buried*: its slots read null until the
//!   descriptor bytes change (`Repoint` `ih:708-757`, `UnmapMemory` `ih:1335-1355`).
//!
//! Batches: slot changes made while batch `b` is resolved are frozen into its [`Packet`] by
//! [`Mirror::finish_batch`]; the record side applies packets in batch order at the head of each
//! batch, so a draw sees exactly the slot words its walk was answered with. Element indices and
//! slot buffers released in batch `b` are reused / destroyed only after the GPU completed `b`
//! ([`Mirror::gpu_completed`]).

use std::ops::Range;
use std::sync::Arc;

use psvi_shader::{Descriptor, HEAP_ROOT_VALID, ImageHeapRequest};
use rustc_hash::FxHashMap;

/// `IR::ImageHeapKindShift`.
pub const KIND_SHIFT: u32 = 20;
/// Element bits of a slot word.
pub const ELEMENT_MASK: u32 = (1 << KIND_SHIFT) - 1;
/// `IR::ImageHeapCapacity` (2^18): the most resident images.
pub const CAPACITY: u32 = 1 << 18;
/// Smaller tables leave after one idle frame (`ih:40-42`).
pub const MIN_TABLE_BYTES: u64 = 64 * 1024;
pub const LARGE_TABLE_IDLE_FRAMES: u32 = 32;

/// Buffer formats with a depth policy (`imageInfo.h:199-215`): k16UNorm, k32Float.
const DEPTH_FORMATS: [u32; 2] = [7, 22];

/// The translator's classification of a table entry for a root (`IR::ImageHeapKind`,
/// ResourceMaterialization.cpp:2269-2289): 0 = reads as null (and `d` zeroed), else
/// `1 + 2 * numeric class + cube`.
pub trait Classifier: Send + Sync {
    fn kind(&self, root_key: u32, d: &mut Descriptor) -> u32;
}

/// [`Classifier`] through the translator library (0 for everything in stub builds).
#[derive(Clone, Copy, Debug, Default)]
pub struct TranslatorClassifier;

impl Classifier for TranslatorClassifier {
    fn kind(&self, root_key: u32, d: &mut Descriptor) -> u32 {
        psvi_shader::image_heap_kind(root_key, d)
    }
}

/// Guest memory as the mirror reads it (whole tables on creation and resize, changed ranges).
pub trait TableSource {
    fn mapped(&self, address: u64, bytes: u64) -> bool;
    /// Fills `out` with the dwords at `address`; false when not readable.
    fn read(&self, address: u64, out: &mut [u32]) -> bool;
}

/// A device buffer of slot words (created by a [`SlotStore`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotBuffer {
    pub id: u32,
    /// Device address the shaders read the words at.
    pub address: u64,
    pub bytes: u64,
}

/// Creates the slot-word buffers views own (device buffers in the GPU heap, fake addresses
/// offline). Retired buffers are listed in the batch's [`Packet`].
pub trait SlotStore: Send {
    fn create(&mut self, bytes: u64) -> Option<SlotBuffer>;
    /// The GPU no longer reads `b` (called once the batch that retired it completed).
    fn free(&mut self, _b: SlotBuffer) {}
}

/// Fake slot buffers: unique, non-overlapping addresses, nothing allocated (offline models).
#[derive(Debug, Default)]
pub struct FakeSlots {
    next: u64,
    ids: u32,
}

/// Base of the fake addresses.
pub const FAKE_SLOT_BASE: u64 = 0x5107_0000_0000;

impl SlotStore for FakeSlots {
    fn create(&mut self, bytes: u64) -> Option<SlotBuffer> {
        let address = FAKE_SLOT_BASE + self.next;
        self.next += bytes.next_multiple_of(256);
        self.ids += 1;
        Some(SlotBuffer {
            id: self.ids,
            address,
            bytes,
        })
    }
}

/// The root as views key it (`HeapRootKey`, kyty_shader.cpp:895-897).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RootKey(pub u32);

impl RootKey {
    pub fn valid(self) -> bool {
        self.0 & HEAP_ROOT_VALID != 0
    }
    /// `Decoder::ImageDimension` (1 1D, 2 1D array, 3 2D, 4 3D, 5 2D array, 6 MSAA, 7 MSAA array).
    pub fn dimension(self) -> u8 {
        (self.0 & 0xff) as u8
    }
    pub fn unfiltered_access_only(self) -> bool {
        self.0 & (1 << 8) != 0
    }
    pub fn depth_compare(self) -> bool {
        self.0 & (1 << 9) != 0
    }
    pub fn r128(self) -> bool {
        self.0 & (1 << 10) != 0
    }
    /// Dwords a probe reads (`ih:487`).
    pub fn descriptor_dwords(self) -> usize {
        if self.r128() { 4 } else { 8 }
    }
}

/// Identity of a bindless element (`ImageHeap::Key`, imageHeap.h:89-96).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ElementKey {
    pub dwords: [u32; 8],
    pub dimension: u8,
    pub r128: bool,
    pub depth_view: bool,
}

impl ElementKey {
    /// Guest address of the texture (T# BASE, 256-byte units in dwords 0-1).
    pub fn address(&self) -> u64 {
        (u64::from(self.dwords[0]) | (u64::from(self.dwords[1] & 0xff) << 32)) << 8
    }
}

/// XXH3 of the descriptor words (`Hash`, `ih:263-265`).
fn hash_words(w: &[u32; 8]) -> u64 {
    let mut b = [0u8; 32];
    for (i, x) in w.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
    }
    xxhash_rust::xxh3::xxh3_64(&b)
}

/// State of an element (`ImageHeap::State`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Live,
    /// Its image was replaced: its slots move to a new element of its descriptor.
    Stale,
    /// Its memory was unmapped: its slots read null until their descriptor changes.
    Buried,
}

/// What the GPU side knows about an element's texture (guest range, for invalidation events).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureInfo {
    pub range: Range<u64>,
    pub bytes: u64,
}

/// A bindless element.
#[derive(Clone, Debug)]
pub struct Element {
    pub key: ElementKey,
    pub kind: u32,
    /// Slots of all views that select it.
    pub refs: u32,
    pub state: State,
    /// Set once resolved (`None`: not resolved, or it resolved to the null image).
    pub texture: Option<TextureInfo>,
    /// (view id, slot) pairs that selected it (entries go stale when the slot moves on).
    users: Vec<(u64, u32)>,
}

impl Element {
    fn empty() -> Self {
        Self {
            key: ElementKey {
                dwords: [0; 8],
                dimension: 0,
                r128: false,
                depth_view: false,
            },
            kind: 0,
            refs: 0,
            state: State::Live,
            texture: None,
            users: Vec::new(),
        }
    }
}

/// The answer to an acquisition (`IR::ImageHeapView`).
#[derive(Clone, Debug)]
pub struct Answer {
    /// Device address of the view's slot words.
    pub slots: u64,
    /// Table dwords; keys past it select the trailing null slot.
    pub slot_count: u32,
    /// One representative descriptor per kind, in arm order.
    pub kinds: Arc<[Descriptor]>,
}

impl Answer {
    /// Same answer for the walk (address, slot count, kinds).
    pub fn same(&self, o: &Answer) -> bool {
        self.slots == o.slots
            && self.slot_count == o.slot_count
            && (Arc::ptr_eq(&self.kinds, &o.kinds) || self.kinds[..] == o.kinds[..])
    }
}

/// Every field of a request: the key of frozen answers.
pub type RequestKey = (u64, u64, u64, u64, u64, u32);

pub fn request_key(r: &ImageHeapRequest) -> RequestKey {
    (r.base, r.size, r.step, r.first, r.count, r.root_key)
}

struct View {
    id: u64,
    step: u64,
    first: u64,
    count: u64,
    /// Probes a key domain allows, if fewer (`u64::MAX`: unbounded).
    limit: u64,
    root: RootKey,
    /// One per table dword plus a trailing null slot.
    slots: Vec<u32>,
    kind_keys: Vec<u32>,
    kinds: Arc<[Descriptor]>,
    buffer: SlotBuffer,
    /// Slots to upload.
    dirty: (usize, usize),
    /// Table bytes changed since it was probed.
    changed: (u64, u64),
    /// Frame of its last acquisition (budget).
    last_frame: u64,
}

struct Memory {
    base: u64,
    size: u64,
    words: Vec<u32>,
    /// Buried words: their descriptor hashes.
    dead: FxHashMap<u32, u64>,
    /// Draw that last acquired it.
    draw: u64,
    idle: u32,
    views: Vec<View>,
}

/// Slot words to upload into one buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotUpload {
    /// Device address of the view's slot words (its buffer's base).
    pub address: u64,
    pub offset_words: u32,
    pub words: Vec<u32>,
}

/// An element to resolve and write into the bindless array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NewElement {
    pub index: u32,
    pub key: ElementKey,
    pub kind: u32,
}

/// What batch `batch` needs on the GPU before its first draw, in this order: the descriptor
/// writes of `new_elements` (resolved by the GPU side), then `uploads`. `released` elements and
/// `retired` buffers may still be read by earlier batches; they are recycled after the GPU
/// completed `batch`.
#[derive(Clone, Debug, Default)]
pub struct Packet {
    pub batch: u64,
    pub new_elements: Vec<NewElement>,
    pub uploads: Vec<SlotUpload>,
    pub released: Vec<u32>,
    pub retired: Vec<SlotBuffer>,
    /// Guest ranges of textures whose descriptor changed at the same address (mips newly in
    /// range, K6 A1): the texture cache must read them again before the new elements resolve.
    pub reread: Vec<Range<u64>>,
}

impl Packet {
    pub fn is_empty(&self) -> bool {
        self.new_elements.is_empty()
            && self.uploads.is_empty()
            && self.released.is_empty()
            && self.retired.is_empty()
            && self.reread.is_empty()
    }
    pub fn upload_bytes(&self) -> u64 {
        self.uploads.iter().map(|u| u.words.len() as u64 * 4).sum()
    }
}

/// Counters (per mirror).
#[derive(Clone, Copy, Debug, Default)]
pub struct Counters {
    pub acquires: u64,
    pub acquire_misses: u64,
    pub memories_created: u64,
    pub memories_moved: u64,
    pub memories_dropped: u64,
    pub views_created: u64,
    pub views_evicted: u64,
    /// Dwords read from guest memory (table loads and change ranges).
    pub dwords_read: u64,
    /// Dwords whose value changed.
    pub dwords_changed: u64,
    pub probes_updated: u64,
    pub probes_skipped: u64,
    pub elements_created: u64,
    pub elements_released: u64,
    pub elements_marked: u64,
    /// Interns refused because the bindless array is full (the slot reads null).
    pub capacity_failures: u64,
    pub repoints: u64,
}

/// Grows `r` to cover `[a, b)`.
fn widen<T: Ord + Copy>(r: &mut (T, T), a: T, b: T) {
    if r.0 == r.1 {
        *r = (a, b);
    } else {
        r.0 = r.0.min(a);
        r.1 = r.1.max(b);
    }
}

/// Probes at `first + k * step` whose first dword lies within `size` bytes (`ih:63-66`).
fn probes(size: u64, first: u64, step: u64) -> u64 {
    if size >= first + 4 {
        (size - first - 4) / step + 1
    } else {
        0
    }
}

/// The image heap's CPU state. One writer (the resolve post-pass / serial walks).
pub struct Mirror {
    classifier: Box<dyn Classifier>,
    store: Box<dyn SlotStore>,
    memories: Vec<Memory>,
    draw: u64,
    suspend_draw: u64,
    frame: u64,
    /// Batch being resolved.
    batch: u64,
    completed: Option<u64>,
    elements: Vec<Element>,
    index: FxHashMap<ElementKey, u32>,
    free: Vec<u32>,
    /// (batch, element) released, reusable once the GPU completed the batch.
    retired: std::collections::VecDeque<(u64, u32)>,
    pending: Vec<u32>,
    released: Vec<u32>,
    retired_buffers: Vec<SlotBuffer>,
    retired_slots: std::collections::VecDeque<(u64, SlotBuffer)>,
    reread: Vec<Range<u64>>,
    marked: Vec<u32>,
    next_view_id: u64,
    view_index: FxHashMap<u64, (usize, usize)>,
    capacity: u32,
    /// Most resident elements before idle views are evicted (budget; `u32::MAX`: none).
    pub element_budget: u32,
    pub counters: Counters,
    scratch: Vec<u32>,
}

impl Mirror {
    pub fn new(classifier: Box<dyn Classifier>, store: Box<dyn SlotStore>, capacity: u32) -> Self {
        let mut elements = Vec::with_capacity(1024);
        elements.push(Element::empty());
        Self {
            classifier,
            store,
            memories: Vec::new(),
            draw: 1,
            suspend_draw: 0,
            frame: 0,
            batch: 0,
            completed: None,
            elements,
            index: FxHashMap::default(),
            free: Vec::new(),
            retired: Default::default(),
            pending: Vec::new(),
            released: Vec::new(),
            retired_buffers: Vec::new(),
            retired_slots: Default::default(),
            reread: Vec::new(),
            marked: Vec::new(),
            next_view_id: 1,
            view_index: FxHashMap::default(),
            capacity: capacity.clamp(1, CAPACITY),
            element_budget: u32::MAX,
            counters: Counters::default(),
            scratch: Vec::new(),
        }
    }

    /// Offline mirror: translator classification, fake slot addresses.
    pub fn offline() -> Self {
        Self::new(
            Box::new(TranslatorClassifier),
            Box::new(FakeSlots::default()),
            CAPACITY,
        )
    }

    /// `ImageHeap::BeginDraw`: one per draw or dispatch, before its walks acquire.
    pub fn begin_draw(&mut self) {
        self.draw += 1;
    }

    /// Starts resolving batch `batch` (monotonic; the record side applies packets in order).
    pub fn begin_batch(&mut self, batch: u64) {
        self.batch = batch;
    }

    /// The GPU completed every batch up to `batch`: released elements become reusable.
    pub fn gpu_completed(&mut self, batch: u64) {
        let c = self.completed.map_or(batch, |c| c.max(batch));
        self.completed = Some(c);
        while let Some(&(b, buf)) = self.retired_slots.front() {
            if b > c {
                break;
            }
            self.store.free(buf);
            self.retired_slots.pop_front();
        }
    }

    pub fn elements(&self) -> &[Element] {
        &self.elements
    }

    /// Live elements (selected by some slot).
    pub fn live_elements(&self) -> usize {
        self.elements.iter().skip(1).filter(|e| e.refs != 0).count()
    }

    pub fn table_count(&self) -> usize {
        self.memories.len()
    }

    pub fn view_count(&self) -> usize {
        self.memories.iter().map(|m| m.views.len()).sum()
    }

    /// `ImageHeap::RunGarbageCollector` at a suspend point (frame boundary).
    pub fn suspend_point(&mut self) {
        let sd = self.suspend_draw;
        let mut i = 0;
        while i < self.memories.len() {
            let m = &mut self.memories[i];
            m.idle = if m.draw > sd { 0 } else { m.idle + 1 };
            let keep = m.idle
                < if m.size < MIN_TABLE_BYTES {
                    1
                } else {
                    LARGE_TABLE_IDLE_FRAMES
                };
            if keep {
                i += 1;
            } else {
                self.drop_memory(i);
                self.counters.memories_dropped += 1;
            }
        }
        self.suspend_draw = self.draw;
        self.frame += 1;
        self.enforce_budget();
    }

    /// Over budget: views not acquired this or the previous frame leave (oldest first); they
    /// are rebuilt on their next acquisition. Never touches a view a pending draw may read
    /// (every view acquired in the last frame stays).
    fn enforce_budget(&mut self) {
        if (self.live_elements() as u64) <= u64::from(self.element_budget) {
            return;
        }
        let mut idle: Vec<(u64, usize, u64)> = Vec::new();
        for (mi, m) in self.memories.iter().enumerate() {
            for v in &m.views {
                if v.last_frame + 1 < self.frame {
                    idle.push((v.last_frame, mi, v.id));
                }
            }
        }
        idle.sort_unstable();
        for (_, mi, id) in idle {
            if (self.live_elements() as u64) <= u64::from(self.element_budget) {
                break;
            }
            if let Some(vi) = self.memories[mi].views.iter().position(|v| v.id == id) {
                self.drop_view(mi, vi);
                self.counters.views_evicted += 1;
            }
        }
        self.reindex();
    }

    fn reindex(&mut self) {
        self.view_index.clear();
        for (mi, m) in self.memories.iter().enumerate() {
            for (vi, v) in m.views.iter().enumerate() {
                self.view_index.insert(v.id, (mi, vi));
            }
        }
    }

    fn drop_view(&mut self, mi: usize, vi: usize) {
        let v = self.memories[mi].views.remove(vi);
        for p in 0..v.count {
            let s = ((v.first + p * v.step) / 4) as usize;
            if let Some(&w) = v.slots.get(s) {
                self.release(w);
            }
        }
        self.retired_buffers.push(v.buffer);
    }

    fn drop_memory(&mut self, i: usize) {
        while !self.memories[i].views.is_empty() {
            self.drop_view(i, 0);
        }
        self.memories.remove(i);
        self.reindex();
    }

    // ---------------------------------------------------------------------------------------
    // Change input

    /// Guest bytes `range` may have changed: re-reads what overlaps resident tables and takes
    /// the changed dwords (the change-driven replacement of `Refresh`, `ih:407-445`). Returns
    /// the number of changed dwords. A range that cannot be read leaves the table as it was
    /// and returns `None`.
    pub fn apply_written(&mut self, range: Range<u64>, src: &dyn TableSource) -> Option<u64> {
        let mut changed = 0;
        let mut scratch = std::mem::take(&mut self.scratch);
        let mut ok = true;
        for m in &mut self.memories {
            let a = range.start.max(m.base) & !3;
            let b = range
                .end
                .min(m.base + m.size)
                .next_multiple_of(4)
                .min(m.base + m.size);
            if a >= b {
                continue;
            }
            let n = ((b - a) / 4) as usize;
            scratch.resize(n, 0);
            if !src.read(a, &mut scratch[..n]) {
                ok = false;
                continue;
            }
            self.counters.dwords_read += n as u64;
            changed += take_words(m, a, &scratch[..n], &mut self.counters);
        }
        self.scratch = scratch;
        ok.then_some(changed)
    }

    /// Exact new contents of guest dwords at `address` (e.g. from a write log). Returns the
    /// number of changed dwords.
    pub fn apply_words(&mut self, address: u64, words: &[u32]) -> u64 {
        let end = address + words.len() as u64 * 4;
        let mut changed = 0;
        for m in &mut self.memories {
            let a = address.max(m.base);
            let b = end.min(m.base + m.size);
            if a >= b || (a - address) % 4 != 0 {
                continue;
            }
            let o = ((a - address) / 4) as usize;
            let n = ((b - a) / 4) as usize;
            changed += take_words(m, a, &words[o..o + n], &mut self.counters);
        }
        changed
    }

    /// Changed descriptor slots of a registered table (`psvi-coherence` reports
    /// `slot_size`-byte slot indices from `base`): re-reads those slots.
    pub fn apply_slots(
        &mut self,
        base: u64,
        slot_size: u32,
        slots: &[u32],
        src: &dyn TableSource,
    ) -> Option<u64> {
        let mut total = 0;
        let mut ok = true;
        let mut i = 0;
        while i < slots.len() {
            let mut j = i + 1;
            while j < slots.len() && slots[j] == slots[j - 1] + 1 {
                j += 1;
            }
            let a = base + u64::from(slots[i]) * u64::from(slot_size);
            let b = base + (u64::from(slots[j - 1]) + 1) * u64::from(slot_size);
            match self.apply_written(a..b, src) {
                Some(n) => total += n,
                None => ok = false,
            }
            i = j;
        }
        ok.then_some(total)
    }

    /// The texels behind `range` were replaced while descriptors may be unchanged (K6 A2/A3:
    /// streamer ReadFile/UnmapToPrt, dynamic resources, slot reuse with identical bytes, mips
    /// newly in range): every element whose texture overlaps becomes stale, so its slots move
    /// to a new element that is resolved again. Returns the elements marked.
    pub fn memory_replaced(&mut self, range: Range<u64>) -> usize {
        let hit: Vec<u32> = self.overlapping(&range);
        for &i in &hit {
            self.mark(i, State::Stale);
        }
        self.repoint();
        hit.len()
    }

    /// Guest `range` was unmapped (`UnmapMemory`, `ih:1335-1355`): tables there leave, and
    /// elements whose texture lies there read null until their descriptors change.
    pub fn unmapped(&mut self, range: Range<u64>) -> usize {
        let mut i = 0;
        while i < self.memories.len() {
            let m = &self.memories[i];
            if range.start < m.base + m.size && m.base < range.end {
                self.drop_memory(i);
                self.counters.memories_dropped += 1;
            } else {
                i += 1;
            }
        }
        let hit = self.overlapping(&range);
        for &e in &hit {
            self.mark(e, State::Buried);
        }
        self.repoint();
        hit.len()
    }

    /// An element's texture changed identity (the GPU side found another image for its key):
    /// its slots move to a new element.
    pub fn element_changed(&mut self, index: u32) {
        if (index as usize) < self.elements.len() && index != 0 {
            self.mark(index, State::Stale);
            self.repoint();
        }
    }

    fn overlapping(&self, range: &Range<u64>) -> Vec<u32> {
        self.elements
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, e)| {
                e.refs != 0
                    && e.state == State::Live
                    && e.texture
                        .as_ref()
                        .is_some_and(|t| t.range.start < range.end && range.start < t.range.end)
            })
            .map(|(i, _)| i as u32)
            .collect()
    }

    // ---------------------------------------------------------------------------------------
    // Acquire

    /// `ImageHeap::Acquire` (`ih:330-405`): the view of `request`, created or updated with the
    /// table changes since its last acquisition. `None` when the request is malformed or the
    /// table is not mapped.
    pub fn acquire(&mut self, request: &ImageHeapRequest, src: &dyn TableSource) -> Option<Answer> {
        self.counters.acquires += 1;
        let size = request.size & !3;
        if request.count == 0
            || request.step == 0
            || (request.base | request.first | request.step) & 3 != 0
            || !RootKey(request.root_key).valid()
        {
            return None;
        }
        let draw = self.draw;
        let mut mi = self.memories.iter().position(|m| m.base == request.base);
        // A table follows its descriptor's size, as the first program of a draw acquires it.
        if mi.is_none_or(|i| self.memories[i].size != size && self.memories[i].draw != draw) {
            if !src.mapped(request.base, size) {
                return None;
            }
            if mi.is_none() {
                // The guest republishes tables at new bases; a copy that idled a frame moves
                // there, unless it buried words, which a new table resolves.
                let sd = self.suspend_draw;
                mi = self.memories.iter().position(|m| {
                    m.size == size && m.idle != 0 && m.draw <= sd && m.dead.is_empty()
                });
                if mi.is_some() {
                    self.counters.memories_moved += 1;
                }
            }
            let i = match mi {
                Some(i) => i,
                None => {
                    self.memories.push(Memory {
                        base: 0,
                        size: 0,
                        words: Vec::new(),
                        dead: FxHashMap::default(),
                        draw: 0,
                        idle: 0,
                        views: Vec::new(),
                    });
                    self.counters.memories_created += 1;
                    self.memories.len() - 1
                }
            };
            if !self.resize(i, request.base, size, src) {
                return None;
            }
            mi = Some(i);
        }
        let i = mi?;
        self.memories[i].draw = draw;
        let bytes = self.memories[i].size;
        let probe_n = probes(size, request.first, request.step);
        let limit = if request.count < probe_n {
            request.count
        } else {
            u64::MAX
        };
        // Slots are indexed by table dword, so unbounded requests share their lattice's view.
        let first = if limit == u64::MAX {
            request.first % request.step
        } else {
            request.first
        };
        let root = RootKey(request.root_key);
        let frame = self.frame;
        let vi = match self.memories[i].views.iter().position(|v| {
            v.step == request.step && v.first == first && v.limit == limit && v.root == root
        }) {
            Some(vi) => {
                let (b, e) = std::mem::take(&mut self.memories[i].views[vi].changed);
                if b != e {
                    self.update_probes(i, vi, b, e);
                }
                vi
            }
            None => {
                self.counters.acquire_misses += 1;
                let count = limit.min(probes(bytes, first, request.step));
                let buffer = self.store.create(slot_buffer_bytes(bytes))?;
                let id = self.next_view_id;
                self.next_view_id += 1;
                let words = (bytes / 4) as usize + 1;
                self.memories[i].views.push(View {
                    id,
                    step: request.step,
                    first,
                    count,
                    limit,
                    root,
                    slots: vec![0; words],
                    kind_keys: Vec::new(),
                    kinds: Arc::from(Vec::new()),
                    buffer,
                    // The first upload also clears the slots no probe selects.
                    dirty: (0, words),
                    changed: (0, 0),
                    last_frame: frame,
                });
                let vi = self.memories[i].views.len() - 1;
                self.view_index.insert(id, (i, vi));
                self.counters.views_created += 1;
                self.update_probes(i, vi, 0, bytes);
                vi
            }
        };
        let v = &mut self.memories[i].views[vi];
        v.last_frame = frame;
        Some(Answer {
            slots: v.buffer.address,
            slot_count: (v.slots.len() - 1) as u32,
            kinds: Arc::clone(&v.kinds),
        })
    }

    /// `ImageHeap::Resize` (`ih:795-831`) plus the whole-table read the next refresh made.
    fn resize(&mut self, i: usize, base: u64, size: u64, src: &dyn TableSource) -> bool {
        let n = (size / 4) as usize;
        let mut words = vec![0u32; n];
        if n != 0 && !src.read(base, &mut words) {
            return false;
        }
        self.counters.dwords_read += n as u64;
        let m = &mut self.memories[i];
        m.base = base;
        m.size = size;
        m.dead.retain(|&w, _| (w as usize) < n);
        // The resident copy (from the old base, if it moved) keeps its prefix; the next refresh
        // read the whole table as one run and took the differing span (`ih:799-809`, `:430-443`).
        m.words.resize(n, 0);
        let mut first = 0;
        let mut last = n;
        while first < last && m.words[first] == words[first] {
            first += 1;
        }
        while first < last && m.words[last - 1] == words[last - 1] {
            last -= 1;
        }
        if first != last {
            m.words = words;
            for v in &mut m.views {
                widen(&mut v.changed, first as u64 * 4, last as u64 * 4);
            }
        }
        let mut shrink: Vec<(usize, Vec<usize>)> = Vec::new();
        for (vi, v) in self.memories[i].views.iter().enumerate() {
            let count = v.limit.min(probes(size, v.first, v.step));
            let gone: Vec<usize> = (count..v.count)
                .map(|p| ((v.first + p * v.step) / 4) as usize)
                .collect();
            if !gone.is_empty() {
                shrink.push((vi, gone));
            }
        }
        for (vi, gone) in shrink {
            for s in gone {
                self.assign(i, vi, s, 0);
            }
        }
        let mut retire = Vec::new();
        let mut fresh = Vec::new();
        for (vi, v) in self.memories[i].views.iter_mut().enumerate() {
            v.count = v.limit.min(probes(size, v.first, v.step));
            let old = v.slots.len();
            v.slots.resize(n + 1, 0);
            v.dirty.1 = v.dirty.1.min(v.slots.len());
            v.dirty.0 = v.dirty.0.min(v.dirty.1);
            if v.slots.len() as u64 * 4 > v.buffer.bytes {
                retire.push(v.buffer);
                fresh.push(vi);
                let len = v.slots.len();
                widen(&mut v.dirty, 0, len);
            } else if old < v.slots.len() {
                // Device words past the old end may hold stale slots.
                let len = v.slots.len();
                widen(&mut v.dirty, old, len);
            }
        }
        self.retired_buffers.extend(retire);
        for vi in fresh {
            match self.store.create(slot_buffer_bytes(size)) {
                Some(b) => self.memories[i].views[vi].buffer = b,
                None => return false,
            }
        }
        true
    }

    /// `UpdateProbes` (`ih:474-498`) over the table bytes `[begin, end)`.
    fn update_probes(&mut self, mi: usize, vi: usize, begin: u64, end: u64) {
        let (first, step, count, root) = {
            let v = &self.memories[mi].views[vi];
            (v.first, v.step, v.count, v.root)
        };
        let bytes = root.descriptor_dwords() as u64 * 4;
        let mut probe = if begin < first + bytes {
            0
        } else {
            (begin - first - bytes) / step + 1
        };
        while probe < count && first + probe * step < end {
            if self.probe_unchanged(mi, vi, probe) {
                self.counters.probes_skipped += 1;
            } else {
                self.counters.probes_updated += 1;
                self.update_probe(mi, vi, probe);
            }
            probe += 1;
        }
    }

    /// `ProbeUnchanged` (`ih:500-560`): the slot already selects a live element whose key is
    /// the probe's descriptor as this view reads it.
    fn probe_unchanged(&self, mi: usize, vi: usize, probe: u64) -> bool {
        let m = &self.memories[mi];
        let v = &m.views[vi];
        let offset = ((v.first + probe * v.step) / 4) as usize;
        let entry = v.slots[offset];
        let index = (entry & ELEMENT_MASK) as usize;
        if index == 0 || index >= self.elements.len() {
            return false;
        }
        let e = &self.elements[index];
        if e.state != State::Live
            || e.refs == 0
            || e.key.r128 != v.root.r128()
            || e.key.dimension != v.root.dimension()
        {
            return false;
        }
        let n = v.root.descriptor_dwords().min(m.words.len() - offset);
        m.words[offset..offset + n] == e.key.dwords[..n]
            && e.key.dwords[n..].iter().all(|&w| w == 0)
    }

    /// `UpdateProbe` (`ih:562-584`).
    fn update_probe(&mut self, mi: usize, vi: usize, probe: u64) {
        let (offset, root) = {
            let v = &self.memories[mi].views[vi];
            (((v.first + probe * v.step) / 4) as usize, v.root)
        };
        let m = &mut self.memories[mi];
        let mut d = Descriptor {
            dwords: [0; 8],
            dword_count: 8,
        };
        let n = root.descriptor_dwords().min(m.words.len() - offset);
        d.dwords[..n].copy_from_slice(&m.words[offset..offset + n]);
        // A buried word stays null in every view until its descriptor changes.
        if let Some(&h) = m.dead.get(&(offset as u32)) {
            if h == hash_words(&d.dwords) {
                self.assign(mi, vi, offset, 0);
                return;
            }
            m.dead.remove(&(offset as u32));
        }
        let mut probe_d = d;
        let kind = self.classifier.kind(root.0, &mut probe_d);
        if kind == 0 {
            self.assign(mi, vi, offset, 0);
            return;
        }
        let format = (d.dwords[1] >> 20) & 0x1ff;
        let key = ElementKey {
            dwords: d.dwords,
            dimension: root.dimension(),
            r128: root.r128(),
            depth_view: root.depth_compare() && DEPTH_FORMATS.contains(&format),
        };
        let entry = self.intern(mi, vi, kind, &key, &probe_d);
        self.assign(mi, vi, offset, entry);
    }

    /// `Assign` (`ih:586-591`).
    fn assign(&mut self, mi: usize, vi: usize, slot: usize, entry: u32) {
        let v = &mut self.memories[mi].views[vi];
        let previous = std::mem::replace(&mut v.slots[slot], entry);
        if previous != entry {
            widen(&mut v.dirty, slot, slot + 1);
            let id = v.id;
            let index = (entry & ELEMENT_MASK) as usize;
            if index != 0 {
                self.add_user(index, id, slot as u32);
                // K6 A1: a descriptor edited in place at the same base address (BASE_LEVEL,
                // WIDTH/HEIGHT or level count) brings mips into range that were not resident
                // when the texture was first read: its bytes must be read again.
                let old = (previous & ELEMENT_MASK) as usize;
                if old != 0
                    && let Some(t) = &self.elements[old].texture
                    && self.elements[old].key.address() == self.elements[index].key.address()
                    && self.elements[old].key.dwords != self.elements[index].key.dwords
                {
                    self.reread.push(t.range.clone());
                }
            }
        }
        self.release(previous);
    }

    /// `AddUser` (`ih:593-616`): entries of slots that moved on are pruned once they pile up.
    fn add_user(&mut self, index: usize, id: u64, slot: u32) {
        let e = &self.elements[index];
        if e.users.len() >= 64 && e.users.len() >= 2 * e.refs as usize {
            let (memories, view_index) = (&self.memories, &self.view_index);
            let keep = |&(vid, s): &(u64, u32)| {
                view_index.get(&vid).is_some_and(|&(mi, vi)| {
                    memories[mi].views[vi]
                        .slots
                        .get(s as usize)
                        .is_some_and(|w| w & ELEMENT_MASK == index as u32)
                })
            };
            let users: Vec<(u64, u32)> = e.users.iter().copied().filter(keep).collect();
            self.elements[index].users = users;
        }
        self.elements[index].users.push((id, slot));
    }

    /// `Intern` (`ih:618-635`). Returns the slot word (0 when the array is full).
    fn intern(
        &mut self,
        mi: usize,
        vi: usize,
        kind: u32,
        key: &ElementKey,
        rep: &Descriptor,
    ) -> u32 {
        let index = match self.index.get(key) {
            Some(&i) => i,
            None => {
                let Some(i) = self.allocate() else {
                    self.counters.capacity_failures += 1;
                    return 0;
                };
                let e = &mut self.elements[i as usize];
                e.key = *key;
                e.kind = kind;
                self.index.insert(*key, i);
                self.pending.push(i);
                self.counters.elements_created += 1;
                i
            }
        };
        let v = &mut self.memories[mi].views[vi];
        let arm = match v.kind_keys.iter().position(|&k| k == kind) {
            Some(a) => a,
            None => {
                v.kind_keys.push(kind);
                let mut k = v.kinds.to_vec();
                k.push(*rep);
                v.kinds = k.into();
                v.kind_keys.len() - 1
            }
        };
        self.elements[index as usize].refs += 1;
        (arm as u32) << KIND_SHIFT | index
    }

    /// `Release` (`ih:637-660`).
    fn release(&mut self, entry: u32) {
        let index = (entry & ELEMENT_MASK) as usize;
        if index == 0 || index >= self.elements.len() {
            return;
        }
        let e = &mut self.elements[index];
        e.refs = e.refs.saturating_sub(1);
        if e.refs != 0 {
            return;
        }
        e.users.clear();
        self.mark(index as u32, State::Stale);
        self.released.push(index as u32);
        self.counters.elements_released += 1;
    }

    /// `Mark` (`ih:673-684`): unlists the element, so its descriptor interns a new one.
    fn mark(&mut self, index: u32, state: State) {
        let e = &mut self.elements[index as usize];
        e.state = state;
        if e.refs != 0 {
            self.marked.push(index);
            self.counters.elements_marked += 1;
        }
        if self.index.get(&e.key) == Some(&index) {
            self.index.remove(&e.key);
        }
    }

    /// `Repoint` (`ih:708-757`): moves the slots of every view off marked elements.
    fn repoint(&mut self) {
        if self.marked.is_empty() {
            return;
        }
        self.counters.repoints += 1;
        self.marked.sort_unstable();
        self.marked.dedup();
        let marked = std::mem::take(&mut self.marked);
        let mut visits: Vec<(usize, usize, u32)> = Vec::new();
        for index in marked {
            let e = &self.elements[index as usize];
            if e.refs == 0 || e.state == State::Live {
                continue;
            }
            for &(id, slot) in &e.users {
                let Some(&(mi, vi)) = self.view_index.get(&id) else {
                    continue;
                };
                let v = &self.memories[mi].views[vi];
                let s = u64::from(slot) * 4;
                if v.slots
                    .get(slot as usize)
                    .is_none_or(|w| w & ELEMENT_MASK != index)
                    || s < v.first
                    || (s - v.first) % v.step != 0
                    || (s - v.first) / v.step >= v.count
                {
                    continue;
                }
                visits.push((mi, vi, slot));
            }
        }
        visits.sort_unstable();
        visits.dedup();
        for (mi, vi, slot) in visits {
            let entry = self.memories[mi].views[vi].slots[slot as usize];
            let index = (entry & ELEMENT_MASK) as usize;
            let e = &self.elements[index];
            match e.state {
                State::Buried => {
                    let h = hash_words(&e.key.dwords);
                    self.memories[mi].dead.insert(slot, h);
                    self.assign(mi, vi, slot as usize, 0);
                }
                State::Stale => {
                    let (key, kind) = (e.key, e.kind);
                    let rep = Descriptor {
                        dwords: key.dwords,
                        dword_count: 8,
                    };
                    let w = self.intern(mi, vi, kind, &key, &rep);
                    self.assign(mi, vi, slot as usize, w);
                }
                State::Live => {}
            }
        }
    }

    /// `Allocate` (`ih:771-793`): a retired index whose batch the GPU completed, a free one, or
    /// a new one (`None`: the array is full).
    fn allocate(&mut self) -> Option<u32> {
        while let Some(&(b, i)) = self.retired.front() {
            if self.completed.is_some_and(|c| c >= b) {
                self.free.push(i);
                self.retired.pop_front();
            } else {
                break;
            }
        }
        if let Some(i) = self.free.pop() {
            self.elements[i as usize] = Element::empty();
            return Some(i);
        }
        if self.elements.len() as u32 >= self.capacity {
            return None;
        }
        self.elements.push(Element::empty());
        Some((self.elements.len() - 1) as u32)
    }

    // ---------------------------------------------------------------------------------------
    // Batches

    /// Freezes the batch's changes (`Commit`'s slot uploads, `ih:1222-1290`, and `Retire`,
    /// `ih:662-671`): slot words to upload, new elements to resolve, released elements and
    /// slot buffers to recycle after the GPU completed the batch.
    pub fn finish_batch(&mut self) -> Packet {
        let mut p = Packet {
            batch: self.batch,
            ..Default::default()
        };
        for m in &mut self.memories {
            for v in &mut m.views {
                let (a, b) = std::mem::take(&mut v.dirty);
                if a < b {
                    p.uploads.push(SlotUpload {
                        address: v.buffer.address,
                        offset_words: a as u32,
                        words: v.slots[a..b].to_vec(),
                    });
                }
            }
        }
        let elements = &self.elements;
        p.new_elements = self
            .pending
            .drain(..)
            .filter(|&i| elements[i as usize].refs != 0)
            .map(|i| NewElement {
                index: i,
                key: elements[i as usize].key,
                kind: elements[i as usize].kind,
            })
            .collect();
        // Released elements: not yet reusable (earlier batches may select them).
        let released = std::mem::take(&mut self.released);
        for &i in &released {
            if self.elements[i as usize].refs == 0 {
                self.retired.push_back((self.batch, i));
                p.released.push(i);
            }
        }
        p.reread = std::mem::take(&mut self.reread);
        p.reread.sort_unstable_by_key(|r| (r.start, r.end));
        p.reread.dedup();
        p.retired = std::mem::take(&mut self.retired_buffers);
        for &b in &p.retired {
            self.retired_slots.push_back((self.batch, b));
        }
        p
    }

    /// Whether `address` is the slot buffer of a resident view (answers for gone views must
    /// not be republished).
    pub fn slot_buffer_live(&self, address: u64) -> bool {
        self.memories
            .iter()
            .any(|m| m.views.iter().any(|v| v.buffer.address == address))
    }

    /// Records what an element resolved to (guest range for invalidation events).
    pub fn set_texture(&mut self, index: u32, texture: Option<TextureInfo>) {
        if let Some(e) = self.elements.get_mut(index as usize) {
            e.texture = texture;
        }
    }

    // ---------------------------------------------------------------------------------------
    // Inspection (verification, statistics)

    /// The slot words of the view a request maps to (no side effects); `None` if absent.
    pub fn view_slots(&self, request: &ImageHeapRequest) -> Option<(&[u32], &[Descriptor])> {
        let (mi, vi) = self.find_view(request)?;
        let v = &self.memories[mi].views[vi];
        Some((&v.slots, &v.kinds))
    }

    /// Table words of the memory at `base`.
    pub fn table_words(&self, base: u64) -> Option<&[u32]> {
        self.memories
            .iter()
            .find(|m| m.base == base)
            .map(|m| &m.words[..])
    }

    fn find_view(&self, request: &ImageHeapRequest) -> Option<(usize, usize)> {
        let size = request.size & !3;
        let mi = self.memories.iter().position(|m| m.base == request.base)?;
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
        let vi = self.memories[mi].views.iter().position(|v| {
            v.step == request.step
                && v.first == first
                && v.limit == limit
                && v.root == RootKey(request.root_key)
        })?;
        Some((mi, vi))
    }

    /// Checks the slot words of the view `request` maps to against the reference's semantics,
    /// recomputed from the resident table words: every probe's word is `arm << 20 | element`
    /// with `kinds[arm]` of the probe's kind and a live element whose key is the probe's
    /// descriptor (or 0 for kind 0 and buried words); every other slot, including the trailing
    /// null slot, is 0. Element numbers are host allocations, so they are compared as identities
    /// (one element per key across all views), not as numbers.
    pub fn check_view(&self, request: &ImageHeapRequest) -> Result<ViewCheck, String> {
        let (mi, vi) = self.find_view(request).ok_or("no view")?;
        let m = &self.memories[mi];
        let v = &m.views[vi];
        let mut c = ViewCheck::default();
        let mut probe_slot = vec![false; v.slots.len()];
        for p in 0..v.count {
            let offset = ((v.first + p * v.step) / 4) as usize;
            probe_slot[offset] = true;
            c.probes += 1;
            let w = v.slots[offset];
            let mut d = Descriptor {
                dwords: [0; 8],
                dword_count: 8,
            };
            let n = v.root.descriptor_dwords().min(m.words.len() - offset);
            d.dwords[..n].copy_from_slice(&m.words[offset..offset + n]);
            let dead = m
                .dead
                .get(&(offset as u32))
                .is_some_and(|&h| h == hash_words(&d.dwords));
            let mut probe_d = d;
            let kind = self.classifier.kind(v.root.0, &mut probe_d);
            if kind == 0 || dead {
                if w != 0 {
                    return Err(format!("slot {offset}: null entry has word {w:#x}"));
                }
                c.null += 1;
                continue;
            }
            let arm = (w >> KIND_SHIFT) as usize;
            let index = (w & ELEMENT_MASK) as usize;
            if index == 0 {
                if self.counters.capacity_failures == 0 {
                    return Err(format!(
                        "slot {offset}: kind {kind} entry selects the null image"
                    ));
                }
                c.null += 1;
                continue;
            }
            if v.kind_keys.get(arm) != Some(&kind) {
                return Err(format!(
                    "slot {offset}: arm {arm} has kind {:?}, entry kind {kind}",
                    v.kind_keys.get(arm)
                ));
            }
            let e = self.elements.get(index).ok_or("element out of range")?;
            let format = (d.dwords[1] >> 20) & 0x1ff;
            let key = ElementKey {
                dwords: d.dwords,
                dimension: v.root.dimension(),
                r128: v.root.r128(),
                depth_view: v.root.depth_compare() && DEPTH_FORMATS.contains(&format),
            };
            if e.key != key || e.refs == 0 || e.state != State::Live {
                return Err(format!(
                    "slot {offset}: element {index} key/state differs (state {:?}, refs {})",
                    e.state, e.refs
                ));
            }
            if self.index.get(&key) != Some(&(index as u32)) {
                return Err(format!(
                    "slot {offset}: element {index} is not the key's element"
                ));
            }
            c.selected += 1;
        }
        for (s, &w) in v.slots.iter().enumerate() {
            if !probe_slot[s] && w != 0 {
                return Err(format!("slot {s}: no probe reads it but it holds {w:#x}"));
            }
        }
        c.kinds = v.kind_keys.len() as u32;
        Ok(c)
    }

    /// Distinct elements reachable from the probes of all views (what shaders can select).
    pub fn reachable_elements(&self) -> Vec<u32> {
        let mut seen = vec![false; self.elements.len()];
        for m in &self.memories {
            for v in &m.views {
                for p in 0..v.count {
                    let w = v.slots[((v.first + p * v.step) / 4) as usize] & ELEMENT_MASK;
                    if w != 0 {
                        seen[w as usize] = true;
                    }
                }
            }
        }
        seen.iter()
            .enumerate()
            .filter(|(_, s)| **s)
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// Probes of all views (table entries shaders can index), counting shared ones once per
    /// table: (probes, distinct table dwords probed, table dwords in all tables).
    pub fn probe_census(&self) -> (u64, u64, u64) {
        let (mut probes_n, mut distinct, mut total) = (0, 0, 0);
        for m in &self.memories {
            let mut seen = vec![false; m.words.len()];
            for v in &m.views {
                probes_n += v.count;
                for p in 0..v.count {
                    let s = ((v.first + p * v.step) / 4) as usize;
                    if let Some(x) = seen.get_mut(s) {
                        *x = true;
                    }
                }
            }
            distinct += seen.iter().filter(|s| **s).count() as u64;
            total += m.words.len() as u64;
        }
        (probes_n, distinct, total)
    }
}

/// Result of [`Mirror::check_view`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ViewCheck {
    pub probes: u64,
    pub selected: u64,
    pub null: u64,
    pub kinds: u32,
}

/// Slot buffers get room for the table to double (`SlotBuffer`, `ih:267-275`).
fn slot_buffer_bytes(table_bytes: u64) -> u64 {
    (table_bytes + 4).next_power_of_two()
}

/// Copies new table words in and widens the views' changed ranges; returns changed dwords.
fn take_words(m: &mut Memory, address: u64, new: &[u32], c: &mut Counters) -> u64 {
    let off = ((address - m.base) / 4) as usize;
    let words = &mut m.words[off..off + new.len()];
    let mut first = 0;
    let mut last = new.len();
    while first < last && words[first] == new[first] {
        first += 1;
    }
    while first < last && words[last - 1] == new[last - 1] {
        last -= 1;
    }
    if first == last {
        return 0;
    }
    let n = words[first..last]
        .iter()
        .zip(&new[first..last])
        .filter(|(a, b)| a != b)
        .count() as u64;
    words[first..last].copy_from_slice(&new[first..last]);
    c.dwords_changed += n;
    let o = address - m.base;
    for v in &mut m.views {
        widen(&mut v.changed, o + first as u64 * 4, o + last as u64 * 4);
    }
    n
}
