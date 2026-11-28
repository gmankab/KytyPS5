//! Image-heap and heap-row sources for the walk.
//!
//! Image heap semantics the materializer needs (KytyPS5 `ImageHeap::Acquire`, E2 §2): for a
//! sampled root that selects T#s by a GPU-computed byte offset into a big descriptor table
//! (`base`, `size`, `step`, `first`, `count`), the host keeps the table resident and answers with
//! (a) `slots`: the device address of one slot word per table dword (the walk writes it into the
//! flattened SRT as `{slot_count, lo, hi}`), (b) `slot_count` = table bytes / 4, and (c) `kinds`:
//! one representative T# per kind, in first-seen order over the life of the view (a view is keyed
//! by table base, step, first, probe limit and root; kinds only grow). Kind = 1 + 2 * numeric
//! class + cube, or 0 (null) for entries the translator's `ImageHeapKind` rejects. The walk appends
//! the kinds to the image list and their specializations (root with `heap = 1`).
//!
//! What is reproduced here: slot_count and the request geometry exactly; `slots` is a host device
//! address (not comparable across runs; masked by the verifier); kinds come from the oracle's own
//! snapshot ([`ImageHeap::set_kinds`]) because `ImageHeapKind` (translator-internal: format remap,
//! numeric class, dimension and validity checks) is not exported by the C ABI. Requested from the
//! library owner: `kyty_shader_image_heap_kind(root image, descriptor)`.
//!
//! Heap rows (KytyPS5 `HeapRows`): a root gets a contiguous range of report bits on first
//! acquisition (`first` = next free bit, in acquisition order over the whole run, capacity 2^24);
//! the rows the GPU reported come back on later walks. A CPU-only run reports none, so rows are
//! empty and only `first` matters.

use psvi_shader::{Descriptor, HeapRowSource, ImageHeapRequest, ImageHeapSource, ImageHeapView};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Mutex;

/// Fake device address of the slot words (masked when comparing).
pub const FAKE_SLOTS: u64 = 0x5107_0000_0000;

/// Image-heap source for one walk.
pub struct ImageHeap<'k, 'x> {
    kinds: &'k [Descriptor],
    /// Requests seen during the walk.
    pub requests: Mutex<Vec<ImageHeapRequest>>,
    _p: PhantomData<&'x ()>,
}

impl<'k> ImageHeap<'k, '_> {
    pub fn new(kinds: &'k [Descriptor]) -> Self {
        Self { kinds, requests: Mutex::new(Vec::new()), _p: PhantomData }
    }
}

impl ImageHeapSource for ImageHeap<'_, '_> {
    fn acquire(&self, request: &ImageHeapRequest) -> Option<ImageHeapView<'_>> {
        if request.count == 0 || request.step == 0 || (request.base | request.first | request.step) & 3 != 0 {
            return None;
        }
        let mut r = self.requests.lock().unwrap();
        let first_root = r.is_empty();
        r.push(*request);
        Some(ImageHeapView {
            slots: FAKE_SLOTS,
            slot_count: ((request.size & !3) / 4) as u32,
            // All oracle kinds go to the first heap root of a stage (one root in practice).
            kinds: if first_root { self.kinds } else { &[] },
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
        let mut g = self.inner.lock().unwrap();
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
