# psvi-imageheap: the image heap

**Crates:** the CPU half (`mirror`, `source`, `arena`; no Vulkan) is `psvi-imageheap-core`, so
resolve can answer walks with it; this crate adds the device side and re-exports the old paths.
**Integrated** in `psvi-firstpix` (drive: mirror beside resolve, heap stages re-walked with the
mirror, slot addresses into the flattened SRT; device: one batch per pass, run textures as
elements under a budget). Real-GPU frame runs: see that crate's README.

Translated shaders select textures by a GPU-computed byte offset into the title's big
texture-descriptor table (131,072 x 32-byte T#s). The translator turns such a root into an
`ImageHeapRequest {base, size, step, first, count, root}`; the host answers with the device
address of a *slot-word* buffer (one word per table dword) and one representative T# per
*kind*. The shader reads `word = slots[min(key >> 2, slot_count)]` and samples element
`word & 0xFFFFF` of set 1 (one update-after-bind sampled-image array of 2^18 elements) through
arm `word >> 20` (one arm per kind = numeric class x cube). This crate is that host side.

Reference: the old renderer's `renderer/pipeline/imageHeap.{h,cpp}` (cited as `ih:LINE` in the
code), `descriptors.cpp` (`PrepareTexture`/`TextureViewInfo`), the translator's
`ImageHeapKind`/`ImageHeapResource` (ResourceMaterialization.cpp:2269-2305) and
`EmitImageHeapEntry` (spirvEmitterMemoryHelpers.cpp:63-81).

## Design

| Part | Module | Thread | What |
|---|---|---|---|
| Mirror | `mirror` | one writer (resolve post-pass / serial walks) | tables per base, views, elements, slot words; pure CPU |
| Walker sources | `source` | `FrozenSource`: any (lock-free); `SerialSource`: the writer | `psvi_shader::ImageHeapSource` implementations |
| Slot arena | `arena` | the writer | slot buffers = ranges of one device buffer with a fixed address |
| Device side | `gpu` (+ `vkx`, the only `unsafe`) | prepare: writer; record: record thread | set 1, element descriptor writes, slot uploads, retirement |
| Self-check | `check` + `shaders/heap_sample.comp` | tests | our compute shader sampling through the heap |

**Semantics kept from the reference** (everything a shader can observe): memory per table base
following the descriptor's size; idle tables leave after 1 frame (< 64 KiB) or 32; a table that
idled moves to a new base of the same size (its views keep their kinds history); a view per
(step, lattice-reduced first, probe limit, root key); kinds only grow, in first-seen order; a
probe's slot word is `arm << 20 | element`, element = one per distinct (T# dwords as the root
reads them, dimension, r128, depth view); kind 0, unprobed dwords and the trailing slot are 0 =
the null element (null descriptor); stale elements (image replaced) move their slots to a new
element of the same key; buried elements (memory unmapped) read null until the descriptor
changes. Element *numbers* are host allocations (not comparable with the reference's).

**Changed: updates are driven by change, not by draw.** The reference re-read dirty table pages
on the first acquisition of every draw (`Refresh`, `ih:357-360`). Here the table is updated when
it changes: `Mirror::apply_written(range)` (pages the coherence tracker or a capture delta
reports), `apply_slots(base, slot_size, slots)` (psvi-coherence's per-frame changed slots) or
`apply_words(addr, words)` (exact contents). Views take the changed span on their next
acquisition (as the reference), so kinds are those of the table at acquisitions. Explicit
events cover K6's exceptions where bytes do not change but memory does:
`memory_replaced(range)` (streamer ReadFile/UnmapToPrt, dynamic resources, slot reuse with
identical bytes, refcount-held old T#s: affected elements go stale, the slots get fresh elements
resolved again), `unmapped(range)` (tables there leave, elements are buried), and
`Packet::reread` (a T# edited at the same base address brings mips into range: the texture must
be read again before the new element resolves).

**Batches and in-flight safety.** Slot changes made while batch `b` is resolved are frozen into
`Packet b` (`finish_batch`); the record side copies them into the arena at the head of batch
`b` (barrier after all earlier reads, before all later reads), so every draw sees the slot words
its walk was answered with, even when resolve runs ahead of record. New elements get fresh
indices (written host-side while earlier batches are pending: legal for update-after-bind,
partially bound, update-unused-while-pending); released elements and slot ranges are nulled /
freed only after the GPU completed `b` (`GpuHeap::gpu_completed`), and only then recycled. A
descriptor is never rewritten while a pending batch can select it (retries go to fresh
elements too). Slot buffers never move while a view lives.

**Eviction and budget.** Views not acquired this or the previous frame leave when the live
element count exceeds `Mirror::element_budget` (oldest first); their elements are released after
the GPU passed their last batch. A view that is acquired again is rebuilt and its elements
resolved before its first batch is submitted (a hitch, counted, like a cold compile), so a
shader never samples an evicted slot: the slot words a draw reads always select live elements.
What a shader sees for an element without a texture (resolution failed: unsupported view,
unmapped memory): the null descriptor, i.e. zeros, as the reference (`FindImage` failure).
`Unresolved::Later` elements are retried each frame through fresh elements
(`retry_unresolved`).

## Verification (real data, gold-1 capture, both frames)

`examples/heap_verify.rs` drives the resolve stage exactly like its parity harness and re-walks
every stage that acquired a heap with *this* heap answering (table changes fed as they happen):

| Check | Result |
|---|---|
| answers (slot count, kinds) + walk output == psvi-resolve's parity model | 3444 / 3444 stages |
| image list incl. heap kinds == oracle snapshot (reference) | 3444 / 3444 |
| slot-count word in the flattened SRT == oracle | 3444 / 3444 |
| slot words of every acquired view == reference semantics (`Mirror::check_view`: arm/kind per probe, element key == probe T#, one element per key, unprobed + trailing slots 0) | 7869 / 7869 views, 1.03e9 probes |

The oracle does not record slot words (they live in a device buffer), so slot words are checked
against the semantics recomputed from the resident table, not against reference bytes; element
numbers are compared as identities. Kinds order (history-dependent) is covered by the oracle.

`examples/heap_gpu.rs` (tier 1, our shader): heap built from the title's table at the end of
frame 0, 1,100 table elements (2D and 2D-array roots, 11 formats) sampled on the GPU through the
slot words and set 1, compared with a CPU fetch from the same detiled guest bytes at the view's
first level: **0 wrong** on lavapipe and on the RX 7800 XT (lavapipe 1053 exact + 47 within
sRGB/UNORM rounding; RADV 1075 + 25), validation clean, kernel log clean.

## Numbers (gold-1, release build)

| What | Value |
|---|---|
| table | 1 table, 4 MiB, 131,072 entries; 5 views (roots 2D, 1D, 2D array, depth-compare 2D / 2D array), all unbounded |
| reachable entries | all 131,072 (every view covers the whole table); 28,885 live elements (distinct T# x root class), 2,743 of them depth views |
| reachable textures | 23,829 distinct images, 9.9 GiB detiled (all mips the T#s describe) |
| mirror build (5 views) | 28 ms CPU + one 4 MiB table read; first packet 5.6 ms, 20 MiB of slot words |
| per changed slot | apply 0.13 us + take in 5 views 1.0 us + packet 0.07 us |
| frame's table changes (capture deltas) | 1,477 changed dwords in frame 1, 0 in frame 2; 37k change notifications at 0.03 us |
| per draw, resolve | frozen lookup 31 ns (lock-free), serial acquire hit 38 ns |
| per draw, record | nothing: slot addresses are in the flattened SRT; set 1 bound once per pass |

## API ready

Resolve (replaces or validates psvi-resolve's `heap::HeapState`):
- `Mutex<Mirror>` owned by the post-pass; per op `Mirror::begin_draw()`, per frame
  `suspend_point()`, per batch `begin_batch(b)` ... `finish_batch() -> Packet`.
- parallel walks: `FrozenSource::new(&frozen)` (one per walk, `drain` the acquisitions, `missed()`
  = redo serially); serial walks and the replay: `SerialSource::new(&mirror, &tables)`;
  `Publisher::note(&acquired)` and `publish(|a| mirror.slot_buffer_live(a.slots))` at the batch
  boundary. `Answer {slots, slot_count, kinds}`; `Answer::same` compares replayed answers.
- change input (single writer, between batches): `apply_written`, `apply_slots`, `apply_words`,
  `memory_replaced`, `unmapped`.

Record:
- `GpuHeap::new(&ctx, HeapConfig) -> (GpuHeap, SlotArena)`; `Mirror::new(Box::new(TranslatorClassifier), Box::new(arena), heap.capacity())`.
- resolve thread after `finish_batch`: `heap.prepare(&packet, &mut mirror, &texture_source)`
  (honour `packet.reread` in the source first).
- record thread at the head of batch `b`: `heap.record(&ctx, &packet, &mut rec)`; per pass
  `heap.bind(&mut rec, bind_point, pipeline_layout)` (set index 1; the layout is identical to
  `psvi-pipeline`'s `image_heap_layout`).
- completion of batch `b`: `heap.gpu_completed(b, &mut mirror)`; frame boundary:
  `heap.retry_unresolved(&mut mirror, limit)`.
- `TextureSource::resolve(&NewElement) -> Result<Resolved, Unresolved>`: the element's view typed
  by the root's dimension (see `gpu.rs` docs; `examples/heap_gpu.rs` has the adapter over
  `psvi-cache`, which belongs in the assembly crate since stage crates do not depend on each other).

## Known gaps

- Depth-compare views (2,743 elements of the frame) need a D16/D32 view of the texture: the
  texture cache has no such texture usage yet (they resolve to null in the example adapter).
- `min_lod` of the T# view is not applied (psvi-cache's views do not set it).
- The psvi-cache adapter passes no keep-alive (`view_by_words`/`view` return raw handles): the
  integrator must feed every cache invalidation as `memory_replaced` so no element outlives its
  view; a keep-alive `Arc` from the cache would remove that contract.
- Table bytes written by the GPU are not observed (the T# pool is CPU-written, K6 B1).
