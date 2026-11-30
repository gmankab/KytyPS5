# psvi-backend: the assembled pipeline and the shared rendering path

INTAKE -> SCAN -> RESOLVE -> RENDER (lower, plan per unit, RECORD, SUBMIT) -> COMPLETE.
`chain::Chain` drives the stages; `render::Renderer` (feature `render`) is the one rendering
path. The offline replay (`psvi-replayd` bin `psvi-render-replay`) and the live entry
(`psvi-ffi`, `PSVI_RENDER=1`) run the same `Renderer`; the offline harness (psvi-firstpix)
keeps its own copy until it switches over (mapping in the PIPE report).

## Ownership and lifetimes

| Object | Owner | Lifetime |
|---|---|---|
| Vulkan device, queue, timeline | host (`psvi_vk::Context`) | process |
| Pipelines, shader modules | host's compile service (`PipelineRequests` interns a description and starts the compile; `psvi_record::pipelines::PipelineSource` resolves the key per unit) | service; the record stage pins the pipelines a unit uses until its last batch completed |
| Module binding facts | host (`render::ModuleSource`, from its shader store) | `Arc`, shared |
| Render targets | `render::Lowering::targets` (CPU slot: address, extent, format) + `DeviceHalf` image and attachment view | persistent across units and frames; retired after `target_max_age` frames unused (id freed, image dropped) |
| Textures, views (GPU-written, seeds, storage, render-target views) | per planning frame (CPU table + device images) | dropped at the next frame (psvi-vk defers destruction until the queue passed the last submitted value) |
| Texture cache (sampled CPU-written textures) | `Lowering::cache` (persistent CPU table, detiled bytes until uploaded) + `DeviceHalf::cache` (images, views at `CACHE_VIEW0`) | renderer; an entry is read again after `Lowering::memory_changed` over its bytes; uploaded outside the plan, read-only layouts |
| Image heap: set 1, slot arena, mirror, packets | host (`render::HeapHost`; offline `psvi_replayd::render_heap::ReplayHeap`) | host |
| Image heap textures | `Lowering::heap` (`HeapCpu`: residency, persistent table) + `DeviceHalf::heap` | renderer; never evicted yet |
| Samplers | renderer | persistent, deduplicated by S# words |
| Upload arena | `Lowering::arena` (`psvi_record::upload::Arena`), one device buffer in `DeviceHalf`: `[extent region | frame region 0 | frame region 1]` | guest memory at ONE place: disjoint extents of canonical guest addresses (`Lowering::set_aliases`: aliased physical pages under their home), granule (64 KiB) aligned in guest and arena space; a binding is an offset into the extent holding it; a binding no extent holds creates one and merges the extents it overlaps (their bytes, GPU writes included, move over by a queue-ordered copy; they retire, their space is reused two frames later); only granules not taken over are read from guest memory; later CPU writes arrive through `memory_changed` (staged, copied in queue order), GPU-written bytes are never overwritten otherwise. Extents persist across frames with `configure_arena(persist, frame)` (live default 2304 + 2x512 MiB, `PSVI_RENDER_ARENA_PERSIST_MIB=0`: per-frame); CPU data of a frame (SRTs, shader data, staging) in the frame region of its parity, rewritten after the frame two back completed. Hosts map a batch's ranges before its ops (`reserve_ranges`) and submit the open unit first when that merges extents (`reserve_would_retire`: page-table readers earlier in the unit must not see the merged extent early) |
| Page table, fault bitmap | `DeviceHalf` | rebuilt when an extent is dropped or retired (`Arena::generation`), else updated per unit with the new extents; every guest address showing a page (aliases) maps to its one place |
| Guard slots and jobs, staging, readback buffers | `DeviceHalf` | per unit, dropped after submission (deferred by psvi-vk) |
| Command pools | `psvi_record::RecordStage`: one per record worker + one for the submit thread | renderer |
| Plan state | one `psvi_plan::Planner` in the renderer | stream; ids retired/reused through Define/Retire |
| Labels, memory writes, flips | `complete::CompleteStage` via `Chain::complete` | executed in op order once the timeline reached the value of the unit that covers them |

No object is created per op on the heap path: per op the renderer appends to the arena and the
unit's flat tables (plan input, record input); device objects are per unit or longer.

## Record slots, ordered submit, completion

A unit's plan is cut into nodes (passes, groups); a node with more than `split_draws` ops is
split into chunks. Each node/chunk is a *record slot*: one worker with its own command pool
records it into one command buffer (many draws per buffer: the driver's per-buffer cost is paid
per node, not per draw). The submit thread takes slots strictly in plan order from the reorder
buffer (`psvi_record::reorder`), submits each plan batch with a timeline value, and the unit's
last value is returned. The chain holds the non-draw ops (labels, WRITE_DATA, flips) of the
released batches the unit covers and schedules them at that value: a label is written only
after the GPU work before it completed.

## Planning unit

Released batches accumulate until a flush point: flip, a GPU-side wait, an urgent label, a frame
end, or `max_unit_ops` (4096) prepared ops. Planning each ~45-op released batch alone costs
38-60% more passes and ~18% more barrier commands than a whole frame; accumulating bounds that
while never holding a label longer than the next flush point. The offline replay flushes per
golden pass (like the harness) or per frame (`--unit frame`) for the pass/barrier comparison.

## Safe lane and refusals

`render::Refusal` is the lane boundary of the renderer: an op that cannot be lowered (no module,
no facts, image heap without a host heap slot, unsupported draw kind, cap exceeded, refused by the
host's checks) is not recorded, counted per category, and taints what it writes; later ops that
read tainted memory or images are refused as upstream-missing (transitive, per frame). A host whose
GPU-written bytes persist across frames on the GPU (drive mode: persistent arena and targets, guest
memory never receives GPU results) sets `Lowering::taint_carry` (`TaintCarry`): a refused op's
writes then stay tainted across frame starts until a rendered op writes them, the CPU writes them
(`memory_changed`: the arena takes guest memory's bytes there) or the host supplies them
(`host_provided`); exact readers are refused as `upstream-carried`,
wildcard readers (page table, image heap) only under `Strict`. Ops with
`ShaderWork::gpu_dependent` are refused under `GpuDependentPolicy::Refuse` (live default):
their module was selected from memory the GPU may still change, so they can never run a variant
chosen from stale data. The offline replay renders them only after its late-memory re-resolve and
the module-equality check against the reference.

## Asynchronous compilation

`PipelineRequests::request` is called while an op is lowered, so compiles start before the unit
is planned. At record time the host's `PipelineSource` applies the first-seen policy of
ARCHITECTURE section 8: `Wait` (default, output identical) blocks only the record worker of that
slot; other slots keep recording and the submit thread waits for that slot only; `Skip` (opt-in)
drops the draw and counts it.

## Image heap (host slot)

The heap's mirror and set 1 link the translator, so the host owns them (`HeapHost`): it creates
`psvi_imageheap::GpuHeap` before resolve (the slot arena's addresses go into the walks), feeds
resolve's walks from the mirror (live: `ResolveStage::set_heap`; offline: the drive's re-walk,
whose slot addresses the replay copies into the contract segments), hands the renderer the new
element keys (`Lowering::heap_admit`) and applies its packets per unit in batch order
(`before_unit`: descriptor writes resolved through the renderer's element views, slot words in
an own submit, waited; `after_unit`: `gpu_completed`). The renderer decides residency with the
harness's rule (render targets, directly bound textures (`heap_hint_direct`), table order; byte
budget `heap_budget`; only levels from BASE_LEVEL + MIN_LOD up must be resident), uploads heap
textures in 256 MiB chunks outside the plan. With `Lowering::heap_wildcard` (replay
default; renderer default off until verified on the GPU) a heap op declares one class-level read
(the planner's image-heap wildcard; the renderer's planner puts what it reaches in the preferred
sampled layouts, the layouts the element descriptors name); otherwise it reads every render
target the heap shows. A unit holds packets of several batches only when no slot word is rewritten in it
(the offline replay flushes earlier otherwise).

## Offline shortcuts (`render::Assist`)

`Renderer::push_group(group, ops, .., &dyn Assist)`; live passes `NoAssist`.

| Shortcut | Offline | Live |
|---|---|---|
| late memory (GPU-dependent walks re-resolved over frame-end memory) | the drive does it; `late_memory()` lets `gpu_dependent` ops render | refused |
| oracle check (module equality, unresolved ops) | `check()` | absent |
| harness pass semantics (a pass with a refused op is not rendered; golden end images) | `atomic_groups()`, `skipped_group()` | per-op refusal and taint |

Mapping for a harness on top of the renderer (what psvi-firstpix `frame::run` keeps today):
drive -> unchanged (input); `skipped[]` / upstream rule -> `Assist::atomic_groups` + taint;
module-equality refusal -> `Assist::check`; golden copies of skipped passes ->
`Assist::skipped_group`; start contents / GPU-state textures -> `Seeds`; heap residency ->
`Lowering::heap_admit` + `HeapHost`; deferred uploads -> `render::heap::HeapDevice`; arena union
-> `Lowering::reserve_ranges`; DCC / HTile / plane-fill clears, thread dimensions -> lowering
(`RegFacts::dcc_from_cx`); readbacks -> `Lowering::readback`; metrics and pictures stay in the
harness (`report::compare_target` on the readback bytes, as `psvi-render-replay` does).

## Arena accesses in the plan

With `Lowering::precise_arena_reads` (replay default; renderer default off until verified on the
GPU) an op's guest buffers are tracked at their arena ranges (read, read-write; vertex buffers with
vertex usage), its CPU data as one host-only read of the frame region; ops reading arena bytes
without a binding (page table, indirect guard, mesh index/parameter copies) read the whole
arena. Otherwise the harness's rule: one whole-arena read, host-only unless the op writes a
buffer or reads the page table. Refresh and retire copies (`Arena::take_gpu_copies`) are plan copies before the op that
caused them.

## Contract requests (open)

- `DrawState` should carry GE_INDX_OFFSET, VGT_PRIMITIVE_TYPE and the depth-block registers the
  renderer reads (`render::RegFacts`, today from a host `RegSource`).
- `ShaderWork` should carry the translator's uniform-fill proof of a dispatch.
- `DrawState` should carry the DCC facts of the colour targets (today `RegFacts::dcc` from the
  host's registers).
