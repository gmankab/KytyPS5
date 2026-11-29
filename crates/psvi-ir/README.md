# psvi-ir: stage contracts

Plain-data types every stage boundary uses (ARCHITECTURE §4.4 rule 2). Owner: the contract
worker. Other crates adopt these types; see the adoption list at the end.

## CHANGELOG (contract additions, newest first)

Each entry names the commit that introduced it (`git log --oneline` subject in brackets when
the hash was not known at writing time).

- **C10** [psvi-resolve: GPU-dependent walks, self-checks, zero-work rule] —
  `resolved::MeshLaunch` and `DrawState::{mesh_launch, user_clip_planes}` (the mesh launch info
  the mesh module was selected with, and PA_CL_CLIP_CNTL.UCP_ENA: no more parsing of resolve's
  static-key layout); `SafeReason::WalkReadsGpuMemory` (the walk loaded memory an earlier GPU op
  can write: bindings and module are not known before the producer completed) and
  `SafeReason::SelfCheckFailed` (the selected module's stage / resource counts / wave size /
  mesh launch do not fit the op), appended after the existing reasons (indices unchanged).
  Indirect dispatches whose arguments may be GPU-written keep `ShaderWork::indirect` (they are
  no longer dropped as zero work, also in the parity configuration that reads thread-dimension
  arguments on the CPU).

- **C9** [One completion executor] — `Op::CopyData` (COPY_DATA with its fields; the contract
  converts it to `MemWrite`: reference clock -> `GpuClock` of 4/8 bytes, else DMA selectors);
  `psvi_backend::chain::Chain` completes through `CompleteStage` in op order per batch value and
  plans per released batch (`ChainConfig::plan_per_frame` restores per-frame planning);
  `Chain::label_table` removed; `psvi_sync::LabelTable::schedule_label` (width-correct) replaces
  `From<LabelTarget> for LabelWrite`; `psvi_host::GuestSync::write_label32` (was on
  `CompleteHost`).
- **C8** 18a86e4 — `Op::WriteData::control`, `Op::Drain::int_sel`, `DataSource::Gds { first,
  count }` -> `MemWriteSource::Gds`, `MemWrite::control`: everything completion needs is in the
  op (no packet re-reads).
- **C7** cf4c186 — `ResolvedSegment::push_scan_op_id` + `SegmentOutput::op_ids()` cursor (linear;
  `push_scan_op`/`op_id`/`frame_of` are O(index)); `DynamicState`, `ViewportState`,
  `StencilFaceState`, `DrawState::dynamic`, segment table `viewports`. Producer: psvi-resolve
  `draw_state` (1bf5c52): `ShaderWork::state` is filled for every draw;
  `psvi_resolve::draw_state::key_inputs` builds `psvi_pipeline::GraphicsKeyInputs` from it.
- **C6** [psvi-chainprobe] — tool crate (layer 5) that drives the current resolve stage over
  a capture, converts its output to `psvi_ir::resolved` and plans real frames (env-gated test).
- **C5** b22086f — `psvi-backend`: `chain::Chain` (typed slots; `ResolveSlot`, `RecordSlot`,
  `SubmitSlot` trait objects; `RetireHook` for `seal_retired` / `retire_before`;
  `NonDrawResolve` for translator-less hosts), `plan_adapter::PlanAdapter` (resolved ->
  plan input, mapping table in its docs; images interned by `ImageKey`, Define/Retire on
  first sighting / address reuse; guest memory = resource 0), `labels::{batch_actions,
  schedule_batch}` (plan batch -> `psvi_sync::LabelWrite`s with addresses; memory writes for
  the complete stage), `lane::safe_lane` (the one safe-lane boundary, counted per
  `SafeReason`).
- **C4** 314525b — `rustc-hash` is the workspace hot-path hasher (`[workspace.dependencies]`).
- **C3** fc4b130 — `psvi_host::ShaderTranslator` (+ `NoTranslator`, `TranslateRequest`,
  `WalkRequest`, `WalkResult`, `EmittedModule`, handles) replaces the deprecated
  `ShaderTranslation`; `GuestMemory::mapping()` / `directly_readable()` with
  `GuestMapping::{Copied, AtGuestAddress}`; `psvi_sync::LabelTable::{apply_through_host,
  run_completion_host}` over `psvi_host::GuestSync` (`psvi_sync::GuestSyncSink` deprecated),
  `LabelWrite: From<psvi_ir::resolved::LabelTarget>`.
- **C2** cfa5f91 — `Group` gains `GfxPrograms` (SH 0x000-0x00C, 0x080-0x08C,
  0x0C0-0x0D0), `PsInterface` (CX 0x191-0x1E0, 0x2D5) and `ComputeProgram` (SH 0x200-0x230),
  split out of `GfxShaders` / `Compute` by measured churn: group-value words emitted per frame
  drop ~70% (snapshot count unchanged: a snapshot changes only when a group changes; user data
  was already outside). `GROUP_COUNT` 7 -> 10, ir stream codec version 3. Consumers that use
  `Group::ALL` / `ranges()` / `position()` need no change. Scan (b1ed354): production preset
  applies state resets to the snapshot view; verification outputs off by default.
- **C1** be3561c — new modules:
  - `id`: `OpId { segment, op, queue, frame }` (stable op identity, ordered by publish order),
    `FrameIndex`, `Span32` (range into a batch's flat table). **Frame boundary defined once**:
    a frame ends with the flip packet in the stream (scan `Op::Flip`); intake `Flip` /
    `SuspendPoint` events are intake events, not frame boundaries.
  - `SegmentOutput::frame` (frame of the first op), `frame_of(i)`, `frame_after()`, `op_id(i)`,
    `op_ids()`; `SegmentOutput::retire: RetireWatermark` (snapshot / per-group version ids
    below which downstream may free).
  - `reason`: `SafeReason` — the ONE safe-lane / skip reason enum (scan, resolve, plan, compile,
    cache, exec), dense `index()`, `COUNT`, stable `name()`, `From<UnsupportedReason>`;
    `ReasonCounts`.
  - `resolved`: the resolve output contract: `ResolvedSegment` (flat tables) of `ResolvedOp
    { id, packet, kind, safe, reasons }` for EVERY scan op; `ResolvedKind` = Draw / Dispatch
    (`ShaderWork`: snapshot, stages, accesses, uploads, indirect args, `RenderTargets`,
    `DrawState`) and the non-draw ops (Label / Drain with `LabelTarget {address, value, width,
    urgent}`, Wait, Event, CacheAction, PfpSync, EventOnly, `MemWrite`, Flip, WaitFlipDone,
    StateReset, Unsupported). `ResolvedSegment::push_scan_op` converts every non-draw scan op.
    `StageBinding` (module ref, specialization span, binding snapshot spans), `ImageKey`
    (address, format, extent, samples, tile mode), `GuestAccess`, `DrawState` (= every
    `psvi_pipeline::GraphicsKeyInputs` field except module ids; produced by resolve's serial
    pre-pass).
  - `plan`: the plan stage's input (`plan::input`, was `psvi_plan::model` data types) and output
    (`plan::output`, was `psvi_plan::plan`), extended with `PlanInput::meta: Vec<OpMeta { id,
    packet, host: HostAction }>` (label address/value/width, memory writes, present, raw ranges)
    and `PlanInput::words`; `psvi_plan::SafeReason` is now `psvi_ir::SafeReason` (the old
    `Upstream(u16)` is gone: use the real reason). `psvi-plan` re-exports both modules, so
    `psvi_plan::model::*` / `psvi_plan::plan::*` paths keep working. Plan codec version 2.

## Adoption (who replaces what)

See the contract worker's report; summary:

| Crate | Replace | With |
|---|---|---|
| psvi-resolve | `output::{ResolvedOp, StageBinding, GuestAccess, GuestRange, Usage, OpClass, BufferBinding, ImageBinding, HeapUse, PageTableUse}` | `psvi_ir::resolved::*` (`ResolvedSegment`, flat tables) |
| psvi-resolve | `Unresolved` (strings) | `psvi_ir::SafeReason` (`DeriveFailed`, `NoProgram`, `WalkFailed`, ...) |
| psvi-resolve | `plan_adapter::to_plan_input` | `psvi_backend::plan_adapter` |
| psvi-compile | `SafeLaneReason` | `psvi_ir::SafeReason` (compile.*) |
| psvi-cache | `Error::Unsupported(String)` as a lane reason | `psvi_ir::SafeReason` (cache.*) |
| psvi-pipeline | `GraphicsKeyInputs` inputs | build from `psvi_ir::resolved::DrawState` + module ids |
| psvi-record | `psvi_plan::model` / `psvi_plan::plan` | unchanged paths work; prefer `psvi_ir::plan::{input, output}`; labels from `PlanInput::label_of` |
