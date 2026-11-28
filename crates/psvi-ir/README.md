# psvi-ir: stage contracts

Plain-data types every stage boundary uses (ARCHITECTURE §4.4 rule 2). Owner: the contract
worker. Other crates adopt these types; see the adoption list at the end.

## CHANGELOG (contract additions, newest first)

Each entry names the commit that introduced it (`git log --oneline` subject in brackets when
the hash was not known at writing time).

- **C1** [psvi-ir: stage contracts after scan] — new modules:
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
