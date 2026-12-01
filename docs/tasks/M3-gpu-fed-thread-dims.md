# M3 task: indirect thread-dimension dispatches without a host round trip

Self-contained brief for an engineer or agent new to the repository. Milestone context: `M3 — no
synchronous GPU round trips inside a frame` (exit: 0 host submit-and-wait events per frame in the world).

## 1. Background in five sentences

PSVI is a Rust GPU backend (this repository) that renders a PS5 title inside the KytyPS5 emulator
(submodule `kyty/`). The emulator hands PSVI the game's GPU command stream (PM4 packets); PSVI resolves
each op (shaders, bindings, read/write sets), lowers it to Vulkan and submits. Guest memory lives in a
GPU "arena" buffer addressed through a page table, so shaders read and write guest addresses directly.
Architecture: `ARCHITECTURE.md` (§4 pipeline stages, §4.4 code rules). The live driver is
`crates/psvi-ffi/src/live.rs`; lowering is `crates/psvi-backend/src/render/lower.rs`.

## 2. The problem

A compute dispatch with `DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS` (bit 5) gives **thread counts**, not
group counts. When the dispatch is **indirect**, those three words live in guest memory and are often
**written by an earlier GPU op in the same frame**, so the CPU cannot know them in time.

Today (`PSVI_RENDER_THREAD_DIMS=arena`, the default) PSVI does this, per such op
(`LiveRender::thread_dims_from_gpu`, `crates/psvi-ffi/src/live.rs` ~line 4083):

1. submit everything recorded so far,
2. **wait for the GPU to go idle**,
3. read the 12 bytes back from the arena,
4. compute groups = ceil(threads / workgroup size) on the CPU (`thread_groups`, lower.rs ~line 3108),
   check them against a cap (`rl::check_dispatch`, refuse if over),
5. record the dispatch as a **direct** dispatch, with the thread counts in push constants (the shader
   masks off lanes beyond the thread extent).

The reference frame (gold-1b) has ~165 such ops per frame. Each is a full GPU drain, so the GPU idles
and the CPU stalls. Live world: lowering 5-19 s and flush 2-11 s per flip; this is one of the main
structural causes. See `docs/evidence/session-scratch/a641/NOTES.txt` and `a09d/NOTES.txt` if you have
the evidence folder (it is not in git).

Also note: the resolve step's shader walk may pick a shader **variant** using the counts (lower.rs
comment ~line 2715). Any GPU-fed design must make the chosen variant independent of the counts or keep
that choice on the CPU from stable inputs.

## 3. Goal

Record these dispatches **without any host wait**, so the GPU itself turns the GPU-written thread counts
into a dispatch. Same results as the readback path.

## 4. Two candidate designs (pick one, justify)

**A. Fix-up dispatch + `vkCmdDispatchIndirect` (portable, recommended first).**
- Before the real dispatch, record a tiny compute shader (one thread) that reads the 3 thread-count
  words from the arena (via the page table, like other shaders do), computes
  `groups = ceil(threads / local_size)`, **clamps** to the cap (and records an "over cap" flag in a small
  status buffer instead of refusing), and writes `groups` into an indirect-args buffer and the thread
  extent into a small "extent" buffer.
- Barrier (compute write → indirect read + shader read), then `vkCmdDispatchIndirect` from that buffer.
- The dispatched shader must read its thread extent from the extent buffer instead of push constants.
  For shaders from the C++ translator (current live path) that needs a translator option; for the Rust
  compiler `psvi-shc` see hub ticket `idea/shc-extent-binding`. Check what the C++ translator already
  offers before adding anything (`kyty/src/graphics/shader_capi/kyty_shader.h`).

**B. `VK_EXT_device_generated_commands` (DGC).**
- Raw bindings exist: `crates/psvi-vk/src/dgc.rs` (PR 229, layout-tested, not used yet).
- A DGC sequence with a push-constant token (thread extent) + dispatch token lets the GPU supply both,
  so the shader keeps reading push constants. Needs device support (RADV has it on recent Mesa; check
  `PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT`), preprocess memory, an indirect commands layout.
- More moving parts; fewer shader changes. Batching several dispatches per sequence is possible.

## 5. Hard constraints

- **GPU hang safety.** Garbage thread counts (stale or float bytes) must never launch an unbounded
  dispatch: clamp on the GPU; the existing slow-module guard and loop budget stay as backstops. Read
  `docs/evidence/WORKER-RULES.md` if available: run new GPU code offline (replay) before any live run;
  stop at the first "still running 1000 ms" hang report; one GPU process at a time.
- **Same results.** With valid counts the new path must produce byte-identical buffers to the readback
  path. Over-cap cases: today refused; the new path clamps; report both counts.
- Keep `PSVI_RENDER_THREAD_DIMS=arena` (readback) as a fallback switch; add a new value
  (e.g. `=device`) and make it the default only after the measurements below.
- Repository rules: `ARCHITECTURE.md` §4.4 (no global state, `unsafe` only in FFI/Vulkan/memory crates,
  one error type per crate). No commit trailers.

## 6. How to test without the game

- Unit tests (CPU): group-count arithmetic and clamping identical to `thread_groups` + `check_dispatch`;
  recording order (fix-up, barrier, indirect dispatch) with a mock device where the crate has one.
- GPU test with synthetic inputs (any Vulkan 1.3 GPU): a buffer holds thread counts written by a
  previous compute dispatch; the new path dispatches a shader that writes its global id into an output
  buffer; compare with a direct dispatch of the same counts. Include counts that are not multiples of
  the workgroup size, zero, and over the cap. `psvi-vk` tests show how to create a device and run
  compute (`crates/psvi-vk/tests/`).

## 7. Done when

- New mode implemented behind the switch, tests above green, `cargo check --workspace --locked` and
  `cargo test --workspace --no-run` pass, clippy adds no warnings.
- The maintainer then measures on the game capture (offline `psvi-ffi-replay` on gold-1b and one live
  world run): host submit-and-wait events per frame from thread dims → 0, lowered/refused counts
  unchanged or better, no hang. Include in the PR what to run for that (env values).

## 8. Related, separate tasks (do not mix into this one)

- Alias-split copies (copy-in before / copy-back after ops binding aliased guest ranges, ~650 MiB each
  way per heavy pass): skip when unchanged; needs an epoch that GPU page-table writes bump.
- Deferred re-resolve of GPU-dependent ops (`PSVI_RENDER_GPU_DEPENDENT=defer`): longer-term, select
  buffers on the GPU instead of reading back.
- Counter of submit-and-wait events per cause: hub ticket `idea/wait-counter` — useful to measure this.

## 9. Status: implemented as `PSVI_RENDER_THREAD_DIMS=device` (design A)

Design A, because both halves already existed: the C++ translator has the extent-binding variant
(`KYTY_GPU_INDIRECT_THREAD_DIM=1`: an indirect thread-dimension program reads its extent from
words 4..6 of the storage binding `DispatchThreadExtent`, kind 63, instead of the shader data;
`kyty/src/common/gpuIndirectThreadDim.h`), and PSVI has the indirect guard (one fix-up dispatch
per unit or per op, slots read by `vkCmdDispatchIndirect`). Design B (DGC) would keep the
push-constant modules but needs the extension, preprocess buffers and a second execution path, and
still needs the same fix-up shader to turn threads into groups.

What `device` does, per indirect thread-dimension op:

- Resolve keeps the op indirect (`cpu_reads_thread_dimension_args = false`), so the walk and the
  chosen variant do not depend on the counts.
- Lowering (`Lowering::thread_dims_on_device`) records a `GuardJob::ThreadDims` slot: the guard
  shader (`crates/psvi-record/shaders/indirect_guard.comp`, kind 4) reads the three words from the
  arena when it runs, writes `ceil(threads / COMPUTE_NUM_THREAD)` groups into the slot (the
  arithmetic of `thread_groups`; the caps of `check_dispatch`; over a cap the record launches
  nothing, verdict `Zeroed`, the raw counts stay in slot words 6..8) and the raw counts as the
  thread extent into slot words 12..14.
- The op is dispatched with `vkCmdDispatchIndirect` from the slot; its extent binding is bound to
  the slot at byte 32 (`guard::thread_extent_binding`). The planner orders the fix-up before the
  dispatch from the declared accesses (slot: indirect read + storage read).
- No submit, no wait, no readback. `readbacks=` in the live stats line counts the round trips
  still made for thread dimensions.

A module that never reads the thread extent (no extent binding and no `dispatch_thread_dword`:
all the thread-dimension dispatches seen in the title's world on a live run) needs the groups only
and is fed without a binding.

Fallbacks: an op whose module reads the extent from shader data (translated without the switch, or
by `psvi-shc`: ticket `idea/shc-extent-binding`), or a module with the extent binding on a device
whose `minStorageBufferOffsetAlignment` is over 32, gets the `arena` readback as before
(`Lowering::thread_dims_device_fed` is what the host asks). `arena` stays the default.
`PSVI_RENDER_DIAG_DIMS=<n>` logs the first n such ops (fed or not, module facts, outcome).

Tests: `cargo test -p psvi-record --lib guard` (arithmetic and caps against `check_dispatch`),
`cargo test -p psvi-backend --features render --lib thread_dims` (recording order, bindings,
accesses, fallbacks), and on a device
`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json cargo test -p psvi-record --test thread_dims_gpu`
(counts written by a compute dispatch; byte-compared with a direct dispatch; non-multiples, zero,
over the cap, garbage).

To measure on the capture: the translator switch changes the shader store's switch key, so the
store has to be cooked with it (or the modules translated live).

```
KYTY_GPU_INDIRECT_THREAD_DIM=1 PSVI_RENDER_THREAD_DIMS=device   # new path
KYTY_GPU_INDIRECT_THREAD_DIM=1 PSVI_RENDER_THREAD_DIMS=arena    # readback path, same store
```

Read in the stats line: `thread_dims ... readbacks=0 device=N device_unbound=0`.
