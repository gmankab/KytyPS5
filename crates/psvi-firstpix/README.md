# psvi-firstpix: first-pictures harness

Runs golden passes (or a whole frame, `--frame F`) of a trace through PSVI's own scan, resolve,
pipelines, descriptors, plan and record on the device and compares every target with the
golden image. Paths come from CLI args / env (`PSVI_SHADER_STORE`); `--device real` needs
`PSVI_ALLOW_REAL_GPU=1`.

## Contract path (current state)

- Graphics pipeline keys are built from resolve's contract output
  (`psvi_ir::resolved::DrawState` through `psvi_resolve::draw_state::key_inputs`) with the
  resolved module ids; the vertex input comes from that key. `--oracle-key` restores the old
  oracle-store lookup as a diagnostic (counted as oracle-assisted, taints downstream passes).
  Every run prints the key-hash match rate against the oracle and the mismatching fields.
- Dynamic state (viewports incl. 16 indexed viewports, scissors, depth/stencil/bias/bounds,
  blend constants) and the object-id / clip-plane push dwords come from
  `psvi_ir::resolved::DynamicState`; the harness's own register decode is gone.
- GPU-safety refusals (frame mode: the pass is skipped):
  - a stage whose resolved module differs from the module the reference ran is refused
    (resolve's mesh-module mismatch; one such module hung the gfx ring, see below);
  - upstream-missing: a pass that reads a storage buffer / storage image / page-table range
    that a skipped pass (transitively) should have written is not rendered (`upstream.rs`;
    page-table writes and reads are wildcards over all guest memory, image-heap reads over all
    images). The blocker list ("fixing X unlocks N passes") is printed per run;
  - direct draws/dispatches are capped on the CPU (`safety.rs`), GPU-written indirect records
    go through psvi-record's indirect guard (clamped on the GPU).
- `--no-gpu`: CPU preparation only (no Vulkan device): key report, skip reasons, upstream
  analysis, blockers.

## Image heap, clears, late memory (2026-11-29, FRAME4)

- Image heap: the device and `psvi-imageheap` are created before the drive; the drive keeps a
  mirror beside resolve (fed with the capture's and the CP's writes), re-walks every heap stage
  with the mirror and copies the slot-word addresses into the flattened SRT; one batch per
  chain pass (packet prepared and slot words uploaded before the pass). Elements become the
  run's textures under `PSVI_HEAP_BUDGET_MIB` (default 6144): run targets, then textures ops
  bind directly, then table order; CPU textures are uploaded at device time in 256 MiB chunks
  (not through the arena); the rest reads null and is counted.
- Clears the reference derives from state: DB_RENDER_CONTROL depth/stencil clear draws, HTile
  fast clears (a dispatch that only writes a depth target's HTile), translator-proven uniform
  fills over a depth/stencil plane.
- Late memory (`--no-late-memory` off): GPU-dependent walks (`ShaderWork::gpu_dependent`) are
  overlaid with the capture's memory at the frame end, then the capture end; the memory point
  whose modules equal the reference's is taken (oracle-assisted when not the frame end);
  per-pass counts in the LATE MEMORY line. The module-equality refusal still applies.
- Indexed indirect draws (index-offset register unset) go through the indirect guard.
- Pre-submit log: `<out>/presubmit.log` (synced) before every submit.

## Arena coherence, thread dimensions, DCC clears (2026-11-29, FRAME5)

- One arena copy per overlapping group of guest buffer ranges: the union of every resolved
  buffer range is reserved before any binding (`bind::reserve_union`, groups up to 2 GiB), so a
  GPU write through one binding reaches every reader of the same bytes and the page table maps
  each page to that copy. Before, a range bound first and a larger overlapping range bound later
  got separate copies (gold-1b depth prepass: culling inputs stale, depth PSNR 22 -> 52 dB).
  The run prints the overlapping copy pairs left (`ARENA ALIAS`).
- Buffer cap as the reference: a bounded V# is bound whole below 1 GiB, an unbounded one
  (NUM_RECORDS all ones) clamped to 256 MiB (was 64 MiB for both).
- DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS: group counts from resolve, the packet's thread
  counts in the shader data at `dispatch_thread_dword` (the translated fill programs bound their
  invocations by them; without it every DCC/stencil/HTile fill wrote nothing).
- DCC colour clears at target binding (`clear.rs`, textureCache.cpp MaterializeColorClear): when
  an earlier pass wrote a colour target's DCC run and it holds one key naming a clear (0x00 zero,
  0x10/0x20 CB_COLOR_CLEAR_WORD), the target is cleared and the keys expanded to 0xff.
- GUARD line: only records with CPU-known contents are compared with the oracle (the reference
  issues GPU-written records without knowing their count; "executed" says nothing about it).
- Diagnostics: `PSVI_FP_DUMP_GUEST=addr:len,...` (guest ranges from the arena after each pass),
  `PSVI_FP_NULL_TEX=addr,...`; examples `gs_stats` (gpu-state image statistics) and `mem_track`
  (how a guest range changes over the capture's calls).
- Known gaps: buffer contents are the guest memory at the chain's last op (frame end in frame
  mode), not as of each op; device-address reads of pages no binding covers fault and read zero
  (`--bda-pages` from an earlier run's `page-faults.txt` maps them: a counted second-run shortcut).

## Incident (real GPU) and what is untested

The first frame run with the contract path (before the module-mismatch refusal existed) hung
the gfx ring in pass 61 (1024x1024 shadow depth pass, mesh draws, ops 9199-9216): with the key
built from resolve's own module ids, the pass that the oracle-key path had skipped (store key
stage ids != resolved ids at op 9212: resolved mesh module 424fc4c85e8ca1ff, reference
f58e272fda2b1dab) was executed for the first time; the ring timed out and the driver performed
a full GPU reset. The module-mismatch refusal and the upstream-missing rule were added after
that and have NOT run on the GPU; neither has the contract path itself beyond pass 60.

## Split submits, execution-time arguments, GPU-owned memory (2026-11-29, FRAME7)

- `--split-ops N`: every pass's batch is cut into submits of N plan ops, each waited for
  (`PSVI_FP_RANGE_TIMEOUT_MS`, default 20000) with a pre-submit line naming its plan-op and
  oracle-op range, so a hang names its ops. `PSVI_FP_STOP_BEFORE_OP=N` submits nothing from the
  op range holding oracle op N on (dumps still run: inputs of a suspect op as the GPU left them).
- Indirect thread-dimension dispatches (DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS with an argument
  address) follow the command processor: resolved as the direct variant (the reference's module;
  its program bounds invocations by the thread extent), and the batch is cut before each of them:
  the three thread counts are read from the run's arena after every earlier submit completed,
  divided by COMPUTE_NUM_THREAD_* into group counts (over the dispatch caps: empty) and written
  into the program's extent words. The live indirect variants (their key has no thread extent:
  thread counts launched as groups, unbounded) are no longer used.
- `PSVI_FP_GPU_MEMORY_CALL=C` (shortcut, listed as assisted): guest buffers the run's GPU ops write
  start from the capture's memory at call C. The capture sees GPU-owned buffers only when the
  emulator writes them back (gold-1b: call 19462, in frame 1); before that it holds the capture
  start's bytes, which the frame's GPU work never saw (pass 15 alone hung the ring in ops
  1513..1520 reading such bytes).
- `--repeat` was REMOVED (it faulted the GPU at "repeat timing run 2" and timed the harness's
  own rendering path): timing runs go through `psvi-render-replay --repeat N` (shared renderer).
- `--frame F --pass N`: the frame's passes up to N only. `PSVI_FP_EXCLUDE_PASSES=a,b` (frame
  mode): passes kept off the GPU (one that hung the ring); their dependants are upstream-missing.

## Your own capture: the minimal command sequence (2026-11-29, FRAME8)

Build (the translator library comes from the emulator build; without it the harness exits with
"built against the stub"):

    export KYTY_SHADER_LIB_DIR=<emulator build dir> KYTY_SHADER_INCLUDE_DIR=<emulator src>/src/graphics/shader_capi
    cargo build --release -p psvi-trace -p psvi-firstpix

Inputs: a capture directory (with `oracle/`, written by the emulator's capture mode) and the
shader store of the same run (`PSVI_SHADER_STORE=<..>/_PipelineCache`).

1. Convert the capture to a trace (once):
   `psvi-trace convert --capture $CAP --out $TRACE`
2. List the golden passes: `psvi-firstpix --trace $TRACE --oracle $CAP/oracle --list`
3. CPU only, no Vulkan device: how many passes of frame 0 PSVI can prepare, what is refused
   and why (skip reasons, upstream-missing, blockers):
   `psvi-firstpix --trace $TRACE --oracle $CAP/oracle --capture $CAP --frame 0 --no-gpu --out out-nogpu`
   (the `PROGRESS` and meter lines at the end are the pass count).
4. On the GPU: `PSVI_ALLOW_REAL_GPU=1 psvi-firstpix ... --frame 0 --out out-gpu`; add
   `--pass N` to stop after pass N, `--split-ops 8` to make a hang name its ops
   (`out-gpu/presubmit.log`). Pictures: `out-gpu/passNNN-*__left-reference_middle-PSVI_right-diff.png`.

Validation is on by default. Without `VK_LAYER_KHRONOS_validation` installed (Arch:
`vulkan-validation-layers`) the run prints a WARNING and continues without it;
`--no-validation` turns it off explicitly .

## Shared renderer first, SRT guard on (2026-11-29, FRAME9)

- The whole-frame result goes through the SHARED renderer: `psvi-render-replay` (crate psvi-replayd)
  = this crate's drive + golden comparison + `psvi_backend::render`. This harness stays the
  diagnostic front end (drive, oracle tools, pictures, `--no-gpu`, `--spirv-override`, `--pass`).
- SRT guard (module `srt`): a stage whose flattened SRT differs from the reference's in a
  POINTER-LIKE word (a word pair forming an address in mapped guest memory) is refused; ON by
  default here and in psvi-render-replay (`PSVI_FP_SRT_STRICT=0` / `--no-srt-strict` turn it off).
  Host-side words (image-heap slot addresses) do not count.
- psvi-render-replay `--from-capture 15 --gpu-memory-call C`: the pass stays off the GPU, its buffer
  outputs come from the capture's memory at call C (`Lowering::host_provided` untaints them), its
  targets from golden; `--unit-ops 64` (default) units, each waited for; METER and SHORTCUTS lines.
- RSS lines (`RSS <stage>: ... anon/file`) in the drive notes and at the run's end.
