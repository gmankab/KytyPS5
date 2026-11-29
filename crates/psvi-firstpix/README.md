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

## Incident (real GPU) and what is untested

The first frame run with the contract path (before the module-mismatch refusal existed) hung
the gfx ring in pass 61 (1024x1024 shadow depth pass, mesh draws, ops 9199-9216): with the key
built from resolve's own module ids, the pass that the oracle-key path had skipped (store key
stage ids != resolved ids at op 9212: resolved mesh module 424fc4c85e8ca1ff, reference
f58e272fda2b1dab) was executed for the first time; the ring timed out and the driver performed
a full GPU reset. The module-mismatch refusal and the upstream-missing rule were added after
that and have NOT run on the GPU; neither has the contract path itself beyond pass 60.
