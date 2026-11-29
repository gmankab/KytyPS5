# Status and where help is useful

This file says what works, what does not, and which pieces someone else can pick up. It is updated by
hand; the date of the last update is at the bottom. Numbers come from reference captures of one title on
one machine (RADV, RX 7800 XT) unless stated otherwise.

## Getting a working pair

The backend only works with an emulator that carries the matching hook and translator interface. The
emulator is pinned as submodule `kyty`.

```
git clone --recurse-submodules -b psvi <repository url> psvi
cd psvi
scripts/build-all.sh          # emulator, translator library, backend library (see the script header)
```

`cargo test` needs no game data. Everything that renders needs a capture made with the emulator's
golden-capture switches (see the README, "How to run") and the emulator's shader store. Game data,
captures, traces and shader stores never go into the repository or into issues.

## What works

| Area | State |
|---|---|
| Command stream scan (`psvi-scan`) | Exact against the reference renderer on every capture tested |
| Sync (labels, flips) and presentation, live | Works; the title runs at 85–95 fps with rendering off |
| Memory tracking in the intended configuration | 0.12 ms per frame |
| Resolve (`psvi-resolve`): resources and pipeline keys per draw | Exact where the data is in CPU memory at release time |
| Planner (`psvi-plan`): passes and barriers | About 170 passes and 700–850 barrier commands per frame, checker passes on real frames |
| Shared renderer (`psvi-backend::render`) | Same results as the offline harness on the passes both render |
| Image heap (bindless texture table) | Works offline and in the live path |
| Live rendering | Loading screens and menus render through the backend; the 3D world does not yet |
| Offline harness (`psvi-firstpix`) | Renders single passes identically to the reference; a whole frame is not complete |
| Rust shader compiler (`psvi-shc*`), experimental and not used for rendering | 459 compute modules pass all static gates; on real inputs 90 of 97 tested modules write the same bytes as the reference translator's, at the same GPU time |
| Rust resource walker (`psvi-walk`) | Byte-identical to the translator's walker on all stages of five captures; off by default |

## What blocks a rendered 3D world

1. **Draws whose resources are selected by data the GPU writes earlier in the same frame** (40–90 % of
   open-world ops are affected directly or through their inputs). They must never be rendered from
   release-time memory. Two remedies are in work: deferring such ops until their producers finished and
   resolving again (`PSVI_RENDER_GPU_DEPENDENT=defer`, slow, interim), and translator variants that select
   buffers on the GPU (`psvi-gpudep` measures coverage: 57–79 % of affected stages so far).
2. **Guest memory on the GPU**: one copy per guest byte, keyed by canonical address (the title maps
   about 700 MiB at several addresses). Just rewritten in `psvi-record`/`psvi-backend`; not yet verified
   against the harness on a GPU.
3. **A long chain of compute dispatches (acceleration-structure build) hangs the graphics ring** in the
   offline frame. Compute pipelines were created without the guest wave size as required subgroup size;
   that fix is being verified. Everything after that pass waits on it.

## Where help is useful

Self-contained pieces, roughly in order of how much they unblock:

- **Run the offline harness on your own capture and GPU** (`psvi-firstpix --no-gpu` first, then with
  the GPU) and report pass counts, skip reasons and validation errors. A second GPU model has already
  found two build problems.
- **Renderer cost** (`psvi-backend/src/render`): lowering costs about 300k instructions per op; the
  target is about 20k. Per-op descriptor reuse, created-once views, a persistent per-frame texture table.
- **Resolve cost** (`psvi-resolve`): a serial post-pass costs more than half of resolve; it is being
  restructured. Guest reads without copying need a safe page accessor in `psvi-guestmap`.
- **Rust shader compiler**: resource discovery finds more buffers than a shader has in about half of
  the compute modules and most pixel and mesh modules (`shc-meter` shows it per module); pixel inputs;
  the 31 compute modules the reference runs as two 32-lane halves. The semantic suite
  (`cargo test -p psvi-shc-sem`) and `shc-gpu-real` (byte comparison on a real GPU) tell you at once
  whether a change is right.
- **Walk programs from the Rust compiler** (`psvi-walk` README, "Contract for the Rust compiler"): a
  second front end that emits walk programs directly; the old plans set a floor of about 16k
  instructions per walk, the contract aims at about 2k.
- **Multiple queues**: one older capture uses seven compute queues with their own labels; the sync
  layer has a single completion timeline (`psvi-sync`, `psvi-backend/src/gpu_sync.rs`).
- **GPU-written buffers in golden captures** (emulator side, capture code; being handed to an outside
  contributor): captures hold reference images per pass but no reference for buffers the GPU writes, so
  compute-only passes cannot be checked and replays read stale bytes for GPU-owned ranges. The capture
  format with GPU start state v2 and its tests are on the emulator's main.
- **Image heap in the Rust compiler's emitter** (`psvi-shc-spirv`; reserved for an outside contributor):
  about 3,500 modules sample the bindless texture table and read 0 today.
- **Capture time**: recording a capture hashes all tracked memory per call (minutes); that is on the
  emulator side.

## Ground rules

- GPL-2.0-only, like the emulator. Code and ideas from other GPL-2.0 projects are fine with attribution.
- No game data, no console SDK material, no firmware, no keys: not in code, tests, issues or logs.
- A change is judged by tests that compare against the reference renderer: scan and resolve parity
  tests, the planner checker, pass images of the harness, byte comparison for shaders. Please say which
  of them you ran.
- Layering is checked by `cargo run -p psvi-xtask -- check-deps`.

Last updated: 2026-11-29.
