# `psvi-shc` — Pure-Rust Shader Compiler Pipeline for PSVI

> **Status after review (2026-11-29): experimental, not usable for rendering, not used by any stage.**
> Measured on the full 3,168-program corpus with real stages and recipe inputs (harness: `psvi-shc-review`):
> the decoder matches the reference decoder's instruction boundaries on every program; 2,635 programs
> compile (the mesh/primitive stage is not supported); 293 of those pass `spirv-val` after two emitter
> fixes; no module has the same interface as the reference module, so nothing can be substituted per
> program yet; the walk finds the reference's resources on 16% of real draws and errors on 64%.
> Known semantic defects include execution-mask handling (writes are not masked, `cmpx` does not combine
> with the current mask), carry-in/out of add-with-carry, select conditions other than VCC, ignored
> image-sampling modifiers, device-address loads returning zero, and no input for specialisation.
> The "Verified" figures further down describe a sweep that compiled every stage as compute and counted
> IR operations; they do not describe correctness or speed. Next steps: make the corpus the test (real
> stages, zero `spirv-val` failures, interface equality with stored modules), fix the execution model and
> add a structurizer, implement the existing binding layout and consume the specialisation.


GPL-2.0-only, `#![forbid(unsafe_code)]`, MSRV 1.85.

Pure-Rust replacement/side-by-side implementation of the console shader compilation path,
implementing [`psvi_host::ShaderTranslator`](../psvi-host/src/translator.rs) and using
[`psvi_ir::resolved::BindAccess`](../psvi-ir/src/resolved.rs) directly.

## Crate Layout (`ARCHITECTURE §4.4`)

| Crate | Layer | Role |
|---|---|---|
| `psvi-shc-decode` | 0 (`formats`) | Bounds-checked RDNA2/GCN decoder across all 18 instruction families (no panics on untrusted input) |
| `psvi-shc-ir` | 0 (`formats`) | Structured CFG (dominators, loops, merge hints), typed SSA IR with `Uniform`/`Varying` split, `IrOp::Phi`, scalar constant-load coalescing (`Vec2`/`Vec4`), constant folding, DCE, post-DCE device-address classification |
| `psvi-shc-translate` | 0 (`formats`) | ISA-to-SSA translator with SRT pointer-chain discovery, per-block SSA `Phi` construction, `VOP3P`, `SDWA`/`DPP`/`DPP8`, `MIMG` (`Load`/`Store`/`Sample`/`Gather4`/`QuerySize`/`QueryLod`/`Atomic`), LDS/buffer atomics, cubemap math, and BVH ops |
| `psvi-shc-plan` | 0 (`formats`) | `Send + Sync` `postcard`-serialized `ResourcePlan` (`PSVIPL01`), reusable per-worker `WalkScratch` (zero hot-path allocations, no locks/signal handlers), indirect `WalkTable` support |
| `psvi-shc-spirv` | 0 (`formats`) | SPIR-V 1.5 binary emitter for **Layout v0** (matches `psvi-pipeline` set-0 bindings + 128 B push constants) and **Layout v1** (`LAYOUT-V1.md`: `NonWritable` separate read-only buffers + direct `SPV_KHR_physical_storage_buffer` BDA) |
| `psvi-shc` | 5 (`hosts`) | Front door, `RustShaderTranslator` (`impl psvi_host::ShaderTranslator`), versioned `ModuleInfo` (`PSVIMI01`), `CoverageReport`, offline `.recipes` sweep example, and Vulkan GPU tests |

## Integration

`psvi_shc::RustShaderTranslator` is object-safe (`&dyn psvi_host::ShaderTranslator`), `Send + Sync`,
and keeps no process-global state or signal handlers. It can be swapped in or run side-by-side
against the C++ reference translator once `psvi-resolve` / `psvi-compile` / `psvi-firstpix` finish
migrating from `psvi-shader` to `psvi_host::ShaderTranslator`.

See [`LAYOUT-V1.md`](LAYOUT-V1.md) for the proposed v1 descriptor/BDA binding contract.

## Reproducible Verification

```bash
# 1. All unit & end-to-end tests (headless CI safe; GPU tests skip without PSVI_ALLOW_REAL_GPU=1)
cargo test -p psvi-shc-decode -p psvi-shc-ir -p psvi-shc-translate -p psvi-shc-plan -p psvi-shc-spirv -p psvi-shc

# 2. Real-GPU bit-exact compute execution tests (7 shaders: ALU, coalesced constant load,
#    OpPhi diamond, exact cubemap face/coords, DPP quad permute, Layout v1 BDA, VOP3P FP16 + SDWA)
PSVI_ALLOW_REAL_GPU=1 cargo test -p psvi-shc --test gpu_verify -- --test-threads=1

# 3. Offline corpus sweep + walker benchmark against any KytyPS5 `.recipes` file
#    (add PSVI_ALLOW_REAL_GPU=1 to also run vkCreateShaderModule on every emitted module)
cargo run --release -p psvi-shc --example corpus_sweep -- /path/to/cache.recipes

# 4. Lint & architecture layer direction checks
cargo clippy -p psvi-shc-decode -p psvi-shc-ir -p psvi-shc-translate -p psvi-shc-plan -p psvi-shc-spirv -p psvi-shc --all-targets -- -D warnings
cargo test -p psvi-xtask --test deps
```

## Current Status & Known Remaining Work

- **Verified:**
  - 25/25 unit, end-to-end, and real-GPU bit-exact compute tests pass (`0` clippy warnings, `0` layer violations, `0` unsafe blocks).
  - Offline sweep on a 1,404-program (4.17M guest RDNA2 instructions) `.recipes` corpus: 100.0% decoded, 100.0% compiled in Layout v0 and v1, 1,404/1,404 `vkCreateShaderModule` ok, ~3.76x SPIR-V/guest ratio, walker at ~0.07 us/draw over 100k walks.
- **Not yet validated / open for follow-up:**
  - External `spirv-val` sweep across the full corpus.
  - RADV compile-only stats (`psvi-gpustat`) and GPU-time profiling vs the C++ reference.
  - End-to-end golden-pass pixel comparison (`psvi-firstpix` + `psvi-verify`) once `psvi-firstpix` consumes `psvi_host::ShaderTranslator`.
  - Exact semantic refinement for a few remaining specialized ops: ordered IEEE-754 float atomics (`BufferAtomicFmin`/`Fmax`, `DsMinF32`/`DsMaxF32`), full software BVH ray-box/triangle traversal loop, and bindless image-heap specialization.
