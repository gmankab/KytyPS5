# `psvi-shc` — Pure-Rust Shader Compiler Pipeline for PSVI

> **Status (2026-11-29): experimental, not usable for rendering, not used by any stage, off by default.**
>
> The meter is `shc-meter` (crate `psvi-shc-review`): for every stored reference module of the corpus it
> compiles exactly the reference's recipe inputs and checks `spirv-val --target-env vulkan1.3` and
> interface equality (descriptor set/binding/kind/array length, push-constant block, stage I/O) with the
> stored module. Corpus: 10,781 stored modules of 3,209 programs (451 recipe module ids without a stored
> module are skipped). Current table (see "Status log" below for history):
>
> Since 2026-11-29 the gate is BINDABLE, not equal (owner decision): every descriptor the module
> declares sits at a (set, binding) the stored module declares, with the same descriptor type, an
> array no longer than the reference's and only aliases the reference declares; a declared push
> block has the reference's members at its offsets; located stage I/O matches; outputs the
> reference writes are written (`psvi_shc_review::bindable`). Interface equality stays a column.
> Corpus snapshot: 10,785 stored modules.
>
> | stage | modules | compiled | spirv-val clean | interface equal | bindable | resource lists equal |
> |---|---|---|---|---|---|---|
> | compute | 5354 | 5352 | 5352 | 0 | 854 | 2337 (43.7%) |
> | pixel | 3869 | 3869 | 3869 | 0 | 41 | 324 (8.4%) |
> | vertex | 327 | 327 | 327 | 0 | 0 | 19 (5.8%) |
> | mesh/primitive | 1235 | 0 | 0 | 0 | 0 | - |
>
> "Resource lists equal": our buffers / images / samplers (count, order, sampled vs storage class,
> dimension, read/written/atomic, depth compare), sampled pairs and the user-data registers read
> as data, against the stored module's lists truncated to the reference's translated resources
> (the specialization's appended indirect candidates removed). Before this round: 0.1% / 0.8% / 2.8%.
>
> Proven: decoder instruction boundaries equal the reference decoder on every program (review);
> every module that compiles passes `spirv-val` (structured control flow from a port of the reference's
> goto-eliminating structurizer, plus a SPIR-V type-legalization pass).
> Not proven / known wrong: semantics (validity is not correctness: see "Known semantic gaps") and
> the interface. No module can replace a stored one yet.
> No claims about speed are made. GPU execution tests are `#[ignore]`d (modules from this compiler
> crashed the real driver during review); all verification is CPU-side.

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
| `psvi-shc-spirv` | 0 (`formats`) | SPIR-V 1.5 binary emitter for **Layout v0** (intended to match the reference layout; measured interface equality is 0 today) and **Layout v1** (`LAYOUT-V1.md`: `NonWritable` separate read-only buffers + direct `SPV_KHR_physical_storage_buffer` BDA) |
| `psvi-shc` | 5 (`hosts`) | Front door, `RustShaderTranslator` (`impl psvi_host::ShaderTranslator`), versioned `ModuleInfo` (`PSVIMI01`), `CoverageReport`, and Vulkan GPU tests (all `#[ignore]`d; CPU-side verification only) |

## Integration

`psvi_shc::RustShaderTranslator` is object-safe (`&dyn psvi_host::ShaderTranslator`), `Send + Sync`,
and keeps no process-global state or signal handlers. It can be swapped in or run side-by-side
against the C++ reference translator once `psvi-resolve` / `psvi-compile` / `psvi-firstpix` finish
migrating from `psvi-shader` to `psvi_host::ShaderTranslator`.

See [`LAYOUT-V1.md`](LAYOUT-V1.md) for the proposed v1 descriptor/BDA binding contract.

## Reproducible Verification (CPU only)

```bash
# 1. Unit and end-to-end tests (CPU). The gpu_verify tests are #[ignore]d on purpose: do not run them.
cargo test -p psvi-shc-decode -p psvi-shc-ir -p psvi-shc-translate -p psvi-shc-plan -p psvi-shc-spirv -p psvi-shc -p psvi-shc-review

# 2. The corpus meter (needs the reference library: KYTY_SHADER_LIB_DIR / KYTY_SHADER_INCLUDE_DIR,
#    and spirv-val on PATH). Writes one TSV row per stored module; keep the TSV outside git.
cargo run --release -p psvi-shc-review --bin shc-meter -- \
    --recipes "$PSVI_SHADER_STORE/<title>.recipes" --store "$PSVI_SHADER_STORE/<title>.shaders" --out <dir>/meter.tsv

# 3. Per-module override files, gated by spirv-val and interface equality (writes nothing today)
cargo run --release -p psvi-shc-review --bin shc-override -- --recipes R --store S --modules all --out D

# 4. Lint and layer checks
cargo clippy -p psvi-shc-decode -p psvi-shc-ir -p psvi-shc-translate -p psvi-shc-plan -p psvi-shc-spirv -p psvi-shc -p psvi-shc-review --all-targets -- -D warnings
cargo test -p psvi-xtask --test deps
```

## Status log (shc-meter, stored modules: compiled / spirv-val clean / interface equal)

| step | compute (5353) | pixel (3865) | vertex (327) | mesh (1230) |
|---|---|---|---|---|
| level 1 baseline (meter introduced) | 5351 / 452 / 0 | 3865 / 49 / 0 | 327 / 215 / 0 | 0 / 0 / 0 |
| L2: goto-eliminating structurizer (port of the reference's) | 5352 / 512 / 0 | 3867 / 53 / 0 | 327 / 217 / 0 | 0 / 0 / 0 |
| L2: SPIR-V type legalization (bitcast / bool<->int at uses) | 5352 / 3536 / 0 | 3868 / 1873 / 0 | 327 / 326 / 0 | 0 / 0 / 0 |
| L2: opcode fixes (ImageTexelPointer, ImageQueryLod), storage-image read/size, group-op typing, Flat, DepthReplacing | 5352 / 5306 / 0 | 3868 / 2822 / 0 | 327 / 327 / 0 | 0 / 0 / 0 |
| L2: non-compute LDS as a per-invocation array, R32ui images for atomics | 5352 / 5352 / 0 | 3868 / 3868 / 0 | 327 / 327 / 0 | 0 / 0 / 0 |
| L3 (partial): cmpx/compare masks with EXEC, named cndmask mask, carries, signed-overflow SCC, class mask | 5352 / 5352 / 0 | 3868 / 3868 / 0 | 327 / 327 / 0 | 0 / 0 / 0 |
| A: EXEC-masked writes/stores, mask words + SGPR mask tags, wave-vote branches, loop-carried registers | 5352 / 5352 / 0 | 3868 / 3868 / 0 | 327 / 327 / 0 | 0 / 0 / 0 |
| B (started): shader-data/push placement rule, built-ins only when read; MAD unfused | 5352 / 5352 / 0 | 3868 / 3868 / 0 | 327 / 327 / 0 | 0 / 0 / 0 |
| R1: resource discovery after DCE, image identity, descriptor value equivalence, descriptor-table reads live (corpus 10,785) | 5352 / 5352 / 0 (bindable 854) | 3869 / 3869 / 0 (bindable 41) | 327 / 327 / 0 (bindable 0) | 0 / 0 / 0 |

First interface difference per module after B (started), shc-meter: compute: descriptor type 2799, array
length 1068, several variables on one binding 406, push block 305 (was 2221), reference binding missing 272,
reference built-in missing 256, binding not in reference 138, extra built-in 108; pixel: array length 2302,
push block 1151 (was 168: the rule now follows the reference, but our resource counts differ, so the
shader-data size does not match), several variables on one binding 293, descriptor type 71; vertex:
reference binding missing 156, array length 89, push block 42.

Level 3 (execution model) status. Proven by CPU instruction-level tests (`psvi-shc-translate/tests/semantics.rs`:
assembler encodings, the IR evaluated per lane by a test-only interpreter, expectations from the
reference's semantics with file:line): V_CMPX is EXEC &= result and every VALU compare result is
EXEC-masked (Translate.cpp:732-738); V_CNDMASK_B32 (VOP3) uses the mask register it names, a
compare result or mask words tested at the lane's bit (Integer.cpp:576, Translate.cpp:625-653);
S_ADD_U32/S_ADDC_U32 and S_SUB_U32/S_SUBB_U32 carry/borrow through SCC, S_ADD_I32/S_SUB_I32 set SCC on
signed overflow (Control.cpp:89-139, Scalar.cpp); V_ADD_CO/V_ADD_CO_CI and V_SUB(REV)_CO(_CI) carry out
to the named mask and in from it; V_CMP_CLASS tests every mask bit (spirvEmitterAluHelpers.cpp:32-86).
Added (level A): VALU register writes are `Select(exec, new, old)` (Translate.cpp:325-338; V_WRITELANE
excepted, Control.cpp:482-490); memory stores and atomics run only in EXEC lanes (IR `PredBegin`/`PredEnd`,
emitted as a structured selection); EXEC and VCC are kept as mask words beside the per-lane Booleans, and
SGPR pairs carry the reference's thread bit and mask tag (Translate.cpp:581-730): VALU mask results write
ballot words, S_*_B64 logic / S_NOT_B64 / S_MOV_B64 / S_CSELECT_B64 / every S_*_SAVEEXEC / S_BCNT*_B64 /
S_FF*_B64 / S_CMP_*_U64 follow the reference (Integer.cpp:73-129, Control.cpp:35-88, :255-312,
Scalar.cpp:240-252); branches on EXEC/VCC are wave votes (`Ballot(p) != 0`, spirvEmitterFlow.cpp:886-925);
loop headers merge every register the loop body writes. CPU tests (`semantics.rs`, a test-only wave
interpreter that also rejects any divergent branch): masked writes, masked LDS store, saveexec save/restore
of both words, EXEC word counts/first-bit, execz/vccz votes, SGPR mask logic, loop-carried SGPR/VGPR.
Open in level A: V_MAD_U64_U32 (2 modules not compiled); exports are not predicated by EXEC; loads run in
every lane (only their register write is masked); the reference's own unit-test expectations
(ShaderRecompiler*.cpp, shaderCfgTests.cpp) are not ported yet.

Resource discovery (R1, ResourceTracking.cpp): resources are registered from the LIVE program
after dead-code elimination in block order (Run/Collect :590-603, :5760; was: at translation,
dead loads included), images are identified by (descriptor, sampled/storage class, dimension,
mip mode, depth compare, r128) (AddImage :5638-5676; was: descriptor only, loads and stores of
one texture merged), and descriptors by the structural equivalence of their dword values with
trivial Phis resolved (EquivalentValue, Program.cpp:97-136; was: the register's SRT origin, and
descriptors built in SGPRs collapsed onto user data). Scalar loads into VCC/EXEC/M0 are written
(were dropped). User-data registers read as data exclude registers used only as addresses of
scalar (SRT) reads, through Phis (`shader_data_user_registers`; the emitter does NOT use it yet:
it still places every live `GetUserData` in shader data, because SRT reads are not flattened-SRT
reads yet). Descriptors read from a descriptor table by scalar buffer loads keep those loads live
(`IrOp::DescriptorUse`, emits nothing), so the table buffer is a resource as in the reference.
Bindable is NOT a semantic check: a bindable module may still read SRT data through the page
table instead of the flattened SRT, and image operations are still 2D/float only; no override
files are produced from it yet. Remaining resource-list classes (shc-meter): compute buffer
count higher 2805; pixel image count higher 1699 (the reference merges images selected from a
descriptor table into one indirect resource; we register one per load), buffer count higher
1668; vertex user-data registers higher 178. Not-bindable: buffer/image arrays longer than the
reference's (follows from the counts), images declared one variable each instead of per-kind
arrays (array vs single descriptor), page-table binding where the reference has none. The
specialization decoder exists (`psvi_shc_ir::spec`), not consumed yet.

Level B (binding layout) status: started. Done: the shader-data placement rule (user-data registers the
program reads + per-buffer offsets/sizes/strides; in the push block at `PushData::Window::StartFor` with the
recipe's push window when it fits, else the shader-data binding, kind 56; spirvEmitterModule.cpp:279-296,
ShaderIR.h:540-551, 672-687), user data read at its position among the read registers; compute built-ins
declared only when read. Open: per-kind descriptor arrays with the reference's resource counts (needs the
reference's resource tracking: our discovery gives different buffer/image/sampler counts), buffer
u8/u16/u64 aliases, image kinds by numeric class/dimension (needs the specialization, level C), the
flattened-SRT binding and SRT reads at the reference's offsets, page table / fault buffer, LocalInvocationIndex.
Also fixed: V_MAC_F32 / V_MAD_F32 / V_MADMK / V_MADAK round the product before the add (reference FPMad32,
spirvEmitterAlu.cpp:207-220; was a fused FMA); FMA results carry NoContraction.

## Known semantic gaps (open)

Introduced or kept visible by the level-2 validity work (valid SPIR-V, not yet the reference's semantics):
- Type legalization converts at uses: 32-bit int<->float and signedness by bitcast (exact for
  registers), Boolean->integer as `select(b, 0xFFFFFFFF, 0)` and integer->Boolean as `x != 0`. Lane
  masks written by the translator no longer go through this path (words + per-lane Booleans, level A);
  other implicit Boolean->integer conversions by the legalizer are not audited against the reference.
- A storage image that is also sampled/gathered (one binding, one type) returns zero from the sample.
- Non-compute LDS is a per-invocation array of 1024 dwords (the reference sizes it from the input info).

From the review:

See the review (exec-mask predication, `cmpx`, carries, select condition register, `v_cmp_class`
mask, SGPR lane masks/saveexec, image-sampling modifiers, buffer stride/format, device-address loads
compiled to zero, no flattened-SRT/shader-data/fault-buffer/page-table bindings, no specialisation,
no back code, no push window, no mesh/primitive stage, pixel inputs ignore the input info, walk
without dynamic indices/flattened SRT, global Mutex in `walk`). Each is open until this file says otherwise.

## NOTICE

Logic ported from the reference translator (GPL-2.0, same license) cites the reference's file:line
in comments. A NOTICE entry for the reference in the repository's root NOTICE file is requested from
its owner (the root file is not owned by this crate's maintainers).
