# `psvi-shc` — Pure-Rust Shader Compiler Pipeline for PSVI

> **Status (2026-11-29, night, SHC5): experimental, not used by any stage. 563 modules are READY
> (460 compute, 56 pixel, 47 vertex; see below) and written as override files by `shc-override`;
> nothing else may replace a stored module.**
>
> The meter is `shc-meter` (crate `psvi-shc-review`): for every stored reference module of the
> corpus (10,785 stored modules of 3,211 programs in the measured snapshot) it compiles exactly the
> reference's recipe inputs and checks `spirv-val --target-env vulkan1.3`, interface equality,
> BINDABLE (`psvi_shc_review::bindable`: every descriptor we declare sits at a (set, binding) the
> stored module declares, same type, array no longer, only the reference's aliases; a push block has
> the reference's members; located stage I/O matches) and the resource lists. Since this round it
> also checks what decides whether a module computes what the reference computes:
>
> - **gaps**: places where the module knowingly does not compute what the reference does (image
>   operations, device-address access through the page table, formats it does not convert,
>   wave-level operations when the host subgroup size differs from the wave size, pixel input
>   attributes, ...). The translator and emitter record them in `IrProgram::gaps` /
>   `EmittedModule::gaps`; an IR op without a lowering is a compile error (never a silent 0).
> - **layout**: the shader-data layout the backend fills for the stored module (push start, user-data
>   and buffer-offset positions, dispatch-thread words, size) equals ours.
> - **flattened SRT**: the stored plan is walked on the CPU on synthetic user data and memory (every
>   dword a hash of its address, all loads served by the walker guard) and our slots, evaluated on
>   the same inputs, must give the same words in the same order (up to eight seeds; a word the walker
>   skips under a branch counts only once another seed verifies it).
> - **READY** = spirv-val clean, bindable, resource lists equal, no gaps, same layout, same
>   flattened SRT; for pixel and vertex modules also the stage I/O of the stored module (outputs
>   equal, located inputs a subset with the same interpolation decorations, built-in inputs equal:
>   `psvi_shc_review::pixel_io_diff`). Mesh modules are never READY (GPU rule).
>   `shc-override` writes only READY modules (`--bindable-only` for the old gate) and records each
>   module's guest wave size (sidecar first line, `waves.tsv`).
>
> | stage | modules | compiled | spirv-val clean | interface equal | bindable | resource lists equal | no gaps | READY |
> |---|---|---|---|---|---|---|---|---|
> | compute | 5354 | 5340 | 5340 | 1081 | 1873 | 2778 (52.0%) | 615 | 460 |
> | pixel | 3869 | 3869 | 3869 | 126 | 474 | 482 (12.5%) | 66 | 56 |
> | vertex | 327 | 327 | 327 | 70 | 229 | 239 (73.1%) | 200 | 47 |
> | mesh/primitive | 1235 | 1235 | 1235 | 0 | 156 | 541 (43.8%) | 0 | 0 |
>
> Mesh rows (branch shc-mesh, see "Mesh stage"): mesh structure equal to the stored module (execution
> model, topology, max vertices/primitives, local size, outputs by location/built-in with types and
> per-primitive decoration, built-ins written): 1235 / 1235.
>
> Proven: decoder boundaries equal the reference decoder; every compiled module passes spirv-val;
> the IR's instruction semantics pass the CPU suite `psvi-shc-sem` (1,418 of 1,426 cases, 8 cannot be
> translated: v_frexp_*, v_perm_b32, v_mad_u64_u32); READY modules read the same flattened-SRT words
> and shader data as the stored module. Not proven: whole-program results on a GPU (nothing here
> runs on a GPU; READY is the strongest CPU-side statement) and instructions the suite does not cover.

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

# 3. Per-module override files of READY modules (+ <id>.iface.txt sidecars, report.tsv, replaces.tsv)
cargo run --release -p psvi-shc-review --bin shc-override -- --recipes R --store S --modules all --out D

# 3b. BVH walk report (psvi_shc_ir::bvh_walk): per intersect, its walk loop or why none. Reads the
#     code and variant records of a .recipes2/.recipes file itself (no reference library needed);
#     --programs lists programs by hash, so keep that output outside git.
cargo run --release -p psvi-shc-review --bin shc-bvh-walks -- --recipes "$PSVI_SHADER_STORE/<title>.recipes2" [--programs]

# 4. Lint and layer checks
cargo clippy -p psvi-shc-decode -p psvi-shc-ir -p psvi-shc-translate -p psvi-shc-plan -p psvi-shc-spirv -p psvi-shc -p psvi-shc-review --all-targets -- -D warnings
cargo test -p psvi-xtask --test deps
```

## Status SHC7 (2026-11-29; SAMPLE docs/evidence/shc5/sample.txt, 760 stored modules, 190 per stage, not the whole corpus)

compiled / bindable / resource lists equal (of compiled) / READY, compute - mesh - pixel - vertex:

| source | compute | mesh | pixel | vertex |
|---|---|---|---|---|
| own discovery (`--source own`) | 190 / 86 / 53.7% / 20 | 190 / 29 / 48.4% / 0 | 190 / 77 / 23.2% / 6 | 190 / 143 / 77.4% / 29 |
| reference plan (`--source plan`) | 171 / 166 / 100% / 21 | 182 / 167 / 100% / 0 | 163 / 144 / 99.4% / 6 | 152 / 147 / 100% / 30 |

The plan source compiles 668 of the 760. The rest fail on: 38 vertex modules whose fetch the reference turns
into vertex attributes; 24 flattened-SRT slots this compiler cannot match to the reference's shared read; 12
reads we plan that the reference does not; 9 stale scalar-buffer entries; 4 BVH modules. READY is held back by
gaps, not by resources. The 32-lane halves are implemented; on the 486 "workgroup size differs" modules,
bindable went from 0 to 458 (plan source) and 393 (own discovery), and READY to 119 and 92.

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
| SHC4: flattened SRT, buffer path, formats, compute inputs, semantic fixes 1-32 (READY 462 compute) | 5340 / 5340 / 0 (bindable 846) | 3869 / 3869 / 1 (bindable 66) | 327 / 327 / 0 (bindable 0) | 0 / 0 / 0 |
| SHC4: Phi webs, lane reads, user-data base, LocalSize gate (READY 459 compute) | 5340 / 5340 / 0 (bindable 716) | 3869 / 3869 / 1 (bindable 66) | 327 / 327 / 0 (bindable 0) | 1235 / 1235 / 0 (bindable 62) |
| M1 (shc-mesh): mesh stage (entry registers, GS allocation, exports, MeshEXT module pass) | - | - | - | 1235 / 1235 / 0 (bindable 62, structure 1235) |
| SHC5: emitter branch merged (SHCBIND), GPU-selected descriptors (runtime validity; loads by device address), table-selected images, F3 lane test, READY pixel/vertex (READY 460 / 56 / 47) | 5340 / 5340 / 1081 (bindable 1873) | 3869 / 3869 / 126 (bindable 474) | 327 / 327 / 70 (bindable 229) | 1235 / 1235 / 0 (bindable 156) |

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
scalar (SRT) reads, through Phis (`shader_data_user_registers`, used by the emitter; planned scalar reads are flattened-SRT reads). Descriptors read from a descriptor table by scalar buffer loads keep those loads live
(`IrOp::DescriptorUse`, emits nothing), so the table buffer is a resource as in the reference.
Bindable is NOT a semantic check; READY (above) is the gate for override files. Remaining resource-list classes (shc-meter): compute buffer
count higher 2805; pixel image count higher 1699 (the reference merges images selected from a
descriptor table into one indirect resource; we register one per load), buffer count higher
1668; vertex user-data registers higher 178. Not-bindable: buffer/image arrays longer than the
reference's (follows from the counts), images declared one variable each instead of per-kind
arrays (array vs single descriptor), page-table binding where the reference has none. The
specialization (`psvi_shc_ir::spec`) is consumed for buffer strides, formats and swizzles.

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

## Memory path (this round; follows the reference emitter)

- **Flattened SRT** (`psvi_shc_ir::srt`, ResourceTracking.cpp PlanScalarReads :1516-1698,
  CollectScalarRead :1474-1514): after a dead-code elimination that keeps the descriptor dwords of
  live resources, scalar reads are collected in the reference's order (per memory instruction in
  block order: descriptor dwords, image then sampler, and a scalar read's address dwords, each
  read after the reads it depends on; then every scalar read), walker-computable addresses
  (user data, constants, earlier slots, integer ALU, invariant Phis) get slots, reads with the same
  address, offset, component, GLC and soffset share one, and each planned read becomes
  `IrOp::SrtRead { slot }`, a load from the flattened-SRT binding (kind 55, NonWritable/Restrict;
  EmitReadConst spirvEmitterMemory.cpp:2190). `IrProgram::srt_slots` keeps each slot's address
  (`SrtExpr`); scalar reads address 48-bit memory. s_load honours soffset and VCC/EXEC base pairs.
- **Shader data** (`Bindings`, ShaderIR.h:672-700; spirvEmitterModule.cpp:279-296): the user-data
  registers read as data, the dispatch-thread extent when used, per-buffer 8-bit binding offsets,
  bound sizes in bytes and run-time strides; in the push window at `StartFor` or the shader-data
  binding.
- **Buffers** (spirvEmitterMemory.cpp:72-133, 314-342, 510-520, 2202-2237): MUBUF byte address
  `index * stride + offset + soffset + imm` (stride: the specialization's static stride, or the
  run-time one from shader data; ADD_TID adds the guest lane to the index, the swizzle spreads
  the element index over stride-sized rows of `1 << (index_stride + 3)` dwords with the soffset
  outside), plus the binding offset with a wrap
  guard; every element is checked against the bound size (0 / no store / no atomic past it);
  scalar buffer reads add the offset per dword. Formatted loads/stores (`BufferLoadFormat` /
  `BufferStoreFormat`) decode the descriptor's (or TBUFFER's) format: uint/sint/unorm/snorm/
  uscaled/sscaled, 32-bit float, packed bit-fields, dst_sel swizzle, whole-span bounds, raw dwords
  for an invalid format (LoadFormattedPrepared :974-1033, BufferFormat.h); 16-bit/packed floats,
  D16 and sub-dword formatted stores are gaps. Float and 64-bit buffer atomics are rejected.
- **Compute inputs** (Translate.cpp:1146-1216): thread-id VGPRs, group-id SGPRs from the workgroup
  register, the thread-group size word, the dispatch-thread extent (initial EXEC), from the recipe's
  input info (`ComputeInputs`).
- Not lowered (gaps): device addresses through the page table / fault buffer, images (kinds,
  formats, arrays), BVH.

## Mesh stage

Plan (written before the code). Reference = the C++ translator (paths below `recompiler/` unless noted).
What the reference does with a guest NGG/primitive program (recipe stage 4, input info = vertex):
- Input facts: `ShaderMeshInputInfo` inside the 2112-byte vertex input info (shader.h:76-120), filled
  from registers in shader.cpp:592-656: threads = round_up(max(vpg or max_vertices, max_primitives),
  wave); max_vertices = GE_MAX_OUTPUT_PER_SUBGROUP; max_primitives = ppg * GE_NGG_SUBGRP_CNTL[8:0];
  output topology = VGT_GS_OUT_PRIM_TYPE + 1; provoking vertex; fast launch; indirect flags.
  Corpus survey (`shc-mesh`): every stored mesh module is 128 threads, wave64 on a 64-lane host
  subgroup, point-list input, fast launch, triangles, 128/128, no primitive id, no layer, no user clip
  planes, no clip-space transform; about 30% indirect with a parameter block.
- Entry (frontend/translate/Translate.cpp:1214-1338): draw parameters from push dwords 0..4
  (`MeshDrawParameter`, spirvEmitterFlow.cpp:748-766) or, for indirect + parameter block, from the
  device address in push 0..1; s2 = vertices<<12 | primitives<<22, s3 = wave id<<24 | waves<<28 |
  per-wave prim count<<8 | per-wave vertex count; fast launch: v5 = base + workgroup, v6 = workgroup.y;
  otherwise v0/v1 packed ES vertex offsets, strip parity, v2 primitive id, v5 = index fetched from
  the guest index buffer by device address (guarded by `indexed && local < vertices`), v8 = instance.
  Indirect draws patch user SGPRs s[8+slot] with the record's base vertex / first instance.
- `s_sendmsg MSG_GS_ALLOC_REQ` -> `MeshAllocate(m0)` (Control.cpp:197-204): invocation 0 stores
  m0[9:0] vertices and m0[22:12] primitives in a workgroup pair (spirvEmitterMesh.cpp:132-150).
- Exports (Attribute.cpp:97-117, spirvEmitterFlow.cpp:534-674), inside `if (exec)`: pos0 and params go
  to per-invocation private slots (the guest lane = output vertex); pos1..3 decode by
  PA_CL_VS_OUT_CNTL into clip/cull distances, point size, layer, viewport (ShaderIR.h:438-478);
  `exp prim` component 0 = packed indices (3 x 9 bits at 10-bit stride, bit 31 = null primitive),
  component 1 = primitive id when enabled. User clip planes: dot(plane push dwords, position).
  No zero-position clip guard in the mesh stage (it is Vertex only: spirvEmitterModule.cpp:657-668).
- Module (spirvEmitterModule.cpp:773-795, spirvEmitterMesh.cpp:45-252): MeshEXT, OutputVertices =
  max_vertices, OutputPrimitivesEXT = max_primitives, Output{Points,Lines,Triangles}, LocalSize =
  threads; outputs are arrays [max_vertices] (Position, ClipDistance f32[n], CullDistance, params
  vec4<f32> at Location = param index) and per-primitive arrays [max_primitives] (Primitive*IndicesEXT,
  CullPrimitiveEXT, PrimitiveId, Layer). main = call guest function; workgroup barrier;
  SetMeshOutputsEXT(alloc); invocation i < vertices writes vertex i, i < primitives writes primitive i.
  Bindings as compute (group 0, push window begin 5 = after the 5 draw dwords, ShaderIR.h:527-561).
  Specialization keys mesh fields (shader.cpp:466-474); they arrive through the input info.

Work items: (1) `MeshInputInfo` parse in psvi-shc-ir (validated, untrusted bytes), (2) IR ops
appended at the end of `IrOp`: `MeshDrawParameter`, `MeshAllocate`, `MeshExport{slot}`, (3) translator
`mesh.rs`: entry registers for all launch modes, sendmsg, exports with EXEC, aux-position decode,
(4) emitter `mesh.rs`: the guest body is emitted by the compute path (workgroup, LDS, built-ins),
exports go to private slots, then a word-level pass turns the module into MeshEXT with the
reference's outputs and the epilogue, (5) `shc-meter` mesh columns + `shc-mesh` survey and
structural comparison, (6) psvi-shc-sem mesh cases from independent models, (7) refuse (SafeReason)
what the corpus does not use and is not modelled: 32-lane host halves, layer/viewport/point size,
primitive id output, user clip planes, clip-space transform.
GPU rule: mesh modules hung the device once (2026-11-29): no mesh module may be written as an
override before its interface and outputs equal the reference's.

Status (M1). Meter, 1235 stored mesh modules: compiled 1235, spirv-val (vulkan1.3) 1235, bindable 62,
resource lists equal 524, flattened SRT equal 676 (after rebase on SHC4), mesh structure equal 1235 (model, topology, 128/128, LocalSize 128,
outputs and their types, built-ins written). Bindable and resource lists are limited by the shared
resource discovery (buffer counts above the reference's: 1169 "array longer"), not by the stage.
Where it lives: `psvi-shc-ir/src/mesh.rs` (input info, slots), `psvi-shc-translate/src/mesh.rs`,
`psvi-shc-spirv/src/mesh.rs`, `psvi-shc-review/src/{mesh.rs,bin/shc-mesh.rs}`, `psvi-shc-sem/src/mesh.rs`.
CPU checks: `psvi-shc-sem` tests/mesh.rs (entry registers of every launch path against an independent
model, index fetch from host buffers with partial groups, exports with partial enable / compressed /
EXEC mask / primitive / clip and cull, GS allocation, epilogue model, refusals; mutation-checked);
`psvi-shc-spirv` tests/mesh_tests.rs (interface, execution modes, epilogue constants, spirv-val).
Deliberate differences from the reference: SetMeshOutputsEXT counts are clamped to the declared
maxima (the reference passes larger requests through; undefined in Vulkan); private slots start at
zero (the reference's are undefined until written); the body uses LocalInvocationId.x, the epilogue
LocalInvocationIndex (equal for the one-dimensional workgroup). Gaps carried by every module: the
shared gaps (formatted buffers, image kinds, device-address loads: the indirect parameter block in
v0) apply as for compute.
Not verified without a GPU: that RADV builds and runs these modules, that the outputs match the
reference's images, the epilogue (only its structure and spirv-val are checked on the CPU). GPU tests
for an authorised worker, in this order: (1) one corpus mesh module whose stored module already
renders correctly, pipeline creation only, validation layer on; (2) the same draw alone, inputs from
golden data, outputs (positions, primitive indices, counts) read back and compared with the
reference module's for the same inputs; (3) an indirect (parameter block) module the same way.

## Resource discovery fixes (SHC4, later the same day)

- User data starts at the stage's user-data base SGPR (`GetUserData` carries the register; the
  NGG/primitive vertex programs have their user SGPRs from s8): vertex resource lists 5.8% -> 72.8%.
- A web of Phis whose only non-Phi operands are one value is that value (loop headers merge every
  register into Phi cycles; one descriptor became several buffers), in descriptor equivalence and
  flattened-SRT addresses.
- V_READLANE of a lane an earlier V_WRITELANE wrote reads the written value (SGPRs spilled to VGPR
  lanes; ReadLaneElimination.cpp), resolved after the loop Phis are complete.
- SHC5 (`psvi_shc_ir::descriptor`): descriptor runtime validity (RuntimeValidator,
  SrtWalker.cpp:274-460); buffer loads through a descriptor that is not a valid runtime value read
  memory by its base address and register no buffer (IndirectBuffer, ResourceTracking.cpp:5789-5795;
  carries the device-address gap); writes through such a V# take the carried bound buffer
  (CarriedBufferSource :5536-5555); images and samplers read from a descriptor table at a
  GPU-selected key are one resource per table position (MatchDescriptorReads / MatchTableOffset /
  InternSource, :3746-3832, :1961-1995, :1713-1767; gap: indirect selection not lowered).
- Open (full meter): compute buffer count higher 2365, pixel buffer count higher 1626 and sampler
  count lower 1574 (finite sampler descriptors, :4681, not ported), mesh buffer count higher 481,
  NativeDescriptorSource (:836-959) and the Phi-to-Select lowering (:1379-1418) not ported.

## MODE register

The reference ignores the shader MODE bits. `ModeSemantics::Hardware` (`ShaderCompiler::semantics`,
`TranslateConfig::mode`) assumes IEEE_MODE = DX10_CLAMP = 1 (the recipes do not carry the program's
RSRC1 MODE bits) and then: no output modifier, exact round-half-up V_CVT_RPI_I32_F32 (XREF D2, D4).
The default is the reference's. `shc-modes` (corpus census): no program writes MODE with S_SETREG
(only hwregs 20/21 in 7 compute and 25 in 5 pixel programs), no S_DENORM_MODE / S_ROUND_MODE, and
every compute and pixel input info has float_mode 0xc0.

## Binding layout and stage interfaces (SHCBIND)

Goal: modules the existing backend can bind with the stored module's layout. What the emitter now
declares (reference = the C++ translator, file:line in the code):

- **Images**: one array per reference binding kind (DescriptorBindingForImage, ShaderIR.h:592-660:
  float/uint/sint/depth-compare sampled, float/uint storage, uint atomic; base + dimension slot),
  element type from the first image of the kind (ImageType, spirvEmitterAnalysis.cpp:109-143: 1D
  as host 2D one texel high, Depth = compare, Sampled 1/2, Unknown format except R32ui atomics),
  length = sum of mip counts, elements in resource order (DefineDescriptors,
  spirvEmitterModule.cpp:248-268). Numeric class, dimension, mip count, cube and heap come from the
  specialization. Code: `psvi-shc-spirv/src/images.rs`; test `tests/image_tests.rs` (every kind,
  spirv-val). Heap images (set 1) are not declared: their operations read 0 (gap).
- **Samplers**: one array at kind 51, element = sampler index.
- **Buffers**: elements only for live buffers (a buffer operation accesses them;
  ShaderInfoCollection.cpp:296-315) that are not runtime-table roots; scalar reads of scalar-empty
  tables read 0 (ResourceMaterialization.cpp:2414-2426); shader-data offsets, sizes and strides
  per element. Only the u32 alias is declared (allowed by BINDABLE).
- **Vertex**: Position in a gl_PerVertex block plus the zero-position clip distance
  (spirvEmitterFlow.cpp:662-684); signed vertex/instance index.
- **Pixel** (`psvi-shc-ir/src/pixel.rs`, `IrProgram::pixel`, the 232-byte input info): every listed
  parameter as vec4 at ShaderPixelParameterLocation, aliases share a variable, Flat /
  NoPerspective; FragCoord / FrontFacing as the info says; MRT at ShaderPixelExportTarget with the
  target's class (uint/sint/packed UNorm); depth only when enabled; EarlyFragmentTests.
- **Compute**: the built-ins the reference declares from the input info (CollectComputeInputs).
- **LDS**: the array length is the reference's `LdsDwordCount` (spirvEmitterMemoryHelpers.cpp:306-317):
  the workgroup input info for compute and mesh, the pixel / vertex input info's `lds_size_dwords`
  otherwise; outside compute it is a per-invocation private array.
- **Image operations** (`psvi-shc-translate/src/image.rs`, test `tests/image_address.rs`): address
  operands as the reference lays them out (offset, bias, compare, derivatives, coordinates per
  dimension, LOD, clamp; A16 halves; mip / fragment index of loads and stores); typed fetch, read,
  write, atomics, sample (implicit LOD in the pixel stage, Lod/Bias/Grad/ConstOffset/Offset),
  depth compare, gather (offsets), resinfo, get_lod, for 1D/2D/2D array/cube (as 2D array with the
  reference's face mapping)/3D/MSAA and float/uint/sint. **None of these results is verified on a
  GPU**: every module with an image operation carries the gap "image operation (results not
  verified against the reference without a GPU)". Further gaps: heap images, dynamic-mip selection
  (mip 0), format conversion/swizzle/sRGB decode, D16 data, LOD clamp/adjust/horizontal gather,
  float image atomics, depth compare on 3D images, gathers with nonzero LOD.

`shc-meter` additions: `--modules <file>` (a fixed sample), binding kinds kept in bindable reasons,
`discovery_only` column (not bindable only because of array lengths: more buffers/images found or
live than the reference has), image-operation classes per module.

Meter (bindable; whole corpus): before (main d919972) compute 846, pixel 66, vertex 0, mesh 62;
after (m3, one commit before the final head): compute 1711, pixel 471, vertex 213, mesh 66
(interface equal 1 -> 1188). The closing whole-corpus run was stopped from outside (SIGTERM); on the fixed 600-module sample (150 per
stage, every k-th module id) the head gives bindable compute 51/150, pixel 15/150, vertex 109/150,
mesh 18/150 (main d919972 on the same sample: 27, 4, 0, 6); not bindable only because of array
lengths: compute 41, pixel 107, vertex 22, mesh 121.

Remaining not-bindable, by owner: buffer arrays longer than the reference's (kind 0): resource
discovery / live buffers (SHC4); "workgroup size differs" (SHC4's F1 check, 32-lane halves);
vertex modules whose fetch the reference turns into vertex attributes (embedded fetch,
ShaderRecompiler.cpp DetectEmbeddedVertexFetch; this worker, open); heap images (open).

## Image heap: IR contract for the emitter (SHC7)

What the IR carries so the emitter (`psvi-shc-spirv`) can lower heap images the way the reference
does. Reference paths are under `recompiler/` of the published emulator state. The emitter side
(declarations, lowering) is not implemented here; the meter shows those modules under the gap
`heap image (emitter)`.

Per root image, `ImageResource::indirect: Option<IndirectImage>` (filled by
`psvi_shc_ir::indirect::fill_indirect` from the draw's specialization, both resource sources; the
reference copies the same fields in ApplyResourceSpecialization, ir/passes/ResourceMaterialization.cpp
:2361-2392, and creates heap roots at :885-910). A root is an image whose specialization
`indirect_root` is its own index. Fields, named after the reference `ImageResource`
(ir/ShaderIR.h:243-250):
- `heap`: a resident image heap (slot words) rather than a descriptor table.
- `indirect_mapping_offset`: flattened-SRT word index of the mapping. Heap: word +0 = slot count,
  +1/+2 = low/high word of the slot table's device address (ResourceMaterialization.cpp:902-903).
- `indirect_search_iterations`: tables only.
- `indirect_resources`: every image of the specialized list whose `indirect_root` is the root, in
  index order; `[0]` is the root itself. Heap: `[k + 1]` is the image of slot kind `k`. Each entry
  (`IndirectCandidate`) has its index in the specialized list (candidates are appended after the
  translated images) and the facts that pick its descriptor type: `numeric_class`, `dimension`,
  `cube`, `depth_compare`, `storage`, `mip_count` (heap kinds: ImageHeapResource,
  ResourceMaterialization.cpp:2309-2323; DescriptorBindingForImage, ir/ShaderIR.h:652-700).

Per operation on a root, `IrProgram::image_keys[op value id] = key` (and `sampler_keys` for a root
sampler): the reference resource handle's `Arg(0)` (ir/passes/ResourceTracking.cpp:620-688). It is
a byte key: `index = key >> 2`; `u32::MAX` selects the trailing null slot. The key instructions are
ordinary IR emitted right before the operation by `psvi_shc_ir::indirect::materialize_keys` from
the table read's dynamic offset `d = offset & ~3` (the read's `Arg(1)`): V# table / heap
`d <= d + (imm & ~3) ? d + (imm & ~3) : MAX` (:656-658), address table
`table_offset <= d ? d - table_offset : MAX` (:652-654, needs the plan), sampler
`(offset >> ctz(stride)) << 2` (:647-651, needs the plan). Selector keys of non-heap tables are
not derived yet: such operations get the IR gap `indirect image/sampler key not derived (IR)`.

What the emitter has to do with them (reference):
- Declarations: per heap kind image (an `indirect_resources` entry other than `[0]`), one array of
  its descriptor type with `image_heap::CAPACITY` (262144) elements at set `image_heap::SET` (1),
  binding `image_heap::BINDING` (0), all kinds aliasing that binding; one array per binding kind
  (backend/spirv/spirvEmitterModule.cpp:255-262, ir/ShaderIR.h:564-572); heap images take no set-0
  element (`continue` at :262).
- Slot word (EmitImageHeapEntry, backend/spirv/spirvEmitterMemoryHelpers.cpp:63-81):
  `index = min(key >> 2, srt[mapping + 0])`, address = `(srt[mapping + 2] << 32 | srt[mapping + 1])
  + 4 * index`, one aligned 4-byte physical load.
- Selection (EmitImageAccess, backend/spirv/spirvEmitterImage.cpp:689-701): with one kind the slot
  word is the element of `indirect_resources[1]`'s array; otherwise `element = word & 0xFFFFF`,
  `kind = word >> 20` (`image_heap::KIND_SHIFT`) and a switch over the kinds accesses
  `indirect_resources[kind + 1]`'s array at `element` (NonUniform; spirvEmitterAnalysis.cpp:157-175).

Example: `crates/psvi-shc-ir/tests/heap_image.rs` builds an IR with one heap root and two kinds.

## Known semantic gaps (open)

Introduced or kept visible by the level-2 validity work (valid SPIR-V, not yet the reference's semantics):
- Type legalization converts at uses: 32-bit int<->float and signedness by bitcast (exact for
  registers), Boolean->integer as `select(b, 0xFFFFFFFF, 0)` and integer->Boolean as `x != 0`. Lane
  masks written by the translator no longer go through this path (words + per-lane Booleans, level A);
  other implicit Boolean->integer conversions by the legalizer are not audited against the reference.

From the review:

See the review (exec-mask predication, `cmpx`, carries, select condition register, `v_cmp_class`
mask, SGPR lane masks/saveexec, image-sampling modifiers, buffer stride/format, device-address loads
compiled to zero, no flattened-SRT/shader-data/fault-buffer/page-table bindings, no specialisation,
no back code, no push window, no mesh/primitive stage (now: see "Mesh stage"), pixel inputs ignore the input info, walk
without dynamic indices/flattened SRT, global Mutex in `walk`). Each is open until this file says otherwise.

## Image heap

The title uses a bindless texture table of about 3,500 modules: heap images at descriptor set 1,
binding 0, indexed at runtime through slot words. The Rust emitter now declares the heap arrays
and provides the slot word emission framework (`psvi-shc-spirv/src/heap.rs` and `images.rs`):

- **Declarations** (`heap.rs`): set 1, binding 0, one array per heap image kind (float 2D, uint 2D,
  sint 2D, float 2D array, float 3D, depth 2D, etc.), capacity = 262,144 elements
  (IR::ImageHeapCapacity, psvi-pipeline/src/layout.rs:55). Element type from the image's numeric
  class and dimension. Mirrors the test shader structure in
  `psvi-imageheap/shaders/heap_sample.comp:10-14`.
- **Slot word format**: `kind << 20 | element` (IR::ImageHeapKindShift, psvi-pipeline/src/layout.rs:57);
  element index in lower 20 bits (`ELEMENT_MASK = 0xFFFFF`).
- **Slot word emission** (`images.rs:emit_heap_slot_word`): emits the SPIR-V to read a slot word
  from the flattened SRT via BDA, mirroring the reference's `EmitImageHeapEntry`
  (spirvEmitterMemoryHelpers.cpp:63-81). Loads mapping[0] (count), mapping[1..2] (BDA address),
  computes `index = min(key >> 2, count)`, packs the 64-bit address, and loads the slot word.
- **Element extraction** (`images.rs:emit_heap_element`): extracts the element index and heap kind
  from a slot word. With exactly one heap kind, the slot word is the element directly. Otherwise,
  element = entry & 0xFFFFF and kind = entry >> 20, mirroring spirvEmitterImage.cpp:689-702.
- **NonUniformEXT**: decoration constant added to `builder.rs` for future use at heap access sites.
- **Tests** (`tests/heap_tests.rs`): verify heap array declarations for single and multiple kinds,
  including cases with no heap images.

**What is implemented**: heap array declarations for the kinds the corpus uses; slot word emission
function that generates valid SPIR-V for reading heap slot words from the flattened SRT; element
extraction function that decodes the kind and element from slot words. All functions take their
inputs as parameters and do not depend on IR field names, making them ready to integrate once the
translator provides the necessary data.

**What is not integrated (gap)**: the slot word emission and element extraction are implemented but
not yet called from image operations. The IR does not yet carry the key value or
`indirect_mapping_offset` for each heap image operation. The translator needs to be updated to
track which scalar buffer load provides the key for each heap image, and the emitter needs to call
`emit_heap_slot_word` and `emit_heap_element`, then use the result to index into the heap arrays
with NonUniform decoration.

**Reference citations**:
- Heap array declarations: spirvEmitterModule.cpp:255-262 (`IR::ImageHeapSet`, `ImageHeapCapacity`)
- Slot word reading: spirvEmitterMemoryHelpers.cpp:63-81 (`EmitImageHeapEntry`)
- Element extraction: spirvEmitterImage.cpp:689-702 (heap image access with kind switch)
- NonUniform decoration: spirvEmitterAnalysis.cpp:149-212 (`DecorateNonUniformDescriptor`)

**Remaining work**: (1) Update translator to track the key value and `indirect_mapping_offset` for
heap image operations. (2) Call `emit_heap_slot_word` and `emit_heap_element` from image operations
(ImageLoad, ImageSample, etc.) and use the extracted element to index into heap arrays. (3) Add
NonUniformEXT decorations to heap image loads. (4) Test on five heap-using modules of different
kinds with spirv-val and the meter.

## NOTICE

Logic ported from the reference translator (GPL-2.0, same license) cites the reference's file:line
in comments. A NOTICE entry for the reference in the repository's root NOTICE file is requested from
its owner (the root file is not owned by this crate's maintainers).
