# psvi-walk: compiler-independent walk programs

A walk finds, per draw/dispatch and shader stage, what the stage binds: it follows pointer chains
from user data through guest memory and emits buffer/image/sampler descriptors, flattened-SRT words,
walked values, call targets and the specialization that selects the module. This crate holds the
**walk program** format and validator (`program`), two **executors** with identical results
(`exec`: the reference; `fast`: the compiled form used in production), the fixed
**materialization rules** (`materialize`, `indirect`, `format`), the material/per-draw
**partition** (`partition`) and **front end A** (`old`: programs from the C++ translator's
resource plans).

## Format (`program`, details in its module docs)
Flat data, validated once, no pointers into any compiler. Operands `Unknown | Const(u64) |
UserData(i) | ShaderBase | Node(i)`. Nodes are lazy and memoized (one evaluation per walk; a node
read while it runs is unknown, which ends loop-carried cycles): strict `Alu` ops, `Select`,
`ULt/ULe` (zero bound decides), `And/Or` (deciding side; right side refined under the left mask),
`Phi` (values of reached predecessor blocks must agree), `Load{Address|ScalarBuffer|VectorBuffer,
offset}` (V# bounds, zero outside), `Alias`. Blocks: condition, successors, flat reads, Phis to
recheck (reaching a predecessor of an evaluated Phi restarts the pass). Flat reads
(`branch_only`: unknown leaves 0). Descriptor sources (<= 8 words, gated by the roots that consume
them, active when a listing block is reached). Outputs (gated walked values), call targets,
workgroup-keyed sources. **Indirect descriptors** (`Program::indirect`, `Source::indirect`): a
descriptor the GPU selects from a table: table source and geometry (offset, immediate, stride,
record bytes, maximum, scalar/indexed), optional pointer table (child pointers), optional selector
read (rows, bitset, byte ranges, first/count, mask ranks, V#-strided records, field extraction,
exclusion), walked key count / first key / mask, workgroup keying, explicit candidate sources,
selector-key group. Resource roots carry the static facts the rules need. Bounds: 2^20 items, all
indices checked.

## Reference mapping (translator, GPL-2.0, `recompiler/ir/passes/`)
| Construct | Reference |
|---|---|
| folding, EXEC-mask contexts, memo | SrtWalker.cpp:698-759 `Evaluate`, 761-845 `Analyze` |
| loads | 847-874 `AnalyzeRead`, 1241-1351 `EmitRead` |
| Phi/Select/ULt/And/Or, strict ALU | 1119-1238 `EmitNode`, 1353-1575 `EmitStrict` |
| reachability + restart, flat, activity, gated descriptors, outputs | 1577-1794 `Compile` |
| branch-only reads, forwarded reads | 878-984 `MarkForwardedReads`/`MarkBranchReads` |
| gates and walked outputs of direct and indirect roots | 640-696 `AddOutput`, `Consume` |
| buffers/images/samplers, uniform fill, indirect args | ResourceMaterialization.cpp:2021-2267 |
| indirect tables, image heap, heap rows, runtime buffer tables, scan cache | 666-1260 `MaterializeIndirectDescriptor` |
| selector keys, key counts | 391-637 `ResolveSelectorKeys`, 376-389 `EvaluateIndirectCount` |
| candidate normalization, table/selector checks | 278-354, 356-374, 264-273, 647-663 |
| image specialization, indirect candidate checks, fmask compaction | 1313-1582; `ValidImageDescriptor` 115-150 |
| plan bytes | 2566-2630 `IoValues`/`IoPlan`, ir/Serialize.h |

## Front end A (`old`)
`kyty_shader_plan_serialize` returns the whole `ResourcePlan` (store format 3). `old::decode`
reads it field by field (bounds-checked); `old::lower` repeats the JIT compiler's static analysis,
so programs walk exactly like the JIT code, load order included. Every plan of the five reference
sets is lowered (no refusals; `Coverage` keeps the reasons for damaged plans). `lower` recurses
like the reference (deep value chains need a few MiB of stack).

## Executors
`WalkContext`: one per thread, grow-only buffers, no allocation per walk after warm-up (the rules'
scan cache and selector keys are per context and reset when the program changes, as the
reference's `WalkScratch::Prepare`), no global state. Inputs: user data, shader base,
indirect-args address, workgroup counts, the host's image heap (`ImageHeap`) and heap rows
(`HeapRows`). Memory: `WalkMemory` (`read_dword`, optional whole-page access, `read_dwords` for the
rules' table reads, which are specialization reads).
- `exec`: `walk(&Program, ..)`, the reference executor (direct transcription of the semantics).
- `fast`: `Fast::new(program)` once per program, `walk_fast(&Fast, ..)` per walk. Every operand is
  a slot index into one cell array (value + state): unknown, shader base, constants and the
  user-data words the program reads are written per walk, nodes reset; nodes carry inline argument
  slots and typed load kinds; walk-body lists are flattened, gates pre-resolved (ungated sources and
  outputs skipped), successors split into "later block without rechecks" (marked with one store) and
  the rest; the value log is a compile-time switch (ranges only by default); depth checks only for
  programs large enough to exceed the bound; an 8-entry page TLB and a 256-byte line cache for
  memories without page access.
Loads are kept as coalesced ranges (always: the GPU-dependence input) and as (address, value,
node) when `Config::record_values`.

## Caching hook and partition
Inputs are explicit: user-data words (`Program::user_data_used`), shader base, indirect-args
address, loads. A cache entry = (program, those values) valid while the versions of
`WalkOutput::pages()` are unchanged. `partition` splits nodes into material-only (only T#/S#
words depend on them) and per-draw (see the contract below for what the measurements imply).

## Contract for a compiler front end (front end B)
Emit one `Program` per stage: nodes in dependency form (loads with V#-word operands and constant
offsets), blocks only for uniform branches that change resource use, flat words in the module's
SRT layout, one source per bound descriptor, roots in binding order with their static facts,
call targets as (lo, hi) operands. Checked by hand-written programs of three shapes
(`tests/handwritten.rs`: pointer chain, uniform branch, loop Phi with restart).

What the measurements say a compiler should emit so that a walk costs ~2-3k instructions
(today, front end A: 58-70 node evaluations, 45-52 loads in 12-16 ranges, 24-31 blocks per
program on the direct programs; 122-137 evaluations and 91 loads over all programs; the compiled
executor spends ~25-35 instructions per operand read and node, ~40 per load, ~100 per block, ~3k on
the rules):

1. **Few blocks.** Blocks only where the set of bound resources changes with a uniform value the
   CPU can read; straight-line SRT access, loops over descriptor arrays and wave-divergent
   branches are not blocks (the old plans carry 24-31 blocks per program, up to 250, mostly
   control flow of the shader that does not change bindings). Target: 0-2 blocks; no Phi
   rechecks (they force restarts).
2. **Descriptors as straight loads from one table.** A V#/T#/S# is 4/8 `Load{Address}` nodes with
   the same base operand (one user-data pair or one root pointer load) and constant offsets, so
   the loads of a stage form 1-3 contiguous ranges. No descriptor reached through a chain of
   per-draw constant-buffer loads, no `VectorBuffer` loads with lane guards for uniform data.
3. **Constant operands.** Offsets, V# words 2/3 used only for bounds, and record strides as
   `Const` (the executor reads every operand through its cell; a constant costs as much as a node).
4. **No CPU-scanned indirect tables.** Selector scans, bounded-table probes, heap rows and the
   image heap cost 90k (C) / 220k (Rust, both reading the same tables) instructions per walk on
   the 12% of walks that have them. Emit GPU-side indexing into one host-resident descriptor
   heap (an index or byte offset as a flat word) instead of `Program::indirect`.
5. **No specialization from descriptor contents.** Format, swizzle, dimension, stride and mip
   facts that select the module are read from T#/V# words today, so every walk must
   materialize all descriptors and encode the specialization (~3k instructions). A module that
   takes these as runtime shader data needs no rules on the CPU; the specialization becomes a
   function of the program alone (or of a few user-data bits).
6. **Textures and samplers from a stable root.** Keyed by root pointers, material walks recur 0%
   between frames (descriptors are reached through per-frame tables); keyed by program +
   descriptor content, 52-67% recur. Loading T#/S# from a descriptor pool whose index is in user
   data (or a fixed root) makes the material part cacheable by (program, user-data words) with
   page versions as validity (`partition`, `WalkOutput::pages`).
7. **Flat words as ranges.** The flattened SRT is 38-47 words per walk read word by word; a
   compiler that lays the shader's SRT out as copies of guest ranges lets the host copy
   (base, length) instead of evaluating one node per word.

Budget that follows: <= 16 nodes, <= 10 loads in <= 3 ranges, <= 2 blocks, no indirect roots,
no content-dependent specialization: ~0.4k (setup) + 16 x 35 + 10 x 40 + 0.3k (outputs)
~= 1.7-2.5k instructions per walk with this executor, against 7.6k for the C walker on old plans.

## Results (reference sets, frames 0+1; evidence in the session notes)
- Coverage and parity: every stage of the five sets (114,557 stages: compute, mesh, pixel,
  vertex) lowered and walked; outputs, load list and order, specialization bytes and reads,
  indirect tables byte-identical to the C walker on all of them; compiled == reference executor
  on all of them.
- Cost per walk, single thread, perf instruction/cycle counters, same walks:

  | walks | C walker | compiled executor |
  |---|---|---|
  | gold-1 f0, direct programs (14,375) | 7.6k instr / 13.7k cycles | 17.2k / 16.3k |
  | bench-world f0, direct (12,867) | 8.9k / 17.1k | 19.9k / 17.3k |
  | gold-1 f0, all (16,318) | 17.6k / 67.2k | 41.4k / 42.6k |
  | bench-world f0, all (14,675) | 21.1k / 72.0k | 49.1k / 52.6k |

  Direct walks are latency-bound on their dependent pointer-chain loads in both walkers; the
  interpreter executes ~2.3x the instructions of the generated x86 code. Walks with indirect
  roots (12-13%: 592 node evaluations, 314 block visits per walk) take half the cycles of the C
  walker. psvi-resolve with `PSVI_WALK=rust`: identical oracle parity, 13-14% fewer cycles per op.

## Tools
- `examples/walk_parity.rs`: drives psvi-resolve's stage over a capture and compares, per stage,
  the C walker with the Rust walkers (outputs, load list and order, specialization reads, indirect
  tables) and the compiled with the reference executor; times both; `--dump FILE` writes the
  timing frame's walks (plans, inputs, touched pages).
- `examples/walk_bench.rs FILE`: executor cost over a dump in seconds (`--check`: compiled ==
  reference on every walk); perf counters around the timed loop.
