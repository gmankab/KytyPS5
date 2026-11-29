# psvi-walk: compiler-independent walk programs

A walk finds, per draw/dispatch and shader stage, what the stage binds: it follows pointer chains
from user data through guest memory and emits buffer/image/sampler descriptors, flattened-SRT words,
walked values, call targets and the specialization that selects the module. This crate holds the
**walk program** format and validator (`program`), the **executor** (`exec`) with the fixed
**materialization rules** (`materialize`, `format`), the material/per-draw **partition**
(`partition`) and **front end A** (`old`: programs from the C++ translator's resource plans).

## Format (`program`, details in its module docs)
Flat data, validated once, no pointers into any compiler. Operands `Unknown | Const(u64) |
UserData(i) | ShaderBase | Node(i)`. Nodes are lazy and memoized (one evaluation per walk; a node
read while it runs is unknown, which ends loop-carried cycles): strict `Alu` ops, `Select`,
`ULt/ULe` (zero bound decides), `And/Or` (deciding side; right side refined under the left mask),
`Phi` (values of reached predecessor blocks must agree), `Load{Address|ScalarBuffer|VectorBuffer,
offset}` (V# bounds, zero outside), `Alias`. Blocks: condition, successors, flat reads, Phis to
recheck (reaching a predecessor of an evaluated Phi restarts the pass). Flat reads
(`branch_only`: unknown leaves 0). Descriptor sources (<= 8 words, gated by the roots that consume
them, active when a listing block is reached). Outputs, call targets, workgroup-keyed sources.
Resource roots carry the static facts the rules need. Bounds: 2^20 items, all indices checked.

## Reference mapping (translator, GPL-2.0, `recompiler/ir/passes/`)
| Construct | Reference |
|---|---|
| folding, EXEC-mask contexts, memo | SrtWalker.cpp:698-759 `Evaluate`, 761-845 `Analyze` |
| loads | 847-874 `AnalyzeRead`, 1241-1351 `EmitRead` |
| Phi/Select/ULt/And/Or, strict ALU | 1119-1238 `EmitNode`, 1353-1575 `EmitStrict` |
| reachability + restart, flat, activity, gated descriptors, outputs | 1577-1794 `Compile` |
| branch-only reads, forwarded reads | 878-984 `MarkForwardedReads`/`MarkBranchReads` |
| gates | 655-696 `Consume` |
| buffers/images/samplers, uniform fill, indirect args | ResourceMaterialization.cpp:2021-2267 |
| image specialization, fmask compaction | 1313-1499, 1580; `ValidImageDescriptor` 115-150 |
| plan bytes | 2566-2630 `IoValues`/`IoPlan`, ir/Serialize.h |

## Front end A (`old`)
`kyty_shader_plan_serialize` returns the whole `ResourcePlan` (store format 3). `old::decode`
reads it field by field (bounds-checked); `old::lower` repeats the JIT compiler's static analysis,
so programs walk exactly like the JIT code, load order included. Refused (C walker stays in
charge): plans whose roots use indirect descriptors (selector tables, image heap, heap rows).
`lower` recurses like the reference (deep value chains need a few MiB of stack).

## Executor (`exec`)
`WalkContext`: one per thread, grow-only buffers (node states, u64 slots, reach/activity, flat
words, descriptor words, outputs, materialized resources, spec bytes); no allocation after
warm-up, no global state. `walk(&Program, &Inputs, &dyn WalkMemory, want_pages)`. Loads are kept as
coalesced ranges (always) and as (address, value, node) (`Config::record_values`). Memory: a trait
with `read_dword` and optional whole-page access (4-entry page cache per walk).

## Caching hook and partition
Inputs are explicit: user-data words (`Program::user_data_used`), shader base, indirect-args
address, loads. A cache entry = (program, those values) valid while the versions of
`WalkOutput::pages()` are unchanged. `partition` splits nodes into material-only (only T#/S#
words depend on them) and per-draw; measured on the reference sets (see report): material-only
nodes are ~8% of evaluations, and their keys never recur between frames because the T#/S# words are
loaded through per-frame tables. The cacheable unit with old plans is the rule evaluation keyed by
descriptor content (T#/S# words recur); a compiler that wants a cacheable material prefix must load
texture/sampler descriptors from a stable table (descriptor pool index in user data / a fixed root),
not through the per-draw constant chain.

## Front end B (Rust compiler) contract
Emit one `Program` per stage: nodes in dependency form (loads with V#-word operands and constant
offsets), blocks only for uniform branches that change resource use, flat words in the module's
SRT layout, one source per bound descriptor, roots in binding order with their static facts,
call targets as (lo, hi) operands. Checked by hand-written programs of three shapes
(`tests/handwritten.rs`: pointer chain, uniform branch, loop Phi with restart).
