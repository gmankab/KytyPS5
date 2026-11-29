# psvi-walk: compiler-independent walk programs

A walk finds, per draw/dispatch and shader stage, what the stage binds: it follows pointer chains
from user data through guest memory and emits buffer/image/sampler descriptors, flattened-SRT words,
walked values and the specialization that selects the module. This crate holds (1) the **walk
program** format and its validator, (2) the **executor**, (3) **front end A**, which builds programs
from the C++ translator's resource plans. A Rust compiler targets the same format (front end B).

## Format (`program`)
A program is flat data, validated once (`Program::validate`), no pointers into any compiler:
- `operands`: `Unknown | Const(u64) | UserData(i) | ShaderBase | Node(i)`; values are u64.
- `nodes` (lazy, memoized, at most one evaluation per walk; a node read while it runs reads as
  unknown, which is how loop-carried cycles terminate): `Alu(op)` strict (unknown argument ->
  unknown), `Select`, `ULt/ULe` (a zero bound decides without the other side), `And/Or` (a deciding
  side decides; a third operand is the right side refined under the left as mask), `Phi` (the values
  of reached predecessor blocks must agree), `Load{Address|ScalarBuffer|VectorBuffer, offset}` (one
  dword; buffer loads check the V# bounds and read zero outside), `Alias(operand)`.
- `blocks`: condition, <= 2 successors, flat reads, Phis to recheck. Reachability is a monotone pass
  over the blocks; reaching a predecessor of an evaluated Phi restarts with fresh values.
- `flat`: (value, word, branch_only); `sources`: up to 8 descriptor words, the blocks that list them
  (activity) and the resource roots that gate them; `images` activity; `outputs` (walked values).
- `resources`: buffer/image/sampler roots with the static facts the fixed materialization rules
  need (formatted, scalar, written, class, dimension, mip mode, ...). Rules, not code, derive
  descriptors and specialization fields; the rules are the module-variant contract of today's
  translator and live in `materialize`.
Bounds: <= 2^20 nodes/operands, block/source/word indices checked, recursion depth capped per walk.

## Reference mapping (KytyPS5 translator, GPL-2.0; `recompiler/ir/passes/`)
| Construct | Reference |
|---|---|
| operand folding, contexts (EXEC masks), memo | SrtWalker.cpp:698-759 `Evaluate`, 761-845 `Analyze` |
| loads: address, scalar buffer, uniform vector buffer | 847-874 `AnalyzeRead`, 1241-1351 `EmitRead` |
| Phi/Select/ULt/And/Or, strict ALU | 1119-1238 `EmitNode`, 1353-1575 `EmitStrict` |
| reachability with restart, flat words, activity, gated descriptors, outputs | 1577-1794 `Compile` |
| branch-only reads (unknown -> word left 0, not a failure) | 922-984 `MarkBranchReads` |
| descriptor gates | 655-696 `Consume` |
| buffers/images/samplers, uniform fill | ResourceMaterialization.cpp:2021-2267 |
| image/buffer specialization rules, fmask compaction | 1313-1582, 115-150, 218-226 |
| plan bytes | 2566-2630 `IoValues`/`IoPlan`, ir/Serialize.h |

## Front end A (`old`): what the C interface gives
`kyty_shader_plan_serialize` (and the store's plan records) return the whole `ResourcePlan` in the
store format (version 3): value graph, memory info, descriptor sources, resource blocks, SRT reads,
shader info, uniform fill. `old::decode` reads it field by field (bounds-checked, no panics) and
`old::lower` repeats the reference's static analysis (folding, contexts, branch-only marks), so the
emitted program walks like the JIT. Not lowered (program refused, the C walker stays in charge):
indirect descriptor sources (selector tables, image heap, heap rows, workgroup-keyed tables). See
the report for the share of stages this covers and for the header additions that would make the
format contract explicit (`kyty_shader_plan_format_version`).

## Executor (`exec`)
`WalkContext` (one per thread, `Send`, grow-only buffers sized by the largest program seen) holds
node state bytes, u64 slots, reach/activity bytes, flat words, descriptor words, outputs and the
load log `(address, value)`. `walk(&Program, &Inputs, &dyn WalkMemory)` allocates nothing after
warm-up and returns borrowed output. Memory is a trait (`read_dword`, optional `page` for a
per-walk 4-entry page cache). Output is deterministic and equal to the C walker's, load order
included.

## Caching hook
Every input of a walk is explicit: the user-data words the program can read
(`Program::user_data_used`), the shader base, and the loads. A cache entry is keyed by
(program id, those user-data values, shader base) and is valid while the versions of the pages in
`WalkOutput::pages()` are unchanged; checking it costs k word compares and p version reads.

## Front end B (Rust compiler)
See section "Front end B contract" at the end of `program.rs` docs; summary: emit one `Program` per
stage with operands/nodes in the form above, `resources` with the static facts, and flat-word
numbering equal to the module's SRT binding layout. `old::lower`'s output for three plan shapes is
checked into the tests as hand-written programs (`tests/handwritten.rs`).
