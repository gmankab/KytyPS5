# psvi-resolve: the RESOLVE stage

Per draw/dispatch: derivation of the stages from the register snapshot, program lookup, the
resource walk through the shader translator and the binding output, emitted as
`psvi_ir::resolved::ResolvedSegment` (contract C1).

## Structure (`stage`, `work`)

| Part | Where | Owns |
|---|---|---|
| serial pre-pass | `ResolveStage::items` / `add_segment` / `register_shader` | snapshot store (register files built once per snapshot, freed by the segments' `RetireWatermark`), registrations, op identity |
| parallel phase | `work::Shared::resolve` (`&self`, `Shared: Sync`, one `Worker` per thread) | derivation, program lookup (lock-free `Programs`), walk, binding output into the worker's flat-table arena |
| parallel phase, post-pass facts | `work::post_facts` | per op, from read-only batch-start state: canonical pieces of its output accesses and canonical bases (alias map read-only within a generation; two compares outside the aliased span), canonical write pieces clipped against `cpu_only`, per load the GPU-page filter and the GPU-written set of the batch start |
| serial sweep | `ResolveStage::post_fast` / `sweep_one` / `note_emit` | only what depends on earlier ops in release order: zero-work decision of indirect dispatches (GPU-written set = batch start + writes of the ops emitted so far, fed on demand), image-heap bookkeeping (`begin_draw`, ageing by `OpId::frame`, every acquisition replayed on the real `HeapState`), heap-row allocation, serial redos and live call-program links, code-hash cache, CPU-owned pages, the list of emitted writes |
| parallel output | `post::WriteIndex`, `post::gpu_dependence`, `post::emit_op` | first emitted writer per byte range (elementary segments + min segment tree), so `gpu_dependent` / `gpu_loads` of every op are decided independently; output into per-thread segments, rebased and appended in op order (calling thread below 512 emitted ops); the GPU-written set takes the union of the batch's writes |

Detail / legacy / write-log batches and `PSVI_RESOLVE_SERIAL_POST=1` use the serial post-pass
of earlier versions (`commit` / `finish`); the harness `--scale` passes compare its output and
per-op results with the restructured one's, and every thread count with 1 thread (gated test
`tests/determinism.rs`).

Order-dependent walk inputs are read in the parallel phase from read-only state (latest image-heap
answer per request, known heap-row roots, code hashes known so far) and replayed in the
post-pass; an op whose replay differs (or that needs a call-program link, or a root the frozen
state does not know) is walked again serially with the real state. Output is therefore byte
identical to a serial run (checked by the env-gated test and the harness `--scale` passes).
Memory must not change during a batch.

## Facts for consumers that run translated shaders

- **GPU dependence** (`ShaderWork::gpu_dependent`, reason name `WalkReadsGpuMemory`): the walk
  loaded bytes inside a range an earlier op of the run can write on the GPU (write sets of the
  resolved ops, command-processor writes ahead in the stream). Its descriptors, specialization
  and therefore the module are what the CPU bytes give. On the reference sets every stage whose
  module differs from the reference's is flagged (harness `--why`: the reference read values an
  earlier GPU op produced). Not a safe-lane reason (ordering is unaffected); a tier-2 GPU run
  must refuse or defer such ops until the producers completed. The flag is range-level (a
  compute binding can cover a whole heap). `ResolveStage::cpu_only` (host-provided title facts:
  the command-chunk pool, memory class A) clips shader write ranges, which takes the flagged
  share from 80-95% to 53-58% of ops on the five reference sets; without it the stage stays
  conservative. `ResolveStage::gpu_pages` narrows further to pages a GPU-side dirty record
  names (harness `--gpu-pages` uses the capture's final write-back, which misses transient GPU
  data, so it is not complete). Completeness is checked by the harness `--late-check` (gated
  test): every unflagged op is walked again over frame-end and capture-end memory; zero may
  change other than through late CPU writes.
- **Command-processor writes and CPU writes** (2026-11-29): a drive that applies CP writes to
  its memory view in stream order reports them with `cp_wrote_applied(addr, n, CpData)`: data in
  the packet (WRITE_DATA, RELEASE_MEM immediate data, DMA fill) and copies from CPU-known memory
  are known at release and leave the GPU-written set (byte ranges: the newest writer counts);
  copies from GPU-written memory stay GPU-written. `cp_wrote` (live path: bytes land at
  completion) keeps counting them GPU-written. CPU writes no longer clear GPU-written pages
  (`cpu_writes_clear_gpu`, `PSVI_RESOLVE_CPU_CLEARS=1` restores it): page-level records cleared
  bytes the CPU never wrote, and a CPU write after the release does not order the GPU's writes
  before it. psvi-gold-1b frame 0: flagged 51.5% -> 51.0%, unflagged ops that differ from the
  oracle 58 -> 0.
- **Device-address writers and the binding cap** (2026-12-01): a stage that may store through
  device addresses (page table) enters the GPU-written set by default (before, only with
  `PSVI_RESOLVE_PT_WRITES=all`, which still makes every page-table write stage a wildcard). The
  bound is what the lowering can give a rendered op (`work::pt_reach`): read-only or no
  page-table use, or module facts without address writes: its bound ranges only; no module:
  nothing (the lowering refuses it, `Refusal::NoModule`; its taint covers consumers); address
  writes or facts unknown: the wildcard, all GPU memory except the CPU-only ranges. Written
  V#s enter with their range clipped to the binding cap (`psvi_ir::resolved::buffer_cap`, the
  function the lowering binds with), stray V#s (implausible ranges) with their capped range.
  `StageCounters::gpu_dependent_ptw` counts ops only a wildcard flags (live: `gpu_dep_by` and
  `ptw_set` on the PSVI-RENDER line, the harness's "GPU-written set" line). cap-hash2 frames
  0-1: 4471 ops flagged before and after (identical per-op flags, both post-passes), no
  page-table write stage, 188 stray V#s and 53 write ranges capped.
- **Live translation** (`crate::live`): programs neither store nor recipes know are translated
  live (compute stages: guest code + the dispatch's input info) on the op's worker; known
  programs under a specialization no compiled module has get a stored module by the key formula
  or a module emitted from their recipe. Emitted modules are served by id from
  `Programs::live_module` (SPIR-V, facts, translate inputs). `PSVI_RESOLVE_LIVE_TRANSLATE=0`
  turns it off. Graphics stages without a stored program stay "no program".
- **Variant table** (`crate::variant`, `Programs::set_variants`, harness `--variant-table`; off by
  default): listed programs (`variant` / `variant-partial`) are translated with the table's
  flags (call programs: `CallProgram::new_flags`) and walked with the variant plan; their module
  ids are `module_id_variant` of the key formula; `LiveModule::{page_table_reads,
  forwarded_words}` and the module facts (`address_writes`) are the planning facts.
- **Image heap**: walks are answered by `psvi-imageheap-core`'s `Mirror` (default: placeholder
  slot address `heap::FAKE_SLOTS` for every view, so existing consumers that patch it keep
  working; `ResolveStage::set_heap` takes a mirror with a device slot store, whose slot
  addresses then land in the flattened SRT directly). Table changes reported through
  `cpu_wrote` / `cp_wrote` / `memory_replaced` are applied at the next batch.
- **Indirect dispatches with thread-dimension arguments** (production config,
  `HostConfig::cpu_reads_thread_dimension_args = false`): the program key differs from the
  reference's (the reference's command processor read the group counts on the CPU and
  translated a direct dispatch), so module ids differ from the oracle by design (harness
  `--indirect-args-gpu` shows them); an oracle-equality refusal must not apply to them.
- **Call programs** (`StageBinding::call_link != 0`): the module is linked and compiled live by
  the reference and never stored; a consumer has to translate it itself (library entry point
  for emitting a linked call program still missing).
- **Self-checks** (`SafeReason::SelfCheckFailed`, `work::check` bits): the selected module's
  stage, buffer/image counts, wave size and the mesh launch info against the op. Sampler counts
  and stage linkage from the module info are not checked (measured false alarms).
- **Zero work**: an indirect dispatch is dropped only when its argument bytes are known to be
  the GPU's (not GPU-/CP-written, and CPU-written since the last op that stores through device
  addresses); otherwise it keeps `ShaderWork::indirect` and runs through the indirect clamp.
- `DrawState::{mesh_launch, user_clip_planes}`: the launch info the mesh module was selected
  with and the clip-plane mask.

- **Memory identity** (`psvi_ir::alias`, `ResolveStage::set_aliases`): the title maps one
  physical page at several guest addresses (a static GPU-only pool of 64 KiB pages at `0xfb..`,
  ~700 MiB mapped 2-9 times, mapped before the first captured call; a few CPU+GPU ranges). With
  the host's alias map the GPU-written set and the CPU-owned pages are keyed by canonical
  address (the lowest guest address of the physical page; every other address is its own), and
  the output carries `ResolvedSegment::{alias_generation, canon, canon_bases}`: canonical pieces
  of every access in aliased memory and canonical bases of images / targets there. Guest
  addresses stay what is read and compared with the oracle; identity, dependencies, GPU-written
  sets and caches use `canonical_ranges` / `canonical_base`. The harness builds the map from the
  capture (`psvi_guestmap::alias_map`; `PSVI_NO_ALIASES=1` turns it off) and
  `PSVI_ALIAS_REPORT=<file>` lists dependencies between ops that use one memory under different
  addresses plus a liveness census per canonical granule.

`host_only` in the contract output is left `false` (the plan side decides it). The legacy
per-op interface (`resolve_op`, `output` types, legacy `host_only`) is a batch of one op on one
thread and stays until its users (psvi-chainprobe, psvi-firstpix) move to the contract.

## Harness

`src/bin/psvi-resolve.rs` + `run`: scan the capture, pace memory like the old renderer's replay,
resolve every op, compare with the oracle. Env: `PSVI_CAPTURE`, `PSVI_SHADER_STORE`, optional
`PSVI_ORACLE`, `PSVI_ORACLE_ALT`. `--timing-frame F --scale 1,2,4,6 --repeats N`: batched passes
over frame F (memory resident) with wall time, pre/post-pass shares and byte comparison against
the 1-thread output. `PSVI_PERF_CTL`/`PSVI_PERF_ACK` (fifo paths) bracket the measured passes for
`perf stat --control` (`PSVI_PERF_N` picks the thread count, `PSVI_PERF_POST=1` counts only the
post-pass). `PSVI_PROFILE_JOBS=all|heap|nonheap` replays the walks alone. Diagnostics: `PSVI_DUMP_OPS=ord,..`
(oracle record, our stages, specialization diff, loads that change by the frame end with their
newest writer, indirect-argument provenance), `PSVI_DEP_LOG=1` (which writes make ops
GPU-dependent: writer ranges, regions), `PSVI_REDUNDANCY=1` (binding tuples equal to the
previous op / unique per frame / recurring from the previous frame), `PSVI_SKIP_LOADS=1`
(measurement: walks without the load list). `--why`: every stage
that differs from the oracle is walked again over late memory (path changes followed) and
classified by cause (`why`): late memory reproduces the oracle (region of the changed bytes:
GPU-written by an earlier op, descriptor pools, chunk pool, other), GPU-written in the frame
(value never in CPU memory), after a device-address writer, unexplained. The per-frame summary
also prints module parity by stage kind, which mismatches the GPU-dependence check and the
self-checks flag, and zero-work agreement with the oracle. The gated test
(`tests/oracle_parity.rs`) holds per-capture ratchets.

The harness modules (`run`, `chain`, `census`, `oracle`, `verify`, the bin) are to move to a
tool crate once the dependents import them from there.
