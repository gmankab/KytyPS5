# psvi-resolve: the RESOLVE stage

Per draw/dispatch: derivation of the stages from the register snapshot, program lookup, the
resource walk through the shader translator and the binding output, emitted as
`psvi_ir::resolved::ResolvedSegment` (contract C1).

## Structure (`stage`, `work`)

| Part | Where | Owns |
|---|---|---|
| serial pre-pass | `ResolveStage::items` / `add_segment` / `register_shader` | snapshot store (register files built once per snapshot, freed by the segments' `RetireWatermark`), registrations, op identity |
| parallel phase | `work::Shared::resolve` (`&self`, `Shared: Sync`, one `Worker` per thread) | derivation, program lookup (lock-free `Programs`), walk, binding output into the worker's flat-table arena |
| serial post-pass | `ResolveStage::commit` / `finish` | zero-work decision of indirect dispatches, image-heap bookkeeping (`begin_draw`, ageing by `OpId::frame`, every acquisition replayed on the real `HeapState`), heap-row allocation, code-hash cache, live call-program links, GPU-written set, copy into the output in op order |

Order-dependent walk inputs are read in the parallel phase from read-only state (latest image-heap
answer per request, known heap-row roots, code hashes known so far) and replayed in the
post-pass; an op whose replay differs (or that needs a call-program link, or a root the frozen
state does not know) is walked again serially with the real state. Output is therefore byte
identical to a serial run (checked by the env-gated test and the harness `--scale` passes).
Memory must not change during a batch.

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
post-pass). `PSVI_PROFILE_JOBS=all|heap|nonheap` replays the walks alone.

The harness modules (`run`, `chain`, `census`, `oracle`, `verify`, the bin) are to move to a
tool crate once the dependents import them from there.
