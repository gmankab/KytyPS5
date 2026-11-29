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

## Facts for consumers that run translated shaders

- **GPU dependence** (`ShaderWork::gpu_dependent`, reason name `WalkReadsGpuMemory`): the walk
  loaded bytes inside a range an earlier op of the run can write on the GPU (write sets of the
  resolved ops, command-processor writes ahead in the stream). Its descriptors, specialization
  and therefore the module are what the CPU bytes give. On the reference sets every stage whose
  module differs from the reference's is flagged (harness `--why`: the reference read values an
  earlier GPU op produced). Not a safe-lane reason (ordering is unaffected); a tier-2 GPU run
  must refuse or defer such ops until the producers completed. The flag is range-level (a
  compute binding can cover a whole heap): `ResolveStage::gpu_pages` narrows it to pages a
  GPU-side dirty record names (harness `--gpu-pages` uses the capture's final write-back, which
  misses transient GPU data, so it is not complete).
- **Self-checks** (`SafeReason::SelfCheckFailed`, `work::check` bits): the selected module's
  stage, buffer/image counts, wave size and the mesh launch info against the op. Sampler counts
  and stage linkage from the module info are not checked (measured false alarms).
- **Zero work**: an indirect dispatch is dropped only when its argument bytes are known to be
  the GPU's (not GPU-/CP-written, and CPU-written since the last op that stores through device
  addresses); otherwise it keeps `ShaderWork::indirect` and runs through the indirect clamp.
- `DrawState::{mesh_launch, user_clip_planes}`: the launch info the mesh module was selected
  with and the clip-plane mask.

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
post-pass). `PSVI_PROFILE_JOBS=all|heap|nonheap` replays the walks alone. `--why`: every stage
that differs from the oracle is walked again over late memory (path changes followed) and
classified by cause (`why`): late memory reproduces the oracle (region of the changed bytes:
GPU-written by an earlier op, descriptor pools, chunk pool, other), GPU-written in the frame
(value never in CPU memory), after a device-address writer, unexplained. The per-frame summary
also prints module parity by stage kind, which mismatches the GPU-dependence check and the
self-checks flag, and zero-work agreement with the oracle. The gated test
(`tests/oracle_parity.rs`) holds per-capture ratchets.

The harness modules (`run`, `chain`, `census`, `oracle`, `verify`, the bin) are to move to a
tool crate once the dependents import them from there.
