# psvi-gpustat

Static, compile-only study of the translated shaders (ARCHITECTURE.md §11, milestone G1 preparation).
Nothing here executes a shader: SPIR-V is counted, rewritten and compiled; the driver's statistics are
read through `VK_KHR_pipeline_executable_properties`.

## Pieces

| Piece | What it does |
|---|---|
| `tools/gpustat_dump.c` | Read-only extraction through the translator's C library: `index` (module table, recipes table, guest code per program), `stream` (all SPIR-V as a binary stream on stdout), `dump` (SPIR-V + descriptor facts of selected program hashes). Built by hand, see below. |
| `tools/gputime_weights.py` | Per-program GPU ms/frame from the emulator's `KYTY_GPU_TIMING` report lines (`out.txt` of a run). Program names go only to a separate local file. |
| `psvi-gpustat scan` | Per-module construct counts for every module of the stream (`analyze.rs`) plus guest instruction counts (`guest.rs`). |
| `psvi-gpustat summary` | Markdown/CSV tables: all modules by stage, programs ordered by measured time. |
| `psvi-gpustat variants` | Rewrite variants (`rewrite.rs`) and `spirv-opt` versions of selected modules, validated with `spirv-val`. |
| `psvi-gpustat compile` | Compile-only pipelines (compute; pixel with a generated matching vertex stage) and driver statistics, optional ISA dumps. |

Rewrite variants (compile-only A/B; not semantically equivalent except `ro`):
`ptr` page-table helper returns its argument; `null` page-table null guards always taken; `bounds`
descriptor-buffer bounds guards always taken; `denorm` emulated flush-to-zero compares false; `ro`
NonWritable on storage buffers the module never writes, and a NonWritable alias binding for the
never-written constant-index elements of descriptor-array bindings.

## Safety of `compile`

Lavapipe by default. A real GPU only with `--real` and `PSVI_ALLOW_REAL_GPU=1`. The probe creates a
device, shader modules, layouts and pipelines and nothing else: no queue is fetched, no command pool
or buffer exists, nothing is submitted (unit test `no_command_or_submit_calls` greps the module).
Run one process at a time and check `journalctl -k` for ring timeouts after the first batch.
Set `MESA_SHADER_CACHE_DISABLE=true` so statistics come from a fresh compile.

## Build and run

All paths come from the environment; nothing is hard-coded.

```
# translator library (see the translator worker's notes): $KYTY_SHADER_INC, $KYTY_SHADER_LIB
cc -O2 -std=c11 -I "$KYTY_SHADER_INC" tools/gpustat_dump.c "$KYTY_SHADER_LIB/libkyty_shader_bundle.a" \
   -lstdc++ -lm -ldl -lpthread -o "$GPUSTAT_OUT/bin/gpustat_dump"
cargo build --release -p psvi-gpustat

S="$SHADER_STORE_DIR"   # the stamp's _PipelineCache directory
cd "$GPUSTAT_OUT"
bin/gpustat_dump index "$S"/<title>.shaders "$S"/<title>.recipes .
bin/gpustat_dump stream "$S"/<title>.shaders | psvi-gpustat scan code all_modules.csv
python3 -I tools/gputime_weights.py weights.csv "$RUN1"/out.txt "$RUN2"/out.txt --names "$NAMES_TSV" --names-out names.tsv
psvi-gpustat summary all_modules.csv weights.csv report names.tsv
awk -F, 'NR>1 && NR<=41 {print $1}' weights.csv | xargs bin/gpustat_dump dump "$S"/<title>.shaders .
psvi-gpustat variants var var/variants.csv spv/<one module per program>.spv
PSVI_ALLOW_REAL_GPU=1 MESA_SHADER_CACHE_DISABLE=true psvi-gpustat compile drv/radv.csv --real var/*.spv
```

`summary_named.md` / `names.tsv` contain title-identifying program names: keep them out of git.

## Limits

Counts are static: no execution frequency, no memory-bandwidth or cache effects, no occupancy at run
time. Guest VGPR counts are a rough operand-field estimate. The ACO "Latency" / "Inverse Throughput"
statistics are the compiler's own per-wave static estimates, not measurements.
