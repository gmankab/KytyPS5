# PSVI

Rust workspace for a title-tailored GPU backend behind the AGC boundary of the KytyPS5 PS5
emulator. GPL-2.0-only; see NOTICE for the KytyPS5 knowledge it builds on.

Build with `cargo build --release`; test with `cargo test` (no real data needed).

## How to run

Paths below are placeholders; captures, traces and oracle dumps never live in the repository
and are only passed as arguments or environment variables.

**Build** (release; the backend is a `cdylib` the server loads and hot-reloads):

```
cargo build --release -p psvi-trace -p psvi-backend -p psvi-replayd
```

**Convert a capture** (KytyPS5 frame capture -> PSVI trace; `walked` keeps only the pages the
command walk touches, which is enough for the scan):

```
target/release/psvi-trace convert --capture <capture dir> --out <trace dir> --pages walked
target/release/psvi-trace info <trace dir>
```

**Start the server** (keeps traces mapped and the backend loaded; reloads the library when its
file changes, at every request):

```
target/release/psvi-replayd --socket tcp:127.0.0.1:<port> \
    --backend target/release/libpsvi_backend.so --trace <trace dir>
```

(`--socket unix:<short path>` works too; without `--socket` a per-user default is used.)

**Replay** (intake + scan over frames A..B, N times with a fresh backend context each time;
wall time, CPU time, instruction counts, per-frame and per-stage figures, counters, digest):

```
target/release/psvi-replay --socket tcp:127.0.0.1:<port> run <trace dir> --repeat 10
target/release/psvi-replay --socket tcp:127.0.0.1:<port> run <trace dir> --frames 0..2 --segments --json
target/release/psvi-replay ... run <trace dir> --config '{"scan":{"hash_segments":false,"self_containment":false}}'
```

Edit-to-result loop: change backend code, `cargo build --release -p psvi-backend`, run the
same `psvi-replay run` again; the server picks up the new library.

**Verify** against a KytyPS5 oracle dump (PSVIORACLE format v1): register-file hashes at every
draw / dispatch and at every boundary, first mismatch as a register diff; exit status 1 on any
difference.

```
target/release/psvi-replay --socket tcp:127.0.0.1:<port> verify <trace dir> --oracle <oracle dir>
target/release/psvi-replay ... run <trace dir> --verify-oracle <oracle dir>     # same, as a run option
PSVI_ORACLE_TRACES=<trace dir>:<oracle dir> cargo test --release -p psvi-backend --test oracle_regression
```

**Recording a capture for PSVI** (KytyPS5 environment switches; directories are placeholders):

```
KYTY_FRAME_CAPTURE=<capture dir> KYTY_FRAME_CAPTURE_AT_FLIP=<flip> KYTY_FRAME_CAPTURE_FRAMES=<n> \
KYTY_PSVI_GOLD=1 KYTY_PSVI_ORACLE=<capture dir>/oracle \
KYTY_PSVI_ORACLE_SNAPSHOTS=1 KYTY_PSVI_ORACLE_FULL=1 <emulator> ...
```

- `KYTY_PSVI_ORACLE_SNAPSHOTS=1` (per op and stage the resolved resources and the
  specialization, `oracle/snapshots/`) and `KYTY_PSVI_ORACLE_FULL=1` (the full register arrays,
  not only their hashes) are required for psvi-resolve's detailed comparison; without them the
  oracle holds hashes only.
- Do NOT record with `KYTY_MESH_INDIRECT_GPU=0`: the emulator then reads indirect mesh draw
  arguments on the CPU and draws direct, so the reference's mesh program keys differ from the
  ones PSVI computes for the captured indirect draws (static word 9 is `0xffff` instead of
  `0x3ffff`: no indirect-draw / indirect-buffer bits) and no mesh pass matches. Neither the
  capture header nor the oracle header records this switch; psvi-resolve's harness reports
  such ops as `program_key_mesh_drawn_direct` (when the reference key is in the store). Leave
  the variable unset (the default draws indirect meshes on the GPU).
- Changed translator code-generation switches (`KYTY_SHADER_LOOP_LIMIT` etc.) make the emulator
  write a variant store `<title>-<variant>.shaders` next to the plain `<title>.shaders`; PSVI
  reads the plain store unless `PSVI_SHADER_STORE` names the variant file itself.

**Golden data and verification** (a capture with `gpu-state/`, `golden/` and `oracle/`
converts into a trace with filled `gpu-state` / `golden` sections; see `psvi_trace::gold`):

```
target/release/psvi-trace convert --capture <golden capture dir> --out <trace dir> --pages walked
target/release/psvi-trace gold <trace dir> [--passes] [--images] [--lookup <guest addr> --width N ...]
target/release/psvi verify registers <trace dir> --oracle <oracle dir>
target/release/psvi verify gold-stats <trace dir> --oracle <oracle dir> --out <table.tsv> [--top 15]
target/release/psvi verify golden <trace dir> --pass K [--target I] --png <out.png> [--step 4]
target/release/psvi verify pass <trace dir> --rendered <dir of pass-NNNNN.json/.bin> [--png-dir <dir>]
target/release/psvi verify frame <trace dir> [--rendered <dir>] [--oracle <dir>] [--json <out>] \
    [--ratchet <expectations.json> [--update | --tighten]]
target/release/psvi-replay ... verify <trace dir> --oracle <oracle dir> --load 1   # SMT-sibling load, cycles per op
```

Env-gated tests: `PSVI_GOLD_CAPTURE`, `PSVI_GOLD_DUMP` (the reference reader script),
`PSVI_GOLD_TRACE`, `PSVI_GOLD_ORACLE`, `PSVI_ORACLE_DIR`.

**A/B** two backend builds on one trace (ABBA order, medians, ratio with confidence interval,
and whether their deterministic outputs are identical). Keep a copy of build A before
rebuilding B:

```
cp target/release/libpsvi_backend.so <copy of build A>.so
# edit, cargo build --release -p psvi-backend
target/release/psvi-replay --socket tcp:127.0.0.1:<port> ab <trace dir> \
    --a <copy of build A>.so --b target/release/libpsvi_backend.so --rounds 10
```

**Checks**: `cargo run -p psvi-xtask -- check-deps` (dependency direction against the layer
table of ARCHITECTURE §4.4, which lives in `crates/psvi-xtask/src/layers.rs`). GPU tests run
on lavapipe only: `VK_DRIVER_FILES=<lavapipe ICD json> cargo test -p psvi-vk`.

## crates/psvi-capture

Reader for KytyPS5 frame captures (`KYTY_FRAME_CAPTURE=<dir>`: `header.json`, `ranges.bin`,
`snapshot.bin`, `calls.bin`).

- `Capture::open(dir)` memory-maps the files and loads an index of snapshot chunks, call records
  and every memory-delta page from `target/psvi-cache/` (or `$PSVI_CACHE_DIR`), keyed by the
  capture path and the files' sizes and mtimes; the first open builds and stores it.
- `capture.memory_at(call)` is a `GuestMemory` view (snapshot + deltas up to that call); snapshot
  chunks and delta blobs are decompressed lazily into bounded LRU caches. Writes through one
  mapping of direct memory are visible through its aliases. `Capture` is `Sync`.
- `capture.calls()` yields typed records (`Call::Submit`, `ReleaseRewind`, `Memory`, ...);
  `capture.frames()` gives frame boundaries (suspend points, or flips).
- `synth::SynthCapture` writes small captures in the same format for tests.

Tests against real captures run only when `PSVI_CAPTURE=<dir>[:<dir>...]` is set:
`PSVI_CAPTURE=/path/to/capture cargo test -p psvi-capture --release`.

## crates/psvi-pm4

PM4 as KytyPS5 executes it: `decode` (zero-copy, no allocation, never reads past the slice) for
every type-3 packet KytyPS5 handles plus AGC's driver encodings (user-data markers, flip and
wait-flip-done blocks, queue resets, context-state NOPs); `Walker` follows INDIRECT_BUFFER
chains/calls, branches, COND_EXEC and REWIND through any `CommandMemory`, with budgets on
packets, dwords, buffers and call depth; `RegisterShadow` keeps the context / SH / user-config
files with written and dirty bitmaps, snapshots, diffs and a stable hash; `encode` writes packets
back (tests).

## crates/psvi-cli (`psvi`)

```
psvi capture info  <dir>                       # sizes, ranges, calls, frames, open time
psvi capture stats <dir>                       # per-frame PM4 statistics of the walked chain
psvi capture dump  <dir> --frame N --limit K   # decoded packets of one frame
```

`stats` and `dump` replay the submitted PM4 in call order: each Submit walks its command buffer,
each ReleaseRewind resumes at the released REWIND, both with guest memory as of that call and one
register shadow per queue. Timings and peak RSS go to stderr. `--rebuild-index`, `--no-cache`
and `--cache-dir` control the index cache; `$PSVI_CAPTURE` can replace `<dir>`.
