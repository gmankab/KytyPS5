# PSVI

Rust workspace for a title-tailored GPU backend behind the AGC boundary of the KytyPS5 PS5
emulator. GPL-2.0-only; see NOTICE for the KytyPS5 knowledge it builds on.

Build with `cargo build --release`; test with `cargo test` (no real data needed).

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
