# Precook progress window

`precook-window.py` is a read-only GTK4 + libadwaita window. It follows a `kyty --precompile-shaders` run live: overall percentage, finished/total modules and pipelines, throughput, ETA, RAM and CPU use. It closes 10 s after the tracked process exits. It is Linux only. It compiles nothing itself and never writes to the run's folder: closing the window does not stop the precompilation.

## Requirements
- Python 3.10 or newer, PyGObject, GTK 4, libadwaita 1 (Debian/Ubuntu: `sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1`).
- `notify-send`, optional: it shows a desktop notification at the end.

## Launch
```
kyty --precompile-shaders --game <app0> > precompile.log 2>&1 &
python3 precook-window.py <log folder> <pid of kyty> [<status file>]
python3 precook-window.py --demo <log folder> --speed 30
```
- `<log folder>` is the folder containing the `precompile.log` of the run. The window parses the lines `PipelineCache::Precompile` prints (`src/graphics/host_gpu/renderer/pipeline/pipelineSerialization.cpp`):
  - the start line `Shader precompile: <n> modules to translate, <n> modules in the store, <n> pipelines known, <n> threads`;
  - the progress line every 5 s, `Shader precompile: <s> s: modules <done>/<total>, pipelines <done>/<total>`;
  - `Vulkan pipeline cache: saved <n> MB` once per interval and at the end;
  - `Shader precompile: translation failed: ...` and the final `done in <s> s ...` summary, whose graphics/compute pipeline split the window reports.
  - `pauses.log` (optional): lines `HH:MM:SS <event>` in the same folder are reported as memory pauses, for drivers that suspend the run.
- `<pid>`: the window closes when this process is gone. It also scans `/proc` for the `kyty --precompile-shaders` process to show its RSS, CPU and busy pipeline threads.
- `<status file>` (optional): a file holding the run's exit code decides between a success and a failure banner; without it the window goes by the log and the process.
- The window never steals focus. You can open it next to a running game.

## Demo mode
`--demo <folder>` replays a finished `precompile.log` at `--speed` times real time (default 30), `--demo-pause` simulates a memory pause in the middle, `--screenshot out.png` saves a capture (with `--screenshot-after <s>` and `--screenshot-exit`).

## Notes
- A clean stop is SIGTERM or SIGINT: `kyty --precompile-shaders` saves what is done, and the window shows the interrupted state instead of a success.
- What the upstream output does not carry, the window cannot show: there is no per-stage (compute/graphics) split or in-flight count during the run — only the final summary breaks pipelines down into graphics and compute.
- The Vulkan pipeline cache key depends on the driver environment: precompile with the same `DISPLAY`/`XAUTHORITY` setup as the game launcher, or the cache built will not be the one the game reads.
