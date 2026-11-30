# Precook progress window and the settings we use

`precook-window.py` is a read-only GTK4 + libadwaita window. It follows a `kyty_precache` run live: overall percentage, the current step (small shaders, then large shaders), queued and finished modules and pipelines, throughput, in-flight compilations, RAM, and memory pauses. It closes 10 s after the tracked process exits. It is Linux only. Coworkers on Windows can read the same numbers in the logs.

## Requirements
- Python 3.10 or newer, PyGObject, GTK 4, libadwaita 1 (Debian/Ubuntu: `sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1`).
- `notify-send`, optional: it shows a desktop notification at the end.

## Launch
```
python3 precook-window.py <work dir> <pid of the precook driver> [<status file>]
python3 precook-window.py --demo <finished work dir> --speed 30
```
- `<work dir>` is the folder the precook writes into. The window reads three files there:
  - `precache-small.log` and `precache-big.log`: the stderr of `kyty_precache` for each pass. These lines come from `tools/precache/Precache.cpp` in the repo:
    - the progress line `kyty_precache: <s> s, modules en file <n> (dont calculs <n>), pipelines en file <n>, en cours <n>, scan <n>, modules faits <n>, pipelines faits <n>` ;
    - `Pipeline manifest: <done>/<total> modules, <done>/<total> pipelines` ;
    - `kyty_precache: manifest workers=<n>, large module workers=<n>`.
  - `pauses.log` (optional): lines `HH:MM:SS <event>` written by the driver script (pass start, memory cap, crash, retry).
- `<pid>`: the window closes when this process is gone.
- `<status file>` (optional): the driver writes its exit code there.
- The window never steals focus. You can open it next to a running game.

## Precook settings we use (Linux, 16 GB GPU, 60 GB RAM)
- **Same driver key as the game**: run the precook with `DISPLAY` and `XAUTHORITY` unset, as the game launcher does. On NVIDIA the pipeline cache UUID changes with `DISPLAY`, so a cache built with a different key is useless in game.
- **Two passes**:
  1. modules of at most 50,000 SPIR-V words, with dynamic concurrency;
  2. everything else, the large modules.
- **Concurrency**: `kyty_precache` admits each compilation according to free RAM, which is cgroup aware, and free CPUs. The cap is `KYTY_PRECACHE_WORKERS`, and it reserves 4 cores.
- **Memory cap**: each pass runs in `systemd-run --user --scope -p MemoryMax=<cap> -p MemorySwapMax=0`. The default is 12G. That allows only about one large compute module at a time, roughly 5 per minute, so with 60 GB of RAM we now use **28G**. Pick about half of your RAM.
- **Memory pause**: the driver suspends the precook (SIGSTOP) below 12 GiB of `MemAvailable` and resumes it above 14 GiB. It also suspends it while the game runs.
- **Crash tolerance**: each pass runs under `gdb -batch`. If the GPU driver crashes on one compute shader, that shader is dropped from the manifest and the run resumes. The Vulkan cache, the SPIR-V store and the compute binaries are all kept. There are up to 20 rounds (`PRECOOK_ROUNDS`). A shader that was recorded in game is never dropped automatically.
- **Other environment**: `KYTY_RT_STATS=0`, `KYTY_RT_EMULATION=0`. Lower priority (`nice -n 10` and `taskset` within the machine slot).
- **Clean stop**: send SIGTERM to the driver. `kyty_precache` admits nothing new, finishes what is in flight, and saves its cache. Running it again resumes where it stopped.
