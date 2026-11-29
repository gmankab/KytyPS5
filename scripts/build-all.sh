#!/usr/bin/env bash
# Builds the emulator (submodule `kyty`, or another checkout via KYTY_SRC) and the PSVI backend
# library against it, then prints the environment for a run.
#
#   scripts/build-all.sh                # emulator from the submodule + PSVI
#   KYTY_SRC=/path/to/checkout scripts/build-all.sh   # another emulator checkout (e.g. an integration branch)
#   scripts/build-all.sh --update       # move the submodule to the tip of its branch first
#   scripts/build-all.sh --print        # only print what would be done
#
# Variables: KYTY_SRC (emulator source, default: <repo>/kyty), BUILD_DIR (default: <repo>/target/kyty-build),
# JOBS (default 6), PROFILE (cargo profile, default release), LTO=1 (emulator with ThinLTO).
#
# The emulator's translator library (`kyty_shader_bundle`) and the PSVI hook exist only on emulator
# branches that carry them. On a checkout without them the emulator is still built, and PSVI is built
# without the translator (its crates then report the missing library at run time).
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
src=${KYTY_SRC:-$repo/kyty}
build=${BUILD_DIR:-$repo/target/kyty-build}
jobs=${JOBS:-6}
profile=${PROFILE:-release}
print=0 update=0
for a in "$@"; do
  case $a in
    --print) print=1 ;;
    --update) update=1 ;;
    *) echo "unknown argument: $a" >&2; exit 2 ;;
  esac
done

run() { echo "+ $*"; [ $print = 1 ] || "$@"; }

if [ "$src" = "$repo/kyty" ]; then
  [ $update = 1 ] && run git -C "$repo" submodule update --init --remote kyty
  [ -e "$src/CMakeLists.txt" ] || run git -C "$repo" submodule update --init kyty
  # The emulator's own third-party submodules.
  run git -C "$src" submodule update --init --recursive
fi
[ -e "$src/CMakeLists.txt" ] || [ $print = 1 ] || { echo "no emulator source at $src" >&2; exit 1; }

launch=()
command -v ccache >/dev/null && launch=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
linker=()
command -v mold >/dev/null && linker=(-DCMAKE_LINKER_TYPE=MOLD)
lto=OFF; [ "${LTO:-0}" = 1 ] && lto=ON

if [ ! -f "$build/build.ninja" ]; then
  run cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DKYTY_ENABLE_LTO=$lto "${launch[@]}" "${linker[@]}"
fi

run nice -n 19 ninja -C "$build" -j"$jobs" kyty_emulator

# The translator library goes into the backend's shared library, so it is built position-independent
# in its own build directory (same sources; the emulator binary itself is not affected).
libbuild=$build-pic
have_lib=0
# The list is captured first: with pipefail, `grep -q` closing the pipe early would fail the test.
if [ $print = 0 ]; then
  all_targets=$(ninja -C "$build" -t targets all 2>/dev/null || true)
  grep -q '^kyty_shader_bundle:' <<<"$all_targets" && have_lib=1
fi
cargo_env=()
if [ $have_lib = 1 ]; then
  if [ ! -f "$libbuild/build.ninja" ]; then
    run cmake -S "$src" -B "$libbuild" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DKYTY_ENABLE_LTO=OFF "${launch[@]}" "${linker[@]}"
  fi
  run nice -n 19 ninja -C "$libbuild" -j"$jobs" kyty_shader_bundle
  inc=$src/src/graphics/shader_capi
  cargo_env=(KYTY_SHADER_LIB_DIR="$libbuild" KYTY_SHADER_INCLUDE_DIR="$inc")
else
  echo "note: this emulator checkout has no translator library target; PSVI is built without it"
fi
flag=(); [ "$profile" = release ] && flag=(--release) || flag=(--profile "$profile")
run env "${cargo_env[@]}" nice -n 19 cargo build --manifest-path "$repo/Cargo.toml" "${flag[@]}" -j"$jobs" -p psvi-ffi

out=${CARGO_TARGET_DIR:-$repo/target}/$profile
cat <<EOF

built:
  emulator   $build/kyty_emulator
  backend    $out/libpsvi_ffi.so
to run the emulator with the backend attached (answers sync only; add PSVI_RENDER=1 for rendering once available):
  KYTY_PSVI=$out/libpsvi_ffi.so KYTY_PSVI_MODE=drive $build/kyty_emulator <arguments>
EOF
