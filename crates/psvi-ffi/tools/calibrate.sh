#!/bin/sh
# calibrate.sh <live recording dir>... : the live/replay calibration check (rerun it for every stage
# that goes live). For each trace a live recording wrote (it holds live.json):
#   1. the replay server (psvi-replayd + psvi-replay) replays it with the backend config the live
#      pipeline ran with: its digest must equal the live pipeline's, and it reports instructions;
#   2. psvi-ffi-replay compare: per-frame op counts, register writes and segment digests of the
#      replay IDENTICAL to the live ones; instructions per op of the runtime replay within the margin
#      of the live frames (same frames, same work).
# Exit status: 0 all good, 1 an identity check failed, 3 only an instruction margin was missed.
#
# Env: PSVI_BIN = directory with psvi-replayd, psvi-replay, psvi-ffi-replay and libpsvi_backend.so
#      (default target/release); PSVI_PORT (default 47811); CAL_REPEAT (default 3); CAL_MARGIN (10);
#      CAL_LOAD (busy threads beside the runtime replay, default 0).
set -u
BIN=${PSVI_BIN:-target/release}
PORT=${PSVI_PORT:-47811}
SOCK=tcp:127.0.0.1:$PORT
REPEAT=${CAL_REPEAT:-3}
MARGIN=${CAL_MARGIN:-10}
LOAD=${CAL_LOAD:-0}
[ $# -ge 1 ] || { echo "usage: calibrate.sh <live recording dir>..."; exit 2; }
for t in "$@"; do [ -f "$t/live.json" ] || { echo "$t: no live.json"; exit 2; }; done
"$BIN/psvi-replayd" --socket "$SOCK" --backend "$BIN/libpsvi_backend.so" >/dev/null 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
i=0
until "$BIN/psvi-replay" --socket "$SOCK" status >/dev/null 2>&1; do
  i=$((i + 1)); [ $i -gt 100 ] && { echo "replay server did not start"; exit 2; }; sleep 0.1
done
worst=0
for t in "$@"; do
  echo "=== $t"
  cfg=$(python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["backend_config"]))' "$t/live.json")
  out=$(mktemp)
  "$BIN/psvi-replay" --socket "$SOCK" --json run "$t" --repeat "$REPEAT" --config "$cfg" > "$out" || { echo "psvi-replay failed"; worst=1; continue; }
  "$BIN/psvi-ffi-replay" compare "$t" --repeat "$REPEAT" --margin "$MARGIN" --load "$LOAD" --replay-json "$out"
  rc=$?
  rm -f "$out"
  if [ $rc -eq 1 ] || { [ $rc -eq 3 ] && [ $worst -eq 0 ]; } || [ $rc -eq 2 ]; then worst=$rc; fi
done
exit $worst
