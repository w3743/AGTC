#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=runs/thousand_brains_v2_5
raw=.cache/thousand_brains_v2_5
mkdir -p "$raw"
exec 9>"$raw/pilot.lock"
flock -n 9
bash "$src/run.sh" case lunar 0 --pilot > "$raw/pilot-lunar.log" 2>&1 &
lunar=$!
bash "$src/run.sh" case repeat 0 --pilot > "$raw/pilot-repeat.log" 2>&1 &
repeat=$!
bash "$src/run.sh" case lunar 0 TBNet-v2.5-FixedDense --pilot > "$raw/pilot-dense.log" 2>&1 &
dense=$!
status=0
for pid in "$lunar" "$repeat" "$dense"; do
    wait "$pid" || status=1
done
exit "$status"
