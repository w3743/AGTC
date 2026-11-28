#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=runs/thousand_brains_v2_5
raw=.cache/thousand_brains_v2_5
mkdir -p "$raw"
exec 9>"$raw/formal.lock"
flock -n 9
for path in lunar-TBNet-v2.5-s0 repeat-TBNet-v2.5-s0 lunar-TBNet-v2.5-FixedDense-s0; do
    test -s "$raw/$path/pilot.json"
done
{
    uname -a
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
    sha256sum runs/{public_benchmarks_v1,thousand_brains_v1,thousand_brains_clean_v1,thousand_brains_v2}/benchmark_summary.json
    .cache/public_bench_venv/bin/python -c 'from importlib.metadata import distributions; print("\n".join(sorted(d.metadata["Name"] + "==" + d.version for d in distributions())))'
} > "$raw/train-provenance.log"
{
    for seed in 0 1 2; do printf 'lunar %s TBNet-v2.5\n' "$seed"; done
    for seed in 1 2; do printf 'lunar %s TBNet-v2.5-FixedDense\n' "$seed"; done
    for task in cards cart repeat; do
        for seed in 0 1 2; do
            if [[ $task != repeat || $seed != 0 ]]; then
                printf '%s %s TBNet-v2.5\n' "$task" "$seed"
            fi
        done
    done
} | xargs -n3 -P "${V25_WORKERS:-6}" bash -c '
    set -e
    src=runs/thousand_brains_v2_5
    raw=.cache/thousand_brains_v2_5
    bash "$src/run.sh" case "$@" >> "$raw/train-$1-$3-s$2.log" 2>&1
    if [[ $1 == lunar && $3 == TBNet-v2.5 ]]; then
        bash "$src/run.sh" tour "$2" >> "$raw/tour-s$2.log" 2>&1
    fi
' v25_case
