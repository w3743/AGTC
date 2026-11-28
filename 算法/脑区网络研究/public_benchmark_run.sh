#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
python_bin=${PUBLIC_BENCH_PYTHON:-.cache/public_bench_venv/bin/python}
workers=${PUBLIC_BENCH_WORKERS:-4}
phase=${1:-train}
logdir=.cache/public_logs
mkdir -p "$logdir"
if [[ "$phase" != "train" && "$phase" != "tour" && "$phase" != "extend-cards" ]]; then
    printf 'Usage: %s [train|tour|extend-cards]\n' "$0" >&2
    exit 2
fi
exec 9>"$logdir/runs.lock"
flock 9
provenance="$logdir/provenance-$phase.log"
if [[ -e "$provenance" ]]; then
    provenance="$logdir/provenance-$phase-retry-$(date +%s).log"
fi
{
    git rev-parse HEAD
    timeout 15 git.exe --no-optional-locks status --short --branch ||
        printf 'Worktree status unavailable before launch\n'
    printf 'phase=%s workers=%s\n' "$phase" "$workers"
    uname -a
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
} > "$provenance"
export python_bin logdir phase
tasks=(lunar repeat cards cart)
if [[ "$phase" == "tour" ]]; then tasks=(lunar); fi
if [[ "$phase" == "extend-cards" ]]; then tasks=(cards); fi
for task in "${tasks[@]}"; do
    for seed in 0 1 2; do
        for family in FreeTopo MambaSSM CausalTransformer GRU; do
            printf '%s %s %s\n' "$task" "$family" "$seed"
        done
    done
done | xargs -n3 -P "$workers" bash -c '
    if [[ "$phase" == "train" ]]; then
        "$python_bin" public_benchmark.py train --task "$1" --family "$2" --seed "$3"
    elif [[ "$phase" == "tour" ]]; then
        "$python_bin" public_benchmark_tour.py "$2" "$3"
    else
        "$python_bin" public_benchmark.py extend-cards --family "$2" --seed "$3"
    fi > "$logdir/$phase-$1-$2-s$3.log" 2>&1
' run_case
