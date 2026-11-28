#!/usr/bin/env bash
# Run from WSL. Training and simulator data stay in the worktree cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/runs/thousand_brains_v1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg
export TB_PYTHON=.cache/public_bench_venv/bin/python
export TB_RUN=runs/thousand_brains_v1/tbnet_run.py
export TB_LOG=.cache/thousand_brains_v1
workers=${TB_WORKERS:-6}
mkdir -p "$TB_LOG"
exec 9>"$TB_LOG/queue.lock"
flock -n 9
{
    git rev-parse HEAD
    uname -a
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    sha256sum "$TB_RUN" runs/thousand_brains_v1/tbnet_model.py runs/public_benchmarks_v1/benchmark_summary.json
} > "$TB_LOG/provenance.log"
{
    for seed in 0 1 2; do
        printf 'lunar %s TBNet\ncards %s TBNet\n' "$seed" "$seed"
    done
    for seed in 0 1 2; do
        printf 'cart %s TBNet\nrepeat %s TBNet\n' "$seed" "$seed"
    done
    for seed in 0 1 2; do
        printf 'lunar %s RandomWire\nrepeat %s NoEdgeMem\n' "$seed" "$seed"
    done
} | xargs -n3 -P "$workers" bash -c '
    set -e
    "$TB_PYTHON" "$TB_RUN" train "$1" "$2" "$3" > "$TB_LOG/train-$1-$3-s$2.log" 2>&1
    if [[ "$1" == lunar && "$3" == TBNet ]]; then
        "$TB_PYTHON" "$TB_RUN" tour lunar "$2" > "$TB_LOG/tour-lunar-TBNet-s$2.log" 2>&1
    fi
' run_case
