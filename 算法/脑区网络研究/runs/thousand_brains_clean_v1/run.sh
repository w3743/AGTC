#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/runs/thousand_brains_clean_v1:$PWD/runs/thousand_brains_v1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg
export CLEAN_PY=.cache/public_bench_venv/bin/python
export CLEAN_SRC=runs/thousand_brains_clean_v1
export CLEAN_RAW=.cache/thousand_brains_clean_v1
phase=${1:-train}
workers=${CLEAN_WORKERS:-6}
mkdir -p "$CLEAN_RAW"
exec 9>"$CLEAN_RAW/$phase.lock"
flock -n 9
case "$phase" in
    train)
        {
            uname -a
            /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
            sha256sum "$CLEAN_SRC/clean_run.py" "$CLEAN_SRC/clean_model.py" \
                runs/public_benchmarks_v1/benchmark_summary.json runs/thousand_brains_v1/benchmark_summary.json
        } > "$CLEAN_RAW/provenance-$(date +%s).log"
        {
            for seed in 0 1 2; do printf 'lunar %s TBNet-Clean\n' "$seed"; done
            for seed in 0 1 2; do printf 'cards %s TBNet-Clean\n' "$seed"; done
            for seed in 0 1 2; do printf 'lunar %s TBNet-Clean-Fixed12\n' "$seed"; done
            for task in repeat cart; do
                for seed in 0 1 2; do printf '%s %s TBNet-Clean\n' "$task" "$seed"; done
            done
        } | xargs -n3 -P "$workers" bash -c '
            "$CLEAN_PY" "$CLEAN_SRC/clean_run.py" "$@" >> "$CLEAN_RAW/train-$1-$3-s$2.log" 2>&1
        ' clean_case
        ;;
    tour)
        printf '%s\n' 0 1 2 | xargs -n1 -P "$workers" bash -c '
            "$CLEAN_PY" "$CLEAN_SRC/clean_tour.py" "$1" >> "$CLEAN_RAW/tour-s$1.log" 2>&1
        ' clean_tour
        ;;
    evaluate|verify|report|replay)
        "$CLEAN_PY" "$CLEAN_SRC/clean_$phase.py"
        ;;
    *) printf 'Usage: %s [train|tour|evaluate|verify|report|replay]\n' "$0" >&2; exit 2 ;;
esac
