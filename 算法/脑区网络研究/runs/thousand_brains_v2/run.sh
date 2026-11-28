#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/runs/thousand_brains_v2:$PWD/runs/thousand_brains_clean_v1:$PWD/runs/thousand_brains_v1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg
export V2_PY=.cache/public_bench_venv/bin/python
export V2_SRC=runs/thousand_brains_v2
export V2_RAW=.cache/thousand_brains_v2
if [[ -n ${V2_PROFILE:-} ]]; then
    V2_RAW="$V2_RAW/pilot-$V2_PROFILE"
fi
phase=${1:-pilot}
shift || true
workers=${V2_WORKERS:-4}
mkdir -p "$V2_RAW"
key=$phase
if [[ $phase == tour ]]; then key="$phase-s${1:?tour seed required}"; fi
exec 9>"$V2_RAW/$key.lock"
flock -n 9
case "$phase" in
    pilot)
        printf '%s\n' repeat lunar | xargs -n1 -P 2 bash -c '
            "$V2_PY" "$V2_SRC/v2_run.py" "$1" 0 --pilot >> "$V2_RAW/pilot-$1.log" 2>&1
        ' v2_case
        ;;
    train)
        "$V2_PY" -c 'from v2_run import require_pilots; require_pilots()'
        {
            uname -a
            nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
            sha256sum "$V2_SRC"/v2_*.py runs/{public_benchmarks_v1,thousand_brains_v1,thousand_brains_clean_v1}/benchmark_summary.json
        } > "$V2_RAW/train-provenance.log"
        {
            for task in lunar repeat cart cards; do
                for seed in 0 1 2; do printf '%s %s TBNet-v2\n' "$task" "$seed"; done
            done
            for seed in 0 1 2; do printf 'lunar %s TBNet-v2-FixedDense\n' "$seed"; done
        } | xargs -n3 -P "$workers" bash -c '
            "$V2_PY" "$V2_SRC/v2_run.py" "$@" >> "$V2_RAW/train-$1-$3-s$2.log" 2>&1
        ' v2_case
        ;;
    case) "$V2_PY" "$V2_SRC/v2_run.py" "$@" ;;
    tour) "$V2_PY" "$V2_SRC/v2_tour.py" "$@" ;;
    evaluate|verify|report|replay) "$V2_PY" "$V2_SRC/v2_$phase.py" "$@" ;;
    check) "$V2_PY" "$@" ;;
    *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac
