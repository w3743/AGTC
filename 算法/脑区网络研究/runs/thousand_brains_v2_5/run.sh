#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/runs/thousand_brains_v2_5:$PWD/runs/thousand_brains_v2:$PWD/runs/thousand_brains_clean_v1:$PWD/runs/thousand_brains_v1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg
export V25_PY=.cache/public_bench_venv/bin/python
export V25_SRC=runs/thousand_brains_v2_5
export V25_RAW=.cache/thousand_brains_v2_5
mkdir -p "$V25_RAW"
phase=${1:?provide a phase}
shift
case "$phase" in
    case) "$V25_PY" "$V25_SRC/v25_run.py" "$@" ;;
    tour|evaluate|verify|report|replay) "$V25_PY" "$V25_SRC/v25_$phase.py" "$@" ;;
    check) "$V25_PY" "$@" ;;
    *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac
