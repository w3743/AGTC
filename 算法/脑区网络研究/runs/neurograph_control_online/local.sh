#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$here/../../../.."
root="$PWD"
cache="$root/.cache/neurograph_control_online"
entry="${1:-motor_core}"
if (( $# )); then shift; fi
case "$entry" in
    motor_core|run_control_tour|ngv4_rk3588_verify|report_control_online) ;;
    *) printf 'Unknown entry: %s\n' "$entry" >&2; exit 2 ;;
esac
mkdir -p "$cache"/{triton,cuda,mpl,xdg,tmp,inductor}
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 MPLBACKEND=Agg
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
export MPLCONFIGDIR="$cache/mpl" XDG_CACHE_HOME="$cache/xdg" TMPDIR="$cache/tmp"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$root/.cache/axiomnet_v2/deps"
exec "$root/.cache/public_bench_venv/bin/python" -u "$here/$entry.py" "$@"
