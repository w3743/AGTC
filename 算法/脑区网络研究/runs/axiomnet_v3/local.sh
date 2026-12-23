#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../../../.."
root="$PWD"
[[ "$root" == /mnt/c/pinoeer/AGTC-wt-n1x ]]
cache="$root/.cache/axiomnet_v3"
mkdir -p "$cache"/{triton,cuda,mpl,xdg,tmp,inductor}
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 MPLBACKEND=Agg MUJOCO_GL=disable
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
export MPLCONFIGDIR="$cache/mpl" XDG_CACHE_HOME="$cache/xdg" TMPDIR="$cache/tmp"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$root/.cache/axiomnet_v2/deps"
entry="$1"
shift
exec "$root/.cache/public_bench_venv/bin/python" -u \
    "$root/算法/脑区网络研究/runs/axiomnet_v3/$entry.py" "$@"
