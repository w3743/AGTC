#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../../.." && pwd)"
cache="$root/.cache/neurofield_v1"
mkdir -p "$cache"/{triton,cuda,mpl,inductor}
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 MPLBACKEND=Agg
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
export MPLCONFIGDIR="$cache/mpl" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH="$root/.cache/axiomnet_v2/deps"
cd -- "$here/../.."
python="$root/.cache/public_bench_venv/bin/python"
if [[ "${1:-}" == report ]]; then
    shift
    exec "$python" -W error -m runs.neurofield_v1.plot_report "$@"
fi
exec "$python" -u -m runs.neurofield_v1.run_suite "$@"
