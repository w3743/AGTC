#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../../.." && pwd)"
native="${NEUROFIELD_V7_NATIVE_CACHE:-$HOME/.cache/agtc-neurofield-v7}"
python="${NEUROFIELD_V7_PYTHON:-/root/.cache/agtc-neurofield-v2/venv/bin/python}"
mkdir -p "$native"/{triton,cuda,mpl,inductor}
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 MPLBACKEND=Agg
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" NVIDIA_TF32_OVERRIDE=0
export TRITON_CACHE_DIR="$native/triton" CUDA_CACHE_PATH="$native/cuda"
export MPLCONFIGDIR="$native/mpl" TORCHINDUCTOR_CACHE_DIR="$native/inductor"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$root/.cache/axiomnet_v2/deps${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$here/../.."
module="${1:?usage: local.sh <module_name> [args...]}"
shift
exec "$python" -u -m "runs.neurofield_v7.$module" "$@"
