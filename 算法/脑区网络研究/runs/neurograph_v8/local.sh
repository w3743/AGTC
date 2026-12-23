#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../../.." && pwd)"
cache="$root/.cache/neurograph_v8"
mkdir -p "$cache"/{triton,cuda,mpl,xdg,tmp,inductor}
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 MPLBACKEND=Agg
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export MUJOCO_GL=disable OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0
export NVIDIA_TF32_OVERRIDE=0
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
export MPLCONFIGDIR="$cache/mpl" XDG_CACHE_HOME="$cache/xdg" TMPDIR="$cache/tmp"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$root/.cache/axiomnet_v2/deps"
cd -- "$here/../.."
python="$root/.cache/public_bench_venv/bin/python"
case "${1:-}" in
    pipeline)
        shift
        exec 9>"$cache/pipeline.lock"
        flock -n 9
        flock "$cache/verify.lock" "$python" -u -m runs.neurograph_v8.verify_runtime --legacy
        "$python" -u -m runs.neurograph_v8.run_full "$@"
        "$python" -u -m runs.neurograph_v8.run_native
        flock "$cache/verify.lock" "$python" -u -m runs.neurograph_v8.verify_runtime --legacy
        exec "$python" -W error ortho_bench/build_leaderboard.py
        ;;
    native) shift; exec "$python" -u -m runs.neurograph_v8.run_native "$@" ;;
    verify) shift; exec flock "$cache/verify.lock" "$python" -u -m runs.neurograph_v8.verify_runtime "$@" ;;
    report) shift; exec "$python" -W error ortho_bench/build_leaderboard.py "$@" ;;
    *) exec "$python" -u -m runs.neurograph_v8.run_full "$@" ;;
esac
