#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=runs/omnitopo_v1
raw=.cache/omnitopo_v1
py=.cache/public_bench_venv/bin/python
export PYTHONPATH="$PWD:$PWD/$src:$PWD/runs/thousand_brains_v2:$PWD/runs/thousand_brains_clean_v1:$PWD/runs/thousand_brains_v1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/$raw/matplotlib" TRITON_CACHE_DIR="$PWD/$raw/triton"
mkdir -p "$raw"
case "${1:-pilot}" in
    pilot)
        exec 9>"$raw/pilot.lock"
        flock -n 9
        printf '%s\n' lunar repeat cart | xargs -n1 -P 3 bash -c '
            "$1" "$2/omni_run.py" pilot "$4" >> "$3/pilot-$4.log" 2>&1
        ' pilot "$py" "$src" "$raw"
        ;;
    nominal)
        exec 9>"$raw/nominal.lock"
        flock -n 9
        "$py" "$src/omni_run.py" gate
        {
            for seed in 0 1 2; do
                for family in MambaSSM OmniTopo CausalTransformer GRU; do
                    printf 'lunar %s 10 %s\n' "$family" "$seed"
                done
                printf 'lunar OmniTopo 1 %s\n' "$seed"
            done
            for seed in 0 1 2; do
                printf 'repeat OmniTopo 1 %s\ncart OmniTopo 1 %s\ncards OmniTopo 1 %s\n' "$seed" "$seed" "$seed"
                for family in MambaSSM OmniTopo CausalTransformer GRU; do
                    printf 'cards %s 10 %s\n' "$family" "$seed"
                done
            done
        } | xargs -n4 -P "${OMNI_WORKERS:-6}" bash -c '
            test ! -f "$3/$4-$5-$6x-s$7/checkpoint.pt" || exit 0
            if [[ $5 == MambaSSM && $6 == 10 ]]; then
                "$1" "$2/omni_mamba_cuda.py" nominal train "$4" "$5" "$6" "$7" >> "$3/nominal-$4-$5-$6x-s$7.log" 2>&1
            else
                "$1" "$2/omni_run.py" train "$4" "$5" "$6" "$7" >> "$3/nominal-$4-$5-$6x-s$7.log" 2>&1
            fi
        ' nominal "$py" "$src" "$raw"
        ;;
    tours|tours-ready)
        phase=$1
        exec 9>"$raw/tours.lock"
        flock -n 9
        "$py" "$src/omni_run.py" gate
        {
            for seed in 0 1 2; do
                printf 'OmniTopo 1 %s standard\n' "$seed"
                for family in OmniTopo CausalTransformer MambaSSM GRU; do
                    printf '%s 1 %s composition\n' "$family" "$seed"
                    printf '%s 10 %s standard\n' "$family" "$seed"
                done
            done
        } | xargs -n4 -P "${OMNI_TOUR_WORKERS:-3}" bash -c '
            folder="$2/lunar-$4-$5x-s$6"
            test ! -f "$folder/$7/tour.json" || exit 0
            if [[ $3 == tours-ready && ($5 == 10 || $4 == OmniTopo) ]]; then
                test -f "$folder/checkpoint.pt" || exit 0
            fi
            mkdir -p "$folder/$7"
            exec 8>"$folder/$7/worker.lock"
            flock -n 8 || exit 0
            bash "$1/run.sh" tour "$4" "$5" "$6" "$7" >> "$2/tour-$4-$5x-s$6-$7.log" 2>&1
        ' tours "$src" "$raw" "$phase"
        ;;
    check) shift; "$py" "$@" ;;
    tour)
        shift
        if [[ $1 == MambaSSM && $2 == 10 ]]; then
            "$py" "$src/omni_mamba_cuda.py" tour "$@"
        else
            "$py" "$src/omni_tour.py" "$@"
        fi
        ;;
    score) shift; "$py" "$src/omni_scores.py" "$@" ;;
    verify) "$py" "$src/omni_verify.py" ;;
    replay) "$py" "$src/omni_replay.py" ;;
    report) "$py" "$src/omni_report.py" ;;
    *) phase=$1; shift; "$py" "$src/omni_run.py" "$phase" "$@" ;;
esac
