#!/usr/bin/env bash
# Run from the research directory. One lane per invocation, with logs/checkpoints
# beneath the research cache. Existing completed seeds are skipped.
set -euo pipefail
dir=runs/axiomnet_v1
python=${PYTHON_BIN:-.cache/public_bench_venv/bin/python}
cache=${AXIOM_CACHE:-.cache/axiomnet_v1}
mkdir -p "$cache/logs"
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/.cache/triton/axiomnet_v1}"
read -r -a families <<< "${AXIOM_FAMILIES:-AxiomNet MambaSSM CausalTransformer GRU}"
failed=0
lane=${1:?choose mqar128, mqar256, psmnist, bipedal, lunar, repeat, historical or vision}
shift

sample() {
    local key=$1 module=$2
    shift 2
    if [[ -s "$cache/$key/summary.json" ]]; then
        return 0
    fi
    local available
    while :; do
        available=$(awk '$1 == "MemAvailable:" { print $2 }' /proc/meminfo)
        if (( available >= ${AXIOM_MIN_AVAILABLE_KB:-0} )); then
            break
        fi
        sleep 25
    done
    if ! "$python" "$dir/$module.py" --cache "$cache" "$@" >"$cache/logs/$key.log" 2>&1; then
        printf '%s failed; see %s\n' "$key" "$cache/logs/$key.log" >&2
        return 1
    fi
}

for seed in ${AXIOM_SEEDS:-0 1 2}; do
    case "$lane" in
        mqar128|mqar256|psmnist)
            for family in "${families[@]}"; do
                if [[ $lane == psmnist ]]; then
                    sample "$lane-$family-s$seed" sequence --task "$lane" --family "$family" --seed "$seed" "$@" || failed=1
                else
                    sample "$lane-$family-s$seed" sequence --task mqar --length "${lane#mqar}" --family "$family" --seed "$seed" "$@" || failed=1
                fi
            done
            ;;
        bipedal|lunar|repeat)
            for family in "${families[@]}"; do
                sample "control-$lane-$family-s$seed" control --task "$lane" --family "$family" --seed "$seed" --graph "$@" || failed=1
            done
            ;;
        historical)
            for task in repeat lunar; do
                sample "control-$task-OmniTopo-s$seed-archived" control --task "$task" --family OmniTopo --seed "$seed" --archived --device cpu "$@" || failed=1
            done
            ;;
        vision)
            for family in AxiomNet ViT ResNet; do
                sample "vision-$family-s$seed" vision --family "$family" --seed "$seed" --epochs 25 --task-epochs 8 "$@" || failed=1
            done
            ;;
        *)
            printf 'Unknown lane %s\n' "$lane" >&2
            exit 2
            ;;
    esac
done
exit "$failed"
