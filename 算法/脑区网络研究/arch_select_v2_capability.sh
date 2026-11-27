#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=/opt/agtc-brain-cuda/bin/python
for seed in 0 1 2
do
    while [ "$(find "runs/arch_select_v2/seed$seed" -name stage0.json 2>/dev/null | wc -l)" -lt 6 ]
    do
        if ! pgrep -f '[p]ython -B arch_select_v2_train.py' > /dev/null; then
            echo "training inactive before seed $seed completed"
            exit 1
        fi
        sleep 5
    done
    "$python" -B arch_select_v2_eval.py full --seeds "$seed" --kinds 3 0 4 5 6 7
done
"$python" -B arch_select_v2_eval.py pool
