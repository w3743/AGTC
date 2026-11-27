"""Verify study completeness and print the main outcomes for decision review."""
import json
from pathlib import Path
import numpy as np
from arch_select_v1_model import NAMES
from arch_select_v1_native import RUN
from arch_select_v1_train import path_for, experiment_signature, write_json

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def short(values):
    a = np.array(values)
    return f"{a.mean():.4f}+-{a.std(ddof=1):.4f} ({','.join(f'{v:.4f}' for v in a)})"

stages = []
for seed in range(3):
    meta = [read(path_for(seed, kind)/"stage0.json") for kind in range(len(NAMES))]
    assert len({m["data_sha256"] for m in meta})==1
    assert {m["training_signature"] for m in meta} == {experiment_signature()}
    assert {m["steps"] for m in meta} == {1440}
    stages.append(meta[0]["data_sha256"])
report = dict(complete_checkpoints=3*len(NAMES), paired_training_sha256=stages,
              current_training_signature=experiment_signature())
for i,name in enumerate(NAMES):
    print("\n", name)
    paths = [path_for(s,i) for s in range(3)]
    off = [read(p/"offline.json") for p in paths]
    live = [read(p/"live.json") for p in paths]
    for group in ("nominal", "ood"):
        for metric in ("memory","anchor","rmse","event_ap"):
            paired = [[f[group][h][metric] for h in ("512","1024")] for f in off]
            print(group,metric,short(np.mean(paired,1)), "horizons", np.mean(paired,0).round(4))
    for group,rules in (("acquisition",("rule1","rule2")),("retention",("nominal","rule1"))):
        print(group, " ; ".join(f"{rule} {short([v['deltas'][group][rule]['memory'] for v in live])}, "
                                f"RMSE {short([v['deltas'][group][rule]['rmse'] for v in live])}"
                                for rule in rules))
    print("strict", [f["deltas"]["joint_zero_forgetting"] for f in live])
    for case in ("nominal","ood","rule1","rule2","return_nominal","return_rule1"):
        print(case, "last20",
              *(short([f["learn"][case]["last20"][m] for f in live]) for m in ("memory","rmse")))
    if i<4:
        print("audits", [(l["audit"]["growth"]["synapses"], l["audit"]["lesion"]["double_dissociation"])
                         for l in live])
        print("birth", [[e["tick"] for e in l["events"]] for l in live])
    if all((p/"timing.json").is_file() for p in paths):
        timing = [read(p/"timing.json") for p in paths]
        for mode in ("bench","bench-learn"):
            assert all(f[mode]["n"]==131072 for f in timing)
            print(mode, "p99-us", short([f[mode]["ns"][2]/1000 for f in timing]))
parity = [read(RUN/f"trained_parity_seed{s}.json") for s in range(3)]
report["parity_predictions_per_api"] = sum(x[n]["step"]["values"] for x in parity for n in NAMES)
report["maximum_deployment_parity"] = max(x[n][mode]["output"] for x in parity for n in NAMES
                                          for mode in ("step","forced"))
report["maximum_b2_stock_torch_cpu"] = max(x[NAMES[5]]["stock_torch_cpu"][mode]["output_max"]
                                         for x in parity for mode in ("step","forced"))
assert report["maximum_deployment_parity"] < 1e-5
write_json(RUN/"arch_select_v1_verification.json", report)
print(report)

