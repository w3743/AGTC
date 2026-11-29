"""Build and validate the AxiomNet v2 comparison from completed cells."""
import argparse
import hashlib
import json
from statistics import mean, stdev

import numpy as np

from figure_v2 import plot
from methods_v2 import readme
from models_v2 import CANDIDATES
from protocol import CACHE, HERE, PUBLIC, V1
from common import cache_write
from run_v2 import (
    FAMILIES, FORECAST, GUARDRAILS, LUNAR, PPO, SEEDS, TRACKING, decision,
    final_cells, first_cells, forecast_lr, second_cells, tracking_lr,
)

LUNAR_ARCHIVE = {"nominal": "Lunar clean", "sensor_faults": "Lunar sensor",
                 "heavy_wind": "Lunar heavy/wind", "composite": "Lunar composite"}
METRICS = ("accuracy", "return", "mse", "mae", "bpb")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measure(records, regime, metric):
    values = [records[seed]["test"][regime][metric] for seed in SEEDS]
    return {"seeds": values, "mean": mean(values), "sd": stdev(values)}


def get(cell):
    result = cell.record()
    if result is None:
        raise RuntimeError(f"Missing required result for {cell}")
    for field in ("task", "family", "seed", "lr", "stage"):
        if result[field] != getattr(cell, field):
            raise RuntimeError(f"Cell metadata differs for {cell}: {field}")
    return {key: value for key, value in result.items() if key not in ("history", "regimes")}


def archived_gates(legacy):
    rows = []
    for source in legacy["audits"]["lunar"]:
        spike = source["spike_steps"]
        counts = spike["beta_hist"]
        rows.append(dict(steps=spike["count"], layer_head_observations=sum(counts),
                         beta_eff_lt_005=counts[0], beta_eff_lt_005_pct=100 * counts[0] / sum(counts),
                         paired_beta_eff=float(np.asarray(spike["paired_delta"])[..., 2].mean())))
    return rows


def collect():
    public = read(PUBLIC / "benchmark_summary.json")
    legacy = read(V1 / "benchmark_summary.json")
    if public["status"] != "complete" or public["completed_final_cells"] != 120:
        raise RuntimeError("Wrong public-suite archive")
    selected = decision()
    winner = selected["winner"]
    sweeps = [get(c) for c in first_cells() if c.task in (*TRACKING, FORECAST)]
    ablation_cells = [c for c in first_cells() if c.task in (*PPO, LUNAR)] + second_cells()
    ablation = {t: {c.family: get(c) for c in ablation_cells if c.task == t}
                for t in (*PPO, FORECAST, LUNAR)}
    final = {}
    for cell in final_cells(selected):
        final.setdefault(cell.task, {}).setdefault(cell.family, {})[cell.seed] = get(cell)
    rows = []
    for task in (*TRACKING, *PPO, FORECAST, LUNAR, *GUARDRAILS):
        for regime, result in final[task][winner][0]["test"].items():
            for metric in (key for key in METRICS if key in result):
                official = measure(final[task][winner], regime, metric)
                if task in TRACKING:
                    comparison = {f: measure(s, regime, metric) for f, s in final[task].items() if f != winner}
                elif task == LUNAR:
                    comparison = legacy["control"][LUNAR_ARCHIVE[regime]]
                else:
                    comparison = {f: values[f"{regime}/{metric}"]
                                  for f, values in public["metrics"][task].items()
                                  if f"{regime}/{metric}" in values}
                if any(len(record["seeds"]) != 3 for record in comparison.values()):
                    raise RuntimeError(f"Missing archived seeds for {task}/{regime}/{metric}")
                others = {f: r for f, r in comparison.items() if f not in ("AxiomNet", "OmniTopo")}
                rank = min if metric in ("mse", "mae", "bpb") else max
                best = rank(others, key=lambda f: others[f]["mean"])
                rows.append(dict(task=task, regime=regime, metric=metric, v1=comparison["AxiomNet"],
                                 v2=official, best_baseline={"family": best, **others[best]}, baselines=others))
    current_gate = [final[LUNAR][winner][seed]["test"]["sensor_faults"]["surprise_audit"] for seed in SEEDS]
    if any(not row["spike_steps"]["layer_head_observations"] for row in current_gate):
        raise RuntimeError("Lunar gate audit lacks exposed spike observations")
    archives = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name, path in (("f22a50d6", PUBLIC / "benchmark_summary.json"),
                                   ("1f73a63a", V1 / "benchmark_summary.json"))}
    return dict(status="complete", selection=selected, phase1={
                    "candidate_ablation": ablation, "seed0_trials": sweeps,
                    "tracking_lr": {t: {f: tracking_lr(t, f) for f in FAMILIES} for t in TRACKING},
                    "forecast_lr": {f: forecast_lr(f) for f in CANDIDATES}},
                cells=final, rows=rows, lunar_audit={"v1": archived_gates(legacy), "v2": current_gate},
                expected_confirmation_cells=len(final_cells(selected)),
                total_new_cells=len(set(first_cells() + second_cells() + final_cells(selected))),
                archived_summary_sha256=archives, data=read(CACHE / "data_audit.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    summary = collect()
    audit = read(HERE / "cost_audit.json")
    if audit["status"] != "passed":
        raise RuntimeError("Preflight audit must pass before publishing results")
    for task, families in summary["cells"].items():
        for family, seeds in families.items():
            if family in audit["tasks"][task]:
                want = audit["tasks"][task][family]["parameters"]
                if any(r["parameters"] != want for r in seeds.values()):
                    raise RuntimeError(f"Parameter count drift in {task}/{family}")
    audit["mujoco_graph_replay"] = read(CACHE / "policy_graph_audit.json")
    content = readme(summary, audit)
    target = HERE / "axiomnet_v2_results.png"
    temp = CACHE / target.name
    plot(summary, temp)
    if args.validate_only:
        # Round trip normalizes tuple values and seed keys to their JSON representation.
        if json.loads(json.dumps(summary)) != read(HERE / "benchmark_summary.json"):
            raise RuntimeError("Published JSON differs from source cells")
        if content != (HERE / "README.md").read_text(encoding="utf-8") or temp.read_bytes() != target.read_bytes():
            raise RuntimeError("Published README or chart differs from the regenerated result")
        return
    temp.replace(target)
    for name, record in (("cost_audit.json", audit), ("benchmark_summary.json", summary)):
        stage = CACHE / name
        cache_write(stage, record)
        stage.replace(HERE / name)
    stage = CACHE / "README.md"
    stage.write_text(content, encoding="utf-8")
    stage.replace(HERE / stage.name)
    print(f"Reported {summary['expected_confirmation_cells']} confirmation cells", flush=True)


if __name__ == "__main__":
    main()
