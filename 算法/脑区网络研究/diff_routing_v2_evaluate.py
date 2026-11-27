"""Run native evaluation, topology nulls and pinned ARM64 timing."""
import argparse
from collections import defaultdict
import json
import os
import platform
import random
import subprocess
import sys

import numpy as np

import diff_routing_v2_io as v2_io
from diff_routing_v1_evaluate import holm, snapshot
from diff_routing_v2_io import RAW, RUN, digest, git, native, save, source_hashes
from diff_routing_v2_model import BASE, NAMES


def degree_null(seed, kind, *, raw=RAW):
    with np.load(raw / f"topology_s{seed}_m{kind}.npz") as data:
        projection = data["projection"].astype(np.float64)
        source, target = np.divmod(data["edges"], projection.shape[1])
        weight = np.abs(data["edge_weights"].astype(np.float64))
    weight /= weight.sum()
    p = projection / np.linalg.norm(projection, axis=-1, keepdims=True)
    preference = np.linalg.norm(projection[..., 18:44], axis=-1)
    preference /= preference + np.linalg.norm(projection[..., :18], axis=-1)
    scores = {
        "projection_alignment": np.abs(p @ np.swapaxes(p, -1, -2)),
        "modality_preference_alignment": 1. - np.abs(preference[:, :, None] - preference[:, None, :]),
    }
    rng = np.random.default_rng(576839 + 87371 * seed)
    cols = np.arange(len(source))[:, None]
    perm = rng.random((4096, *projection.shape[:2])).argsort(axis=-1)
    null_sources = perm[:, cols, source]
    tests = []
    for name, score in scores.items():
        observed = np.sum(score[cols, source, target] * weight)
        null = np.sum(score[cols, null_sources, target] * weight, axis=(1, 2))
        tests.append({"seed": seed, "model": kind, "statistic": name, "observed": float(observed),
                      "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
                      "p": float((1 + (null >= observed).sum()) / (1 + len(null)))})
    return tests


def causal(seed, kind, weights, ood, *, invoke=native):
    lesions, rewires = [], []
    for fault in (0, 1):
        base = ood[fault]["full"]
        fast, slow = (invoke("ood", weights, seed, fault, lesion, 0, 1)["full"]
                      for lesion in (1, 2))
        fast_recall, slow_recall = (base["recall"] - a["recall"] for a in (fast, slow))
        fast_rmse, slow_rmse = (a["rmse"] - base["rmse"] for a in (fast, slow))
        lesions.append({"seed": seed, "model": kind, "fault": fault, "intact": base,
                        "fast_removed": fast, "slow_removed": slow,
                        "fast_recall_loss": fast_recall, "slow_recall_loss": slow_recall,
                        "fast_rmse_increase": fast_rmse, "slow_rmse_increase": slow_rmse,
                        "directional_double_dissociation": slow_recall > max(0., fast_recall)
                        and fast_rmse > max(0., slow_rmse)})
        for draw in range(12):
            m = invoke("ood", weights, seed, fault, 3, draw, 1)["full"]
            rewires.append({"seed": seed, "model": kind, "fault": fault, "draw": draw,
                            "recall_change": m["recall"] - base["recall"], "rmse_change": m["rmse"] - base["rmse"]})
    return lesions, rewires


def evaluate(training, *, io=v2_io):
    output = {name: [] for name in ("ood", "lifetime", "fresh_lifetime", "uncalibrated")}
    tests, lesions, rewires = [], [], []
    for fit in training["fits"]:
        seed, kind = fit["seed"], fit["model"]
        weights = io.model_path(seed, kind)
        if digest(weights) != fit["weight_sha256"]:
            raise RuntimeError(f"weight changed after Stage 0: {weights.name}")
        calibrated = [io.native("ood", weights, seed, fault, 0, 0, 1) for fault in range(4)]
        output["ood"].extend(calibrated)
        output["uncalibrated"].extend(io.native("ood", weights, seed, fault, 0, 0, 0) for fault in range(4))
        lifetime = io.native("lifetime", weights, seed)
        output["lifetime"].append(lifetime)
        output["fresh_lifetime"].append(io.native("lifetime", weights, seed + 10))
        tests.extend(degree_null(seed, kind, raw=io.RAW))
        l, r = causal(seed, kind, weights, calibrated, invoke=io.native)
        lesions.extend(l)
        rewires.extend(r)
        print(f"native quality and interventions seed={seed} model={kind} complete", flush=True)

    holm(tests)
    assert len(tests) == len(lesions) == 2 * len(training["fits"]) and len(rewires) == 12 * len(lesions)
    save(io.RUN / "topology_audit.json", {"draws_per_test": 4096, "tests": tests, "lesions": lesions, "rewires": rewires})
    save(io.RUN / "native_summary.json", output)
    return output


def timing(core, training, *, io=v2_io):
    available = os.sched_getaffinity(0)
    if core not in available:
        raise ValueError(f"CPU {core} is outside the process affinity {sorted(available)}")
    out = {
        "input_commit": training["source_commit"], "measurement_commit": git("rev-parse", "HEAD"),
        "baseline_commit": BASE, "command": [sys.executable, *sys.argv], "kernel": platform.release(),
        "cpu": subprocess.check_output(["lscpu"], text=True), "pin": core,
        "batch_size": 1, "warmup_per_repeat": 4096, "timed_per_repeat": 16384,
        "repeats_per_cell": 3, "sweeps": 2, "timed_api_only": True,
        "flags": io.FLAGS,
        "executable_sha256": digest(io.EXE), "before": snapshot(core), "results": [],
    }
    for sweep in range(2):
        cells = [(f["seed"], f["model"]) for f in training["fits"]]
        random.Random(1079101 + sweep).shuffle(cells)
        for seed, kind in cells:
            weights = io.model_path(seed, kind)
            raw = io.RAW / f"timing_r{sweep}_s{seed}_m{kind}.ns"
            argv = ["taskset", "-c", str(core), str(io.EXE), "bench", str(weights), str(raw), str(seed), "3"]
            result = json.loads(subprocess.check_output(argv, cwd=io.ROOT, text=True))
            assert len(result["cells"]) == 10 and min(c["samples"] for c in result["cells"]) >= 49152
            expected = sum(c["samples"] for c in result["cells"]) * 4
            assert raw.stat().st_size == expected
            result.update(sweep=sweep, command=argv, raw_file=raw.name,
                          raw_sha256=digest(raw), snapshot_after=snapshot(core))
            out["results"].append(result)
            print(f"pinned timings sweep={sweep} seed={seed} model={kind} complete", flush=True)
        save(io.RUN / "arm64_timing_summary.json", out)
    out["after"] = snapshot(core)
    save(io.RUN / "arm64_timing_summary.json", out)


def paired_statistics(evidence, *, run=RUN, names=None):
    if names is None:
        names = dict(enumerate(NAMES))
    models = []
    by_fit = defaultdict(dict)
    for result in evidence["ood"]:
        if result["fault"]:
            draws = result["sensor_slots"] - result["frozen_slots"]
            assert .34 <= result["dropout_draws"] / draws <= .36
            assert .045 <= result["impulse_draws"] / draws <= .055
            assert result["frozen_slots"] and result["nonvisual"]["queries"] and result["in_fault_writes"]
            assert result["nonzero_visual_samples"]
        by_fit[result["seed"], result["model"]][result["fault"]] = result
    for seed in range(3):
        for fault in range(4):
            for key in ("sensor_slots", "dropout_draws", "impulse_draws", "frozen_slots"):
                assert len({by_fit[seed, k][fault][key] for k in names}) == 1
    by_life = {(x["seed"], x["model"]): x for x in evidence["lifetime"]}
    by_fresh = {(x["seed"] - 10, x["model"]): x for x in evidence["fresh_lifetime"]}
    for kind, name in names.items():
        seeds = []
        for seed in range(3):
            quality = by_fit[seed, kind]
            lifetime, fresh = by_life[seed, kind], by_fresh[seed, kind]
            ret, fresh_ret = (sorted(x["tour"], key=lambda y: y["regime"]) for x in (lifetime, fresh))
            def intact_results(record):
                return sum(g["frozen_bytes_equal"] and not g["exhausted"] and min(g["coverage"]) > 0
                           for g in record["groups"])
            cohorts = [quality[i] for i in range(4)] + [lifetime, fresh]
            seeds.append({
                "seed": seed, "nominal_recall": quality[0]["full"]["recall"], "nominal_rmse": quality[0]["full"]["rmse"],
                "ood_recall": float(np.mean([quality[f]["full"]["recall"] for f in (1, 2, 3)])),
                "ood_rmse": float(np.mean([quality[f]["full"]["rmse"] for f in (1, 2, 3)])),
                "impulse_rmse": float(np.mean([quality[f]["impulse_ticks"]["rmse"] for f in (1, 2, 3)])),
                "nonvisual_recall": [quality[i]["nonvisual"]["recall"] for i in (1, 2, 3)],
                "return_recall": float(np.mean([r["early"]["recall"] for r in ret])),
                "return_rmse": float(np.mean([r["early"]["rmse"] for r in ret])),
                "fresh_return_recall": float(np.mean([r["early"]["recall"] for r in fresh_ret])),
                "fresh_return_rmse": float(np.mean([r["early"]["rmse"] for r in fresh_ret])),
                "return_by_regime": [r["early"] for r in ret],
                "fresh_return_by_regime": [r["early"] for r in fresh_ret],
                "intact_frozen_groups": intact_results(lifetime),
                "fresh_intact_frozen_groups": intact_results(fresh),
                "resident_trajectory": [a["columns"] for a in lifetime["acquisition"]],
                "fresh_resident_trajectory": [a["columns"] for a in fresh["acquisition"]],
                "runtime": [{key: x[key] for key in
                             ("mean_forward_macs", "activity", "reachable_initial_fast",
                              "initial_fast_visits", "native_le2_fraction", "clipped_ticks")}
                            for x in cohorts],
            })
        metrics = ("nominal_recall", "nominal_rmse", "ood_recall", "ood_rmse", "impulse_rmse",
                   "return_recall", "return_rmse", "fresh_return_recall", "fresh_return_rmse")
        aggregate = {m: {"mean": float(np.mean([x[m] for x in seeds])),
                         "sample_sd": float(np.std([x[m] for x in seeds], ddof=1))} for m in metrics}
        relative = {m: [x[m] - y[m] for x, y in zip(seeds, models[0]["seeds"])]
                    for m in metrics} if kind else {}
        models.append({"model": kind, "name": name, "seeds": seeds, "aggregate": aggregate, "paired_delta_vs_main": relative})

    cohorts = ("nominal", "glare", "mud", "freeze", "lifetime", "fresh_lifetime")
    spreads = {}
    for ix, cohort in enumerate(cohorts):
        values = [[m["seeds"][i]["runtime"][ix]["mean_forward_macs"] for m in models] for i in range(3)]
        spreads[cohort] = [(max(row) - min(row)) / min(row) for row in values]
    save(run / "paired_summary.json", {"runtime_cohort_order": cohorts, "mean_mac_spreads": spreads, "models": models})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", type=int, default=5)
    parser.add_argument("--reuse-quality", action="store_true")
    parser.add_argument("--quality-only", action="store_true")
    args = parser.parse_args()
    train = json.loads((RUN / "training_summary.json").read_text())
    assert len(train["fits"]) == 9 and train["baseline_sha"] == BASE
    assert train["source_sha256"] == source_hashes()
    output = json.loads((RUN / "native_summary.json").read_text()) if args.reuse_quality else evaluate(train)
    paired_statistics(output)
    if not args.quality_only:
        timing(args.core, train)


if __name__ == "__main__":
    main()
