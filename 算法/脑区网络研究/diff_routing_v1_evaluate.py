"""Run native evaluation, topology nulls and pinned ARM64 timing."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

import numpy as np

from diff_routing_v1_model import BASE, C, NAMES
from diff_routing_v1_tests import (
    COL_MAC, EXE, FIXED_ENT, MACS, RAW, ROOT, RUN, digest, git, native, save,
)


def model_path(seed, kind, no_mi=False):
    return RAW / f"stage0_s{seed}_m{kind}{'_no_mi' if no_mi else ''}.bin"


def degree_null(seed, kind):
    with np.load(RAW / f"topology_s{seed}_m{kind}.npz") as data:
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


def holm(tests):
    running = 0.
    for i, test in enumerate(sorted(tests, key=lambda x: x["p"])):
        running = max(running, (len(tests) - i) * test["p"])
        test["holm_p"] = min(1., running)


def causal(seed, kind, weights, ood):
    lesions, rewires = [], []
    for fault in (0, 1):
        base = ood[fault]["full"]
        fast, slow = (native("ood", weights, seed, fault, lesion, 0, 1)["full"]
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
            m = native("ood", weights, seed, fault, 3, draw, 1)["full"]
            rewires.append({"seed": seed, "model": kind, "fault": fault, "draw": draw,
                            "recall_change": m["recall"] - base["recall"], "rmse_change": m["rmse"] - base["rmse"]})
    return lesions, rewires


def evaluate(training):
    output = {name: [] for name in ("ood", "lifetime", "fresh_lifetime", "uncalibrated", "no_mi")}
    tests, lesions, rewires = [], [], []
    for fit in training["fits"]:
        seed, kind = fit["seed"], fit["model"]
        weights = model_path(seed, kind, not fit["regularized"])
        if digest(weights) != fit["weight_sha256"]:
            raise RuntimeError(f"weight changed after Stage 0: {weights.name}")
        calibrated = [native("ood", weights, seed, fault, 0, 0, 1) for fault in range(4)]
        if not fit["regularized"]:
            output["no_mi"].extend(calibrated)
            continue
        output["ood"].extend(calibrated)
        output["uncalibrated"].extend(native("ood", weights, seed, fault, 0, 0, 0) for fault in range(4))
        lifetime = native("lifetime", weights, seed)
        output["lifetime"].append(lifetime)
        output["fresh_lifetime"].append(native("lifetime", weights, seed + 10))
        if kind < 4:
            tests.extend(degree_null(seed, kind))
            l, r = causal(seed, kind, weights, calibrated)
            lesions.extend(l)
            rewires.extend(r)
        print(f"native quality and interventions seed={seed} model={kind} complete", flush=True)

    holm(tests)
    assert len(tests) == 24 and len(lesions) == 24 and len(rewires) == 288
    save(RUN / "topology_audit.json", {"draws_per_test": 4096, "tests": tests, "lesions": lesions, "rewires": rewires})
    save(RUN / "native_summary.json", output)
    return output


def read_if_present(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def snapshot(core):
    freq = Path(f"/sys/devices/system/cpu/cpu{core}/cpufreq")
    temp_paths = sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp"))
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.current.graphics,utilization.gpu,memory.used",
         "--format=csv,noheader,nounits"], text=True,
    ).strip()
    return {
        "load_average": os.getloadavg(),
        "cpu_frequency_khz": read_if_present(freq / "scaling_cur_freq"),
        "cpu_governor": read_if_present(freq / "scaling_governor"),
        "thermal_zone_millicelsius": {str(p): read_if_present(p) for p in temp_paths},
        "gpu_temp_c_power_w_clock_mhz_util_pct_used_mib": gpu,
        "memory": [line for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith(("MemTotal:", "MemAvailable:"))],
    }


def timing(core, training):
    available = os.sched_getaffinity(0)
    if core not in available:
        raise ValueError(f"CPU {core} is outside the process affinity {sorted(available)}")
    out = {
        "input_commit": training["source_commit"], "measurement_commit": git("rev-parse", "HEAD"),
        "baseline_commit": BASE, "command": [sys.executable, *sys.argv], "kernel": platform.release(),
        "cpu": subprocess.check_output(["lscpu"], text=True), "pin": core,
        "batch_size": 1, "warmup_per_repeat": 4096, "timed_per_repeat": 16384,
        "repeats_per_cell": 3, "sweeps": 2, "timed_api_only": True,
        "flags": ["-std=c++20", "-O3", "-march=native", "-ffp-contract=off"],
        "executable_sha256": digest(EXE), "before": snapshot(core), "results": [],
    }
    for sweep in range(2):
        cells = [(seed, kind) for seed in range(3) for kind in range(5)]
        random.Random(1079101 + sweep).shuffle(cells)
        for seed, kind in cells:
            weights = model_path(seed, kind)
            raw = RAW / f"timing_r{sweep}_s{seed}_m{kind}.ns"
            argv = ["taskset", "-c", str(core), str(EXE), "bench", str(weights), str(raw), str(seed), "3"]
            result = json.loads(subprocess.check_output(argv, cwd=ROOT, text=True))
            assert len(result["cells"]) == 10 and min(c["samples"] for c in result["cells"]) >= 49152
            expected = sum(c["samples"] for c in result["cells"]) * 4
            assert raw.stat().st_size == expected
            result.update(sweep=sweep, command=argv, raw_file=raw.name,
                          raw_sha256=digest(raw), snapshot_after=snapshot(core))
            out["results"].append(result)
            print(f"pinned timings sweep={sweep} seed={seed} model={kind} complete", flush=True)
        save(RUN / "arm64_timing_summary.json", out)
    out["after"] = snapshot(core)
    save(RUN / "arm64_timing_summary.json", out)


def active_macs(cell, kind):
    if kind not in (1, 3):
        return MACS[kind]
    return FIXED_ENT + cell["activity"]["mean"] * (COL_MAC + (144 if kind == 3 else 0))


def paired_statistics(evidence):
    models = []
    by_fit = defaultdict(dict)
    for result in evidence["ood"]:
        by_fit[result["seed"], result["model"]][result["fault"]] = result
    by_life = {(x["seed"], x["model"]): x for x in evidence["lifetime"]}
    nominal_spreads = []
    for seed in range(3):
        counts = [active_macs(by_fit[seed, kind][0], kind) for kind in range(5)]
        nominal_spreads.append((max(counts) - min(counts)) / min(counts))
    for kind, name in enumerate(NAMES):
        seeds = []
        for seed in range(3):
            quality = by_fit[seed, kind]
            lifetime = by_life[seed, kind]
            ret = sorted(lifetime["tour"], key=lambda x: x["regime"])
            covered = [g for g in lifetime["groups"] if min(g["coverage"]) > 0]
            intact = [g for g in covered if g["frozen_bytes_equal"] and not g["exhausted"]]
            seeds.append({
                "seed": seed, "nominal_recall": quality[0]["full"]["recall"], "nominal_rmse": quality[0]["full"]["rmse"],
                "ood_recall": float(np.mean([quality[f]["full"]["recall"] for f in (1, 2, 3)])),
                "ood_rmse": float(np.mean([quality[f]["full"]["rmse"] for f in (1, 2, 3)])),
                "nonvisual_recall": [quality[i]["nonvisual"]["recall"] for i in (1, 2, 3)],
                "return_recall": float(np.mean([r["early"]["recall"] for r in ret])),
                "return_rmse": float(np.mean([r["early"]["rmse"] for r in ret])),
                "return_by_regime": [r["early"] for r in ret],
                "covered_groups": len(covered), "intact_frozen_groups": len(intact),
                "resident_trajectory": [a["columns"] for a in lifetime["acquisition"]],
                "nominal_mean_forward_macs": active_macs(quality[0], kind),
                "ood_mean_forward_macs": float(np.mean([active_macs(quality[f], kind) for f in (1, 2, 3)])),
                "lifetime_mean_forward_macs": active_macs(lifetime, kind),
            })
        metrics = ("nominal_recall", "nominal_rmse", "ood_recall", "ood_rmse", "return_recall", "return_rmse")
        aggregate = {m: {"mean": float(np.mean([x[m] for x in seeds])),
                         "sample_sd": float(np.std([x[m] for x in seeds], ddof=1))} for m in metrics}
        relative = {m: [x[m] - y[m] for x, y in zip(seeds, models[0]["seeds"])]
                    for m in metrics} if kind else {}
        models.append({"model": kind, "name": name, "seeds": seeds, "aggregate": aggregate, "paired_delta_vs_main": relative})
    def spread(counts):
        return (max(counts) - min(counts)) / min(counts)

    by_fresh = {(r["seed"], r["model"]): r for r in evidence["fresh_lifetime"]}
    by_live = {(r["seed"], r["model"]): r for r in evidence["lifetime"]}
    workloads = {
        "nominal": nominal_spreads,
        "ood_by_fault": {
            f: [spread([active_macs(by_fit[s, k][f], k) for k in range(5)]) for s in range(3)]
            for f in (1, 2, 3)
        },
        "lifetime": [spread([active_macs(by_live[s, k], k) for k in range(5)]) for s in range(3)],
        "fresh_lifetime": [spread([active_macs(by_fresh[s, k], k) for k in range(5)]) for s in range(10, 13)],
    }
    save(RUN / "paired_summary.json", {"nominal_mean_mac_spread_per_seed": nominal_spreads,
                                      "mean_mac_spreads": workloads, "models": models})
    return workloads


def matching_audit(evidence, final, training):
    archived = RAW / "first_pass"
    if not (archived / "native_summary.json").exists():
        return
    old = json.loads((archived / "native_summary.json").read_text())
    old_pair = json.loads((archived / "paired_summary.json").read_text())
    gate = json.loads((archived / "pretraining_gate.json").read_text())
    assert gate["pass_gate"] and gate["source_commit"] == training["source_commit"]
    identical = {key: old[key] == evidence[key] for key in ("ood", "uncalibrated", "no_mi")}
    assert all(identical.values()), identical
    first = [[m["seeds"][s]["lifetime_mean_forward_macs"] for m in old_pair["models"]] for s in range(3)]
    save(RUN / "matching_audit.json", {
        "initial_source_commit": gate["source_commit"],
        "initial_gate_sha256": digest(archived / "pretraining_gate.json"),
        "initial_lifetime_mac_by_seed_model": first,
        "initial_lifetime_mac_spread_by_seed": [(max(xs) - min(xs)) / min(xs) for xs in first],
        "initial_lifetime_summaries": old_pair["models"],
        "final_native_source_commit": git("rev-parse", "HEAD"),
        "final_mean_mac_spreads": final,
        "frozen_stage0_checkpoint_sha256": [f["weight_sha256"] for f in training["fits"]],
        "native_stage0_cohort_records_identical": identical,
        "fresh_lifetime_stream_seeds": [10, 11, 12],
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", type=int, default=5)
    parser.add_argument("--reuse-quality", action="store_true")
    args = parser.parse_args()
    train = json.loads((RUN / "training_summary.json").read_text())
    assert len(train["fits"]) == 17
    gate = json.loads((RUN / "pretraining_gate.json").read_text())
    assert digest(EXE) == gate["source_sha256"][EXE.name]
    smoke = json.loads((RUN / "seed0_smoke_gate.json").read_text())
    assert smoke["pass_gate"] and train["baseline_sha"] == BASE
    output = json.loads((RUN / "native_summary.json").read_text()) if args.reuse_quality else evaluate(train)
    matching_audit(output, paired_statistics(output), train)
    timing(args.core, train)


if __name__ == "__main__":
    main()
