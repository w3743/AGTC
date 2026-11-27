"""Screen fast-gate floors and replay the paired v2 promotion protocol."""
import argparse
import shutil
from statistics import mean
import subprocess

import diff_routing_v2_evaluate as v2
from diff_routing_v5_evaluate import transition_audit
import diff_routing_v5_io as v5
from diff_routing_v6_evaluate import stage0_sources
from diff_routing_v6_io import V5_RESULTS
import diff_routing_v7_io as io


def diagnostic_metrics(exe, weights):
    quality = [io.invoke(exe, "ood", weights, 0, fault, 0, 0, 1) for fault in range(4)]
    lifetime = [io.invoke(exe, "lifetime", weights, stream) for stream in (0, 1)]
    return {
        "nominal_recall": quality[0]["full"]["recall"],
        "nominal_rmse": quality[0]["full"]["rmse"],
        "ood_recall": mean(row["full"]["recall"] for row in quality[1:]),
        "ood_rmse": mean(row["full"]["rmse"] for row in quality[1:]),
        "early_return_rmse": mean(visit["early"]["rmse"] for run in lifetime for visit in run["tour"]),
        "streams": [{"stream": run["seed"], "return_rmse": mean(v["early"]["rmse"] for v in run["tour"]),
                     "r4": next(v for v in run["tour"] if v["regime"] == 4)} for run in lifetime],
    }


def diagnose():
    prior, _ = stage0_sources()
    weights = {kind: v5.model_path(0, kind) for kind in io.NAMES}
    for fit in prior["fits"]:
        if fit["seed"] == 0:
            assert io.digest(weights[fit["model"]]) == fit["weight_sha256"]
    arms = {}
    for floor in (0, *io.FLOORS):
        exe = io.RAW / f"diagnostic_floor{floor}"
        io.build(floor, exe)
        build = {"flags": io.flags(floor), "executable_sha256": io.digest(exe)}
        arms[str(floor)] = {**build, **diagnostic_metrics(exe, weights[io.MGU])}
        if floor == 0:
            arms["main"] = {**build, **diagnostic_metrics(exe, weights[0])}
        row = arms[str(floor)]
        print(f"floor={floor}: nominal={row['nominal_rmse']:.5f} OOD={row['ood_recall']:.2%}"
              f"/{row['ood_rmse']:.5f} return={row['early_return_rmse']:.5f}", flush=True)
    main = arms["main"]
    eligible = [floor for floor in io.FLOORS
                if arms[str(floor)]["nominal_recall"] == 1.
                and arms[str(floor)]["nominal_rmse"] <= main["nominal_rmse"]
                and arms[str(floor)]["ood_recall"] >= main["ood_recall"]
                and arms[str(floor)]["ood_rmse"] <= main["ood_rmse"]]
    selected = min(eligible or io.FLOORS,
                   key=lambda floor: (arms[str(floor)]["early_return_rmse"], floor != io.DEFAULT_FLOOR))
    io.save(io.RUN / "diagnostic_summary.json", {
        "weight_seed": 0, "streams": [0, 1], "selected_floor_percent": selected,
        "eligible_floors_percent": eligible, "source_commit": io.git("rev-parse", "HEAD"),
        "selection_metric": "Lowest mean early-return RMSE among floors matching or beating paired Seed 0 "
                            "nominal and OOD quality, or among all floors if none qualifies",
        "compiler": subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip(),
        "weight_sha256": {kind: io.digest(path) for kind, path in weights.items()}, "arms": arms,
    })


def prepare(floor):
    prior, reference = stage0_sources()
    io.build(floor)
    reference_main = {f["seed"]: f for f in reference["fits"] if f["model"] == 0}
    fits = []
    for fit in prior["fits"]:
        seed, kind = fit["seed"], fit["model"]
        if kind == 0:
            assert all(fit[k] == reference_main[seed][k] for k in ("weight_sha256", "curve_sha256"))
        artifacts = {}
        for prefix, suffix in (("stage0", "bin"), ("model", "pt"), ("topology", "npz"), ("curve", "npy")):
            name = f"{prefix}_s{seed}_m{kind}.{suffix}"
            source, dest = v5.RAW / name, io.RAW / name
            artifacts[name] = io.digest(source)
            shutil.copyfile(source, dest)
            assert io.digest(dest) == artifacts[name]
        assert io.digest(io.model_path(seed, kind)) == fit["weight_sha256"]
        assert artifacts[f"curve_s{seed}_m{kind}.npy"] == fit["curve_sha256"]
        fits.append({**fit, "name": io.NAMES[kind], "artifact_sha256": artifacts})
    io.save(io.RUN / "training_summary.json", {
        "baseline_sha": io.BASE, "source_commit": io.git("rev-parse", "HEAD"),
        "source_branch": io.git("branch", "--show-current"), "source_sha256": io.source_hashes(),
        "reused_without_retraining": True, "reused_v5_results_commit": V5_RESULTS,
        "original_training_commit": prior["source_commit"], "fit_regimes": prior["fit_regimes"],
        **{key: prior[key] for key in ("curriculum", "steps", "episodes_per_seed", "dropout", "data")},
        "fits": fits, "centering_policy": "gate_only", "fast_gate_floor_percent": floor,
    })


def evaluate(core, *, quality, timing):
    train = io.read("training_summary")
    assert train["baseline_sha"] == io.BASE and train["curriculum"] is False
    assert train["source_sha256"] == io.source_hashes()
    assert {(f["seed"], f["model"]) for f in train["fits"]} == {(s, k) for s in range(3) for k in io.NAMES}
    for fit in train["fits"]:
        for name, hash_value in fit["artifact_sha256"].items():
            assert io.digest(io.RAW / name) == hash_value
    protocol = io.Protocol(train["fast_gate_floor_percent"])
    if quality:
        evidence = v2.evaluate(train, io=protocol)
        v2.paired_statistics(evidence, run=io.RUN, names=io.NAMES)
        io.save(io.RUN / "transition_audit.json", transition_audit(evidence))
    if timing:
        v2.timing(core, train, io=protocol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", type=int, default=5)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--diagnostic", action="store_true")
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--quality-only", action="store_true")
    modes.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    io.require_n1x()
    io.RAW.mkdir(parents=True, exist_ok=True)
    if args.diagnostic:
        diagnose()
    elif args.prepare:
        prepare(io.read("diagnostic_summary")["selected_floor_percent"])
    else:
        evaluate(args.core, quality=not args.timing_only, timing=not args.quality_only)


if __name__ == "__main__":
    main()
