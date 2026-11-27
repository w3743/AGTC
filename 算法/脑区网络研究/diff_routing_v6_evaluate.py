"""Select the recruited MGU input policy, then replay the paired N1X protocol."""
import argparse
import json
import shutil
from statistics import mean
import subprocess

import diff_routing_v2_evaluate as v2
from diff_routing_v5_evaluate import transition_audit
import diff_routing_v5_io as v5
import diff_routing_v6_io as io


def archived(name, commit):
    return json.loads(io.git("show", f"{commit}:./runs/{name}"))


def stage0_sources():
    prior = archived("diff_routing_v5/training_summary.json", io.V5_RESULTS)
    reference = archived("diff_routing_v2/training_summary.json", v5.REFERENCE_RESULTS)
    assert prior["baseline_sha"] == reference["baseline_sha"] == io.BASE
    assert prior["curriculum"] is reference["curriculum"] is False
    assert prior["data"] == reference["data"]
    return prior, reference


def diagnose():
    prior, _ = stage0_sources()
    weights = {kind: v5.model_path(0, kind) for kind in io.NAMES}
    for fit in prior["fits"]:
        if fit["seed"] == 0:
            assert io.digest(weights[fit["model"]]) == fit["weight_sha256"]
    rows = {}
    for policy in ("gate_only", "none", "gate_and_drive"):
        flags = [*io.BASE_FLAGS, f"-DDIFF_ROUTING_V6={policy}"]
        exe = io.RAW / f"diagnostic_{policy}"
        io.build(exe, flags)
        rows[policy] = {
            "flags": flags, "executable_sha256": io.digest(exe),
            "nominal": io.invoke(exe, "ood", weights[io.MGU], 0, 0, 0, 0, 1),
            "lifetime": io.invoke(exe, "lifetime", weights[io.MGU], 0),
        }
        if policy == "gate_only":
            rows["main"] = {"flags": flags, "executable_sha256": io.digest(exe),
                            "lifetime": io.invoke(exe, "lifetime", weights[0], 0)}
    assert rows["gate_only"]["nominal"] == rows["none"]["nominal"] == rows["gate_and_drive"]["nominal"]
    for row in rows.values():
        row["early_return_rmse"] = mean(r["early"]["rmse"] for r in row["lifetime"]["tour"])
    winner = min(("gate_only", "none"), key=lambda policy: rows[policy]["early_return_rmse"])
    io.save(io.RUN / "diagnostic_summary.json", {
        "seed": 0, "stream": 0, "selected": winner, "stage0_nominal_replay_exact": True,
        "selection_metric": "Mean of the five early-return RMSEs on Seed 0 / Stream 0",
        "source_commit": io.git("rev-parse", "HEAD"),
        "compiler": subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip(),
        "weight_sha256": {kind: io.digest(path) for kind, path in weights.items()}, "arms": rows,
    })
    for policy, row in rows.items():
        print(f"{policy} early-return RMSE {row['early_return_rmse']:.8f}", flush=True)
    assert winner == io.POLICY, (winner, io.POLICY)


def prepare():
    prior, reference = stage0_sources()
    assert io.read("diagnostic_summary")["selected"] == io.POLICY
    io.build()
    fits = []
    reference_main = {f["seed"]: f for f in reference["fits"] if f["model"] == 0}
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
        fits.append({**fit, "name": io.NAMES[kind], "reused_artifact_sha256": artifacts})
    io.save(io.RUN / "training_summary.json", {
        "baseline_sha": io.BASE, "source_commit": io.git("rev-parse", "HEAD"),
        "source_branch": io.git("branch", "--show-current"), "source_sha256": io.source_hashes(),
        "reused_without_retraining": True, "reused_v5_results_commit": io.V5_RESULTS,
        "original_training_commit": prior["source_commit"], "fit_regimes": prior["fit_regimes"],
        "curriculum": prior["curriculum"], "steps": prior["steps"], "episodes_per_seed": prior["episodes_per_seed"],
        "dropout": prior["dropout"], "data": prior["data"], "fits": fits, "centering_policy": io.POLICY,
    })


def evaluate(core, *, quality, timing):
    train = io.read("training_summary")
    assert train["baseline_sha"] == io.BASE and train["curriculum"] is False
    assert train["source_sha256"] == io.source_hashes()
    assert {(f["seed"], f["model"]) for f in train["fits"]} == {(s, k) for s in range(3) for k in io.NAMES}
    for fit in train["fits"]:
        for name, hash_value in fit["reused_artifact_sha256"].items():
            assert io.digest(io.RAW / name) == hash_value
    if quality:
        evidence = v2.evaluate(train, io=io)
        v2.paired_statistics(evidence, run=io.RUN, names=io.NAMES)
        io.save(io.RUN / "transition_audit.json", transition_audit(evidence))
    if timing:
        v2.timing(core, train, io=io)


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
        prepare()
    else:
        evaluate(args.core, quality=not args.timing_only, timing=not args.quality_only)


if __name__ == "__main__":
    main()
