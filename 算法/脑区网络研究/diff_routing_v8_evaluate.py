"""Run the paired promotion protocol and the recruited fast-weight control."""
import argparse
from statistics import mean

import diff_routing_v2_evaluate as v2
from diff_routing_v5_evaluate import transition_audit
import diff_routing_v5_io as v5
from diff_routing_v6_evaluate import stage0_sources
from diff_routing_v6_io import V5_RESULTS
import diff_routing_v7_io as v7
import diff_routing_v8_io as io
from diff_routing_v8_model import BASE, FLOOR, MGU, NAMES


def recruitment_audit(evidence, transition, protocol):
    weight_seed = 1
    donor = v5.model_path(weight_seed, MGU)
    prior, _ = stage0_sources()
    recorded = next(f for f in prior["fits"] if (f["seed"], f["model"]) == (weight_seed, MGU))
    assert io.digest(donor) == recorded["weight_sha256"]
    native = {(r["seed"], r["model"]): r for suite in ("lifetime", "fresh_lifetime") for r in evidence[suite]}
    rows = {(r["stream"], r["model"]): r for r in transition["rows"]}
    historical = {(r["stream"], r["model"]): r for r in v7.read("transition_audit")["rows"]}
    weights = io.model_path(weight_seed, MGU)
    result = []
    for stream in (1, 11):
        full = native[stream, MGU]
        control = protocol.native("lifetime", weights, stream, donor)
        copied = 3 * (len(full["groups"]) - 1)
        swapped = 3 * (len(control["groups"]) - 1)
        assert full["recruitment"] == {"exact_stage0_fast_columns": copied, "donor_fast_columns": 0}
        assert control["recruitment"] == {"exact_stage0_fast_columns": swapped, "donor_fast_columns": swapped}
        control_r4 = next(v for v in control["tour"] if v["regime"] == 4)
        arms = {}
        for label, row, run in (
            ("main", rows[stream, 0], native[stream, 0]),
            ("v7", historical[stream, MGU], None),
            ("v8_exact", rows[stream, MGU], full),
            ("v8_v5_fast_donor", control_r4, control),
        ):
            wrong = row["early_by_group"]["wrong"]
            arms[label] = {
                "wrong_ticks": row["early_misroutes"], "first_correct_group_tick": row["first_correct_group_tick"],
                "wrong_rmse": wrong["metric"]["rmse"] if wrong else None,
                "wrong_base_rmse": wrong["stage0_base"]["rmse"] if wrong else None,
                "r4_early_rmse": row["early"]["rmse"],
                "suite_early_rmse": mean(v["early"]["rmse"] for v in run["tour"]) if run else None,
                "recruitment": run.get("recruitment") if run else None,
            }
        result.append({"stream": stream, "arms": arms})
    return {
        "weight_seed": weight_seed, "v5_donor_results_commit": V5_RESULTS,
        "v5_donor_weight_sha256": io.digest(donor), "v8_weight_sha256": io.digest(weights),
        "executable_sha256": io.digest(io.EXE),
        "control": "After each recruitment and before first use, replace only the three fast-column drive, "
                   "recurrent-edge, input gate and rate parameters with the matching v5 template. "
                   "The v8 group 0, router, slow columns, Stage-0 head and runtime are shared. "
                   "Each arm refits its lifetime readouts with the same stream and policy.",
        "rows": result,
        "exact_copy_matches_main_wrong_base_rmse_both": all(
            r["arms"]["v8_exact"]["wrong_base_rmse"] is not None
            and r["arms"]["main"]["wrong_base_rmse"] is not None
            and r["arms"]["v8_exact"]["wrong_base_rmse"] <= r["arms"]["main"]["wrong_base_rmse"] for r in result),
    }


def evaluate(core, *, quality, timing):
    train = io.read("training_summary")
    assert train["baseline_sha"] == BASE and train["curriculum"] is False
    assert train["source_sha256"] == io.source_hashes() and train["fast_gate_floor_percent"] == FLOOR
    assert {(f["seed"], f["model"]) for f in train["fits"]} == {(s, k) for s in range(3) for k in NAMES}
    _, reference = stage0_sources()
    assert train["data"] == reference["data"]
    for fit in train["fits"]:
        for name, expected in fit["artifact_sha256"].items():
            assert io.digest(io.RAW / name) == expected, name
    protocol = io.Protocol(train["candidate_activation"])
    if quality:
        evidence = v2.evaluate(train, io=protocol)
        v2.paired_statistics(evidence, run=io.RUN, names=NAMES)
        transition = transition_audit(evidence)
        io.save(io.RUN / "transition_audit.json", transition)
        io.save(io.RUN / "recruitment_audit.json", recruitment_audit(evidence, transition, protocol))
    if timing:
        v2.timing(core, train, io=protocol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", type=int, default=5)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quality-only", action="store_true")
    modes.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    io.require_n1x()
    evaluate(args.core, quality=not args.timing_only, timing=not args.quality_only)


if __name__ == "__main__":
    main()
