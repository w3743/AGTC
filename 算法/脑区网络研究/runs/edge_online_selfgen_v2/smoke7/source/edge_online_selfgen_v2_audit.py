"""Verify pilot exit conditions and cross-platform parity artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np

from edge_online_selfgen_v2_report import metrics, read, strict_dissociation


def dump(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


def check_smoke(root):
    evaluation = read(root, "stage0_eval_s0_m0.json")
    intact = metrics([evaluation["cohorts"][1]])
    change = [
        metrics([lesion["metrics"]]) - intact for lesion in evaluation["lesions"]
    ]
    fast, slow, middle = change
    order = np.argsort(evaluation["tau"])
    usage = np.asarray(evaluation["unseen_route_counts"], dtype=float)
    usage /= usage.sum()
    fast_mass = float(usage[order[:4]].sum())
    slow_mass = float(usage[order[-4:]].sum())
    checks = dict(
        recall=bool(intact[0] >= 98),
        offset=bool(intact[1] <= 3.2),
        slip=bool(intact[2] <= .015),
        routing=bool(min(fast_mass, slow_mass) >= .10 and max(fast_mass, slow_mass) <= .68),
        recall_offset_separation=bool(abs(fast[0]) <= 5 and slow[0] <= -20
                                      and fast[1] >= max(.5, 4 * abs(slow[1])) and fast[2] > .005),
    )
    record = dict(
        seed=0, passed=all(checks.values()), checks=checks, metrics=intact.tolist(),
        strict_seed0=bool(strict_dissociation(np.asarray(change)[:, None, :])[0]),
        fastest_mass=fast_mass, slowest_mass=slow_mass,
        fast_lesion=fast.tolist(), slow_lesion=slow.tolist(), middle_lesion=middle.tolist(),
    )
    dump(root / "smoke_gate.json", record)
    return record["passed"]


def verify_arm(gate, path):
    gate_report = read(gate, "gate_pass.json")
    fixture = gate / "gate_parity_input.bin"
    assert fixture.stat().st_size % (47 * 4) == 0
    predictions = fixture.stat().st_size // (47 * 4) * 19
    errors = {}
    bounds = {}
    for kind, entry in enumerate(gate_report["parity"]):
        for mode in (0, 1):
            windows = np.fromfile(gate / f"gate_trace_{kind}_{mode}.bin", "<f4")
            arm = np.fromfile(gate / f"arm_gate_trace_{kind}_{mode}.bin", "<f4")
            assert windows.shape == arm.shape and len(windows) >= predictions
            error = np.abs(windows - arm)
            tag = f"m{kind}_{mode}_output"
            errors[tag] = float(error[:predictions].max())
            bounds[tag] = errors[tag] + entry["online_output_max_abs" if mode else "step_max_abs"]
            if mode:
                tag = f"m{kind}_{mode}_weights"
                errors[tag] = float(error[predictions:].max())
                bounds[tag] = errors[tag] + entry["online_weights_max_abs"]
    assert max(bounds.values()) < 1e-5, bounds
    dump(path, dict(cross_cpu_errors=errors, arm_python_error_bounds=bounds,
                    fixture_ticks=predictions // 19))


def audit_training_distribution(root):
    results = []
    for path in sorted(root.glob("training_*_*.bin")):
        records = np.memmap(path, dtype="<f4", mode="r").reshape(-1, 576, 47)
        novel = 0
        for batch in np.array_split(records, max(1, len(records) // 64)):
            strong_drag = batch[..., 36].mean(1) > .49
            low_charge = batch[..., 39].mean(1) < .39
            fault = batch[..., -1].max(1) > 0
            novel += int((strong_drag & low_charge & fault).sum())
        results.append(dict(file=path.name, episodes=len(records), triple_fault=novel))
    assert len(results) == 3 and all(r["triple_fault"] == 0 for r in results), results
    dump(root / "edge_online_selfgen_v2_training_distribution.json", results)


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_subparsers(dest="action", required=True)
    smoke = action.add_parser("smoke")
    smoke.add_argument("root", type=Path)
    arm = action.add_parser("arm")
    arm.add_argument("gate", type=Path)
    arm.add_argument("output", type=Path)
    distribution = action.add_parser("training-distribution")
    distribution.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "smoke":
        return 0 if check_smoke(args.root) else 1
    if args.action == "training-distribution":
        audit_training_distribution(args.root)
    else:
        verify_arm(args.gate, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
