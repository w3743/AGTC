"""Pretraining checks and trained C++20 vs independent FP32 parity tests."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from arch_select_v2_fp32_core import Core
from arch_select_v2_model import Model, export_ftbin
from arch_select_v3_fp32 import Reference
from arch_select_v3_front import AXES, clean
from arch_select_v3_model import PredDelta, exclusive_affine, export, mac_terms
from arch_select_v3_native import MATCHED_COLUMNS, RUN, build, invoke, stream
from arch_select_v3_tasks import BLOCKS, generate
from arch_select_v3_train import NAMES, PROTOCOLS, path_for, write_json

LIVE = sum(block[1] for block in BLOCKS)


def max_error(got, expected):
    return float(np.max(np.abs(np.asarray(got)-np.asarray(expected)), initial=0))


def candidate_parity(exe, model, data, scratch, *, live=False, columns=16):
    inp, out = (scratch / n for n in ("stream.bin", "result.bin"))
    stream(inp, data.x, data.y, data.score, live)
    rows, state = invoke(exe, model, inp, out, columns=columns, mode="live" if live else "step")
    continuous = []
    for n, raw in enumerate(data.x):
        ref = Reference(model, columns, live)
        row = [ref.step(x, y if live else None, query) for x, y, query in
               zip(raw, data.y[n], data.score[n])]
        continuous.extend(row)
    y, base, features, mask, group, size, update, key, gate, separation = zip(*continuous)
    rows = rows.ravel()
    floating = {name: max_error(rows[name], reference) for name, reference in
                (("y", y), ("base", base), ("feature", features),
                 ("confidence", gate), ("distance", separation))}
    discrete = all(np.array_equal(rows[name], values) for name, values in
                   (("mask", mask), ("group", group), ("columns", size),
                    ("updated", update), ("key", key)))
    if live:
        for j, group_state in enumerate(state["groups"]):
            floating[f"working_{j}"] = max_error(group_state["working"],
                                                 np.r_[ref.working[j].ravel(), ref.quality[j]])
            floating[f"prototype_{j}"] = max_error(group_state["prototype"], ref.prototypes[j])
            floating[f"frozen_prototype_{j}"] = max_error(group_state["frozen_prototype"],
                                                          ref.frozen_prototypes[j])
            for name in ("final", "snapshot"):
                expected = ref.learned[j] if name == "final" else ref.snapshots[j]
                for field in expected.dtype.names:
                    observed = group_state[name][field]
                    if np.asarray(observed).dtype.kind == "f":
                        floating[f"{name}_{j}_{field}"] = max_error(observed, expected[field])
                    else:
                        discrete &= np.array_equal(observed, expected[field])
        discrete &= state["freeze"] == ref.freeze and state["allocated"] == ref.allocated
        observed_events = [(e["tick"], e["columns"], e["group"], e["parents"]) for e in state["events"]]
        expected_events = [(e["tick"], e["columns"], e["group"], e["parents"]) for e in ref.events]
        discrete &= observed_events == expected_events
    maximum = max(floating.values())
    return dict(max_abs=maximum, channels=floating, discrete=bool(discrete), ticks=len(rows),
                passed=bool(discrete and maximum<1e-5)), rows, state


def baseline_parity(exe, checkpoint, data, scratch, columns):
    inp, out = (scratch / n for n in ("stream.bin", "result.bin"))
    stream(inp, data.x, data.y, data.score, False)
    rows, _ = invoke(exe, checkpoint, inp, out, columns=columns)
    cleaned, _ = clean(data.x)
    maxima = []
    for sample, sequence in zip(rows, cleaned):
        ref = Core(checkpoint)
        y, feature, mask = zip(*(ref.step(x, columns=columns) for x in sequence))
        maxima.append((max_error(sample["y"], y), max_error(sample["feature"], feature)))
        if not np.array_equal(sample["mask"], mask):
            raise AssertionError("baseline routing mismatch")
    maximum = max(np.ravel(maxima))
    return dict(max_abs=float(maximum), ticks=rows.size, passed=bool(maximum<1e-5))


def growth_continuity(exe, checkpoint, scratch, data, rows, state, feedback=True):
    inp, out = (scratch / n for n in ("ctrl.bin", "ctrl_result.bin"))
    stream(inp, data.x, data.y, data.score, feedback)
    marks = []
    for limit, event in enumerate(state["events"], 1):
        control, _ = invoke(exe, checkpoint, inp, out, mode="live", groups=limit)
        before = slice(None, event["tick"]+1)
        fields = ("y", "base", "feature", "group", "columns", "mask", "updated")
        one, two = rows[before], control[0, before]
        marks.append(dict(tick=event["tick"], group=event["group"],
                          error=max_error(one["y"], two["y"]),
                          prefix_bit_identical=all(one[f].tobytes()==two[f].tobytes() for f in fields)))
    return marks


def check_scan():
    torch.manual_seed(143)
    a = torch.rand(2, 19, 8, requires_grad=True)
    b = torch.rand(2, 19, 8, 3, requires_grad=True)
    expected = [torch.zeros_like(b[:, 0])]
    for i in range(18):
        expected.append(a[:, i, :, None]*expected[-1]+b[:, i])
    expected = torch.stack(expected, dim=1)
    result = exclusive_affine(a, b)
    values = max_error(result.detach(), expected.detach())
    targets = (a, b)
    gradients = max(max_error(got, want) for got, want in
                    zip(torch.autograd.grad(result.sum(), targets), torch.autograd.grad(expected.sum(), targets)))
    return dict(values=values, gradients=gradients, passed=max(values, gradients)<1e-5)


def check_zero_decay(exe, model, scratch):
    ages = (8, 512, 1024, 4096)
    x = np.zeros((1, ages[-1]+1, 32), dtype="f")
    x[0, 0] = 2.5*AXES[2]+2.8*AXES[8+6]
    x[0, ages, :] = 2.5*AXES[2]
    y = np.zeros((*x.shape[:2], 19), dtype="f")
    score = np.zeros(x.shape[:2], dtype=bool)
    inp, out = scratch/"zero-decay.bin", scratch/"zero-decay-result.bin"
    stream(inp, x, y, score)
    rows, _ = invoke(exe, model, inp, out, columns=24)
    query = rows[0, ages]["feature"][:, :16]
    exact = all(row.tobytes()==query[0].tobytes() for row in query)
    initial_gate = float(rows[0, 0]["confidence"])
    subsequent_gates = int(np.count_nonzero(rows[0, 1:]["confidence"]))
    return dict(ages=ages, exact=exact, initial_gate=initial_gate, subsequent_gates=subsequent_gates,
                passed=exact and initial_gate==1 and subsequent_gates==0)


def preflight(exe, scratch):
    torch.manual_seed(5520)
    model = scratch / "random-v3.ftbin"
    export(PredDelta(), model)
    step, _, _ = candidate_parity(exe, model, generate(9814, 3, 513, ood=True, anchor=True), scratch,
                                  columns=24)
    stream_data = generate(45059, 1, LIVE, live=True)
    learn, rows, state = candidate_parity(exe, model, stream_data, scratch, live=True)
    growth = growth_continuity(exe, model, scratch, stream_data, rows, state)
    audit = json.loads((RUN / "raw_sensor_tracking_audit.json").read_text(encoding="utf-8"))
    shortcut = all(min(r["tracking"]["ratios"])>=3 and
                   abs(r["shortcuts"]["exact_anchor_frame_accuracy"]-.0625)<.02
                   for r in audit["eval"].values())
    ledger = {kind: sum(mac_terms(columns)[kind].values())
              for kind, columns in MATCHED_COLUMNS.items()}
    main = [ledger[k] for k in PROTOCOLS["A"] if k!=7]
    spread = max(main)/min(main)-1
    comparable = min(main)>=10000 and max(main)<=10800 and spread<=.05
    baseline = {}
    for kind in (0, 4, 5, 6, 7):
        path = scratch / "random-v2.ftbin"
        export_ftbin(Model(kind), path)
        baseline[NAMES[kind]] = baseline_parity(exe, path, generate(9824, 1, 192), scratch, 16)
    scan = check_scan()
    decay = check_zero_decay(exe, model, scratch)
    stable = len(growth)==2 and all(g["prefix_bit_identical"] and g["error"]==0 for g in growth)
    return dict(passed=all((step["passed"], learn["passed"], shortcut, comparable, stable, scan["passed"],
                            decay["passed"],
                            all(v["passed"] for v in baseline.values()))),
                macs={NAMES[k]: v for k, v in ledger.items()}, spread=spread,
                matched_columns={NAMES[k]: c for k, c in MATCHED_COLUMNS.items()},
                shortcut=shortcut, scan=scan, zero_decay=decay, step=step, step_and_learn=learn,
                baseline=baseline, growth=growth, allocated=state["allocated"], freeze=state["freeze"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    exe = build()
    with tempfile.TemporaryDirectory(prefix="agtc-v3-parity-") as tmp:
        scratch = Path(tmp)
        if not args.trained:
            result = preflight(exe, scratch)
            write_json(RUN / "pretraining_gate.json", result)
            print(json.dumps(result), flush=True)
            raise SystemExit(0 if result["passed"] else 1)
        all_passed = True
        for seed in args.seeds:
            result = {}
            data = generate(98400+seed, 3, 513, ood=True, anchor=True)
            live = generate(45060+seed, 1, LIVE, live=True)
            for protocol, kinds in PROTOCOLS.items():
                for kind in kinds:
                    path = path_for(protocol, seed, kind) / "stage0.ftbin"
                    if not path.exists():
                        raise FileNotFoundError(path)
                    label = f"{protocol}/{NAMES[kind]}"
                    if kind==3:
                        step, _, _ = candidate_parity(exe, path, data, scratch, columns=24)
                        learning, _, _ = candidate_parity(exe, path, live, scratch, live=True)
                        result[label] = {"step": step, "step_and_learn": learning}
                    else:
                        result[label] = {"step": baseline_parity(exe, path, data, scratch, 24 if kind==0 else 16)}
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    for case in result[label].values():
                        case.update(seed=seed, checkpoint_sha256=digest)
                    all_passed &= all(v["passed"] for v in result[label].values())
            write_json(RUN / f"trained_parity_seed{seed}.json", result)
        raise SystemExit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
