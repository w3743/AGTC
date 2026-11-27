"""Audit the sealed four-arm two-cue results and render the endpoint plots."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
COLORS = dict(dense="#434f5c", fixed="#207b86", random="#a05a37", gradient="#744293")
LABELS = dict(dense="Dense", fixed="Fixed", random="Weakest / random", gradient="Weakest / gradient")
METRICS = ("joint", "both_original", "per_query", "first_write", "second_write_both", "prefix_both")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assert_metrics(row, reference):
    assert row["targets"] == reference
    targets = np.asarray(reference)
    guesses = np.asarray(row["probabilities"])
    assert guesses.shape == (*targets.shape, 4)
    np.testing.assert_allclose(guesses.sum(-1), 1, atol=1e-6)
    hits = guesses.argmax(-1) == targets
    np.testing.assert_allclose(row["joint"], hits.all(axis=(1, 2)).mean(), atol=1e-7)
    np.testing.assert_allclose(row["both_original"], hits[:, 0].all(axis=1).mean(), atol=1e-7)
    np.testing.assert_allclose(row["per_query"], hits.mean(), atol=1e-7)
    np.testing.assert_allclose(row["per_cue"], hits.all(axis=1).mean(axis=0), atol=1e-7)
    written = np.asarray(row["prefix_predictions"]) == targets[:, :, None, :]
    np.testing.assert_allclose(row["second_write_both"], written[:, :, 1].all(axis=-1).mean(), atol=1e-7)
    np.testing.assert_allclose(row["prefix_both"], written[:, :, 2].all(axis=-1).mean(), atol=1e-7)


def aggregate(rows, selected_gaps):
    return {key: mean([r[key] for r in rows if r["gap"] in selected_gaps]) for key in METRICS}


def summary(root):
    protocol = read(root / "protocol.json")
    training = read(root / "training_index.json")
    train_by_run = {(r["arm"], r["seed"]): r for r in training}
    expected = {(arm, seed) for arm in protocol["arms"] for seed in protocol["seeds"]}
    assert set(train_by_run) == expected and len(training) == len(expected)
    reference = None
    entries = []
    for run in training:
        arm, seed = run["arm"], run["seed"]
        stem = f"{arm}_seed{seed}"
        weights_sha = hashlib.sha256((root / (stem + ".pt")).read_bytes()).hexdigest()
        assert weights_sha == run["weights_sha256"]
        assert run["steps"] == protocol["steps"]
        assert run["active"] == (2304 if arm == "dense" else 768)
        paired_sha = {train_by_run[a, seed]["train_sha256"] for a in protocol["arms"]}
        assert len(paired_sha) == 1
        active_rewire = arm in ("random", "gradient")
        assert [event["step"] for event in run["rewires"]] == (protocol["rewire_steps"] if active_rewire else [])
        for event in run["rewires"]:
            assert event["count"] == len(event["removed"]) == len(event["added"]) == 192
            assert {tuple(x[:2]) for x in event["removed"]} == {tuple(x[:2]) for x in event["added"]}
        sealed = read(root / (stem + ".test.json"))
        baseline, controls = sealed["baseline"], sealed["controls"]
        if reference is None:
            reference = {row["gap"]: row["targets"] for row in baseline}
        assert [c["seed"] for c in controls] == ([] if arm == "dense" else protocol["shuffle_seeds"])
        for rows in [baseline, *(c["scores"] for c in controls)]:
            assert [r["gap"] for r in rows] == protocol["test_gaps"]
            for row in rows:
                assert row["groups"] == protocol["test_groups"] == len(row["targets"])
                assert_metrics(row, reference[row["gap"]])
        primary_gaps = protocol["primary_gaps"]
        entry = dict(arm=arm, seed=seed, training_seconds=run["training_seconds"],
                     primary=aggregate(baseline, primary_gaps),
                     trained=aggregate(baseline, protocol["train_gaps"]),
                     baseline=[{k: row[k] for k in ("gap", *METRICS)} for row in baseline],
                     shuffled=[dict(seed=c["seed"], changed=c["changed"],
                                    primary=aggregate(c["scores"], primary_gaps),
                                    by_gap=[{k: row[k] for k in ("gap", *METRICS)} for row in c["scores"]])
                               for c in controls])
        if controls:
            assert all(c["changed"] >= 192 for c in controls)
            entry["shuffle_drop"] = {key: entry["primary"][key] - mean(c["primary"][key] for c in entry["shuffled"])
                                     for key in METRICS}
        entries.append(entry)
    arm_primary = {arm: {key: mean(r["primary"][key] for r in entries if r["arm"] == arm) for key in METRICS}
                   for arm in protocol["arms"]}
    contrasts = {}
    by_pair = {(r["arm"], r["seed"]): r for r in entries}
    for other in ("dense", "fixed", "random"):
        deltas = [by_pair["gradient", s]["primary"]["joint"] - by_pair[other, s]["primary"]["joint"]
                  for s in protocol["seeds"]]
        contrasts[f"gradient_minus_{other}"] = dict(per_seed=deltas, mean=mean(deltas))
    return dict(protocol=protocol, arm_primary=arm_primary, contrasts=contrasts, runs=entries)


def plot(root, result):
    protocol, entries = result["protocol"], result["runs"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.right": False,
                         "axes.spines.top": False, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.5), constrained_layout=True)
    fig.suptitle("Two independent cues · FreeTopo 16 × 12, fixed K5", fontsize=16, fontweight="bold")
    x = tuple(range(len(protocol["test_gaps"])))
    for (key, title), ax in zip((("joint", "All six answers correct"), ("prefix_both", "Both cues decoded before query")),
                               axes[0], strict=True):
        ax.axvspan(3.5, 7.25, color="#edf0f3", zorder=0)
        for arm in protocol["arms"]:
            ys = np.array([[r[key] for r in row["baseline"]] for row in entries if row["arm"] == arm])
            ax.plot(x, ys.mean(0) * 100, marker="o", linewidth=2.2, color=COLORS[arm],
                    markersize=3, label=LABELS[arm])
            ax.fill_between(x, ys.min(0) * 100, ys.max(0) * 100, color=COLORS[arm], alpha=0.10, linewidth=0)
        ax.set(title=title, xticks=x, xticklabels=protocol["test_gaps"], ylim=(-4, 104),
               xlabel="Delay in tokens (shaded: absent from training)", ylabel="Accuracy (%)")
        ax.grid(axis="y", alpha=0.25)
    axes[0, 1].legend(loc="lower left", frameon=False, fontsize=8)
    ax = axes[1, 0]
    positions = np.arange(len(protocol["arms"]))
    for seed in protocol["seeds"]:
        ys = [100 * next(r["primary"]["joint"] for r in entries if r["seed"] == seed and r["arm"] == arm)
              for arm in protocol["arms"]]
        ax.plot(positions, ys, color="#9ca3af", linewidth=1, alpha=0.7)
        for i, (arm, y) in enumerate(zip(protocol["arms"], ys, strict=True)):
            ax.scatter(i, y, s=29, color=COLORS[arm], zorder=3)
    ax.set(title="Mean joint accuracy at 64–512 tokens", ylabel="Accuracy (%)", ylim=(-4, 104),
           xticks=positions, xticklabels=[LABELS[a].replace(" / ", " /\n") for a in protocol["arms"]])
    ax.grid(axis="y", alpha=0.25)
    ax = axes[1, 1]
    sparse = [a for a in protocol["arms"] if a != "dense"]
    for i, arm in enumerate(sparse):
        arm_rows = [r for r in entries if r["arm"] == arm]
        for shift, row in zip((-.15, 0, .15), arm_rows, strict=True):
            base = row["primary"]["joint"]
            drops = [100 * (base - c["primary"]["joint"]) for c in row["shuffled"]]
            ax.vlines(i + shift, min(drops), max(drops), color=COLORS[arm], alpha=0.6)
            ax.scatter(i + shift, mean(drops), color=COLORS[arm], s=29)
    ax.axhline(0, color="#9ca3af", linewidth=1)
    ax.set(title="Accuracy change after source shuffling", ylabel="Original minus shuffled (percentage points)",
           xticks=np.arange(len(sparse)), xticklabels=[LABELS[a].replace(" / ", " /\n") for a in sparse])
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(root / "twocue_results.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "internal_rewire_twocue_v1")
    args = parser.parse_args()
    result = summary(args.out)
    (args.out / "summary.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    plot(args.out, result)
    print(json.dumps({k: result[k] for k in ("arm_primary", "contrasts")}, indent=2))


if __name__ == "__main__":
    main()
