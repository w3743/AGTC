"""Validate formal artifacts and render the technical report and figures."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np

NAMES = ("EdgeSelfGen-Scale", "EdgeSelfGen-NoPredCode", "StaticSparse-Fixed16",
         "Blind-Gated MambaSSM", "CausalTransformer")
SHORT = ("Scale", "NoPredCode", "Static16", "Mamba", "Transformer")
FAULTS = ("Nominal", "Glare", "Mud", "Freeze")
SIZES = (16, 20, 24, 28, 32)


def load(root, file):
    return json.loads((root / f"{file}.json").read_text(encoding="utf-8-sig"))


def stats(items, scale=1., decimals=3):
    values = np.asarray(items) * scale
    return f"{values.mean():.{decimals}f} ± {values.std(ddof=1):.{decimals}f}"


def table(lines, headers, rows):
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + " --- |" * len(headers))
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def topology(root):
    tests, taus = [], []
    for seed in range(3):
        t = np.load(root / f"topology_s{seed}_m0.npz")
        p = t["projection"].astype(float)
        normalized = p / np.linalg.norm(p, axis=-1, keepdims=True)
        score1 = abs(normalized @ normalized.transpose(0, 2, 1))
        memory = np.linalg.norm(p[:, :, 18:44], axis=-1)
        track = np.linalg.norm(p[:, :, :18], axis=-1)
        preference = memory / (memory + track)
        score2 = 1. - abs(preference[:, :, None] - preference[:, None, :])
        source, target = t["edges"] // 56, t["edges"] % 56
        weight = abs(t["edge_weights"]).astype(float)
        weight /= weight.sum()
        cols = np.arange(16)[:, None]
        rng = np.random.default_rng(576839 + 87371 * seed)
        randomized_sources = rng.random((4096, 16, 56)).argsort(axis=-1)[:, cols, source]
        for name, score in (("Projection alignment", score1), ("Modality preference alignment", score2)):
            observed = float(np.sum(score[cols, source, target] * weight))
            null = np.sum(score[cols, randomized_sources, target] * weight, axis=(1, 2))
            p_value = float((1 + (null >= observed).sum()) / (1 + len(null)))
            tests.append({"seed": seed, "statistic": name, "observed": observed,
                          "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)), "p": p_value})
        taus.append({"seed": seed, "fast_initial_median": float(np.median(t["initial_tau"][:15])),
                     "fast_final_median": float(np.median(t["tau"][:15])),
                     "slow_initial": float(.998 + .0019 * t["initial_tau"][15]),
                     "slow_final": float(.998 + .0019 * t["tau"][15]),
                     "slow_during_write": float(t["write"][15])})
    running = 0.
    for rank, result in enumerate(sorted(tests, key=lambda d: d["p"])):
        running = max(running, (len(tests) - rank) * result["p"])
        result["holm_p"] = min(1., running)
    return {"draws_per_test": 4096, "tests": tests, "timescales": taus}


def load_timing(root, platform, rows, *, repeats_only=False):
    pools = {}
    assert len(rows) == (6 if repeats_only else 15)
    for row in rows:
        seed, kind = row["seed"], row["model"]
        values = np.fromfile(root / f"timing_{platform}_s{seed}_m{kind}.ns", dtype="<u4")
        cursor = 0
        for cell in row["cells"]:
            n = cell["samples"]
            assert n == 3 * 16384
            x = values[cursor:cursor + n]
            assert n == len(x)
            cursor += n
            ordered = np.sort(x)
            assert [int(ordered[(p * n + 99) // 100 - 1]) for p in (50, 95, 99, 100)] == [
                cell[k] for k in ("p50_ns", "p95_ns", "p99_ns", "max_ns")
            ]
            key = (kind, cell["columns"], cell["operation"])
            pools.setdefault(key, []).append((cell["bytes"], x))
        assert cursor == len(values)
    summary = {}
    for key, parts in pools.items():
        assert len(parts) == 3
        assert len({p[0] for p in parts}) == 1
        x = np.sort(np.concatenate([p[1] for p in parts]))
        summary[key] = {"bytes": parts[0][0], "samples": len(x)}
        n = len(x)
        for p in (50, 95, 99, 100):
            summary[key]["max" if p == 100 else f"p{p}"] = float(x[(p * n + 99) // 100 - 1] / 1000.)
    return summary


def timing_spreads(timing):
    spreads = {}
    for platform, values in timing.items():
        for operation in ("step", "step_and_learn"):
            base = values[0, 16, operation]
            spreads[platform, operation] = {
                p: max(abs(values[0, n, operation][p] / base[p] - 1) for n in SIZES) for p in ("p50", "p99")
            }
    return spreads


def series(ood, kind, fault, field, view="full"):
    return [ood[s, kind, fault][view][field] for s in range(3)]


def strict(ood, kind, field):
    return [mean(ood[s, kind, f]["full"][field] for f in (1, 2, 3)) for s in range(3)]


def by_regime(trial, key):
    return {x["regime"]: x for x in trial[key]}


def draw_figure(path, life, ood, timing, nonvisual):
    os.environ["MPLCONFIGDIR"] = str((path.parent / "edge_scale_v1_mplconfig").resolve())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = ("#14796F", "#CE6647", "#767982", "#376CB1", "#855F98")
    marks = ("o", "s", "^", "D", "v")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#9AA4AE", "axes.labelcolor": "#23343E",
        "xtick.color": "#23343E", "ytick.color": "#23343E", "text.color": "#162A37",
        "hatch.linewidth": .7, "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.8), layout="constrained")
    fig.suptitle("EdgeSelfGen-Scale  |  Five-regime lifetime and nominal-only OOD", fontsize=17,
                 fontweight="bold", x=.02, ha="left")
    a, b, c, d = axes.ravel()
    a.set_title("A   Immediate return recall", loc="left", fontweight="bold")
    for m, (name, color, mark) in enumerate(zip(SHORT, colors, marks)):
        q = np.array([[by_regime(life[s, m], "tour")[r]["early"]["recall"]
                       for r in range(5)] for s in range(3)])
        a.errorbar(np.arange(5) + (m - 2) * .025, q.mean(0), q.std(0, ddof=1),
                   color=color, marker=mark, markersize=5, linewidth=1.5, capsize=2, label=name,
                   zorder=9 - m)
    a.set(xticks=np.arange(5), xticklabels=["Nominal", "Regime 1", "Regime 2", "Regime 3", "Regime 4"],
          ylabel="Accuracy, first 20% of visit", ylim=(0, 1.07))
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(loc="lower left", ncol=2, frameon=False, fontsize=8)

    b.set_title("B   Tracking under combined sensor faults", loc="left", fontweight="bold")
    for m, color in enumerate(colors):
        vals = strict(ood, m, "rmse")
        b.bar(m + .17, mean(vals), width=.32, color=color, yerr=stdev(vals), capsize=3,
              error_kw={"linewidth": 1.1})
        vals = series(ood, m, 0, "rmse")
        b.bar(m - .17, mean(vals), width=.27, color="white", edgecolor=color, hatch="///",
              yerr=stdev(vals), capsize=3, error_kw={"linewidth": 1.1})
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(facecolor="white", edgecolor="#555555", hatch="///", label="Nominal"),
                      Patch(facecolor="#555555", label="Strict OOD mean")], frameon=False, loc="upper left")
    b.set(xticks=np.arange(5), xticklabels=SHORT, ylabel="Tracking RMSE (simulation units)")

    c.set_title("C   Memory written and queried during visual faults", loc="left", fontweight="bold")
    for m, (color, mark) in enumerate(zip(colors, marks)):
        vals = np.array([[nonvisual[s, m, f]["recall"] for f in (1, 2, 3)] for s in range(3)])
        c.errorbar(np.arange(3) + (m - 2) * .09, vals.mean(0), vals.std(0, ddof=1),
                   color=color, marker=mark, markersize=5, linewidth=1.4, capsize=2)
    c.set(xticks=np.arange(3), xticklabels=FAULTS[1:], ylabel="Delayed recall", ylim=(0., 1.06))
    c.yaxis.set_major_formatter(PercentFormatter(1))

    d.set_title("D   CPU tail latency as the pool grows", loc="left", fontweight="bold")
    for platform, label, color in (("x86", "x86-64", "#14796F"), ("arm", "WSL2 ARM64", "#8A5142")):
        for operation, style in (("step", "--"), ("step_and_learn", "-")):
            p99 = [timing[platform][0, n, operation]["p99"] for n in SIZES]
            p50 = [timing[platform][0, n, operation]["p50"] for n in SIZES]
            d.plot(SIZES, p99, linestyle=style, marker="o", markersize=4, color=color, label=f"{label} · {operation}")
            d.plot(SIZES, p50, linestyle=style, linewidth=.9, alpha=.4, color=color)
    d.set(xticks=SIZES, xlabel="Resident columns (3 active)", ylabel="Elapsed time per tick (µs)", ylim=(0, 17))
    footprint = d.twinx()
    size_line, = footprint.plot(SIZES, [timing["x86"][0, n, "step"]["bytes"] / 1000 for n in SIZES],
                                color="#5F6871", linewidth=1.1, linestyle=":", label="Model bytes")
    footprint.set(ylabel="Resident footprint (kB)", ylim=(180, 500), yticks=[200, 300, 400, 500])
    handles, labels = d.get_legend_handles_labels()
    d.legend([*handles, size_line], [*labels, "Model bytes"], loc="upper left",
             frameon=False, fontsize=7.8, ncol=2, title="p99 bold, p50 light", title_fontsize=8.5)
    for axis in axes.ravel():
        axis.grid(axis="y", alpha=.24, linewidth=.8)
        axis.set_axisbelow(True)
    fig.text(0.02, -.012, "Seeds 0–2. Error bars show sample SD. Latency percentiles pool 147,456 measured calls per cell.",
             fontsize=8, color="#495866")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.20, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-figure", action="store_true")
    args = p.parse_args()
    root = args.raw
    gate, train = (load(root, name) for name in ("gate", "training"))
    assert gate["pass"] and len(gate["cases"]) == 75 and train["curriculum"] is False
    life = {(a["seed"], a["model"]): a for a in load(root, "lifetime")}
    ood = {(a["seed"], a["model"], a["fault"]): a for a in load(root, "ood")}
    nonvisual = {(a["seed"], a["model"], a["fault"]): a for a in load(root, "nonvisual")}
    lesions = {(a["seed"], a["fault"], a["lesion"]): a["full"] for a in load(root, "lesions")}
    rewires = load(root, "rewires")
    assert len(life) == 15 and len(ood) == 60 and len(nonvisual) == 45 and len(lesions) == 12 and len(rewires) == 72
    for s in range(3):
        orders = [[t["regime"] for t in life[s, m]["tour"]] for m in range(5)]
        assert all(sorted(x) == list(range(5)) and x == orders[0] for x in orders)
        for m in range(5):
            for r in range(5):
                ref = by_regime(life[s, 0], "tour")[r]
                actual = by_regime(life[s, m], "tour")[r]
                assert ref["ticks"] == actual["ticks"] and ref["early"]["queries"] == actual["early"]["queries"]
    timing = {platform: load_timing(root, platform, load(root, platform)) for platform in ("x86", "arm")}
    retest = {platform: load_timing(root, f"{platform}_repeat", load(root, f"{platform}_repeat"), repeats_only=True)
              for platform in ("x86", "arm")}
    diagnostics = {(x["seed"], x["coverage_policy"]): x for x in load(root, "coverage_audit")}
    assert len(diagnostics) == 12
    for seed in range(3):
        fixed = diagnostics[seed, False]
        for event in fixed["tour"]:
            assert event["early"] == by_regime(life[seed, 0], "tour")[event["regime"]]["early"]
    top = topology(root)
    (root / "topology_null.json").write_text(json.dumps(top, indent=2), encoding="utf-8")
    cases = gate["cases"]
    fp32 = {k: max(c[operation][k] for c in cases for operation in ("step", "online"))
            for k in ("y", "z", "w", "p", "c")}
    gate_grow = sum(len(g["transitions"]) for g in gate["growth"])
    trained_grow = [g["jump"] for s in range(3) for m in (0, 1)
                    for g in load(root, f"train_s{s}_m{m}")["devgrow"]]
    frozen = {m: sum(len(life[s, m]["groups"]) == 5 and all(
        x["frozen_bytes_equal"] and x["frozen_at"] > 0 for x in life[s, m]["groups"]) for s in range(3))
        for m in (0, 1)}
    complete = {m: sum([x["columns"] for x in life[s, m]["acquisition"]] == list(SIZES) for s in range(3))
                for m in (0, 1)}
    tracking = {m: strict(ood, m, "rmse") for m in range(5)}
    recall = {m: strict(ood, m, "recall") for m in range(5)}
    nominal = {m: series(ood, m, 0, "recall") for m in range(5)}
    comparison = {m: {"tracking_ratio": mean(tracking[0]) / mean(tracking[m]) - 1,
                      "tracking_wins": sum(a < b for a, b in zip(tracking[0], tracking[m])),
                      "memory_difference": mean(recall[0]) - mean(recall[m]),
                      "memory_wins": sum(a > b for a, b in zip(recall[0], recall[m])),
                      "nominal_difference": mean(nominal[0]) - mean(nominal[m])} for m in (1, 3)}
    spreads, repeat_spreads = timing_spreads(timing), timing_spreads(retest)
    result = [
        "# EdgeSelfGen-Scale | Five-regime lifetime and strict OOD",
        "",
        f"Scale expanded through **16 → 20 → 24 → 28 → 32** on **{complete[0]}/3** seeds. "
        f"All five learned groups stayed byte-identical from freeze to the end of the tour in **{frozen[0]}/3** seeds.",
        f"Strict OOD tracking RMSE changed **{comparison[1]['tracking_ratio']:+.1%}** versus NoPredCode "
        f"and **{comparison[3]['tracking_ratio']:+.1%}** versus Mamba. Strict OOD memory changed "
        f"**{comparison[1]['memory_difference'] * 100:+.2f} pp** and **{comparison[3]['memory_difference'] * 100:+.2f} pp**, respectively.",
        "The original freeze policy left a missing class in Regime 4 on two seeds. Timing repeated with the same executable showed variable host tails.",
        "",
        "![Early lifetime recall, OOD tracking and memory, and CPU latency](edge_scale_v1_results.png)",
        "",
        "## Five-regime lifetime return tour",
        "",
        "Each cell reports recall in percent / two-coordinate tracking RMSE (simulation units), mean ± sample SD over seeds 0–2. "
        "The first 20% is counted from each actual boundary, including inherited state, routing delay and any already scheduled query. "
        "The visit order is independently shuffled per seed and paired across models.",
        "",
    ]
    for key, segment, heading in (("tour", "early", "First 20% of each feedback-free return"),
                                  ("acquisition", "late", "Last 20% of acquisition, before returning")):
        result += [f"### {heading}", ""]
        rows = []
        for m in range(5):
            cells = []
            recall_macro, rmse_macro = np.zeros(3), np.zeros(3)
            for r in range(5):
                vals = [by_regime(life[s, m], key)[r][segment] for s in range(3)]
                acc, rmse = ([x[k] for x in vals] for k in ("recall", "rmse"))
                cells.append(f"{stats(acc, 100., 2)} / {stats(rmse, 1., 4)}")
                recall_macro += np.asarray(acc) / 5
                rmse_macro += np.asarray(rmse) / 5
            rows.append([NAMES[m], *cells, f"{stats(recall_macro, 100., 2)} / {stats(rmse_macro, 1., 4)}"])
        table(result, ["Model", "Nominal", "Regime 1", "Regime 2", "Regime 3", "Regime 4", "Macro mean"], rows)
    result += [
        "### Growth, freeze and revisit routing",
        "",
        "Growth ticks are global, with 0 denoting the initial group. The delay array is the first correct prototype selection on each visit in tour order. "
        "Contended or boundary queries can still miss even when every frozen byte matches. The byte comparison includes checkpoint weights, sparse topology, "
        "learned class centers, RLS covariance and coefficients, sample counts and routing prototypes. Transient recurrent state continues to evolve online.",
        "",
    ]
    rows = []
    for m in (0, 1):
        for s in range(3):
            trial = life[s, m]
            rows.append([SHORT[m], s, ", ".join(str(a["regime"]) for a in trial["tour"]),
                         ", ".join(str(a["start"]) for a in trial["groups"]),
                         ", ".join(str(a["frozen_at"]) for a in trial["groups"]),
                         sum(a["frozen_bytes_equal"] for a in trial["groups"]),
                         ", ".join(str(a["first_correct_group_tick"]) for a in trial["tour"])])
    table(result, ["Model", "Seed", "Return order", "Group starts", "Freeze ticks", "Groups byte-equal", "Ticks to select"], rows)
    result += [
        "One C++20 world and runtime run continuously through acquisition and the tour. "
        "The world changes gain, equilibrium bias, coupling and drag along with the eight-class rule. "
        "The cue codebooks have pairwise cosine 0.45 for the same latent pattern across regimes, followed by remapping by 3r modulo 8. "
        "Common orthogonal transforms mix cues across nonvisual and visual channels. There is no explicit regime field or runtime phase input. "
        "The write marker is an observable common to all models. Feedback carries continuous truth and a memory label only when queried, and is consumed after that tick's output. "
        "There is no online BPTT, old-data replay, or reset between regimes. The evaluator withholds all feedback throughout the return tour.",
        "",
        "Both expandable models admit groups from a 96-tick sustained novelty test on causal prototype distances. "
        "Each frozen group has a separate readout. The context vector uses the current physical sensor position and drive modalities with an EWMA, "
        "and five fixed slots compete by squared distance. After 4,100 accepted feedback ticks each group freezes. "
        "New groups allocate three fast candidates and one slow anchor copied from the nominal trained pool. "
        "Two fast columns and the anchor are evaluated each tick. All five architectures reuse the same normalized class-center update and diagonal RLS. "
        "The fixed baselines keep adapting a single bank during acquisition.",
        "",
        "### Follow-up on missing class coverage",
        "",
        "On streams 0 and 2, the Regime 4 group froze with zero examples for class 4. Each stream supplied two class-4 labels after freeze. "
        "The all-centers-ready gate disabled the complete class-center readout and the nominal classifier remained active. "
        "This preserved the learned bytes and left the rule undertrained when frozen.",
        "",
        "In a native post-hoc sensitivity test, the same frozen backbone, online learner and task ran with a freeze condition requiring "
        "at least 4,100 accepted ticks and one labeled example of each class. This condition uses only feedback already received. "
        "The comparison includes a second set of independently seeded lifetime streams. The original trial above uses the fixed-credit policy.",
        "",
    ]
    table(result, ["Checkpoint / stream", "Regime 4 recall at fixed freeze", "Regime 4 recall with coverage",
                   "Macro recall fixed → coverage", "Frozen groups fixed → coverage"], [
        [f"{diagnostics[s, False]['checkpoint_seed']} / {s}",
         *[f"{by_regime(diagnostics[s, a], 'tour')[4]['early']['recall']:.2%}" for a in (False, True)],
         " → ".join(f"{mean(x['early']['recall'] for x in diagnostics[s, a]['tour']):.2%}" for a in (False, True)),
         " → ".join(str(diagnostics[s, a]["frozen_groups"]) for a in (False, True))]
        for s in (0, 1, 2, 10, 11, 12)
    ])
    result += [
        "The three fresh streams already covered all classes by the fixed-credit freeze. "
        "A rarer or absent class can keep the coverage-aware group open and delay further growth.",
        "",
        "## Strict nominal-only OOD",
        "",
        "All five models saw nominal dynamics, 10% sensor dropout and Gaussian noise (σ = 0.038) during training and native nominal calibration. "
        "There was no elevated-dropout training or OOD checkpoint selection. Calibration uses an independent 4,100-tick nominal stream "
        "and precedes each frozen evaluation. Three OOD cohorts combine 35% dropout, additive ±7 impulses on 5% of unfrozen sensor slots, "
        "and 120-tick holds on four physical sensor channels. They differ in the visual fault. Visual freeze holds 13 additional channels. "
        "The clean latent state and query schedule are paired across cohorts.",
        "",
    ]
    rows = []
    for m in range(5):
        rows.append([NAMES[m], stats(nominal[m], 100., 2), stats(series(ood, m, 0, "rmse"), decimals=4),
                     stats(recall[m], 100., 2), stats(tracking[m], decimals=4),
                     *[stats(series(ood, m, f, "rmse"), decimals=4) for f in (1, 2, 3)]])
    table(result, ["Model", "Nominal recall %", "Nominal RMSE", "OOD recall %", "OOD RMSE",
                   "Glare RMSE", "Mud RMSE", "Freeze RMSE"], rows)
    rows = []
    for f in (1, 2, 3):
        a = [ood[s, 0, f] for s in range(3)]
        unfrozen = sum(x["sensor_slots"] - x["frozen_slots"] for x in a)
        rows.append([FAULTS[f], f"{sum(x['dropout_draws'] for x in a) / unfrozen:.2%}",
                     f"{sum(x['impulse_draws'] for x in a) / unfrozen:.2%}",
                     f"{sum(x['frozen_slots'] for x in a):,}", sum(nonvisual[s, 0, f]["queries"] for s in range(3))])
    table(result, ["Cohort", "Realized dropout", "Realized impulses", "Frozen sensor ticks", "Strict in-fault queries"], rows)
    table(result, ["PredCode paired comparison", "Tracking change", "Seed tracking wins", "Recall change",
                   "Seed recall wins", "Nominal recall change"], [
        [NAMES[m], f"{v['tracking_ratio']:+.1%}", f"{v['tracking_wins']}/3",
         f"{100 * v['memory_difference']:+.2f} pp", f"{v['memory_wins']}/3",
         f"{100 * v['nominal_difference']:+.2f} pp"] for m, v in comparison.items()
    ])
    result += [
        "The following recall cohorts keep both the write and the query inside the visual impairment. "
        "Under glare and mud the camera stream remains nonzero but independent of class. In the freeze cohort, "
        "the camera is held before the write and remains held at the query. The memory payload is available through the noisy nonvisual channels.",
        "",
    ]
    table(result, ["Model", "Glare recall %", "Mud recall %", "Camera frozen across write and query %"], [
        [NAMES[m], *[stats([nonvisual[s, m, f]["recall"] for s in range(3)], 100., 2) for f in (1, 2, 3)]]
        for m in range(5)
    ])
    result += [
        "## Constant active compute and two-platform CPU latency",
        "",
        "Both binaries use C++20 and `-O3 -march=native -ffp-contract=off`. "
        "x86-64 is the Intel Core Ultra 9 275HX 5070 Ti host with MSYS2 g++ 16.2. "
        "ARM64 is WSL2 on NVIDIA N1X, g++ 15.2, single benchmark process pinned to vCPU 0 (Cortex-X925), CPU only. "
        "The matched workload exercises the same nominal route at each pool size with all allocated prototype slots eligible. "
        "Input generation and file I/O are outside each timed call. Warmup is 4,096 calls, then 16,384 calls × three repetitions × three seeds per cell. "
        "For the learning timing the selected bank remains open and applies RLS each tick and class-center updates at queries. "
        "Percentiles are nearest rank over pooled per-call nanoseconds. Model footprint is `sizeof` plus the actual owned dynamic object bytes. "
        "It includes five reserved group readouts and the separately allocated resident column blocks. "
        "Allocator, executable, process and temporary measurement storage are excluded from that footprint.",
        "",
    ]
    for m in (0, 1):
        result += [f"### {NAMES[m]}", ""]
        rows = []
        for platform in ("x86", "arm"):
            for size in SIZES:
                pair = [timing[platform][m, size, op] for op in ("step", "step_and_learn")]
                fmt = lambda cell: " / ".join(f"{cell[k]:.3f}" for k in ("p50", "p95", "p99", "max"))
                rows.append([platform, size, f"{pair[0]['bytes']:,}", fmt(pair[0]), fmt(pair[1])])
        table(result, ["Platform", "Columns", "Bytes", "step in µs (p50 / p95 / p99 / max)",
                       "step_and_learn in µs (p50 / p95 / p99 / max)"], rows)
    result += [
        "Constant-scale criterion for the tested range is a maximum deviation from 16 columns of 10% in p50 and 20% in p99. "
        "These are margin checks on observations. Scheduled interruptions, growth allocations and arbitrary model sizes are outside the latency claim.",
        "",
    ]
    table(result, ["Platform", "Operation", "Max p50 deviation", "Max p99 deviation", "Within both margins"], [
        [platform, op, f"{v['p50']:.1%}", f"{v['p99']:.1%}", "Yes" if v["p50"] <= .10 and v["p99"] <= .20 else "No"]
        for (platform, op), v in spreads.items()
    ])
    result += [
        "A second measurement uses the same binaries, checkpoints and timed frames in reverse seed/model order. "
        "The original series remains the plotted result. The repeated p99 series and maximum deviations quantify tail repeatability.",
        "",
    ]
    table(result, ["Platform", "Operation", "p99 µs at 16 / 20 / 24 / 28 / 32",
                   "Repeat max p50 deviation", "Repeat max p99 deviation", "Within both margins"], [
        [platform, op, " / ".join(f"{retest[platform][0, n, op]['p99']:.3f}" for n in SIZES),
         f"{v['p50']:.1%}", f"{v['p99']:.1%}", "Yes" if v["p50"] <= .10 and v["p99"] <= .20 else "No"]
        for (platform, op), v in repeat_spreads.items()
    ])
    table(result, ["Model", "Forward MAC budget", "x86 step / learn p99 µs", "ARM step / learn p99 µs",
                   "x86 / ARM bytes"], [
        [NAMES[m], gate["active_forward_mac"][m],
         *[" / ".join(f"{timing[p][m, 16 if m < 3 else 0, op]['p99']:.3f}" for op in ("step", "step_and_learn"))
           for p in ("x86", "arm")],
         " / ".join(f"{timing[p][m, 16 if m < 3 else 0, 'step']['bytes']:,}" for p in ("x86", "arm"))]
        for m in range(5)
    ])
    result += [
        "The MAC budget counts weighted accumulations and the full warmed-up readout, maximum sparse edge work and the longest attention cache. "
        "Scalar comparisons, transcendentals and local feedback updates are timed and excluded from this forward MAC accounting. "
        "Five group comparisons and at most 15 candidate scores bound steady-state routing work. Measured max values are subject to host scheduling.",
        "",
        "## Topology and timescale interventions",
        "",
        "Structural statistics compare weight-magnitude-weighted projection alignment and input-modality preference at edge endpoints. "
        "Each 4,096-draw conditional null permutes source labels independently within each column, preserving the graph under that source relabeling, "
        "the source degree distribution and target degrees. Holm correction covers both statistics across all three seeds. "
        "Developmental edge selection uses projection amplitudes. The structural test measures learned organization relative to this null. "
        "The rewiring intervention directly measures how the task depends on those edges.",
        "",
    ]
    table(result, ["Seed", "Statistic", "Observed", "Null mean ± SD", "Raw p", "Holm p"], [
        [a["seed"], a["statistic"], f"{a['observed']:.5f}", f"{a['null_mean']:.5f} ± {a['null_sd']:.5f}",
         f"{a['p']:.5f}", f"{a['holm_p']:.5f}"] for a in top["tests"]
    ])
    rows = []
    for f in (0, 1):
        deltas = []
        for s in range(3):
            base = ood[s, 0, f]["full"]
            cohort = [x["full"] for x in rewires if x["seed"] == s and x["fault"] == f]
            assert len(cohort) == 12
            deltas.append([mean(x[k] for x in cohort) - base[k] for k in ("recall", "rmse")])
        rows.append([FAULTS[f], stats([x[0] for x in deltas], 100., 2), stats([x[1] for x in deltas], decimals=5)])
    result += [
        "Causal rewiring uses 12 interventions per seed and condition. It recombines source endpoints without duplicate edges, "
        "preserves directed degrees and weights on target stubs, and leaves the native learner frozen after identical calibration.",
        "",
    ]
    table(result, ["Causal rewiring condition", "Recall Δ (pp)", "RMSE Δ"], rows)
    rows = []
    for f in (0, 1):
        fast, slow = [], []
        passes = 0
        for s in range(3):
            base = ood[s, 0, f]["full"]
            fast.append(tuple(lesions[s, f, 1][k] - base[k] for k in ("recall", "rmse")))
            slow.append(tuple(lesions[s, f, 2][k] - base[k] for k in ("recall", "rmse")))
            passes += slow[-1][0] < min(0., fast[-1][0]) and fast[-1][1] > max(0., slow[-1][1])
        rows.append([FAULTS[f], stats([x[0] for x in fast], 100., 2), stats([x[0] for x in slow], 100., 2),
                     stats([x[1] for x in fast], decimals=5), stats([x[1] for x in slow], decimals=5), f"{passes}/3"])
    result += [
        "The lesion removes either all fast contributions or the single slow contribution at readout after the same native calibration. "
        "A seed passes the directional double dissociation when slow removal harms recall more and fast removal harms tracking more, with both focal losses positive.",
        "",
    ]
    table(result, ["Condition", "Fast recall Δ pp", "Slow recall Δ pp", "Fast RMSE Δ", "Slow RMSE Δ",
                   "Directional dissociation"], rows)
    table(result, ["Seed", "Fast median retention initial → final", "Slow hold initial → final", "Slow write final"], [
        [a["seed"], f"{a['fast_initial_median']:.5f} → {a['fast_final_median']:.5f}",
         f"{a['slow_initial']:.7f} → {a['slow_final']:.7f}", f"{a['slow_during_write']:.5f}"] for a in top["timescales"]
    ])
    result += [
        "Fast and slow roles and the long-hold range are priors in this architecture. Learned timescale movement and ablation selectivity "
        "are measured within that prior. Independent emergence of the two roles would require a model initialized without this asymmetry.",
        "",
        "## Verification and scope",
        "",
        f"- All {len(cases)} model × seed × capacity cases passed both native APIs before training. "
        f"Maximum NumPy-reference absolute FP32 error was {fp32['y']:.3g} for predictions, {fp32['z']:.3g} for features, "
        f"{fp32['w']:.3g} for RLS weights, {fp32['p']:.3g} for covariance and {fp32['c']:.3g} for class centers. "
        f"CPU PyTorch versus native frozen-backbone error was at most {max(x['torch_max_error'] for x in cases):.3g}. "
        "Fixed baselines keep their original architecture as comparison capacity changes. ARM64 follows the requested CPU compile-and-benchmark scope.",
        f"- All {gate_grow} resident-pool expansion trials preserved protected-route predictions at exactly 0.0 maximum difference. "
        f"All {len(trained_grow)} checkpoint edge-growth transitions also had maximum jump {max(trained_grow):.1f}. "
        "The zero-jump guarantee applies to incumbent routing and zero-weight added edges. "
        "Actual reassignment to a novel group can change predictions on later ticks.",
        f"- A history-free query-frame probe scored {gate['anti_shortcut']['query_frame_probe_accuracy']:.2%} on "
        f"{gate['anti_shortcut']['query_frame_probe_holdout']} held-out nominal examples (chance 12.5%). "
        f"The world check confirmed aligned latent trajectories and queries, exact visual/physical holds on "
        f"{gate['world']['held_nonzero']:,} nonzero sensor ticks and maximum cue-overlap error {gate['world']['overlap_error']:.3g}.",
        f"- Stage 0 ran with {train['torch']} and CUDA {train['cuda']} on {train['gpu']}, seeds 0–2 serial. "
        f"Each model used {train['steps']} AdamW steps, batch {train['batch']}, and {train['episodes_per_seed']:,} shared nominal episodes per seed. "
        "The native pretraining fixture hashes bind the training launch to the gated source and executable.",
        "- The dynamics are low-dimensional and deliberately separated in equilibrium bias. The router can exploit that separation. "
        "Retention for regimes with indistinguishable sensor statistics, larger group counts and longer delays remains untested. "
        "The fixed robust front-end, redundant sensors and timed write gating encode synthetic-task priors. The compact Mamba uses a selective diagonal SSM in the matched MAC budget.",
        "- The RLS result includes the requested synthetic feedback signal at every acquisition tick. Performance without this supervision, with arbitrary corrupted feedback, "
        "or outside the tested hardware and workloads remains open. Three seeds provide descriptive variation for task metrics.",
        "- Per-call CPU instrumentation records host and benchmark features. Core temperature and dynamic CPU frequency were not available as synchronized data. "
        "WSL shared the host with a separate workload. Raw timing tails can contain OS scheduling and virtualization effects.",
        "- **AGENTS.md** applies. This is offline research with a native C++20 inference and online update path and a separate Python/CUDA offline training path. "
        "There is no vehicle servo workload. **RK3588 real-board validation, resource and thermal measurements, and target deadlines remain pending.**",
        "",
        "## Evidence and reproduction",
        "",
        "The [raw evidence directory](edge_scale_v1_raw/) contains the gating manifest, training provenance, checkpoints, per-seed lifetime and OOD results, "
        "nonvisual scores, lesion and rewire measurements, topology null, raw nanosecond buffers, host context and fit logs. "
        "Build `edge_scale_v1_bench.cpp` with the flags above, run the gate and training scripts in order on the RTX host, "
        "then use `edge_scale_v1_evaluate.py` and the supplemental `edge_scale_v1_nonvisual.cpp` scorer. "
        "Use `edge_scale_v1_arm.ps1` for ARM timing, `edge_scale_v1_retest.ps1` for the repeated measurements and "
        "`edge_scale_v1_coverage.ps1` for the class-coverage sensitivity test. Regenerate this report with `edge_scale_v1_report.py`.",
        "",
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "README.md").write_text("\n".join(result), encoding="utf-8")
    if not args.no_figure:
        draw_figure(args.out / "edge_scale_v1_results.png", life, ood, timing, nonvisual)


if __name__ == "__main__":
    main()
