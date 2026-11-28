"""Render the paired scorecard as a standalone PNG."""

import matplotlib.pyplot as plt
import numpy as np

from v25_report import FAMILIES, METRICS, PRIOR, SEEDS, V2, scores, tours
from v25_run import FIXED, HERE


SHORT = ("FreeTopo", "TBNet v1", "Clean", "v2", "v2.5", "Mamba", "Transformer", "GRU")
COLORS = ("#8f6f5c", "#9b88b2", "#6fa18f", "#5484ab", "#b23a43", "#21746c", "#555278", "#707983")
ACTION_NAMES = ("Noop", "Left", "Main", "Right")
ACTION_COLORS = ("#697888", "#a94735", "#437983", "#6b4ba0")


def task_axes(fig, grid, data):
    points = np.arange(len(FAMILIES))
    for idx, (task, outcome, label, _) in enumerate(METRICS):
        ax = fig.add_subplot(grid[idx // 4, idx % 4])
        means = []
        for loc, family, color in zip(points, FAMILIES, COLORS, strict=True):
            values = scores(data, task, outcome, family)
            means.append(values.mean() if len(values) else np.nan)
            if not len(values):
                continue
            ax.scatter(np.full_like(values, loc), values, s=23, color=color, alpha=.30, zorder=2)
            ax.scatter(loc, values.mean(), s=55 if family == V2 else 34, color=color,
                       marker="D" if family == V2 else "o", zorder=3)
        ax.plot(points[:5], means[:5], color="#9d8b8c", alpha=.60, lw=1.35, zorder=1)
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold")
        ax.set_xticks(points, SHORT, rotation=34, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=.24)
        ax.margins(x=.10)
        if np.ptp(np.asarray(means)[np.isfinite(means)]) > 10:
            ax.set_ylabel("Episodic return")


def frozen_axes(fig, grid, data, result):
    tour_ax = fig.add_subplot(grid[2, :2])
    for family, short, color in zip(FAMILIES, SHORT, COLORS, strict=True):
        returned = tours(data, family)
        emphasized = family in (V2, PRIOR, "CausalTransformer")
        tour_ax.plot(range(5), [*returned.mean(0), returned.mean()], label=short, color=color,
                     lw=2.3 if emphasized else 1.1, ls="-" if emphasized else "--",
                     alpha=1. if emphasized else .63, marker="D" if family == V2 else "o", ms=4)
    tour_ax.axhline(0, color="#9eaab3", lw=.8)
    tour_ax.set_xticks(range(5), ["R0", "R1", "R2", "R3", "Macro"])
    tour_ax.set_ylabel("Episodic return")
    tour_ax.set_title("Frozen return tour", loc="left", fontsize=12, fontweight="bold")
    tour_ax.legend(frameon=False, ncol=4, loc="lower center", fontsize=8)

    share_ax = fig.add_subplot(grid[2, 2])
    prior = [r[3][3] / sum(r[3]) for r in data["v2_frozen_bank_ticks"]]
    current = [r["returned"][3]["bank_share"][3] for r in data["tours"][V2]]
    share_ax.bar(np.array(SEEDS) - .17, prior, .32, color=COLORS[3], label="v2")
    share_ax.bar(np.array(SEEDS) + .17, current, .32, color=COLORS[4], label="v2.5")
    share_ax.axhline(.75, ls="--", lw=1, color="#647584")
    share_ax.set(xticks=SEEDS, xlabel="Training seed", ylim=(0, 1.04))
    share_ax.set_yticks([0, .25, .50, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    share_ax.set_title("Frozen R3 time routed to B3", loc="left", fontsize=12, fontweight="bold")
    share_ax.legend(frameon=False, loc="upper right")

    pareto = fig.add_subplot(grid[2, 3])
    for family, outcome, color, label in (
        (V2, "policy_macs", COLORS[4], "v2.5"), (FIXED, "dense_macs", COLORS[3], "FixedDense"),
    ):
        xs = np.asarray(result[outcome]) / 1000
        ys = scores(data, "lunar", "nominal", family)
        pareto.scatter(xs, ys, s=30, edgecolor=color, facecolor="none", alpha=.70)
        pareto.scatter(xs.mean(), ys.mean(), s=65, marker="D", color=color, label=label)
    pareto.axhline(155., ls="--", lw=1, color="#647584")
    pareto.set(xlabel="Effective kMACs / policy tick", ylabel="Lunar return")
    pareto.set_title("Sparse vs. dense ablation", loc="left", fontsize=12, fontweight="bold")
    pareto.legend(frameon=False, fontsize=8)


def detection_axes(fig, grid, data):
    residual = fig.add_subplot(grid[3, :2])
    trace = [row["detector_trace"] for row in data["tours"][V2]]
    updates = np.asarray([r["update"] for r in trace[0]])
    all_scores = np.asarray([[r["nominal_score"] for r in seed] for seed in trace])
    evidence = np.asarray([[r["evidence"] for r in seed] for seed in trace])
    for i, (action, color) in enumerate(zip(ACTION_NAMES, ACTION_COLORS, strict=True)):
        samples = np.ma.masked_where(evidence[:, :, i] < .9, all_scores[:, :, i])
        residual.plot(updates, np.ma.median(samples, axis=0), label=action, color=color, lw=1.45)
    residual.axhline(1, color="#647584", lw=1, ls="--")
    residual.axvline(384.5, color="#1c3449", lw=1, ls=":")
    residual.set(xlabel="PPO update", ylabel="Normalized R0 mismatch (median across seeds)")
    residual.set_yscale("symlog", linthresh=1)
    residual.set_title("Action-conditioned novelty around the R3 boundary", loc="left", fontsize=12,
                       fontweight="bold")
    residual.legend(frameon=False, ncol=4, loc="upper left")

    timing = fig.add_subplot(grid[3, 2:])
    archived = data["v2_r3_recruitment"]
    timing.axvspan(388, 405, alpha=.20, color="#66a392", label="R3 timing target")
    timing.axvline(384.5, color="#1c3449", lw=1, ls=":")
    for s, row in zip(SEEDS, data["tours"][V2], strict=True):
        timing.scatter(archived[s], s, s=42, fc=COLORS[3], label="v2 R3" if s == 0 else None)
        for event in row["recruitment"]:
            if event["update"] < 375:
                continue
            r3 = event["regime"] == 3
            legend = "v2.5 R3" if r3 and s == 1 else "v2.5 late R2" if not r3 and s == 0 else None
            timing.scatter(event["update"], s, s=66, color=COLORS[4], marker="D" if r3 else "x", label=legend)
            timing.annotate(str(event["update"]), (event["update"], s), xytext=(0, 10), textcoords="offset points",
                            ha="center", fontsize=8)
    timing.set(yticks=SEEDS, ylabel="Training seed", xlabel="PPO update", xlim=(375, 480), ylim=(-.5, 2.5))
    timing.set_title("Recruitment timing at R3 entry", loc="left", fontsize=12, fontweight="bold")
    timing.legend(frameon=False, loc="lower right", fontsize=8)


def scorecard(data, result):
    plt.rcParams.update({"text.color": "#172b3d", "axes.labelcolor": "#172b3d", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#a5aeb9", "font.size": 9})
    fig = plt.figure(figsize=(17, 12.5), layout="constrained", facecolor="#f5f7fa")
    grid = fig.add_gridspec(4, 4, height_ratios=(1., 1., 1.15, 1.1))
    verdict = "GO" if result["go"] else "NO-GO"
    fig.suptitle(f"TBNet-v2.5 paired benchmark  |  {verdict}\n"
                 "22/40 recurrent edges · unified RMS floor 0.10 · seeds 0–2 · 32 held-out episodes each",
                 fontsize=18, fontweight="bold", x=.025, ha="left")
    task_axes(fig, grid, data)
    frozen_axes(fig, grid, data, result)
    detection_axes(fig, grid, data)
    fig.savefig(HERE / "thousand_brains_v2_5_results.png", dpi=145)
    plt.close(fig)
