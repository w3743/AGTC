"""Render the paired experiment from summaries and local Suite A traces."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
V1, V2 = "MemoryCurve-v1", "MemoryCurve-v2"
ARMS = ("None", "NaiveTTL-Short", "NaiveTTL-Long", V1, V2)
COLORS = dict(zip(ARMS, ("#697985", "#aab7bb", "#7a8fbc", "#a7673e", "#006f70"), strict=True))
INK, GRID = "#21343b", "#dce5e6"


def read(name):
    return json.loads((HERE / name).read_text())


def axis_style(ax, label):
    ax.set_ylabel(label)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRID)
    ax.tick_params(length=0)


def traces(axes, run, rare):
    slot_dtype = np.dtype([("gen", "<u4"), ("flags", "<u4"), ("idle", "<u4"), ("s", "<f4"), ("r", "<f4")])
    trace_dtype = np.dtype([("tick_data", "<u4", 6), ("slots", slot_dtype, 5)])
    all_rows = np.fromfile(HERE / "raw" / run["trace"], dtype=trace_dtype)
    assert len(all_rows) == run["lifecycle"]["steps"]
    events = run["lifecycle"]["events"]
    shades = ("#af7950", "#b88766", "#9a5b39", "#be8f5e")
    for ax, field, label, scale in zip(axes, ("r", "s"), ("Retrievability R", "Stability S (k ticks)"), (1, 1000)):
        for tick, slot, gen, regime, _, kind, r, old_s, new_s in events:
            if kind != "recruit" or not 1 <= regime <= 5:
                continue
            original = (slot, gen) == (rare["original_slot"], rare["generation"])
            if not original and regime == 1:
                continue
            color = COLORS[V2] if original else shades[regime - 2]
            bank = all_rows["slots"][:, slot]
            active = np.flatnonzero((bank["gen"] == gen) & (bank["flags"] & 1 != 0))
            keep = np.unique(np.r_[active[::16], active[-1], np.flatnonzero(
                (bank["gen"] == gen) & np.r_[True, np.diff(bank["s"]) != 0])])
            ax.plot(keep / 1000, bank[field][keep] / scale, color=color, lw=2 if original else 1.1,
                    zorder=3 if original else 2)
            retired = next((e for e in events if e[1:3] == [slot, gen + 1] and e[5] in ("death", "pressure")), None)
            if retired:
                ax.scatter(retired[0] / 1000, retired[6 if field == "r" else 7] / scale,
                           color=color, marker="x", s=36, zorder=5)
        for e in rare["rare_boosts"]:
            tick, slot = e[:2]
            value = all_rows["slots"][field][tick, slot] / scale
            ax.scatter(tick / 1000, value, color=COLORS[V2], edgecolor="white", linewidth=.9, s=55, zorder=6)
        visits = [r for r in run["segments"] if not r["learning"]]
        ax.axvspan(visits[0]["start"] / 1000, visits[1]["start"] / 1000, color="#bce3db", alpha=.55, lw=0)
        ax.set_xlim(0, len(all_rows) / 1000)
        axis_style(ax, label)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("A   Nine regimes · F3 seed 0", loc="left", fontweight="bold")
    axes[0].legend(handles=[
        Line2D([0], [0], color=COLORS[V2], lw=2, label="Original rare expert"),
        Line2D([0], [0], color=shades[0], lw=1.5, label="Obsolete one-shot experts"),
        Line2D([0], [0], marker="o", color=COLORS[V2], linestyle="none", label="Verified rare boost"),
        Line2D([0], [0], marker="x", color=shades[0], linestyle="none", label="Pressure retirement"),
        Patch(color="#bce3db", label="Final rare visit"),
    ], ncol=5, frameon=False, loc="upper right", bbox_to_anchor=(1, 1.20), fontsize=9)
    axes[0].tick_params(labelbottom=False)
    axes[1].set_ylim(0, 76)
    axes[1].set_xlabel("Stream tick (thousands)")
    first = rare["rare_boosts"][0]
    first_tick, before, after = first[0] / 1000, first[7] / 1000, first[8] / 1000
    axes[1].annotate(f"{before:.1f}k → {after:.1f}k", (first_tick, after),
                     xytext=(first_tick + 8, after + 8), color=COLORS[V2], fontsize=9,
                     arrowprops={"arrowstyle": "-", "color": COLORS[V2], "lw": .8})


def quality_bars(ax, items, arms, title, thresholds=None):
    width = .15 if len(arms) == 5 else .22
    x = np.arange(len(items))
    for i, arm in enumerate(arms):
        values = [m[arm]["recall"] * 100 for _, m in items]
        positions = x + (i - (len(arms) - 1) / 2) * width
        bars = ax.bar(positions, values, width * .9, color=COLORS[arm], zorder=3)
        if arm == V2:
            ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], color=COLORS[V2], padding=3, fontsize=9)
    ax.set_xticks(x, [name for name, _ in items])
    ax.set_ylim(0, 112)
    ax.set_yticks(np.arange(0, 101, 25))
    axis_style(ax, "Recall (%)")
    ax.set_title(title, loc="left")
    if thresholds:
        for loc, value in zip(x, thresholds, strict=True):
            ax.hlines(value, loc - .39, loc + .39, color=INK, lw=1.2, ls=(0, (2, 2)), zorder=4)


def timing(axes, data, api):
    rows = [r for r in data["pooled"] if r["api"] == api]
    columns = [r["columns"] for r in rows]
    quantiles = (("p50", "#647a85", "o"), ("p95", "#ae6637", "s"), ("p99", "#007b7b", "^"))
    for arm, key, line in (("None", "none_ns", "--"), ("v2", "curve_ns", "-")):
        y = np.array([r[key] for r in rows]) / 1000
        for j, (label, color, marker) in enumerate(quantiles):
            axes[0].plot(columns, y[:, j], label=label, ls=line, marker=marker, color=color, lw=1.5, ms=4)
        axes[1].plot(columns, y[:, 3], ls=line, marker="o", color=COLORS["None" if arm == "None" else V2], lw=1.5)
    axes[0].set_title(api, loc="left", fontfamily="monospace", fontsize=10)
    axes[0].set_ylim(3.3, 9.1)
    axes[0].set_xticks(columns)
    axes[0].tick_params(labelbottom=False)
    axis_style(axes[0], "Latency (µs)")
    axes[1].set_yscale("log")
    axes[1].set_ylim(100, 6000)
    axes[1].set_yticks([200, 1000, 5000], ["200", "1,000", "5,000"])
    axes[1].set_xticks(columns)
    axes[1].set_xlabel("Live columns")
    axis_style(axes[1], "Max (µs)")
    return [Line2D([0], [0], color=c, marker=m, label=q) for q, c, m in quantiles]


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    q = read("quality_summary.json")
    audit = next(r for r in read("lifetime_audit.json") if (r["policy"], r["seed"], r["tier"]) == (V2, 0, 3))
    rare = next(r for r in q["a_lifecycle"] if (r["policy"], r["seed"], r["tier"]) == (V2, 0, 3))
    ts = read("timing_summary.json")
    fig = plt.figure(figsize=(14, 15), facecolor="white")
    fig.text(.07, .977, "FreeTopo MemoryCurve v2", fontsize=23, fontweight="bold")
    fig.text(.07, .956, "Three paired seeds · fixed configuration · five-slot cap · ARM64 WSL2 host",
             fontsize=11, color="#526871")
    outer = fig.add_gridspec(4, 1, height_ratios=[2.9, 1.85, 1.85, 2.8],
                             left=.07, right=.97, top=.925, bottom=.043, hspace=.49)
    a = outer[0].subgridspec(2, 1, hspace=.08)
    traces([fig.add_subplot(a[i]) for i in range(2)], audit, rare)

    b = outer[1].subgridspec(1, 3, wspace=.27)
    for i, (key, title) in enumerate((
        ("nine_first_acquisition", "First acquisition · all 9"),
        ("tour_first_20pct", "Early final tour · all 5"),
        ("rare_tour_first_20pct", "Early final rare visit"),
    )):
        ax = fig.add_subplot(b[i])
        quality_bars(ax, [(f"F{tier}", {r["policy"]: r[key] for r in q["a"] if r["tier"] == tier})
                          for tier in (2, 3)], ARMS, title)
        if i == 0:
            ax.text(0, 1.23, "B   Acquisition and feedback-free recall", transform=ax.transAxes,
                    fontsize=12, fontweight="bold")
    fig.legend(handles=[Patch(color=COLORS[p], label=p) for p in ARMS],
               loc="upper right", bbox_to_anchor=(.974, .689), ncol=5, frameon=False, fontsize=9)

    c = outer[2].subgridspec(1, 2, wspace=.2)
    route = fig.add_subplot(c[0])
    quality_bars(route, [(f"Streams {cohort}", {r["policy"]: r["early_return"] for r in q["b"] if r["streams"] == cohort})
                         for cohort in ("0–2", "10–12")], ARMS, "RouteAB · early return")
    route.text(0, 1.23, "C   Transfer and published core gates", transform=route.transAxes,
               fontsize=12, fontweight="bold")
    core = fig.add_subplot(c[1])
    quality_bars(core, [(label, {r["policy"]: r[key] for r in q["c"]}) for label, key in
                        (("Strict OOD", "strict_ood"), ("Adv I F3", "adv_i_f3"), ("Adv II F3", "adv_ii_f3"))],
                 ("None", V1, V2), "Core recall · dashed segments are gate thresholds", (88, 90, 84))

    d = outer[3].subgridspec(2, 2, height_ratios=[1.4, 1], hspace=.14, wspace=.2)
    for i, api in enumerate(("step", "step_and_learn")):
        ax = fig.add_subplot(d[0, i])
        handles = timing([ax, fig.add_subplot(d[1, i])], ts, api)
        if i == 0:
            ax.text(0, 1.28, "D   Pinned ARM64 latency", transform=ax.transAxes,
                    fontsize=12, fontweight="bold")
    handles += [Line2D([0], [0], color=INK, ls=style, label=p) for p, style in (("None", "--"), ("v2", "-"))]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.973, .277), ncol=5, frameon=False, fontsize=9)
    fig.savefig(HERE / "memory_curve_apoptosis_v2_results.png", dpi=160)


if __name__ == "__main__":
    main()
