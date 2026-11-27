"""Render the report figure from paired summaries and the unthinned seed trace."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run import HERE, POLICIES, RAW, read

COLOR = ("#596575", "#cf7650", "#8666aa", "#167b8a")
RARE = "#00798b"
OBSOLETE = "#ae624b"
SPURIOUS = "#754ca2"
STYLE = {"font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": "#25364a",
         "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
         "axes.spines.right": False, "axes.edgecolor": "#a5adba",
         "xtick.color": "#35465b", "ytick.color": "#35465b", "figure.facecolor": "white",
         "axes.axisbelow": True, "grid.color": "#e9edf2", "grid.linewidth": .7}
LABELS = ("None", "TTL-short", "TTL-long", "MemoryCurve")


def subplot(grid, fig, share=False):
    upper = fig.add_subplot(grid[0])
    lower = fig.add_subplot(grid[1], sharex=upper if share else None)
    for ax in (upper, lower):
        ax.grid(axis="y")
    return upper, lower


def trajectories(fig, grid, row):
    header = np.dtype([("regime", "<u4"), ("selected", "<u4"), ("slots", "<u4"),
                       ("deaths", "<u4"), ("evictions", "<u4"), ("boosts", "<u4"),
                       ("bank", [("generation", "<u4"), ("flags", "<u4"), ("idle", "<u4"),
                                 ("stability", "<f4"), ("r", "<f4")], 5)])
    data = np.fromfile(RAW / row["trace"], dtype=header)
    assert len(data) == row["lifecycle"]["steps"]
    u, s = subplot(grid, fig, share=True)
    u.set_title("A   Retrievability and stability over a nine-regime lifetime  ·  F3, seed 0", loc="left")
    x = np.arange(len(data)) / 1000
    events = row["lifecycle"]["events"]
    original = next(e for e in events if e[3] == 1 and e[5] == "recruit")
    rare_slot, rare_gen = original[1:3]
    death_generation = {(e[1], e[2] - 1): e for e in events if e[5] in ("death", "pressure")}
    color_by_generation = {}
    for slot in range(1, 5):
        b = data["bank"][:, slot]
        for generation in np.unique(b["generation"][b["flags"] & 1 != 0]):
            live = (b["generation"] == generation) & (b["flags"] & 1 != 0)
            t = np.flatnonzero(live)
            regime = np.bincount(data["regime"][live & (data["selected"] == slot)], minlength=9).argmax()
            pair = (slot, generation)
            color = (RARE if pair == (rare_slot, rare_gen) else OBSOLETE if regime in (2, 3, 4, 5)
                     else "#9ca5b0")
            # A brief novelty acquisition dominated by nominal selections is associated with the burst.
            recruit = next((e for e in events if e[1:3] == [slot, generation] and e[5] == "recruit"), None)
            if recruit and any(v["transient"] and v["start"] <= recruit[0] <
                               v["start"] + v["visit"]["full"]["ticks"] + 250 for v in row["segments"]):
                color = SPURIOUS
            color_by_generation[pair] = color
            line = 1.8 if color == RARE else .85
            u.plot(x[t], b["r"][t], color=color, lw=line, alpha=.94 if color != "#9ca5b0" else .65)
            s.plot(x[t], b["stability"][t] / 1000, color=color, lw=line, alpha=.85)
            if pair in death_generation:
                e = death_generation[pair]
                u.scatter(e[0] / 1000, e[6], s=24, marker="x" if e[5] == "pressure" else "v",
                          color=color, zorder=5)
    for visit in row["segments"]:
        start = visit["start"] / 1000
        end = start + visit["visit"]["full"]["ticks"] / 1000
        if visit["visit"]["regime"] == 1:
            for ax in (u, s):
                ax.axvspan(start, end, color=RARE, alpha=.085, lw=0, zorder=-2)
        if visit["transient"]:
            for ax in (u, s):
                ax.axvline(start, color=SPURIOUS, alpha=.6, ls=":", lw=1)
    tour = next(v["start"] / 1000 for v in row["segments"] if not v["learning"])
    for ax in (u, s):
        ax.axvline(tour, color="#33475a", ls="--", lw=1)
    u.text(tour + 1, .93, "Feedback-free tour", color="#33475a", fontsize=8)
    u.axhline(.15, ls=":", color="#9d4338", lw=1)
    u.text(1.5, .174, r"Death threshold $R = 0.15$", color="#9d4338", fontsize=8)
    boost = next(e for e in events if e[1:3] == [rare_slot, rare_gen] and e[5] == "boost")
    lost = death_generation[(rare_slot, rare_gen)]
    for e, label, xytext in (
        (boost, f"Rare recall at R = {boost[6]:.3f}\nStability {boost[7]/1000:.1f} → {boost[8]/1000:.1f}k", (58, .42)),
        (lost, "Original rare expert\npressure-evicted", (104, .45)),
    ):
        u.annotate(label, (e[0] / 1000, e[6]), xytext=xytext, color=RARE, fontsize=8.5,
                   arrowprops={"arrowstyle": "-", "color": RARE, "lw": .9})
    u.set_ylim(-.025, 1.065)
    u.set_ylabel("Retrievability $R$")
    u.tick_params(labelbottom=False)
    s.set(xlabel="Stream tick (thousands)", ylabel="Stability $S$ (thousands)", xlim=(0, x[-1]))
    s.legend(handles=[
        plt.Line2D([], [], color=RARE, lw=2, label="Original rare expert"),
        plt.Line2D([], [], color=OBSOLETE, lw=1.4, label="Obsolete expert"),
        plt.Line2D([], [], color=SPURIOUS, ls=":", label="Sensor burst"),
        plt.Line2D([], [], color="#9ca5b0", lw=1.2, label="Other expert"),
        plt.Line2D([], [], marker="v", ls="", color="#596575", label="Natural death"),
        plt.Line2D([], [], marker="x", ls="", color="#596575", label="Pressure eviction"),
    ], frameon=False, loc="upper right", ncol=3, fontsize=7.5)


def a_scores(fig, grid, rows):
    upper, lower = subplot(grid, fig, share=True)
    upper.set_title("B   Nine-regime learning and final-tour recall  ·  F3", loc="left")
    keys = ("nine_first_acquisition", "tour_first_20pct", "rare_tour_first_20pct")
    x = np.arange(len(keys))
    for i, row in enumerate(r for r in rows if r["tier"] == 3):
        for ax, metric, scale in ((upper, "recall", 100), (lower, "rmse", 1)):
            values = [row[key][metric] * scale for key in keys]
            ax.bar(x + (i - 1.5) * .18, values, width=.164, color=COLOR[i], label=LABELS[i])
    upper.set(ylabel="Recall (%)", ylim=(0, 106))
    upper.legend(ncol=2, frameon=False, fontsize=7.5, loc="upper left")
    upper.tick_params(labelbottom=False)
    lower.set(ylabel="RMSE", ylim=(0, .11))
    lower.set_xticks(x, ("First acquisition\n(all 9)", "Early final tour\n(5 regimes)", "Early rare\nfinal visit"))


def bc_scores(fig, grid, b, c):
    upper, lower = subplot(grid, fig, share=True)
    upper.set_title("C   RouteAB transfer and the published core gates", loc="left")
    order = ("strict_ood", "adv_i_f3", "adv_ii_f3")
    x = np.arange(5)
    for i, p in enumerate(POLICIES):
        route = [r["early_return"] for r in b if r["policy"] == p]
        baseline = next((r for r in c if r["policy"] == p), None)
        points = route + ([baseline[key] for key in order] if baseline else [])
        for ax, metric, scale in ((upper, "recall", 100), (lower, "rmse", 1)):
            ax.scatter(x[:len(points)] + (i - 1.5) * .15, [v[metric] * scale for v in points],
                       s=29, color=COLOR[i], marker=("o", "s", "D", "^")[i], label=LABELS[i])
    for ax in (upper, lower):
        ax.axvline(1.5, color="#c2c9d0", lw=.8)
        ax.set_xlim(-.52, 4.52)
    upper.set(ylabel="Recall (%)", ylim=(20, 103))
    upper.tick_params(labelbottom=False)
    lower.set(ylabel="RMSE", ylim=(0, .32))
    lower.set_xticks(x, ("RouteAB\n0–2", "RouteAB\n10–12", "Strict\nOOD", "Adv I\nF3", "Adv II\nF3"))


def times(fig, grid, rows):
    upper, lower = subplot(grid, fig, share=True)
    upper.set_title("D   Pinned ARM64 call latency  ·  WSL2", loc="left")
    for ax, api in ((upper, "step"), (lower, "step_and_learn")):
        current = [r for r in rows if r["api"] == api]
        x = [r["columns"] for r in current]
        for key, color, label in (("none_ns", COLOR[0], "None"), ("curve_ns", COLOR[3], "MemoryCurve")):
            for ind, line, q in ((0, "-", "p50"), (2, "--", "p99")):
                ax.plot(x, [r[key][ind] / 1000 for r in current], marker="o", markersize=3.2,
                        color=color, ls=line, lw=1.5, label=f"{label} {q}")
        ax.set_ylabel(f"{api} (µs)")
        ax.set_xticks(x)
    upper.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    upper.tick_params(labelbottom=False)
    lower.set_xlabel("Resident columns")


def main():
    quality = read(HERE / "quality_summary.json")
    timeline = next(r for r in read(HERE / "lifetime_audit.json")
                    if r["policy"] == "MemoryCurve" and r["seed"] == 0 and r["tier"] == 3)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(13.4, 10.7), layout="constrained")
        fig.suptitle("FreeTopo memory-curve apoptosis", fontsize=18, fontweight="bold", color="#203247")
        grid = fig.add_gridspec(3, 2, height_ratios=(1.40, 1, .91))
        trajectories(fig, grid[0, :].subgridspec(2, 1, height_ratios=(1.4, 1), hspace=.08), timeline)
        a_scores(fig, grid[1, 0].subgridspec(2, 1, hspace=.1), quality["a"])
        bc_scores(fig, grid[1, 1].subgridspec(2, 1, hspace=.1), quality["b"], quality["c"])
        times(fig, grid[2, :].subgridspec(2, 1, hspace=.1), read(HERE / "timing_summary.json")["pooled"])
        fig.savefig(Path(HERE) / "memory_curve_apoptosis_v1_results.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
