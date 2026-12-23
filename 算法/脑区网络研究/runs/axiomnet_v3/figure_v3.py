"""Headless publication figure with each benchmark in its own units."""
import math
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from report_v3 import PRIMARY
from selection_v3 import LOWER_IS_BETTER

STYLES = {
    "v1": ("AxiomNet v1", "#3072a6", "o"),
    "v2": ("AxiomNet v2", "#95713a", "s"),
    "v3": ("AxiomNet v3", "#08795e", "D"),
    "best_baseline": ("Best published baseline", "#555866", "^"),
}
LABELS = {
    "velocity_dropout": "Vel. drop", "sensor_stress": "Stress", "sensor_faults": "Faults",
    "heavy_wind": "Heavy/wind", "composite": "Composite", "nominal": "Clean", "noise_5db": "5 dB noise",
    "time_dropout": "Frame drop",
}
UNITS = {"accuracy": "Accuracy (%)", "return": "Episode return", "mse": "MSE", "bpb": "Bits per byte"}


def plot(data, path):
    tasks = tuple(data["cells"])
    columns = 4
    fig, axes = plt.subplots(math.ceil(len(tasks) / columns), columns, figsize=(14, 11))
    fig.patch.set_facecolor("#f7f8fa")
    fig.subplots_adjust(left=.075, right=.975, bottom=.09, top=.855, wspace=.45, hspace=.89)
    fig.suptitle("AxiomNet v3 · Three-seed benchmark results", fontsize=20, x=.075, y=.975,
                 ha="left", weight="bold", color="#14273a")
    fig.text(.075, .936, f"{data['selection']['winner']} · N1X offline evaluation · mean ± sample SD",
             ha="left", fontsize=11, color="#424d59")
    legend = [Line2D([], [], marker=marker, color=color, linestyle="none", label=label, markersize=6)
              for label, color, marker in STYLES.values()]
    legend_artist = fig.legend(handles=legend, bbox_to_anchor=(.07, .921), loc="upper left", ncol=4,
                               frameon=False, fontsize=10)
    for task, ax in zip(tasks, axes.flat):
        _, metric = PRIMARY[task]
        rows = [r for r in data["rows"] if r["task"] == task and r["metric"] == metric]
        positions = np.arange(len(rows))
        for offset, (key, (_, color, marker)) in zip(np.linspace(-.24, .24, 4), STYLES.items(), strict=True):
            scale = 100 if metric == "accuracy" else 1
            valid = [i for i, row in enumerate(rows) if row[key] is not None]
            display = [rows[i][key] for i in valid]
            ax.errorbar(positions[valid] + offset, [scale * r["mean"] for r in display],
                        yerr=[scale * r["sd"] for r in display], marker=marker, color=color,
                        markeredgecolor="white", markeredgewidth=.5, markersize=5.5,
                        elinewidth=1, capsize=2, linestyle="none", zorder=4 if key == "v3" else 3)
        names = [LABELS.get(r["regime"], r["regime"].title() if r["regime"].islower() else r["regime"]) for r in rows]
        ax.set_xlim(-.5, len(rows) - .5)
        ax.set_xticks(positions, names, rotation=25 if len(rows) > 3 else 0,
                      ha="right" if len(rows) > 3 else "center", fontsize=8)
        ax.set_title("S5 (120 states)" if task == "S5-v2" else task, fontsize=11, loc="left", pad=7, weight="bold")
        ax.set_ylabel(UNITS[metric] + (" ↓" if metric in LOWER_IS_BETTER else " ↑"), fontsize=8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        ax.tick_params(axis="y", labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d4dbe3", lw=.65)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#87909a")
    for ax in list(axes.flat)[len(tasks):]:
        ax.axis("off")
    fig.text(.075, .027, "Missing markers indicate absent comparable three-seed archives. "
             "Baseline family can vary by regime. Forecast MAE is in the master table.",
             fontsize=9, color="#424d59")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panels = [ax.get_tightbbox(renderer) for ax in list(axes.flat)[:len(tasks)]]
    panels.append(legend_artist.get_window_extent(renderer))
    if any(a.overlaps(b) for a, b in combinations(panels, 2)):
        plt.close(fig)
        raise RuntimeError("Figure panels or legend overlap")
    fig.savefig(path, dpi=230, facecolor=fig.get_facecolor(), metadata={"Software": "AxiomNet v3 report"})
    plt.close(fig)
