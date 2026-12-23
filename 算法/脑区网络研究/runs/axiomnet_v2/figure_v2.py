"""Headless report figure with panel layout and PNG integrity checks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

COLORS = ("#57677f", "#087762", "#a64c29")
PANELS = [
    ("Parity", "accuracy", "Parity · final accuracy", ("32", "64", "128", "256")),
    ("A4", "accuracy", "A4 · final accuracy", ("32", "64", "128")),
    ("Hopper-v5", "return", "Hopper-v5", ("Clean", "Vel. dropout")),
    ("Walker2d-v5", "return", "Walker2d-v5", ("Clean", "Vel. dropout")),
    ("ETTm1-H96", "mse", "ETTm1-H96 · MSE", ("Clean", "Sensor stress")),
    ("ETTm1-H96", "mae", "ETTm1-H96 · MAE", ("Clean", "Sensor stress")),
    ("LunarLander-v3", "return", "LunarLander-v3", ("Clean", "Sensor", "Heavy + wind", "Composite")),
    ("MQAR-256", "accuracy", "MQAR-256", ("256", "512")),
    ("SpeechCommands-v2", "accuracy", "SpeechCommands-v2", ("Clean", "5 dB noise", "Dropout 25%")),
    ("WikiText-2", "bpb", "WikiText-2 · bits per byte", ("256", "512", "1024")),
]
UNITS = {"accuracy": "Accuracy (%)", "return": "Episode return", "bpb": "Bits per byte",
         "mse": "Mean squared error", "mae": "Mean absolute error"}


def plot(data, path):
    fig, axes = plt.subplots(4, 3, figsize=(21, 16), layout="constrained")
    fig.set_facecolor("#f5f7fa")
    fig.suptitle(f"AxiomNet v2 · {data['selection']['winner']}\nMean ± sample SD across seeds 0, 1, 2",
                 fontsize=23, fontweight="bold", color="#213047")
    step = .22
    for ax, (task, metric, title, labels) in zip(axes.flat, PANELS):
        rows = [r for r in data["rows"] if r["task"] == task and r["metric"] == metric]
        if len(rows) != len(labels):
            raise AssertionError(f"Wrong row count for {task}/{metric}")
        x = np.arange(len(rows))
        keys = ("v1", "v2", "best_baseline")
        scale = 100 if metric == "accuracy" else 1
        for offset, key, color, name in zip((-step, 0., step), keys, COLORS,
                                             ("AxiomNet v1", "AxiomNet v2", "Best baseline")):
            ax.bar(x + offset, [scale * r[key]["mean"] for r in rows], width=step, color=color,
                   label=name, yerr=[scale * r[key]["sd"] for r in rows], capsize=3,
                   error_kw={"elinewidth": 1, "ecolor": "#27374c"})
        if task == "Parity":
            ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5, 1.01), ncols=3)
        ax.set_title(title, fontsize=14, loc="left", fontweight="bold")
        ax.set_xticks(x, labels)
        ax.set_ylabel(UNITS[metric])
        if metric == "accuracy":
            ax.set_ylim(0, max(112, 4 + 100 * max(r[k]["mean"] + r[k]["sd"] for r in rows for k in keys)))
        if task == "MQAR-256":
            low = 100 * min(r[k]["mean"] - r[k]["sd"] for r in rows for k in keys)
            high = 100 * max(r[k]["mean"] + r[k]["sd"] for r in rows for k in keys)
            if low > 97:
                ax.set_ylim(low - .08, high + .08)
    v1 = data["lunar_audit"]["v1"]
    v2 = [r["spike_steps"] for r in data["lunar_audit"]["v2"]]
    ax = axes.flat[10]
    x = np.arange(3)
    ax.bar(x - .17, [r["beta_eff_lt_005_pct"] for r in v1], .34, color=COLORS[0], label="v1")
    ax.bar(x + .17, [r["beta_eff_lt_005_pct"] for r in v2], .34, color=COLORS[1], label="v2")
    ax.set_title("Lunar spike shutoff", loc="left", fontsize=14, fontweight="bold")
    ax.set_ylabel("Layer/head gates below 0.05 (%)")
    ax.set_xticks(x, ["Seed 0", "Seed 1", "Seed 2"])
    ax.set_ylim(0, 112)
    ax.legend(fontsize=9)
    ax = axes.flat[11]
    strict = [r["strict_clean_steps"].get("means", {}).get("damping", np.nan)
              for r in data["lunar_audit"]["v2"]]
    ax.bar(x - .17, strict, .34, color="#528292", label="Strict clean")
    ax.bar(x + .17, [r["means"]["damping"] for r in v2], .34, color=COLORS[1], label="Spike")
    ax.set_title("Lunar innovation damping", loc="left", fontsize=14, fontweight="bold")
    ax.set_ylabel("Retained innovation (1 = no damping)")
    ax.set_xticks(x, ["Seed 0", "Seed 1", "Seed 2"])
    ax.legend(fontsize=9, loc="lower right")
    ax.set_ylim(0, 1.05)
    for ax in axes.flat:
        ax.tick_params(axis="both", labelsize=10)
        ax.yaxis.grid(alpha=.23)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in axes.flat]
    if any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i+1:]):
        raise AssertionError("Figure panels overlap")
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    with Image.open(path) as image:
        if image.size != (3360, 2560):
            raise AssertionError(f"Unexpected figure dimensions {image.size}")
        image.verify()
