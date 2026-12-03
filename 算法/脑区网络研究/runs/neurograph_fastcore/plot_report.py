"""根据同种子存档和 FastCore 实测生成 CIFAR-10 对照图。"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


HERE = Path(__file__).resolve().parent


def seed_zero(path):
    return next(row for row in path if row["seed"] == 0)


def rows():
    suite = HERE.parents[1] / "ortho_bench" / "vision_cifar10.json"
    archived = json.loads(suite.read_text())["families"]
    for name in ("Modern GRU", "CausalTransformer", "MambaSSM", "DeltaNet (AxiomNet v1)"):
        yield name.split(" (")[0], seed_zero(archived[name]["records"])
    v85 = json.loads((HERE.parent / "neurograph_v85" / "Patch-CIFAR-10.json").read_text())
    yield "NeuroGraph v8.5", seed_zero(v85["records"])
    measured = json.loads((HERE / "fastcore_summary.json").read_text())
    yield "NeuroGraph FastCore", measured.get("full_budget", {}).get("Patch-CIFAR-10", {}).get("fastcore")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    args = parser.parse_args()
    normal = FontProperties(fname=args.fonts / "msyh.ttc")
    bold = FontProperties(fname=args.fonts / "msyhbd.ttc")
    data = list(rows())
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.6), layout="constrained")
    fig.suptitle("Patch-CIFAR-10  种子 0，完整训练 30 轮", fontproperties=bold, fontsize=19)
    for ax, key, title, fmt in (
        (axes[0], "elapsed_seconds", "端到端耗时（秒）", lambda x: f"{x:.1f}"),
        (axes[1], "top1", "测试准确率（%）", lambda x: f"{x:.2f}"),
    ):
        scale = 100 if key == "top1" else 1
        limit = max(row[key] * scale for _, row in data if row is not None)
        for i, (_, row) in enumerate(data):
            if row is None:
                ax.text(limit * .035, i, "实测待完成", va="center", fontproperties=normal,
                        color="#586576", fontsize=10)
                continue
            value = row[key] * scale
            if key == "elapsed_seconds" and i == len(data) - 1:
                value = row["full_wall_seconds"]
            color = "#147765" if i == len(data) - 1 else "#305688" if i == len(data) - 2 else "#8093aa"
            ax.barh(i, value, color=color, height=.55)
            ax.text(value + limit * .02, i, fmt(value), va="center", fontsize=10, fontproperties=normal)
            limit = max(limit, value)
        ax.set_yticks(range(len(data)), [name for name, _ in data], fontproperties=normal, fontsize=10)
        ax.set_xlim(0, limit * 1.18)
        ax.set_ylim(len(data) - .4, -.6)
        ax.set_title(title, fontproperties=bold, fontsize=13)
        ax.grid(axis="x", color="#d9e0e7", linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=6)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(HERE / "fastcore_speedup.png", dpi=240, facecolor="white")


if __name__ == "__main__":
    main()
