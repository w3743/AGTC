"""Verify the read budgets and quantify recall retained by sparse query readouts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_twocue_query_readout import load, percent, table


LABELS = {"all": "读取全部", "shared": "两个问题共用一组", "query": "每个问题各选一组",
          "random": "每个问题随机选择"}


def primary(rows, key="joint"):
    if key == "joint":
        return mean(row["joint"] for row in rows if row["gap"] in (256, 512))
    return mean(row["swapped"]["joint"] for row in rows if row["gap"] in (256, 512))


def checked_runs(root, config):
    indexed, labels = {}, None
    for seed in config["seeds"]:
        record = load(root / f"seed{seed}.json")
        if sha256((root / f"seed{seed}.pt").read_bytes()).hexdigest() != record["weights_sha256"]:
            raise ValueError("Output checkpoint digest differs")
        if record["backbone_sha256"] != config["backbone_sha256"][str(seed)]:
            raise ValueError("Backbone digest differs")
        if labels is None:
            labels = record["labels"]
        if labels != record["labels"]:
            raise ValueError("Test labels differ across backbone seeds")
        for row in record["records"]:
            arm, width, kept = row["arm"], row["width"], row["kept"]
            if len(kept) != 2 or any(len(set(indices)) != width for indices in kept):
                raise ValueError("Wrong number of microcolumns")
            if any(not 0 <= module < 16 for indices in kept for module in indices):
                raise ValueError("Invalid module index")
            if len(set(kept[0]) | set(kept[1])) != row["union_count"]:
                raise ValueError("Readout union count differs")
            for item in row["test"]:
                y = np.array(labels[str(item["gap"])])
                natural = np.array(item["predictions"])
                swapped = np.array(item["predictions_swapped"])
                if y.shape != natural.shape or y.shape != swapped.shape:
                    raise ValueError("Prediction shape differs")
                accurate = (natural == y).all(axis=(1, 2))
                accurate_swapped = (swapped == y).all(axis=(1, 2))
                if (int(accurate.sum()) != item["joint_correct"]
                        or int(accurate_swapped.sum()) != item["swapped"]["joint_correct"]
                        or int((natural != swapped).sum()) != item["changed"]):
                    raise ValueError("Raw predictions do not reproduce the reported counts")
                if arm in ("all", "shared") and (kept[0] != kept[1] or item["changed"]):
                    raise ValueError("Shared mask has a query-specific effect")
            indexed[arm, width, seed] = row
    return indexed


def summarize(root):
    config = load(root / "protocol.json")
    indexed = checked_runs(root, config)
    seeds, widths = config["seeds"], config["width_options"]

    def entries(arm, width):
        names = (f"random{i}" for i in range(3)) if arm == "random" else (arm,)
        return [indexed[name, width, seed] for name in names for seed in seeds]

    curves = {}
    overview, chosen, paired = [], [], []
    for arm in ("all", "shared", "query", "random"):
        curves[arm] = []
        for width in ((16,) if arm == "all" else widths):
            rows = entries(arm, width)
            before = mean(primary(row["baseline"]) for row in rows)
            after = mean(primary(row["test"]) for row in rows)
            swapped = mean(primary(row["test"], "swapped") for row in rows)
            curves[arm].append(after)
            gap_acc = [mean(next(item["joint"] for item in row["test"] if item["gap"] == gap)
                            for row in rows) for gap in (256, 512)]
            overview.append([LABELS[arm], width, percent(before), *map(percent, gap_acc),
                             percent(after), percent(swapped), f"{mean(row['union_count'] for row in rows):.1f}"])
            if arm in ("shared", "query"):
                for seed, row in zip(seeds, rows, strict=True):
                    chosen.append([width, LABELS[arm], seed, *[str(item) for item in row["kept"]],
                                   percent(primary(row["test"])), percent(primary(row["test"], "swapped")),
                                   row["best_step"]])
    for width in widths:
        delta = [100 * (primary(indexed["query", width, seed]["test"]) -
                        primary(indexed["shared", width, seed]["test"])) for seed in seeds]
        paired.append([width, *[f"{x:+.2f}" for x in delta], f"{mean(delta):+.2f}"])

    fig, ax = plt.subplots(figsize=(7.8, 4.7), constrained_layout=True)
    ax.axhline(100 * curves["all"][0], label="All 16 modules", color="#727b87", linestyle="--")
    for arm, label, color in (
        ("shared", "Shared module set", "#356ea2"),
        ("query", "Query-specific sets", "#087765"),
        ("random", "Random sets", "#b47132"),
    ):
        xs = list(widths) + [16]
        ys = [100 * value for value in curves[arm] + curves["all"]]
        ax.plot(xs, ys, "o-", label=label, color=color)
        for width in widths:
            individual = [100 * primary(r["test"]) for r in entries(arm, width)]
            ax.scatter([width] * len(individual), individual, color=color, alpha=0.22, s=14)
    ax.set_xticks([*widths, 16])
    ax.set(xlabel="Microcolumns read per query", ylabel="Six-query accuracy at 256/512 steps (%)", ylim=(0, 105))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(root / "sparse_readout.png", dpi=175)
    plt.close(fig)
    text = [
        "# FreeTopo 的低秩稀疏读出",
        "三个固定四入边 FreeTopo 主干及其查询前状态冻结。从上轮同一份秩 5 线性头出发，按微柱拆解可加的五维贡献。每种查询只汇总掩码保留的微柱，再用原有按查询变换输出类别分数。",
        "在额外的 16、32、64、128 步诊断集上，从全读开始，逐个剔除使分类交叉熵最低的微柱。共享组每次用两个问题的平均损失决定删谁，分问题组分别决定。随机对照对每个问题独立生成三套顺序，未用成绩挑选。每组选定后保持掩码，所有组从同一读出权重出发用 AdamW 继续训练至多 350 步，按另一个 64/128 步验证集选检查点，允许选续训前状态。新测试集每档 256 组，主指标为 256/512 步六题全对率。",
        "## 独立测试",
        "每格为三个骨干训练种子的平均，随机组还对每个种子的三次抽取取平均。交换时仅交换 A 和 B 的模块集合，保留查询专用权重。并集表示同一历史的两个问题都要作答时，需要涉及的不同微柱数。",
        table(["方式", "每题读几个", "限读后未续训", "256 步", "512 步", "两档平均",
               "交换集合后平均", "两题并集"], overview),
        "![同样读取预算下的六题正确率](sparse_readout.png)",
        "## 配对差值与模块选择",
        "分问题选择减去共用集合，单位为百分点。",
        table(["每题读几个", "种子 0", "种子 1", "种子 2", "平均"], paired),
        table(["每题读几个", "方式", "种子", "A 读取", "B 读取", "正常", "交换", "选定续训步数"], chosen),
        "本轮测量的是输出读出的模块数。状态更新仍沿用现有 FreeTopo。研究实现先计算模块候选贡献，再用掩码做求和，运行时耗时未测量。",
    ]
    (root / "README.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
