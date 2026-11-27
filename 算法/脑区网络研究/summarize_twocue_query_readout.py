"""Verify saved predictions and summarize the two-cue readout interventions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "original": "原输出，查询先更新状态",
    "fixed": "固定微柱权重",
    "query_only": "按问题分配微柱权重",
    "query_state": "按问题和状态分配微柱权重",
    "query_linear": "每个问题单独线性读出",
    "query_low_rank": "共享五维投影，按问题线性读出",
}
GATED = ("fixed", "query_only", "query_state")
SERIES = ("Original query update", "Fixed mixture", "Query only", "Query and state",
          "Separate linear heads", "Rank-5 linear heads")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (headers, ["---"] * len(headers), *rows))


def percent(value):
    return f"{100 * value:.2f}%"


def section_rows(root, config):
    outcomes, records = {}, []
    expected_labels = {}
    for seed in config["seeds"]:
        record = load(root / f"seed{seed}.json")
        records.append(record)
        weights = (root / f"seed{seed}_readouts.pt").read_bytes()
        if sha256(weights).hexdigest() != record["weights_sha256"]:
            raise ValueError("Saved readout hash mismatch")
        for arm in ("original", *config["arms"]):
            rows = record["original"] if arm == "original" else record["readouts"][arm]["test"]
            outcomes[arm, seed] = {row["gap"]: row for row in rows}
            for row in rows:
                labels = np.asarray(row["labels"])
                correct = np.asarray(row["predictions"]) == labels
                if labels.shape != (config["eval_groups_per_gap"], 3, 2):
                    raise ValueError("Unexpected test split dimensions")
                if int(correct.all(axis=(1, 2)).sum()) != row["joint_correct"]:
                    raise ValueError("Raw predictions disagree with the saved correct count")
                if not np.isclose(correct.all(axis=(1, 2)).mean(), row["joint"]):
                    raise ValueError("Raw predictions disagree with the saved accuracy")
                expected = expected_labels.setdefault(row["gap"], labels)
                if not np.array_equal(expected, labels):
                    raise ValueError("Test targets differ across models or seeds")
                if arm == "fixed" and (row["swap"]["joint"] != row["joint"] or row["swap_labels_changed"]):
                    raise ValueError("Swapping identical weights should give identical predictions")
            if set(outcomes[arm, seed]) != set(config["test_gaps"]):
                raise ValueError("Missing test delay")
    return outcomes, records


def render_plot(root, scores, config):
    gaps, seeds, primary = config["test_gaps"], config["seeds"], config["primary_gaps"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    colors = ("#41536a", "#999fa5", "#356ea2", "#087765", "#b45f19", "#974b84")
    for arm, label, color in zip(LABELS, SERIES, colors, strict=True):
        if arm != "original" and arm not in config["arms"]:
            continue
        ys = [100 * mean(scores[arm, seed][gap]["joint"] for seed in seeds) for gap in gaps]
        ax.plot(range(len(gaps)), ys, "o-", color=color, label=label, linewidth=2)
    ax.set_xticks(range(len(gaps)), gaps)
    ax.set(xlabel="Distractor steps", ylabel="Six-query group accuracy (%)", ylim=(0, 105))
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    x = np.arange(3)
    before = [100 * mean(scores[arm, seed][gap]["joint"] for seed in seeds for gap in primary) for arm in GATED]
    after = [100 * mean(scores[arm, seed][gap]["swap"]["joint"] for seed in seeds for gap in primary) for arm in GATED]
    bx.bar(x - .18, before, width=.33, label="Original query weights", color="#087765")
    bx.bar(x + .18, after, width=.33, label="Swap A/B read weights", color="#ca8b50")
    for i, accuracy in enumerate(before):
        bx.text(i - .18, accuracy + 2, f"{accuracy:.1f}", ha="center", fontsize=8)
    for i, accuracy in enumerate(after):
        bx.text(i + .18, accuracy + 2, f"{accuracy:.1f}", ha="center", fontsize=8)
    bx.set_xticks(x, ("Fixed", "Query only", "Query and state"))
    bx.set(ylabel="Six-query group accuracy at 256/512 steps (%)", ylim=(0, 108))
    bx.legend(loc="upper center", frameon=False, fontsize=8)
    bx.grid(axis="y", alpha=0.18)
    fig.savefig(root / "query_readout.png", dpi=170)
    plt.close(fig)


def report(root):
    config = load(root / "protocol.json")
    scores, records = section_rows(root, config)
    seeds, primary = config["seeds"], config["primary_gaps"]
    accuracy_rows, swap_rows, ablations = [], [], []
    for arm, name in LABELS.items():
        if arm != "original" and arm not in config["arms"]:
            continue
        params = "原训练头" if arm == "original" else records[0]["readouts"][arm]["parameters"]
        accuracy_rows.append([name, params,
                              *[percent(mean(scores[arm, seed][gap]["joint"] for seed in seeds)) for gap in primary],
                              percent(mean(scores[arm, seed][gap]["joint"] for seed in seeds for gap in primary)),
                              *[percent(mean(scores[arm, seed][gap]["joint"] for gap in primary)) for seed in seeds]])
        if arm not in GATED:
            continue
        for seed in seeds:
            rows = [scores[arm, seed][gap] for gap in primary]
            before = mean(row["joint"] for row in rows)
            after = mean(row["swap"]["joint"] for row in rows)
            changed = sum(row["swap_labels_changed"] for row in rows) / sum(row["groups"] * 6 for row in rows)
            swap_rows.append([name, seed, percent(before), percent(after), f"{100 * (after - before):+.2f}",
                              percent(changed), percent(mean(row["route_total_variation"] for row in rows)),
                              percent(mean(row["highest_gate_changed"] for row in rows))])
            selected = records[seed]["readouts"][arm]["specialization_modules"]
            for cue, module in zip(("A", "B"), selected, strict=True):
                drops = [100 * mean(row["per_cue"][i] - row["beta_per_cue"][module][i] for row in rows)
                         for i in range(2)]
                ablations.append([name, seed, cue, module, *[f"{drop:+.2f}" for drop in drops]])

    render_plot(root, scores, config)
    lines = [
        "# FreeTopo 的查询式微柱读出",
        "从三个固定 4 入边模型加载已训练主干，冻结参数。每段原始或反事实历史只编码一次，保存查询前的 16 个微柱状态。读出收到相同历史的两条查询，各输出四类分数。原版对照复用同一检查点，在每条查询后再运行一步并用原训练头输出。",
        "三个微柱加权读出共用相同参数形状和值投影。固定组的权重在两个查询间共享，问题组使用按训练集均值建立的固定微柱原型，问题与状态组使用当前状态生成键。三组都有独立的每查询类别偏置。查询专用线性头对同一份状态分别做两次完整线性读出，并使用更多参数。",
        *(
            ["参数量对照先将全部状态共同投影到 5 维，每种查询再用自己的一组权重做线性读出。它有 1008 个训练参数，与微柱加权读出的 1016 个接近。这一对照在首轮完成后加入，第二轮重新运行所有组，使用预先固定的另一套测试随机种子。"]
            if "query_low_rank" in config["arms"] else []
        ),
        f"每个训练间隔生成 {config['train_groups_per_gap']} 组，读出训练 {config['steps']} 步，训练延迟为 0、4、16、32。按 64、128 步延迟验证选检查点，并列取最早。各组共享数据、每个种子的抽样序列和冻结状态。测试集使用独立随机种子，每档 {config['eval_groups_per_gap']} 组，主指标为 256、512 步的等权均值。",
        "## 独立测试",
        "一组包含一条原始历史和两个反事实历史，分别问 A 和 B。六题全对才计一组正确。",
        table(["读出", "新增训练参数", "256 步", "512 步", "两档平均", "种子 0", "种子 1", "种子 2"], accuracy_rows),
        "![学习后在各延迟的准确率与交换查询权重结果](query_readout.png)",
        "## 只交换 A 和 B 的读出权重",
        "同一历史的值向量和类别偏置照常使用，两个查询的微柱权重互换。类别变化按单题统计，权重总变差是两组权重绝对差之和的一半，最高权重变化率衡量两个查询的首选微柱是否相同。",
        table(["读出", "种子", "正常", "交换", "差值（百分点）", "单题类别变化", "权重总变差", "首选微柱变化"], swap_rows),
        "## 单微柱读出干预",
        "先在验证集逐个关闭一个微柱的输出贡献，按 A、B 的单题正确率差值各选一个最偏向的微柱，再到独立测试集复测。关闭时保留其他微柱的权重，微柱编号从 0 开始。正数表示掉分。",
        table(["读出", "种子", "验证集选择偏向", "微柱", "A 单题掉分（百分点）", "B 单题掉分（百分点）"], ablations),
    ]
    (root / "README.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
