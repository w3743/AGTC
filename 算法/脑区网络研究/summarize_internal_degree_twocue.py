"""Verify and report the equal-budget two-cue experiments."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARMS = ("dense", "fixed", "uniform", "targeted", "random", "bottom")
NEW_ARMS = ARMS[2:]
GAPS = (64, 128, 256, 512)
LABELS = {"dense": "原版 12 入边", "fixed": "固定 4 入边", "uniform": "统一 5 入边",
          "targeted": "加给最敏感的 4 个模块", "random": "加给随机 4 个模块",
          "bottom": "加给最不敏感的 4 个模块"}
ENGLISH = ("Dense (12)", "Fixed (4)", "Uniform (5)", "Top 4 (8/4)", "Random 4 (8/4)", "Bottom 4 (8/4)")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(columns, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (columns, ["---"] * len(columns), *rows))


def scores_from_raw(root, arm, seed):
    rows = load(root / f"{arm}_seed{seed}.test.json")
    scores, targets = {}, {}
    for row in rows:
        answers = np.asarray(row["targets"])
        predictions = np.asarray(row["probabilities"]).argmax(axis=-1)
        if answers.shape != (128, 3, 2) or predictions.shape != answers.shape:
            raise ValueError(f"Unexpected test data for {arm} seed {seed}")
        score = float((predictions == answers).all(axis=(1, 2)).mean())
        if score != row["joint"]:
            raise ValueError(f"Raw predictions disagree for {arm} seed {seed}")
        scores[row["gap"]] = score
        targets[row["gap"]] = answers.tobytes()
    return scores, targets


def report(root):
    audits = [load(root / f"module_audit_seed{seed}.json") for seed in range(3)]
    scores, runs, comparisons = {}, {}, []
    summary = {(row["arm"], row["seed"]): row for row in load(root / "summary.json")}
    shared_targets = None
    for seed, audit in enumerate(audits):
        initial = set()
        train = set()
        for arm in ARMS:
            result, targets = scores_from_raw(root, arm, seed)
            if shared_targets is None:
                shared_targets = targets
            if targets != shared_targets:
                raise ValueError("Test targets differ across arms")
            scores[arm, seed] = result
            if summary[arm, seed]["primary"] != mean(result[gap] for gap in GAPS):
                raise ValueError("Primary metric mismatch")
            if arm not in NEW_ARMS:
                continue
            run = load(root / f"{arm}_seed{seed}.json")
            runs[arm, seed] = run
            if len(run["degrees"]) != 16 or sum(run["degrees"]) * 12 != 960:
                raise ValueError("Internal budget mismatch")
            if sha256((root / f"{arm}_seed{seed}.pt").read_bytes()).hexdigest() != run["weights_sha256"]:
                raise ValueError("Checkpoint hash mismatch")
            initial.add(run["raw_initial_sha256"])
            train.add(run["train_sha256"])
        if len(initial) != 1 or len(train) != 1:
            raise ValueError("Seed pairing mismatch")
        top = audit["rank"][:4]
        bottom = audit["rank"][-4:]
        random = [i for i, degree in enumerate(runs["random", seed]["degrees"]) if degree == 8]
        actual_top = [i for i, degree in enumerate(runs["targeted", seed]["degrees"]) if degree == 8]
        actual_bottom = [i for i, degree in enumerate(runs["bottom", seed]["degrees"]) if degree == 8]
        if set(actual_top) != set(top) or set(actual_bottom) != set(bottom):
            raise ValueError("Allocation differs from audit ranking")
        draws = [set(sorted(range(16), key=lambda i: (-audit["modules"][i]["drops"][j], i))[:4])
                 for j in range(3)]
        agreement = mean(len(set(top) & draw) for draw in draws)
        comparisons.append([seed, str(top), str(random), str(bottom),
                            f"{agreement:.2f}/4", len(set(top) & set(random))])

    def primary(arm, seed):
        return mean(scores[arm, seed][gap] for gap in GAPS)

    def percent(value):
        return f"{100 * value:.2f}%"

    results = []
    for arm in ARMS:
        by_gap = [mean(scores[arm, seed][gap] for seed in range(3)) for gap in GAPS]
        results.append([LABELS[arm], *[percent(value) for value in by_gap],
                        percent(mean(by_gap)), *[percent(primary(arm, seed)) for seed in range(3)]])
    pairs = []
    for control in ("uniform", "random", "bottom"):
        differences = [100 * (primary("targeted", seed) - primary(control, seed)) for seed in range(3)]
        pairs.append([LABELS[control], *[f"{value:+.2f}" for value in differences],
                      f"{mean(differences):+.2f}"])

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.9), constrained_layout=True)
    palette = ("#6a7883", "#8d9ba5", "#a05224", "#067664", "#356ea2", "#884a8e")
    for arm, label, color in zip(ARMS, ENGLISH, palette):
        series = np.asarray([[scores[arm, seed][gap] * 100 for gap in GAPS] for seed in range(3)])
        ax.plot(GAPS, series.mean(axis=0), "o-", color=color, label=label,
                linewidth=2.6 if arm == "targeted" else 1.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(GAPS, GAPS)
    curve_floor = min(result[gap] for result in scores.values() for gap in GAPS)
    ax.set_ylim(max(0, min(70, 100 * curve_floor - 5)), 104)
    ax.set(xlabel="Distractor steps (unseen during training)", ylabel="Six-query group accuracy (%)")
    ax.grid(alpha=0.18)
    ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=8.5)
    for seed, marker in enumerate(("o", "s", "^")):
        bx.plot(range(4), [100 * primary(arm, seed) for arm in NEW_ARMS], alpha=0.75,
                marker=marker, label=f"Training seed {seed}", color=("#334155", "#5d7390", "#9a642d")[seed])
    bx.set_xticks(range(4), ("Uniform 5", "Top 4", "Random 4", "Bottom 4"))
    pair_floor = min(primary(arm, seed) for arm in NEW_ARMS for seed in range(3))
    bx.set_ylim(max(0, min(70, 100 * pair_floor - 5)), 104)
    bx.set(ylabel="Mean accuracy across 64–512 steps (%)", xlabel="Equal budget of 960 recurrent edges")
    bx.grid(axis="y", alpha=0.18)
    bx.legend(frameon=False, loc="lower left", fontsize=8.5)
    fig.savefig(root / "degree_allocation.png", dpi=180)
    plt.close(fig)

    lines = [
        "# FreeTopo 按模块分配内部递归连接",
        "对上一轮三个固定 4 入边模型逐模块扰动。每次只打乱一个模块，把门控和候选分支的两项权值一起移到新来源，每个单元保留 4 条入边。每个模块做三次，按独立诊断集上 64、128、256 步六题联合正确率的平均下降排序。",
        "四组使用相同的 960 条内部递归边，从相同稠密初值截取权重，且保留同种子原有的 4 入边。统一组为 16×5，另外三组为 4×8 加 12×4。重训 960 步，保留固定 K=5 及原双线索课程和训练样本。每个种子使用同种子的旧模型诊断排名。随机组每个种子预设一次模块抽取，允许与定向组有重合。模块编号从 0 开始。",
        table(["种子", "最敏感四个", "随机四个", "最不敏感四个", "三次单独排序平均找回前四", "随机与最敏感重合"], comparisons),
        "## 独立测试",
        "使用全新预定随机种子生成各延迟 128 组，训练和诊断均未用这组样本。每组包含原始记录和两个反事实版本，共六问，全部正确计一分。旧稠密、旧固定稀疏检查点也在同一测试集复评。划定主指标为 64、128、256、512 四档等权平均。",
        table(["组别", *GAPS, "四档平均", "种子 0", "种子 1", "种子 2"], results),
        "定向组减同种子的对照组，单位为百分点。",
        table(["对照组", "种子 0", "种子 1", "种子 2", "平均"], pairs),
        "![未训练延迟的六题联合正确率](degree_allocation.png)",
        "稀疏训练使用稠密张量中的掩码。960 条指可用的内部递归边，不是运行时计算量。敏感度反映已训练模型对局部接线扰动的反应。定向分配实验另行检验这个信号是否能指导从头训练。",
    ]
    continued = root / "continued"
    if (continued / "summary.json").exists():
        lines.extend(continuation_report(continued, scores))
    (root / "README.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def continuation_report(root, cold_scores):
    records = {(r["arm"], r["seed"]): r for r in load(root / "summary.json")}
    rows, contrasts = [], []
    names = {"unchanged": "保留 768 条边继续训练", **LABELS}
    train_hashes = [set() for _ in range(3)]
    for arm in ("unchanged", *NEW_ARMS):
        values = []
        for seed in range(3):
            record = records[arm, seed]
            row = load(root / f"{arm}_seed{seed}.json")
            checkpoint_hash = sha256((root / f"{arm}_seed{seed}.pt").read_bytes()).hexdigest()
            if checkpoint_hash != row["weights_sha256"] or row["active_edges"] != (768 if arm == "unchanged" else 960):
                raise ValueError("Continuation checkpoint or support mismatch")
            train_hashes[seed].add(row["train_sha256"])
            initial = mean(cold_scores["fixed", seed][gap] for gap in GAPS)
            final = []
            for gap in GAPS:
                evaluation = next(item for item in row["final"] if item["gap"] == gap)
                true = np.asarray(evaluation["targets"])
                guess = np.asarray(evaluation["probabilities"]).argmax(-1)
                final.append(float((guess == true).all(axis=(1, 2)).mean()))
            if record["initial"] != initial or record["final"] != mean(final):
                raise ValueError("Continuation score differs from raw results or prior baseline")
            values.append(mean(final))
        rows.append([names[arm], *[f"{100 * value:.2f}%" for value in values],
                     f"{100 * mean(values):.2f}%"])
        differences = [100 * (records["targeted", seed]["final"] - value)
                       for seed, value in enumerate(values)]
        if arm != "targeted":
            contrasts.append([names[arm], *[f"{delta:+.2f}" for delta in differences],
                              f"{mean(differences):+.2f}"])
    if any(len(hashes) != 1 for hashes in train_hashes):
        raise ValueError("Continuation data differs across arms")
    return [
        "## 在原有模块上增加连接",
        "从同种子固定 4 入边的旧检查点继续训练 240 步。原连接及权重保持到起点，新边从零开始。五组均清空优化器历史并使用同一批新训练样本。四个扩容组每组共 960 条边，原掩码对照保留 768 条边并训练相同步数。加入新边前五组的测试结果一致。",
        table(["组别", "种子 0", "种子 1", "种子 2", "四档平均"], rows),
        "定向增加连接比各对照的同种子差值，单位为百分点。",
        table(["对照组", "种子 0", "种子 1", "种子 2", "平均"], contrasts),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
