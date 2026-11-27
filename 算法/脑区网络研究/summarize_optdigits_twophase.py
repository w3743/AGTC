"""Validate paired Optdigits 2+3 runs and render their report."""

import argparse
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from summarize_optdigits_selfloop import (
    CHECKPOINTS, SEEDS, STEPS, check_ablation, crossing, delta, pct, plt, read, require, table,
)


ARMS = ("old", "stale", "fresh")
LABELS = {"old": "原版", "stale": "2+3 stale", "fresh": "2+3 fresh"}
COLORS = {"old": "#4b5563", "stale": "#b45309", "fresh": "#087e81"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_accuracy(acc, correct, count, context):
    require(0 <= correct <= count and isclose(acc, correct / count, abs_tol=1e-7), context)


def check_flip(record, prefix, normal, switched, count, context):
    changed, ctw, wtc = (record[f"{prefix}_{key}"] for key in (
        "predictions_changed", "correct_to_wrong", "wrong_to_correct",
    ))
    check_ablation(normal, switched, count, changed, ctw, wtc, context)
    require(record[f"{prefix}_net_correct_change"] == switched - normal, context)
    return changed, ctw, wtc, changed - ctw - wtc


def check_test(final, path):
    require(final["count"] == 1797 and final["mean_k"] == 5, path)
    check_accuracy(final["accuracy"], final["correct"], 1797, path)
    confusion = final["confusion"]
    require(len(confusion) == 10 and all(len(row) == 10 and min(row) >= 0 for row in confusion), path)
    require(sum(map(sum, confusion)) == 1797 and sum(confusion[i][i] for i in range(10)) == final["correct"], path)


def same_fields(records, fields, context):
    for field in fields:
        values = {json.dumps(record[field], sort_keys=True) for record in records}
        require(len(values) == 1, (context, field))


def load_runs(directory):
    metadata = read(directory / "config.json")
    encoded = json.dumps(metadata["config"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    require(hashlib.sha256(encoded).hexdigest() == metadata["config_sha256"], directory)
    config = metadata["config"]
    require((config["dataset"], config["steps"], config["eval_every"], config["active_k"], config["phase_sizes"])
            == ("Optdigits", 480, 20, 5, [2, 3]), directory)
    source_dir = Path(__file__).resolve().parent
    for name, digest in metadata["source_sha256"].items():
        require(sha256(source_dir / name) == digest, name)
    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            path = directory / f"{arm}_seed{seed}.json"
            record = read(path)
            same_fields([record, metadata], metadata, path)
            require((record["arm"], record["seed"]) == (arm, seed), path)
            require(record["split_sizes"] == [3060, 763, 1797], path)
            curve = record["curve"]
            require(tuple(point["step"] for point in curve) == STEPS, path)
            times = [0.0, *(point["train_seconds"] for point in curve)]
            require(all(isfinite(b) and b > a for a, b in zip(times, times[1:])), path)
            for point in curve:
                require(point["val_count"] == 763 and point["active_k"] == point["mean_k"] == 5, path)
                require(isfinite(point["train_batch_loss"]), path)
                check_accuracy(point["val_acc"], point["val_correct"], 763, path)
                if arm == "fresh":
                    switched = point["val_correct_at_stale"]
                    check_accuracy(point["val_acc_at_stale"], switched, 763, path)
                    check_flip(point, "val", point["val_correct"], switched, 763, path)
            final = record["final_test"]
            check_test(final, path)
            if arm == "fresh":
                switched = record["final_test_at_stale"]
                check_test(switched, path)
                check_flip(record, "test", final["correct"], switched["correct"], 1797, path)
                checkpoint = directory / record["checkpoint"]
                require(sha256(checkpoint) == record["checkpoint_sha256"], checkpoint)
            record["at"] = {point["step"]: point for point in curve}
            runs[arm, seed] = record
        same_fields([runs[arm, seed] for arm in ARMS], (
            "batch_schedule_sha256", "initial_parameters_sha256", "initial_route_rng_sha256",
            "final_route_rng_sha256",
        ), seed)
        seed_runs = [runs[arm, seed] for arm in ARMS]
        same_fields(seed_runs, ("arm_order",), seed)
        order = seed_runs[0]["arm_order"][str(seed)]
        require(sorted(order) == sorted(ARMS), seed)
        for record in seed_runs:
            require(record["arm_position"] == order.index(record["arm"]) + 1, seed)
        for points in zip(*(record["curve"] for record in seed_runs)):
            same_fields(points, ("route_rng_sha256",), (seed, points[0]["step"]))
    for arm in ARMS:
        require({runs[arm, seed]["arm_position"] for seed in SEEDS} == {1, 2, 3}, arm)
    same_fields(list(runs.values()), (
        "parameters", "route_noise_std", "config", "source_sha256", "split_sha256",
        "archive_sha256", "split_seed", "device", "hardware_name", "torch_version", "checkpoint_steps",
    ), "nine runs")
    return runs


def accuracies(record):
    return [record["at"][step]["val_acc"] for step in CHECKPOINTS] + [record["final_test"]["accuracy"]]


def accuracy_table(runs):
    rows = []
    for seed in (*SEEDS, "均值"):
        values = {
            arm: list(map(mean, zip(*(accuracies(runs[arm, s]) for s in SEEDS))))
            if seed == "均值" else accuracies(runs[arm, seed])
            for arm in ARMS
        }
        for arm in ARMS:
            rows.append([seed, LABELS[arm], *map(pct, values[arm])])
        rows.append([seed, "fresh − stale", *[delta(a - b) for a, b in zip(values["fresh"], values["stale"])]])
    return table(["种子", "模型或差值", "60 步验证", "120 步验证", "200 步验证", "480 步验证", "官方测试"], rows)


def time_table(runs):
    rows = []
    for seed in SEEDS:
        hits = {arm: crossing(runs[arm, seed]) for arm in ARMS}
        for arm, hit in hits.items():
            total = runs[arm, seed]["at"][480]["train_seconds"]
            step, seconds = (hit[0], f"{hit[1]:.3f}") if hit else ("未达到", "—")
            rows.append([seed, LABELS[arm], step, seconds, f"{total:.3f}"])
        fresh, stale = hits["fresh"], hits["stale"]
        step, seconds = (f"{fresh[0] - stale[0]:+d}", f"{fresh[1] - stale[1]:+.3f}") if fresh and stale else ("—", "—")
        total = runs["fresh", seed]["at"][480]["train_seconds"] - runs["stale", seed]["at"][480]["train_seconds"]
        rows.append([seed, "fresh − stale", step, seconds, f"{total:+.3f}"])
    for arm in ARMS:
        records = [runs[arm, seed] for seed in SEEDS]
        hits = [hit for record in records if (hit := crossing(record))]
        step, seconds = (f"{mean(h[0] for h in hits):.1f}", f"{mean(h[1] for h in hits):.3f}") if hits else ("—", "—")
        total = mean(record["at"][480]["train_seconds"] for record in records)
        rows.append([f"均值（达标 {len(hits)}/3）", LABELS[arm], step, seconds, f"{total:.3f}"])
    return table(["种子", "模型或差值", "达标步数", "达标秒数", "480 步秒数"], rows)


def switch_table(runs):
    rows = []
    for step in (*CHECKPOINTS, None):
        for seed in SEEDS:
            record = runs["fresh", seed]
            if step is None:
                normal, switched = record["final_test"], record["final_test_at_stale"]
                n, a, b = normal["count"], normal["correct"], switched["correct"]
                flip = check_flip(record, "test", a, b, n, seed)
            else:
                point = record["at"][step]
                n, a, b = point["val_count"], point["val_correct"], point["val_correct_at_stale"]
                flip = check_flip(point, "val", a, b, n, (seed, step))
            rows.append([step or "官方测试", seed, pct(a / n), pct(b / n), delta((b - a) / n),
                         f"{flip[0]}/{n}（{pct(flip[0] / n)}）", *flip[1:]])
    return table(["验证步数或集合", "种子", "fresh", "切为 stale", "差（百分点）",
                  "类别变化", "正确→错误", "错误→正确", "错误→另一错误"], rows)


def baseline_comparison(prior_directory, runs):
    rows = []
    for seed in SEEDS:
        old, stale = runs["old", seed], runs["stale", seed]
        prior = read(prior_directory / f"old_seed{seed}.json")
        same_fields([old, prior], ("split_sizes", "split_seed", "archive_sha256", "split_sha256",
                                    "readout", "batch_schedule_sha256", "parameters"), seed)
        same_fields([old["config"], prior["config"]], ("steps", "batch_size", "lr", "eval_every"), seed)
        require(tuple(p["step"] for p in prior["curve"]) == STEPS, seed)
        common = set(old["source_sha256"]) & set(prior["source_sha256"])
        source_differences = sorted(name for name in common if old["source_sha256"][name] != prior["source_sha256"][name])
        for label, candidate, baseline in (("原版 − 上轮原版", old, prior), ("stale − 原版", stale, old)):
            val = [a["val_correct"] - b["val_correct"] for a, b in zip(
                candidate["curve"], baseline["curve"],
            )]
            loss = max(abs(a["train_batch_loss"] - b["train_batch_loss"])
                       for a, b in zip(candidate["curve"], baseline["curve"]))
            a, b = candidate["final_test"], baseline["final_test"]
            confusion_max = max(abs(x - y) for left, right in zip(a["confusion"], b["confusion"])
                                for x, y in zip(left, right))
            rows.append([seed, label, f"{val.count(0)}/24", max(map(abs, val)),
                         f"{loss:.8g}", f"{a['correct'] - b['correct']:+d}", confusion_max,
                         "同" if candidate["initial_parameters_sha256"] == baseline["initial_parameters_sha256"] else "不同",
                         ("、".join(f"`{name}`" for name in source_differences) or "无") if baseline is prior else "无"])
    return table(["种子", "比较", "验证正确数一致点", "验证正确数最大绝对差",
                  "记录的训练批损失最大绝对差", "测试正确数差", "测试混淆矩阵单格最大绝对差",
                  "初始化摘要", "共同源码文件中摘要不同项"], rows)


def plot_curves(directory, runs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for arm in ARMS:
        curves = [runs[arm, seed]["curve"] for seed in SEEDS]
        for ax, key in zip(axes, ("step", "train_seconds")):
            for curve in curves:
                ax.plot([p[key] for p in curve], [100 * p["val_acc"] for p in curve],
                        color=COLORS[arm], alpha=0.22, lw=0.9)
            ax.plot([mean(p[key] for p in points) for points in zip(*curves)],
                    [100 * mean(p["val_acc"] for p in points) for points in zip(*curves)],
                    color=COLORS[arm], lw=2.3, label="Original" if arm == "old" else LABELS[arm])
    for ax, xlabel in zip(axes, ("Training updates", "Training time (s)")):
        ax.set(xlabel=xlabel, ylim=(0, 100), xlim=(0, None))
        ax.axhline(80, color="#858b92", ls="--", lw=0.9)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle("Optdigits validation   |   bold: 3-seed mean, faint: individual seeds")
    fig.savefig(directory / "twophase_curves.png", dpi=180)
    plt.close(fig)


def report(directory, prior_directory, runs):
    record = runs["old", 0]
    config = record["config"]
    by_seed = [
        [a - b for a, b in zip(accuracies(runs["fresh", seed]), accuracies(runs["stale", seed]))]
        for seed in SEEDS
    ]
    differences = list(map(mean, zip(*by_seed)))
    fresh = [runs["fresh", seed] for seed in SEEDS]
    switched = [r["final_test_at_stale"]["accuracy"] - r["final_test"]["accuracy"] for r in fresh]
    changed = mean(r["test_predictions_changed"] / r["final_test"]["count"] for r in fresh)
    test_differences = [values[-1] for values in by_seed]
    total_times = {
        arm: mean(runs[arm, seed]["at"][480]["train_seconds"] for seed in SEEDS) for arm in ARMS
    }
    first_differences = [
        next((str(step) for step in STEPS if runs["old", seed]["at"][step]["val_correct"]
              != runs["stale", seed]["at"][step]["val_correct"]), "未观察到")
        for seed in SEEDS
    ]
    audit = []
    if record["config_sha256"] == "948c49968697eb0dfc3a109de4332ee516eba45f4bcf7ac32b9bf240d2010ce1":
        audit.append(
            "同卡 CUDA FP32 补查中，种子 0 首个共同批次的原版与 stale 的 logits、下一块预测损失、"
            "路由损失和总损失均逐位相同。参与反传的 30 个参数张量中，24 个梯度出现舍入级差异，"
            "最大绝对差为 9.31 × 10⁻¹⁰。"
        )
        audit.append(
            "重新加载三个 fresh 权重后，正常和强制 stale 推理均复现了 480 步验证与官方测试的"
            "正确数、混淆矩阵和翻转计数。"
        )
    sections = [
        "# Optdigits 2+3 同一步消息传递对照",
        f"三个种子配对后，fresh 相对 stale 在 60、120、200、480 步验证和官方测试的平均差依次为 "
        f"{'、'.join(map(delta, differences))} 个百分点。官方测试的三个配对差值介于 "
        f"{delta(min(test_differences))} 和 {delta(max(test_differences))} 个百分点。"
        f"固定 fresh 训练权重并将推理切为 stale 后，官方测试准确率平均变化 "
        f"{delta(mean(switched))} 个百分点，平均有 {pct(changed)} 的样本改变了预测类别。",
        "## 实验设置与配对核查",
        "三组每步均一次确定五个有序的活跃模块。原版统一从步初消息读取。"
        "2+3 两阶段实现让排名前两个模块先更新，stale 的后三个模块仍读取步初消息，"
        "fresh 的后三个模块读取前两个模块刚产生的消息。",
        f"训练、验证和官方测试分别为 3060、763 和 1797 条，使用共同数据档案和切分指纹。"
        f"数据切分种子 {record['split_seed']}，训练种子为 0、1、2。每组训练 480 步，"
        f"批大小 {config['batch_size']}，{config['optimizer']} 学习率 {config['lr']}，"
        f"参数量 {record['parameters']}，路由噪声标准差 {record['route_noise_std']}。"
        f"训练设备为 {record['hardware_name']}，PyTorch {record['torch_version']}。"
        "数据加载器校验 UCI 档案的 SHA-256，并保留官方测试文件。",
        "九次运行的训练配置、数据档案与切分摘要及源码摘要一致，源码摘要与当前源码一致。"
        "每个种子的三组初始参数、批次序列、训练开始及结束的路由随机状态摘要一致，"
        "每个检查点的路由随机状态摘要也一致。路由名次仍按各次训练得出的状态决定。"
        "fresh 检查点的 SHA-256 与记录一致。",
        "## 验证学习曲线与官方测试",
        "![Optdigits 两阶段验证学习曲线](twophase_curves.png)",
        "每 20 步验证一次。时间轴粗线在每个检查点取三种子的累计训练时间与准确率均值。"
        "官方测试固定用第 480 步权重。差值用百分点表示。",
        accuracy_table(runs),
        "## 首次观测到验证准确率达到 80%",
        "首次观测按每 20 步一次的检查点确定。时间来自 CUDA 同步后的 perf_counter 时间差，累计各更新块，"
        "排除验证、推理切换与写盘。九次运行在同一进程内串行执行，每个种子轮换组别顺序。"
        "单次测量可能受设备状态影响。达标步数和达标秒数的均值只纳入达到阈值的种子。",
        f"三组 480 步的平均纯训练时间依次为 "
        f"{'、'.join(f'{total_times[arm]:.2f}' for arm in ARMS)} 秒（原版、stale、fresh）。",
        time_table(runs),
        "## 原版跨轮复现与 stale 数值核查",
        f"与上轮 `{prior_directory.name}` 的原版比较了切分、档案、读出、参数量、批次序列和训练预算。"
        "表中比较 24 个验证检查点正确样本数、末次训练批损失记录和官方测试混淆矩阵。"
        "相同的正确样本数或混淆矩阵无法判定逐样本 logits 是否一致。",
        "核心单测中，stale 与原版的 FP64 多步前向逐位相同，梯度在给定容差内一致。"
        "stale 的两路计算在反传时分别累加梯度，浮点加法次序可能不同。",
        *audit[:1],
        f"三个种子首次观察到 stale 与原版验证正确数不同的步数依次为 {'、'.join(first_differences)}。",
        baseline_comparison(prior_directory, runs),
        "## 固定 fresh 权重后切换推理",
        "使用同一检查点和样本，按 stale 方式重新推理整个序列。准确率差为切换后减切换前。"
        "三种翻转类别按切换前后的预测是否正确分类。",
        *audit[1:],
        switch_table(runs),
        "## 复核",
        "逐运行 JSON 保留原始曲线、计时、配对指纹和推理切换计数。"
        "在研究目录运行 `uv run --with matplotlib python summarize_optdigits_twophase.py runs/optdigits_twophase_v1`。",
    ]
    (directory / "README.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    prior = args.prior or args.directory.parent / "optdigits_selfloop_v1"
    runs = load_runs(args.directory)
    report(args.directory, prior, runs)
    plot_curves(args.directory, runs)


if __name__ == "__main__":
    main()
