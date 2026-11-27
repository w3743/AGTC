"""Check the paired Optdigits routing-budget experiments and render a report."""

import argparse
import hashlib
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from itertools import accumulate
from statistics import mean

from summarize_optdigits_selfloop import (
    CHECKPOINTS, SEEDS, STEPS, accuracies, check_ablation, crossing, delta,
    pct, plt, read, require, table,
)
from summarize_optdigits_twophase import sha256


ARMS = ("old5", "free", "fixed_matched")
LABELS = {"old5": "原版 K=5", "free": "自由 K", "fixed_matched": "匹配固定 K"}
COLORS = {"old5": "#596579", "free": "#087e81", "fixed_matched": "#bb5b19"}
NAMES = {"old5": "Original K=5", "free": "Free K", "fixed_matched": "Matched fixed K"}


def total(histogram):
    return sum(k * count for k, count in enumerate(histogram))


def check_k(stats, expected, context, fixed_k=None, samples=None):
    hist = stats["histogram"]
    require(len(hist) == 17 and hist[0] == 0 and min(hist) >= 0, context)
    require(sum(hist) == stats["count"] == expected, context)
    require(stats["total_active"] == total(hist), context)
    avg = total(hist) / expected
    variance = sum(count * (k - avg) ** 2 for k, count in enumerate(hist)) / expected
    require(isclose(avg, stats["mean"], abs_tol=1e-6), context)
    require(isclose(variance, stats["variance"], abs_tol=1e-5), context)
    if fixed_k is not None:
        require(hist[fixed_k] == expected, context)
    if "by_step_histogram" in stats:
        by_step = stats["by_step_histogram"]
        require(len(by_step) * samples == expected, context)
        require(all(len(row) == 17 and min(row) >= 0 and sum(row) == samples for row in by_step), context)
        require(list(map(sum, zip(*by_step))) == hist, context)
    if "sample_sum_histogram" in stats:
        by_sample = stats["sample_sum_histogram"]
        require(sum(by_sample) == samples and total(by_sample) == total(hist), context)


def check_accuracy(accuracy, correct, samples, context):
    require(0 <= correct <= samples and isclose(accuracy, correct / samples, abs_tol=1e-6), context)


def check_confusion(result, context):
    matrix = result["confusion"]
    require(len(matrix) == 10 and all(len(row) == 10 and min(row) >= 0 for row in matrix), context)
    require(sum(map(sum, matrix)) == result["count"], context)
    require(sum(matrix[i][i] for i in range(10)) == result["correct"], context)


def check_interventions(interventions, native, correct, samples, length, fixed, context):
    require(set(interventions) == {"constant", "permuted"}, context)
    for name, result in interventions.items():
        k = fixed if name == "constant" else None
        check_k(result["k"], samples * length, context, k, samples)
        require(result["count"] == samples, context)
        check_accuracy(result["accuracy"], result["correct"], samples, context)
        check_confusion(result, context)
        check_ablation(correct, result["correct"], samples, result["predictions_changed"],
                       result["correct_to_wrong"], result["wrong_to_correct"], context)
        require(result["net_correct_change"] == result["correct"] - correct, context)
        transitions = result["prediction_transition_counts"]
        require(len(transitions) == 10 and all(len(row) == 10 and min(row) >= 0 for row in transitions), context)
        require(sum(map(sum, transitions)) == samples, context)
        require(samples - sum(transitions[i][i] for i in range(10)) == result["predictions_changed"], context)
        if name == "permuted":
            require(result["k"]["histogram"] == native["histogram"], context)
            require(result["k"]["by_step_histogram"] == native["by_step_histogram"], context)
            require(0 <= result["counts_changed"] <= samples * length, context)
        else:
            require(result["fixed_k"] == fixed, context)


def load_runs(directory):
    metadata = read(directory / "config.json")
    config = metadata["config"]
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    require(hashlib.sha256(encoded).hexdigest() == metadata["config_sha256"], directory)
    require((config["dataset"], config["steps"], config["eval_every"]) == ("Optdigits", 480, 20), directory)
    source_dir = Path(__file__).resolve().parent
    for name, digest in metadata["source_sha256"].items():
        snapshot = directory / "source_snapshot" / name
        path = snapshot if snapshot.is_file() else source_dir / name
        require(sha256(path) == digest, path)
    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            path = directory / f"{arm}_seed{seed}.json"
            record = read(path)
            require(all(record[field] == value for field, value in metadata.items()), path)
            curve = record["curve"]
            train, val, test = record["split_sizes"]
            require((train, val, test) == (3060, 763, 1797), path)
            require((record["arm"], record["seed"]) == (arm, seed), path)
            require(tuple(p["step"] for p in curve) == STEPS, path)
            fixed = record["fixed_k"]
            require((arm == "free" and fixed is None)
                    or (arm != "free" and 1 <= fixed <= 16), path)
            if arm == "old5":
                require(fixed == 5, path)
            length = record["sequence_length"]
            previous_step, previous_time, active = 0, 0.0, 0
            for point in curve:
                step = point["step"]
                context = (path, step)
                elapsed = point["train_seconds"]
                require(isfinite(elapsed) and elapsed > previous_time, context)
                require(isclose(point["train_interval_seconds"], elapsed - previous_time, abs_tol=1e-6), context)
                require(isfinite(point["train_batch_loss"]) and point["val_seconds"] > 0, context)
                require(point["val_count"] == val, context)
                check_accuracy(point["val_acc"], point["val_correct"], val, context)
                positions = (step - previous_step) * config["batch_size"] * length
                check_k(point["train_k"], positions, context, fixed)
                check_k(point["train_clean_k"], positions, context, fixed)
                require(point["examples_seen"] == step * config["batch_size"], context)
                active += point["train_k"]["total_active"]
                require(point["train_cumulative_total_active"] == active, context)
                check_k(point["val_k"], val * length, context, fixed, val)
                if arm == "free" and step in (60, 480):
                    check_interventions(point["val_interventions"], point["val_k"], point["val_correct"],
                                        val, length, round(point["val_k"]["mean"]), context)
                previous_step, previous_time = step, elapsed
            final = record["final_test"]
            require(final["count"] == test, path)
            check_accuracy(final["accuracy"], final["correct"], test, path)
            check_confusion(final, path)
            check_k(final["k"], test * length, path, fixed, test)
            if arm == "free":
                check_interventions(record["test_interventions"], final["k"], final["correct"],
                                    test, length, round(curve[-1]["val_k"]["mean"]), path)
                require(set(record["checkpoints"]) == {"60", "480"}, path)
                for checkpoint in record["checkpoints"].values():
                    require(sha256(directory / checkpoint["file"]) == checkpoint["sha256"], checkpoint["file"])
            record["at"] = {p["step"]: p for p in curve}
            runs[arm, seed] = record
        paired = [runs[arm, seed] for arm in ARMS]
        for field in ("batch_schedule_sha256", "initial_parameters_sha256", "initial_route_rng_sha256",
                      "final_route_rng_sha256", "split_sha256", "archive_sha256", "parameters", "config"):
            require(all(record[field] == paired[0][field] for record in paired), (seed, field))
        for points in zip(*(record["curve"] for record in paired)):
            require(all(p["route_rng_sha256"] == points[0]["route_rng_sha256"] for p in points), seed)
        free, fixed = paired[1:]
        budget = free["matched_budget"]
        training_count = sum(p["train_k"]["count"] for p in free["curve"])
        total_active = free["curve"][-1]["train_cumulative_total_active"]
        require((budget["training_count"], budget["total_active"]) == (training_count, total_active), seed)
        require(isclose(total_active / training_count, budget["training_mean_k"], abs_tol=1e-6), seed)
        require(round(total_active / training_count) == budget["k"], seed)
        require(fixed["matched_budget"] == budget and fixed["fixed_k"] == budget["k"], seed)
        if "reused_from_arm" in fixed:
            old = paired[0]
            require(budget["k"] == 5 and fixed["reused_from_arm"] == "old5", seed)
            require(fixed["curve"] == old["curve"] and fixed["final_test"] == old["final_test"], seed)
    return runs


def accuracy_table(runs):
    rows = []
    for seed in (*SEEDS, "均值"):
        for arm in ARMS:
            values = accuracies(runs[arm, seed]) if seed in SEEDS else list(map(
                mean, zip(*(accuracies(runs[arm, s]) for s in SEEDS))))
            rows.append([seed, LABELS[arm], *map(pct, values)])
    return table(["种子", "模型", "60 步验证", "120 步验证", "200 步验证", "480 步验证", "官方测试"], rows)


def cost_table(runs):
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            record = runs[arm, seed]
            curve = record["curve"]
            count = sum(p["train_k"]["count"] for p in curve)
            active = sum(total(p["train_k"]["histogram"]) for p in curve)
            fixed = record["fixed_k"]
            hit = crossing(record)
            step, seconds = (hit[0], f"{hit[1]:.3f}") if hit else ("未达到", "—")
            active_at_hit = f"{record['at'][step]['train_cumulative_total_active']:,}" if hit else "—"
            rows.append([seed, LABELS[arm], fixed or "—", f"{active:,}", f"{active / count:.4f}",
                         f"{curve[-1]['train_seconds']:.3f}", step, seconds, active_at_hit])
    return table(["种子", "模型", "固定 K", "训练激活总数", "训练平均 K", "480 步训练秒数",
                  "首次 ≥80% 训练步", "首次 ≥80% 训练秒数", "首次 ≥80% 累计激活数"], rows)


def intervention_table(runs):
    rows = []
    for seed in SEEDS:
        record = runs["free", seed]
        for step in (60, 480, "官方测试"):
            if step == "官方测试":
                native = record["final_test"]
                n, correct, stats = native["count"], native["correct"], native["k"]
                interventions = record["test_interventions"]
            else:
                native = record["at"][step]
                n, correct, stats = native["val_count"], native["val_correct"], native["val_k"]
                interventions = native["val_interventions"]
            for mode, label in (("constant", "强制固定"), ("permuted", "按样本打乱")):
                result = interventions[mode]
                changed = result["predictions_changed"]
                ctw, wtc = result["correct_to_wrong"], result["wrong_to_correct"]
                rows.append([seed, step, label, f"{result['k']['mean']:.3f}", pct(correct / n), pct(result["accuracy"]),
                             delta((result["correct"] - correct) / n), f"{changed}/{n}（{pct(changed / n)}）", ctw, wtc,
                             changed - ctw - wtc, f"{result['k']['total_active'] - stats['total_active']:+d}",
                             pct(result["counts_changed"] / stats["count"]) if mode == "permuted" else "—"])
    return table(["种子", "验证步数或集合", "干预", "干预平均 K", "原准确率", "干预准确率", "差（百分点）",
                  "预测改变", "正确→错误", "错误→正确", "错误→另一错误", "激活总数差", "K 被更改的位置占比"], rows)


def distribution_table(runs):
    rows = []
    for seed in SEEDS:
        record = runs["free", seed]
        for step in (*CHECKPOINTS, "官方测试"):
            stats = record["final_test"]["k"] if step == "官方测试" else record["at"][step]["val_k"]
            hist, count = stats["histogram"], stats["count"]
            support = [k for k, n in enumerate(hist) if n]
            mode = max(support, key=hist.__getitem__)
            means = [total(h) / sum(h) for h in stats.get("by_step_histogram", [])]
            sample_hist = stats.get("sample_sum_histogram", [])
            sample_range = [i / record["sequence_length"] for i, n in enumerate(sample_hist) if n]
            rows.append([seed, step, f"{stats['mean']:.3f}", f"{sqrt(stats['variance']):.3f}",
                         f"{support[0]}–{support[-1]}", f"{mode}（{pct(hist[mode] / count)}）",
                         span(means), span(sample_range)])
    return table(["种子", "验证步数或集合", "平均 K", "K 标准差", "实际 K 范围", "众数及占比",
                  "各序列步平均 K 范围", "各样本平均 K 范围"], rows)


def span(values):
    return f"{min(values):.2f}–{max(values):.2f}" if values else "—"


def baseline_table(directory, runs):
    rows = []
    for seed in SEEDS:
        prior = read(directory / f"old_seed{seed}.json")
        old = runs["old5", seed]
        for field in ("split_sizes", "split_seed", "archive_sha256", "split_sha256",
                      "batch_schedule_sha256", "parameters", "initial_parameters_sha256"):
            require(old[field] == prior[field], (seed, field))
        for field in ("steps", "batch_size", "lr", "eval_every"):
            require(old["config"][field] == prior["config"][field], (seed, field))
        require(tuple(p["step"] for p in prior["curve"]) == STEPS, seed)
        pairs = list(zip(old["curve"], prior["curve"]))
        differences = [abs(a["val_correct"] - b["val_correct"]) for a, b in pairs]
        loss = max(abs(a["train_batch_loss"] - b["train_batch_loss"]) for a, b in pairs)
        final, prior_final = old["final_test"], prior["final_test"]
        confusion = max(abs(a - b) for left, right in zip(final["confusion"], prior_final["confusion"])
                        for a, b in zip(left, right))
        rows.append([seed, f"{differences.count(0)}/{len(pairs)}", max(differences),
                     f"{loss:.8g}", f"{final['correct'] - prior_final['correct']:+d}", confusion])
    return table(["种子", "验证正确数一致点", "验证正确数最大差", "记录的批损失最大差",
                  "官方测试正确数差", "测试混淆矩阵单格最大差"], rows)


def plot(directory, runs):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1), layout="constrained")
    for arm in ARMS:
        curves = [runs[arm, seed]["curve"] for seed in SEEDS]
        for ax, key in zip(axes, ("step", "train_seconds")):
            for curve in curves:
                ax.plot([p[key] for p in curve], [100 * p["val_acc"] for p in curve],
                        color=COLORS[arm], alpha=0.20, lw=0.9)
            ax.plot([mean(p[key] for p in points) for points in zip(*curves)],
                    [100 * mean(p["val_acc"] for p in points) for points in zip(*curves)],
                    color=COLORS[arm], lw=2.1, label=NAMES[arm])
    axes[0].set(xlabel="Training updates", ylabel="Validation accuracy (%)")
    axes[1].set(xlabel="Training time (s)")
    for ax in axes[:2]:
        ax.axhline(80, color="#858b92", ls="--", lw=0.9)
        ax.set_ylim(0, 100)
    axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    test_stats = [runs["free", seed]["final_test"]["k"] for seed in SEEDS]
    max_test_k = max(k for stats in test_stats for k, count in enumerate(stats["histogram"]) if count)
    displayed_k = range(1, max_test_k + 1)
    for seed, stats in zip(SEEDS, test_stats):
        axes[2].bar([k + (seed - 1) * 0.25 for k in displayed_k],
                    [100 * stats["histogram"][k] / stats["count"] for k in displayed_k],
                    width=0.23, label=f"Seed {seed}")
    axes[2].set(xlabel="Active modules K", ylabel="Sample-step share (%)", xticks=displayed_k,
                title="Free K on official test")
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(directory / "freek_curves.png", dpi=180)
    plt.close(fig)


def plot_distribution(directory, runs):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    sample_mean_support = []
    for seed in SEEDS:
        record = runs["free", seed]
        curve = record["curve"]
        train, sample = axes[0, seed], axes[1, 2]
        train.plot([p["step"] for p in curve], [p["train_k"]["mean"] for p in curve], label="Train interval")
        train.plot([p["step"] for p in curve], [p["train_clean_k"]["mean"] for p in curve],
                   ls=":", label="Clean route on train states")
        train.plot([p["step"] for p in curve], [p["val_k"]["mean"] for p in curve], label="Validation")
        train.axhline(record["matched_budget"]["k"], color="#858b92", ls="--", label="Matched K")
        train.set(title=f"Seed {seed}", xlabel="Training updates", ylabel="Mean K")
        train.grid(axis="y", alpha=0.2)
        if seed == 0:
            train.legend(frameon=False, fontsize=8)
        stats = record["final_test"]["k"]
        steps = stats["by_step_histogram"]
        position_means = [total(histogram) / sum(histogram) for histogram in steps]
        axes[1, 0].plot(range(1, len(steps) + 1), position_means, marker=".", label=f"Seed {seed}")
        sample_hist = stats["sample_sum_histogram"]
        cumulative = [100 * n / record["final_test"]["count"] for n in accumulate(sample_hist)]
        sample.step([i / len(steps) for i in range(len(cumulative))], cumulative,
                    where="post", label=f"Seed {seed}")
        sample_mean_support.extend(i / len(steps) for i, n in enumerate(sample_hist) if n)
        final_val_steps = record["at"][480]["val_k"]["by_step_histogram"]
        val_means = [total(histogram) / sum(histogram) for histogram in final_val_steps]
        axes[1, 1].plot(range(1, len(val_means) + 1), val_means, marker=".", label=f"Seed {seed}")
    train_limits = [ax.get_ylim() for ax in axes[0]]
    for ax in axes[0]:
        ax.set_ylim(min(low for low, _ in train_limits), max(high for _, high in train_limits))
    for ax, title in zip(axes[1, :2], ("Official test", "Validation at update 480")):
        ax.set(title=title, xlabel="Sequence position", ylabel="Mean K")
        ax.legend(frameon=False, fontsize=8)
    axes[1, 2].set(title="Official test", xlabel="Mean K per sample", ylabel="Cumulative share (%)")
    axes[1, 2].set_xlim(min(sample_mean_support) - 0.15, max(sample_mean_support) + 0.15)
    axes[1, 2].legend(frameon=False, fontsize=8)
    fig.savefig(directory / "freek_distribution.png", dpi=180)
    plt.close(fig)


def report(directory, prior, runs):
    free_accuracy = [accuracies(runs["free", seed]) for seed in SEEDS]
    fixed_accuracy = [accuracies(runs["fixed_matched", seed]) for seed in SEEDS]
    old_accuracy = [accuracies(runs["old5", seed]) for seed in SEEDS]
    differences = [mean(a - b for a, b in zip(free, fixed)) for free, fixed in zip(
        zip(*free_accuracy), zip(*fixed_accuracy))]
    average_times = [mean(runs[arm, seed]["at"][480]["train_seconds"] for seed in SEEDS) for arm in ARMS]
    matched = [runs["free", seed]["matched_budget"] for seed in SEEDS]
    k_summary = "、".join(f"{m['training_mean_k']:.3f} → {m['k']}" for m in matched)
    active_gaps = [delta(m["k"] / m["training_mean_k"] - 1) for m in matched]
    final_distributions = [runs["free", seed]["final_test"]["k"] for seed in SEEDS]
    mode_shares = "、".join(pct(max(s["histogram"]) / s["count"]) for s in final_distributions)
    test_accuracy_gap = mean(free[-1] - old[-1] for free, old in zip(free_accuracy, old_accuracy))
    paired_test_gaps = [delta(free[-1] - fixed[-1]) for free, fixed in zip(free_accuracy, fixed_accuracy)]
    shuffled = [runs["free", seed]["test_interventions"]["permuted"] for seed in SEEDS]
    shuffled_delta = delta(mean(r["net_correct_change"] / r["count"] for r in shuffled))
    shuffled_flips = pct(mean(r["predictions_changed"] / r["count"] for r in shuffled))
    record = runs["old5", 0]
    reused = [str(seed) for seed in SEEDS if "reused_from_arm" in runs["fixed_matched", seed]]
    reuse_note = f"种子 {'、'.join(reused)} 的匹配 K 恰为 5，直接沿用同种子的原版运行结果。" if reused else ""
    sections = [
        "# Optdigits 自由 K 路由对照",
        f"相对于匹配固定 K，自由 K 在 60、120、200、480 步验证及官方测试的三种子平均准确率差依次为 "
        f"{'、'.join(map(delta, differences))} 个百分点。相对原版 K=5，官方测试差为 {delta(test_accuracy_gap)} 个百分点。"
        f"自由 K 相对匹配固定 K 的三次官方测试差分别为 {'、'.join(paired_test_gaps)} 个百分点。"
        f"固定权重并打乱官方测试集的 K 后，准确率平均变化 {shuffled_delta} 个百分点，"
        f"{shuffled_flips} 的样本改变了预测类别。",
        "## 训练设置",
        f"训练、验证和官方测试分别为 3060、763 和 1797 条，每条序列含 {record['sequence_length']} 个时间步。"
        f"训练种子为 0、1、2，每组训练 480 个优化器更新步，每 20 步验证一次。"
        f"批大小 {record['config']['batch_size']}，学习率 {record['config']['lr']}，参数量 {record['parameters']}。"
        f"设备为 {record['hardware_name']}，PyTorch {record['torch_version']}。"
        "同种子的三组使用同一初始化、训练批次和路由随机数状态。"
        "自由 K 将 sparsemax 的正权重支持集作为实际激活集合。"
        "训练保留原版 softmax 直通梯度和消息比例，训练噪声作用于实际选路。",
        "按自由 K 在整个 480 步训练期间的实际平均 K 取整后，从共同初始化重训固定 K。"
        f"种子 0、1、2 的取整前后分别是 {k_summary}。{reuse_note}",
        "## 验证准确率与官方测试",
        "![Optdigits 自由 K 学习曲线及测试集激活分布](freek_curves.png)",
        accuracy_table(runs),
        "## 实际训练激活量、用时与首次达到 80%",
        "训练平均 K 用实际激活数除以训练样本与序列步的组合数。"
        f"匹配固定 K 的训练激活总数相对自由 K 依次变化 {active_gaps[0]}%、{active_gaps[1]}%、"
        f"{active_gaps[2]}%，剩余差异来自整数取整，也限制了将两组准确率差完全归因于动态分配。"
        "实际激活数统计门控后的模块更新。"
        "CUDA 批量前向仍以密集张量计算模块候选更新，实测耗时包括全部计算。",
        "首次达到 80% 以验证检查点计。训练计时包含同步后记录的更新区间和区间内的 K 采集，"
        "排除验证、干预、区间直方图汇总和写盘。耗时对应本目录 `source_snapshot` 中保留的实际运行核心版本。",
        f"原版、自由 K、匹配固定 K 的 480 步纯训练时间均值依次为 "
        f"{'、'.join(f'{t:.3f}' for t in average_times)} 秒。",
        cost_table(runs),
        "## 自由 K 的实际分布",
        "![训练区间、序列位置与样本的 K 分布](freek_distribution.png)",
        "每个 K 计一个样本在一个序列步激活的模块数。样本平均 K 在该样本的整个序列内平均。"
        "训练图的干净路由曲线在含噪训练轨迹的同一状态上按无噪分数计算。"
        "表中的范围分别展示序列位置之间与样本之间的差异。"
        f"官方测试中三个种子最常见的 K 分别占 {mode_shares}。",
        distribution_table(runs),
        "## 固定自由 K 权重后的反事实推理",
        "按样本打乱使用原权重和原输入，在每个序列位置独立地将原始 K 在样本之间重新分配，精确保持该位置的 K 直方图和总激活数。"
        "强制固定把每个样本、每个时刻的 K 设为对应检查点验证平均 K 取整的值。"
        "两项干预均在强制 K 下逐步重新计算路由分数并选前 K 个模块，因此影响会沿序列传播。"
        "准确率与翻转均与原生自由 K 推理比较，每个种子、每个集合使用一次固定种子的打乱。",
        intervention_table(runs),
        "## 原版 K=5 跨轮复现",
        f"与 `{prior.name}` 的原版对比时，核对数据切分、初始参数、批次及训练预算。",
        baseline_table(prior, runs),
        "## 复核",
        "逐运行 JSON 保存原始分布和计数。复核命令为 "
        "`uv run --with matplotlib python summarize_optdigits_freek.py runs/optdigits_freek_v1`。",
    ]
    (directory / "README.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    prior = args.prior or args.directory.parent / "optdigits_twophase_v1"
    runs = load_runs(args.directory)
    report(args.directory, prior, runs)
    plot(args.directory, runs)
    plot_distribution(args.directory, runs)


if __name__ == "__main__":
    main()
