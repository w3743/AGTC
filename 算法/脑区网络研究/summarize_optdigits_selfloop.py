"""Check paired Optdigits self-loop runs and render their report and figures."""

import argparse
import hashlib
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEEDS = (0, 1, 2)
ARMS = ("old", "self")
STEPS = tuple(range(20, 481, 20))
CHECKPOINTS = (60, 120, 200, 480)
LABELS = {"old": "原版", "self": "可学习自环"}
COLORS = {"old": "#42536a", "self": "#007d78"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, context):
    if not ok:
        raise ValueError(context)


def check_ablation(normal, disabled, count, changed, correct_to_wrong, wrong_to_correct, context):
    require(0 <= normal <= count and 0 <= disabled <= count, context)
    require(0 <= correct_to_wrong <= normal and 0 <= wrong_to_correct <= count - normal, context)
    require(correct_to_wrong + wrong_to_correct <= changed <= count, context)
    require(disabled == normal - correct_to_wrong + wrong_to_correct, context)


def load_runs(directory):
    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            path = directory / f"{arm}_seed{seed}.json"
            record = read(path)
            require((record["arm"], record["seed"]) == (arm, seed), path)
            require(record["dataset"] == "Optdigits" and record["split_sizes"] == [3060, 763, 1797], path)
            require(record["config"]["steps"] == 480 and record["config"]["eval_every"] == 20, path)
            curve = record["curve"]
            require(tuple(p["step"] for p in curve) == STEPS, path)
            times = [0.0] + [p["train_seconds"] for p in curve]
            require(all(isfinite(b) and b > a for a, b in zip(times, times[1:])), path)
            record["at"] = {p["step"]: p for p in curve}
            for point in curve:
                require(point["val_count"] == 763 and point["active_k"] == 5, path)
                require(isclose(point["mean_k"], 5, abs_tol=1e-7), path)
                require(isclose(point["val_acc"], point["val_correct"] / 763, abs_tol=1e-7), path)
                weights = point["self_loop_weights"]
                require(len(weights) == 16 and all(isfinite(w) and abs(w) <= 1 for w in weights), path)
                if arm == "old":
                    require(weights == [0] * 16, path)
                    require(point["val_predictions_changed"] == 0, path)
                require(isclose(point["val_acc_without_self_loops"],
                                point["val_correct_without_self_loops"] / 763, abs_tol=1e-7), path)
                check_ablation(point["val_correct"], point["val_correct_without_self_loops"], 763,
                               point["val_predictions_changed"], point["val_correct_to_wrong"],
                               point["val_wrong_to_correct"], path)
                require(point["val_net_correct_change"] == point["val_correct_without_self_loops"] - point["val_correct"], path)
            require(record["trainable_self_loop_edges"] == (16 if arm == "self" else 0), path)
            require(record["initial_self_loop_weights"] == [0] * 16, path)
            if arm == "self":
                require(record["initial_self_loop_logits"] == [0] * 16, path)
                checkpoint = directory / record["checkpoint"]
                require(hashlib.sha256(checkpoint.read_bytes()).hexdigest() == record["checkpoint_sha256"], checkpoint)
            final = record["final_test"]
            require(final["count"] == 1797 and 0 <= final["correct"] <= 1797, path)
            require(isclose(final["mean_k"], 5, abs_tol=1e-7), path)
            require(isclose(final["accuracy"], final["correct"] / 1797, abs_tol=1e-7), path)
            disabled = record["final_test_without_self_loops"]
            require(disabled["count"] == 1797, path)
            require(isclose(disabled["accuracy"], disabled["correct"] / 1797, abs_tol=1e-7), path)
            check_ablation(final["correct"], disabled["correct"], 1797,
                           record["test_predictions_changed"], record["test_correct_to_wrong"],
                           record["test_wrong_to_correct"], path)
            require(record["test_net_correct_change"] == disabled["correct"] - final["correct"], path)
            if arm == "old":
                require(record["test_predictions_changed"] == 0, path)
            runs[arm, seed] = record
        for field in ("parameters", "batch_schedule_sha256", "initial_shared_parameters_sha256",
                      "initial_route_rng_sha256", "final_route_rng_sha256", "route_noise_std"):
            left, right = (runs[arm, seed][field] for arm in ARMS)
            require(left == right and (not field.endswith("sha256") or len(left) == 64), (seed, field))
    for field in ("config", "source_sha256", "parameters", "route_noise_std", "split_sha256", "archive_sha256",
                  "dataset", "device", "hardware_name", "torch_version", "checkpoint_steps"):
        require(len({json.dumps(r[field], sort_keys=True) for r in runs.values()}) == 1, field)
    return runs


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     [headers, ["---"] * len(headers), *rows])


def pct(value):
    return f"{100 * value:.2f}%"


def delta(value):
    return f"{100 * value:+.2f}"


def accuracies(record):
    return [record["at"][step]["val_acc"] for step in CHECKPOINTS] + [record["final_test"]["accuracy"]]


def crossing(record):
    return next(((p["step"], p["train_seconds"]) for p in record["curve"] if p["val_acc"] >= 0.8), None)


def prior_comparison(directory, runs):
    rows = []
    for seed in SEEDS:
        prior = read(directory.parent / "optdigits_readpath_v1" / f"old_seed{seed}.json")
        current = runs["old", seed]
        for field in ("split_sizes", "split_seed", "archive_sha256", "readout"):
            require(current[field] == prior["config"][field], (seed, field))
        for field in ("steps", "batch_size", "lr", "eval_every"):
            require(current["config"][field] == prior["config"][field], (seed, field))
        require(tuple(p["step"] for p in prior["curve"]) == STEPS, seed)
        require(all(p["val_count"] == 763 for p in prior["curve"]) and prior["test_count"] == 1797, seed)
        matches = sum(current["at"][p["step"]]["val_correct"] == p["val_correct"] for p in prior["curve"])
        common = sorted(set(current["source_sha256"]) & set(prior["source_sha256"]))
        changed_files = [name for name in common if current["source_sha256"][name] != prior["source_sha256"][name]]
        same_files = len(common) - len(changed_files)
        rows.append([seed, prior["config"]["hardware"],
                     "相同" if current["batch_schedule_sha256"] == prior["batch_schedule_sha256"] else "不同",
                     f"{same_files}/{len(common)}", "、".join(f"`{name}`" for name in changed_files) or "—", f"{matches}/24",
                     delta((current["at"][60]["val_correct"] - prior["curve"][2]["val_correct"]) / 763),
                     delta((current["final_test"]["correct"] - prior["test_correct"]) / 1797)])
    return table(["种子", "上轮设备", "批次指纹", "共同源码摘要一致数", "摘要不同的共同文件", "验证正确数一致点",
                  "60 步验证差", "480 步测试差"], rows)


def ablation_table(runs):
    rows = []
    for label, step in (("验证 60 步", 60), ("验证 480 步", 480), ("测试 480 步", None)):
        values = []
        for seed in SEEDS:
            record = runs["self", seed]
            if step is None:
                normal, disabled = record["final_test"], record["final_test_without_self_loops"]
                normal_acc, disabled_acc, count = normal["accuracy"], disabled["accuracy"], normal["count"]
                changes = [record[f"test_{field}"] for field in
                           ("predictions_changed", "correct_to_wrong", "wrong_to_correct")]
            else:
                point = record["at"][step]
                normal_acc, disabled_acc, count = point["val_acc"], point["val_acc_without_self_loops"], point["val_count"]
                changes = [point[f"val_{field}"] for field in
                           ("predictions_changed", "correct_to_wrong", "wrong_to_correct")]
            values.append((normal_acc, disabled_acc, *changes))
            rows.append([label, seed, pct(normal_acc), pct(disabled_acc), delta(disabled_acc - normal_acc),
                         f"{changes[0]}/{count}（{pct(changes[0] / count)}）", *changes[1:]])
        normal, disabled, changed, ctw, wtc = map(mean, zip(*values))
        rows.append([label, "均值", pct(normal), pct(disabled), delta(disabled - normal),
                     pct(changed / count), f"{ctw:.1f}", f"{wtc:.1f}"])
    return table(["集合与步数", "种子", "正常", "关闭自环", "准确率差（百分点）", "预测变化", "正确→错误", "错误→正确"], rows)


def weight_tables(runs):
    checkpoints, modules = [], []
    for seed in SEEDS:
        points = runs["self", seed]["at"]
        for step in CHECKPOINTS:
            weights = points[step]["self_loop_weights"]
            checkpoints.append([seed, step, sum(w > 0 for w in weights), sum(w < 0 for w in weights),
                                weights.count(0), f"{mean(map(abs, weights)):.5f}",
                                f"{sqrt(mean(w*w for w in weights)):.5f}",
                                f"{min(weights):+.5f}", f"{max(weights):+.5f}"])
        for index in range(16):
            modules.append([seed, index, *[f"{points[step]['self_loop_weights'][index]:+.5f}" for step in CHECKPOINTS]])
    return (table(["种子", "步数", "正", "负", "零", "平均绝对值", "均方根", "最小", "最大"], checkpoints),
            table(["种子", "模块（从 0 编号）", *map(str, CHECKPOINTS)], modules))


def weight_trend(runs):
    avgs = [mean(abs(w) for seed in SEEDS for w in runs["self", seed]["at"][step]["self_loop_weights"])
            for step in STEPS]
    peaks = STEPS[avgs.index(max(avgs))]
    last = [w for seed in SEEDS for w in runs["self", seed]["at"][480]["self_loop_weights"]]
    return (f"三种子合并的平均绝对值在 20、60、120、200、480 步依次为 "
            f"{'、'.join(f'{avgs[STEPS.index(s)]:.5f}' for s in (20, *CHECKPOINTS))}。"
            f"所记录检查点的峰值为 {max(avgs):.5f}，出现在第 {peaks} 步。"
            f"480 步的 48 个权重中有 {sum(w > 0 for w in last)} 个正值和 {sum(w < 0 for w in last)} 个负值。")


def plot_curves(directory, runs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", sharey=True)
    for arm, name in zip(ARMS, ("Original", "Learned self-loop")):
        curves = [runs[arm, seed]["curve"] for seed in SEEDS]
        times = [mean(p["train_seconds"] for p in column) for column in zip(*curves)]
        accs = [100 * mean(p["val_acc"] for p in column) for column in zip(*curves)]
        for ax, xs in zip(axes, (STEPS, times)):
            ax.plot(xs, accs, color=COLORS[arm], lw=2.4, label=name)
        for curve in curves:
            accuracy = [100 * p["val_acc"] for p in curve]
            for ax, xs in zip(axes, (STEPS, [p["train_seconds"] for p in curve])):
                ax.plot(xs, accuracy, color=COLORS[arm], lw=0.85, alpha=0.25)
    for ax, xlabel in zip(axes, ("Training updates", "Training time (s)")):
        ax.axhline(80, color="#858b92", ls="--", lw=0.9)
        ax.set(xlabel=xlabel, ylim=(0, 100), xlim=(0, None))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle("Optdigits validation   |   bold: 3-seed mean, faint: individual seeds")
    fig.savefig(directory / "selfloop_curves.png", dpi=180)
    plt.close(fig)


def plot_weights(directory, runs):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6), layout="constrained", sharey=True)
    trajectories = []
    for seed in SEEDS:
        curve = runs["self", seed]["curve"]
        trajectories.append(list(zip([0.0] * 16, *(p["self_loop_weights"] for p in curve))))
    limit = max(abs(w) for seed in trajectories for module in seed for w in module) or 1.0
    for ax, seed, weights in zip(axes, SEEDS, trajectories):
        mesh = ax.pcolormesh((0, *STEPS), range(16), weights, cmap="RdBu_r", vmin=-limit, vmax=limit,
                             shading="nearest")
        ax.set(title=f"Seed {seed}", xlabel="Training updates", xticks=[0, 120, 240, 360, 480],
               yticks=list(range(16)))
    axes[0].set_ylabel("Module index")
    axes[0].invert_yaxis()
    fig.colorbar(mesh, ax=axes, label="Effective self-loop weight Aᵢᵢ")
    fig.suptitle("Optdigits learned self-loops   |   common scale across seeds")
    fig.savefig(directory / "selfloop_weights.png", dpi=180)
    plt.close(fig)


def report(directory, runs):
    summary, paired, hits = [], [], []
    for arm in ARMS:
        records = [runs[arm, seed] for seed in SEEDS]
        summary.append([LABELS[arm], records[0]["parameters"], *map(pct, map(mean, zip(*map(accuracies, records))))])
    for seed in SEEDS:
        records = [runs[arm, seed] for arm in ARMS]
        for arm, record in zip(ARMS, records):
            paired.append([seed, LABELS[arm], *map(pct, accuracies(record))])
        paired.append([seed, "自环 − 原版", *[delta(right - left) for left, right in zip(*map(accuracies, records))]])
        hit = list(map(crossing, records))
        cells = [item for h in hit for item in ((h[0], f"{h[1]:.2f}") if h else ("未达到", "—"))]
        differences = [f"{hit[1][0] - hit[0][0]:+d}", f"{hit[1][1] - hit[0][1]:+.2f}"] if all(hit) else ["—", "—"]
        hits.append([seed, *cells, *differences])
    threshold_summary = []
    for arm in ARMS:
        observed = [hit for seed in SEEDS if (hit := crossing(runs[arm, seed])) is not None]
        mean_steps = f"{mean(step for step, _ in observed):.1f}" if observed else "—"
        mean_time = f"{mean(seconds for _, seconds in observed):.2f}" if observed else "—"
        total_time = mean(runs[arm, seed]["at"][480]["train_seconds"] for seed in SEEDS)
        threshold_summary.append([LABELS[arm], f"{len(observed)}/3", mean_steps, mean_time, f"{total_time:.2f}"])
    w_summary, w_modules = weight_tables(runs)
    initial = runs["old", 0]
    config = initial["config"]
    settings = (f"设备为 {initial['hardware_name']}，PyTorch {initial['torch_version']}。"
                f"Optdigits 训练、验证、测试样本数为 {' / '.join(map(str, initial['split_sizes']))}，"
                f"切分种子为 {initial['split_seed']}。批大小 {config['batch_size']}，"
                f"AdamW 学习率 {config['lr']}、权重衰减 0.01，梯度裁剪阈值 1.0，"
                f"路由噪声标准差 {initial['route_noise_std']}，使用时间平均读出。")
    outcome = []
    for label, index in (("60 步验证", 0), ("480 步验证", 3), ("480 步测试", 4)):
        differences = [accuracies(runs["self", seed])[index] - accuracies(runs["old", seed])[index] for seed in SEEDS]
        outcome.append(f"{label}准确率平均变化 {delta(mean(differences))} 个百分点"
                       f"（三个配对差值从 {delta(min(differences))} 至 {delta(max(differences))}）。")
    masked = [runs["self", seed] for seed in SEEDS]
    masked_diff = mean(r["final_test_without_self_loops"]["accuracy"] - r["final_test"]["accuracy"] for r in masked)
    changed = mean(r["test_predictions_changed"] / r["final_test"]["count"] for r in masked)
    outcome.append(f"对已训练自环模型，关闭自环后 480 步测试准确率平均变化 {delta(masked_diff)} 个百分点，"
                   f"平均有 {pct(changed)} 的测试样本改变预测类别。")
    sections = [
        "# Optdigits 可学习自环对照",
        "".join(outcome) + "这些数值描述本次三个种子的配对结果。",
        "## 训练预算与配对核查",
        "三个训练种子 0、1、2。六次训练的配置、源码、数据切分摘要和优化器参数总数一致。每个种子两组的批次序列、除图对角外的共享初始化、训练前后的路由随机数状态摘要一致。两组均为固定 K=5、480 次更新。可学习自环的 16 条对角从零初始化，训练后使用有符号权重。原版的图对角在训练和推理时均屏蔽。",
        settings,
        "## 学习曲线与准确率",
        "![Optdigits 验证学习曲线](selfloop_curves.png)",
        "每 20 步验证一次。右图粗线的横轴为各组在相同更新数上的累计训练时间均值，纵轴为验证准确率均值。第 480 步参数用于测试。",
        table(["模型", "参数总数", "60 步验证", "120 步验证", "200 步验证", "480 步验证", "480 步测试"], summary),
        "同种子准确率差以百分点计。三个训练种子共用数据划分。",
        table(["种子", "模型或差值", "60 步验证", "120 步验证", "200 步验证", "480 步验证", "480 步测试"], paired),
        "## 首次观察到验证准确率达到 80%",
        "20 步检查间隔决定了首次观测步数的分辨率。累计纯训练计时排除验证、消融与写盘。阈值均值按达到阈值的种子计算。差值为自环减原版。实验在每个种子内先运行原版再运行自环，计时差可能包含运行顺序和设备状态的影响。",
        table(["模型", "达到 80%", "达标步数均值", "达标纯训练秒数均值", "480 步纯训练秒数均值"], threshold_summary),
        table(["种子", "原版步数", "原版秒数", "自环步数", "自环秒数", "步数差", "秒数差"], hits),
        "## 原版跨轮复现",
        "与 `optdigits_readpath_v1` 的原版对比。共同的数据档案摘要、切分种子、读出方式和更新设置已核对。逐检查点比较验证正确样本数。准确率差为本轮减上一轮，单位为百分点。",
        prior_comparison(directory, runs),
        "## 同一已训练模型的推理消融",
        "在相同检查点和样本上，将图对角权重置零，从初始状态重新推理整个序列。后续状态、动态消息与路由按干预后的序列重新计算。准确率差为关闭减正常。预测变化率统计类别改变，包含从错误类别变为另一错误类别的样本。",
        ablation_table(runs),
        "## 各模块的有效自环权重",
        "热图记录每个检查点 tanh 变换后的 Aᵢᵢ。训练步数 0 为零初始化。模块按各训练实例的索引编号。",
        "![三个训练种子的模块自环权重随训练变化](selfloop_weights.png)",
        weight_trend(runs),
        w_summary,
        w_modules,
        "## 结果文件",
        "每个模型与种子的 JSON 保留 24 个检查点的准确率、耗时、消融计数和有效自环权重。可学习自环模型同时保存第 480 步检查点。复核表格和图可在研究目录下运行 `uv run --with matplotlib python summarize_optdigits_selfloop.py runs/optdigits_selfloop_v1`。",
    ]
    (directory / "README.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    runs = load_runs(args.directory)
    plot_curves(args.directory, runs)
    plot_weights(args.directory, runs)
    report(args.directory, runs)


if __name__ == "__main__":
    main()
