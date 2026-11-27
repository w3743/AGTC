"""Verify the paired Optdigits run and write the quantitative study report."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev


ARMS = ("dense", "fixed", "random", "gradient")
SEEDS = (0, 1, 2)
LABELS = {"dense": "原版密集", "fixed": "固定稀疏", "random": "随机补边", "gradient": "梯度补边"}
REWIRE_STEPS = list(range(40, 441, 40))
VALIDATION_STEPS = list(range(20, 481, 20))
REPORT_STEPS = (60, 120, 200, 480)
ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, context):
    if not condition:
        raise ValueError(context)


def verify(out, reference):
    records = {arm: [read_json(out / f"{arm}_seed{seed}.json") for seed in SEEDS] for arm in ARMS}
    repro = []
    for seed in SEEDS:
        paired = [records[a][seed] for a in ARMS]
        dense, fixed, random, gradient = paired
        for field in ("device", "hardware_name", "torch_version", "split_seed", "split_sha256",
                      "archive_sha256", "source_sha256", "batch_schedule_sha256", "initial_route_rng_sha256",
                      "final_route_rng_sha256", "initial_base_parameters_sha256",
                      "initial_untouched_parameters_sha256", "parameters", "route_noise_std"):
            require(all(r[field] == dense[field] for r in paired), (seed, field))
        for field in ("initial_mask", "initial_parameters_sha256"):
            require(fixed[field] == random[field] == gradient[field], (seed, field))
        require(dense["device"] == "cuda" and "5070 Ti Laptop" in dense["hardware_name"], "expected experiment GPU")
        for r in paired:
            arm = r["arm"]
            require(r["optimizer_updates"] == 480 and r["active_k"] == 5, (seed, arm, "update budget"))
            require([c["step"] for c in r["curve"]] == VALIDATION_STEPS, (seed, arm, "validation schedule"))
            require(all(c["mean_k"] == 5 for c in r["curve"]), (seed, arm, "fixed K5"))
            require(r["final_test"]["count"] == 1797, (seed, arm, "official test"))
            require(hashlib.sha256((out / r["checkpoint"]).read_bytes()).hexdigest() == r["checkpoint_sha256"],
                    (seed, arm, "checkpoint SHA"))
            expected_steps = REWIRE_STEPS if arm in ("random", "gradient") else []
            require([e["step"] for e in r["rewires"]] == expected_steps, (seed, arm, "rewiring schedule"))
            if arm != "dense":
                masks = [r["initial_mask"], *[e["mask"] for e in r["rewires"]], r["final_mask"]]
                require(all(m["edges"] == 768 and m["indegree_min"] == m["indegree_max"] == 4 for m in masks),
                        (seed, arm, "indegree"))
                if expected_steps:
                    require(all(e["replaced"] == 192 for e in r["rewires"]), (seed, arm, "rewiring count"))
                require(masks[-1] == masks[-2], (seed, arm, "final mask"))
                require([s["seed"] for s in r["shuffled_test"]] == [81001, 81002, 81003],
                        (seed, arm, "intervention seeds"))
                require(len({s["mask"]["sha256"] for s in r["shuffled_test"]}) == 3 and
                        len({s["weight_pairs_sha256"] for s in r["shuffled_test"]}) == 1,
                        (seed, arm, "intervention preservation"))
                for shuffle in r["shuffled_test"]:
                    test = shuffle["test"]
                    net = shuffle["wrong_to_correct"] - shuffle["correct_to_wrong"]
                    require(test["count"] == 1797 and test["mean_k"] == 5 and
                            net == test["correct"] - r["final_test"]["correct"], (seed, arm, "intervention metrics"))
        for arm in ("random", "gradient"):
            require(records[arm][seed]["curve"][0]["val_correct"] == fixed["curve"][0]["val_correct"] and
                    records[arm][seed]["curve"][1]["train_batch_loss"] == fixed["curve"][1]["train_batch_loss"],
                    (seed, arm, "pre-rewire trajectory"))
        old = read_json(reference / f"old_seed{seed}.json")
        for field in ("split_sha256", "batch_schedule_sha256", "hardware_name", "torch_version",
                      "initial_route_rng_sha256", "final_route_rng_sha256", "route_noise_std", "parameters"):
            require(dense[field] == old[field], (seed, field, "historical match"))
        require([c["step"] for c in old["curve"]] == VALIDATION_STEPS, (seed, "historical validation steps"))
        validate = [now["val_correct"] == was["val_correct"] for now, was in zip(dense["curve"], old["curve"])]
        confusion_match = dense["final_test"]["confusion"] == old["final_test"]["confusion"]
        repro.append(dict(seed=seed, validation_points_matching=sum(validate), validation_points=len(validate),
                          test_correct_match=dense["final_test"]["correct"] == old["final_test"]["correct"],
                          test_confusion_match=confusion_match,
                          initial_parameters_match=dense["initial_parameters_sha256"] == old["initial_parameters_sha256"]))
    hashes = records["dense"][0]["source_sha256"]
    for filename, digest in hashes.items():
        require(hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == digest, (filename, "source SHA"))
    return records, repro


def plot(out, records):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, layout="constrained")
    for arm, runs in records.items():
        val_by_step = list(zip(*[[row["val_acc"] * 100 for row in r["curve"]] for r in runs]))
        mean_val = [mean(v) for v in val_by_step]
        spread = [stdev(v) for v in val_by_step]
        seconds = [mean(row["train_seconds"] for row in rows) for rows in zip(*(r["curve"] for r in runs))]
        for ax, horizontal in zip(axes, [VALIDATION_STEPS, seconds]):
            line, = ax.plot(horizontal, mean_val, marker=".", markersize=3, label=arm)
            ax.fill_between(horizontal, [a - b for a, b in zip(mean_val, spread)],
                            [a + b for a, b in zip(mean_val, spread)], color=line.get_color(), alpha=0.1)
    for ax in axes:
        ax.axhline(80, ls="--", color="gray", lw=0.8)
        ax.grid(alpha=0.25)
    axes[0].set(xlabel="Optimizer updates", ylabel="Validation accuracy (%)")
    axes[1].set(xlabel="Mean cumulative training time (s)")
    axes[1].legend(loc="lower right")
    fig.suptitle("Optdigits | 3 paired seeds | mean and sample standard deviation")
    fig.savefig(out / "curves.png", dpi=160)
    plt.close(fig)


def accuracy(run, step):
    row = run["curve"][VALIDATION_STEPS.index(step)]
    return row["val_correct"] / row["val_count"]


def percentages(values):
    return f"{100*mean(values):.2f}% ± {100*stdev(values):.2f}"


def paired_test_delta(run, control):
    return 100 * (run["final_test"]["correct"] - control["final_test"]["correct"]) / 1797


def aggregate(records):
    stats = {}
    for arm, runs in records.items():
        hits = [r["first_val_at_80"] for r in runs if r["first_val_at_80"] is not None]
        scores = [r["final_test"]["correct"] / 1797 for r in runs]
        summary = dict(final_test_mean=mean(scores), final_test_sample_sd=stdev(scores),
                       final_test_per_seed=scores, final_training_seconds_mean=mean(r["curve"][-1]["train_seconds"] for r in runs),
                       val_accuracy_means={step: mean(accuracy(r, step) for r in runs) for step in REPORT_STEPS},
                       threshold_hits=len(hits), threshold_steps_mean=mean(h["step"] for h in hits) if hits else None,
                       threshold_seconds_mean=mean(h["train_seconds"] for h in hits) if hits else None)
        shuffles = [(r, s) for r in runs for s in r["shuffled_test"]]
        if shuffles:
            summary["shuffle_delta_mean_pp"] = mean(100 * (s["test"]["correct"] - r["final_test"]["correct"]) / 1797
                                                     for r, s in shuffles)
            summary["shuffle_prediction_changed_mean"] = mean(s["predictions_changed"] / 1797 for _, s in shuffles)
        stats[arm] = summary
    pairs = {}
    for arm, control in (("fixed", "dense"), ("random", "fixed"), ("gradient", "fixed"), ("gradient", "random")):
        deltas = [paired_test_delta(records[arm][seed], records[control][seed]) for seed in SEEDS]
        pairs[f"{arm}_minus_{control}"] = dict(test_delta_mean_pp=mean(deltas), test_delta_per_seed_pp=deltas)
    return dict(arms=stats, paired_tests=pairs)


def report(out, records, repro, summary):
    pair = summary["paired_tests"]["gradient_minus_random"]
    deltas = "、".join(f"{x:+.2f}" for x in pair["test_delta_per_seed_pp"])
    lines = ["# Optdigits 模块内稀疏连边对照", "",
             f"第 480 步官方测试，梯度补边相对随机补边的同种子差值为 {deltas} 个百分点，"
             f"均值 {pair['test_delta_mean_pp']:+.2f} 个百分点。", "",
             "三个训练种子 0、1、2 共用 Optdigits 官方训练集派生的 3060 / 763 训练与验证切分，以及 1797 个官方测试样本。"
             "同一台 RTX 5070 Ti Laptop GPU 串行运行 12 次训练，种子内轮换运行顺序。每组 480 次 AdamW 更新，批大小 32，"
             "学习率 0.001，权重衰减 0.01，梯度裁剪阈值 1.0。模块选择固定 K=5，使用时间平均读出以及原版分类损失、"
             "0.1 倍下一帧损失和 0.1 倍路由损失。", "",
             "只改每个模块隐藏状态到门与候选分支的内部递归连接，两个分支共用掩码。原版每行 12 个候选源，三组稀疏对照"
             "每行保留 4 个。同种子共享底层初始化、批次序列与路由噪声流，稀疏对照起始掩码相同。随机补边与梯度补边"
             "从第 40 次更新后开始，每 40 步都为每行移除同一准则选出的弱边，再分别随机或按未连边的梯度幅度选一个新源。"
             "各更换 11 次，每次 192 条，最后 40 步冻结。新边权重和优化器动量从零起步。", "",
             "![四组模型验证学习曲线](curves.png)", "", "## 学习与最终测试", "",
             "准确率为三个种子的均值 ± 样本标准差，标准差以百分点表示。训练计时包含优化器更新与换边，排除验证、测试、消融与写盘。"
             "每 20 步测一次验证准确率，达到 80% 的步数是首次实测达到阈值的检查点。", "",
             "| 模型 | 登记 / 掩码后参数槽 | 60 步验证 | 120 步验证 | 200 步验证 | 480 步验证 | 480 步官方测试 | 达 80% 种子数 | 达标步 / 秒均值 | 480 步秒数均值 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, runs in records.items():
        hits = [r["first_val_at_80"] for r in runs if r["first_val_at_80"] is not None]
        threshold = f"{mean(h['step'] for h in hits):.1f} / {mean(h['train_seconds'] for h in hits):.2f}" if hits else "未达到"
        val = " | ".join(percentages([accuracy(r, t) for r in runs]) for t in REPORT_STEPS)
        test = percentages([r["final_test"]["correct"] / 1797 for r in runs])
        lines.append(f"| {LABELS[arm]} | {runs[0]['parameters']} / {runs[0]['unmasked_parameters']} | {val} | {test} | "
                     f"{len(hits)}/3 | {threshold} | {mean(r['curve'][-1]['train_seconds'] for r in runs):.2f} |")
    lines.extend(["", "| 种子 | 原版达标步 / 秒 | 固定达标步 / 秒 | 随机达标步 / 秒 | 梯度达标步 / 秒 | 固定 − 原版 测试百分点 | "
                  "随机 − 固定 | 梯度 − 固定 | 梯度 − 随机 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for seed in SEEDS:
        hits = [records[arm][seed]["first_val_at_80"] for arm in ARMS]
        thresholds = " | ".join(f"{h['step']} / {h['train_seconds']:.2f}" if h else "未达到" for h in hits)
        diffs = " | ".join(f"{paired_test_delta(records[a][seed], records[b][seed]):+.2f}"
                           for a, b in (("fixed", "dense"), ("random", "fixed"), ("gradient", "fixed"), ("gradient", "random")))
        lines.append(f"| {seed} | {thresholds} | {diffs} |")
    lines.extend(["", "## 同一组第 480 步权重下的布线打乱", "",
                  "在官方测试集上逐行改排连边源，保持每个目标的 4 入度和 4 对门/候选权值，按干预后的连边重新运行完整序列。"
                  "三个稀疏组均使用排列种子 81001、81002、81003。每个模型先计算正常预测，每次干预后恢复原状态并核验权重及掩码摘要。"
                  "表中准确率差为打乱减正常，预测变化包含由一个错误类别变为另一错误类别。", "",
                  "| 模型 | 种子 | 正常测试 | 打乱测试均值 | 各排列准确率差（百分点） | 各排列预测变化率 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for arm in ARMS[1:]:
        for r in records[arm]:
            base = r["final_test"]["correct"] / 1797
            altered = [s["test"]["correct"] / 1797 for s in r["shuffled_test"]]
            delta = " / ".join(f"{100*(a-base):+.2f}" for a in altered)
            changed = " / ".join(f"{s['predictions_changed']/1797:.2%}" for s in r["shuffled_test"])
            lines.append(f"| {LABELS[arm]} | {r['seed']} | {base:.2%} | {mean(altered):.2%} | {delta} | {changed} |")
    lines.append("")
    lines.append("按每组 3 种子 × 3 排列平均，" + "，".join(
        f"{LABELS[arm]}准确率变化 {summary['arms'][arm]['shuffle_delta_mean_pp']:+.2f} 个百分点、"
        f"预测变化率 {summary['arms'][arm]['shuffle_prediction_changed_mean']:.2%}" for arm in ARMS[1:]) + "。")
    lines.extend(["", "## 原版复现", "",
                  "与同卡此前 `optdigits_selfloop_v1` 的旧版对比。各种子的切分、批次、路由随机状态摘要及软件环境一致。", "",
                  "| 种子 | 初始权重摘要一致 | 验证正确数一致检查点 | 测试正确数一致 | 测试混淆矩阵一致 |",
                  "| --- | --- | ---: | --- | --- |"])
    for r in repro:
        flags = {k: "是" if r[k] else "否" for k in ("initial_parameters_match", "test_correct_match", "test_confusion_match")}
        lines.append(f"| {r['seed']} | {flags['initial_parameters_match']} | {r['validation_points_matching']}/{r['validation_points']} | "
                     f"{flags['test_correct_match']} | {flags['test_confusion_match']} |")
    lines.extend(["", "每臂每种子的 JSON 记录数据与代码摘要、24 个验证点、换边、最终测试和逐排列预测变化数。"
                  "`curves.csv` 是同一批验证点的表格，`.pt` 保存第 480 步权重及适用的稀疏掩码。"
                  "复现推理时按检查点配置构建模型，稀疏组先挂载对应的连边控制器，再载入状态。", "",
                  "结果覆盖一个数据切分和三个训练种子。PyTorch 仍以稠密算子计算加掩码的权重，计时反映本次实现的训练耗时。", ""])
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "internal_rewire_optdigits_v1")
    parser.add_argument("--reference", type=Path, default=ROOT / "runs" / "optdigits_selfloop_v1")
    args = parser.parse_args()
    records, repro = verify(args.out, args.reference)
    with (args.out / "curves.csv").open("w", newline="", encoding="utf-8") as stream:
        columns = ["arm", "seed", *records["dense"][0]["curve"][0]]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for arm, runs in records.items():
            for r in runs:
                writer.writerows(dict(arm=arm, seed=r["seed"], **row) for row in r["curve"])
    (args.out / "verification.json").write_text(json.dumps(dict(reproduction=repro), indent=2) + "\n", encoding="utf-8")
    summary = aggregate(records)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot(args.out, records)
    report(args.out, records, repro, summary)


if __name__ == "__main__":
    main()
