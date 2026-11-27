"""Verify the nine paired Optdigits runs, then render their curves and report."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {"old": "原版", "direct": "人工直连", "learned": "可学习连接"}
COLORS = {"old": "#34495E", "direct": "#C65A16", "learned": "#007D78"}
SEEDS = range(3)
STEPS = (60, 120, 200, 480)
DIAGNOSTIC_STEPS = (60, 480)


def checked_runs(directory):
    runs = {}
    for arm in LABELS:
        for seed in SEEDS:
            path = directory / f"{arm}_seed{seed}.json"
            if not path.exists():
                raise ValueError(f"尚缺 {path.name}。请在九次训练全部完成后再生成汇总。")
            r = json.loads(path.read_text(encoding="utf-8"))
            if (r["arm"], r["seed"]) != (arm, seed):
                raise ValueError(f"文件身份与文件名不一致：{path}")
            steps = [p["step"] for p in r["curve"]]
            times = [p["train_seconds"] for p in r["curve"]]
            accs = [p["val_acc"] for p in r["curve"]] + [r["final_test"]]
            if steps != list(range(20, 481, 20)):
                raise ValueError(f"验证步数不完整：{path}")
            if not all(0 < t and math.isfinite(t) for t in times) or times != sorted(times):
                raise ValueError(f"训练计时异常：{path}")
            r["at"] = {p["step"]: p for p in r["curve"]}
            for p in r["curve"]:
                if p["val_count"] != 763 or not math.isclose(p["val_acc"], p["val_correct"]/763, abs_tol=1e-7):
                    raise ValueError(f"验证集计数异常：{path}，第 {p['step']} 步")
            if r["test_count"] != 1797 or not math.isclose(r["final_test"], r["test_correct"]/1797, abs_tol=1e-7):
                raise ValueError(f"测试集计数异常：{path}")
            for step in DIAGNOSTIC_STEPS:
                d = r["diagnostics"][str(step)]
                accs.extend(d[k] for k in ("normal", "no_direct", "reset_history", "reset_no_direct"))
                if arm == "learned":
                    accs.extend(d[k] for k in ("gate_mean_replacement", "gate_mean_prediction_change"))
                if len(d["usage"]) != 16 or not math.isclose(sum(d["usage"]), 5.0, abs_tol=1e-4):
                    raise ValueError(f"诊断结果未保持 K=5：{path}，第 {step} 步")
                if not math.isclose(d["normal"], r["at"][step]["val_acc"], abs_tol=1e-6):
                    raise ValueError(f"干预对照与主曲线不一致：{path}，第 {step} 步")
                if arm == "old" and not math.isclose(d["normal"], d["no_direct"], abs_tol=1e-6):
                    raise ValueError(f"原版禁用直连应为恒等干预：{path}")
            if not all(0 <= a <= 1 for a in accs):
                raise ValueError(f"准确率超出范围：{path}")
            if not (r["core_parameters"] <= r["parameters"] < 1.01*r["core_parameters"]):
                raise ValueError(f"参数量超出预算：{path}")
            runs[arm, seed] = r
    for seed in SEEDS:
        for field in ("batch_schedule_sha256", "shared_init_sha256"):
            fingerprints = {runs[arm, seed][field] for arm in LABELS}
            if len(fingerprints) != 1 or len(next(iter(fingerprints))) != 64:
                raise ValueError(f"种子 {seed} 的 {field} 不匹配")
    for arm in LABELS:
        if len({runs[arm, seed]["parameters"] for seed in SEEDS}) != 1:
            raise ValueError(f"{arm} 跨种子参数量不一致")
    for field in ("config", "core_parameters", "source_sha256"):
        if len({json.dumps(r[field], sort_keys=True) for r in runs.values()}) != 1:
            raise ValueError(f"不同训练记录的 {field} 不一致")
    return runs


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def render_curves(directory, runs):
    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    names = {"old": "Original", "direct": "Direct", "learned": "Learned"}
    for arm, name in names.items():
        curves = [runs[arm, seed]["curve"] for seed in SEEDS]
        steps = [p["step"] for p in curves[0]]
        for curve in curves:
            ax.plot(steps, [100 * p["val_acc"] for p in curve], lw=0.9,
                    alpha=0.2, color=COLORS[arm])
        ax.plot(steps, [100 * mean(p["val_acc"] for p in checkpoint)
                        for checkpoint in zip(*curves)], lw=2.5, label=name, color=COLORS[arm])
    ax.axhline(80, color="#787F86", ls="--", lw=0.8)
    ax.set(xlabel="Training updates", ylabel="Validation accuracy (%)", ylim=(0, 100),
           xlim=(0, 480), title="Optdigits   |   bold: 3-seed mean, faint: individual seeds")
    ax.set_xticks([0, 60, 120, 200, 280, 360, 420, 480])
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.17)
    fig.savefig(directory / "readpath_curves.png", dpi=175)
    plt.close(fig)


def reproduce_old(directory, runs):
    path = directory.parent / "optdigits_k_schedule_v1" / "results.json"
    if not path.exists():
        return "未找到上一轮原版记录，跨轮复现待核对。"
    earlier = json.loads(path.read_text(encoding="utf-8"))
    source = runs["old", 0]["source_sha256"]
    common = sorted(set(source) & set(earlier["source_sha256"]))
    changed = [f for f in common if source[f] != earlier["source_sha256"][f]]
    rows = []
    for prior in earlier["runs"]["hard_k5"]:
        seed = prior["seed"]
        new = runs["old", seed]
        old_val = next(p for p in prior["curve"] if p["step"] == 60)
        new_val = new["at"][60]
        if old_val["val_count"] != new_val["val_count"] or prior["final_test"]["count"] != new["test_count"]:
            raise ValueError("跨轮验证或测试样本数不同")
        matches = sum(new["at"][p["step"]]["val_correct"] == p["val_correct"] for p in prior["curve"])
        rows.append([seed, "相同" if prior["batch_schedule_sha256"] == new["batch_schedule_sha256"] else "不同",
                     f"{matches}/{len(prior['curve'])}",
                     f"{100*(new_val['val_correct']-old_val['val_correct'])/new_val['val_count']:+.2f}",
                     f"{100*(new['test_correct']-prior['final_test']['correct'])/new['test_count']:+.2f}"])
    note = "，差异文件为 " + "、".join(changed) if changed else "，已比对的文件全部一致"
    return (f"上一轮记录的设备为 {earlier['hardware_name']}。共同记录 {len(common)} 个源码摘要{note}。"
            "差值为本轮减上一轮，单位为百分点。\n\n" +
            table(["种子", "批次指纹", "验证正确数一致的检查点", "60 步验证差", "480 步测试差"], rows))


def render_report(directory, runs):
    means, paired, doses, details, gates = [], [], [], [], []
    for arm, label in LABELS.items():
        group = [runs[arm, s] for s in SEEDS]
        percentages = [100 * mean(r["at"][step]["val_acc"] for r in group) for step in STEPS]
        percentages.append(100 * mean(r["final_test"] for r in group))
        hits = [next((p for p in r["curve"] if p["val_acc"] >= .8), None) for r in group]
        observed = [h for h in hits if h]
        means.append([label, group[0]["parameters"], *[f"{a:.2f}%" for a in percentages],
                      f"{len(observed)}/3",
                      f"{mean(h['step'] for h in observed):.1f}" if observed else "未达",
                      f"{mean(h['train_seconds'] for h in observed):.2f}" if observed else "未达"])
        for seed, (r, hit) in enumerate(zip(group, hits)):
            base = runs["old", seed]
            deltas = [(r["at"][s]["val_acc"] - base["at"][s]["val_acc"]) * 100 for s in STEPS]
            test_delta = (r["final_test"] - base["final_test"]) * 100
            if arm != "old":
                paired.append([label, seed, *[f"{d:+.2f}" for d in (*deltas, test_delta)]])
            details.append([label, seed, *[f"{100*r['at'][s]['val_acc']:.2f}%" for s in STEPS],
                            f"{100*r['final_test']:.2f}%", hit["step"] if hit else "未达",
                            f"{hit['train_seconds']:.2f}" if hit else "未达"])
        for step in DIAGNOSTIC_STEPS:
            samples = [r["diagnostics"][str(step)] for r in group]
            normal, off, reset, both = [100 * mean(d[k] for d in samples)
                                       for k in ("normal", "no_direct", "reset_history", "reset_no_direct")]
            doses.append([label, step, f"{normal:.2f}%", f"{off:.2f}%", f"{normal-off:+.2f}",
                          f"{reset:.2f}%", f"{normal-reset:+.2f}", f"{both:.2f}%"])
            if arm == "learned":
                for seed, d in enumerate(samples):
                    fixed = d["gate_mean_replacement"]
                    gates.append([seed, step, f"{100*d['normal']:.2f}%", f"{100*fixed:.2f}%",
                                  f"{100*(d['normal']-fixed):+.2f}",
                                  f"{100*d['gate_mean_prediction_change']:.2f}%"])

    checkpoints = [f"{s} 步验证" for s in STEPS]
    gates_vs_direct = []
    for seed in SEEDS:
        learned, direct = runs["learned", seed], runs["direct", seed]
        metric_pairs = [(learned["at"][s]["val_acc"], direct["at"][s]["val_acc"]) for s in STEPS]
        metric_pairs.append((learned["final_test"], direct["final_test"]))
        gates_vs_direct.append([seed, *[f"{100*(a-b):+.2f}" for a, b in metric_pairs]])
    hardware = runs["old", 0]["config"]["hardware"]
    sections = [
        "# Optdigits 读出连接对照",
        f"三个训练种子（0、1、2），每个种子内三组的批次和共享核心初始参数摘要一致。训练和验证源码摘要在九次记录中一致。三组均训练 480 步，在 {hardware} 上计时。下表准确率为三种子平均值，测试列使用第 480 步参数。",
        table(["模型", "参数量", *checkpoints, "最终测试", "达到 80%", "首次达标步数", "首次达标训练秒数"], means),
        "每 20 步验证一次，达标时间取首次观察到验证准确率至少为 80% 的检查点。均值仅包含达到阈值的种子。纯训练计时排除验证和诊断。",
        "![三种模型的验证学习曲线](readpath_curves.png)",
        "## 同种子相对原版的差值",
        "下表单位为百分点。每个差值由同一次数据划分、同一种子和批次序列的两组准确率相减得到。三个种子使用同一验证集和测试集，可观察差值方向和波动。",
        table(["模型", "种子", *checkpoints, "最终测试"], paired),
        "可学习连接相对人工直连的差值（百分点），用于判断允许门因模块而异后能否获得额外收益。",
        table(["种子", *checkpoints, "最终测试"], gates_vs_direct),
        "## 推理时禁用直连与清空历史",
        "两种干预分别在同一检查点独立执行。下降量为正常验证准确率减去对应干预准确率（百分点），正值表示对该路径有依赖。",
        table(["模型", "训练步数", "正常", "禁用直连", "禁用下降", "逐行清空历史", "清空下降", "同时禁用与清空"], doses),
        "## 可学习连接的模块差异",
        "保留相同输入、路由和分类权重，推理时将各模块的门替换为按正常验证激活频率加权的均值。预测变化统计硬类别发生变化的样本比例。连接干预揭示已训练模型对该连接的依赖；训练提速的机制还需要独立训练对照。",
        table(["种子", "训练步数", "原门", "均值门", "替换下降（百分点）", "预测变化"], gates),
        "## 逐种子成绩与训练用时",
        table(["模型", "种子", *checkpoints, "最终测试", "首次达 80% 步数", "纯训练秒数"], details),
        "## 与上一轮固定 K=5 的复现核对",
        reproduce_old(directory, runs),
        "每个原始文件保存整条验证曲线、干预记录和批次摘要。例如 [原版种子 0](old_seed0.json)、[人工直连种子 0](direct_seed0.json)、[可学习连接种子 0](learned_seed0.json)。"
    ]
    (directory / "README.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    runs = checked_runs(args.directory)
    render_curves(args.directory, runs)
    render_report(args.directory, runs)
