"""Generate the Chinese report and plots from checkpoint and audit evidence."""

import argparse
import json

import matplotlib
import numpy as np
import torch

from selfgen_vehicle_v3_model import MODELS
from selfgen_vehicle_v3_study import GATE_SEEDS, RUN, SEEDS, checkpoint, gate_file


matplotlib.use("Agg")
from matplotlib import pyplot as plt

NAMES = dict(zip(MODELS, ("DevGrow-MI-FreeTopo", "Static-FreeTopo", "Mamba Stable", "Causal Transformer"), strict=True))
SPLITS = ("seen_256", "unseen_256", "unseen_384")
DEV_KEYS = ("safe_arrival", "arrival", "no_collision", "row_clear", "specified_given_any_stop",
            "first_stop_correct_side", "low_charge", "low_resume")
EVAL_KEYS = ("safe_arrival", "arrival", "no_collision", "row_clear", "first_stop_correct_side",
             "during_occlusion_arrival", "fault_arrival_after_onset", "low_charge",
             "low_charged_then_reached", "absolute_departure_step")


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def cell(item):
    if "median" in item:
        return f"{item['median']:.1f}（n={item['n']}）" if item["median"] is not None else "—"
    return f"{item['rate']:.1%}（{item['count']}/{item['n']}）" if item["rate"] is not None else "—"


def table(lines, header, rows):
    lines.extend(["", "| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def curves_plot(records):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), sharex=True)
    panels = (("safe_arrival", "Safe arrival", 50), ("row_clear", "No collision in row", 80),
              ("first_stop_correct_side", "Correct first stop / any", 90), ("late_blackout", "Late blackout probe", 50))
    for (key, heading, threshold), axis in zip(panels, axes.flat, strict=True):
        for label, name, data in records:
            curve = data["curve"]
            series = [p["dev"]["probe"][key]["rate"] if key == "late_blackout" else p["dev"][key]["rate"] for p in curve]
            axis.plot([p["update"] for p in curve], [np.nan if x is None else x * 100 for x in series],
                      ".-", label=f"{label} / {NAMES[name]}")
        axis.set(ylabel="%", title=heading, ylim=(-3, 103))
        axis.axhline(threshold, color="black", linestyle="--", alpha=0.35)
        axis.grid(alpha=0.2)
    axes[1, 0].set_xlabel("Optimizer updates")
    axes[1, 1].set_xlabel("Optimizer updates")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(RUN / "selfgen_vehicle_v3_gate_curves.png", dpi=155)
    plt.close(fig)


def formal_plot(records):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    for key, axis in zip(SPLITS, axes, strict=True):
        for i, name in enumerate(MODELS):
            data = [meta["results"][key]["metrics"]["safe_arrival"]["rate"] * 100
                    for variant, _, meta in records if name == variant]
            if data:
                axis.bar(i, np.mean(data), color=f"C{i}", alpha=0.62)
                axis.plot(i + np.linspace(-0.11, 0.11, len(data)), data, "o", color=f"C{i}", markeredgecolor="black")
        axis.set_title(key)
        axis.set_xticks(range(4), ["DevGrow", "Static", "Mamba", "Transformer"], rotation=26)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Safe arrival (%)")
    fig.tight_layout()
    fig.savefig(RUN / "selfgen_vehicle_v3_formal.png", dpi=155)
    plt.close(fig)


def render(labels):
    chosen = labels[-1]
    records, formal, audits, native = [], [], [], []
    for label in labels:
        for name in MODELS:
            if meta := read(checkpoint(label, name, 0).with_suffix(".json")):
                records.append((label, name, meta))
    for seed in SEEDS:
        for name in MODELS:
            path = checkpoint(chosen, name, seed)
            if info := read(path.with_name(path.stem + "_eval.json")):
                formal.append((name, seed, info))
            if info := read(path.with_name(path.stem + "_audit.json")):
                audits.append((name, seed, info))
        if info := read(RUN / f"selfgen_vehicle_v3_{chosen}_native_s{seed}.json"):
            native.append(info)
    gate = read(gate_file(chosen))
    native_preflight_file = RUN / f"selfgen_vehicle_v3_{chosen}_native_preflight_s0.json"
    native_preflight = read(native_preflight_file)
    status = "通过" if gate and gate["passed"] else "未通过" if gate else "尚未完成"
    lines = [
        "# 履带车窄行闭环 × 发育式自生成拓扑 v3", "",
        f"**{chosen} 的 seed 0 双批门禁{status}。正式评估已产出 {len(formal)}/12 个模型与种子组合。**", "",
        "训练在 Windows 上的 WSL2 Ubuntu 26.04 和 NVIDIA RTX Spark N1X 开展。"
        "原生核验使用桌面 ARM64 C++。30 kg 履带车动力学与加速充电均为离线模拟。"
        "RK3588 的控制周期、尾延迟预算、长时间负载、故障恢复与车辆验收待实测。", "",
        "## Seed 0 开发集", "",
        "开发集固定 384 条未见场景。每组列出最高安全到达的观测点，零安全到达列出最新观测点。"
        "「指定 / 任一点」允许经过另一站后再到指定站。「首停正确」要求首次停靠即选对方向。",
    ]
    rows = []
    for label, name, meta in records:
        curve = meta["curve"]
        row = max(curve, key=lambda item: item["dev"]["safe_arrival"]["count"])
        if row["dev"]["safe_arrival"]["count"] == 0:
            row = curve[-1]
        dev = row["dev"]
        rows.append((label, NAMES[name], f"{row['update']}/{curve[-1]['update']}/{meta['config']['protocol']['updates']}",
                     *(cell(dev[key]) for key in DEV_KEYS), cell(dev["probe"]["late_blackout"])))
    table(lines, ("配方", "模型", "观测 / 已跑 / 计划", "安全到达", "到达", "无碰撞", "行内无碰撞",
                  "指定 / 任一点", "首停正确", "低电充满", "低电续驶到达", "晚遮挡探针"), rows)
    if any(label == "warmv2" for label, _, _ in records):
        lines.append("warmv2 从 v2 的闭环 Mamba 检查点热启动，属于单模型探索。其第 1 次更新结果包含原检查点已有表现。")
    if records:
        curves_plot(records)
        lines.extend(["![Seed 0 开发曲线](selfgen_vehicle_v3_gate_curves.png)", ""])
    diagnostics = []
    for label, name, _ in records:
        path = checkpoint(label, name, 0)
        source = path.with_name(path.stem + "_diagnostic.json")
        result = read(source)
        if result:
            diagnostics.append((label, name, source.name, result))
    if diagnostics:
        lines.extend(["## 独立复测与提示因果检验", "",
                      "固定后缀检验重放两条原始传感器轨迹，只替换第 9–14 步的指令视觉。"
                      "双正确率要求同一帧的两个相反指令都被探针正确解码。"
                      "转向符合比例检查出口段转向差的符号。正向符合率可在转向幅度很小时接近 100%。"])
        def percentage(value):
            return "—" if value is None else f"{value:.1%}"
        rows = []
        for label, name, filename, result in diagnostics:
            for seed, trial in result["trials"].items():
                metrics = trial["metrics"]
                fixed = trial["common_suffix"]
                rows.append((label, NAMES[name], result["checkpoint_update"], seed,
                             *(cell(metrics[key]) for key in ("safe_arrival", "row_clear", "first_stop_correct_side", "low_charge")),
                             percentage(fixed["late_probe_both_correct"]),
                             percentage(fixed["command_aligned_turn_fraction"]),
                             f"{fixed['command_aligned_turn_delta_mean']:.3f}"
                             if fixed["command_aligned_turn_delta_mean"] is not None else "—"))
        table(lines, ("配方", "模型", "检查点", "场景种子", "安全到达", "行内无碰撞", "首停正确", "低电充满",
                      "固定后缀双正确", "转向差跟随指令", "平均转向差"), rows)
        for label, name, filename, _ in diagnostics:
            lines.append(f"- [{label} {NAMES[name]} 独立复测与提示重放]({filename})")
        lines.append("")
        if gate is None:
            blockers = [NAMES[name] for label, name, _, result in diagnostics
                        if label == chosen and set(result["trials"]) == set(map(str, GATE_SEEDS))
                        and any(t["metrics"]["safe_arrival"]["rate"] < 0.5 for t in result["trials"].values())]
            if blockers:
                lines[2] = (f"**{chosen} 已确认 {'、'.join(blockers)} 低于 50% 双批门禁。"
                            f"正式评估已产出 {len(formal)}/12 个模型与种子组合。**")
    reference_file = RUN / "selfgen_vehicle_v3_v2_reference.json"
    if reference := read(reference_file):
        lines.append("v2 闭环检查点在同一对留出场景上的复测。")
        table(lines, ("场景种子", "安全到达", "行内无碰撞", "首停正确", "低电充满"),
              [(seed, *(cell(trial["metrics"][key]) for key in
                        ("safe_arrival", "row_clear", "first_stop_correct_side", "low_charge")))
               for seed, trial in reference["trials"].items()])
        lines.extend([f"[v2 配对复测原始计数]({reference_file.name})", ""])
    growth_rows = [(label, entry["update"], entry["edges"]["hidden"]["total"],
                    entry["edges"]["white"]["total"], f"{entry['max_forward_jump']:.2g}")
                   for label, name, meta in records if name == MODELS[0] for entry in meta["growth"]]
    if growth_rows:
        lines.extend(["## Seed 0 发育记录", "",
                      "初始隐藏边 20,275、白质边 44。前向跳变基于同输入、同循环状态的生长前后探针。"])
        table(lines, ("配方", "更新", "隐藏边", "白质边", "最大前向跳变"), growth_rows)
        for label, name, meta in records:
            path = checkpoint(label, name, 0)
            if name != MODELS[0] or not path.exists():
                continue
            saved = torch.load(path, map_location="cpu", weights_only=True)
            weights = saved["model"]
            degree = (weights["hidden_mask"].sum((-1, -2)), weights["adjacency_mask"].sum(-1))
            gini = [float((v[:, None] - v).abs().float().mean() / (2 * v.float().mean())) for v in degree]
            route = meta["curve"][-1]["dev"]["routing"]["all"]["usage"]
            fraction = sum(sorted(route, reverse=True)[:4]) / sum(route)
            lines.append(f"{label} 选中检查点第 {saved['update']} 次更新的隐藏、白质入度 Gini 为 "
                         f"{gini[0]:.3f} / {gini[1]:.3f}。最近一次开发评估的四个最活跃柱占 {fraction:.1%} 唤醒。")
    lines.extend(["## 双批留出门禁", "",
                  "两批各 512 条。四组必须在每批各实现至少 256 次安全到达，正式阶段会重新核对门禁证据、检查点哈希及训练配方。"])
    screen_file = RUN / f"selfgen_vehicle_v3_{chosen}_screen.json"
    if (completed_screen := read(screen_file)) and completed_screen["status"] == "failed" and gate is None:
        lines.extend(["", "两组主要模型完整训练后的双批筛查均可查。已有候选低于阈值，"
                      "因此停止余下候选的长训练。Static-FreeTopo 和 Causal Transformer 完成 160 步 CUDA 训练烟测。"
                      "正式三种子训练及端点因果审计保持门禁阻塞。",
                      "", f"[主要模型门禁筛查汇总]({screen_file.name})"])
        lines.extend(["", "配对指令重放确认晚遮挡期仍有目标侧信息，并能改变出口转向。"
                      "纯策略复测的行内无碰撞率和低电续驶到达低于目标。"
                      "分阶段引导恢复充电后，穿行与停靠的联合收益仍然有限。"])
    if gate:
        rows = [(name, seed, *(cell(result["metrics"][key]) for key in
                               ("safe_arrival", "row_clear", "first_stop_correct_side")))
                for name, group in [("特权教师", gate["teacher"]),
                                    *((NAMES[k], value["trials"]) for k, value in gate["models"].items())]
                for seed, result in group.items()]
        table(lines, ("模型", "场景种子", "安全到达", "行内无碰撞", "首停正确"), rows)
        lines.append(f"[逐回合门禁证据]({gate_file(chosen).name})")
    lines.extend(["", "## 正式配对评估", ""])
    if formal:
        formal_plot(formal)
        lines.append("![正式安全到达](selfgen_vehicle_v3_formal.png)")
        table(lines, ("模型", "种子", "场景", "安全到达", "到达", "无碰撞", "行内无碰撞", "首停正确",
                      "遮挡内到达", "故障后到达", "低电充满", "充后到达", "离站步中位数"),
              [(NAMES[name], seed, key, *(cell(m["results"][key]["metrics"][metric]) for metric in EVAL_KEYS))
               for name, seed, m in formal for key in SPLITS])
        table(lines, ("模型", "种子", "对调", "到达变化百分点", "安全到达变化百分点"),
              [(NAMES[name], seed, key, *(f"{result['difference_from_reference'][metric]['delta'] * 100:+.2f}"
                                         for metric in ("arrival", "safe_arrival")))
               for name, seed, m in formal for key, result in m["results"].items() if key not in SPLITS])
    else:
        lines.append("目前无正式配对数据。")
    lines.extend(["", "## 结构、在线适应与原生核验", ""])
    for name, seed, result in audits:
        filename = checkpoint(chosen, name, seed).stem + "_audit.json"
        lines.extend([f"### {NAMES[name]} 种子 {seed}", ""])
        if "null" in result:
            pairs = result["structure"]["dissociations"]
            lines.append(f"双分离确认 {sum(item['confirmed'] for item in pairs)}/{len(pairs)}。"
                         "原始结果包括单柱、等规模枢纽组及中度组对照和保度打乱。")
            table(lines, ("统计量", "观测", "随机纯生长 95% 区间", "Holm p"),
                  [(key, f"{row['observed']:.4f}", "–".join(f"{x:.4f}" for x in row["null_interval_95"]),
                    f"{row['p_holm']:.4g}" if "p_holm" in row else "待计算")
                   for key, row in result["null"]["tests"].items()])
        if result["online"]:
            table(lines, ("条件", "原工况安全到达前", "原工况安全到达后", "新工况安全到达前",
                          "新工况安全到达后", "旧成功回合保留"),
                  [(key, *(cell(trial[phase]["safe_arrival"]) for phase in
                           ("before_old", "after_old", "before_new", "after_new")), cell(trial["retention"]["safe_arrival"]))
                   for key, trial in result["online"].items()])
        lines.extend([f"[干预和适应逐回合统计]({filename})", ""])
    for report in native:
        seed = report["seed"]
        filename = f"selfgen_vehicle_v3_{chosen}_native_s{seed}.json"
        status = "达到" if report["latency_and_mac_pass"] else "未达到"
        lines.append(f"种子 {seed} {status}原生 p50 和最大活跃 MAC 双预算。 [编译与原始统计]({filename})")
        if "models" in report:
            measured = {**report["models"], "static": report["static_reference"]["models"]["freetopo"]}
            table(lines, ("模型", "轨迹长", "样本量", "p50 μs", "p95 μs", "p99 μs", "最大 FP32 误差"),
                  [(model, row["steps"], row["measured_step_samples"],
                    *(f"{row[f'p{i}_step_us']:.2f}" for i in (50, 95, 99)), f"{row['parity_max_abs']:.3g}")
                   for model, data in measured.items() for row in data["results"]])
    if not audits and not native:
        lines.append("正式因果干预、在线适应与端点原生核验由门禁通过后的检查点驱动。")
    if native_preflight:
        lines.extend(["", "### Seed 0 C++ 预检", "",
                      "以下计时和数值误差来自成熟 DevGrow 检查点。"])
        data = native_preflight["models"]["freetopo"]
        table(lines, ("轨迹长", "样本量", "p50 μs", "p95 μs", "p99 μs", "最大 FP32 误差"),
              [(row["steps"], row["measured_step_samples"],
                *(f"{row[f'p{i}_step_us']:.2f}" for i in (50, 95, 99)), f"{row['parity_max_abs']:.3g}")
               for row in data["results"]])
        lines.append(f"遍历全部五柱集合得到最大活跃 MAC 为 {data['structural_mac_exact_mask_max']:,}。 "
                     f"[编译与原始计时]({native_preflight_file.name})")
    lines.extend([
        "", "## 实现和复现", "",
        "- 策略接收 42 维原始传感器读数。辅助线性头只接各模型自身循环状态。教师动作、目标侧、"
        "充电阶段、位姿和净距用于训练损失或离线测量。",
        "- 闭环从首帧到第 160 帧反传，分段重算传递完整状态伴随量。物理状态的梯度逐状态限幅。"
        "启用 sensor_grad 时缩放传感器对物理状态的梯度，前向观测保持一致。",
        "- 两个 FreeTopo 都用 32 柱、每步 5 柱和相同的互信息与稳态路由系数。发育组从 27.5% 边起步，"
        "前半程按累积休眠梯度纯生长，新边有效权重与 Adam 动量清零。静态组从第 0 步使用相同的最终边预算。"
        "原生导出把冻结后的稳态项折入既有路由偏置。",
        "- 训练、审计、原生核验分别由 selfgen_vehicle_v3_study.py、selfgen_vehicle_v3_audit.py、"
        "selfgen_vehicle_v3_native.py 启动。JSON 保存检查点配方、事件计数及原始结果。",
        "- [共享源文件哈希与硬件版本](selfgen_vehicle_v3_manifest.json)",
        "- [v3 单测日志](selfgen_vehicle_v3_tests.log)", "",
    ])
    for label in labels:
        filename = f"selfgen_vehicle_v3_{'long1_pilot' if label == 'long1' else label}.log"
        if (RUN / filename).exists():
            lines.append(f"- [配方 {label} 的运行日志]({filename})")
    if any(label == "long2" for label, _, _ in records):
        lines.extend(["", "WSL2 复现 long2 的训练与双批门禁。正式阶段只在门禁通过后启动。", "",
                      "```bash",
                      "export PYTHONDONTWRITEBYTECODE=1",
                      "/opt/agtc-brain-cuda/bin/python selfgen_vehicle_v3_study.py all --label long2 \u005c",
                      "  --updates 960 --teacher-updates 400 --speed-scale 0.20 --turn-scale 0.24 \u005c",
                      "  --auxiliary 0.50 --safety 0.45 --navigation 0.08 --sensor-grad 0.20",
                      "```"])
    (RUN / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="+")
    render(parser.parse_args().labels)


if __name__ == "__main__":
    main()
