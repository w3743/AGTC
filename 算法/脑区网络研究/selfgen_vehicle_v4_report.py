"""Render the Chinese V4 evidence report and figures from measured results."""

import os
import platform
import re
import subprocess
from collections import defaultdict
from math import log2
from statistics import mean

from selfgen_vehicle_study import json_read
from selfgen_vehicle_v4_model import SHAPES
from selfgen_vehicle_v4_study import LIMITS, ROOT, RUN, digest, write


NAMES = {
    "devgrow_mi_freetopo": "DevGrow-MI-FreeTopo", "static_freetopo": "Static-FreeTopo",
    "mamba_stable": "Mamba Stable", "causal_transformer": "Causal Transformer",
}
METRICS = {"safe_arrival": "安全到达", "arrival": "到达", "no_collision": "无碰撞",
           "row_clear": "行内无碰撞", "low_charge": "低电充满", "first_stop_correct_side": "首停正确",
           "during_occlusion_arrival": "遮挡内到达", "fault_arrival": "故障后到达",
           "charged_resume": "充后恢复到达"}


def cell(item):
    value = item.get("rate")
    return "—" if value is None else f"{value:.1%} ({item['count']}/{item['n']})"


def table(lines, labels, rows):
    lines.extend(("", "| " + " | ".join(labels) + " |", "| " + " | ".join(["---"] * len(labels)) + " |"))
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    lines.append("")


def records(pattern):
    return [(path, json_read(path)) for path in sorted(RUN.glob(f"selfgen_vehicle_v4_{pattern}.json"))]


def checkpoint_curves():
    result = []
    for path, row in records("*_s0"):
        if ("curve" in row and row.get("config", {}).get("model") in NAMES
                and row["config"]["label"].startswith("joint")):
            result.append((path, row))
    return result


def route_information(metrics, shape):
    usage = metrics["routing"]["all"]["usage"]
    modules, _, k = SHAPES[shape]
    distribution = [frequency / sum(usage) for frequency in usage if frequency]
    entropy = -sum(probability * log2(probability) for probability in distribution)
    return entropy, max(0.0, entropy - log2(k)), log2(modules / k)


def plots(curves, gates, frontier):
    os.environ.setdefault("MPLCONFIGDIR", str(RUN / "selfgen_vehicle_v4_mpl_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    if curves:
        metrics = (("safe_arrival", "Safe arrival"), ("row_clear", "Collision-free in row"),
                   ("low_charge", "Low-battery full charge"), ("first_stop_correct_side", "Correct first stop"))
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True)
        for ax, (name, title) in zip(axes.flat, metrics, strict=True):
            limit = LIMITS[name]
            ax.axhline(limit, ls="--", lw=1.0, color="#6b7280")
            for _, item in curves:
                cfg = item["config"]
                label = f"{cfg['label']} · {NAMES[cfg['model']]}"
                if cfg["model"] in ("devgrow_mi_freetopo", "static_freetopo"):
                    label += f" {cfg['shape']}"
                ax.plot([p["update"] for p in item["curve"]],
                        [p["dev"][name]["rate"] for p in item["curve"]], marker=".", lw=1.5, label=label)
            ax.set(title=title, ylim=(-0.02, 1.02), xlabel="Optimizer update")
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.grid(alpha=0.22)
        axes[0, 0].legend(fontsize=7, loc="best")
        fig.savefig(RUN / "selfgen_vehicle_v4_training.png", dpi=180)
        plt.close(fig)
    if gates:
        rows = [(gate["label"], name, [p["metrics"]["safe_arrival"]["rate"] for p in data["batches"].values()])
                for _, gate in gates for name, data in gate["models"].items()]
        fig, ax = plt.subplots(figsize=(9, max(3.0, 0.48 * len(rows))), layout="constrained")
        ax.axvline(0.50, color="#64748b", linestyle="--", label="50% gate")
        for batch, (offset, color) in enumerate(((-0.13, "#0369a1"), (0.13, "#c2410c"))):
            for i, (_, _, scores) in enumerate(rows):
                rate = scores[batch]
                ax.scatter(rate, i + offset, color=color, label=f"Batch {batch + 1}" if not i else None)
                ax.annotate(f"{rate:.1%}", (rate, i + offset), xytext=(7, 0),
                            textcoords="offset points", va="center", fontsize=8)
        ax.set_yticks(range(len(rows)), [f"{label} · {NAMES[name]}" for label, name, _ in rows])
        right = max(0.58, max(score for _, _, scores in rows for score in scores) + 0.09)
        ax.set(xlabel="Safe arrival on separate 512-episode batches", xlim=(-0.02, right))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis="x", alpha=0.22)
        ax.legend(loc="lower right")
        fig.savefig(RUN / "selfgen_vehicle_v4_gate.png", dpi=180)
        plt.close(fig)
    if frontier:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained", sharex=True, sharey=True)
        for ax, (shift, seeds) in zip(axes, frontier.items(), strict=True):
            for seed, values in seeds.items():
                ax.scatter([x["values"][0] for x in values], [x["values"][1] for x in values],
                           s=[20 + 110 * x["values"][2] for x in values], label=f"seed {seed}", alpha=0.6)
            ax.set(title=shift.capitalize(), xlabel="New safe arrival", ylabel="Old safe-arrival retention", xlim=(-0.02, 1.02),
                   ylim=(-0.02, 1.02))
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.grid(alpha=0.22)
            ax.legend(fontsize=8)
        fig.savefig(RUN / "selfgen_vehicle_v4_pareto.png", dpi=180)
        plt.close(fig)


def system_info():
    def command(args):
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    owners = ["selfgen_vehicle_env.py", "selfgen_vehicle_model.py", "selfgen_vehicle_bench.cpp",
              "selfgen_vehicle_v2_model.py", "selfgen_vehicle_v3_model.py", "selfgen_vehicle_v3_eval.py",
              "selfgen_vehicle_v3_objective.py", *sorted(p.name for p in ROOT.glob("selfgen_vehicle_v4_*.py")),
              "test_selfgen_vehicle_v4.py"]
    shared = json_read(ROOT / "runs" / "selfgen_vehicle_v3" / "selfgen_vehicle_v3_manifest.json")
    inherited = {**shared["inputs"], **shared["implementation"]}
    changed = [file for file, sha in inherited.items() if digest(ROOT / file) != sha]
    return {"platform": platform.platform(), "python": platform.python_version(),
            "gpu": command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,temperature.gpu,"
                            "clocks.sm,utilization.gpu", "--format=csv"]),
            "git_head": command(["git", "rev-parse", "HEAD"]),
            "v3_manifest_source_count": len(inherited), "v3_manifest_source_mismatches": changed,
            "source_sha256": {name: digest(ROOT / name) for name in owners}}


def render():
    curves, gates, formal = checkpoint_curves(), records("*_gate"), records("*_eval")
    gate_labels = {row["label"] for _, row in gates}
    screens = [(path, row) for path, row in records("*_screen") if row["label"] not in gate_labels]
    native, audits, fronts = records("*_native_s*"), records("*_audit"), records("*_pareto")
    final = [entry for _, entry in gates if entry["passed"]]
    plots(curves, [*gates, *screens], fronts[-1][1] if fronts else None)
    title = "# 履带车窄行闭环 × 发育式自生成拓扑 v4"
    status = (f"**双批门禁已通过。正式评估保留 {len(formal)}/12 个模型与种子组合。**" if final
              else f"**双批门禁尚未通过。正式评估保留 {len(formal)}/12 个模型与种子组合。**")
    lines = [title, "", status, "",
             "训练与评估均为离线模拟。CUDA 训练使用 Windows 上的 WSL2 Ubuntu 26.04 和 NVIDIA RTX Spark N1X。"
             "ARM64 C++ 测量范围是桌面单线程模型推理步。RK3588 的控制周期、尾延迟限值、功耗温度、"
             "整车闭环和故障验收均待实车实测。", "",
             "## Seed 0 开发集与配方", "",
             "训练以 42 维原始传感器输入，完整展开 160 步。多数轨迹由当前策略闭环控制，"
             "每条轨迹逐帧查询教师并监督速度和差速转向。教师损失系数按计划退火至正下限。"
             "侧别和充电阶段头仅用于训练和离线探针。完整物理反向传播叠加净距势垒与目标到达损失。", "",
             "v3 源码中，第 400 次更新结束的是离线教师轨迹阶段。之后的闭环目标仍对访问状态查询教师并计算"
             "动作模仿。v4 每次更新都引入策略闭环轨迹，并明确记录教师权重、混采比例和充电停靠优先级。", "",
             "FreeTopo 构型 A 为 M=32、H=96、K=5，构型 B 为 M=16、H=128、K=3。"
             "发育组从约 27.5% 边启动，前半程只加边，新增边的有效权重和 Adam 动量清零，后半程冻结掩码。"
             "静态组与对应发育组最终总边数相同，从第一步使用均匀固定掩码。"
             "逻辑 MACs 统计稀疏推理路径，PyTorch 训练使用张量掩码。", ""]
    if curves:
        lines.append("![Seed 0 开发曲线](selfgen_vehicle_v4_training.png)")
    rows = []
    routed = []
    growth_rows = []
    for path, row in curves:
        cfg = row["config"]
        latest = row["curve"][-1]["update"]
        mature = [p for p in row["curve"] if p["update"] >= cfg["protocol"]["updates"] // 2]
        peak = max(mature or row["curve"], key=lambda p: (p["dev"]["safe_arrival"]["rate"], p["update"]))
        result = peak["dev"]
        rows.append([cfg["label"], f"{NAMES[cfg['model']]} {cfg['shape']}" if cfg["model"].endswith("freetopo")
                     else NAMES[cfg["model"]], f"{peak['update']} / {latest} / {cfg['protocol']['updates']}",
                     *[cell(result[key]) for key in LIMITS], cell(result["probe"]["late_blackout"]),
                     f"[JSON]({path.name})"])
        if result.get("routing", {}).get("all", {}).get("usage"):
            routed.append([cfg["label"], cfg["shape"], peak["update"],
                           *[f"{value:.3f}" for value in route_information(result, cfg["shape"])]])
        if row["growth"]:
            growth = row["growth"][-1]
            edge_counts = growth["edges"]
            growth_rows.append([cfg["label"], cfg["shape"], len(row["growth"]), growth["update"],
                                edge_counts["hidden"]["total"], edge_counts["white"]["total"],
                                max(event["max_forward_jump"] for event in row["growth"])])
    table(lines, ("配方", "模型", "观测点 / 已跑 / 计划", *(METRICS[k] for k in LIMITS), "晚遮挡探针", "原始数据"), rows)
    if routed:
        lines.append("从每帧的 K 个硬选柱等概率取一柱，统计跨帧 H(柱)。条件熵为 log₂K，二者之差刻画路由选择随输入历史变化的程度。")
        table(lines, ("配方", "构型", "更新", "H(柱) bit", "硬路由互信息 bit", "构型上限 bit"), routed)
    if growth_rows:
        table(lines, ("配方", "构型", "生长次数", "最后生长更新", "隐层边", "柱间边", "最大探针前向跳变"), growth_rows)
    capacity = RUN / "selfgen_vehicle_v4_capacity.json"
    if capacity.exists():
        raw = json_read(capacity)
        lines.extend((f"静态同预算掩码遍历得到每步逻辑 MAC 峰值 A **{raw['A']['structural_mac_exact_mask_max']:,}**，"
                      f"B **{raw['B']['structural_mac_exact_mask_max']:,}**。发育后的实测掩码成本见各原生核验记录。",
                      "", "[静态 MAC 枚举](selfgen_vehicle_v4_capacity.json)", ""))
    lines.extend(("首轮保留近壁、充电和选边的动作监督。第二轮加入入行前对齐、训练期相对位姿和配对转向监督。"
                  "第三轮保留一部分完整教师锚定轨迹，并提高早期指令和配对转向权重。"
                  "第二、三轮先对 Mamba 做独立双批筛查。两批达到全部门槛后才消耗计算资源扩跑 DevGrow。", ""))
    lines.extend(("## 教师与失败定位", ""))
    if (RUN / "selfgen_vehicle_v4_oracle.json").exists():
        oracle = json_read(RUN / "selfgen_vehicle_v4_oracle.json")
        table(lines, ("场景", *(METRICS[k] for k in LIMITS)),
              [[split, *[cell(item["metrics"][k]) for k in LIMITS]] for split, item in oracle.items()])
    diagnoses = {}
    for path, item in records("*_diagnostics"):
        for name, detail in item.items():
            if name in {"scene_seed", "n", "teacher"}:
                continue
            key = (name, detail["update"], detail["sha256"])
            richness = ("fixed_suffix_action_effect" in item["teacher"], "approach_at_x_4_35" in detail)
            if key not in diagnoses or richness > diagnoses[key][0]:
                diagnoses[key] = (richness, path, item, detail)
    for (name, _, _), (_, path, item, detail) in sorted(diagnoses.items()):
        entry = detail.get("first_collisions_in_x_intervals", {}).get("4.5–5.5")
        delay = detail.get("low_never_contact")
        hold = detail.get("low_contact_without_full_charge")
        fixed = detail.get("fixed_suffix", {})
        extra = (f"，固定后缀双正确 {fixed['late_probe_both_correct']:.1%}"
                 if fixed.get("late_probe_both_correct") is not None else "")
        effect = fixed.get("command_aligned_turn_delta_mean")
        teacher_effect = item["teacher"].get("fixed_suffix_action_effect", {}).get("signed_mean")
        if effect is not None and teacher_effect is not None:
            extra += f"，相反指令的平均差速响应 {effect:.4g}，同状态教师为 {teacher_effect:.4g}"
        policy_approach = detail.get("approach_at_x_4_35", {}).get("entry_collision", {})
        teacher_approach = item["teacher"].get("approach_at_x_4_35", {}).get("no_entry_collision", {})
        policy_lateral = policy_approach.get("absolute_lateral_m_q05_q50_q95")
        teacher_lateral = teacher_approach.get("absolute_lateral_m_q05_q50_q95")
        if policy_lateral is not None and teacher_lateral is not None:
            extra += f"，入行前首撞组横向偏差中位数 {100 * policy_lateral[1]:.1f} cm，教师为 {100 * teacher_lateral[1]:.1f} cm"
        lines.append(f"- 检查点 {name} 第 {detail['update']} 步。首撞在 4.5–5.5 m 的有 {entry} 条，"
                     f"低电未接触充电站 {delay} 条，已接触但未充满 {hold} 条{extra}。[诊断数据]({path.name})")
    lines.extend(("", "## 双批留出门禁", "",
                  "每轮门禁使用两批各 512 条独立未见场景。Mamba Stable 与开发集选定的 DevGrow "
                  "各自必须在两批同时达到安全到达 ≥50%、行内无碰撞 ≥75%、低电充满 ≥90%、首停正确 ≥85%。", ""))
    if gates or screens:
        lines.append("![双批留出安全到达](selfgen_vehicle_v4_gate.png)")
    if gates:
        table(lines, ("配方", "模型", "场景种子", *(METRICS[k] for k in LIMITS), "通过"), [
            [gate["label"], NAMES[name], scene, *[cell(batch["metrics"][k]) for k in LIMITS], "是" if batch["passed"] else "否"]
            for _, gate in gates for name, model in gate["models"].items() for scene, batch in model["batches"].items()
        ])
        lines.extend(f"- [{gate['label']} 原始门禁计数与校验值]({path.name})" for path, gate in gates)
    else:
        lines.append("尚无完成的双批记录。")
    if screens:
        lines.extend(("", "已完成的单模型筛查用于定位当前瓶颈，完整门禁还需选定的 DevGrow 检查点。"))
        table(lines, ("配方", "模型", "场景种子", *(METRICS[k] for k in LIMITS)), [
            [screen["label"], NAMES[name], scene, *[cell(batch["metrics"][k]) for k in LIMITS]]
            for _, screen in screens for name, model in screen["models"].items() for scene, batch in model["batches"].items()
        ])
    if {"joint1", "joint2", "joint3"} <= {entry["label"] for _, entry in [*gates, *screens]} and not final:
        lines.extend(("第三轮第 560 次更新在开发集把 Mamba 的行内无碰撞提高到 30.4%，低电充满 89.8%，"
                      "晚遮挡探针 100%。两批留出各有约半数车辆进入窄行，首停正确仍在 45.1%–52.7%。"
                      "固定后缀重放的双正确率为 92.3%，平均指令对齐差速响应只有 0.000320，同状态教师为 0.3565。"
                      "入口能否稳定穿行，以及记忆能否驱动足量出口转向，均未达到门槛。", ""))
    lines.extend(("", "## 正式配对结果", ""))
    if formal:
        lines.append("各模型使用同一批次种子与训练顺序。表中安全到达为现有种子逐种记录。完整分母、离站中位步和反事实配对增减见 JSON。")
        table(lines, ("模型", "种子", "seen 256", "unseen 256", "unseen 384", "审计"), [
            [NAMES[row["config"]["model"]], row["config"]["seed"],
             *[cell(row["results"][key]["metrics"]["safe_arrival"]) for key in ("seen_256", "unseen_256", "unseen_384")],
             f"[JSON]({path.name})"] for path, row in formal
        ])
        grouped = defaultdict(list)
        for _, row in formal:
            grouped[row["config"]["model"]].append(row["results"]["unseen_256"]["metrics"])
        table(lines, ("未见 256 平均", "种子数", *METRICS.values()), [
            [NAMES[name], len(items), *[f"{mean(row[k]['rate'] for row in items if row[k]['rate'] is not None):.1%}"
                                   if any(row[k]["rate"] is not None for row in items) else "—" for k in METRICS]]
            for name, items in grouped.items()
        ])
    else:
        lines.append("尚无完整正式评估，无法估计跨种子差异及反捷径效应。")
    lines.extend(("", "## 因果审计与无回放适应", ""))
    if audits:
        lines.extend(f"- [{row['identity']['model']} seed {row['identity']['seed']}]({path.name})" for path, row in audits)
    else:
        lines.append("发育随机零模型、保度重排、损毁和开放路由适应的正式结果待门禁通过。")
    if fronts:
        lines.extend(("", "![线上适应帕累托前沿，点面积表示旧工况充满保留率](selfgen_vehicle_v4_pareto.png)"))
    lines.extend(("", "## ARM64 原生测速和数值核验", ""))
    if native:
        lines.append("标记为 pilot 的记录是成熟掩码和权重导出的桌面预检。")
        table(lines, ("模型", "种子 / 更新", "场景", "步长", "p50 / p95 / p99 μs", "FP32 最大误差"), [
            [f"{NAMES[name]} {group.get('shape', '')}".strip(), f"{result['seed']} / {group['update']}",
             sample["split"], sample["steps"],
             " / ".join(f"{sample[k]:.2f}" for k in ("p50_step_us", "p95_step_us", "p99_step_us")),
             f"{sample['parity_max_abs']:.2e}"]
            for _, result in native for name, group in result["models"].items() for sample in group.get("results", [])
        ])
        for path, result in native:
            errors = [f"{name}: {row['error']}" for name, row in result["models"].items() if "error" in row]
            costs = [f"{group.get('shape', NAMES[name])} 峰值 {group['structural_mac_exact_mask_max']:,} MACs"
                     for name, group in result["models"].items() if "structural_mac_exact_mask_max" in group]
            notes = "，".join([*costs, *errors])
            lines.append(f"- {notes}。[原生记录]({path.name})" if notes else f"- [原生记录]({path.name})")
    else:
        lines.append("尚无 v4 检查点的 ARM64 原生实测。")
    lines.extend(("", "## 复现", "",
                  "- 主训练、留出门禁与正式评估由 `selfgen_vehicle_v4_study.py` 执行。",
                  "- 教师和策略轨迹诊断由 `selfgen_vehicle_v4_diagnose.py` 执行。",
                  "- 正式因果与无回放适应由 `selfgen_vehicle_v4_audit.py` 执行。",
                  "- 原生核验由 `selfgen_vehicle_v4_native.py` 调用现有 C++ 基准 ABI。",
                  "- [v4 单测日志](selfgen_vehicle_v4_tests.log)",
                  "- [v1–v4 联合回归日志](selfgen_vehicle_v4_regression.log)",
                  "- [静态 FreeTopo 与 Transformer 的 CUDA 热测](selfgen_vehicle_v4_graph_smoke.log)",
                  "- [门禁拦截正式训练的验证](selfgen_vehicle_v4_gate_barrier.log)",
                  "- [硬件与源文件指纹](selfgen_vehicle_v4_manifest.json)", ""))
    protocol_log = RUN / "selfgen_vehicle_v4_pipeline.json"
    if protocol_log.exists():
        lines.append("- [批次与执行状态](selfgen_vehicle_v4_pipeline.json)")
    output = RUN / "README.md"
    if output.exists() and not re.match(r"^# 履带车窄行闭环 × 发育式自生成拓扑 v4", output.read_text(encoding="utf-8")):
        raise RuntimeError(f"Refusing to overwrite an unrelated report: {output}")
    temporary = output.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(output)
    write(RUN / "selfgen_vehicle_v4_manifest.json", system_info())


if __name__ == "__main__":
    render()
