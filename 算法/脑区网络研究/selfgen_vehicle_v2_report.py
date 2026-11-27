"""Render seed-0 development and any gate-backed formal results."""

import argparse
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import selfgen_vehicle_study as v1
from selfgen_vehicle_v2_model import MODELS
from selfgen_vehicle_v2_study import GATE, RUN, digest, read


NAMES = dict(zip(MODELS, ("DevGrow-FreeTopo", "Static-FreeTopo", "Mamba Stable", "Causal Transformer"), strict=True))
TASKS = ("seen_256", "unseen_256", "unseen_384")
METRICS = {
    "safe_arrival": "安全到达", "arrival": "到达", "no_collision": "全程无碰撞",
    "during_occlusion_arrival": "遮挡窗内到达", "fault_arrival": "故障后到达",
    "low_charge": "低电充满", "departure_steps": "充后离站步数中位数",
    "charged_resume": "充后恢复到达", "low_resume": "低电组续驶到达",
}


def number(x, scale=100, suffix="%"):
    return "—" if x is None else f"{scale*x:.1f}{suffix}"


def cell(stats):
    if "median" in stats:
        return "—" if stats["median"] is None else f"{stats['median']:.1f}（n={stats['n']}）"
    return "—" if stats["rate"] is None else f"{number(stats['rate'])}（{stats['count']}/{stats['n']}）"


def aggregate(values, scale=100, suffix="%"):
    values = [value for value in values if value is not None]
    if not values:
        return "—"
    center = statistics.mean(values) * scale
    if len(values) == 1:
        return f"{center:.1f}{suffix}（n=1）"
    deviation = statistics.stdev(values) * scale
    return f"{center:.1f} ± {deviation:.1f}{suffix}（n={len(values)}）"


def table(lines, headers, rows):
    lines.append("")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def save(fig, lines, filename, title):
    fig.savefig(RUN / filename, dpi=180)
    plt.close(fig)
    lines.append(f"![{title}]({filename})")


def pilot_section(lines):
    lines.extend(("## Seed 0 开发与门禁", "",
                  "开发集为固定的 384 条未见场景，用于比较配方。门禁使用另外两批各 512 条未见场景，四组各自在两批达到 50% 安全到达才启动正式实验。"))
    rows, recipes = [], []
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.0), layout="constrained")
    for path in sorted(RUN.glob("*_s0.json")):
        summary = read(path)
        curve = summary.get("curve", [])
        if not curve or "development_unseen_256" not in curve[0]:
            continue
        config = summary["config"]
        model = config["model"]
        label = path.stem.removesuffix(f"_{model}_s0")
        latest = curve[-1]["development_unseen_256"]
        best = max((row["development_unseen_256"]["safe_arrival"] for row in curve), key=lambda x: x["rate"])
        rows.append((label, NAMES.get(model, model), "完成" if config["complete"] else "中间检查点",
                     curve[-1]["round"], cell(best), *(cell(latest[key]) for key in
                     ("safe_arrival", "arrival", "no_collision", "low_charge", "low_resume"))))
        if label not in {row[0] for row in recipes}:
            if "protocol" in config:
                p = config["protocol"]
                recipes.append((label, f"{p.get('warmup_windows') or p['windows']} 热身批 + "
                    f"{p['rounds']} × {p['windows']} 轨迹批，batch {p['batch']}，分块 {p['chunk']} 步，"
                    f"LR {p['lr']}，教师/新鲜纯策略比例 {p['expert_share']}/{p['current_share']}，"
                    f"近墙系数 {p['near_weight']}，导航/动力学 {p.get('navigation', 0)}/{p.get('dynamics', 0)}"
                    + ("，每轨迹批累积后更新" if p.get("aggregate") else "，每分块更新")))
            else:
                recipes.append((label, f"{config['horizon']} 步可微闭环，LR {config['lr']}，"
                    f"权重 EMA {config.get('ema_decay', 0)}，训练障碍纵向扰动 ±{config.get('train_obstacle_jitter_m', 0)} m，"
                    f"提示配对重放系数 {config.get('cue_rehearsal_weight', 0)}"
                    + (f"，每 {config['cue_every']} 步做分解式提示监督" if config.get("factorized_cue") else "")))
        for ax, metric in zip(axes, ("safe_arrival", "no_collision"), strict=True):
            ax.plot([r["round"] for r in curve], [100 * r["development_unseen_256"][metric]["rate"] for r in curve],
                    marker="o", linewidth=1.4, markersize=3, label=f"{label} {NAMES.get(model, model)}")
    table(lines, ("配方", "模型", "状态", "末轮", "最佳安全到达", "末轮安全到达", "末轮到达",
                  "末轮无碰撞", "末轮充满", "末轮低电续驶"), rows)
    if rows:
        for ax, title in zip(axes, ("Safe arrival", "Collision-free"), strict=True):
            ax.set(title=title, xlabel="Online collection round", ylabel="Episodes (%)")
            ax.grid(alpha=.20)
        axes[0].axhline(100 * GATE, color="0.45", linestyle="--", label="Gate floor")
        axes[0].legend(fontsize=7, loc="upper right")
        figure.suptitle("Seed 0 development, unseen 256 steps")
        save(figure, lines, "selfgen_vehicle_v2_gate_curves.png", "开发集安全到达和无碰撞")
    else:
        plt.close(figure)
    for path in sorted(RUN.glob("*_gate.json")):
        gate = read(path)
        teacher = [
            (gate["label"], "特权教师", seed, *(cell(metrics[key]) for key in ("safe_arrival", "arrival", "no_collision")))
            for seed, metrics in gate.get("teacher", {}).items()
        ]
        table(lines, ("配方", "模型", "留出批次", "安全到达", "到达", "无碰撞"), teacher + [
            (gate["label"], NAMES[name], seed, *(cell(trial["metrics"][key]) for key in ("safe_arrival", "arrival", "no_collision")))
            for name, result in gate["results"].items() for seed, trial in result["trials"].items()
        ])
    table(lines, ("配方", "训练条件"), recipes)


def pilot_topology(lines, label):
    from selfgen_vehicle_v2_audit import distribution
    from selfgen_vehicle_v2_study import checkpoint, load_model

    path = checkpoint("devgrow_freetopo", 0, label)
    if not path.exists():
        return
    metadata = read(path.with_suffix(".json"))
    checkpoints = [event for row in metadata["curve"] for event in row["growth"]]
    lines.extend(("", "## Seed 0 生长过程"))
    table(lines, ("轨迹批", "本次新增隐藏边", "隐藏边累计", "本次新增白质边", "白质边累计", "探针输出和状态最大变化"), [
        (row["window"], row["counts"]["hidden"]["added"], row["counts"]["hidden"]["total"],
         row["counts"]["white"]["added"], row["counts"]["white"]["total"], row["max_output_jump"])
        for row in checkpoints
    ])
    if metadata["config"]["complete"] and digest(path) == metadata["checkpoint_sha256"]:
        model = load_model(path, "cpu")
        table(lines, ("边类型", "各柱入度范围", "Gini"), [
            (kind, f"{row['min']}–{row['max']}", f"{row['gini']:.5f}")
            for kind, row in distribution(model).items()
        ])
        lines.append("这份 seed 0 分布描述的是先导检查点。入度异质性的来源仍需用同样训练日程的随机生长零模型和行为干预判定。")


def uncompress(row):
    return {key: torch.tensor([x == "1" for x in value] if isinstance(value, str) else value)
            for key, value in row.items()}


def tasks(lines, audits):
    lines.extend(("", "## 三种子闭环任务"))
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), layout="constrained", sharey=True)
    for task, ax in zip(TASKS, axes, strict=True):
        lines.extend(("", f"### {task}"))
        rows, contrasts, bars = [], [], []
        dev = [audits[MODELS[0], seed]["tasks"][task] for seed in range(3)]
        for name in MODELS:
            checked = [audits[name, seed]["tasks"][task] for seed in range(3)]
            paired = [v1.paired_delta(uncompress(a["events"]), uncompress(b["events"]))
                      for a, b in zip(checked, dev, strict=True)] if name != MODELS[0] else []
            bars.append([100 * x["metrics"]["safe_arrival"]["rate"] for x in checked])
            for key, title in METRICS.items():
                median = key == "departure_steps"
                score, scale, suffix = ("median", 1, " 步") if median else ("rate", 100, "%")
                stats = [x["metrics"][key] for x in checked]
                rows.append([NAMES[name], title, aggregate((p[score] for p in stats), scale, suffix),
                             *[cell(p) for p in stats]])
                if not paired:
                    continue
                if median:
                    values = [(b - a if a is not None and b is not None else None)
                              for a, b in ((item[score], other["metrics"][key][score])
                                           for item, other in zip(stats, dev, strict=True))]
                else:
                    values = [row[key]["delta"] for row in paired]
                    suffix = " pp"
                contrasts.append([NAMES[name], title, aggregate(values, scale, suffix),
                                  *(number(x, scale, suffix) for x in values)])
        table(lines, ("模型", "指标", "种子均值 ± 样本 SD", "s0", "s1", "s2"), rows)
        table(lines, ("DevGrow 减对照", "指标", "配对差均值 ± 样本 SD", "s0", "s1", "s2"), contrasts)
        ax.bar(range(4), np.mean(bars, axis=1), yerr=np.std(bars, axis=1, ddof=1), color="#438aa6", capsize=3)
        for x, samples in enumerate(bars):
            ax.scatter([x-.08, x, x+.08], samples, color="#173744", s=13)
        ax.set(xticks=range(4), xticklabels=("DevGrow", "Static", "Mamba", "CT"), ylim=(0, 104), title=task)
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Safe arrival (%)")
    save(figure, lines, "selfgen_vehicle_v2_formal_tasks.png", "三种子闭环安全到达")
    lines.append("低电充满以低电回合为分母。充后恢复以充满者为分母，配对差使用两策略均充满的共同回合。离站差为两个回合中位数之差。")


def causal(lines, audits):
    lines.extend(("", "## 线索对调与发育结构干预"))
    rows = []
    for scene in TASKS[:2]:
        for name in MODELS:
            stats = [audits[name, seed]["tasks"][scene]["shortcut"] for seed in range(3)]
            for key in stats[0]:
                rows.append((scene, NAMES[name], key, *(aggregate(
                    (item[key]["paired"][metric]["delta"] for item in stats), suffix=" pp")
                    for metric in ("safe_arrival", "arrival", "low_charge", "low_resume"))))
    table(lines, ("场景", "模型", "干预", "安全到达差", "到达差", "低电充满差", "低电续驶差"), rows)
    lines.append("充电位置干预沿用 v1 定义，互换真实站与假站的物理位置。")
    degree, hubs, wiring, diss = [], [], [], []
    figure, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained", sharex=True)
    for seed, ax in enumerate(axes):
        dev, random = (audits[name, seed]["structure"] for name in (MODELS[0], "random_freetopo"))
        for kind in ("hidden", "white", "joint"):
            a, b = (section["distribution"][kind] for section in (dev, random))
            degree.append((seed, kind, f"{a['min']}–{a['max']}", f"{b['min']}–{b['max']}",
                           f"{a['gini']:.5f}", f"{b['gini']:.5f}", f"{a['gini'] - b['gini']:+.5f}"))
        for structure, label in ((dev, "Gradient growth"), (random, "Random growth")):
            ax.plot(np.sort(structure["distribution"]["joint"]["per_module"]), marker=".", label=label)
        ax.set(title=f"Seed {seed}", ylabel="Joint fan-in")
        ax.legend()
        hit = dev["hub_lesions"]
        for key in ("safe_arrival", *v1.SKILLS):
            hubs.append((seed, key, str(hit["hubs"]), number(hit["hubs_single_mean"][key], suffix=" pp"),
                         number(hit["middle_single_mean"][key], suffix=" pp"),
                         aggregate((case["middle_to_hubs"][key]["delta"] for case in hit["matched_size_group"]), suffix=" pp")))
        for scope, cases in dev["degree_preserving"].items():
            wiring.append((seed, scope, str([row["moved_edges_hidden_white"] for row in cases]),
                           aggregate((row["paired"]["safe_arrival"]["delta"] for row in cases), suffix=" pp")))
        trials = dev["dissociations"]
        diss.append((seed, len(trials), sum(row["crossed_effects_replicated"] for row in trials),
                     sum(row["confirmed"] for row in trials)))
    axes[-1].set_xlabel("Modules ordered by joint fan-in")
    table(lines, ("种子", "边类型", "梯度生长范围", "随机生长范围", "梯度 Gini", "随机 Gini", "差"), degree)
    save(figure, lines, "selfgen_vehicle_v2_formal_fanin.png", "各柱联合入度")
    table(lines, ("种子", "指标", "枢纽柱", "枢纽单柱损毁差", "普通单柱损毁差", "等规模普通组到枢纽组"), hubs)
    table(lines, ("种子", "打乱范围", "每次移位边数（隐藏，白质）", "安全到达差"), wiring)
    table(lines, ("种子", "双分离发现候选", "独立样本复现", "多重校正后确认"), diss)
    lines.append("随机零模型使用相同初始化种子、训练流程、边预算和生长日程。打乱保持各节点入度和出度，并重排接收端原有活跃权值。")


def online(lines, audits):
    lines.extend(("", "## 新工况适应与旧能力保留"))
    rows = []
    for (name, seed), entry in sorted(audits.items()):
        for shift, case in entry.get("online", {}).items():
            rows.append((seed, NAMES[name], shift, cell(case["new_before"]["safe_arrival"]),
                         cell(case["new_after"]["safe_arrival"]), number(case["safe_arrival_recovery"]),
                         *(cell(case["retention"][key]) for key in ("safe_arrival", "no_collision", "low_charge", "low_resume"))))
    table(lines, ("种子", "模型", "新工况", "适应前", "适应后", "追回教师差距",
                  "旧安全", "旧避障", "旧充满", "旧低电续驶"), rows)
    lines.append("旧能力保留以适应前已达成该指标的回合为分母。保护变体冻结枢纽柱专属参数、相连白质基权值和共享低秩白质因子。动态 QK 投影及输出头仍更新。")


def native(lines, results):
    if not results:
        return
    lines.extend(("", "## ARM64 原生 C++ 与 FP32"))
    if any(result.get("pilot_only") for result in results):
        lines.append("以下为 seed 0 终态掩码的原生预检。")
    rows = []
    for result in results:
        if "error" in result:
            lines.append(f"- s{result['study_seed']} 原生核验失败。{result['error']}")
        for name, model in result.get("models", {}).items():
            for row in model["results"]:
                rows.append((result["study_seed"], name, row["steps"], row["measured_step_samples"],
                             *(f"{row[f'p{q}_step_us']:.2f}" for q in (50, 95, 99)),
                             model.get("structural_mac_exact_mask_max", row["mac_max_per_step"]),
                             f"{row['parity_max_abs']:.2e}"))
    table(lines, ("种子", "模型", "轨迹长", "计时样本", "p50 μs", "p95 μs", "p99 μs", "MAC 上界", "FP32 最大误差"), rows)
    lines.append("FreeTopo 结构 MAC 上界遍历全部 201,376 种五柱集合。时延来自 WSL2 ARM64 原生 C++ 的绑核主机测量。")
    for result in results:
        if not result.get("comparison"):
            continue
        observations = [case for item in result["comparison"].values() for case in item]
        lines.append(f"- s{result['study_seed']} 在 {sum(row['p50_pass'] for row in observations)}/{len(observations)} "
                     f"个配对下满足 p50 预算，{sum(row['mac_pass'] for row in observations)}/{len(observations)} "
                     f"个配对满足结构 MAC 预算。")
    sample = next((row for row in results if row.get("models")), None)
    if sample is not None:
        titles = dict(zip(("freetopo", "mamba", "transformer"), (NAMES[key] for key in (MODELS[0], *MODELS[2:])), strict=True))
        figure, axes = plt.subplots(1, 3, figsize=(11.5, 4), layout="constrained", sharey=True)
        for ax, percentile in zip(axes, (50, 95, 99), strict=True):
            for name, model in sample["models"].items():
                measurements = model["results"]
                ax.plot([r["steps"] for r in measurements], [r[f"p{percentile}_step_us"] for r in measurements],
                        marker="o", linewidth=1.5, label=titles.get(name, name))
            ax.set(xlabel="Trace length (steps)", title=f"p{percentile}")
            ax.grid(alpha=.22)
        axes[0].set_ylabel("Single step latency (µs)")
        axes[-1].legend()
        figure.suptitle(f"ARM64 C++ single-thread, seed {sample['study_seed']}")
        save(figure, lines, "selfgen_vehicle_v2_native_latency.png", "离线原生 C++ 单步时延")


def report(label):
    gate_path = RUN / f"{label}_gate.json"
    passed = gate_path.exists() and read(gate_path)["passed"]
    lines = ["# 履带车窄行闭环 × 发育式自生成拓扑 v2", ""]
    if passed:
        lines.append(f"{label} 通过 seed 0 闭环门禁。")
    else:
        lines.append("**Seed 0 闭环门禁未通过。正式三种子比较、因果干预与抗遗忘统计未启动。**")
    lines.extend(("", "WSL2 Ubuntu 26.04、RTX Spark N1X CUDA 训练和桌面 ARM64 C++ 计时均属于离线研究。RK3588 车辆实时性能、故障处理与验收待板端实测。", ""))
    pilot_section(lines)
    pilot_topology(lines, label)
    diagnostics, probes = [], []
    for path in sorted(RUN.glob("*_diagnose.json")):
        result = read(path)
        for key, entry in result["failure_phases"].items():
            if key not in ("all", "normal", "low", "layout2", "layout3"):
                continue
            metrics = entry["counts"]
            diagnostics.append((path.stem.removesuffix("_diagnose"), key, entry["n"], *(metrics[k] for k in
                ("entered_row", "exited_row", "first_hit_in_row", "reached_either", "reached_expected", "safe_reached"))))
        for seed, stats in result.get("exploratory_holdouts", {}).items():
            probes.append((path.stem.removesuffix("_diagnose"), seed, *(cell(stats[key]) for key in
                         ("safe_arrival", "arrival", "no_collision", "low_charge", "low_resume"))))
    if diagnostics:
        lines.extend(("", "## 未见开发集失败阶段"))
        table(lines, ("检查点", "子组", "回合", "进窄行", "穿出", "首碰在行内", "停靠任一任务点", "到达指定目标", "安全到达"), diagnostics)
    if probes:
        lines.extend(("", "## 可微微调的独立留出复测",
                      "这些检查点按开发成绩挑选，属于单模型探索。正式门禁要求四组遵循同一训练配方。"))
        table(lines, ("检查点", "留出批次", "安全到达", "到达", "无碰撞", "低电充满", "低电续驶"), probes)
    cue = RUN / "selfgen_vehicle_v2_cue_probe.json"
    if cue.exists():
        rows = []
        for name, variant in read(cue)["models"].items():
            scores = [f"{number(row['correct'] / row['n'])}（{row['correct']}/{row['n']}）"
                      for row in variant["holdouts"]]
            rows.append((name, f"{variant['start']}–{variant['end_exclusive'] - 1}", *scores))
        lines.extend(("", "## 目标提示可读性",
                      "诊断分类器接收整段窗口的 42 维原始读数，训练目标为特权目标侧。"
                      "分类器只用于判断提示信息是否存在，实验策略推理未调用它。"))
        table(lines, ("窗口", "时间步", "未见批次 1", "未见批次 2"), rows)
        lines.append("前 16 帧包含可读的目标侧提示。遮挡后只读取当前窗口接近随机，闭环策略需要从遮挡前保留信息。")
    if not passed:
        lines.extend(("", "## 门禁判读", "",
                      "延长 DAgger 训练、重新分配回放、近墙加权、导航和一步动力学辅助以及跨分块累积，"
                      "均未把末轮策略带到有效高基线。16 步可微闭环配合较低学习率和权重平均，"
                      "对通过窄行以及停靠的联合指标有较大改善。开发集的首次碰撞主要发生在行内，独立复测的安全到达仍离门禁较远。"
                      "配对提示重放未使表现超过原可微微调峰值，提高其频率和权重的探索明显损失无碰撞表现。"
                      "停靠任意站点与停靠指定站点的差距仍待进一步归因。"
                      "本轮数据不足以估计生长的功能净收益、双分离或适应保留。"))
    if passed:
        audits = {(name, seed): read(path)
                  for name in (*MODELS, "random_freetopo") for seed in range(3)
                  if (path := RUN / f"{label}_{name}_s{seed}_audit.json").exists()}
        if len(audits) == 15 and all("tasks" in row for row in audits.values()):
            tasks(lines, audits)
            if all("structure" in row for (name, _), row in audits.items() if name in (MODELS[0], "random_freetopo")):
                causal(lines, audits)
            online(lines, audits)
        else:
            lines.extend(("", f"正式审计 JSON 已落盘 {len(audits)}/15 份。"))
    natives = [read(path) for path in sorted(RUN.glob(f"{label}_native*s*.json"))]
    native(lines, natives)
    provenance = read(RUN / "selfgen_vehicle_v2_inputs.json")
    source_hashes = provenance["sha256_before"]
    matches = sum(digest(RUN.parents[1] / name) == checksum for name, checksum in source_hashes.items())
    lines.extend(("", "## 方法与复现", "",
                  "- 仿真、特权教师、四模型推理方程及 C++ 基准源码沿用 v1。网络输入是原始 RGBD、激光距离、本体和电源读数，共 42 维。训练期几何辅助目标仅进入损失。"
                  f"复核的 v1 和共享源文件有 {matches}/{len(source_hashes)} 项 SHA-256 与记录相符。"
                  " [输入清单](selfgen_vehicle_v2_inputs.json)",
                  "- 先采集教师扰动轨迹热身。随后每轮让当前策略独立走满 160 步，由教师对实际访问状态提供动作标签，同时采集混合控制轨迹并进入滚动回放。",
                  "- DevGrow 从 20,275 条隐藏边和 44 条白质边起步，生长七次至 73,728 和 160。累计平方梯度在全局休眠边中排序，新增有效权重与 Adam 动量初始化为零，达到预算后冻结掩码。",
                  "- 训练和评估由 selfgen_vehicle_v2_study.py 的 pilot、gate、formal 子命令串联。正式干预及原生基准分别由 selfgen_vehicle_v2_audit.py 和 selfgen_vehicle_v2_native.py 读取通过门禁的配方。",
                  "- [单测日志](selfgen_vehicle_v2_tests.log)", ""))
    if gate_path.exists():
        lines.append(f"- [两批配对门禁逐回合结果]({gate_path.name})")
    pilot_native = RUN / f"{label}_native_pilot_s0.json"
    if pilot_native.exists():
        lines.append(f"- [ARM64 预检原始统计]({pilot_native.name})")
    temp = RUN / "README.md.tmp"
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(RUN / "README.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="pilot1")
    report(parser.parse_args().label)
