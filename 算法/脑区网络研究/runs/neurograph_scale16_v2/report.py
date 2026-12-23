"""直接从正式单元产物生成中文报告、机器可读汇总与四联图。"""

from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl
from matplotlib import font_manager, pyplot as plt
import numpy as np

from .data import CACHE, PRIMARY_CASES
from .model import ARMS, TASKS
from .train import HERE, SEEDS, save_json

LABELS = {
    "A4_L32": "A4 长度 32", "A4_L128": "A4 长度 128",
    "MQAR_L128": "MQAR 长度 128", "MQAR_L256": "MQAR 长度 256",
    "CIFAR": "图像分类", "ETT_clean": "时序干净", "ETT_stress": "时序压力",
}
SHORT = ("四柱稠密", "十六柱选一区", "十六柱全亮")
TASK_ZH = dict(zip(TASKS, ("A4", "MQAR", "图像", "时序"), strict=True))
COLORS = ("#446f97", "#d17535", "#3f866a")


def stat(values):
    return dict(mean=mean(values), sample_sd=stdev(values) if len(values) > 1 else None)


def collect():
    grouped, sparse = defaultdict(list), []
    for a, arm in enumerate(ARMS):
        for seed in SEEDS:
            path = CACHE / "正式" / str(a) / f"s{seed}" / "result.json"
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
                protocol = row["protocol"]
                if (protocol["arm"], protocol["seed"]) != (arm, seed) or protocol["steps"] < 3000:
                    raise ValueError(f"正式结果身份或预算不符：{path}")
                grouped[arm].append(row)
                if a == 1:
                    sparse.append(row)
    rows = [r for rs in grouped.values() for r in rs]
    if rows:
        reference = {k: v for k, v in rows[0]["protocol"].items() if k not in ("seed", "arm")}
        if any({k: v for k, v in r["protocol"].items() if k not in ("seed", "arm")} != reference for r in rows):
            raise ValueError("三臂数据或预算协议不一致")
    aggregates = {arm: {k: stat([r["metrics"][k]["value"] for r in rs]) for k in LABELS}
                  for arm, rs in grouped.items()}
    diagnostics = []
    for stage in ("早期诊断", "诊断"):
        for path in sorted((CACHE / stage).glob("*/s*/result.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            diagnostics.append(dict(row, stage=stage))
    audit_path = CACHE / "implementation_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
    return dict(status="complete" if len(rows) == 9 else "partial", completed_cells=len(rows),
                expected_cells=9, arms=dict(grouped), metrics=aggregates, diagnostics=diagnostics,
                implementation_audit=audit,
                routing_nmi=stat([r["routing"]["nmi"] for r in sparse]) if sparse else None,
                stream_purity=stat([mean(r["streaming"]["segment_purity"]) for r in sparse]) if sparse else None,
                v1_nmi_reference=.107)


def formatted(row, key):
    factor, digits = (1, 4) if key.startswith("ETT") else (100, 2)
    mu, sd = row["mean"] * factor, row["sample_sd"]
    unit = "" if key.startswith("ETT") else "%"
    if sd is None:
        return f"{mu:.{digits}f}{unit}（单种子）"
    interval = f"{mu:.{digits}f} ± {sd * factor:.{digits}f}"
    return f"（{interval}）%" if unit else interval


def comparison(metrics, other):
    top, control = metrics[ARMS[1]], metrics[other]
    return {key: (control[key]["mean"] - top[key]["mean"] if key.startswith("ETT") else
                  top[key]["mean"] - control[key]["mean"]) for key in LABELS}


def documentation(summary):
    rows, metrics = summary["arms"], summary["metrics"]
    n = summary["completed_cells"]
    intro = [f"正式预算已完成 **{n}/9** 个单元。"]
    if n == 9:
        for arm, label in ((ARMS[0], SHORT[0]), (ARMS[2], SHORT[2])):
            wins = [LABELS[k] for k, d in comparison(metrics, arm).items() if d > 0]
            intro.append(f"选一区相对{label}在 **{len(wins)}/7** 项测试的三种子均值更好"
                         + (f"（{'、'.join(wins)}）。" if wins else "。"))
        l128 = metrics[ARMS[1]]["MQAR_L128"]["mean"]
        l256 = metrics[ARMS[1]]["MQAR_L256"]["mean"]
        intro.append(f"选一区的 MQAR 在长度 128 和 256 上分别为 **{l128:.2%}** 和 **{l256:.2%}**，"
                     f"两项中有 {sum(v >= .95 for v in (l128, l256))} 项达到 95%。")
        a4 = metrics[ARMS[1]]["A4_L128"]["mean"]
        a4_dense = metrics[ARMS[2]]["A4_L128"]["mean"]
        intro.append(f"A4 长度 128 的三种子均值，选一区为 **{a4:.2%}**，"
                     f"十六柱全亮为 **{a4_dense:.2%}**。")
    if summary["routing_nmi"]:
        nmi = summary["routing_nmi"]
        sd = f" ± {nmi['sample_sd']:.3f}" if nmi["sample_sd"] is not None else ""
        intro.append(f"选一区的终态归一化互信息为 **{nmi['mean']:.3f}{sd}**，"
                     "一代报告值为 0.107。两代的任务配方与路由粒度有差异。")
        routes = [r["routing"]["frequencies"] for r in rows[ARMS[1]]]
        distinct = [len({max(range(4), key=f.__getitem__) for f in route}) for route in routes]
        intro.append(f"{len(routes)} 个已完成种子中，{distinct.count(4)} 个种子形成四个不同的模态主区。")
    lines = [
        "# 十六柱二代联合实验", "", " ".join(intro), "",
        "**本次为开发机离线模型架构验证，RK3588 实板验收待完成。**", "",
        "## 三臂成绩", "",
        "准确率越高越好，时序均方误差越低越好。误差项采用样本标准差，按种子 0、1、2 汇总。", "",
        "| 测试 | 四柱稠密 | 十六柱选一区 | 十六柱全亮 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in LABELS.items():
        cells = [formatted(metrics[arm][key], key) if arm in metrics else "待完成" for arm in ARMS]
        lines.append("| " + " | ".join((label, *cells)) + " |")
    lines += ["", "### 各种子原始成绩", "",
              "| 对照 | 种子 | A4 32 | A4 128 | MQAR 128 | MQAR 256 | 图像 | 时序干净 | 时序压力 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a, arm in enumerate(ARMS):
        for row in rows.get(arm, []):
            values = [f"{row['metrics'][k]['value']:.4f}" if k.startswith("ETT") else
                      f"{row['metrics'][k]['value']:.2%}" for k in LABELS]
            lines.append("| " + " | ".join((SHORT[a], str(row["protocol"]["seed"]), *values)) + " |")
    lines += ["", "三臂每个样本分别执行 4、4、16 根柱。各柱 40,232 个参数。"
              "选一区与四柱稠密都使用 160,928 个柱参数，十六柱全亮使用 643,712 个。"
              "丘脑、反馈系数、归一化、编码和读出开销单列在完整模型参数中。"
              "相同活跃柱预算对应相同的柱内计算，实际耗时还取决于分组大小与调度。"
              "帕累托图对四个主指标等权取几何均值，准确率用相对四柱稠密的比值，"
              "时序干净均方误差用反向比值。外推与压力指标分别保留在成绩表中。", "",
              "## 脑区分工与反馈", "",
              "热力图按模态行归一化。互信息与条件熵按四模态等权，从正式测试硬路由计算。"
              "互信息归一化采用两边熵的算术平均。曲线每 100 步使用同一批训练内样本，关闭探索噪声。"
              "区编号独立保留，跨种子对照依据各任务的主要脑区。", "",
              "| 种子 | 归一化互信息 | 区域给定模态的条件熵 | 模态给定区域的条件熵 | A4、MQAR、图像、时序主区 | 第 0、1、2、3 区反馈绝对值 |",
              "| --- | ---: | ---: | ---: | --- | --- |"]
    for row in rows.get(ARMS[1], []):
        routing = row["routing"]
        dominant = [max(range(4), key=weights.__getitem__) for weights in routing["frequencies"]]
        lines.append(f"| {row['protocol']['seed']} | {routing['nmi']:.3f} | "
                     f"{routing['conditional_area_given_task_nats']:.3f} | "
                     f"{routing['conditional_task_given_area_nats']:.3f} | "
                     + "、".join(map(str, dominant)) + " | "
                     + "、".join(f"{x:.4f}" for x in row["apical_scale_abs"]) + " |")
    role_rows = rows.get(ARMS[1], [])
    if role_rows:
        a4_vs_vision, a4_vs_ett = [], []
        for seed_row in role_rows:
            frequency = seed_row["routing"]["frequencies"]
            dominant = [max(range(4), key=values.__getitem__) for values in frequency]
            areas = seed_row["apical_scale_abs"]
            a4, _, vision, ett = [areas[i] for i in dominant]
            a4_vs_vision.append(a4 > vision)
            a4_vs_ett.append(a4 > ett)
            lines.append(f"\n种子 {seed_row['protocol']['seed']} 的 A4 主区相对图像与时序主区的反馈绝对值差"
                         f"分别为 {a4-vision:+.4f}、{a4-ett:+.4f}。"
                         f"四模态使用 {len(set(dominant))} 个不同的主区。")
        lines += ["", f"A4 主区的反馈绝对值高于图像主区的种子有 {sum(a4_vs_vision)}/{len(role_rows)} 个，"
                  f"高于时序主区的种子有 {sum(a4_vs_ett)}/{len(role_rows)} 个。"]
    lines += ["", "## 无边界流式切换", "",
              "每个种子使用 16 条留出拼接流，顺序为 A4、图像、时序、MQAR。"
              "边界只供评估，丘脑每拍只读当前特征，指数累计保留系数为 0.85，另加上一拍脑区 0.15 分。"
              "休眠区保留自身的 GRU、Delta、卷积尾和末拍反馈，回访时继续。"
              "以各模态批量评估的最高频区为目标，连续 4 拍命中才算稳定，延迟记为第一拍命中的偏移。"
              "相邻两段主区相同、边界前已经在目标区、区内未稳定三种情况分别计数。"
              "命中延迟均值只包含实际待切且检测成功的试次。锁区纯度统计整个分段。", "",
              "| 种子 | 边界 | 目标区不同 | 边界前已在目标 | 成功／待切 | 平均延迟（拍） | 目标段纯度 |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    delays, attempted = [], 0
    for row in rows.get(ARMS[1], []):
        stream = row["streaming"]
        for j, transition in enumerate(stream["transitions"]):
            delay = transition["mean_delay_frames"]
            attempted += transition["attempted"]
            if delay is not None:
                delays.extend([delay] * transition["detected"])
            delay_text = "无" if delay is None else f"{delay:.2f}"
            left, right = [TASK_ZH[t] for t in stream["order"][j:j + 2]]
            lines.append(f"| {row['protocol']['seed']} | {left} 到 {right} | "
                         f"{'是' if transition['distinct_targets'] else '否'} | {transition['prelocked']} | "
                         f"{transition['detected']}／{transition['attempted']} | {delay_text} | "
                         f"{stream['segment_purity'][j+1]:.1%} |")
    if delays:
        lines += ["", f"汇总 {attempted} 次待切，{len(delays)} 次稳定切换，"
                  f"成功试次平均延迟 **{mean(delays):.2f} 拍**。"]
    purity = summary["stream_purity"]
    if purity and purity["sample_sd"] is not None:
        lines += ["", f"对四段等权的锁区纯度为 **（{purity['mean'] * 100:.2f} ± "
                  f"{purity['sample_sd'] * 100:.2f}）%**，误差项为跨种子的样本标准差。"]
    if summary["diagnostics"]:
        lines += ["", "## 本地短诊断", "",
                  "只用于核对联合更新、数值和单步耗时。中位耗时取最后 5 步，正式成绩只使用全预算单元。", "",
                  "| 对照 | 执行配置 | 预算 | 后五步中位耗时（秒） |",
                  "| --- | --- | ---: | ---: |"]
        for row in summary["diagnostics"]:
            protocol = row["protocol"]
            stage = "初始实现" if row["stage"] == "早期诊断" else "正式实现"
            lines.append(f"| {SHORT[ARMS.index(protocol['arm'])]} | {stage} | {protocol['steps']} | "
                         f"{row['warmed_seconds_per_step_median']:.3f} |")
    if summary["implementation_audit"]:
        lines += ["", "分组投影与逐样本完整脑区进行了同权重前向和梯度核对。"
                  "测试覆盖不等长分组、空脑区和乱序样本，前向和梯度最大绝对差为：", "",
                  "| 精度 | 前向 | 梯度 |", "| --- | ---: | ---: |"]
        for dtype, label in (("torch.float32", "FP32"), ("torch.bfloat16", "混合 BF16")):
            result = summary["implementation_audit"][dtype]
            lines.append(f"| {label} | {result['output_max_abs']:.3g} | {result['gradient_max_abs']:.3g} |")
    lines += [
        "", "## 证据边界", "",
        "分工证据来自四模态输入的实际硬路由。各编码器仍可在共享特征中保留模态差异。"
        "反馈绝对值和切区纯度分别描述已学权重与测试行为。"
        "流式读出准确率与反馈消融需要各自的实验设计，当前切换测试只评分脑区选择和响应时间。",
        "", "## 配方与复现", "",
        "- A4 沿用既有基准的偶置换乘法表、前缀群积和固定测试种子。训练长度 32，测试每种长度 4,096 条，评分取最后一个位置。",
        "- MQAR 每条 16 个不重复键和 16 个不重复值，前 32 拍交替写入，后半段 16 个均匀无放回查询位置，其余为零。每种测试长度 4,096 条，逐查询评分。",
        "- 图像沿用全部官方样本、归一化、反射填充随机裁切和水平翻转。训练排列跨轮连续取样，保留每一轮末尾样本。图像以末 16 拍均值读出。",
        "- 时序使用标准 12／4／4 月、七通道及训练段归一化。历史和预测各 96 拍。测试计入每个标准窗口和全部通道。压力测试以 10% 概率整窗关闭单个输入通道，其余通道叠加标准差 0.25 的高斯扰动。",
        "- 每步四模态批量分别为 96／64／256／32，预测损失乘 2。统一反传、梯度范数裁剪 1.0、一次 AdamW 更新。默认预算为 3,000 步，基准学习率 0.002，权重衰减 0.01。线性预热覆盖前 5%，随后余弦退火。反馈绝对值罚项系数为 0.001。",
        "- 各区沿用四柱预归一化残差链和 FastCore 的融合投影与 Delta 核。输入特征在进入丘脑前均不读取未来拍。选一区按第 0 拍硬选，探索噪声从 0.25 在前四分之一预算降到 0。温度为 1，负载均衡系数为 0.075，软路由条件熵系数为 0.02，直通门控的前向值为 1。",
        "- 三臂同种子共享样本、前后端初值和初始第 0 区。联合更新捕获整步 CUDA Graph，稀疏臂在设备上按真实选区分组，每条序列恰好进入一个完整脑区。混合 BF16 保留 FP32 GRU 与 Delta 状态。",
        "- 各正式单元每 100 步原子保存可恢复状态，评估与结果落盘成功后清理其检查点。汇总保存来源摘要、运行环境、逐种子数值、路由演化和全部切换轨迹。",
        "", "在本地 ARM64 WSL 的工作树根目录运行以下命令。已有正式单元会校验当前配方后跳过。", "",
        "```bash",
        'root="$PWD"',
        'export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 NVIDIA_TF32_OVERRIDE=0 CUDA_VISIBLE_DEVICES=0',
        'export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1',
        'export PYTHONPATH="$root/.cache/axiomnet_v2/deps"',
        'cd "$root/算法/脑区网络研究"',
        'python="$root/.cache/public_bench_venv/bin/python"',
        '"$python" -u -m runs.neurograph_scale16_v2.train --diagnostic 12 --arm 0 --arm 1 --arm 2',
        '"$python" -u -m runs.neurograph_scale16_v2.train',
        '"$python" -W error -m runs.neurograph_scale16_v2.report',
        "```", "",
        "完整数据见 [实验汇总](scale16_v2_summary.json)。", "",
        "![四联实验图](scale16_v2_results.png)", "",
    ]
    (HERE / "README.md").write_text("\n".join(lines), encoding="utf-8")


def score(aggregate, baseline):
    metrics = [aggregate[k]["mean"] / baseline[k]["mean"] for k in PRIMARY_CASES[:3]]
    return float(np.prod([*metrics, baseline["ETT_clean"]["mean"] / aggregate["ETT_clean"]["mean"]]) ** .25)


def figure(summary):
    fonts = Path(os.environ.get("SCALE16_FONT_DIR", "/mnt/c/Windows/Fonts"))
    for name in ("msyh.ttc", "msyhbd.ttc"):
        font_manager.fontManager.addfont(str(fonts / name))
    mpl.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                        "axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
    fig = plt.figure(figsize=(17, 13), layout="constrained", facecolor="#fffefd")
    fig.suptitle(f"十六柱二代 · 四模态联合实验（{summary['completed_cells']}／9 个正式单元）",
                 fontsize=21, fontweight="bold")
    panels = fig.subfigures(2, 2, wspace=.06, hspace=.06)
    panels[0, 0].suptitle("三臂测试成绩", fontweight="bold")
    panels[0, 1].suptitle("丘脑路由与脑区分工", fontweight="bold")
    panels[1, 0].suptitle("连续输入下的实时切区", fontweight="bold")
    panels[1, 1].suptitle("反馈强度与活跃算力", fontweight="bold")
    a0, a1 = panels[0, 0].subplots(2, 1, gridspec_kw={"height_ratios": (1.4, 1.)})
    r0, r1 = panels[0, 1].subplots(2, 1, gridspec_kw={"height_ratios": (1.1, 1.)})
    s0 = panels[1, 0].subplots()
    f0, f1 = panels[1, 1].subplots(2, 1)
    metrics, arms = summary["metrics"], summary["arms"]
    for ax, keys, title in ((a0, tuple(LABELS)[:5], "准确率（%）"),
                            (a1, tuple(LABELS)[5:], "均方误差（越低越好）")):
        positions = np.arange(len(keys))
        lower, upper = 0., 100. if ax is a0 else 0.
        for i, arm in enumerate(ARMS):
            if arm in metrics:
                factor = 100 if ax is a0 else 1
                heights = [metrics[arm][k]["mean"] * factor for k in keys]
                errors = [(metrics[arm][k]["sample_sd"] or 0.) * factor for k in keys]
                lower = min(lower, *(h - e for h, e in zip(heights, errors)))
                upper = max(upper, *(h + e for h, e in zip(heights, errors)))
                ax.bar(positions + (i - 1) * .24, heights, .22, color=COLORS[i], label=SHORT[i],
                       yerr=errors, capsize=3)
        ax.set(xticks=positions, xticklabels=[LABELS[key] for key in keys], ylabel=title)
        if ax is a0:
            margin = .05 * (upper - lower)
            ax.set_ylim(lower - margin if lower < 0 else 0., upper + margin)
            if metrics:
                ax.legend(ncols=3, loc="lower center", bbox_to_anchor=(.5, 1.015), fontsize=9)
        ax.grid(axis="y", alpha=.18)

    sparse = arms.get(ARMS[1], [])
    if sparse:
        # 展示每种子原编号热图，避免脑区置换把专门化平均掉。
        grid = panels[0, 1]
        grid.delaxes(r0)
        slot = r1.get_subplotspec().get_gridspec()[0].subgridspec(1, len(sparse), wspace=.18)
        for i, row in enumerate(sparse):
            ax = grid.add_subplot(slot[0, i])
            matrix = np.asarray(row["routing"]["frequencies"])
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
            ax.set(xticks=range(4), xlabel=f"种子 {row['protocol']['seed']} · 脑区",
                   yticks=range(4), yticklabels=[TASK_ZH[t] if i == 0 else "" for t in TASKS])
            for ii, jj in np.ndindex(matrix.shape):
                ax.text(jj, ii, f"{matrix[ii, jj]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if matrix[ii, jj] > .61 else "#183747")
            points = [entry for entry in row["history"] if "routing" in entry]
            r1.plot([e["step"] for e in points], [e["routing"]["nmi"] for e in points],
                    color=COLORS[i], marker=("o", "D", "^")[i], markersize=3,
                    markevery=(i, 6), label=f"种子 {row['protocol']['seed']}")
        r1.axhline(.107, color="#777777", linestyle="--", linewidth=1., label="一代报告值")
        r1.legend(ncols=4, loc="lower center", bbox_to_anchor=(.5, 1.01), fontsize=8)
        r1.set(xlabel="联合更新步数", ylabel="归一化互信息", ylim=(-.04, 1.04))

        bounds = np.cumsum([0, *sparse[0]["streaming"]["lengths"]])
        for a, b, task, color in zip(bounds, bounds[1:], sparse[0]["streaming"]["order"],
                                     ("#eaeff8", "#f6ecdb", "#e8f1e9", "#efe8f4")):
            s0.axvspan(a, b, color=color)
            s0.text((a + b) / 2, 1.025, TASK_ZH[task], ha="center", transform=s0.get_xaxis_transform())
        for i, row in enumerate(sparse):
            stream = row["streaming"]
            trace = np.asarray(stream["trials"][0]["trace"])
            s0.step(np.arange(len(trace)), trace + i * 5, where="post", color=COLORS[i], linewidth=1.3)
            for j, target in enumerate(stream["targets"]):
                s0.hlines(target + i * 5, bounds[j], bounds[j+1], colors=COLORS[i],
                          linestyles="dotted", alpha=.57)
            for a in range(4):
                f0.bar(a + (i - 1) * .24, row["apical_scale_abs"][a], width=.22, color=COLORS[i],
                       label=f"种子 {row['protocol']['seed']}" if a == 0 else None)
        s0.set(xlim=(0, bounds[-1]), yticks=[i * 5 + a for i in range(len(sparse)) for a in (0, 3)],
               yticklabels=[f"种子 {r['protocol']['seed']} · 区 {a}" for r in sparse for a in (0, 3)],
               xlabel="各种子第一条流的输入拍（实线为实际区，虚线为目标区）")
        f0.set(xticks=range(4), xlabel="脑区", ylabel="反馈系数绝对值")
        f0.legend(ncols=3, loc="lower center", bbox_to_anchor=(.5, 1.01), fontsize=8)
    else:
        for ax in (r0, r1, s0, f0):
            ax.set_axis_off()
            ax.text(.5, .5, "等待选一区正式数据", ha="center", va="center", transform=ax.transAxes)
    if ARMS[0] in metrics:
        best_by_cost = {}
        for i, arm in enumerate(ARMS):
            if arm in metrics:
                active = 4 if i == 2 else 1
                relative = score(metrics[arm], metrics[ARMS[0]])
                best_by_cost[active] = max(relative, best_by_cost.get(active, 0.))
                f1.scatter(active, relative, facecolors="none" if i == 1 else COLORS[i],
                           edgecolors=COLORS[i], linewidths=1.5, s=(42, 145, 90)[i],
                           marker=("o", "D", "^")[i], label=f"{SHORT[i]}（{relative:.3f}）")
        if 4 in best_by_cost and best_by_cost[4] > best_by_cost[1]:
            f1.plot((1, 4), (best_by_cost[1], best_by_cost[4]), color="#4d5868",
                    linestyle=":", label="帕累托前沿", zorder=1)
        f1.legend(loc="best", fontsize=9)
    f1.axhline(1, color="#777777", linestyle="--", linewidth=1)
    f1.set(xlim=(.65, 4.35), xticks=(1, 2, 3, 4), xlabel="活跃柱算力（相对四柱）",
           ylabel="四任务相对表现几何均值")
    temporary = HERE / "scale16_v2_results.tmp"
    fig.savefig(temporary, format="png", dpi=240)
    temporary.replace(HERE / "scale16_v2_results.png")
    plt.close(fig)


def main():
    summary = collect()
    documentation(summary)
    figure(summary)
    save_json(HERE / "scale16_v2_summary.json", summary)


if __name__ == "__main__":
    main()
