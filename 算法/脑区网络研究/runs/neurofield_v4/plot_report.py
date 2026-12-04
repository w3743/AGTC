"""从逐种子证据生成中文报告、汇总及高清四联图。"""
import json
import math
import os
from pathlib import Path

from matplotlib import font_manager, pyplot as plt
import numpy as np

from runs.neurofield_v2 import plot_report as metrics
from runs.neurofield_v35 import plot_report as previous

from .run_suite import CACHE, FAMILY, HERE, PARITY, RUN_ORDER, SEEDS, parity_pass, same_sources, source_stamp

A4, MQAR, VISION, ETT, LUNAR = TASKS = metrics.TASKS
V1, V2, V3, V35 = previous.VERSIONS
V4, V85 = FAMILY, metrics.V85
VERSIONS = (*previous.VERSIONS, V4)
BASELINES = (*metrics.NAMES[:5], "OmniTopo", V85)
NAMES = (*BASELINES, *VERSIONS)
LABELS = dict(zip(TASKS, ("符号跟踪", "键值联想", "图块视觉", "物理时序", "月面着陆"), strict=True))
SCOPE = "本次为本地 N1X 离线模型架构验证，RK3588 实板验收待完成"
SUMMARY = "neurofield_v4_summary.json"
IMAGE = "neurofield_v4_results.png"
RESEARCH = HERE.parents[1]


def points(row, spec):
    return float(previous.score(row, spec)) if row and row["complete"] and row["within_budget"] else None


def collect():
    archive_path = HERE.parent / "neurofield_v35/neurofield_v35_summary.json"
    archive = metrics.read(archive_path)
    table = archive["comparison"]
    for rows in table.values():
        rows[V35]["source"] = metrics.origin(archive_path)

    omni_path = HERE.parent / "omnitopo_v1/benchmark_summary.json"
    omni = sorted(metrics.read(omni_path)["nominal"]["1"]["lunar"]["OmniTopo"], key=lambda r: r["seed"])
    table[LUNAR]["OmniTopo"] = dict(
        seeds=[r["seed"] for r in omni], parameters=omni[0]["cost"]["parameters"],
        complete=False, within_budget=False, source=metrics.origin(omni_path), seconds=None,
        metrics={"nominal": metrics.stats([r["nominal"]["mean"] for r in omni])},
        work_by_seed=[r["training"][-1]["steps"] for r in omni], historical_only=True,
    )

    gate_path = CACHE / "equivalence.json"
    gate = metrics.read(gate_path) if gate_path.is_file() else {}
    current_sources = source_stamp()
    if gate and not same_sources(gate["sources"], current_sources):
        raise ValueError("数值门禁与当前源码散列不一致")
    experiments = {}
    for task in (*TASKS, PARITY):
        records = [metrics.read(path) for path in sorted((CACHE / "full" / task).glob("s*/result.json"))]
        for row in records:
            if not same_sources(row["sources"], current_sources) or row["runtime"] != gate.get("runtime"):
                raise ValueError(f"{task} 的运行记录与数值门禁来源不一致")
        experiments[task] = records
        if task in TASKS and records:
            table[task][V4] = metrics.summarize(records, task, {"path": SUMMARY})
            field = "transitions" if task == LUNAR else "gradient_steps"
            table[task][V4]["work_by_seed"] = [r[field] for r in records]

    spec_path = RESEARCH / "ortho_bench/spec.json"
    dimensions = {dim["task"]: dim for dim in metrics.read(spec_path)["dimensions"]
                  if dim["id"] in {"a4", "mqar", "vision", "ett", "lunar"}}
    spec = {task: dimensions[task]["metrics"] for task in TASKS}
    scores = {name: {task: points(table[task].get(name), spec[task]) for task in TASKS} for name in NAMES}
    eligible = [(name, math.prod(row.values()) ** (1 / len(TASKS))) for name, row in scores.items()
                if all(score is not None for score in row.values())]
    eligible.sort(key=lambda row: (-row[1], row[0]))
    ranking = [dict(architecture=name, score=score, rank=1 + sum(other > score for _, other in eligible))
               for name, score in eligible]

    slots = {task: {V35: archive["workspace_slot_audit"][task][V35],
                    V4: previous.slot_summary(experiments[task], task)} for task in TASKS}
    parity = experiments[PARITY]
    parity_ok = [r["seed"] for r in parity] == list(SEEDS) and all(map(parity_pass, parity))
    numerical_ok = set(gate.get("records", ())) == set(TASKS)
    full = all(scores[V4][task] is not None for task in TASKS)
    status = "进行中"
    if full and numerical_ok and len(parity) == len(SEEDS):
        status = "完成，奇偶校验通过" if parity_ok else "完成，奇偶校验未通过"
    strict_ett = dimensions[ETT] | {"budget": metrics.BUDGET[ETT], "budget_tolerance": .05}
    return dict(status=status, rk3588=SCOPE, base_commit="338a39be", run_order=RUN_ORDER,
                numerical_gate=gate, numerical_gate_passed=numerical_ok, parity_gate_passed=parity_ok,
                current_sources=current_sources,
                full_budget_runs_complete=full, comparison=table, experiments=experiments,
                baseline_coverage={name: sum(x is not None for x in scores[name].values()) for name in BASELINES},
                orthobench_spec=metrics.origin(spec_path), scoring=spec, scores=scores, five_dimensional_ranking=ranking,
                ettm1_ranking=previous.forecast_rank(table[ETT], strict_ett), workspace_slot_audit=slots,
                v35_runtime=archive["numerical_gate"]["runtime"],
                evidence={V35: metrics.origin(archive_path), "OmniTopo": metrics.origin(omni_path)})


def vector(values, digits=3):
    return "、".join(f"{x:.{digits}f}" for x in values)


def timing(row):
    if not row or not row.get("seconds"):
        return "缺测"
    value = metrics.format_stats(row["seconds"])
    return value + "（仅训练）" if row.get("seconds_scope") == "training" else value


def speed(rows, name):
    base, current = rows.get(name, {}), rows.get(V4, {})
    if not (base.get("complete") and current.get("complete") and base.get("seconds") and current.get("seconds")):
        return None
    if base.get("seconds_scope") == "training":
        return None
    return base["seconds"]["mean"] / current["seconds"]["mean"]


def raw_metric(row, task, keys):
    if not row:
        return "缺测"
    return " / ".join(metrics.display_metric(row["metrics"][key], task)
                      if key in row["metrics"] else "缺测" for key in keys)


def task_finding(data, task):
    rows = data["comparison"][task]
    if not rows.get(V4, {}).get("complete"):
        return "待完成三种子"
    row = rows[V4]["metrics"]
    seeds = data["experiments"][task]
    if task == MQAR:
        mean = row["L512"]["mean"]
        delta = mean - rows[V35]["metrics"]["L512"]["mean"]
        n = sum(r["test"]["L512"] >= .995 for r in seeds)
        v1_delta = mean - rows[V1]["metrics"]["L512"]["mean"]
        return (f"L512 较 v3.5 {delta * 100:+.2f}、较 v1 {v1_delta * 100:+.2f} 个百分点，"
                f"{n}/3 种子达到 99.5%")
    if task == VISION:
        mean = row["top1"]["mean"]
        d2 = (mean - rows[V2]["metrics"]["top1"]["mean"]) * 100
        dt = (mean - rows["Transformer"]["metrics"]["top1"]["mean"]) * 100
        return f"{'达到' if mean >= .78 else '低于'} 78%，较 v2 {d2:+.2f}、较 Transformer {dt:+.2f} 个百分点"
    if task == A4:
        n = sum(r["test"]["L128"] == 1. for r in seeds)
        return f"{n}/3 种子达到 100%，历史 v8.5 耗时为本次的 {speed(rows, V85):.2f} 倍"
    if task == ETT:
        place = next(i for i, ranked in enumerate(data["ettm1_ranking"], 1) if ranked["architecture"] == V4)
        best_stress = min(data["ettm1_ranking"], key=lambda r: r["mse"]["sensor_stress"])
        ratio = speed(rows, V85)
        return (f"同预算扩展历史榜第 {place}/{len(data['ettm1_ranking'])}，"
                f"压力误差最低为 {best_stress['architecture']} {best_stress['mse']['sensor_stress']:.4f}，"
                f"历史 v8.5 耗时为本次的 {ratio:.2f} 倍，{'达到' if ratio >= 2.5 else '低于'} 2.5 倍目标")
    delta = row["nominal"]["mean"] - rows[V35]["metrics"]["nominal"]["mean"]
    n = sum(r["test"]["nominal"] >= 195 for r in seeds)
    return f"名义均值较 v3.5 变化 {delta:+.2f}，{n}/3 种子达到 195 分"



def ranking_markdown(data):
    ranked = {r["architecture"]: r for r in data["five_dimensional_ranking"]}
    omni = data["comparison"][LUNAR]["OmniTopo"]
    lines = ["", "## 五维几何均值排名", "",
             "按 OrthoBench 固定锚点将三种子均值映射到 0 至 100 分。A4 取 L128，MQAR 取 L512，视觉取首选准确率，"
             "ETTm1 对干净和传感器压力误差等权，PPO 取名义回报。五项等权，任何一项零分使几何均值为零。"
             "各项均有种子 0、1、2 且完整参数量在本次 ±5% 预算内的架构进入总榜。", "",
             "| 名次 | 架构 | " + " | ".join(LABELS.values()) + " | 几何均值 |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in (*ranked, *(name for name in NAMES if name not in ranked)):
        place = str(ranked[name]["rank"]) if name in ranked else "—"
        total = f"{ranked[name]['score']:.2f}" if name in ranked else "—"
        values = [f"{x:.2f}" if x is not None else "—" for x in data["scores"][name].values()]
        lines.append("| " + " | ".join((place, name, *values, total)) + " |")
    lines.extend(("", f"OrthoBench 六个对照中，OmniTopo 的 LunarLander 档案为 {omni['parameters']:,} 参数、"
                  f"每种子 {omni['work_by_seed'][0]:,} 步，另外四项缺少同协议成绩。其档案只作旁证。"))
    return lines


def task_markdown(data, task):
    rows, fields = data["comparison"][task], metrics.FIELDS[task]
    labels = [metrics.TEST_LABELS.get(key, key) for key in fields]
    out = ["", f"### {task}", "", f"完整模型参数预算 {metrics.BUDGET[task]:,} ± 5%。", "",
           "| 架构 | 参数量 | 种子 | " + " | ".join(labels) + " | 秒 | 历史耗时 / v4 |",
           "| --- | ---: | --- | " + " | ".join(["---:"] * (len(fields) + 2)) + " |"]
    for name in (*BASELINES, *VERSIONS):
        row = rows.get(name)
        if not row:
            out.append("| " + " | ".join((name,) + ("缺测",) * (len(fields) + 4)) + " |")
            continue
        source = row["source"]["path"]
        target = source if source == SUMMARY else f"../../{source}"
        count = f"{row['parameters']:,}" + ("（异预算）" if not row["within_budget"] else "")
        ratio = speed(rows, name)
        values = raw_metric(row, task, fields).split(" / ")
        out.append("| " + " | ".join((f"[{name}]({target})", count, "、".join(map(str, row["seeds"])),
                                     *values, timing(row), f"{ratio:.2f} 倍" if ratio and name != V4 else "—")) + " |")
    if data["experiments"][task]:
        out.append("")
    for row in data["experiments"][task]:
        raw = dict(metrics={key: metrics.stats([row["test"][key]]) for key in fields})
        work = f"{row['transitions']:,} 次交互" if task == LUNAR else f"{row['gradient_steps']:,} 次梯度更新"
        out.append(f"- 种子 {row['seed']} · {raw_metric(raw, task, fields)} · {row['elapsed_seconds']:.2f} 秒 · {work}")
    if task == ETT and V4 in rows:
        prev, now = rows[V35]["work_by_seed"], rows[V4]["work_by_seed"]
        out.extend(("", f"ETTm1 早停后的实际梯度更新数为 v3.5 {vector(prev, 0)}、v4 {vector(now, 0)}。"))
    return out


def audit_markdown(data):
    out = ["| 任务及柱 | 矩阵读出系数均值 ± 通道标准差 | α 偏置映射 | 实测 α | 四槽读权重 | 四槽写权重 |",
           "| --- | ---: | --- | --- | --- | --- |"]
    spreads = []
    for task in TASKS:
        rows = data["experiments"][task]
        if not rows:
            continue
        selected = [row["mechanism"]["selected"] for row in rows]
        audits = [row["audit"][metrics.AUDIT_CASE[task]] for row in rows]
        scales = np.asarray([r["mem_scale"] for r in selected])
        arrays = [np.mean([r["alpha_from_bias"] for r in selected], axis=0)]
        arrays.extend(np.mean([r[key] for r in audits], axis=0) for key in ("alpha", "read", "write"))
        for col, (mean, sd) in enumerate(zip(scales.mean(axis=(0, 2)), scales.std(axis=2).mean(axis=0), strict=True)):
            values = " | ".join(vector(a[col]) for a in arrays)
            out.append(f"| {task} · {col} | {mean:.3f} ± {sd:.3f} | {values} |")
        slots = data["workspace_slot_audit"][task]
        old_range, new_range = ([slots[version][kind]["max_range_of_seed_mean"] for kind in ("read", "write")]
                                for version in (V35, V4))
        initial = data["numerical_gate"]["records"][task]["initial_slot_range_min"]
        mass = np.mean([np.asarray(r["alpha_hist"])[..., -1] / r["samples"] for r in audits], axis=0)
        spreads.append(f"- **{task}** 空状态首柱最小槽权重极差为读 {initial['read']:.4f}、写 {initial['write']:.4f}。"
                       f"正式评估最大读、写极差从 v3.5 的 {vector(old_range, 4)} 变为 {vector(new_range, 4)}。"
                       f"各柱各头中落入 [0.95, 1] 的实测 α 占比最高为 {mass.max():.1%}。")
    return [*out, "", *spreads]


def markdown(data):
    table, experiments = data["comparison"], data["experiments"]
    gate = data["numerical_gate"].get("records", {})
    rank = data["five_dimensional_ranking"]
    current = next((row for row in rank if row["architecture"] == V4), None)
    finals = sum(len(experiments[task]) for task in TASKS)
    parity = experiments[PARITY]
    out = [f"# {V4}", "", f"**五项全预算实验{data['status']}，{finals}/15 个正式种子已落盘。**", "",
           SCOPE + "。", ""]
    if current:
        leader = rank[0]
        out.extend((f"**五维几何均值 {current['score']:.2f} 分，同预算第 {current['rank']}/{len(rank)}。** "
                    f"榜首为 {leader['architecture']}，{leader['score']:.2f} 分。", ""))
    for task in RUN_ORDER:
        if task != PARITY:
            keys = tuple(m["key"] for m in data["scoring"][task])
            out.append(f"- **{task}** {raw_metric(table[task].get(V4), task, keys)}。{task_finding(data, task)}。")
    out.extend(("", f"FP32 门禁 {len(gate)}/5。奇偶校验满分 {sum(map(parity_pass, parity))}/{len(SEEDS)} 种子。", "",
                "## 架构演进与实验口径", "",
                "v1 用并行快权重柱验证读、思、写。v2 将四柱串联，依次更新四槽工作空间。v3 引入两波并行投影，波间传递残差。"
                "v3.5 增加可学习槽嵌入、矩阵读出系数与不同的头衰减初值，取消骨干输出的强制单位归一化。"
                "v4 统一顺序结构，监督任务四柱、PPO 两柱，恢复符号、联想和时序封装原有的输出归一化。"
                "图块分类封装沿用原版，PPO 继续保留骨干幅度。", "",
                "各柱用纯 softmax 寻址。槽嵌入标准差 0.20，仅供寻址。矩阵读出系数 mem_scale 从 0.25 起步。"
                "四头 α 偏置从 0.5、2、3、4 起步，β 偏置从 0 起步。下投影标准差为 1 / sqrt(columns * inner)，层缩放从 0.5 起步。"
                "各柱即时把增量写入残差和工作空间。末端保留 1024 尺度的软限幅。状态由固定形状的矩阵、三拍卷积历史和四槽组成。", "",
                "v3 和 v3.5 将监督输出归一化覆盖为恒等映射。v4 恢复 RMSNorm，并更改串联深度及相应的下投影初始化。"
                "RMSNorm 用每拍向量跨通道的均方根定标，80 维初始嵌入的二范数约为 8.94，均方根约为 1。二范数本身无法推出分类概率饱和。"
                "本轮结果衡量联合效果，各改动的独立贡献、查询输出能量比例及张量核饱和度仍缺配对测量。"
                "仓库源码见 [v3](../neurofield_v3/run_suite.py)、[v3.5](../neurofield_v35/run_suite.py) 和 [v4](run_suite.py)。", "",
                "| 任务与主指标 | v1 | v2 | v3 | v3.5 | v4 |",
                "| --- | ---: | ---: | ---: | ---: | ---: |"))
    for task in TASKS:
        fields = tuple(m["key"] for m in data["scoring"][task])
        cells = [raw_metric(table[task].get(name), task, fields) for name in VERSIONS]
        out.append("| " + " | ".join((task, *cells)) + " |")

    out.extend(ranking_markdown(data))
    out.extend(("", "## 同预算指标与端到端耗时", "",
                "均值 ± 样本标准差按种子计算，耗时单位为秒。v4 监督计时含训练及正式评估，机制审计另计。"
                "PPO 含训练、四工况正式评估和轨迹审计。历史耗时沿用各原档，标出仅训练口径。"
                "倍数为记录秒数相除，受编译缓存、软件版本、早停次数、设备和测量条件影响。"))
    if finals:
        benchmark = sum(row["elapsed_seconds"] for task in TASKS for row in experiments[task])
        parity_time = sum(row["elapsed_seconds"] for row in parity)
        out.extend(("", f"已记录五项正式种子计时合计 {benchmark / 60:.2f} 分钟，奇偶校验计时 {parity_time / 60:.2f} 分钟。"))
    for task in TASKS:
        out.extend(task_markdown(data, task))

    out.extend(("", "## 数值与机制审计", "",
                "FP32 比较编译实现和独立参考实现的逐拍输出、三类状态、读写权重与衰减门。前向绝对误差严格小于 1e-4。"
                "骨干、输入和完整任务头的梯度使用绝对容差 1e-5、相对容差 1e-4，单列 BF16 诊断。"
                "混合重置行与空状态重算逐项核对。", "",
                "| 任务 | 逐拍前向最大误差 | 完整模型前向最大误差 | 骨干 / 完整模型梯度最大误差 | BF16 最大偏差 |",
                "| --- | ---: | ---: | ---: | ---: |"))
    for task, row in gate.items():
        grads = " / ".join(f"{max(row[key].values()):.3g}" for key in ("gradient_max_abs", "full_model_gradient_max_abs"))
        out.append(f"| {task} | {row['forward_max_abs']:.3g} | {row['full_model_forward_max_abs']:.3g} | "
                   f"{grads} | {row['bf16_diagnostic_max_abs']:.3g} |")
    if parity:
        out.append("")
        for row in parity:
            values = "、".join(f"{key} {value:.3%}" for key, value in row["test"].items())
            out.append(f"- 奇偶校验种子 {row['seed']} **{'通过' if parity_pass(row) else '未通过'}**。{values}。")
    out.extend(("", "监督审计取固定测试流的前四批，PPO 机制表取名义工况有效步。逐种子汇总后再等权，柱和槽从 0 编号。"
                "JSON 保留逐通道矩阵系数、槽嵌入范数、门值直方图和 PPO 四工况回合明细。", "", *audit_markdown(data),
                "", "## 复现与范围", ""))
    if runtime := data["numerical_gate"].get("runtime"):
        host = runtime["hardware"]
        out.append(f"本机 ARM64 WSL2、{host['gpu_name']}、PyTorch {host['torch']}、Triton {host['triton']}。")
    out.extend(("", "基于提交 `338a39be`。在本目录执行 `bash local.sh pipeline`，依次运行键值联想、图块视觉、"
                "奇偶校验与 A4、时序及 PPO。`geometry` 核查预算，`verify` 运行 FP32 门禁，`report` 以警告即错误重建交付件。"
                "训练中断后用同一命令恢复。监督按轮次或更新区间恢复，PPO 恢复训练与仿真状态，已完成种子删除暂存权重。"
                "首次 MQAR 种子 0 完成后，种子 1 的 CUDA Graph 捕获被前一个种子的 Triton 模块卸载打断。"
                "随后每个种子用独立进程启动，保留已完成种子和数值门禁的原始源码散列。模型、更新与评估函数沿用原实现。", "",
                "MQAR 训练 20 轮，每轮 250 步、批量 64，评估 L256 和 L512。视觉用官方 50,000/10,000 张图像，"
                "30 轮、批量 256。A4 和奇偶校验训练 1,200 步、批量 128，A4 从 L32 外推到 L128。"
                "ETTm1 以 12/4/4 月切分，用前 96 拍预测 96 拍，最多 20 轮及验证早停。PPO 每种子交互 1,050,624 步，"
                "每工况 32 回合。监督投影使用 BF16，递推状态保持 FP32。PPO 使用 GPU 更新和 CPU 仿真环境。", "",
                "RK3588 的目标周期、截止时间、尾延迟和功耗预算待定，板端时延、故障恢复和原生运行时一致性待实测。", "",
                f"[逐种子原始证据]({SUMMARY}) · [高清四联图]({IMAGE})", ""))
    return "\n".join(out)



def comparison(group, data):
    ax = group.subplots()
    names = (*BASELINES, *VERSIONS)
    matrix = [[data["scores"][name][task] for task in TASKS] for name in names]
    previous.matrix(ax, matrix, names, list(LABELS.values()), "按固定锚点换算的三种子得分", hi=100, digits=1)


def overall(group, data):
    ax = group.subplots()
    rank = data["five_dimensional_ranking"]
    names = [row["architecture"] for row in rank]
    values = [row["score"] for row in rank]
    marks = np.arange(len(names))
    ax.barh(marks, values, color=["#008172" if name == V4 else "#476f9a" for name in names], height=.60)
    ax.set(yticks=marks, yticklabels=names, xlim=(0, 108), xlabel="五项等权几何均值（分）")
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#b3bcc8", alpha=.4)
    ax.spines["left"].set_visible(False)
    for mark, value in zip(marks, values, strict=True):
        ax.text(value + 1.3, mark, f"{value:.2f}", va="center")


def evolution(group, data):
    ax, detail = group.subplots(2, 1, gridspec_kw={"height_ratios": (3, 2)})
    versions = ("v1", "v2", "v3", "v3.5", "v4")
    points = [[data["scores"][name][task] for name in VERSIONS] for task in TASKS]
    colors = ("#0b7c6e", "#c44843", "#2669a2", "#7761a8", "#a66c24")
    for task, values, color, marker in zip(TASKS, points, colors, "os^vD", strict=True):
        ax.plot(range(len(versions)), np.asarray(values, dtype=float), color=color, marker=marker, lw=1.8, label=LABELS[task])
    ax.set(xticks=range(len(versions)), xticklabels=versions, ylim=(-4, 106), ylabel="单项得分")
    ax.grid(axis="y", alpha=.24)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=5, fontsize=8, frameon=False)
    notes = []
    for task in TASKS:
        row = []
        keys = tuple(metric["key"] for metric in data["scoring"][task])
        for name in VERSIONS:
            evidence = data["comparison"][task].get(name)
            if not evidence:
                row.append("—")
                continue
            values = [evidence["metrics"][key]["mean"] for key in keys]
            row.append(" / ".join(f"{v:.4f}" if task == ETT else f"{v:.2f}" if task == LUNAR else f"{v:.2%}" for v in values))
        notes.append(row)
    previous.matrix(detail, points, list(LABELS.values()), versions, "三种子均值", hi=100, labels=notes)


def draw(data):
    fonts = Path(os.environ.get("NEUROFIELD_FONT_DIR", "/mnt/c/Windows/Fonts"))
    regular, bold = (font_manager.FontProperties(fname=str(fonts / name)) for name in ("msyh.ttc", "msyhbd.ttc"))
    for font in (regular, bold):
        font_manager.fontManager.addfont(font.get_file())
    plt.rcParams.update({"font.family": regular.get_name(), "font.size": 9, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(25, 18), dpi=220, layout="constrained")
    headline = fig.suptitle(f"NeuroField v4　五项全预算实验 · {data['status']}", fontproperties=bold, fontsize=21)
    groups = fig.subfigures(2, 2, wspace=.065, hspace=.08)
    titles = ("五项正交横评", "五维几何均值排名", "一代至四代指标演进", "工作空间槽分化与多时间尺度")
    headings = [group.suptitle(title, fontproperties=bold, fontsize=15)
                for group, title in zip(groups.flat, titles, strict=True)]
    comparison(groups[0, 0], data)
    overall(groups[0, 1], data)
    evolution(groups[1, 0], data)
    previous.mechanism(groups[1, 1], data["experiments"])
    previous.check_text(fig, (headline, *headings))
    fig.set_layout_engine("none")
    target = (HERE / IMAGE).with_suffix(".tmp")
    fig.savefig(target, format="png", dpi=220, facecolor="white")
    plt.close(fig)
    target.replace(HERE / IMAGE)


def publish():
    data = collect()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if len(payload.encode("utf-8")) >= 2_000_000:
        raise ValueError("汇总超过 2 MB")
    report = markdown(data)
    draw(data)
    for filename, content in ((SUMMARY, payload), ("README.md", report)):
        path = HERE / filename
        temporary = path.with_suffix(".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)


if __name__ == "__main__":
    publish()
