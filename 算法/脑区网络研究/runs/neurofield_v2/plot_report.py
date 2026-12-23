"""从逐种子证据生成中文报告、汇总和高清四联图。"""
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean

from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from runs.neurofield_v1.plot_report import format_stats, origin, read, stats


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
RUNS = HERE.parent
CACHE = HERE.parents[3] / ".cache" / HERE.name
A4, MQAR, VISION, ETT, LUNAR = "A4", "MQAR-256", "Patch-CIFAR-10", "ETTm1-H96", "LunarLander-v3"
TASKS = (A4, MQAR, VISION, ETT, LUNAR)
V1, V2, V85 = "NeuroField v1", "NeuroField v2", "NeuroGraph v8.5"
NAMES = ("Transformer", "Mamba", "GRU", "DeltaNet", "AxiomV3", V85, V1, V2)
SHORT = (*NAMES[:5], "八代半", "神经场一代", "神经场二代")
COLORS = ("#4a709f", "#996ec2", "#b96f32", "#698b45", "#248689", "#687686", "#bf697c", "#ae213d")
FIELDS = {A4: ("L32", "L64", "L128"), MQAR: ("L256", "L512"), VISION: ("top1",),
          ETT: ("clean", "sensor_stress"), LUNAR: ("nominal", "sensor_faults", "heavy_wind", "composite")}
LABELS = dict(zip(TASKS, ("群状态跟踪", "键值联想", "图块视觉", "时序预测", "月面着陆"), strict=True))
PRIMARY = dict(zip(TASKS, ("L128", "L512", "top1", "clean", "nominal"), strict=True))
BUDGET = dict(zip(TASKS, (163_000, 300_000, 300_000, 210_000, 62_500), strict=True))
AUDIT_CASE = PRIMARY | {VISION: "test"}
TEST_LABELS = {"top1": "首选准确率", "clean": "干净均方误差", "sensor_stress": "传感器压力均方误差",
               "nominal": "名义", "sensor_faults": "传感器故障", "heavy_wind": "强风", "composite": "复合"}
ACCURACY = (A4, MQAR, VISION)
GOALS = {A4: (.999, None), MQAR: (.999, None), VISION: (.78, .80), LUNAR: (200., 225.)}


def summarize(rows, task, source):
    rows = sorted(rows, key=lambda row: row["seed"])
    seeds = [r["seed"] for r in rows]
    count = rows[0]["parameters"]
    if len(set(seeds)) != len(seeds) or any(r["parameters"] != count for r in rows):
        raise ValueError(f"{task} 的种子或完整参数量不一致")
    return dict(seeds=seeds, parameters=count, complete=seeds == [0, 1, 2],
                within_budget=abs(count - BUDGET[task]) <= .05 * BUDGET[task], source=source,
                metrics={key: stats([r["test"][key] for r in rows]) for key in FIELDS[task]},
                seconds=stats([r["elapsed_seconds"] for r in rows]) if all(
                    r.get("elapsed_seconds") is not None for r in rows) else None)


def archived_lander_timing():
    """按正式评分与权重校验和找回 Transformer 同批训练记录。"""
    root = HERE.parents[3]
    archive = read(RUNS / "axiomnet_v3/lunar_fair_baselines.json")
    model = archive["models"]["CausalTransformer"]
    rows = []
    for i, checkpoint in enumerate(model["checkpoints"]):
        weights = root / checkpoint["path"]
        path = weights.with_name("summary.json")
        if not weights.exists() or not path.exists():
            return []
        with weights.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        row = read(path)
        seed, last = checkpoint["training_seed"], row["history"][-1]
        if (digest != checkpoint["sha256"] or seed != archive["seeds"][i] or
                row["parameters"] != model["parameters"] or
                last["transitions"] != archive["transitions_per_seed"] or
                any(row["regimes"][key]["mean"] != score["seed_means"][i]
                    for key, score in model["regimes"].items())):
            raise ValueError(f"月面着陆 Transformer 训练记录与正式评分不一致，种子 {seed}")
        with path.open("rb") as stream:
            source_digest = file_digest(stream, "sha256").hexdigest()
        rows.append(dict(seed=seed, final_training_record=last, checkpoint_sha256=digest,
                         source=dict(path=path.relative_to(root).as_posix(), sha256=source_digest)))
    return rows


def historical():
    v1_file = RUNS / "neurofield_v1/neurofield_v1_summary.json"
    v1_archive = read(v1_file)
    tables = v1_archive["comparison"]
    for task, table in tables.items():
        row = v1_archive["experiments"][task][0]
        table[V1]["architecture"] = row["architecture"] | {"width": row["width"], "inner": row["inner"]}
    for table in tables.values():
        for row in table.values():
            path = row["source"]["path"]
            row["source"] = origin(v1_file if path == v1_file.name else RESEARCH / path)
    public = RUNS / "axiomnet_public_suite_v1/benchmark_summary.json"
    axiom = RUNS / "axiomnet_v3/benchmark_summary.json"
    graph = RUNS / "neurograph_v85/ETTm1-H96.json"
    archived = read(public)["cells"][ETT]
    sources = {label: (archived[family].values(), public) for label, family in
               zip(NAMES[:4], ("CausalTransformer", "MambaSSM", "GRU", "AxiomNet"), strict=True)}
    sources["AxiomV3"] = (read(axiom)["cells"][ETT].values(), axiom)
    sources[V85] = (read(graph)["records"], graph)
    tables[ETT] = {label: summarize([dict(row, test={k: row["test"][k]["mse"] for k in FIELDS[ETT]})
                                    for row in rows], ETT, origin(path))
                   for label, (rows, path) in sources.items()}
    timing = archived_lander_timing()
    if timing:
        tables[LUNAR]["Transformer"].update(seconds=stats([row["final_training_record"]["elapsed"]
                                                          for row in timing]),
                                            training_timing_evidence=timing, seconds_scope="training")
    for name in ("Mamba", "GRU", "DeltaNet"):
        tables[LUNAR][name]["seconds_scope"] = "training"
    return tables


def collect():
    comparison = historical()
    experiments = {task: [read(p) for p in sorted((CACHE / "full" / task).glob("s*/result.json"))]
                   for task in (*TASKS, "Parity")}
    baselines, outside_budget = {}, {}
    own_source = {"path": "neurofield_v2_summary.json"}
    v2_rows = {}
    for task in TASKS:
        if experiments[task]:
            v2_rows[task] = comparison[task][V2] = summarize(experiments[task], task, own_source)
    for folder in sorted((CACHE / "baselines" / ETT).glob("*")):
        rows = [read(p) for p in sorted(folder.glob("s*/result.json"))]
        if rows:
            baselines[folder.name] = rows
            row = summarize(rows, ETT, own_source)
            if row["complete"] and row["within_budget"]:
                outside_budget[folder.name] = comparison[ETT][folder.name]
                comparison[ETT][folder.name] = row
    gate_path = CACHE / "equivalence.json"
    gate = read(gate_path) if gate_path.exists() else None
    parity = experiments["Parity"]
    parity_passed = bool(parity) and set(parity[0]["test"]) == {"L32", "L64", "L128", "L256"} and all(
        metric == 1. for metric in parity[0]["test"].values())
    full = len(v2_rows) == len(TASKS) and all(r["complete"] and r["within_budget"] for r in v2_rows.values())
    matched = all(comparison[task][name]["within_budget"] and comparison[task][name]["complete"]
                  for task in TASKS for name in NAMES[:6])
    numerical_complete = bool(gate) and set(gate["records"]) == set(TASKS)
    status = ("complete" if parity_passed else "parity_gate_failed") if full and numerical_complete and matched else "partial"
    return dict(status=status, full_budget_runs_complete=full, matched_baselines_complete=matched,
                comparison=comparison, experiments=experiments, forecast_baseline_reruns=baselines,
                forecast_outside_budget_archive=outside_budget, numerical_gate=gate, parity_gate_passed=parity_passed,
                rk3588="本次为本地 N1X 离线模型架构验证，RK3588 实板验收待完成")


def display_metric(value, task):
    if task == ETT:
        suffix = "" if value["sample_sd"] is None else f" ± {value['sample_sd']:.4f}"
        return f"{value['mean']:.4f}" + suffix
    return format_stats(value, 100, "%") if task in ACCURACY else format_stats(value)


def speed_ratio(table, name):
    current = table.get(V2, {}).get("seconds")
    other = table.get(name, {}).get("seconds")
    return other["mean"] / current["mean"] if current and other else None


def audits(data, task):
    case = AUDIT_CASE[task]
    return [row["audit"][case] for row in data["experiments"][task] if case in row.get("audit", {})]


def markdown(data):
    table = data["comparison"]
    total = sum(len(data["experiments"][task]) for task in TASKS)
    parity = data["experiments"]["Parity"]
    text = ["# NeuroField v2", "", f"五项任务已完成 **{total}／15** 个全预算种子。"
            f"六种架构的同预算横评{'齐备' if data['matched_baselines_complete'] else '仍有缺项'}。",
            f"{data['rk3588']}。", ""]
    if parity:
        metrics = "、".join(f"{k} {v:.2%}" for k, v in parity[0]["test"].items())
        text.append(f"奇偶校验种子 0 门禁**{'通过' if data['parity_gate_passed'] else '未通过'}**。{metrics}。")
    else:
        text.append("奇偶校验种子 0 门禁待实测。")
    text.append("")
    for task in TASKS:
        row = table[task].get(V2)
        if row is None:
            text.append(f"- **{task}** 待实测。")
            continue
        result = "、".join(f"{TEST_LABELS.get(k, k)} **{display_metric(row['metrics'][k], task)}**"
                          for k in FIELDS[task] if task == ETT or k == PRIMARY[task])
        note = ""
        if task in GOALS and row["complete"]:
            value = row["metrics"][PRIMARY[task]]["mean"]
            first, upper = GOALS[task]
            label = f"{first:.1%}" if task in ACCURACY else f"{first:g} 点回报"
            note = f"。{'达到' if value >= first else '低于'}目标下限（{label}）"
            if upper is not None and value >= upper:
                note += f"，同时达到 {upper:.0%}" if task == VISION else f"，同时达到 {upper:g} 回报点"
        text.append(f"- **{task}** {result}（{len(row['seeds'])}／3 个种子）{note}。")
    text.extend(("", "## 模型与协议", "",
                 "每拍清除重置样本的状态，再对工作空间施加跨拍衰减并把输入加到首槽。"
                 "残差高速路从原始输入开始。各柱按顺序以 ReLU² 读取当前工作空间，"
                 "其 SwiGLU 残差增量经同一个活跃门写回高速路与活工作空间。"
                 "工作空间写入按槽亲和度的 softmax 分配。下一柱读取更新后的槽位及高速路。"
                 "拍末对高速路和半倍工作空间均值之和归一化，再应用学习的输出增益。",
                 "柱内沿用四拍卷积、带偏置的查询和键、平滑的快权重读取、范数阻尼的 Delta 更新。"
                 "零读共振使高速路增量与回写权重精确为零，并冻结该柱的矩阵和卷积尾。"
                 "所有任务均以固定张量执行全部柱，休眠率衡量状态行为。"
                 "月面着陆用二柱、柱宽 48、头宽 12，其余任务用四柱，各任务均为四头、四槽。",
                 "A4 与奇偶校验训练 1,200 步、批量 128。MQAR 训练 20 轮，每轮 250 步、批量 64。"
                 "视觉使用 50,000 张训练图与 10,000 张测试图、30 轮、批量 256，每张图展开为 64 拍，末 16 拍均值分类。"
                 "ETTm1 使用标准 12／4／4 月切分，以 96 拍预测 96 拍，批量 64、最多 20 轮，"
                 "由验证集最小均方误差选择权重，耐心值 4。"
                 "PPO 使用 64 个环境、32 拍片段、513 次更新，每种子 1,050,624 次交互，每工况 32 个评估回合。"
                 "复合工况包括强风、重力变化和左侧发动机冲量折半。",
                 "监督任务投影采用 BF16，矩阵记忆、卷积尾及工作空间保留 FP32。"
                 "PPO 更新采用 FP32，环境采样在 CPU 运行。"
                 "按固定批次形状编译单拍全图，固定训练和评估形状复用 CUDA Graph。"))
    old_policy = table[LUNAR][V1]["architecture"]
    text.append(f"按 v1 实测存档，月面着陆原配置为 {old_policy['columns']} 柱、柱宽 {old_policy['width']}、"
                f"头宽 {old_policy['width'] // old_policy['heads']}。")
    if total:
        text.extend(("", "| 任务 | 柱数 | 柱宽 | SwiGLU 内宽 | 头宽 | 初始学习率 |",
                     "| --- | ---: | ---: | ---: | ---: | ---: |"))
        for task in TASKS:
            if data["experiments"][task]:
                row = data["experiments"][task][0]
                shape = row["architecture"]
                text.append(f"| {task} | {shape['columns']} | {row['width']} | {row['inner']} | "
                            f"{row['width'] // shape['heads']} | {row['lr']:g} |")
    text.extend(("", "## 数值门禁", ""))
    gate = data["numerical_gate"]
    if gate:
        text.extend(("FP32 前向以逐拍最大绝对误差小于 1e-4 验收。全参数和输入梯度逐元素比较，"
                     "绝对容差 1e-5、相对容差 1e-4。覆盖活跃柱、混合重置、精确休眠以及 BF16 可执行性。",
                     "", "| 任务 | FP32 前向最大绝对误差 | 梯度最大绝对误差 | BF16 诊断偏差 |",
                     "| --- | ---: | ---: | ---: |"))
        for task, row in gate["records"].items():
            text.append(f"| {task} | {row['forward_max_abs']:.3g} | {max(row['gradient_max_abs'].values()):.3g} | "
                        f"{row['bf16_diagnostic_max_abs']:.3g} |")
    else:
        text.append("待实测。")
    for task in TASKS:
        metrics = [TEST_LABELS.get(k, k) for k in FIELDS[task]]
        text.extend(("", f"## {task} · {LABELS[task]}", "",
                     "| 模型 | 完整参数量 | 预算 | 种子 | " + " | ".join(metrics) + " | 记录耗时（秒） |",
                     "| --- | ---: | --- | --- | " + " | ".join(("---:",) * len(metrics)) + " | ---: |"))
        for name in NAMES:
            row = table[task].get(name)
            if row is None:
                text.append("| " + " | ".join([name, "缺测", "待核", "无", *(("缺测",) * len(metrics)), "缺测"]) + " |")
                continue
            source = row["source"]["path"]
            path = source if source == "neurofield_v2_summary.json" else f"../../{source}"
            values = [display_metric(row["metrics"][key], task) for key in FIELDS[task]]
            seconds = format_stats(row["seconds"])
            if row.get("seconds_scope") == "training":
                seconds += "（仅训练）"
            text.append(f"| [{name}]({path}) | {row['parameters']:,} | "
                        f"{'达标' if row['within_budget'] else '超差'} | {'、'.join(map(str, row['seeds']))} | "
                        + " | ".join(values) + f" | {seconds} |")
        ratios = [(name, speed_ratio(table[task], name)) for name in (V1, V85)]
        ratios = [f"{name} 为 {ratio:.2f} 倍" for name, ratio in ratios if ratio is not None]
        if ratios:
            text.extend(("", "归档均值耗时除以 v2 均值耗时，" + "、".join(ratios) + "。"))
    text.extend(("", "均值和样本标准差按训练种子等权计算。月面着陆先计算各训练种子的平均回报。"
                 "历史记录沿用存档设备、编译及计时口径，耗时比属于跨记录比较。"
                 "v2 的监督计时覆盖训练和正式评分，独立记录机制审计。PPO 端到端时间包含评估与机制审计。"
                 "ETTm1 的 Transformer 和 DeltaNet 存档参数超差。补测沿用存档学习率，"
                 "Transformer 调整骨干宽度，DeltaNet 调整 SwiGLU 内宽。",
                 "NeuroField v1 无 ETTm1 实验记录。",
                 "", "## 机制审计", "",
                 "监督任务取固定测试流前四批。月面着陆统计全部有效回合步，表中显示名义工况。"
                 "零读共振率按柱计算。衰减门统计包含休眠时计算的数值。逐拍门值对应的时间常数为 −1／ln(α)，"
                 "计算前将 α 限制在 [1e-7, 1−1e-7]。时间常数的算术均值对饱和门值敏感。"))
    observed = []
    for task in TASKS:
        items = audits(data, task)
        if items:
            alpha = np.mean([row["alpha"] for row in items])
            sleep = np.mean([row["asleep"] for row in items], axis=0)
            observed.append(f"{task} 平均 α 为 {alpha:.4f}，各柱零共振率 {sleep.min():.2%} 至 {sleep.max():.2%}")
    if observed:
        text.extend(("", "。".join(observed) + "。"))
    text.extend(("", "| 任务 | 柱 | 零共振率 | 平均 α | 平均时间常数（拍） |"
                 " 平均总写入 | 平均读共振（槽 0 至 3） | 平均写入（槽 0 至 3） |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"))
    for task in TASKS:
        items = audits(data, task)
        if not items:
            continue
        avg = {key: np.mean([row[key] for row in items], axis=0)
               for key in ("asleep", "alpha", "tau", "read", "write")}
        for i, asleep in enumerate(avg["asleep"]):
            read_slots = "、".join(f"{v:.3f}" for v in avg["read"][i])
            write_slots = "、".join(f"{v:.3f}" for v in avg["write"][i])
            text.append(f"| {task} | {i} | {asleep:.2%} | {avg['alpha'][i].mean():.4f} | "
                        f"{avg['tau'][i].mean():.2f} | {avg['write'][i].sum():.3f} | {read_slots} | {write_slots} |")
    if data["experiments"][A4]:
        text.extend(("", "### A4 种子稳定性", "",
                     "各行的验证集峰值决定选取的权重。零共振率来自相应权重的 L128 正式测试流。",
                     "", "| 种子 | 选取步数 | 验证峰值 | 末次验证 | L128 | 各柱零共振率 |",
                     "| --- | ---: | ---: | ---: | ---: | --- |"))
        for row in data["experiments"][A4]:
            sleep = "、".join(f"{rate:.2%}" for rate in row["audit"]["L128"]["asleep"])
            text.append(f"| {row['seed']} | {row['selected_position']} | {row['validation']:.3%} | "
                        f"{row['history'][-1]['validation']:.3%} | {row['test']['L128']:.3%} | {sleep} |")
    text.extend(("", "## 复现", "",
                 "在本目录的 ARM64 WSL2 中运行 `bash local.sh pipeline`。按种子读取缓存并继续全预算训练。"
                 "可用 `verify` 仅运行数值门禁，`baselines` 单独补测时序对照，`report` 重建交付件。",
                 "数值验收期间，临时环境和编译缓存从 Windows 挂载盘迁至同一 WSL 发行版的原生文件系统，"
                 "依赖版本、源码和训练配方沿用原配置。实训耗时取本次执行实测。",
                 "从 [逐种子汇总](neurofield_v2_summary.json) 可核对评测明细、分布计数、来源校验和及运行环境。"
                 "参见 [高清四联图](neurofield_v2_results.png)。"))
    temporary = HERE / "README.tmp"
    temporary.write_text("\n".join(text) + "\n", encoding="utf-8")
    temporary.replace(HERE / "README.md")


def scale(task):
    return 100 if task in ACCURACY else 1


def comparison_panel(group, table):
    axes = group.subplots(2, 3)
    metrics = [(task, PRIMARY[task]) for task in TASKS] + [(ETT, "sensor_stress")]
    for ax, (task, field) in zip(axes.flat, metrics, strict=True):
        for i, (name, color) in enumerate(zip(NAMES, COLORS, strict=True)):
            row = table[task].get(name)
            if row:
                metric = row["metrics"][field]
                eligible = row["within_budget"] and row["complete"]
                ax.errorbar(metric["mean"] * scale(task), i, xerr=(metric["sample_sd"] or 0) * scale(task),
                            color=color, capsize=2, marker="o" if eligible else "D",
                            markerfacecolor=color if eligible else "white")
        ax.set_yticks(range(len(NAMES)), SHORT, fontsize=8)
        ax.set_ylim(len(NAMES) - .4, -.6)
        title = LABELS[task] if task != ETT else ("时序预测 · 干净" if field == "clean" else "时序预测 · 压力")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("准确率（%）" if task in ACCURACY else "均方误差" if task == ETT else "平均回报")
        ax.grid(axis="x", alpha=.23)


def vision_panel(group, table):
    ax = group.subplots()
    handles, points = [], []
    for name, label, color in zip(NAMES, SHORT, COLORS, strict=True):
        row = table[VISION].get(name)
        if not row or not row["seconds"]:
            continue
        elapsed, score = row["seconds"], row["metrics"]["top1"]
        eligible = row["complete"] and row["within_budget"]
        marker = "o" if eligible else "D"
        face = color if eligible else "white"
        ax.errorbar(elapsed["mean"], score["mean"] * 100, xerr=elapsed["sample_sd"] or 0,
                    yerr=(score["sample_sd"] or 0) * 100, fmt=marker, color=color, markerfacecolor=face, capsize=3)
        handles.append(Line2D([], [], marker=marker, linestyle="", color=color, markerfacecolor=face, label=label))
        if eligible:
            points.append((elapsed["mean"], score["mean"] * 100))
    front, best = [], -float("inf")
    for elapsed, score in sorted(points, key=lambda p: (p[0], -p[1])):
        if score > best:
            front.append((elapsed, score))
            best = score
    if front:
        ax.plot(*zip(*front, strict=True), color="#6e7c85", linestyle="--", alpha=.6)
    ax.legend(handles=handles, loc="best", ncols=2, frameon=False)
    ax.set(xlabel="端到端耗时（秒，对数轴）", ylabel="首选准确率（%）", xscale="log")
    ax.grid(alpha=.23)


def upgrade_panel(group, table):
    axes = group.subplots(2, 3)
    for ax, task in zip(axes.flat, TASKS):
        field = PRIMARY[task]
        points = [table[task].get(name, {}).get("metrics", {}).get(field) for name in (V1, V2)]
        if all(points):
            ax.plot((0, 1), [point["mean"] * scale(task) for point in points], color="#7a6e79", alpha=.5)
        for i, (point, color) in enumerate(zip(points, COLORS[-2:], strict=True)):
            if point:
                ax.errorbar(i, point["mean"] * scale(task), yerr=(point["sample_sd"] or 0) * scale(task),
                            fmt="o", capsize=3, color=color)
            else:
                ax.text(i, .13, "缺测", transform=ax.get_xaxis_transform(), ha="center", color="#697681")
        if task == ETT:
            ax.invert_yaxis()
        title = LABELS[task]
        if all(points):
            delta = (points[1]["mean"] - points[0]["mean"]) * scale(task)
            digits = 3 if task in (A4, MQAR) else 2
            title += f"  {delta:+.{digits}f} " + ("百分点" if task in ACCURACY else "回报点")
        ax.set_title(title, fontsize=11)
        ax.set_xticks((0, 1), ("一代", "二代"))
        ax.set_xlim(-.35, 1.35)
        ax.grid(axis="y", alpha=.23)
    axes.flat[-1].set_axis_off()
    axes.flat[-1].text(.5, .52, "横评图形标记\n实心圆　三个种子齐备且参数匹配\n空心菱形　种子不足或参数超差\n"
                       "误差线　均值加减样本标准差",
                       ha="center", va="center", transform=axes.flat[-1].transAxes)


def mechanism_panel(group, data):
    grid = group.add_gridspec(2, 3, height_ratios=(1, 2.6), width_ratios=(.7, 1.2, 1.2))
    alpha = group.add_subplot(grid[0, :])
    panels = [group.add_subplot(grid[1, i]) for i in range(3)]
    observed = [(task, items) for task in TASKS if (items := audits(data, task))]
    if not observed:
        alpha.text(.5, .5, "等待机制审计", ha="center", va="center", transform=alpha.transAxes)
        for ax in panels:
            ax.set_axis_off()
        return
    labels = []
    for task, items in observed:
        values = np.array([row["alpha_hist"] for row in items]).sum(axis=(1, 2))
        alpha.stairs((values / values.sum(axis=1, keepdims=True)).mean(axis=0) * 100,
                     items[0]["bin_edges"], label=LABELS[task], linewidth=1.6,
                     color=COLORS[TASKS.index(task)])
        labels.extend(f"{LABELS[task]} {i}" for i in range(len(items[0]["asleep"])))
    alpha.set(xlabel="衰减门 α", ylabel="观测占比（%）", xlim=(0, 1))
    alpha.legend(ncols=3, fontsize=8, loc="upper left", frameon=False)
    for ax, key, title, cmap in zip(panels, ("asleep", "read", "write"),
                                     ("零共振率（%）", "平均读共振", "平均写入"),
                                     ("magma_r", "viridis", "cividis"), strict=True):
        values = np.concatenate([np.mean([row[key] for row in items], axis=0) for _, items in observed], axis=0)
        sparse = key == "asleep"
        image = ax.imshow(values[:, None] * 100 if sparse else values, aspect="auto", vmin=0,
                          vmax=100 if sparse else None, cmap=cmap)
        ax.set_title(title, fontsize=10)
        if sparse:
            ax.set_yticks(range(len(labels)), labels, fontsize=7)
            for row, value in enumerate(values):
                ax.text(0, row, f"{value:.1%}", ha="center", va="center", fontsize=7,
                        color="#192535" if value < .4 else "white")
            ax.set_xticks([])
        else:
            ax.set_yticks([])
            ax.set_xticks(range(4), [f"槽 {i}" for i in range(4)], fontsize=8)
        group.colorbar(image, ax=ax, location="bottom", pad=.1, shrink=.95)


def draw(data):
    fonts = Path("/mnt/c/Windows/Fonts")
    for filename in ("msyh.ttc", "msyhbd.ttc"):
        font_manager.fontManager.addfont(str(fonts / filename))
    regular = font_manager.FontProperties(fname=str(fonts / "msyh.ttc"))
    bold = font_manager.FontProperties(fname=str(fonts / "msyhbd.ttc"))
    plt.rcParams.update({"font.family": regular.get_name(), "axes.unicode_minus": False, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(22, 16), layout="constrained")
    fig.suptitle("NeuroField v2　五项全预算基准与机制审计", fontproperties=bold, fontsize=22)
    groups = fig.subfigures(2, 2, wspace=.04, hspace=.07)
    for group, title in zip(groups.flat, ("五项正交横评", "图块视觉速度与精度",
                                         "从一代到二代", "时间衰减与工作空间"), strict=True):
        group.suptitle(title, fontproperties=bold, fontsize=15)
    table = data["comparison"]
    comparison_panel(groups[0, 0], table)
    vision_panel(groups[0, 1], table)
    upgrade_panel(groups[1, 0], table)
    mechanism_panel(groups[1, 1], data)
    target = HERE / "neurofield_v2_results.tmp"
    fig.savefig(target, format="png", dpi=220, facecolor="white")
    plt.close(fig)
    target.replace(HERE / "neurofield_v2_results.png")


def publish():
    result = collect()
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if len(payload.encode("utf-8")) >= 2_000_000:
        raise ValueError("汇总超过 2 MB")
    temporary = HERE / "neurofield_v2_summary.tmp"
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(HERE / "neurofield_v2_summary.json")
    markdown(result)
    draw(result)


if __name__ == "__main__":
    publish()
