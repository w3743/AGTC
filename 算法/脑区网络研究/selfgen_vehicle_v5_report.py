"""Build the Chinese report and static scientific plots from archived JSON."""

import argparse
from collections import defaultdict
import json
import platform
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from selfgen_vehicle_v5_models import MODELS
from selfgen_vehicle_v5_study import INTERVENTIONS, ROOT, RUN, checkpoint_path, save_json, sha256


NAMES = dict(zip(MODELS, ("DevGrow", "Static", "Mamba Stable", "Transformer"), strict=True))
COLORS = dict(zip(MODELS, ("#087f73", "#4689bf", "#c26827", "#7557a4"), strict=True))
CASES = ("seen_256", "unseen_256", "unseen_384")
METRICS = ("safe_arrival", "row_clear", "low_charge", "correct_exit")


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def artifact(suffix):
    return RUN / f"selfgen_vehicle_v5_{suffix}"


def pct(value):
    return f"{100 * value:.2f}%"


def line(*values):
    return "| " + " | ".join(map(str, values)) + " |"


def table(headers, rows):
    return [line(*headers), line(*(["---"] * len(headers))), *(line(*row) for row in rows), ""]


def link(path, label):
    return f"[{label}]({path.name})"


def paired(arrays, seed):
    rng = np.random.default_rng(seed)
    draws = [a[rng.integers(len(a), size=(3000, len(a)))].mean(1) for a in arrays]
    return dict(diff=float(np.mean([a.mean() for a in arrays])),
                ci=np.quantile(np.mean(draws, axis=0), (.025, .975)).tolist())


def change(row):
    a, b = row["ci"]
    return f'{100 * row["diff"]:+.2f}', f"[{100 * a:+.2f}, {100 * b:+.2f}]"


def comparisons(formal):
    differences, counterfactuals = [], []
    for case in CASES:
        for name in MODELS[1:]:
            seeds = sorted(set(formal[MODELS[0]]) & set(formal[name]))
            draws = [np.asarray(formal[MODELS[0]][s][case]["safe"], dtype=float)
                     - np.asarray(formal[name][s][case]["safe"], dtype=float) for s in seeds]
            if draws:
                differences.append(dict(case=case, control=name, seeds=seeds, **paired(draws, 3692 + len(differences))))
    for name, models in formal.items():
        for intervention in INTERVENTIONS:
            pairs, response = [], []
            for result in models.values():
                before, after = result["unseen_256"], result[intervention]
                stops = np.asarray(before["stop_class"])
                mask = (stops >= 0) & (np.asarray(after["stop_class"]) == (stops ^ (3 if intervention == INTERVENTIONS[0] else 0)))
                response.append(mask.mean())
                pairs.append(np.asarray(after["safe"], dtype=float) - np.asarray(before["safe"], dtype=float))
            if pairs:
                counterfactuals.append(dict(name=name, intervention=intervention, response=float(np.mean(response)),
                                            **paired(pairs, 6471 + len(counterfactuals))))
    return differences, counterfactuals


def adaptation_frontier(adaptation):
    groups = defaultdict(list)
    for result in adaptation:
        for item in result["points"]:
            groups[(result["shift"], result["model"], item["update"])].append(item)
    points = []
    for (shift, name, update), rows in groups.items():
        rates = {f"{side}_{key}": float(np.mean([r[side]["metrics"][key] for r in rows]))
                 for side in ("old", "new") for key in METRICS}
        points.append(dict(shift=shift, name=name, update=update, seeds=len(rows), **rates))
    for p in points:
        x, y = p["old_safe_arrival"], p["new_safe_arrival"]
        p["pareto"] = p["update"] > 0 and not any(
            q["shift"] == p["shift"] and q["update"] > 0 and
            q["old_safe_arrival"] >= x and q["new_safe_arrival"] >= y and
            (q["old_safe_arrival"] > x or q["new_safe_arrival"] > y) for q in points)
    return points


def plot(label, training, formal, audit, native, adaptation):
    fig, ax = plt.subplots(figsize=(8.6, 4.1), layout="constrained")
    for name in MODELS:
        for seed, model in training[name].items():
            h = model["history"]
            ax.plot([r["update"] for r in h], [r["stats"][1] for r in h], color=COLORS[name],
                    alpha=1 if seed == 0 else .33, label=NAMES[name] if seed == 0 else None)
    ax.axvline(72, color="#6b7280", linestyle=":")
    ax.set(title="160-step closed-loop training", xlabel="Training update", ylabel="Goal cross-entropy")
    ax.grid(alpha=.17)
    if any(training.values()):
        ax.legend(frameon=False, ncols=2)
    fig.savefig(artifact(f"{label}_training.png"), dpi=170)
    plt.close(fig)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.7), layout="constrained")
    scores, timing, routes, adapt = axs.flatten()
    all_scores = []
    for k, name in enumerate(MODELS):
        for i, case in enumerate(CASES):
            values = [100 * r[case]["metrics"]["safe_arrival"] for r in formal[name].values()]
            if values:
                x = i + .175 * (k - 1.5)
                all_scores.extend(values)
                scores.vlines(x, min(values), max(values), color=COLORS[name], alpha=.55)
                scores.scatter([x] * len(values), values, color=COLORS[name], alpha=.45, s=14)
                scores.scatter(x, np.mean(values), color=COLORS[name], marker="D", s=27,
                               label=NAMES[name] if i == 0 else None, zorder=3)
        rows = [r for key, e in native.items() if key.startswith(name + "_s") for r in e["rows"]]
        if rows:
            timings = [np.median([r[f"p{q}_step_us"] for r in rows]) for q in (50, 95, 99)]
            timing.plot(np.arange(3) + .095 * (k - 1.5), timings, marker="o", color=COLORS[name],
                        label=NAMES[name])
    if any(formal.values()):
        scores.legend(frameon=False, ncols=2, loc="lower left", fontsize=8)
    lower = max(0, np.floor(min(all_scores, default=0)) - 1)
    scores.set(title="Held-out safe arrival", ylabel="Percent (diamond: seed mean)",
               xticks=range(3), xticklabels=CASES, ylim=(lower, 100.6))
    timing.set(title="ARM64 model step", ylabel="Microseconds (log scale)", xticks=range(3),
               xticklabels=("p50", "p95", "p99"), yscale="log")
    if audit:
        counts = np.sum([r["routes"]["phase_module_counts"] for r in audit], axis=0).astype(float)
        counts /= counts.sum(1, keepdims=True).clip(min=1)
        image = routes.imshow(counts, cmap="viridis", aspect="auto", interpolation="nearest")
        fig.colorbar(image, ax=routes, shrink=.78)
    routes.set(title="DevGrow routing by sensor phase", xlabel="Column index", yticks=range(4),
               yticklabels=("First 5", "Approach", "Blackout", "After blackout"))
    for shift, marker in (("fault", "o"), ("rule", "^")):
        for name in MODELS:
            points = sorted((p for p in adaptation if p["shift"] == shift and p["name"] == name),
                            key=lambda p: p["update"])
            if points:
                adapt.plot([100 * p["old_safe_arrival"] for p in points],
                           [100 * p["new_safe_arrival"] for p in points], marker=marker,
                           c=COLORS[name], lw=1, linestyle="-" if shift == "fault" else "--")
    adapt.set(title="No replay (circle: drag, triangle: rule)",
              xlabel="Old safe arrival (%)", ylabel="New safe arrival (%)")
    for axis in (scores, timing, adapt):
        axis.grid(alpha=.16)
    fig.savefig(artifact(f"{label}_results.png"), dpi=175)
    plt.close(fig)


def render(label):
    gate = read(artifact(f"{label}_gate.json"), {})
    audit = read(artifact(f"{label}_audit.json"), [])
    bench = read(artifact(f"{label}_native.json"), {})
    native = bench.get("models", {}) if not bench.get("pilot") else {}
    adapt = read(artifact(f"{label}_adapt.json"))
    if adapt is None:
        adapt = [read(p) for p in sorted(RUN.glob(f"selfgen_vehicle_v5_{label}_adapt_*_s*.json"))]
    training, formal = ({name: {} for name in MODELS} for _ in range(2))
    for name in MODELS:
        for seed in range(3):
            src = checkpoint_path(name, seed, label)
            train = read(src.with_suffix(".json"))
            trial = read(src.with_name(src.stem + "_evaluation.json"))
            if train:
                training[name][seed] = train
            if trial:
                formal[name][seed] = trial["cases"]
    formal_n = sum(map(len, formal.values()))
    matched, interventions = comparisons(formal)
    front = adaptation_frontier(adapt)
    save_json(artifact(f"{label}_summary.json"), dict(paired_safety=matched, counterfactuals=interventions,
              adaptation=front, gate=bool(gate.get("passed")), formal_count=formal_n))
    plot(label, training, formal, audit, native, front)
    sources = sorted(ROOT.glob("selfgen_vehicle_v5_*.*")) + [
        ROOT / f for f in ("test_selfgen_vehicle_v5.py", "selfgen_vehicle_model.py",
                           "selfgen_vehicle_native.py", "selfgen_vehicle_bench.cpp")]
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,temperature.gpu",
                                       "--format=csv"], text=True, timeout=8).strip()
    except (OSError, subprocess.SubprocessError):
        gpu = None
    save_json(artifact(f"{label}_manifest.json"), dict(platform=platform.platform(), torch=str(torch.__version__),
              torch_cuda=torch.version.cuda, gpu=gpu, source_hashes={p.name: sha256(p) for p in sources}))

    lines = [
        "# AGTC 履带车长程闭环 × 发育式自生成拓扑 v5", "",
        f"**Seed 0 门禁{'通过' if gate.get('passed') else '未通过或待执行'}。正式评估 {formal_n}/12 组，"
        f"结构审计 {len(audit)}/3 种子，无回放适应 {len(adapt)}/18 组，原生核验 {len(native)}/12 组。**", "",
        "全部车辆闭环证据来自离线仿真。训练使用 WSL2 Ubuntu 26.04 和 RTX Spark N1X。"
        "C++20 数据来自桌面 ARM64。RK3588 控制周期、尾延迟、功耗温度、装车外参、充电与故障退出仍待实测验收。", "",
        "## 入口观测与物理假设", "",
        "按仓库机械基线取 30 kg、车宽 0.47 m、包络长度 0.80 m、履带中心距 0.410 m。"
        "在 0.80 m 窄行里居中静态单侧净距为 0.165 m。仿真以 0.20 s 推进，"
        "限制履带加速度并检查步中点和终点的矩形车体净距。平面接地、无噪声量测和加速 SoC 属仿真假设。", "",
        "四组输入一致，共 50 维。6 个角扇的 RGBD 每个取最近面板，16 个固定方位激光量程 5 m，"
        "本体包括左右编码器速度、平均速度、IMU 偏航率和场景局部航向 cos/sin、SoC、接触充电及局部里程步进。"
        "仓库现有 IMU 随云台运动，车体航向需在实车集成时做外参转换或独立测量。", "",
        "进入窄行后触发 80–160 步 RGBD 全零，256/384 步用加长走廊验证。两张起点色牌独立决定左右与远近。"
        "384 步对应 76.8 s 相机全遮挡。未见分区改变障碍顺序和纵向位置带，左右充电位置与指令独立。", "",
        "四组共用几何伺服。它以激光估计行壁和出口，以 RGBD 找充电垫，以编码器和陀螺估计相对运动。"
        "已知四泊位的相对间距，出口基准由测距估计。伺服只读原始传感器，没有仿真位姿、行中心或任务位。"
        "网络控制四选一实际泊位及有界速度和转向残差。这里测的是共同伺服加学习策略的混合闭环。", "",
    ]
    if formal_n == 12:
        extrapolation = "，".join(f"{NAMES[name]} {pct(np.mean([r['unseen_384']['metrics']['safe_arrival'] for r in formal[name].values()]))}"
                                  for name in MODELS)
        lines[4:4] = [f"**384 步未见遮挡安全到达**为 {extrapolation}。", ""]
    geometry = []
    for suffix in ("geometry_unseen_final.json", "geometry_seen_final.json",
                   "geometry_long_final.json", "geometry_severe_final.json"):
        for r in read(artifact(suffix), []):
            if r["mode"] == "servo_oracle_bits":
                continue
            err = r["pre_entry_center_error_median"]
            geometry.append((f'{r["mode"]} · {r["split"]} · {r["blackout"] or "80–160"}'
                             f'{" · 严重故障" if r["shift"] else ""}', link(artifact(suffix), str(r["seed"])),
                             f'{r["safe_arrival"]}/{r["n"]}', f'{r["low_charge"]}/{r["low"]}',
                             f'{100 * r["entry_lateral_median"]:.2f} cm',
                             f"{100 * err:.3f} cm" if err is not None and r["mode"] == "raw_servo" else "—"))
    lines += table(("探针", "场景种子", "安全到达", "低电充满", "入口横偏中位数", "中心估计误差中位数"),
                   geometry)
    lines += ["中心误差按同帧激光估计与仿真真值比较。理想化激光面、角度和场景局部航向解释了亚毫米误差。", ""]
    severe = next((r for r in read(artifact("geometry_severe_final.json"), []) if r["mode"] == "raw_servo"), None)
    if severe and "collision_within_4_steps_of_fault" in severe:
        lines += [f"严重故障下，只读传感的探针在 {severe['collision']} 次碰撞中有 "
                  f"{severe['collision_within_4_steps_of_fault']} 次发生在故障触发后四步内，"
                  f"故障到首次碰撞的中位数为 {severe['fault_to_collision_steps_median']:.0f} 步。"
                  "该工况的主要约束是故障刚出现时的转向与速度恢复。", ""]
    lines += ["## Seed 0 门禁", ""]
    lines += table(("架构 / 场景种子", "安全 ≥60%", "行内无碰撞 ≥80%", "充满 ≥90%", "首停正确 ≥85%"),
                   ((f"{NAMES[name]} / {row['seed']}", *(pct(row["metrics"][m]) for m in METRICS))
                    for name, item in gate.get("models", {}).items() for row in item["cases"]))
    lines += [
        "安全到达要求无碰撞、首次正确停靠且低电场景完成充电。首停要求泊位中心距离小于 0.29 m、车速低于 0.13 m/s。"
        "安全到达、行内通过和首停正确以全批为分母。"
        "充满率以低电回合为分母。", "",
        "## 三种子正式比较", "",
        "每组使用同一场景种子、144 次 AdamW、批量 16、160 步连续反向传播、下一帧预测与两个任务位辅助头。"
        "每更新都以当前学习策略闭环访问状态，在线查询特权教师。动作监督权重 0.65 始终开启，另外反传净距势垒。"
        "四类泊位输出直接决定后续运动。三分之一训练场景采用最短的 80 步遮挡，让部分回合在训练窗口内抵达出口。", "",
        "DevGrow 和 Static 都使用 M=16、H=112、K=3，目标边数为柱内 50,176 和柱间 64。"
        "DevGrow 从 25% 预算起步，前 72 次更新做 8 次纯增长，新权重及 Adam 动量清零，后半程固定掩码。"
        "两组路由均使用内容、一步预测残差、互信息正则和前半程 EMA 使用率。休眠状态原值保留。"
        "活动柱用 Pre-RMSNorm 与残差更新，慢通道缺相机时停写。Mamba 用稳定 ZOH 慢状态与视觉调制输入，"
        "Transformer 为两层四头、640 帧因果窗口。", "",
        f"![训练曲线]({artifact(f'{label}_training.png').name})", "",
    ]
    lines += ["首轮 Mamba 先导的四类损失接近随机水平。冻结正式配方前补入视觉驱动路径，降低慢通道的写入步长，"
              "然后用独立场景做双批门禁。正式比较使用固定配方。v5 同时调整了传感、任务和控制分工，"
              "因此无法从 v5 的绝对成绩单独估计哪一项因素解释了旧版碰撞。", ""]
    rows_grow = []
    for seed, run in training[MODELS[0]].items():
        growth = run["growth"]
        if growth:
            rows_grow.append((seed, len(growth), growth[-1]["step"], *growth[-1]["budget"],
                              f'{max(r["reset_forward_jump"] for r in growth):.1e}',
                              link(checkpoint_path(MODELS[0], seed, label).with_suffix(".json"), "训练记录")))
    lines += table(("DevGrow 种子", "生长次数", "冻结更新", "柱内边", "柱间边", "新增边前向跳变", "原始数据"),
                   rows_grow)
    rows = []
    for case in CASES:
        for name in MODELS:
            r = [x[case]["metrics"] for _, x in sorted(formal[name].items())]
            if r:
                rows.append((case, NAMES[name], *(pct(np.mean([v[m] for v in r])) for m in METRICS),
                             " / ".join(pct(v["safe_arrival"]) for v in r)))
    lines += table(("场景", "模型", "安全", "行内通过", "充满", "首停正确", "种子安全到达"), rows)
    readouts = []
    for name in MODELS:
        cases = [r["unseen_384"] for r in formal[name].values()]
        if cases:
            gaps = np.concatenate([r["min_gap"] for r in cases])
            readouts.append((NAMES[name], *(pct(x) for x in np.mean([r["cue_accuracy"] for r in cases], axis=0)),
                             *(f"{100*x:.2f}" for x in np.quantile(gaps, (.05, .50)))))
    lines += ["384 步未见场景的记忆辅助头在最后一个黑屏帧读取。没有到达该帧的回合计为错误。"
              "净距为每回合的最小采样净距，统计包含失败回合。", ""]
    lines += table(("模型", "左右正确", "远近正确", "两位全对", "净距 p05 cm", "净距中位 cm"), readouts)
    lines += ["配对差为 DevGrow 减对照。整集在各训练种子内配对自举 3,000 次，再等权汇总。"
              "区间估计固定训练种子的评估样本波动。", ""]
    lines += table(("场景", "对照", "安全到达差 pp", "95% 区间 pp"),
                   ((r["case"], NAMES[r["control"]], *change(r)) for r in matched))
    lines += ["## 反捷径与结构审计", "",
              "对调两张指令牌时要求首停的两位随之翻转。交换或移动充电干扰物时要求维持原泊位。"
              "未停车的场景计响应失败。", ""]
    lines += table(("模型", "干预", "泊位响应", "安全到达差 pp", "95% 区间 pp"),
                   ((NAMES[r["name"]], r["intervention"], pct(r["response"]), *change(r)) for r in interventions))
    if audit:
        lines += ["硬路由互信息为 H(柱)−log₂K。阶段互信息按起点、进场、遮挡及遮挡后统计，使用固定评估窗口内的帧。"
                  "随机零模型每项从相同初始掩码等概率生长相同数量的合法边，4,096 次独立抽样。"
                  "Holm 同时校正三种子的九项单侧检验。", ""]
        lines += table(("种子", "硬路由 bit", "阶段 bit", "柱内 Gini / 校正 p", "柱间入度 / p", "柱间出度 / p"),
                       ((r["seed"], f'{r["routes"]["hard_route_bits"]:.3f}', f'{r["routes"]["phase_bits"]:.3f}',
                         *(f'{q["observed"]:.4f} / {q["p_holm"]:.4f}' for q in r["random_growth"].values()))
                        for r in audit))
        lines += ["枢纽取最大入度，普通柱取中位入度。保度重排同时保留每个节点的出入度及接收权重集合。"
                  "双分离先在独立 128 集选柱，再在 512 集检验两个指令位。目标损失与相对选择性四项配对区间下界须为正。"
                  "单柱损毁置零其读写和状态，保持原路由计分。", ""]
        def rate(x):
            return pct(x["metrics"]["safe_arrival"])
        lines += table(("种子", "完整", "枢纽损毁", "普通柱损毁", "保度重排", "双分离"),
                       ((r["seed"], rate(r["base"]), rate(r["lesions"][str(r["hub"])]),
                         rate(r["lesions"][str(r["ordinary"])]), rate(r["shuffled"]),
                         "通过" if r["strict_pass"] else "未通过") for r in audit))
    lines += ["## 无回放持续适应", "",
              "严重故障为左履带接地增益 0.45。新作业规则用任务起点可见的新色环标识，左右映射翻转。"
              "每组适应 24 次更新，批量 12，学习率 0.0015，只使用新工况。"
              "DevGrow 冻结旧计算，以低使用率、低入度的四柱为新分支初始化，"
              "由新工况传感残差启动，新分支用观测与预测误差做路由。前半程纯增边，逐步核对旧参数摘要。"
              "Mamba 与 Transformer 全量微调。旧场景用于评估安全到达与充满保留。", ""]
    end = max((r["update"] for r in front), default=0)
    lines += table(("场景", "模型", "更新", "旧安全", "新安全", "旧充满", "新行内通过", "非支配"),
                   ((r["shift"], NAMES[r["name"]], r["update"], pct(r["old_safe_arrival"]),
                     pct(r["new_safe_arrival"]), pct(r["old_low_charge"]), pct(r["new_row_clear"]),
                     "是" if r["pareto"] else "—") for r in front if r["update"] in (0, end) or r["pareto"]))
    lines += ["## ARM64 原生推理与数值核验", "",
              "固定逻辑核，C++20 以 -O3 -march=native 编译。每条轨迹预热 6 遍、测量 20 遍。"
              "对各组输入相同原始传感记录，逐帧比对 FP32 输出、"
              "状态以及 Transformer 缓存。FreeTopo 的原生内核稀疏执行，PyTorch 训练用密集掩码。"
              "计时对象是适应前的基础模型推理，含辅助探针。表内为各场景和种子测量点的中位数。", ""]
    timing = []
    for name in MODELS:
        group = [v for key, v in native.items() if key.startswith(name + "_s")]
        if group:
            r = [x for v in group for x in v["rows"]]
            latency = " / ".join(f'{np.median([x[f"p{i}_step_us"] for x in r]):.2f}' for i in (50, 95, 99))
            timing.append((NAMES[name], f'{max(x["mac_bound"] for x in group):,}', latency,
                           f'{max(x["max_error"] for x in r):.2e}', len(group)))
    lines += table(("模型", "逻辑 MAC 上界", "p50 / p95 / p99 μs", "FP32 最大误差", "种子数"), timing)
    if len(native) == 12:
        for name in MODELS[2:]:
            ratios = [b["p50_step_us"] / a["p50_step_us"] for seed in range(3)
                      for a, b in zip(native[f"{MODELS[0]}_s{seed}"]["rows"], native[f"{name}_s{seed}"]["rows"],
                                      strict=True)]
            lines += [f"按同种子同轨迹配对，{NAMES[name]} 的 p50 / DevGrow 的 p50 中位数为 "
                      f"{np.median(ratios):.2f} 倍，范围 {min(ratios):.2f}–{max(ratios):.2f} 倍。", ""]
    lines += [f"![闭环结果、原生计时、路由和适应]({artifact(f'{label}_results.png').name})", "",
              "## 原始数据与复现", "",
              "- 入口与物理检查使用 selfgen_vehicle_v5_diagnose.py 和 test_selfgen_vehicle_v5.py。",
              "- 训练与正式评估运行 selfgen_vehicle_v5_study.py all --label final --updates 144 --batch 16。",
              "- 结构、适应和原生核验依次运行 selfgen_vehicle_v5_audit.py、selfgen_vehicle_v5_adapt.py、"
              "selfgen_vehicle_v5_native.py，均传入 --label final。"]
    for suffix, title in (("gate", "Seed 0 双批门禁"), ("summary", "配对与适应前沿"), ("audit", "结构审计"),
                          ("adapt", "持续适应"), ("native", "原生时延和误差"), ("manifest", "环境与源码摘要")):
        path = artifact(f"{label}_{suffix}.json")
        if path.exists() and (suffix != "native" or native):
            lines.append(f"- {link(path, title)}")
    lines += [f"- {link(path, name)}" for file, name in (
        ("tests_final.log", "10 项单测日志"), ("formal.log", "正式日志"),
        (f"{label}_adapt_resume.log", "适应断点恢复日志"),
        (f"{label}_native_idle.log", "训练结束后的原生复测日志"),
        (f"{label}_native_concurrent.json", "与 GPU 审计并行的首轮原生记录"))
              if (path := artifact(file)).exists()]
    if formal_n < 12 or len(audit) < 3 or len(adapt) < 18 or len(native) < 12:
        lines += ["", "尚未归档完整结果的阶段按首页计数标记。", ""]
    (RUN / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="final")
    render(p.parse_args().label)
