"""Render the SelfGen tracked-vehicle study's recorded JSON artifacts as Markdown and PNGs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, pstdev, stdev


MODELS = {
    "selfgen_freetopo": "SelfGen-FreeTopo",
    "static_freetopo": "Static-FreeTopo",
    "mamba_stable": "Mamba Stable",
    "causal_transformer": "Causal Transformer",
}
NATIVE = {"freetopo": "SelfGen-FreeTopo", "static_freetopo": "Static-FreeTopo",
          "static": "Static-FreeTopo", "mamba": "Mamba Stable", "transformer": "Causal Transformer",
          "gru": "DenseGRU（初始化）"}
METRICS = {
    "arrival": "到达",
    "normal_arrival": "正常电量到达",
    "occlusion_arrival": "遮挡回合到达",
    "during_occlusion_arrival": "遮挡窗内到达",
    "fault_arrival": "故障后到达",
    "fault_episode_arrival": "故障回合到达",
    "low_docked": "低电接触站",
    "low_charge": "低电充满",
    "charged_departure": "充后离站",
    "departure_steps": "离站中位步",
    "charged_resume": "充电子集到达",
    "low_resume": "低电续航到达",
    "no_collision": "无碰撞",
    "safe_arrival": "无碰撞且到达",
}
SKILLS = ("no_collision", "during_occlusion_arrival", "low_charge", "fault_arrival")
TASKS = ("seen_256", "unseen_256", "seen_384", "unseen_384")
SEEDS = (0, 1, 2)
MISSING = "—"


def read(path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8-sig"))
    return {}


def value(data, *path):
    for key in path:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def fmt(n, digits=2):
    return MISSING if n is None else f"{n:.{digits}f}"


def rate(stat, *, counts=False):
    if not stat:
        return MISSING
    amount = stat.get("rate")
    if amount is None:
        return f"{MISSING}（0 样本）" if stat.get("n") == 0 else MISSING
    formatted = f"{100 * amount:.1f}%"
    return f"{formatted}（{stat['count']}/{stat['n']}）" if counts else formatted


def pair(stat):
    if not stat or stat.get("delta") is None:
        return MISSING
    return f"{100 * stat['delta']:+.1f} pp（+{stat['gain']}/−{stat['loss']}，n={stat['n']}）"


def aggregate(values, factor=1, suffix=""):
    values = [item * factor for item in values if item is not None]
    if not values:
        return MISSING
    center = f"{mean(values):.1f}{suffix}"
    spread = f" ± {stdev(values):.1f}{suffix}" if len(values) > 1 else ""
    return f"{center}{spread}（n={len(values)}）"


def table(lines, headers, rows):
    lines.extend(["", "| " + " | ".join(map(str, headers)) + " |",
                  "| " + " | ".join("---" for _ in headers) + " |"])
    for row in rows:
        lines.append("| " + " | ".join(str(item).replace("|", "\\|") for item in row) + " |")
    lines.append("")


def load(root):
    train = {}
    audits = {}
    native = {}
    for seed in SEEDS:
        native[seed] = read(root / f"selfgen_vehicle_native_s{seed}_formal.json")
        for model in MODELS:
            prefix = f"selfgen_vehicle_{model}_s{seed}"
            train[model, seed] = read(root / f"{prefix}_formal.json")
            audits[model, seed] = read(root / f"{prefix}_formal_audit.json")
    return train, audits, native


def complete_train(item):
    curve = item.get("curve", [])
    return bool(curve and curve[-1]["update"] == value(item, "config", "updates"))


def highlights(lines, audits, native):
    rows = []
    for model, label in MODELS.items():
        summaries = []
        for task, metric in (
            ("unseen_256", "safe_arrival"), ("unseen_256", "arrival"),
            ("unseen_384", "safe_arrival"), ("unseen_256", "no_collision"),
        ):
            rates = [value(audits[model, seed], "tasks", task, "metrics", metric, "rate") for seed in SEEDS]
            summaries.append(aggregate(rates, 100, "%"))
        rows.append((label, *summaries))
    if any(any(item != MISSING for item in row[1:]) for row in rows):
        lines.extend(["## 核心结果", "", "闭环表现以未见布局安全到达率为主，同时列出到达和无碰撞，防止把停在原地的策略视为任务成功。"])
        table(lines, ("模型", "256 步安全到达", "256 步到达", "384 步安全到达", "256 步无碰撞"), rows)
    comparisons = []
    for bundle in native.values():
        models = bundle.get("models", {})
        ref = {row["steps"]: row for row in value(models, "freetopo", "results") or []}
        for other in ("mamba", "transformer", "gru"):
            for row in value(models, other, "results") or []:
                baseline = ref.get(row["steps"])
                if baseline:
                    comparisons.append((baseline["mac_max_per_step"] <= row["mac_max_per_step"],
                                        baseline["p50_step_us"] <= row["p50_step_us"],
                                        baseline["p95_step_us"] <= row["p95_step_us"],
                                        baseline["p99_step_us"] <= row["p99_step_us"]))
    if comparisons:
        sample_count = len(comparisons)
        mac, p50, p95, p99 = [sum(column) for column in zip(*comparisons)]
        lines.append(
            f"- 在可读的 {sample_count} 个原生配对中，SelfGen 不高于对照的次数分别为最大活跃 MAC "
            f"{mac}/{sample_count}、p50 {p50}/{sample_count}、p95 {p95}/{sample_count}、p99 {p99}/{sample_count}。"
        )
    paired = []
    for seed in SEEDS:
        model = value(audits["selfgen_freetopo", seed], "tasks", "unseen_256", "metrics", "safe_arrival", "rate")
        fixed = value(audits["static_freetopo", seed], "tasks", "unseen_256", "metrics", "safe_arrival", "rate")
        if model is not None and fixed is not None:
            paired.append(model - fixed)
    if paired:
        wins = sum(delta > 0 for delta in paired)
        lines.append(f"- 未见 256 步安全到达的 SelfGen 减 Static 为 {aggregate(paired, 100, ' pp')}，"
                     f"其中 {wins}/{len(paired)} 个种子提高。这个同结构消融用于估计全局重连的增量。")
    summaries = [
        value(audits["selfgen_freetopo", seed], "structure", "dissociations")
        for seed in SEEDS if audits["selfgen_freetopo", seed].get("structure")
    ]
    if summaries:
        pairs = [item for cases in summaries for item in (cases or [])]
        repeated = sum(bool(item.get("crossed_effects_replicated")) for item in pairs)
        confirmed = sum(bool(item.get("confirmed")) for item in pairs)
        lines.append(f"- SelfGen 在 {len(summaries)} 个种子中选出 {len(pairs)} 对损毁候选。"
                     f"独立批次复现 {repeated} 对交叉效应，{confirmed} 对通过校正后的统计判据。")
    lines.append("")


def data_section(root, lines):
    lines.extend([
        "## 试验设置与数据证据", "",
        "四组每步接收同序的 42 维原始观测。相机提供 6 个空间 RGBD 样本共 24 维，激光提供 8 个原始距离，本体和电源提供 10 个读数。合成色标和短时任务指令由相机渲染。原始观测中没有环境坐标、目标 ID 或故障标签。模型直接输出左右履带指令。训练用 160 步，配对闭环评估用 256 步及同回合延长到 384 步。所有回合包含 60–110 步全相机归零，故障后到达要求首次任务达成在故障触发之后。",
        "",
        "仿真用 30 kg 车体、0.15 s 控制步长、15 km/h 单条履带速度上限、0.45 m 差速轮距和约 0.80–0.88 m 行间净宽。左右履带各有惯性与加速度限幅，入行附着变化，配对随机故障在第 47–58 步把左侧有效牵引系数从 1 降到 0.67。训练和留出分区按障碍出现顺序与纵向布置组合区分，真实充电站在左、右随机出现。任务提示在初段发出，低电组初始 SOC 已偏低，随后驶向行前补给位、停车充满、离站并继续原任务。充电速率按回合尺度加速，碰撞采用车体几何接触判据。15 km/h、30 kg 和名义行距来源为整车文件，其余动态参数属于本实验的设计值。 [整车 README](../../../../README.md) · [研究 SPEC](../../SPEC.md) · [机械参数基线](../../../../机械/参数基线.json)", "",
        "充电接触要求进入 0.24 m 范围并降到平移速度 0.19 m/s、偏航角速度 0.70 rad/s 以下。SOC 达到 0.79 后计充满，离充电位超过 0.55 m 后计离站。到达目标要求在 0.43 m 内且速度低于 0.42 m/s，低电组还须已完成充电和离站。无碰撞判据覆盖整个评估窗口，包括到达以后的时段。", "",
        "试跑出现梯度发散和闭环安全率偏低。正式四组从同一轮初始化规则出发，各种子共享 8,192 条教师／扰动轨迹与 4,096 条纠偏轨迹。纠偏轨迹由训练布局上的种子 0 稠密试跑模型与特权教师混合采样，再由同一个教师对访问状态提供标签。正式每批 24 条来自原始库、24 条来自纠偏库，各组共 600 次完整 160 步反传。动作损失同时约束单履带指令与差速，辅助损失预测下一帧原始观测。",
        "",
        "SelfGen 与 Static 都采用 M=32、H=96、K=5、8×8 对角快权重块和秩 8 有符号白质分量。E 是有轻量熵惩罚的连续传感器组门，A 有离散边支持和 QK 动态门，R 只在唤醒柱上分配动作与预测读出权重。共同的训练稳定化包括 RMS 代理反传 epsilon 0.36、代理梯度增益 0.5、路由直通增益 0.25、状态携带梯度每柱 L2 上限 0.05、预测反馈的梯度增益 0.1。前向精确保留硬 Top-K 与门控残差。只在 SelfGen 启用全局重连，每 8 次更新从隐藏边和白质边各淘汰约 4% 的弱边，并按休眠梯度生长、重置权重与 Adam 状态。两组保持 73,728 条隐藏边和 160 条白质边。训练 GPU 使用稠密掩码保留休眠边梯度，原生步骤只执行被选中的稀疏更新。正式表读取 formal 后缀。",
        "",
        "Mamba Stable 使用两层、模型宽度 144、内部宽度 288、状态阶数 16、ZOH 与预测反馈梯度增益 0.1。Transformer 使用三层、模型宽度 96、四头、128 帧因果上下文。DenseGRU 宽度 304，参与原生预算对比。", "",
    ])
    rows = []
    for seed in SEEDS:
        for kind, label, section in (
            ("data", "教师与扰动", "teacher"), ("recovery", "试跑恢复轨迹", "mixed_rollout"),
        ):
            path = root / f"selfgen_vehicle_{kind}_s{seed}.json"
            data = read(path)
            if data:
                metrics = data.get(section, {})
                rows.append((seed, label, data.get("episodes", MISSING), data.get("steps", MISSING),
                             rate(metrics.get("arrival")), rate(metrics.get("no_collision")),
                             f"[{data.get('sha256', MISSING)[:12]}]({path.name})"))
    table(lines, ("种子", "训练库", "回合", "步", "采集轨迹到达", "采集轨迹无碰撞", "SHA-256 前缀"), rows)
    oracle = []
    for seed in SEEDS:
        path = root / f"selfgen_vehicle_oracle_s{seed}.json"
        for scenario, metrics in read(path).items():
            oracle.append((f"[{seed if seed is not None else '独立预检'}]({path.name})", scenario,
                           *[rate(metrics.get(key), counts=True) for key in (
                               "arrival", "during_occlusion_arrival", "fault_arrival",
                               "low_charge", "low_resume", "no_collision")]))
    if oracle:
        lines.append("特权教师可行性检查")
        table(lines, ("记录", "工况", "到达", "遮挡窗内", "故障后", "低电充满", "低电续航", "无碰撞"), oracle)


def training_section(root, lines, train):
    lines.extend(["## 训练记录", "", "损失来自同一采样协议。各架构在同一种子上的顺序和语料哈希用于核对配对。"])
    rows = []
    for (model, seed), item in train.items():
        config, curve = item.get("config", {}), item.get("curve", [])
        last = curve[-1] if curve else {}
        rows.append((MODELS[model], seed,
                     f"{last.get('update', MISSING)}/{config.get('updates', MISSING)}",
                     config.get("batch", MISSING), config.get("chunk", MISSING),
                     config.get("parameters", MISSING), fmt(last.get("imitation"), 5),
                     fmt(last.get("world"), 5), fmt(last.get("seconds"), 1),
                     {True: "启用", False: "未启用"}.get(config.get("graph_active"), MISSING),
                     config.get("sample_sha256", MISSING)[:10]))
    table(lines, ("模型", "种子", "已记录更新", "批量", "反传块长", "总参数", "模仿损失",
                  "预测损失", "秒", "CUDA Graph", "采样顺序哈希"), rows)
    for seed in SEEDS:
        configs = [train[model, seed].get("config", {}) for model in MODELS]
        keys = ("sample_sha256", "corpus_sha256", "recovery_sha256", "batch", "updates", "chunk")
        if all(configs):
            mismatch = [key for key in keys if len({config.get(key) for config in configs}) != 1]
            note = "一致" if not mismatch else "不一致字段为 " + "、".join(mismatch)
            lines.append(f"- 种子 {seed} 的四组训练配对字段{note}。")
    profiles = []
    for model, label in MODELS.items():
        path = root / f"selfgen_vehicle_{model}_s0_formal_profile.json"
        profile = read(path)
        if profile:
            profiles.append((label, profile["batch"], profile["chunk"],
                             fmt(value(profile, "eager", "median_ms"), 1),
                             fmt(value(profile, "graph", "median_ms"), 1),
                             fmt(profile.get("speedup"), 2),
                             fmt(value(profile, "graph", "setup_seconds"), 2),
                             f"[原始样本]({path.name})"))
    if profiles:
        lines.extend(["", "CUDA Graph 吞吐剖析固定模型和训练批次，比较前向、反向和静态输入缓冲拷贝，优化器和采样在计时之外。"])
        table(lines, ("模型", "B", "T", "Eager ms", "Graph ms", "倍率", "图构建 s", "记录"), profiles)
    tests = root / "selfgen_vehicle_tests.log"
    if tests.is_file():
        log = tests.read_text(encoding="utf-8", errors="replace")
        status = "通过" if log.rstrip().endswith("OK") else "结果待核"
        lines.extend(["", f"单元测试{status}，涵盖动力学和反事实契约、预算守恒、权重与 Adam 状态重置、"
                      f"稀疏等价和 CUDA Graph 重放。 [测试日志]({tests.name})"])


def interpretation(root, lines, audits):
    if not all(value(audits[model, seed], "tasks", "unseen_256") for model in MODELS for seed in SEEDS):
        return

    def seed_rates(model, metric, horizon=256):
        return [value(audits[model, seed], "tasks", f"unseen_{horizon}", "metrics", metric, "rate")
                for seed in SEEDS]

    lines.extend(["## 结果判读", ""])
    oracle = [value(read(root / f"selfgen_vehicle_oracle_s{seed}.json"), "unseen_256", "safe_arrival", "rate")
              for seed in SEEDS]
    if all(amount is not None for amount in oracle):
        best = max(MODELS, key=lambda model: mean(seed_rates(model, "safe_arrival")))
        lines.append(f"- 同一未见场景的特权教师安全到达为 {mean(oracle) * 100:.1f}%，闭环策略最高组 "
                     f"{MODELS[best]} 为 {mean(seed_rates(best, 'safe_arrival')) * 100:.1f}%。"
                     "这个差距限制了功能因果和在线保留结论的强度，尤其是原始安全到达为零或接近零的种子。")
    d = "selfgen_freetopo"
    safe_counts = [value(audits[d, seed], "tasks", "unseen_256", "metrics", "safe_arrival") for seed in SEEDS]
    if all(safe_counts):
        successes = sum(case["count"] for case in safe_counts)
        episodes = sum(case["n"] for case in safe_counts)
        statement = f"- SelfGen 在未见 256 步的安全到达为 {successes}/{episodes}。"
        fixed_rates = seed_rates("static_freetopo", "safe_arrival")
        if all(amount is not None and amount > case["rate"] for amount, case in zip(fixed_rates, safe_counts)):
            statement += "固定稀疏度组在三个种子上的安全到达率均更高，本次重连没有提高这一主指标。"
        lines.append(statement)
    if all(amount is not None for amount in seed_rates(d, "low_docked")):
        dock, charged, returned = (mean(seed_rates(d, metric)) for metric in ("low_docked", "low_charge", "low_resume"))
        lines.append(f"- SelfGen 在未见低电回合的接触、充满、续航到达依次为 "
                     f"{dock * 100:.1f}%、{charged * 100:.1f}%、{returned * 100:.1f}%。"
                     "接触与充满的差距定位到停靠和持续充电阶段，充电后的差距还包括离站和返回原任务。"
                     "几何无碰撞覆盖整个回合，因此延长回合也检验到达后的控制维持。")
    if all(audits[d, seed].get("structure") for seed in SEEDS):
        tests = [audits[d, seed]["structure"] for seed in SEEDS]
        fixed_tests = [value(audits["static_freetopo", seed], "structure", "shuffled_joint") or [] for seed in SEEDS]
        for model, per_seed in ((d, [item.get("shuffled_joint", []) for item in tests]),
                                ("static_freetopo", fixed_tests)):
            if all(per_seed):
                paired = [mean(value(item, "paired", "arrival", "delta") for item in samples)
                          for samples in per_seed]
                lines.append(f"- {MODELS[model]} 同时随机重接隐藏和白质时，到达率配对变化为 "
                             f"{aggregate(paired, 100, ' pp')}。")
        lines.append("  这一干预测量策略对原接线的依赖。功能专精还需在独立回合复现交叉损毁效应。")
    if all(value(audits[d, seed], "online", "fault") and value(audits[d, seed], "online", "rule") for seed in SEEDS):
        outcomes = []
        for shift, label in (("fault", "强单侧故障"), ("rule", "规则切换")):
            differences = [value(audits[d, seed], "online", shift, "new_delta", "safe_arrival", "delta")
                           for seed in SEEDS]
            outcomes.append(f"{label} {aggregate(differences, 100, ' pp')}")
        lines.append("- SelfGen 短程适应后的新工况安全到达变化为 " + "，".join(outcomes) +
                     "。旧技能的保留率需结合适应前成功分母与绝对百分点变化一起判断。")
        fault_retained = [value(audits[d, seed], "online", "fault", "retention", skill)
                          for seed in SEEDS for skill in ("no_collision", "low_charge")]
        if all(item and item["n"] for item in fault_retained):
            first, second = [sum(fault_retained[index]["count"] for index in range(offset, 6, 2)) for offset in (0, 1)]
            n_first, n_second = [sum(fault_retained[index]["n"] for index in range(offset, 6, 2)) for offset in (0, 1)]
            lines.append(f"- 强故障适应后，SelfGen 旧无碰撞与旧充电成功的保留分别为 {first}/{n_first} 和 "
                         f"{second}/{n_second}。本协议下抗遗忘优势未建立。")
    lines.append("")


def task_section(lines, audits):
    lines.extend([
        "", "## 已见、未见与 384 步外推", "",
        "括号记录逐种子的成功数及其适用分母。离站步采用从首次充满到驶离充电区的步数中位数；均值与样本标准差跨种子计算，每个种子等权。无分母记为 —。",
    ])
    for task in TASKS:
        lines.extend(["", f"### {task}"])
        rows = []
        for model, label in MODELS.items():
            records = [
                value(audits[model, seed], "tasks", task, "metrics") or {} for seed in SEEDS
            ]
            for seed, metrics in zip(SEEDS, records):
                rows.append((label, seed, *[
                    fmt(value(metrics, key, "median"), 1) if key == "departure_steps"
                    else rate(metrics.get(key), counts=True) for key in METRICS
                ]))
            rows.append((label, "均值 ± SD", *[
                aggregate([value(record, key, "median" if key == "departure_steps" else "rate")
                           for record in records], 1 if key == "departure_steps" else 100,
                          "" if key == "departure_steps" else "%")
                for key in METRICS
            ]))
        table(lines, ("模型", "种子", *METRICS.values()), rows)

    lines.extend([
        "### 未见 256 步配对差", "",
        "以下为 SelfGen 减对照的配对百分点差。按相同回合位置匹配，充后条件要求两个策略均充满。正值表示 SelfGen 的成功数更多。",
    ])
    rows = []
    for model, label in MODELS.items():
        if model == "selfgen_freetopo":
            continue
        for seed in SEEDS:
            a = value(audits["selfgen_freetopo", seed], "tasks", "unseen_256", "events") or {}
            b = value(audits[model, seed], "tasks", "unseen_256", "events") or {}
            if a and b:
                rows.append((label, seed, *[event_pair(a, b, event, group) for event, group in (
                    ("reached", None), ("safe_reached", None), ("safe", None),
                    ("reached_during_occlusion", "occluded"), ("charged", "low"),
                    ("departed", "low_charged"),
                )]))
    if rows:
        table(lines, ("对照", "种子", "到达", "安全到达", "无碰撞", "遮挡中", "充满", "充后离站"), rows)
    else:
        lines.append("暂无配对事件。")
    rows = []
    for (model, seed), audit in audits.items():
        for split, delta in audit.get("extension_256_to_384", {}).items():
            rows.append((MODELS[model], seed, split, *[
                pair(delta.get(key)) for key in ("arrival", "safe_arrival", "no_collision")
            ]))
    if rows:
        lines.extend(["", "### 同回合增加 128 步", "", "差值为 384 步减 256 步，反映同一起始场景的迟到与到达后安全维持。"])
        table(lines, ("模型", "种子", "分区", "到达差", "安全到达差", "无碰撞差"), rows)


def event_pair(a, b, event, group):
    left, right = a.get(event, ""), b.get(event, "")
    if not left or len(left) != len(right):
        return MISSING
    if group:
        ga, gb = a.get(group, ""), b.get(group, "")
        if len(ga) != len(left) or len(gb) != len(right):
            return MISSING
        selected = [(x, y) for x, y, g, h in zip(left, right, ga, gb) if g == h == "1"]
    else:
        selected = list(zip(left, right))
    gain = sum(x > y for x, y in selected)
    loss = sum(x < y for x, y in selected)
    return pair({"gain": gain, "loss": loss, "n": len(selected),
                 "delta": (gain - loss) / len(selected) if selected else None})


def intervention_section(lines, audits):
    lines.extend([
        "## 反事实与干扰物审计", "",
        "色标对调和充电站／干扰物外观对调会扰动有效信息，保留物理任务。另列实体位置对调，其物理充电位置随之改变。表内差值是干预后减原始工况；下降、近零和样本不足分别保留，避免把低基线的近零变化当作不变性证据。",
    ])
    rows = []
    for (model, seed), audit in audits.items():
        for task in TASKS[:2]:
            interventions = value(audit, "tasks", task, "interventions") or {}
            for kind, data in interventions.items():
                paired = data.get("paired", {})
                rows.append((MODELS[model], seed, task, kind, *[
                    pair(paired.get(key)) for key in
                    ("arrival", "safe_arrival", "during_occlusion_arrival", "low_charge", "low_resume", "no_collision")
                ]))
    if rows:
        table(lines, ("模型", "种子", "工况", "干预", "到达差", "安全到达差", "遮挡窗内差",
                      "充满差", "续航差", "无碰撞差"), rows)
    else:
        lines.append("暂无正式反事实结果。")


def degree(values):
    if not values:
        return MISSING
    return f"{min(values)}–{max(values)}，SD {pstdev(values):.2f}"


def clustering(mask):
    if not mask:
        return None
    nodes = len(mask)
    neighbors = [{j for j in range(nodes) if j != i and (mask[i][j] or mask[j][i])}
                 for i in range(nodes)]
    ratios = []
    for adjacent in neighbors:
        n = len(adjacent)
        links = sum(len(neighbors[j] & adjacent) for j in adjacent)
        ratios.append(links / (n * (n - 1)) if n > 1 else 0.0)
    return mean(ratios)


def structure_section(lines, train, audits):
    lines.extend([
        "## 结构变化与因果验证", "",
        "隐藏边按微柱累计，白质图按接收边和发出边计算度数，聚类系数使用去自环的无向投影。活跃度和模态亲和来自未见 256 步实际唤醒时的路由统计。有效读出柱数等于平均门权质量平方和的倒数。逐柱损毁移除该柱状态传递、原启用槽和读出，并阻断其白质输出。随机重接在每行保留入度与训练权重多重集，白质 QK 仍按新的端点计算。",
    ])
    topology = []
    routing = []
    shuffled = []
    shuffled_seed_means = defaultdict(list)
    lesions = []
    candidates = []
    for (model, seed), record in train.items():
        if not record:
            continue
        audit = audits[model, seed]
        for label, kind in (("初始", "initial_structure"), ("已记录最终", "final_structure")):
            state = value(record, "config", kind)
            if not state:
                continue
            topology.append((MODELS[model], seed, label, state["hidden_budget"],
                             degree(state.get("hidden_module_degree")), state["adjacency_budget"],
                             degree(state.get("adjacency_row_degree")), degree(state.get("adjacency_column_degree")),
                             f"{state.get('adjacency_positive', MISSING)}/{state.get('adjacency_negative', MISSING)}",
                             fmt(clustering(state.get("adjacency_mask")), 3)))
        activity = value(audit, "tasks", "unseen_256", "route") or {}
        route = activity.get("route", [])
        groups = [row for row in activity.get("group_route", []) if row]
        readout = activity.get("readout", [])
        if route:
            group_str = " / ".join(f"{mean(col):.3f}±{pstdev(col):.3f}" for col in zip(*groups))
            pools = readout[:2]
            supports = [1 / sum(weight**2 for weight in pool) for pool in pools if any(pool)]
            read_str = " / ".join(f"{amount:.1f}" for amount in supports) or MISSING
            routing.append((MODELS[model], seed, fmt(min(route), 3), fmt(max(route), 3),
                            sum(x > 0 for x in route), group_str or MISSING, read_str))
        structure = audit.get("structure", {})
        for key, label in (("shuffled", "白质"), ("shuffled_hidden", "隐藏"), ("shuffled_joint", "两者")):
            tests = structure.get(key, [])
            for index, sample in enumerate(tests, start=1):
                paired = sample.get("paired", {})
                shuffled.append((MODELS[model], seed, label, index, *[
                    pair(paired.get(metric)) for metric in (*SKILLS, "safe_arrival")
                ]))
            if tests:
                seed_result = []
                for metric in (*SKILLS, "safe_arrival"):
                    differences = [value(sample, "paired", metric, "delta") for sample in tests]
                    differences = [difference for difference in differences if difference is not None]
                    seed_result.append(mean(differences) if differences else None)
                shuffled_seed_means[model, label].append(seed_result)
        for lesion in structure.get("lesions", []):
            paired = lesion.get("paired", {})
            lesions.append((MODELS[model], seed, lesion["module"], *[pair(paired.get(key)) for key in SKILLS]))
        for result in structure.get("dissociations", []):
            f, s = result["skills"]
            first, second = result["modules"]
            aa = result.get("confirm_a_vs_intact", {})
            bb = result.get("confirm_b_vs_intact", {})
            contrast = result.get("confirm_a_vs_b", {})
            confirmed = ("确认" if result.get("confirmed") else
                         "复现效应" if result.get("crossed_effects_replicated") else "未达到")
            candidates.append((MODELS[model], seed, f"{METRICS[f]} / {METRICS[s]}", f"{first} / {second}",
                               fmt(100 * result["discovery_min_crossover"], 1),
                               pair(aa.get(f)), pair(aa.get(s)), pair(bb.get(f)), pair(bb.get(s)),
                               pair(contrast.get(f)), pair(contrast.get(s)), confirmed))
    if topology:
        table(lines, ("模型", "种子", "快照", "隐藏边预算", "隐藏边数/柱", "白质边预算",
                      "白质入度", "白质出度", "正/负边数", "聚类"), topology)
    if routing:
        table(lines, ("模型", "种子", "最低唤醒率", "最高唤醒率", "唤醒过的柱数",
                      "相机 / 激光 / 本体亲和跨柱均值±SD", "预测 / 动作有效读出柱数"), routing)
    if shuffled:
        lines.append("保度布线打乱的配对结果")
        table(lines, ("模型", "打乱范围", *[METRICS[k] for k in (*SKILLS, "safe_arrival")]), [
            (MODELS[model], label, *[aggregate(column, 100, " pp") for column in zip(*samples)])
            for (model, label), samples in shuffled_seed_means.items()
        ])
        lines.append("上表先对种子内置换取均值，再按种子等权汇总。")
        table(lines, ("模型", "种子", "打乱范围", "重复", *[METRICS[k] for k in (*SKILLS, "safe_arrival")]), shuffled)
    if lesions:
        lines.extend(["<details>", "<summary>逐微柱损毁配对结果</summary>"])
        table(lines, ("模型", "种子", "损毁微柱", *[METRICS[k] for k in SKILLS]), lesions)
        lines.extend(["</details>", ""])
        if not candidates:
            lines.append("发现批次没有同时达到两项技能损失和交叉差阈值的候选对。")
    else:
        lines.append("暂无正式损毁和保度布线记录。")
    if candidates:
        lines.append("发现样本按最小交叉差筛选候选对。独立确认批次同时检查两个目标技能相对完整策略的下降和两个配对交叉方向。复现效应要求四项均达到 2.5 pp，统计确认还要求各项满足种子内 Bonferroni 校正后的精确配对检验。")
        table(lines, ("模型", "种子", "技能甲 / 乙", "柱甲 / 乙", "发现分数 pp",
                      "损毁甲·技能甲", "损毁甲·技能乙", "损毁乙·技能甲", "损毁乙·技能乙",
                      "乙损毁−甲损毁·技能甲", "乙损毁−甲损毁·技能乙", "确认"), candidates)


def online_section(lines, audits):
    lines.extend([
        "", "## 故障与规则切换的短程在线适应", "",
        "在线适应逐批使用当前策略和教师在切换后的仿真中采集纠偏样本。每种切换连续采集 8 批、每批 24 回合，损失只覆盖切换后的时刻，两种稀疏模型都固定掩码。强故障将左履带牵引系数降到 0.34。规则切换在遮挡结束后以短时相机指令提示。旧与新工况分别在成对留出回合上测适应前后，旧回合没有用于更新。恢复比例等于新工况安全到达的适应增量除以适应前与特权教师的差距。旧技能保留率以适应前成功的回合为分母。旧工况充电率的配对变化同时包含保留与新增成功。",
    ])
    rows = []
    shift_summary = defaultdict(list)
    for (model, seed), audit in audits.items():
        for shift, record in audit.get("online", {}).items():
            retention = record.get("retention", {})
            recovery = record.get("safe_arrival_recovery")
            shift_summary[model, shift].append((recovery, value(retention, "no_collision", "rate"),
                                                value(retention, "low_charge", "rate"),
                                                value(record, "new_delta", "safe_arrival", "delta")))
            rows.append((MODELS[model], seed, shift,
                         rate(value(record, "new_before", "safe_arrival"), counts=True),
                         rate(value(record, "new_after", "safe_arrival"), counts=True),
                         rate(value(record, "new_oracle", "safe_arrival"), counts=True),
                         MISSING if recovery is None else f"{100 * recovery:+.1f}%",
                         pair(value(record, "old_delta", "no_collision")),
                         pair(value(record, "old_delta", "low_charge")),
                         *[rate(retention.get(key), counts=True) for key in
                           ("no_collision", "low_charge", "charged_departure", "charged_resume", "safe_arrival")]))
    if rows:
        table(lines, ("模型", "种子", "切换", "新工况前", "新工况后", "教师", "恢复比例", "旧无撞变化",
                      "旧充电变化", "旧无撞保留", "旧充电保留", "旧离站保留", "旧续航保留", "旧安全到达保留"), rows)
        table(lines, ("模型", "切换", "平均恢复比例", "旧无撞保留", "旧充电保留", "新安全到达差 pp"), [
            (MODELS[model], shift, *[aggregate(col, 100, "%" if i < 3 else "")
                                     for i, col in enumerate(zip(*samples))])
            for (model, shift), samples in shift_summary.items()
        ])
    else:
        lines.append("暂无正式在线适应结果。")


def native_section(root, lines, native):
    lines.extend([
        "", "## ARM64 C++ 单步延迟与计算预算", "",
        "B=1 单线程模型步推，连续维护循环状态并使用同一冻结传感器序列，记录全部输出及状态的浮点误差。MAC 计线性投影、稀疏消息、快权重和循环更新中的乘累加，归一化和激活计算包含在耗时中。FP32 对齐阈值取严格小于 1e−4。原生口径用最大活跃 MAC 与 p50、p95、p99 耗时比较各模型上限。WSL2 Cortex-X925 桌面实测，RK3588 性能和车端验收待板端确认。",
    ])
    rows, bounds, structural_bounds, slow_tails = [], [], [], []
    for seed, bundle in native.items():
        if not bundle:
            continue
        target = bundle.get("models", {})
        lines.append(f"- 种子 {seed} 采用 {bundle.get('machine', MISSING)}，编译器 {bundle.get('compiler', MISSING)}，参数 {' '.join(bundle.get('compiler_flags', []))}，CPU 亲和核 {bundle.get('affinity_cpu', MISSING)}。")
        for ident, data in target.items():
            weights = data.get("weights", {})
            weight_text = weights.get("update") or ("初始化" if "initialized_seed" in weights else MISSING)
            for test in data.get("results", []):
                rows.append((seed, NATIVE.get(ident, ident), weight_text, test.get("steps", MISSING),
                             test.get("measured_step_samples", test.get("repeats", MISSING)),
                             data.get("parameters", MISSING),
                             data.get("direct_parameters_on_current_mask", data.get("parameters", MISSING)),
                             data.get("model_state_bytes_b1", MISSING), fmt(test.get("p50_step_us"), 2),
                             fmt(test.get("p95_step_us"), 2), fmt(test.get("p99_step_us"), 2),
                             fmt(test.get("max_step_us"), 2), fmt(test.get("mac_mean_per_step"), 0),
                             test.get("mac_max_per_step", MISSING),
                             f"{test['parity_max_abs']:.3g}" if "parity_max_abs" in test else MISSING))
        ref = {test["steps"]: test for test in target.get("freetopo", {}).get("results", [])}
        sparse = target.get("freetopo", {})
        if "structural_mac_exact_mask_max" in sparse:
            structural_bounds.append((seed, sparse["structural_mac_enumerated_sets"],
                                      sparse["structural_mac_exact_mask_max"], sparse["structural_mac_upper_bound"],
                                      f"[原始 JSON](selfgen_vehicle_native_s{seed}_formal.json)"))
        for ident in ("mamba", "transformer", "gru"):
            for test in target.get(ident, {}).get("results", []):
                trial = ref.get(test["steps"])
                if trial:
                    columns = ["mac_max_per_step", "p50_step_us", "p95_step_us", "p99_step_us"]
                    bounds.append((seed, test["steps"], NATIVE[ident], *[
                        f"{trial[key] / test[key]:.3f}×" if key in trial and test.get(key) else MISSING
                        for key in columns
                    ]))
                    if trial["p99_step_us"] > test["p99_step_us"]:
                        slow_tails.append((seed, test["steps"], NATIVE[ident], fmt(trial["p99_step_us"], 1),
                                           fmt(test["p99_step_us"], 1)))
    if rows:
        table(lines, ("种子", "模型", "权重更新", "步", "延迟样本数", "存储参数", "扣除掩码后的参数", "状态字节",
                      "p50 μs", "p95 μs", "p99 μs", "max μs", "平均 MAC", "最大 MAC", "最大绝对误差"), rows)
    else:
        lines.append("暂无正式权重原生记录。初始化试跑保留在独立 JSON 中。")
    if bounds:
        lines.append("SelfGen 与各对照的比值，1.000× 表示同一上限。")
        table(lines, ("种子", "步", "对照", "最大 MAC 比", "p50 比", "p95 比", "p99 比"), bounds)
    if slow_tails:
        lines.append("以下配对的 SelfGen 实测 p99 超出对照。桌面观测分位只有测量边界内的意义，车端尾延迟和最坏情况待验证。")
        table(lines, ("种子", "步", "对照", "SelfGen p99 μs", "对照 p99 μs"), slow_tails)
    if all((root / f"selfgen_vehicle_native_s{seed}_quiescent.json").is_file() for seed in SEEDS):
        links = " · ".join(f"[种子 {seed}](selfgen_vehicle_native_s{seed}_concurrent_cuda.json)" for seed in SEEDS)
        lines.append("正式时延表取训练、审计和 CUDA 剖析结束后的复测，每次预热 15 回合，采样 61 回合。"
                     "并行 CUDA 作业期间的首轮测量另行保留，可检查主机负载下的尾延迟波动。 " + links)
    if structural_bounds:
        lines.append("每个终态掩码穷举所有 Top-5 柱集合，计入活跃白质边的去重源投影。闭式上界以选中柱预算和保守的独立最大度数计算。")
        table(lines, ("种子", "枚举集合", "结构最大 MAC", "闭式上界", "记录"), structural_bounds)
        lines.append("在同一 MAC 口径下，任意允许重连掩码的架构级保守上限为 133,528。计算取五个唤醒柱各自的隐藏和白质边全满，并允许全部 32 个源柱做键投影。")


def render_plots(root, train, audits, native):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plots = []

    def save(fig, key, caption):
        path = root / f"selfgen_vehicle_{key}.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        plots.append((caption, path.name))

    if any(value(record, "curve") for record in train.values()):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for color, (model, label) in enumerate(MODELS.items()):
            for seed in SEEDS:
                curve = train[model, seed].get("curve", [])
                for ax, metric in zip(axes, ("imitation", "world")):
                    if curve:
                        ax.plot([step["update"] for step in curve], [step[metric] for step in curve],
                                color=f"C{color}", alpha=0.45 + seed * 0.19,
                                label=f"{label} s{seed}")
                    ax.set(xlabel="Updates", ylabel=metric, yscale="log")
        axes[1].legend(fontsize=7, ncol=2)
        save(fig, "formal_training", "正式训练的模仿与观测预测损失")

    if any(value(audit, "tasks", "unseen_256") for audit in audits.values()):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        peaks = []
        legend = ("Arrival", "Safe arrival", "Arrival during blackout", "Low-battery return")
        for ax, task, horizon in zip(axes, ("unseen_256", "unseen_384"), (256, 384)):
            labeled = set()
            for i, model in enumerate(MODELS):
                for j, key in enumerate(("arrival", "safe_arrival", "during_occlusion_arrival", "low_resume")):
                    rates = [value(audits[model, seed], "tasks", task, "metrics", key, "rate") for seed in SEEDS]
                    rates = [entry for entry in rates if entry is not None]
                    if rates:
                        center = mean(rates)
                        spread = stdev(rates) if len(rates) > 1 else 0
                        peaks.append(center + spread)
                        ax.bar(i + 0.19 * j - 0.29, center, width=0.17, yerr=spread,
                               color=f"C{j}", label=legend[j] if key not in labeled else None)
                        labeled.add(key)
            ax.set(title=f"Unseen layouts · {horizon} steps", xticks=range(len(MODELS)),
                   xticklabels=("SelfGen", "Static", "Mamba", "Transformer"))
        axes[0].set(ylabel="Episodes (%)", ylim=(0, min(1.05, max(0.1, 1.15 * max(peaks, default=0)))))
        axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
        if axes[0].get_legend_handles_labels()[0]:
            axes[0].legend(fontsize=8)
        save(fig, "formal_tasks", "未见布局任务率与种子间标准差")

    sparse = [(model, seed, value(record, "config", "initial_structure"),
               value(record, "config", "final_structure")) for (model, seed), record in train.items()]
    sparse = [row for row in sparse if row[2] and row[3]]
    if sparse:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for model, seed, before, after in sparse:
            for ax, key in zip(axes, ("hidden_module_degree", "adjacency_row_degree")):
                row = sorted(after[key], reverse=True)
                ax.plot(range(len(row)), row, alpha=0.7, label=f"{MODELS[model]} s{seed}")
                ax.axhline(mean(before[key]), color="grey", linestyle=":", alpha=0.35)
                ax.set(xlabel="Module rank", ylabel=key)
        axes[0].legend(fontsize=8)
        save(fig, "formal_degrees", "训练前均匀预算与训练后各柱度分布")
        matrices = [(model, seed, after.get("adjacency_signed")) for model, seed, _, after in sparse
                    if after.get("adjacency_signed")]
        if matrices:
            fig, panels = plt.subplots(2, 3, figsize=(11, 7.4), sharex=True, sharey=True)
            cap = max(abs(weight) for _, _, matrix in matrices for row in matrix for weight in row)
            for (model, seed, matrix), ax in zip(matrices, panels.flat):
                heat = ax.imshow(matrix, cmap="RdBu_r", vmin=-cap, vmax=cap)
                ax.set(title=f"{MODELS[model]} s{seed}", xlabel="Source", ylabel="Destination")
            fig.colorbar(heat, ax=list(panels.flat), label="Signed effective adjacency", shrink=0.82)
            save(fig, "formal_adjacency", "训练完成后的有符号白质连接")

    for model in ("selfgen_freetopo", "static_freetopo"):
        series = [(seed, value(audits[model, seed], "structure", "lesions"),
                   value(audits[model, seed], "tasks", "unseen_256", "route")) for seed in SEEDS]
        series = [row for row in series if row[1] or row[2]]
        if not series:
            continue
        fig, axes = plt.subplots(len(series), 3, figsize=(14, 3.7 * len(series)), squeeze=False)
        for panels, (seed, lesions, route) in zip(axes, series):
            route = route or {}
            panels[0].set_title(f"Lesion s{seed}")
            if lesions:
                values = [[value(row, "paired", key, "delta") for row in lesions] for key in SKILLS]
                heat = panels[0].imshow([[float("nan") if v is None else v for v in row] for row in values],
                                        aspect="auto", cmap="RdBu_r", vmin=-0.3, vmax=0.3)
                panels[0].set(yticks=range(len(SKILLS)), yticklabels=("safety", "blackout", "charge", "fault"))
                fig.colorbar(heat, ax=panels[0], label="Paired delta")
            panels[1].set(title=f"Routing and observation affinity s{seed}", ylabel="Probability")
            for i, key in enumerate(("camera", "lidar", "proprio")):
                groups = route.get("group_route", [])
                if groups:
                    panels[1].plot([row[i] if row else float("nan") for row in groups], label=key)
            if route.get("route"):
                panels[1].plot(route["route"], linestyle=":", label="awake")
                panels[1].legend(fontsize=7)
            panels[2].set(title=f"Readout activity s{seed}")
            gate = route.get("readout", [])
            if gate and isinstance(gate[0], list):
                for label, pool in zip(("observation prediction", "action"), gate):
                    panels[2].plot(pool, label=label)
                panels[2].legend(fontsize=7)
            elif gate:
                panels[2].plot(gate)
            for axis in panels:
                axis.set_xlabel("Module")
        save(fig, f"formal_{model}_routing", f"{MODELS[model]} 的逐柱损毁、模态亲和和读出")

    if any(audit.get("online") for audit in audits.values()):
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.9), sharex="col")
        for row, shift in zip(axes, ("fault", "rule")):
            before_after, retention = row
            for model_index, (model, label) in enumerate(MODELS.items()):
                records = [value(audits[model, seed], "online", shift) for seed in SEEDS]
                records = [item for item in records if item]
                if not records:
                    continue
                values = [
                    [value(item, horizon, "safe_arrival", "rate") * 100 for item in records]
                    for horizon in ("new_before", "new_after")
                ]
                before_after.errorbar([0, 1], [mean(series) for series in values],
                                      yerr=[stdev(series) if len(series) > 1 else 0 for series in values],
                                      marker="o", capsize=3, color=f"C{model_index}", label=label)
                for skill_index, skill in enumerate(("no_collision", "low_charge")):
                    values = [value(item, "retention", skill, "rate") for item in records]
                    values = [100 * value for value in values if value is not None]
                    if values:
                        retention.errorbar(skill_index + 0.15 * (model_index - 1.5), mean(values),
                                           yerr=stdev(values) if len(values) > 1 else None,
                                           color=f"C{model_index}", marker="o", capsize=3)
            before_after.set(title=f"{shift}: new regime", ylabel="Safe arrival (%)",
                             xticks=[0, 1], xticklabels=["Before", "After"], xlim=(-0.14, 1.14))
            retention.set(title=f"{shift}: original skills", ylabel="Retained successes (%)",
                          xticks=[0, 1], xticklabels=["No collision", "Charge full"], ylim=(-7, 110))
        if axes[0, 0].get_legend_handles_labels()[0]:
            axes[0, 0].legend(fontsize=8)
        save(fig, "formal_online", "在线适应前后安全到达与旧技能保留")

    if any(native.values()):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        lat = defaultdict(list)
        mac = defaultdict(list)
        for bundle in native.values():
            for model, item in bundle.get("models", {}).items():
                for row in item.get("results", []):
                    if row.get("steps") == 384:
                        lat[model].append([row[f"p{x}_step_us"] for x in (50, 95, 99)])
                        mac[model].append(row["mac_max_per_step"])
        if lat:
            for model, data in lat.items():
                axes[0].plot([50, 95, 99], [mean(column) for column in zip(*data)], marker="o", label=model)
            axes[0].set(xlabel="Step latency percentile", ylabel="Microseconds")
            axes[0].legend(fontsize=8)
            axes[1].bar(list(mac), [max(items) for items in mac.values()])
            axes[1].set(ylabel="Maximum MAC per step")
            axes[1].tick_params(axis="x", labelrotation=22)
            save(fig, "formal_native", "384 步原生延迟分位数与最大活跃 MAC")
        else:
            plt.close(fig)
    return plots


def reproduction(root, lines):
    lines.extend([
        "## 复现与解释范围", "",
        "以下命令从脑区网络研究目录执行。批量训练在 WSL2 Ubuntu-26.04 的 NVIDIA RTX Spark N1X 上运行，GPU 浮点矩阵乘统一使用同一 PyTorch 精度设置。每份训练 JSON 记录语料和批次顺序 SHA-256，检查点包含完整权重及优化器状态。", "",
        "```bash",
        "PY=/opt/agtc-brain-cuda/bin/python",
        "\"$PY\" -m unittest -v test_selfgen_vehicle",
        "for seed in 0 1 2; do",
        "  \"$PY\" selfgen_vehicle_study.py data --seed \"$seed\"",
        "done",
        "for model in mamba_stable causal_transformer; do",
        "  \"$PY\" selfgen_vehicle_study.py train --model \"$model\" --seed 0 --updates 400",
        "done",
        "for seed in 0 1 2; do",
        "  \"$PY\" selfgen_vehicle_study.py collect --seed \"$seed\" --episodes 4096 --data-batch 256",
        "  \"$PY\" selfgen_vehicle_study.py oracle --seed \"$seed\"",
        "  for model in selfgen_freetopo static_freetopo mamba_stable causal_transformer; do",
        "    \"$PY\" selfgen_vehicle_study.py train --model \"$model\" --seed \"$seed\" --recovery --updates 600 --suffix _formal",
        "    \"$PY\" selfgen_vehicle_study.py audit --model \"$model\" --seed \"$seed\" --suffix _formal",
        "  done",
        "  \"$PY\" selfgen_vehicle_native.py --study-seed \"$seed\" --require-update 600 --warmups 15 --repeats 61",
        "done",
        "for model in selfgen_freetopo static_freetopo mamba_stable causal_transformer; do",
        "  \"$PY\" selfgen_vehicle_study.py profile --model \"$model\" --seed 0 --suffix _formal",
        "done",
        "\"$PY\" selfgen_vehicle_report.py",
        "```",
        "",
        "仿真覆盖低速、窄行、多阶段部分可观测任务。训练基于教师模仿和共享纠偏，在线适应也使用仿真教师。站点充电时间、地面接触和障碍物几何均为缩减模型。真实电气、热、制动、坡地、传感器噪声和板端时限需要各自的实测证据。种子数为三，确认样本与训练布局独立，但第四个种子、其他作物行形态和真实录包的外推仍待检验。",
    ])
    rows = []
    for model, label in MODELS.items():
        for seed in SEEDS:
            prefix = f"selfgen_vehicle_{model}_s{seed}_formal"
            filenames = (f"{prefix}.json", f"{prefix}.pt", f"{prefix}_audit.json")
            if any((root / filename).is_file() for filename in filenames):
                rows.append((label, seed, *[
                    f"[{name}]({filename})" if (root / filename).is_file() else MISSING
                    for name, filename in zip(("训练曲线", "权重", "配对事件与干预"), filenames)
                ]))
    if rows:
        table(lines, ("模型", "种子", "训练证据", "检查点", "闭环原始记录"), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parent / "runs" / "selfgen_vehicle_v1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    root = args.run_dir
    output = args.output or root / "README.md"
    train, audits, native = load(root)
    trainings = sum(map(complete_train, train.values()))
    tasks = sum(all(task in audit.get("tasks", {}) for task in TASKS) for audit in audits.values())
    structures = sum(bool(audits[model, seed].get("structure"))
                     for model in tuple(MODELS)[:2] for seed in SEEDS)
    online = sum(all(shift in record.get("online", {}) for shift in ("fault", "rule"))
                 for record in audits.values())
    natives = sum(bool(bundle.get("models")) for bundle in native.values())
    lines = [
        "# SelfGen-FreeTopo 履带车仿真实验", "",
        f"正式训练 {trainings}/12、闭环任务 {tasks}/12、稀疏结构审计 {structures}/6、"
        f"两类在线适应 {online}/12、正式原生基准 {natives}/3。只有可读取且含相应字段的结果进入统计。",
        "",
    ]
    highlights(lines, audits, native)
    interpretation(root, lines, audits)
    data_section(root, lines)
    training_section(root, lines, train)
    task_section(lines, audits)
    intervention_section(lines, audits)
    structure_section(lines, train, audits)
    online_section(lines, audits)
    native_section(root, lines, native)
    plots = [] if args.no_plots else render_plots(root, train, audits, native)
    if plots:
        lines.extend(["", "## 图表", ""])
        for caption, path in plots:
            lines.extend([f"![{caption}]({path})", ""])
    reproduction(root, lines)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
