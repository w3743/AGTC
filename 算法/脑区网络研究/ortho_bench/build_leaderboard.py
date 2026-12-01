"""Build the Chinese scorecard and figure directly from per-seed evidence."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev
import warnings

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, lines, pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
V5_RUN = RUNS / "neurograph_v5"
DELTA, V3, V4 = "DeltaNet (AxiomNet v1)", "AxiomV3-Unified", "NeuroGraph v4"
V5, SILICON, MOTOR = "NeuroGraph v5（已测维）", "硅基税（存档）", "MotorCore（存档）"
NAMES = {"AxiomNet": DELTA, "GRU": "Modern GRU", "NeuroGraphMotorCore": MOTOR,
         "NeuroGraphV4-SelfOrg": V4, "NeuroGraph v5": V5}
VISION = ("CausalTransformer", "MambaSSM", "Modern GRU", DELTA, V3, V5)
MODELS = (V5, V4, SILICON, MOTOR, *VISION[:-1], "OmniTopo")
SHORT = {V5: "五代", V4: "四代", SILICON: "硅基税", MOTOR: "存档运动核心",
         "CausalTransformer": "因果变换器", "MambaSSM": "状态空间", "Modern GRU": "现代门控循环",
         DELTA: "一代增量网络", V3: "三代统一网络", "OmniTopo": "全域拓扑"}
SOURCES = {
    "public": RUNS / "axiomnet_public_suite_v1/benchmark_summary.json",
    "v2": RUNS / "axiomnet_v2/benchmark_summary.json",
    "v3": RUNS / "axiomnet_v3/benchmark_summary.json",
    "lunar": RUNS / "axiomnet_v3/lunar_fair_baselines.json",
    "omni": RUNS / "omnitopo_v1/benchmark_summary.json",
    "v4": RUNS / "neurograph_v4/benchmark_summary.json",
    "edge": RUNS / "neurograph_rk3588_edge/rk3588_audit.json",
    "silicon": RUNS / "neurograph_rk3588_edge/silicon_cost_full_summary.json",
    "control": RUNS / "neurograph_control_online/benchmark_summary.json",
    "closure": RUNS / "neurograph_control_online/rk3588_v4_closure.json",
    "vision": HERE / "vision_cifar10.json",
    "stage": V5_RUN / "v5_stage1_summary.json",
}
SOURCE_LABEL = dict(public="公开任务存档", v2="二代状态跟踪对照", v3="三代统一模型存档",
                    lunar="月面着陆同预算对照", omni="全域拓扑巡游存档", v4="四代统一模型存档",
                    edge="端侧运行时审计", silicon="硅基税配对实验", control="存档运动核心巡游",
                    closure="四代原生回放", vision="视觉流对照", stage="五代第一阶段")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def average(values):
    return mean(values), stdev(values) if len(values) > 1 else None


def seed_rows(rows):
    return [rows[str(i)] for i in range(3)] if isinstance(rows, dict) else sorted(rows, key=lambda r: r["seed"])


def normalize(value, metric):
    return 100 * min(1., max(0., (value - metric["low"]) / (metric["high"] - metric["low"])))


def collect(spec, data):
    dimensions = {d["id"]: d for d in spec["dimensions"]}
    cards = {family: {} for family in MODELS}
    pareto = []

    def put(family, dimension, values, seeds, source, width=None, inner=None, params=None, gate=None):
        family = NAMES.get(family, family)
        if family not in cards or dimension in cards[family]:
            raise ValueError(f"Duplicate or unknown card: {family} {dimension}")
        spec_row = dimensions[dimension]
        if any(len(v) != len(seeds) or not all(math.isfinite(x) for x in v) for v in values.values()):
            raise ValueError(f"Invalid seed evidence: {family} {dimension}")
        budget = spec_row["budget"]
        within = params is not None and abs(params - budget) <= budget * spec_row["budget_tolerance"]
        eligible = seeds == spec["seeds"] and within and all(m["key"] in values for m in spec_row["metrics"])
        score = None
        if gate is False and dimension == "arm":
            score = 0.
        elif eligible and (dimension != "arm" or gate is True):
            reduce_values = max if dimension == "arm" else mean
            score = sum(m["weight"] * normalize(reduce_values(values[m["key"]]), m) for m in spec_row["metrics"])
        cards[family][dimension] = dict(score=score, values={k: average(v) for k, v in values.items()},
                                        seeds=seeds, budget_match=within, source=source,
                                        width=width, inner=inner, parameters=params, gate=gate)

    def task(family, dimension, rows, metric, source, *, lookup=None):
        if not rows:
            return
        tests = [r["test"] for r in rows] if lookup is None else lookup
        values = {m["key"]: [r[m["key"]][metric] for r in tests] for m in dimensions[dimension]["metrics"]}
        first = rows[0]
        fields = ("width", "inner", "parameters")
        if any(any(r.get(k) != first.get(k) for k in fields) for r in rows):
            raise ValueError(f"Geometry differs between seeds: {family} {dimension}")
        put(family, dimension, values, [r["seed"] for r in rows], source,
            first.get("width"), first.get("inner"), first.get("parameters"))

    for family, rows in data["v2"]["cells"]["A4"].items():
        if NAMES.get(family, family) in MODELS:
            task(family, "a4", seed_rows(rows), "accuracy", "v2")
    for dimension in ("mqar", "speech", "ett"):
        benchmark = dimensions[dimension]["task"]
        metric = "mse" if dimension == "ett" else "accuracy"
        for family, rows in data["public"]["cells"][benchmark].items():
            if NAMES.get(family, family) in MODELS:
                task(family, dimension, seed_rows(rows), metric, "public")
        task(V3, dimension, seed_rows(data["v3"]["cells"][benchmark]), metric, "v3")
    task(V3, "a4", seed_rows(data["v3"]["cells"]["A4"]), "accuracy", "v3")

    for family, row in data["lunar"]["models"].items():
        put(family, "lunar", {"nominal": row["regimes"]["nominal"]["seed_means"]},
            data["lunar"]["seeds"], "lunar", row["width"], params=row["parameters"])
    base = data["control"]["control"]["NeuroGraphMotorCore"]
    base_geometry = data["control"]["probe_geometry"]
    put(MOTOR, "lunar", {"nominal": base["raw"]["nominal"]["seed_means"]}, base["raw"]["nominal"]["seeds"],
        "control", base_geometry["width"], base_geometry["inner"], base["parameters"])

    for dimension in ("a4", "mqar", "speech", "ett", "lunar"):
        benchmark = dimensions[dimension]["task"]
        old = seed_rows(data["v4"]["tasks"][benchmark]["selforg_seeds"])
        metric = {"ett": "mse", "lunar": "return"}.get(dimension, "accuracy")
        task(V4, dimension, old, metric, "v4")
        new = data["stage"].get("tasks", {}).get(benchmark, {}).get("records", [])
        if dimension in ("a4", "ett", "lunar"):
            task(V5, dimension, seed_rows(new), metric, "stage")
        pairs = [r for r in data["silicon"]["pairs"] if r["task"] == benchmark]
        if pairs:
            arm = "SiliconCostSelfOrg"
            records = [dict(r["arms"][arm], seed=r["seed"]) for r in pairs]
            task(SILICON, dimension, records, metric, "silicon", lookup=[r["selected"][arm]["scores"] for r in pairs])

    for family, composition in data["omni"]["composition"].items():
        standard = seed_rows(data["omni"]["standard"]["1"][family])
        composition = seed_rows(composition)
        base_rows = seed_rows(data["omni"]["nominal"]["1"]["lunar"][family])
        mode = "nnls" if family == "OmniTopo" else "raw"
        seeds = [r["seed"] for r in standard]
        if seeds != [r["seed"] for r in composition] or seeds != [r["seed"] for r in base_rows]:
            raise ValueError(f"Tour seed disagreement: {family}")
        put(family, "tour", {
            "standard": [mean(v["mean"] for v in r["returned"][mode]) for r in standard],
            "composition": [r["returned"][mode][3]["mean"] for r in composition],
        }, seeds, "omni", params=base_rows[0]["cost"]["parameters"])

    archived_tour = data["control"]["tours"]
    put(MOTOR, "tour", {
        "standard": archived_tour["standard"]["comparison"]["NeuroGraphMotorCore"]["nnls"]["Macro"]["seed_means"],
        "composition": archived_tour["composition"]["comparison"]["NeuroGraphMotorCore"]["nnls"]["R3"]["seed_means"],
    }, data["control"]["protocols"]["tours"]["seeds"], "control",
        base_geometry["width"], base_geometry["inner"], base["parameters"])
    tours = data["stage"].get("tours", {})
    if tours.get("status") == "complete":
        s = tours["standard"]["returned"]["nnls"]
        c = tours["composition"]["returned"]["nnls"][3]["by_seed"]
        motor = data["stage"]["tasks"]["LunarLander-v3"]["records"][0]
        put(V5, "tour", {"standard": [mean(vals) for vals in zip(*(v["by_seed"] for v in s), strict=True)],
                         "composition": c}, spec["seeds"], "stage", motor["width"], motor["inner"], motor["parameters"])

    for family, group in data["vision"].get("families", {}).items():
        rows = seed_rows(group["records"])
        if rows:
            vision_spec = dimensions["vision"]
            expected_steps = vision_spec["epochs"] * math.ceil(50_000 / vision_spec["batch"])
            if any(r["gradient_steps"] != expected_steps or r["top1"] != r["correct"] / 10_000
                   or any(r[k] != group[k] for k in ("width", "inner", "parameters")) for r in rows):
                raise ValueError(f"Visual evidence disagrees with protocol: {family}")
            put(family, "vision", {"top1": [r["top1"] for r in rows]}, [r["seed"] for r in rows], "vision",
                group["width"], group["inner"], group["parameters"])

    a4_rows = seed_rows(data["stage"].get("tasks", {}).get("A4", {}).get("records", []))
    gate = spec["rk3588_binary_gate"]
    verified = [r for r in a4_rows if "verification" in r]
    if verified:
        p99s, passed = [], []
        for r in verified:
            v = r["verification"]
            p99s.append(v["latency"]["p99_us"])
            passed.append(v["export"]["format"] == gate["format"] and v["zero_heap_allocation"] and
                          v["allocation"]["ticks_per_api"] == gate["allocation_ticks"] and
                          v["latency"]["warmup_ticks"] == gate["latency_warmup_ticks"] and
                          v["latency"]["ticks"] == gate["latency_ticks"] and
                          all(tape in v["replays"] and v["replays"][tape]["max_abs_diff"] is not None
                              and v["replays"][tape]["max_abs_diff"] < gate["limit_max_abs_diff_strict"]
                              for tape in gate["a4_required_tapes"]))
            pareto.append((V5, "A4", p99s[-1], r["test"]["L128"]["accuracy"], "通过" if passed[-1] else "失败"))
        first = verified[0]
        put(V5, "arm", {"p99_us": p99s}, [r["seed"] for r in verified], "stage",
            first["width"], first["inner"], first["parameters"], all(passed) if len(passed) == 3 else None)
    closure = data["closure"]["cases"]["A4"]
    old_params = data["v4"]["tasks"]["A4"]["allocation"]
    put(V4, "arm", {"p99_us": [closure["latency"]["p99_us"]]}, [0], "closure",
        old_params["width"], old_params["inner"], old_params["parameters"], None if closure["passes"] else False)
    pareto.append((V4, "A4", closure["latency"]["p99_us"],
                   data["v4"]["tasks"]["A4"]["selforg_seeds"]["0"]["test"]["L128"]["accuracy"],
                   "历史" if closure["passes"] else "失败"))
    for pair in data["silicon"]["pairs"]:
        if pair["task"] == "A4":
            result = pair["selected"]["SiliconCostSelfOrg"]
            pareto.append((SILICON, "A4", result["p99_us"], result["scores"]["L128"]["accuracy"],
                           "历史" if result["parity"]["passes"] else "失败"))
    native_vision = data["vision"].get("arm64")
    if native_vision:
        first = data["vision"]["families"]["NeuroGraph v5"]["records"][0]
        pareto.append((V5, "视觉流", native_vision["latency"]["p99_us"], first["top1"],
                       "通过" if native_vision["passes"] else "失败"))
    return cards, pareto


def aggregates(spec, cards):
    envelope = {}
    for dim in spec["dimensions"]:
        key = dim["id"]
        values = [cards[f].get(key, {}).get("score") for f in spec["aggregation"]["baseline_envelope"]]
        values = [s for s in values if s is not None]
        if values:
            envelope[key] = max(values)
    result = {}
    for family, entries in cards.items():
        scores = {key: val["score"] for key, val in entries.items() if val["score"] is not None}
        drops = {key: max(0., envelope[key] - score) for key, score in scores.items() if key in envelope}
        result[family] = dict(
            measured=len(scores), geometric=math.prod(scores.values()) ** (1 / len(scores)) if scores else None,
            weakest=min(scores, key=scores.get) if scores else None,
            weakest_score=min(scores.values()) if scores else None,
            max_drop=max(drops.values()) if drops else None,
        )
    return result


def number(value, places=2):
    return "待测" if value is None else f"{value:.{places}f}"


def pm(value, sd, places=2, scale=1):
    return f"{value * scale:.{places}f}" + (f" ± {sd * scale:.{places}f}" if sd is not None else "")


def table(lines_out, headers):
    lines_out.extend(("", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"))


def append_row(lines_out, row):
    lines_out.append("| " + " | ".join(map(str, row)) + " |")


def write_text(path, content):
    path.write_text("\n".join(content) + "\n", encoding="utf-8")


def markdown(spec, data, cards, summary):
    dims = spec["dimensions"]
    full = sorted((f for f, r in summary.items() if r["measured"] == len(dims)),
                  key=lambda f: -summary[f]["geometric"])
    vision = data["vision"].get("families", {})
    n_vision = sum(len(g["records"]) for g in vision.values())
    stage = data["stage"].get("tasks", {})
    n_stage = sum(len(g["records"]) for g in stage.values())
    v5_short = summary[V5]
    best = f"八维总榜首位为 {full[0]}。" if full else "八维齐备的架构尚未出现。"
    weak = next((d["name"] for d in dims if d["id"] == v5_short["weakest"]), "待测")
    out = [
        "# 八维正交统一评测", "",
        f"**核心进展**　五代已有 {v5_short['measured']}/8 维计分。视觉对照完成 {n_vision}/18 个全预算训练单元。"
        f"五代第一阶段完成 {n_stage}/9 个。{best}",
        f"**真实短板**　五代当前已测最弱维为{weak}，分数 {number(v5_short['weakest_score'], 1)}。RK3588 实板验收待完成。",
        "**下一步行动**　" + ("跑齐视觉对照，" if n_vision < 18 else "") +
        "补齐五代键值联想和流式语音三种子，完成实板回放与尾时延验收。",
        "", "## 八维成绩",
    ]
    table(out, ["架构", *(d["name"] for d in dims), "覆盖", "已测维几何均值", "最弱维", "对强基线最大跌幅"])
    order = full + sorted((f for f in MODELS if f not in full), key=lambda f: -summary[f]["measured"])
    for family in order:
        entry = summary[family]
        values = [number(cards[family].get(d["id"], {}).get("score"), 1) for d in dims]
        append_row(out, [family, *values, f"{entry['measured']}/8", number(entry["geometric"], 1),
                         number(entry["weakest_score"], 1), number(entry["max_drop"], 1)])
    out += ["", "覆盖不足八维的几何均值仅描述已测维。对强基线跌幅取共同有分维度，单位为分。"
            "历史巡游使用原存档基础策略，基础参数和适配器开销随原始证据保留。",
            "", "## 实测口径与来源"]
    table(out, ["架构", "维度", "原始指标均值 ± 样本标准差", "种子", "柱宽／前馈宽", "参数量", "来源"])
    for family in order:
        for d in dims:
            if d["id"] not in cards[family]:
                continue
            r = cards[family][d["id"]]
            vals = []
            for metric in d["metrics"]:
                key = metric["key"]
                if key not in r["values"]:
                    continue
                acc = "准确率" in metric["name"]
                formatted = pm(*r["values"][key], places=4 if d["id"] == "ett" else 2, scale=100 if acc else 1)
                metric_name = "实测第 99 百分位微秒数" if d["id"] == "arm" else metric["name"]
                vals.append(f"{metric_name} {formatted}" + ("%" if acc else ""))
            append_row(out, [family, d["label"], "、".join(vals), "、".join(map(str, r["seeds"])),
                             f"{r['width'] or '待核'}／{r['inner'] or '待核'}", r["parameters"] or "待核",
                             SOURCE_LABEL[r["source"]]])
    out += ["", "## 视觉流同预算对照", "",
            "标准 CIFAR-10 使用 50,000 张训练图和 10,000 张测试图。每张图按光栅顺序切成 64 个四乘四彩色块。"
            "各模型共享 48 维线性块嵌入协议与最后 16 拍的均值分类头。训练使用反射填充裁剪、水平翻转及通道标准化，"
            "测试只做标准化。六个架构各跑 30 轮，批量 256，同用 AdamW、0.001 初始学习率、0.05 权重衰减及余弦退火。"
            "总参数允许偏离 300,000 上下各 5%。"]
    table(out, ["架构", "总参数量", "种子 0 准确率／秒", "种子 1 准确率／秒", "种子 2 准确率／秒",
                "三种子均值 ± 样本标准差"])
    for key in VISION:
        family = "NeuroGraph v5" if key == V5 else key
        row = vision.get(family, {})
        records = {r["seed"]: r for r in row.get("records", [])}
        values = [f"{records[s]['top1']:.2%}／{records[s]['elapsed_seconds']:.1f}" if s in records else "待测"
                  for s in spec["seeds"]]
        combined = (pm(*average([records[s]["top1"] for s in spec["seeds"]]), scale=100) + "%"
                    if sorted(records) == spec["seeds"] else "待测")
        append_row(out, [key, row.get("parameters", "待测"), *values, combined])
    if data["vision"].get("arm64"):
        closure = data["vision"]["arm64"]
        errors = "、".join(f"{label} {measurement['max_abs_diff']:.3g}" if measurement["max_abs_diff"] is not None
                           else f"{label} 非有限" for label, measurement in
                           (("真实图块", closure["replays"]["test_patches"]), ("压力带", closure["replays"]["stress"])))
        out += ["", f"视觉五代种子 0 回放最大误差为{errors}。"
                f"堆分配为{'零' if closure['zero_heap_allocation'] else '非零'}，单拍第 99 百分位 "
                f"{closure['latency']['p99_us']:.1f} 微秒，完整门禁{'通过' if closure['passes'] else '失败'}。"]
    out += [
        "", "## 端侧与证据", "",
        "第八维使用 A4 三种子，逐拍误差严格小于十万分之一，且推理每拍堆分配为零。"
        "视觉五代种子 0 单列回放。延迟使用本机 ARM64 单核第 99 百分位，实板尾时延限值待定。",
        "历史短压力带、少种子及跨设备样本保留原始口径，帕累托前沿只用同任务且通过完整门禁的点。",
        "",
        f"历史端侧运行时审计状态为{'通过' if data['edge']['status'] == 'passed' else '待核'}。"
        f"硅基税配对实验通过 {data['silicon']['export_replays_passing']}/{data['silicon']['completed_export_replays']} 组存档导出回放。",
        "", "数据源与协议校验值", "",
    ]
    for key, path in {"spec": HERE / "spec.json", **SOURCES}.items():
        if path.exists():
            link = path.name if path.parent == HERE else f"../runs/{path.relative_to(RUNS).as_posix()}"
            label = "评测协议" if key == "spec" else SOURCE_LABEL[key]
            out.append(f"- [{label}]({link}) {sha256(path.read_bytes()).hexdigest()}")
    write_text(HERE / "README.md", out)


def stage_markdown(stage, control, v4):
    tasks = stage.get("tasks", {})
    a4, ett, motor = [tasks.get(task, {}) for task in ("A4", "ETTm1-H96", "LunarLander-v3")]
    a4_metrics, ett_metrics = a4.get("metrics", {}), ett.get("metrics", {})
    motor_metrics = motor.get("metrics", {})
    verified = [r["verification"] for r in a4.get("records", []) if "verification" in r]
    n_gate = sum(r["passes"] for r in verified)
    a4_intro = (f"A4 长度 128 的三种子准确率为 {a4_metrics['L128']['mean']:.2%}。"
                if a4_metrics else "A4 三种子汇总待完成。")
    ett_intro = (f"ETTm1 干净／压力均方误差为 {ett_metrics['clean']['mean']:.4f}／"
                 f"{ett_metrics['sensor_stress']['mean']:.4f}。" if ett_metrics else "时序三种子汇总待完成。")
    motor_intro = (f"运动核心名义回报为 {motor_metrics['nominal']['mean']:.2f}。"
                   if motor_metrics else "运动核心三种子汇总待完成。")
    tour = stage.get("tours", {}).get("status")
    tour_text = {
        "complete": "标准四工况与未见复合工况巡游已完成。",
        "below_threshold": "名义均值低于 165 分，巡游条件未触发。",
        "eligible": "名义均值达到 165 分，巡游结果待汇总。",
    }.get(tour, "巡游按三种子裸测名义均值 165 分触发。")
    out = ["# 神经图五代第一阶段", "",
           f"**核心进展**　{a4_intro}{ett_intro}{motor_intro}",
           f"**真实短板**　A4 完整端侧门禁通过 {n_gate}/{len(verified)} 组已验种子。{tour_text}RK3588 实板验收待完成。",
           "**下一步行动**　补齐键值联想和流式语音三种子，定位压力带误差的放大路径并复验实板。",
           "", "## 全预算三种子"]
    table(out, ["任务", "种子", "柱宽／前馈宽", "参数", "测试指标", "单种子秒数"])
    labels = dict(L32="长度 32", L64="长度 64", L128="长度 128", clean="干净",
                  sensor_stress="传感器压力", nominal="名义", sensor_faults="传感器故障",
                  heavy_wind="强风", composite="复合")
    for label, group, metric, digits in (("符号状态跟踪", a4, "accuracy", 4), ("时序预测", ett, "mse", 5),
                                         ("运动核心闭环", motor, "return", 2)):
        for r in group.get("records", []):
            values = "、".join(f"{labels[key]} {vals[metric]:.{digits}f}" for key, vals in r["test"].items())
            append_row(out, [label, r["seed"], f"{r['width']}／{r['inner']}", r["parameters"], values,
                             f"{r['elapsed_seconds']:.1f}"])
        if "metrics" in group:
            values = "、".join(f"{labels[key]} {pm(value['mean'], value['sample_sd'], digits)}"
                              for key, value in group["metrics"].items())
            append_row(out, [label, "均值 ± 样本标准差", "同上", "同上", values, "各种子见上"])
    a4_old = seed_rows(v4["tasks"]["A4"]["selforg_seeds"])
    ett_old = seed_rows(v4["tasks"]["ETTm1-H96"]["selforg_seeds"])
    old_a4 = pm(*average([r["test"]["L128"]["accuracy"] for r in a4_old]), scale=100)
    old_ett = [pm(*average([r["test"][k]["mse"] for r in ett_old]), places=5)
               for k in ("clean", "sensor_stress")]
    out += ["", f"四代存档 A4 长度 128 为 {old_a4}%，时序干净／压力均方误差为 {old_ett[0]}／{old_ett[1]}。",
            "", "A4 沿用存档 1200 次更新和学习率 0.003。时序沿用存档学习率 0.0001、最多 20 轮和验证早停。"
            "闭环沿用 513 轮采样、每轮 64 个环境和 32 拍，每种子 1,050,624 次状态转移。"
            "五代记录来自本机 N1X。", "",
            "## 逐拍等价性与计算拓扑"]
    table(out, ["A4 种子", "真实词元最大误差", "压力带最大误差", "堆分配", "中位延迟", "第 99 百分位延迟", "门禁"])
    for r in a4.get("records", []):
        v = r.get("verification")
        if v:
            real = [p["max_abs_diff"] for name, p in v["replays"].items() if name.startswith("tokens_")]
            stress = v["replays"]["stress"]["max_abs_diff"]
            append_row(out, [r["seed"], f"{max(real):.3g}" if all(x is not None for x in real) else "非有限",
                             f"{stress:.3g}" if stress is not None else "非有限", "零" if v["zero_heap_allocation"] else "有",
                             f"{v['latency']['p50_us']:.1f} 微秒", f"{v['latency']['p99_us']:.1f} 微秒",
                             "通过" if v["passes"] else "失败"])
    if len(verified) == 3 and n_gate < 3:
        out += ["", "两个高准确率种子保留了门控循环柱之间的延迟反馈，两组均在长压力带上超差。"
                "种子 2 的所选图没有延迟边，完整回放通过，长度 128 准确率仍低。"]
    ett_verify = [r["verification"] for r in ett.get("records", []) if "verification" in r]
    if ett_verify:
        passed = sum(r["passes"] for r in ett_verify)
        out += ["", f"时序预测 {passed}/{len(ett_verify)} 组已验种子达到零成环与零图边延迟。"]
    out += ["", "双流采用四抽头因果卷积与独立跨流调制。自组织按乘加和字节量归一化，"
            "再对加深关键路径与新成环计税。全局禁止增量柱延迟自环。"
            "时序任务锁定前向图以满足零成环延迟。"
            "本机 ARM64 使用固定核心及 C++20 复用运行时，每份延迟采样 10,000 拍。", "",
            "## 运动核心与守卫"]
    table(out, ["工况", "裸测均值 ± 样本标准差", "五代守卫均值 ± 样本标准差", "存档运动核心守卫"])
    archived = control["control"]["NeuroGraphMotorCore"]
    for key, label in (("nominal", "名义"), ("sensor_faults", "传感器故障"),
                       ("heavy_wind", "强风"), ("composite", "复合")):
        raw, guarded = motor_metrics.get(key), motor.get("guarded", {}).get(key)
        old = archived["guarded"][key]
        append_row(out, [label, pm(raw["mean"], raw["sample_sd"]) if raw else "待测",
                         pm(guarded["mean"], guarded["sample_sd"]) if guarded else "待测",
                         pm(old["mean"], old["sample_sd"])])
    out += ["", "读出使用编码残差与初始值为 0.25 的可训练标量门控。"
            "线性权重和循环各门正交初始化，策略头和价值头增益分别为 0.01 和 1。"
            "线性与循环偏置置零，含增量柱的门控偏置。两柱全程满宽，边按硅基代价自组织。",
            "", tour_text]
    if tour == "complete":
        table(out, ["巡游", "工况", "裸测均值 ± 样本标准差", "守卫均值 ± 样本标准差"])
        for key, label in (("standard", "标准巡游"), ("composition", "零样本组合")):
            modes = stage["tours"][key]["returned"]
            for i, (raw, guarded) in enumerate(zip(modes["nnls"], modes["nnls_guarded"], strict=True)):
                append_row(out, [label, i, pm(raw["mean"], raw["sample_sd"]), pm(guarded["mean"], guarded["sample_sd"])])
    if SOURCES["stage"].exists():
        out += ["", "[第一阶段逐种子证据](v5_stage1_summary.json)"]
    write_text(V5_RUN / "README.md", out)


def fonts():
    folder = Path("/mnt/c/Windows/Fonts")
    regular, bold = (folder / name for name in ("msyh.ttc", "msyhbd.ttc"))
    for path in (regular, bold):
        font_manager.fontManager.addfont(path)
    regular_font = font_manager.FontProperties(fname=regular)
    bold_font = font_manager.FontProperties(fname=bold)
    if regular_font.get_name() != "Microsoft YaHei" or bold_font.get_name() != "Microsoft YaHei":
        raise ValueError("Unexpected Chinese figure font")
    return regular_font, bold_font


def draw(spec, data, cards, summary, pareto):
    regular, bold = fonts()
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "font.size": 10, "axes.titlepad": 15, "axes.edgecolor": "#b9c5ce",
                         "text.color": "#152a38", "axes.labelcolor": "#334e60",
                         "savefig.facecolor": "#f6f8fa"})
    colors = dict(zip(MODELS, ("#087f8c", "#23548a", "#bd651f", "#9c5680", "#536a81", "#705daa",
                               "#408444", "#6e6465", "#b0564d", "#56662a"), strict=True))
    fig = plt.figure(figsize=(17, 13), layout="constrained", facecolor="#f6f8fa")
    fig.get_layout_engine().set(w_pad=.16, h_pad=.19, wspace=.13, hspace=.17)
    grid = fig.add_gridspec(2, 2)
    radar = fig.add_subplot(grid[0, 0], projection="polar")
    compare, vision, edge = (fig.add_subplot(grid[i, j]) for i, j in ((0, 1), (1, 0), (1, 1)))
    fig.suptitle("八维正交统一评测", fontproperties=bold, fontsize=24)
    titles = ("八维得分", "几何均值与最弱维", "二维视觉流三种子对照", "本机端侧延迟与任务准确率")
    for ax, title in zip((radar, compare, vision, edge), titles, strict=True):
        ax.set_title(title, fontproperties=bold, fontsize=17, loc="left")
    dimensions = spec["dimensions"]
    theta = np.arange(len(dimensions)) * 2 * np.pi / len(dimensions)
    radar.set_theta_offset(np.pi / 2)
    radar.set_theta_direction(-1)
    radar.set_xticks(theta, [d["label"] for d in dimensions], fontproperties=regular)
    radar.set_ylim(0, 102)
    radar.set_yticks([25, 50, 75, 100])
    radar.set_rlabel_position(24)
    radar.grid(color="#d6e0e6", linewidth=.7)
    for family in MODELS:
        if not summary[family]["measured"]:
            continue
        values = [cards[family].get(d["id"], {}).get("score") for d in dimensions]
        values = np.array([np.nan if s is None else s for s in values])
        radar.plot(np.r_[theta, 2 * np.pi], np.r_[values, values[0]], label=SHORT[family],
                   color=colors[family], lw=2.2 if family == V5 else 1.25, marker="o", ms=3)
    radar.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncol=3, frameon=False, prop=regular)

    on_chart = [f for f in MODELS if summary[f]["measured"]]
    y = np.arange(len(on_chart))
    compare.barh(y - .17, [summary[f]["geometric"] for f in on_chart], .32, color="#087f8c", label="几何均值")
    compare.barh(y + .17, [summary[f]["weakest_score"] for f in on_chart], .32,
                 color="#c28d53", label="最弱维")
    for i, family in enumerate(on_chart):
        for key, offset in (("geometric", -.17), ("weakest_score", .17)):
            if summary[family][key] == 0:
                compare.text(1, i + offset, "0", va="center", ha="left", fontproperties=regular)
    compare.set_yticks(y, [f"{SHORT[f]}　{summary[f]['measured']}/8" for f in on_chart], fontproperties=regular)
    compare.invert_yaxis()
    compare.set_xlim(0, 103)
    compare.set_xlabel("已测维得分", fontproperties=regular)
    compare.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, frameon=False, prop=regular)

    specs = data["vision"].get("families", {})
    vision.set_xticks(np.arange(len(VISION)), [SHORT[f] for f in VISION], fontproperties=regular)
    vision.set_xlim(-.5, len(VISION) - .5)
    if len(specs) == len(VISION) and all(len(g["records"]) == len(spec["seeds"]) for g in specs.values()):
        bounds = [int(round(100 * r["top1"])) for g in specs.values() for r in g["records"]]
        vision.set_ylim(max(0, min(bounds) - 2), min(102, max(bounds) + 2))
    else:
        vision.set_ylim(0, 102)
    vision.set_ylabel("首选准确率（%）", fontproperties=regular)
    for i, fam in enumerate(VISION):
        key = "NeuroGraph v5" if fam == V5 else fam
        group = specs.get(key, {})
        for r in group.get("records", []):
            vision.scatter(i + (r["seed"] - 1) * .12, 100 * r["top1"], s=30, color=colors[fam], zorder=3)
        if sorted(r["seed"] for r in group.get("records", [])) == spec["seeds"]:
            avg, sd = average([r["top1"] for r in group["records"]])
            vision.errorbar(i, 100 * avg, yerr=100 * sd, capsize=6,
                            fmt="D", markersize=5, color="#152a38", zorder=4)
        elif not group.get("records"):
            vision.annotate("待测", (i, 50), ha="center", va="center", color="#536a81", fontproperties=regular)
    vision.legend(handles=[
        lines.Line2D([], [], marker="o", ls="", color="#087f8c", label="单种子"),
        lines.Line2D([], [], marker="D", ls="", color="#152a38", label="三种子均值与样本标准差"),
    ], loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, frameon=False, prop=regular)

    seen = set()
    for family, task, latency, accuracy, status in pareto:
        label = f"{SHORT[family]} {task}（{status}）"
        marker = {"通过": "o", "失败": "x", "历史": "s"}[status]
        options = dict(color=colors[family]) if status != "历史" else dict(
            facecolors="none", edgecolors=colors[family])
        edge.scatter(latency, 100 * accuracy, s=57, marker=marker, linewidths=1.7,
                     label=label if label not in seen else None, zorder=3, **options)
        seen.add(label)
    for task in ("A4", "视觉流"):
        best, xs, ys = -1., [], []
        valid = sorted((p for p in pareto if p[1] == task and p[4] == "通过"),
                       key=lambda p: (p[2], -p[3]))
        for _, _, latency, accuracy, _ in valid:
            if accuracy > best:
                xs.append(latency)
                ys.append(100 * accuracy)
                best = accuracy
        if len(xs) > 1:
            edge.step(xs, ys, where="post", color="#087f8c", lw=1.1)
    edge.set_xlabel("单拍第 99 百分位延迟（微秒）", fontproperties=regular)
    edge.set_ylabel("任务准确率（%）", fontproperties=regular)
    if seen:
        edge.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, frameon=False, prop=regular)
    for ax in (compare, vision, edge):
        ax.grid(axis="y" if ax is not compare else "x", color="#d6e0e6", linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r".*Glyph .* missing.*")
        warnings.filterwarnings("error", message=r".*constrained_layout.*")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in (radar, compare, vision, edge):
            for ticks in (ax.get_xticklabels(), ax.get_yticklabels()):
                boxes = [t.get_window_extent(renderer) for t in ticks if t.get_visible() and t.get_text()]
                if any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:]):
                    raise ValueError(f"Overlapping axis text: {ax.get_title(loc='left')}")
        fig.savefig(HERE / "orthobench_v1_leaderboard.png", dpi=230)
    plt.close(fig)


def main():
    spec = read(HERE / "spec.json")
    data = {key: read(path) if path.exists() or key not in ("vision", "stage") else {}
            for key, path in SOURCES.items()}
    for key in ("public", "v2", "v3", "v4", "control"):
        if data[key]["status"] != "complete":
            raise ValueError(f"Incomplete input archive: {SOURCES[key]}")
    if data["omni"]["missing"] or data["lunar"]["seeds"] != spec["seeds"]:
        raise ValueError("Unexpected archive seed coverage")
    cards, pareto = collect(spec, data)
    summary = aggregates(spec, cards)
    draw(spec, data, cards, summary, pareto)
    markdown(spec, data, cards, summary)
    stage_markdown(data["stage"], data["control"], data["v4"])


if __name__ == "__main__":
    main()
