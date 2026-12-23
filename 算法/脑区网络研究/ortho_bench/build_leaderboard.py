"""Build the Chinese scorecard and figure directly from per-seed evidence."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile
import warnings

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, lines, pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
V5_RUN = RUNS / "neurograph_v5"
V55_RUN = RUNS / "neurograph_v55"
V6_RUN = RUNS / "neurograph_v6"
V7_RUN = RUNS / "neurograph_v7"
V8_RUN = RUNS / "neurograph_v8"
V85_RUN = RUNS / "neurograph_v85"
V9_RUN = RUNS / "neurograph_v9"
DELTA, V3, V4 = "DeltaNet (AxiomNet v1)", "AxiomV3-Unified", "NeuroGraph v4"
V5, SILICON, MOTOR = "NeuroGraph v5（已测维）", "硅基税（存档）", "MotorCore（存档）"
V55 = "NeuroGraph v5.5"
V6 = "NeuroGraph v6"
V7 = "NeuroGraph v7"
V8 = "NeuroGraph v8"
V85 = "NeuroGraph v8.5"
V9 = "NeuroGraph v9"
RECENT = ((V55, "v55", "native55"), (V6, "v6", "native6"), (V7, "v7", "native7"),
          (V8, "v8", "native8"), (V85, "v85", "native85"), (V9, "v9", "native9"))
NAMES = {"AxiomNet": DELTA, "GRU": "Modern GRU", "NeuroGraphMotorCore": MOTOR,
         "NeuroGraphV4-SelfOrg": V4, "NeuroGraph v5": V5}
VISION = ("CausalTransformer", "MambaSSM", "Modern GRU", DELTA, V3, V5)
MODELS = (V9, V85, V8, V7, V6, V55, V5, V4, SILICON, MOTOR, *VISION[:-1], "OmniTopo")
VISION_MODELS = (*VISION, V55, V6, V7, V8, V85, V9)
SHORT = {V9: "九代", V85: "八代半", V8: "八代", V7: "七代", V6: "六代", V55: "五代半", V5: "五代", V4: "四代", SILICON: "硅基税", MOTOR: "存档运动核心",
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
                    closure="四代原生回放", vision="视觉流对照", stage="五代第一阶段",
                    v55="五代半全预算实测", native55="五代半单核回放",
                    v6="六代全预算实测", native6="六代单核回放",
                    v7="七代全预算实测", native7="七代单核回放",
                    v8="八代全预算实测", native8="八代单核回放",
                    v85="八代半全预算实测", native85="八代半单核回放",
                    v9="九代全预算实测", native9="九代单核回放")

TASK_LABEL = {"MQAR-256": "键值联想记忆", "Patch-CIFAR-10": "二维图块视觉", "A4": "四元素交错群状态跟踪",
              "Parity": "奇偶校验", "ETTm1-H96": "物理时序预测", "SpeechCommands-v2": "流式语音识别",
              "LunarLander-v3": "月面着陆"}
TRACKING_LABEL = "符号跟踪"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def average(values):
    return mean(values), stdev(values) if len(values) > 1 else None


def seed_rows(rows):
    return [rows[str(i)] for i in range(3)] if isinstance(rows, dict) else sorted(rows, key=lambda r: r["seed"])


def normalize(value, metric):
    return 100 * min(1., max(0., (value - metric["low"]) / (metric["high"] - metric["low"])))


def native_gate(protocol, row, required):
    latency, allocation = row["latency"], row["allocation"]
    environment = row["environment"]
    return (environment["machine"] == "aarch64" and "-std=c++20" in environment["flags"]
            and "wsl2" in environment["kernel"].lower() and latency["cpu"] == environment["cpu"]
            and row["export"]["format"] == protocol["format"] and row["zero_heap_allocation"]
            and allocation["step_new"] == allocation["step_c"] == protocol["allocations_per_step_max"]
            and allocation["ticks_per_api"] == protocol["allocation_ticks"]
            and latency["warmup_ticks"] == protocol["latency_warmup_ticks"]
            and latency["ticks"] == protocol["latency_ticks"]
            and all(name in row["replays"] and row["replays"][name]["ticks"] > 0
                    and row["replays"][name]["max_abs_diff"] is not None
                    and 0 <= row["replays"][name]["max_abs_diff"] < protocol["limit_max_abs_diff_strict"]
                    for name in required))


def native_card(spec, dimension, cases, source, *, complete, seeds):
    gate = spec["rk3588_binary_gate"]
    observations = {m["key"]: [] for m in dimension["metrics"]}
    passed = []
    for task, rows in cases.items():
        required = gate["required_replays"][task]
        passed.append(all(native_gate(gate, row, required) for row in rows))
        for key, values in observations.items():
            values.append(mean(row["latency"]["sizeof_bytes"] / 1024 if key == "static_kib"
                               else row["latency"][key] for row in rows))
    score = None
    if complete and passed:
        score = (mean(sum(m["weight"] * normalize(observations[m["key"]][i], m) for m in dimension["metrics"])
                      for i in range(len(passed))) if all(passed) else 0.)
    return dict(score=score, values={k: average(v) for k, v in observations.items() if v}, seeds=seeds,
                source=source, width=None, inner=None, parameters=None, budget_match=True,
                gate=all(passed) if complete and passed else None, tasks=len(passed))


def validate_v9(run):
    rows = [row for task in TASK_LABEL for row in run.get(task, {}).get("records", [])]
    if not rows:
        return
    gpu = rows[0]["gpu_identity"]
    if not gpu["name"].startswith("NVIDIA RTX Spark N1X") or any(
        row["gpu_identity"] != gpu or row["hardware"]["arch"] != "aarch64"
        or row["hardware"]["remote_gpu"] is not False or "wsl2" not in row["hardware"]["os"].lower()
        for row in rows
    ):
        raise ValueError("九代证据须来自同一张本机 N1X")
    if "arm64" in run and run["arm64"]["gpu_identity"] != gpu:
        raise ValueError("九代训练与单核回放的硬件记录不一致")


def collect(spec, data):
    validate_v9(data["v9"])
    dimensions = {d["id"]: d for d in spec["dimensions"]}
    cards = {family: {} for family in MODELS}
    pareto = []

    def put(family, dimension, values, seeds, source, width=None, inner=None, params=None):
        family = NAMES.get(family, family)
        if family not in cards or dimension in cards[family]:
            raise ValueError(f"Duplicate or unknown card: {family} {dimension}")
        spec_row = dimensions[dimension]
        if any(len(v) != len(seeds) or not all(math.isfinite(x) for x in v) for v in values.values()):
            raise ValueError(f"Invalid seed evidence: {family} {dimension}")
        budget = spec_row["budget"]
        tolerance = spec_row["budget_tolerance"]
        lower = spec_row.get("budget_lower_tolerance", tolerance)
        within = params is not None and budget * (1 - lower) <= params <= budget * (1 + tolerance)
        eligible = seeds == spec["seeds"] and within and all(m["key"] in values for m in spec_row["metrics"])
        score = (sum(m["weight"] * normalize(mean(values[m["key"]]), m) for m in spec_row["metrics"])
                 if eligible else None)
        cards[family][dimension] = dict(score=score, values={k: average(v) for k, v in values.items()},
                                        seeds=seeds, budget_match=within, source=source,
                                        width=width, inner=inner, parameters=params)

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
        for family, source, _ in RECENT:
            current = data[source].get(benchmark, {})
            if family == V55 or dimension != "lunar" or current.get("status") == "complete":
                task(family, dimension, seed_rows(current.get("records", [])), metric, source)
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
    for family, source, _ in RECENT:
        run = data[source]
        tours = run.get("tour", {})
        if tours.get("status") != "complete":
            continue
        dim = dimensions["tour"]
        seeds = spec["seeds"]
        motor = {row["seed"]: row for row in run["LunarLander-v3"]["records"]}
        standard, composite = (sorted(tours[key]["records"], key=lambda row: row["training_seed"])
                               for key in ("standard", "composition"))
        for suite, rows, phases in (("standard", standard, [0, 1, 2, 3]),
                                    ("composition", composite, [0, 1, 2])):
            if [r["training_seed"] for r in rows] != seeds or any(
                r["suite"] != suite or r["training_phases"] != phases
                or r["updates_per_phase"] != dim["updates_per_regime"]
                or r["ppo_update_freeze_checks"] != len(phases) * dim["updates_per_regime"]
                or r["episodes"] != dim["episodes_per_seed"] or len(r["returned"]["nnls"]) != 4
                or r["source_sha256"] != motor[r["training_seed"]]["checkpoint_sha256"]
                or r["base_parameters"] != motor[r["training_seed"]]["parameters"]
                or not r["all_freeze_checks_passed"] or not r["exact_base_r0_return_replay"]
                or any(e["birth_max_abs"] != 0 or not e["birth_bitwise"] for e in r["events"]
                       if e["event"][1] == "recruit") for r in rows
            ):
                raise ValueError(f"巡游证据与协议不一致：{family} {suite}")
        put(family, "tour", {"standard": [mean(v["mean"] for v in r["returned"]["nnls"]) for r in standard],
                             "composition": [r["returned"]["nnls"][3]["mean"] for r in composite]},
            seeds, source, motor[0]["width"], motor[0]["inner"], motor[0]["parameters"])

    for family, group in vision_groups(data).items():
        rows = seed_rows(group["records"])
        if rows:
            vision_spec = dimensions["vision"]
            expected_steps = vision_spec["epochs"] * math.ceil(50_000 / vision_spec["batch"])
            if any(r["gradient_steps"] != expected_steps or r["top1"] != r["correct"] / 10_000
                   or any(r[k] != group[k] for k in ("width", "inner", "parameters")) for r in rows):
                raise ValueError(f"Visual evidence disagrees with protocol: {family}")
            put(family, "vision", {"top1": [r["top1"] for r in rows]}, [r["seed"] for r in rows],
                {name: source for name, source, _ in RECENT}.get(family, "vision"),
                group["width"], group["inner"], group["parameters"])

    a4_rows = seed_rows(data["stage"].get("tasks", {}).get("A4", {}).get("records", []))
    gate = spec["rk3588_binary_gate"]
    verified = [r for r in a4_rows if "verification" in r]
    v5_native = {}
    if verified:
        v5_native["A4"] = [r["verification"] for r in verified]
        for r in verified:
            v = r["verification"]
            passed = native_gate(gate, v, gate["required_replays"]["A4"])
            pareto.append((V5, TRACKING_LABEL, v["latency"]["p99_us"], r["test"]["L128"]["accuracy"],
                           "通过" if passed else "失败"))
    if closure := data["closure"].get("cases", {}).get("A4"):
        pareto.append((V4, TRACKING_LABEL, closure["latency"]["p99_us"],
                       data["v4"]["tasks"]["A4"]["selforg_seeds"]["0"]["test"]["L128"]["accuracy"],
                       "历史"))
    for pair in data["silicon"]["pairs"]:
        if pair["task"] == "A4":
            result = pair["selected"]["SiliconCostSelfOrg"]
            pareto.append((SILICON, TRACKING_LABEL, result["p99_us"], result["scores"]["L128"]["accuracy"],
                           "历史"))
    native_vision = data["vision"].get("arm64")
    if native_vision:
        v5_native["Patch-CIFAR-10"] = [native_vision]
        first = data["vision"]["families"]["NeuroGraph v5"]["records"][0]
        passed = native_gate(gate, native_vision, gate["required_replays"]["Patch-CIFAR-10"])
        pareto.append((V5, "视觉流", native_vision["latency"]["p99_us"], first["top1"],
                       "通过" if passed else "失败"))
    if v5_native:
        cards[V5]["arm"] = native_card(spec, dimensions["arm"], v5_native, "stage", complete=True,
                                       seeds=[r["seed"] for r in verified])
    checks = {"A4": (TRACKING_LABEL, "L128"), "Patch-CIFAR-10": ("视觉流", "clean"),
              "MQAR-256": ("键值联想", "L512"), "SpeechCommands-v2": ("五分贝语音", "noise_5db")}
    for family, source, native_source in RECENT:
        run = data[source]
        cases = run.get("arm64", {}).get("cases", {})
        if len({row["environment"]["cpu"] for row in cases.values()}) > 1:
            raise ValueError(f"端侧测量使用了不同核心：{family}")
        for name, row in cases.items():
            record = run[name]["records"][0]
            if row["seed"] != gate["measured_seed"] or record["seed"] != row["seed"]:
                raise ValueError(f"端侧种子不匹配：{family} {name}")
            if row["checkpoint_sha256"] != record["checkpoint_sha256"]:
                raise ValueError(f"端侧检查点不匹配：{family} {name}")
            if family == V6 and name == "LunarLander-v3" and (
                row["scope"] != "policy" or row["export"]["apical_scale"][0] != .25
                or row["export"].get("delayed_edge") != {"src": 1, "dst": 0, "delay": 1}
                or not row["export"].get("motor_encoder_skip")
            ):
                raise ValueError("六代运动核心导出缺少完整策略或一拍反馈参数")
            if family == V7 and (
                not row["export"].get("basal_prenorm_highway")
                or (name == "LunarLander-v3" and (row["scope"] != "policy"
                    or not row["export"].get("motor_encoder_skip")
                    or row["topology"]["kinds"] != ["GRUColumn", "DeltaColumn"]
                    or {(e["src"], e["dst"], e["compartment"]) for e in row["topology"]["edges"]}
                    != {(2, 0, "basal"), (0, 1, "basal"), (1, 2, "basal")})
            )):
                raise ValueError(f"七代导出清单与策略拓扑不一致：{name}")
            if family in (V8, V85, V9):
                motor = name == "LunarLander-v3"
                exported = row["export"]
                topology = row["topology"]
                if (exported.get("canonical_column") is not True or exported.get("basal_prenorm_highway") is not True
                        or exported.get("final_out_norm") != (not motor)
                        or topology["kinds"] != ["CanonicalColumn"] * (2 if motor else 4)
                        or (motor and (row["scope"] != "policy" or exported.get("motor_encoder_skip") is not False
                            or {(e["src"], e["dst"], e["compartment"]) for e in topology["edges"]}
                            != {(2, 0, "basal"), (0, 1, "basal"), (1, 2, "basal")}))):
                    raise ValueError(f"{family} 导出清单与规范柱拓扑不一致：{name}")
                if family in (V85, V9) and motor and record.get("fixed_basal_gain") != 1.:
                    raise ValueError(f"{family} 运动固定基底增益缺少证据")
            if name in checks:
                label, key = checks[name]
                passed = native_gate(gate, row, gate["required_replays"][name])
                pareto.append((family, label, row["latency"]["p99_us"], record["test"][key]["accuracy"],
                               "通过" if passed else "失败"))
        if cases:
            cards[family]["arm"] = native_card(
                spec, dimensions["arm"], {k: [v] for k, v in cases.items()}, native_source,
                complete=set(cases) == set(gate["required_replays"]), seeds=[gate["measured_seed"]])
    return cards, pareto


def vision_groups(data):
    groups = dict(data["vision"].get("families", {}))
    for family, source, _ in RECENT:
        rows = data[source].get("Patch-CIFAR-10", {}).get("records", [])
        if rows:
            groups[family] = {k: rows[0][k] for k in ("width", "inner", "parameters")} | {"records": rows}
    return groups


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


def full_rank(full, summary, family):
    return 1 + sum(summary[other]["geometric"] > summary[family]["geometric"] for other in full)


def rank_label(full, summary, family):
    tied = sum(summary[other]["geometric"] == summary[family]["geometric"] for other in full)
    return f"{'并列' if tied > 1 else ''}第 {full_rank(full, summary, family)} 名"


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
    vision = vision_groups(data)
    current = summary[V9]
    leaders = [f for f in full if full_rank(full, summary, f) == 1]
    best = (f"八维第一名为 {'、'.join(SHORT[f] for f in leaders)}，几何均值 {number(summary[leaders[0]]['geometric'])}。"
            if leaders else "八维总榜尚无完整成绩。")
    weak = next((d["name"] for d in dims if d["id"] == current["weakest"]), "待测")
    out = [
        "# 八维正交统一评测", "",
        f"**九代已有 {current['measured']}/8 维计分。** {best}",
        "RK3588 实板验收待完成。",
    ]
    if current["measured"]:
        out.append(f"九代已计分维度中的最低项为{weak}，得分 {number(current['weakest_score'], 1)}。")
    if cards[V9].get("arm", {}).get("gate") is False:
        out.append("九代端侧联合门禁失败，第八维按协议记零分，八维几何均值为零。")
    out += ["", "## 八维成绩"]
    table(out, ["名次", "架构", *(d["name"] for d in dims), "覆盖", "已测维几何均值", "最弱维", "对强基线最大跌幅"])
    order = full + sorted((f for f in MODELS if f not in full), key=lambda f: -summary[f]["measured"])
    for family in order:
        entry = summary[family]
        values = [number(cards[family].get(d["id"], {}).get("score"), 1) for d in dims]
        append_row(out, [full_rank(full, summary, family) if family in full else "待定", SHORT[family], *values,
                         f"{entry['measured']}/8", number(entry["geometric"], 1),
                         number(entry["weakest_score"], 1), number(entry["max_drop"], 1)])
    out += ["", "覆盖不足八维的几何均值仅描述已测维。对强基线跌幅取共同有分维度，单位为分。"
            "历史巡游使用原存档基础策略，基础参数和适配器开销随原始证据保留。"
            "沿用八维正交统一评测第一版计分协议。九代、八代半与八代的六项任务另按给定目标参数量的 ±5% 检查。",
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
                vals.append(f"{metric['name']} {formatted}" + ("%" if acc else ""))
            seed_label = "、".join(map(str, r["seeds"]))
            if d["id"] == "arm":
                seed_label += f"（{r['tasks']}/6 项任务）"
            append_row(out, [SHORT[family], d["label"], "、".join(vals), seed_label,
                             f"{r['width'] or '待核'}／{r['inner'] or '待核'}", r["parameters"] or "待核",
                             SOURCE_LABEL[r["source"]]])
    out += ["", "## 视觉流同预算对照", "",
            "标准 CIFAR-10 使用 50,000 张训练图和 10,000 张测试图。每张图按光栅顺序切成 64 个四乘四彩色块。"
            "各模型共享 48 维线性块嵌入协议与最后 16 拍的均值分类头。训练使用反射填充裁剪、水平翻转及通道标准化，"
            "测试使用标准化。全部架构采用 30 轮、批量 256、AdamW、0.001 初始学习率、0.05 权重衰减及余弦退火。"
            "八代半和九代在前 5% 优化器更新内逐步抬升学习率。总参数允许偏离 300,000 上下各 5%。"]
    table(out, ["架构", "总参数量", "种子 0 准确率／秒", "种子 1 准确率／秒", "种子 2 准确率／秒",
                "三种子均值 ± 样本标准差"])
    for key in VISION_MODELS:
        family = "NeuroGraph v5" if key == V5 else key
        row = vision.get(family, {})
        records = {r["seed"]: r for r in row.get("records", [])}
        values = [f"{records[s]['top1']:.2%}／{records[s]['elapsed_seconds']:.1f}" if s in records else "待测"
                  for s in spec["seeds"]]
        combined = (pm(*average([records[s]["top1"] for s in spec["seeds"]]), scale=100) + "%"
                    if sorted(records) == spec["seeds"] else "待测")
        append_row(out, [SHORT[key], row.get("parameters", "待测"), *values, combined])
    if data["vision"].get("arm64"):
        closure = data["vision"]["arm64"]
        errors = "、".join(f"{label} {measurement['max_abs_diff']:.3g}" if measurement["max_abs_diff"] is not None
                           else f"{label} 非有限" for label, measurement in
                           (("真实图块", closure["replays"]["test_patches"]), ("压力带", closure["replays"]["stress"])))
        out += ["", f"视觉五代种子 0 回放最大误差为{errors}。"
                f"堆分配为{'零' if closure['zero_heap_allocation'] else '非零'}，单拍第 99 百分位 "
                f"{closure['latency']['p99_us']:.1f} 微秒。"]
    out += [
        "", "## 端侧与证据", "",
        "第八维要求全部实测任务的真实测试流逐拍最大误差严格小于 0.00001，"
        "且 200,000 拍内 C++ 与 C 堆分配调用各为零。九代、八代半、八代、七代、六代和五代半均采用六项任务种子 0。"
        "各项得分取本机绑核的第 50、95、99 百分位延迟和静态内存的加权分，再作任务等权平均。"
        "无标定高斯压力带保留独立诊断标。历史五代原生计分覆盖符号跟踪和视觉流。"
        "实板控制周期、截止时间与尾延迟预算待定。",
        "",
        f"历史端侧运行时审计状态为{'通过' if data['edge']['status'] == 'passed' else '待核'}。"
        f"硅基税配对实验通过 {data['silicon']['export_replays_passing']}/{data['silicon']['completed_export_replays']} 组存档导出回放。",
    ]
    for source, label in (("v9", "九代"), ("v85", "八代半"), ("v8", "八代"), ("v7", "七代"), ("v6", "六代"), ("v55", "五代半")):
        if case_rows := data[source].get("arm64", {}).get("cases", {}):
            out += ["", f"### {label}真实回放与压力带", ""]
            native_table(out, spec, case_rows)
    historic = data["stage"].get("tasks", {}).get("A4", {}).get("records", [])
    if any("verification" in row for row in historic):
        out += ["", "### 五代存档压力带诊断标"]
        table(out, ["任务", "种子", "真实流最大误差", "压力带最大误差", "压力带诊断标"])
        prior = [("A4", row["seed"], row["verification"]) for row in historic if "verification" in row]
        if data["vision"].get("arm64"):
            prior.append(("视觉流", 0, data["vision"]["arm64"]))
        for task, seed, row in prior:
            stress = row["replays"]["stress"]
            real = [v["max_abs_diff"] for k, v in row["replays"].items() if k != "stress"]
            append_row(out, [task, seed, f"{max(real):.3g}" if all(v is not None for v in real) else "非有限",
                             f"{stress['max_abs_diff']:.3g}" if stress["max_abs_diff"] is not None else "非有限",
                             "合格" if stress["passes"] else "超差"])
    out += ["", "数据源与协议校验值", ""]
    for key, path in {"spec": HERE / "spec.json", **SOURCES}.items():
        if path.exists():
            link = path.name if path.parent == HERE else f"../runs/{path.relative_to(RUNS).as_posix()}"
            label = "评测协议" if key == "spec" else SOURCE_LABEL[key]
            out.append(f"- [{label}]({link}) {sha256(path.read_bytes()).hexdigest()}")
    for folder, label in ((V9_RUN, "九代"), (V85_RUN, "八代半"), (V8_RUN, "八代"), (V7_RUN, "七代"), (V6_RUN, "六代"), (V55_RUN, "五代半")):
        for path in sorted(folder.glob("*.json")):
            out.append(f"- [{label}证据 {path.stem}](../runs/{path.relative_to(RUNS).as_posix()}) "
                       f"{sha256(path.read_bytes()).hexdigest()}")
    write_text(HERE / "README.md", out)


def native_table(out, spec, cases):
    gate = spec["rk3588_binary_gate"]
    table(out, ["任务", "回放拍数", "真实流最大误差", "压力带诊断标", "堆分配", "中位／第 95／第 99 百分位（微秒）", "静态千字节", "门禁"])
    for name, row in cases.items():
        errors = [r["max_abs_diff"] for r in row["replays"].values()]
        peak = max(errors) if all(v is not None for v in errors) else None
        stress = row["stress_diagnostic"]
        latency, heap = row["latency"], row["allocation"]
        passed = native_gate(gate, row, gate["required_replays"][name])
        error_label = f"{peak:.3g}" if peak is not None else "非有限"
        stress_label = f"{stress['max_abs_diff']:.3g}" if stress["max_abs_diff"] is not None else "非有限"
        append_row(out, [TASK_LABEL.get(name, name), sum(r["ticks"] for r in row["replays"].values()), error_label,
                         f"{stress_label}（{'合格' if stress['passes'] else '超差'}）",
                         f"{heap['step_new']}/{heap['step_c']}",
                         "／".join(f"{latency[k]:.3f}" for k in ("p50_us", "p95_us", "p99_us")),
                         f"{latency['sizeof_bytes'] / 1024:.1f}", "通过" if passed else "失败"])


def v55_markdown(spec, data, cards, summary):
    run = data["v55"]
    dims = spec["dimensions"]
    supervised = [d["task"] for d in dims[:6]]
    count = sum(len(run.get(name, {}).get("records", [])) for name in supervised)
    cases = run.get("arm64", {}).get("cases", {})
    current = summary[V55]
    full = sorted((f for f, r in summary.items() if r["measured"] == len(dims)),
                  key=lambda f: -summary[f]["geometric"])
    rank = f"八维几何均值 {current['geometric']:.2f}，排名第 {full.index(V55) + 1}。" if V55 in full else "八维名次待定。"
    parity = run.get("Parity", {}).get("gate_passes")
    tour = run.get("tour", {}).get("status")
    out = [
        "# 神经图五代半全预算评测", "",
        f"**六项任务已完成 {count}/18 个训练单元，已计分 {current['measured']}/8 维。** {rank}",
        f"种子 0 奇偶门禁{'通过' if parity is True else '失败' if parity is False else '待测'}。"
        f"本机端侧回放完成 {len(cases)}/6 项。RK3588 实板验收待完成。",
    ]
    for dim, task, metric in (("a4", "A4", "L128"), ("ett", "ETTm1-H96", "sensor_stress"),
                              ("vision", "Patch-CIFAR-10", "top1"),
                              ("mqar", "MQAR-256", "L512"), ("speech", "SpeechCommands-v2", "noise_5db")):
        row = cards[V55].get(dim, {})
        if row.get("seeds") != spec["seeds"]:
            continue
        value = row["values"][metric][0]
        caption = next(m["name"] for d in dims if d["id"] == dim for m in d["metrics"] if m["key"] == metric)
        line = f"{task} {caption}为 {value:.5f}。" if dim == "ett" else f"{task} {caption}为 {value:.2%}。"
        baseline = cards[V5].get(dim) or cards[V4].get(dim)
        if baseline and metric in baseline["values"]:
            age = "五代" if dim in cards[V5] else "四代"
            old_value = baseline["values"][metric][0]
            line += f"{age}存档为 {old_value:.5f}。" if dim == "ett" else f"{age}存档为 {old_value:.2%}。"
        out.append(line)
    if tour == "below_threshold":
        outcome = run["LunarLander-v3"]["metrics"]["nominal"]["mean"]
        out.append(f"月面着陆名义均值 {outcome:.2f}，低于 165 分，巡游未触发。")
    if cases:
        gate = spec["rk3588_binary_gate"]
        passed = sum(native_gate(gate, row, gate["required_replays"][task]) for task, row in cases.items())
        out.append(f"真实回放和零堆分配联合门禁通过 {passed}/{len(cases)} 项。")
    out += ["", "## 六项全预算结果"]
    labels = {
        "L32": "长度 32", "L64": "长度 64", "L128": "长度 128", "L256": "长度 256", "L512": "长度 512",
        "clean": "干净", "noise_5db": "五分贝噪声", "time_dropout": "时间缺测",
        "sensor_stress": "传感器压力", "nominal": "名义", "sensor_faults": "传感器故障",
        "heavy_wind": "强风", "composite": "复合",
    }
    table(out, ["任务", "种子", "柱宽／前馈宽", "参数量", "任务指标", "耗时（秒）", "所选执行柱数／环内柱数"])
    for name in supervised:
        group = run.get(name, {})
        metric = "mse" if name == "ETTm1-H96" else "return" if name == "LunarLander-v3" else "accuracy"

        def format_metrics(values):
            return "、".join(f"{labels[key]} {number(v[metric], 5) if metric == 'mse' else number(v[metric]) if metric == 'return' else f'{v[metric]:.2%}'}"
                            for key, v in values.items())

        for row in group.get("records", []):
            cost = row["selected_backbone_cost"]
            append_row(out, [name, row["seed"], f"{row['width']}／{row['inner']}", f"{row['parameters']:,}",
                             format_metrics(row["test"]), number(row["elapsed_seconds"], 1),
                             f"{cost['active_blocks']}／{cost['feedback_scc_blocks']}"])
        if group.get("status") == "complete":
            values = "、".join(f"{labels[key]} {pm(v['mean'], v['sample_sd'], 5 if metric == 'mse' else 2, 100 if metric == 'accuracy' else 1)}"
                               + ("%" if metric == "accuracy" else "") for key, v in group["metrics"].items())
            append_row(out, [name, "均值 ± 样本标准差", "同上", "同上", values, "各种子见上", "各种子见上"])
        elif not group.get("records"):
            append_row(out, [name, "0、1、2", "待测", "待测", "待测", "待测", "待测"])
    out += ["", "训练在本机 ARM64 WSL2 与单张 NVIDIA RTX Spark N1X 上串行运行。"
            "符号跟踪使用 1,200 步，键值联想使用 5,000 步，时序任务采用最多 20 轮和四轮验证早停，"
            "视觉使用原基准 30 轮配方，语音使用全量 25 轮，闭环为 513 个采样更新、每种子 1,050,624 次状态转移。"
            "每项任务保留种子独立记录和检查点校验值。"]
    plasticity = [row["plasticity_events"] for name in supervised for row in run.get(name, {}).get("records", [])
                  if "plasticity_events" in row]
    if plasticity:
        grew, edges, columns = (sum(row.get(key, 0) for row in plasticity)
                                for key in ("sprout", "edge_apoptosis", "column_apoptosis"))
        out.append(f"已完成的监督训练记录新增边 {grew} 条、退役边 {edges} 条、退役柱 {columns} 个。")
    comparable = run.get("Patch-CIFAR-10", {}).get("records", [])
    baseline = data["vision"].get("families", {}).get("NeuroGraph v5", {}).get("records", [])
    if len(comparable) == len(baseline) == 3:
        ratio = mean(r["elapsed_seconds"] for r in baseline) / mean(r["elapsed_seconds"] for r in comparable)
        out.append(f"视觉五代存档与五代半的全流程耗时比为 {ratio:.2f} 倍。该值覆盖训练和评估。")
    forward = run.get("arm64", {}).get("vision_forward_comparison", {})
    if forward.get("status") == "complete":
        old, new = (forward["results"][tag] for tag in ("v5", "v55"))
        out.append(f"同一卡、同一批 {forward['batch']} 张真实图、种子 0 的 GPU 前向中位耗时为"
                   f"五代 {old['p50_ms']:.3f} 毫秒、五代半 {new['p50_ms']:.3f} 毫秒，"
                   f"加速 {forward['median_speedup']:.2f} 倍。环内柱数分别为 {old['cyclic_columns']} 和 {new['cyclic_columns']}。")
    out += ["", "## 闭环控制与巡游"]
    guarded = run.get("LunarLander-v3", {}).get("guarded", {})
    if guarded:
        table(out, ["工况", "五代半裸测", "五代半守卫", "存档运动核心守卫"])
        archived = data["control"]["control"]["NeuroGraphMotorCore"]["guarded"]
        for name, guard_value in guarded.items():
            raw = run["LunarLander-v3"]["metrics"][name]
            old = archived[name]
            append_row(out, [labels[name], pm(raw["mean"], raw["sample_sd"]),
                             pm(guard_value["mean"], guard_value["sample_sd"]), pm(old["mean"], old["sample_sd"])])
    messages = {"below_threshold": "三种子名义均值低于 165，按约定巡游未触发。",
                "eligible": "名义均值达到 165，连续巡游在运行。", "complete": "两组巡游各完成三个种子。"}
    out += ["", messages.get(tour, "巡游等候名义三种子均值。")]
    if tour == "complete":
        card = cards[V55]["tour"]
        out += ["", f"标准巡游四工况宏均值 {pm(*card['values']['standard'])}。"
                f"未见复合工况零样本回报 {pm(*card['values']['composition'])}。"]
    out += ["", "## 端侧执行与部署边界", ""]
    if cases:
        native_table(out, spec, cases)
    else:
        out.append("六份种子 0 原生回放待测。")
    out += ["", "实现复用 C++20 NEON 运行时与 NGV4FP32 布局。五项监督任务校验 FP32 骨干读出，"
            "其中符号跟踪和键值联想使用正式测试生成器。闭环用模拟器轨迹校验从原始八维观测到四项动作分数和价值的全策略。"
            "Python 负责开发机训练、数据整理、导出和参考值生成。",
            "正式部署范围、控制周期、截止时间、功耗温升限值和最坏执行时间待定。宿主机的 10,000 拍单核百分位为可复现实测基线。"
            "原始逐拍记录和环境信息见端侧证据。", "", "## 结构与参数口径", "",
            "监督模型从第零步起启用四柱，卷积四抽头初值按旧到新为 0.01、0.02、0.04、0.93。"
            "两条流间桥接使用独立调制。离线自组织可重连和凋亡，图边保持零延迟且禁止增量柱自环。"
            "闭环训练固定两柱和同拍增量柱到门控循环柱的桥接。全幅编码残差进入策略头和价值头，内部偏置沿用列原生初始化。",
            "符号跟踪 56／112 实际为 150,324 参数，所用总榜下限为标称 168,000 的 89%。"
            "原生静态内存按模板运行时对象大小计量。", "", "## 复现", "",
            "在本机 WSL2 下从本目录运行下列命令。训练及端侧结果支持按任务恢复。"
            "检查点、原始采样和可执行文件存放在仓库根目录的本地缓存。", "", "```bash",
            "bash local.sh", "bash local.sh native", "bash local.sh report", "```", "", "## 实测证据", ""]
    for path in sorted(V55_RUN.glob("*.json")):
        out.append(f"- [{path.stem} 证据]({path.name})")
    write_text(V55_RUN / "README.md", out)


def v85_markdown(spec, data, cards, summary):
    run, scored, result = data["v85"], cards[V85], summary[V85]
    dimensions = spec["dimensions"]
    full = sorted((f for f, row in summary.items() if row["measured"] == len(dimensions)),
                  key=lambda f: -summary[f]["geometric"])
    rank = (f"几何均值 {number(result['geometric'])} 分，八维总榜{rank_label(full, summary, V85)}。"
            if V85 in full else "八维总榜名次待定。")
    if V85 in full:
        achieved = "达到" if result["geometric"] >= 80 else "低于"
        rank += f"实测成绩{achieved} 80 分目标。八代同榜为 {number(summary[V8]['geometric'])} 分。"
    primary_tasks = [dim["task"] for dim in dimensions if dim["id"] not in ("tour", "arm")]
    completed = sum(len(run.get(task, {}).get("records", [])) for task in primary_tasks)
    parity = run.get("Parity", {})
    parity_label = {True: "通过，全部测试长度准确率 100%", False: "失败"}.get(parity.get("gate_passes"), "待测")
    greens = sum(row.get("score") is not None and row["score"] > 0 for row in scored.values())
    out = [f"# {V85} 全预算评测", "",
           f"**已计分 {result['measured']}/8 维，已完成 {completed}/18 个训练单元。** "
            f"{greens}/8 维得分大于零。{rank}奇偶校验种子 0 门禁{parity_label}。",
           "RK3588 实板验收待完成。"]
    comparisons = (("A4", "L128", "A4 长度 128 准确率", True),
                   ("MQAR-256", "L512", "MQAR 长度 512 外推准确率", True),
                   ("LunarLander-v3", "nominal", "月面着陆名义回报", False))
    for task, regime, label, accuracy in comparisons:
        if run.get(task, {}).get("status") == "complete":
            previous = data["v8"][task]["metrics"][regime]["by_seed"]
            current = run[task]["metrics"][regime]["by_seed"]
            formatted = ["／".join(f"{v:.2%}" if accuracy else f"{v:.2f}" for v in values)
                         for values in (previous, current)]
            out.append(f"{label}按种子 0／1／2 排列，八代为 {formatted[0]}，八代半为 {formatted[1]}。")
    pruning = run.get("pruning", {}).get("cases", {})
    if run.get("pruning", {}).get("status") == "complete":
        audits = [row for rows in pruning.values() for row in rows.values()]
        branches = sum(len(row["branch_deaths"]) for row in audits)
        feedback = sum(len(row["delayed_edge_deaths"]) for row in audits)
        acyclic = sum(all(not group["cyclic"] for group in row["selected_topology"]["components"])
                      for task in pruning for row in run[task]["records"])
        out.append(f"监督训练共关闭 {branches} 条支路，记录 {feedback} 次延迟反馈边退役。"
                   f"计分检查点有 {acyclic}/{len(audits)} 个无环。")
    if scored.get("arm", {}).get("gate") is False:
        out.append("端侧门禁未全部通过，第八维按协议记零分，几何均值为零。")
    out += ["", "## 八维成绩"]
    table(out, ["维度", "原始指标均值 ± 样本标准差", "得分", "该维名次"])
    for dim in dimensions:
        key = dim["id"]
        row = scored.get(key, {})
        score = row.get("score")
        metrics = []
        for metric in dim["metrics"]:
            if metric["key"] in row.get("values", {}):
                acc = "准确率" in metric["name"]
                val = pm(*row["values"][metric["key"]], places=4 if key == "ett" else 2,
                         scale=100 if acc else 1)
                metrics.append(f"{metric['name']} {val}" + ("%" if acc else ""))
        other = [entries.get(key, {}).get("score") for entries in cards.values()]
        rank = (f"{1 + sum(s > score for s in other if s is not None)}/{sum(s is not None for s in other)}"
                if score is not None else "待定")
        append_row(out, [dim["name"], "、".join(metrics) or "待测", number(score, 2), rank])

    out += ["", "## 六项任务与奇偶门禁", ""]
    table(out, ["任务", "种子", "柱宽／前馈宽", "总参数", "测试工况与实测结果", "训练及评估秒数",
                "计分图 执行柱／门控循环／增量／环内柱", "训练终图 执行柱／门控循环／增量／环内柱",
                "支路实际关闭次数", "延迟反馈边退役次数", "计分图 初始反馈边存续"])
    labels = {"clean": "干净", "sensor_stress": "传感器压力", "nominal": "名义", "sensor_faults": "传感器故障",
              "heavy_wind": "强风", "composite": "复合", "noise_5db": "5 分贝", "time_dropout": "时间缺测"}
    tasks = ("LunarLander-v3", "A4", "Parity", "ETTm1-H96", "Patch-CIFAR-10", "MQAR-256", "SpeechCommands-v2")
    for task in tasks:
        rows = seed_rows(run.get(task, {}).get("records", []))
        for row in rows:
            values = []
            for key, scores in row["test"].items():
                label = labels.get(key, key)
                if task == "LunarLander-v3":
                    guarded = row.get("guard", {}).get("regimes", {}).get(key, {}).get("mean")
                    val = f"{scores['return']:.2f}（守卫 {number(guarded)}）"
                elif task == "ETTm1-H96":
                    val = f"均方误差 {scores['mse']:.5f}"
                    if "mae" in scores:
                        val += f"、平均绝对误差 {scores['mae']:.5f}"
                else:
                    val = f"{scores['accuracy']:.2%}"
                values.append(f"{label} {val}")
            selected, terminal = row["selected_topology"], row["terminal_topology"]
            feedback = any(e["src"] == 3 and e["dst"] == 1 and e["admission"] > 0 for e in selected["edges"])
            audit = pruning.get(task, {}).get(str(row["seed"]))
            feedback_deaths = len(audit["delayed_edge_deaths"]) if audit is not None else "待核"
            append_row(out, [task, row["seed"], f"{row['width']}／{row['inner']}", f"{row['parameters']:,}",
                             "，".join(values), number(row["elapsed_seconds"], 1),
                             topology_counts(selected), topology_counts(terminal),
                             row.get("plasticity_events", {}).get("branch_death", 0),
                             "—" if task == "LunarLander-v3" else feedback_deaths,
                             "—" if task == "LunarLander-v3" else "存续" if feedback else "已剪除"])
        if not rows:
            append_row(out, [task, "待测", *("—",) * 9])
    out += ["", "训练在本机 WSL2 ARM64 与单张 RTX Spark N1X 上依次执行。"
            "监督骨干从四根规范柱和 C3→C1 的一拍反馈起步，初始反馈调制为 0.15。"
            "监督损失加入系数 0.001 的反馈调制绝对值惩罚。反馈边通过记忆曲线评估，调制绝对值低于 0.01 时停止积累效用。",
            "支路按柱内梯度贡献占比和相对乘加及字节成本计算效用。效用持续低于 0.18 时进入记忆曲线的退役流程，"
            "支路门平滑降至零后停算，每柱保留至少一条支路。环内柱计数以导出拓扑的强连通分量为准。",
            "延迟反馈边按实际退役事件计数。同一条边重新生长后再次退役，按两次事件记录。",
            "监督训练前 5% 的计划优化器更新使用线性学习率预热。后续沿用原配方的余弦退火，符号跟踪沿用原配方的恒定学习率。",
            "时序预测沿用完整配方的 20 轮预算上限和连续 4 轮未改善的验证早停。",
            "语音配置的 ±5% 检查以 460,000 参数为参照。总榜沿用存档的 475,000 标称量及其预算区间。",
            "运动核心采用固定无环基底链 IN→C0→C1→OUT，三条边的增益冻结为 1.0。"
            "柱宽 44、前馈宽 72，参数量 64,783，符合 62,500 参数的上下 5% 预算。",
            "", "## 持续巡游与零样本组合", "",
            "全部运动核心种子执行四工况标准巡游和三工况组合训练。复合工况在组合套件中仅评估。"]
    tour_rows = run.get("tour", {})
    if any(tour_rows.get(key) for key in ("standard", "composition")):
        table(out, ["套件", "种子", "无守卫非负最小二乘回报 R0／R1／R2／R3",
                    "零跳变招募数", "更新／优化器冻结检查", "固定主干"])
        for suite, label in (("standard", "标准巡游"), ("composition", "零样本组合")):
            for row in tour_rows.get(suite, {}).get("records", []):
                recruited = [e for e in row["events"] if e["event"][1] == "recruit"]
                append_row(out, [label, row["training_seed"],
                                 "／".join(number(r["mean"]) for r in row["returned"]["nnls"]),
                                 sum(e["birth_bitwise"] and e["birth_max_abs"] == 0 for e in recruited),
                                 f"{row['ppo_update_freeze_checks']}／{row['optimizer_step_freeze_checks']}",
                                 "通过" if row["all_freeze_checks_passed"] else "失败"])
    else:
        out += ["", "巡游证据待生成。"]
    out += ["", "## ARM64 C++20 NEON 单核验证", ""]
    cases = run.get("arm64", {}).get("cases", {})
    if cases:
        gate = spec["rk3588_binary_gate"]
        passed = sum(native_gate(gate, row, gate["required_replays"][task]) for task, row in cases.items())
        out += [f"已回放 {len(cases)}/6 项，真实流和零堆联合门禁通过 {passed}/{len(cases)} 项。", ""]
        native_table(out, spec, cases)
        comparisons = [(task, row) for task, row in cases.items() if row["pruning_timing"]["measured"]]
        if comparisons:
            out += ["", "支路停算对照使用同一二进制、绑核与真实输入。基线保持支路门为零并执行对应内核。"]
            table(out, ["任务", "停算支路数", "停算前后最大输出差", "基线第 50／95／99 百分位（微秒）",
                        "停算后第 50／95／99 百分位（微秒）"])
            for task, row in comparisons:
                comparison = row["pruning_timing"]
                keys = ("p50_us", "p95_us", "p99_us")
                error = comparison["output_max_abs_diff"]
                diagnostic = "非有限" if error is None else f"{error:.3g}"
                append_row(out, [task, len(comparison["skipped_branches"]),
                                 f"{diagnostic}（{'合格' if comparison['output_comparison_passes'] else '超差'}）",
                                 "／".join(number(comparison["baseline_latency"][key], 3) for key in keys),
                                 "／".join(number(row["latency"][key], 3) for key in keys)])
        paired_latency_table(out, cases)
    else:
        out += ["种子 0 导出与单核回放证据待生成。"]
    out += ["", "NGV4FP32 规范柱扩展的五项监督回放覆盖骨干逐拍读出。运动核心覆盖八维观测编码、骨干、完整残差、"
            "四项策略输出和价值。训练、数据准备和导出在开发机执行。六项均使用真实测试流，"
            "并独立记录高斯压力带。单核采样含计时开销，延迟取最近秩百分位。运行时静态大小按固定容量模板的对象大小计。"
            "控制周期、截止时间、功耗温升限值和最坏执行时间待确定。"
            "RK3588 实板验收待完成。",
            "", "## 复现", "", "```bash", "bash local.sh pipeline", "```",
            "", "训练结果按种子落盘。检查点、原始逐拍回放和计时数据位于仓库根目录的本地缓存。",
            "", "## 实测证据", ""]
    out += [f"- [{path.stem}]({path.name})" for path in sorted(V85_RUN.glob("*.json"))]
    write_text(V85_RUN / "README.md", out)


def topology_counts(graph):
    columns = len(graph["scheduled"])
    branches = graph["active_branches"]
    cyclic = sum(len(group["slots"]) for group in graph["components"] if group["cyclic"])
    return f"{columns}／{branches['gru']}／{branches['delta']}／{cyclic}"


def v9_markdown(spec, data, cards, summary):
    run, current = data["v9"], summary[V9]
    full = [f for f, row in summary.items() if row["measured"] == 8]
    trained = sum(len(run.get(t, {}).get("records", [])) for t in TASK_LABEL if t != "Parity")
    parity = run.get("Parity", {}).get("gate_passes")
    parity_status = {True: "通过，全部测试长度均为 100%", False: "失败", None: "待测"}[parity]
    cases = run.get("arm64", {}).get("cases", {})
    gate = spec["rk3588_binary_gate"]
    native_passes = sum(native_gate(gate, row, gate["required_replays"][task]) for task, row in cases.items())
    if V9 in full:
        geometric = current["geometric"]
        status = "达到" if geometric >= 80 else "低于"
        headline = f"几何均值 {geometric:.2f} 分，八维总榜{rank_label(full, summary, V9)}，{status} 80 分目标。"
    else:
        headline = "八维总分与 80 分目标待完整证据。"
    out = ["# 九代发育关键期与反馈环退役", "",
           f"**已计分 {current['measured']}/8 维，正式训练完成 {trained}/18 个单元。** {headline}",
           f"奇偶校验种子 0 门禁{parity_status}。本机单核回放通过 {native_passes}/6 项，已测 {len(cases)}/6 项。",
           "RK3588 实板验收待完成。", "", "## 八维成绩和逐维对照"]
    table(out, ["维度", "九代原始指标均值 ± 样本标准差", "八代得分", "八代半得分", "九代得分", "相对八代半分差"])
    for dim in spec["dimensions"]:
        key = dim["id"]
        row = cards[V9].get(key, {})
        scores = [cards[f].get(key, {}).get("score") for f in (V8, V85, V9)]
        diff = f"{scores[2] - scores[1]:+.2f}" if scores[2] is not None else "待测"
        metrics = []
        for metric in dim["metrics"]:
            if metric["key"] in row.get("values", {}):
                accuracy = "准确率" in metric["name"]
                value = pm(*row["values"][metric["key"]], places=4 if key == "ett" else 2, scale=100 if accuracy else 1)
                metrics.append(f"{metric['name']} {value}" + ("%" if accuracy else ""))
        append_row(out, [dim["name"], "、".join(metrics) or "待测", *map(number, scores), diff])
    geometric = [summary[f]["geometric"] if f in full else None for f in (V8, V85, V9)]
    diff = f"{geometric[2] - geometric[1]:+.2f}" if geometric[2] is not None else "待测"
    append_row(out, ["八维几何均值", "—", *map(number, geometric), diff])

    out += ["", "## 支路与反馈环的逐种子分化", "",
            "表内拓扑按执行柱数／门控循环支路数／增量支路数／环内柱数显示。环内柱数来自强连通分量。"
            "计分图由原验证集规则选择，训练终图记录实际完成训练时的拓扑。"]
    table(out, ["任务", "种子", "八代半计分图", "九代计分图", "九代训练终图", "九代初始反馈边存续",
                "九代实测指标", "八代半／九代训练及评估秒数"])
    selected_acyclic = total_supervised = 0
    labels = {"clean": "干净", "sensor_stress": "传感器压力", "noise_5db": "五分贝噪声",
              "time_dropout": "时间缺测", "nominal": "名义回报"}
    for task, label in TASK_LABEL.items():
        rows = {r["seed"]: r for r in run.get(task, {}).get("records", [])}
        old_rows = {r["seed"]: r for r in data["v85"][task]["records"]}
        for seed in ([0] if task == "Parity" else spec["seeds"]):
            old = old_rows[seed]
            old_graph = topology_counts(old["selected_topology"])
            row = rows.get(seed)
            if row is None:
                append_row(out, [label, seed, old_graph, *(["待测"] * 4), f"{old['elapsed_seconds']:.1f}／待测"])
                continue
            graph = row["selected_topology"]
            initial = "—"
            if task != "LunarLander-v3":
                initial = "存续" if any(e["src"] == 3 and e["dst"] == 1 for e in graph["edges"]) else "已移除"
                selected_acyclic += all(not group["cyclic"] for group in graph["components"])
                total_supervised += 1
            metric = {"ETTm1-H96": "mse", "LunarLander-v3": "return"}.get(task, "accuracy")
            format_spec = {"mse": ".4f", "return": ".2f", "accuracy": ".2%"}[metric]
            keys = ("nominal",) if task == "LunarLander-v3" else row["test"]
            values = "、".join(f"{labels.get(k, k.replace('L', '长度 '))} {row['test'][k][metric]:{format_spec}}"
                              for k in keys)
            append_row(out, [label, seed, old_graph, topology_counts(graph), topology_counts(row["terminal_topology"]),
                             initial, values, f"{old['elapsed_seconds']:.1f}／{row['elapsed_seconds']:.1f}"])
    if total_supervised:
        out += ["", f"已选监督检查点中，{selected_acyclic}/{total_supervised} 个图的环内柱数为零。"]
    pruning = run.get("pruning", {})
    if pruning.get("status") == "complete":
        events = [e for rows in pruning["cases"].values() for row in rows.values() for e in row["events"]]
        branch_deaths = sum(e["kind"] == "branch_death" for e in events)
        feedback_deaths = [e for e in events if e["kind"] == "edge_apoptosis"]
        initial_deaths = sum((e["src"], e["dst"]) == (3, 1) for e in feedback_deaths)
        out.append(f"监督训练关闭 {branch_deaths} 条支路，记录 {len(feedback_deaths)} 次延迟反馈边退役，"
                   f"其中 {initial_deaths} 次发生在初始反馈边的连接位置。")
        retained = [e for rows in pruning["cases"].values() for e in rows.values()
                    if e["terminal_initial_feedback_curve"] is not None and e["selected_apical_strength"][1] < .03]
        if retained:
            out.append(f"训练终图中仍保留初始反馈位置、且计分图对应调制幅度低于 0.03 的监督种子有 {len(retained)} 个。"
                       "剪枝证据保留这些边在末次观测时的记忆曲线。")

    out += ["", "## 假说与验收结果"]
    table(out, ["实测目标", "满足目标的种子数", "已测种子数"])

    def no_loops(row):
        return all(not g["cyclic"] for g in row["selected_topology"]["components"])

    def branch_count(row):
        return row["selected_topology"]["active_branches"]["delta"]

    def initial_feedback_preserved(row):
        graph = row["selected_topology"]
        return (any(e["src"] == 3 and e["dst"] == 1 for e in graph["edges"])
                and sum(len(g["slots"]) for g in graph["components"] if g["cyclic"]) == 3
                and 3 <= branch_count(row) <= 4)

    hypotheses = (
        ("MQAR-256", "键值联想长度 512 准确率至少 95%，增量支路至少两条",
         lambda r: r["test"]["L512"]["accuracy"] >= .95 and branch_count(r) >= 2),
        ("Patch-CIFAR-10", "二维视觉准确率至少 79%，零增量支路，零环内柱",
         lambda r: r["top1"] >= .79 and branch_count(r) == 0 and no_loops(r)),
        ("ETTm1-H96", "物理时序干净均方误差至多 0.395，零增量支路，零环内柱",
         lambda r: r["test"]["clean"]["mse"] <= .395 and branch_count(r) == 0 and no_loops(r)),
        ("A4", "四元素交错群全部测试长度准确率 100%", lambda r: all(v["accuracy"] == 1. for v in r["test"].values())),
        ("A4", "四元素交错群保留初始反馈、三个环内柱和三至四条增量支路", initial_feedback_preserved),
        ("SpeechCommands-v2", "干净语音准确率至少 95%", lambda r: r["test"]["clean"]["accuracy"] >= .95),
        ("SpeechCommands-v2", "语音保留初始反馈、三个环内柱和三至四条增量支路", initial_feedback_preserved),
    )
    for task, target, passes in hypotheses:
        rows = run.get(task, {}).get("records", [])
        append_row(out, [target, f"{sum(map(passes, rows))}/3", f"{len(rows)}/3"])

    if run.get("tour", {}).get("status") == "complete":
        out += ["", "## 固定运动策略复现"]
        table(out, ["指标", "八代半均值", "九代均值", "变化"])
        for dimension in ("lunar", "tour"):
            old, new = (cards[f][dimension]["values"] for f in (V85, V9))
            dim = next(d for d in spec["dimensions"] if d["id"] == dimension)
            for metric in dim["metrics"]:
                key = metric["key"]
                append_row(out, [metric["name"], number(old[key][0]), number(new[key][0]),
                                 f"{new[key][0] - old[key][0]:+.2f}"])
    if cases:
        out += ["", "## 单核回放与同机配对", "",
                "配对计时共用任务输入带、固定核心、编译产物和百分位统计，各代使用本代种子 0 的检查点。"
                "既有 C++20 运行时用于 ARM64 WSL2 主机回放。"]
        native_table(out, spec, cases)
        table(out, ["任务", "八代第 50／95／99 百分位（微秒）", "八代半第 50／95／99 百分位（微秒）",
                    "九代第 50／95／99 百分位（微秒）", "九代中位延迟相对八代半变化"])
        for task, row in cases.items():
            previous = row["v85_paired"].get("latency")
            timings = (row["v8_paired"].get("latency"), previous, row["latency"])
            quantiles = ["／".join(number(t[k], 3) for k in ("p50_us", "p95_us", "p99_us")) if t else "待测"
                         for t in timings]
            diff = f"{row['latency']['p50_us'] / previous['p50_us'] - 1:+.1%}" if previous else "待测"
            append_row(out, [TASK_LABEL[task], *quantiles, diff])
        if gpu_pairs := {task: row["gpu_training_pair"] for task, row in cases.items() if "gpu_training_pair" in row}:
            out += ["", "## 图形处理器骨干训练步配对", "",
                    "两个检查点共用固定随机输入、混合精度、CUDA 图和计时方法。训练步含前向、反向与优化器更新。"
                    "表格使用 12 个样本的中位数。比较包含两代计分检查点的实际拓扑差异。"]
            table(out, ["任务", "九代环内柱数", "八代半毫秒", "九代毫秒", "八代半／九代耗时比"])
            for task, pair in gpu_pairs.items():
                if pair["measured"]:
                    append_row(out, [TASK_LABEL[task], pair["cycle_columns"], number(pair["v85"]["median_ms"], 3),
                                     number(pair["v9"]["median_ms"], 3), number(pair["speedup"])])
                else:
                    append_row(out, [TASK_LABEL[task], "待测", "待测", "待测", "本机八代半检查点缺失"])

    out += ["", "## 配方与复现", "",
            "监督任务从四根规范柱和一拍反馈起步，反馈初始调制为 0.15，前 5% 计划优化器步线性预热。"
            "前 35% 步持续观测效用并允许生长，禁止支路、边和整柱开始淡出。关键期结束后，"
            "支路按柱内梯度贡献占比及乘加与字节成本竞争，效用门槛为 0.14。",
            "监督目标的调制绝对值惩罚系数为 0.004。关键期结束后，目的柱有效调制幅度低于 0.03 时，"
            "所有入向延迟反馈边的观测效用记零。原始和后生边共用记忆曲线、淡出和连通性检查。"
            "已巩固的边仍需等记忆保留率降到原退役门槛。训练达到约 82% 时冻结拓扑。",
            "零环图按整段序列调度，运行活跃的门控循环与增量支路。有环组按拍推进。"
            "键值联想在初始有环形状的 64 样本批量使用 FastCore，观测步和重连后的图沿用原路径。"
            "语音完整训练批量为 128，沿用已验证的 CUDA 图路径。"
            "表中训练耗时包含各自配方的训练、编译与评估。",
            "月面着陆与持续适应重新训练和评估三个种子，固定基底链增益冻结为 1.0。"
            "监督任务完成计划优化器步数。八代半的时序任务在第 6 轮早停，九代跑满 20 轮以覆盖成熟剪枝期。"
            "时序的计分检查点仍按验证集最小均方误差选取。",
            "", "在本机 WSL2 的工作树根目录执行下列命令。按原命令重新启动会从开发缓存恢复。", "", "```bash",
            "bash 算法/脑区网络研究/runs/neurograph_v9/local.sh pipeline", "```", "", "## 实测证据", ""]
    evidence_labels = TASK_LABEL | {"arm64": "单核回放与计时", "pruning": "关键期与剪枝事件", "tour": "连续巡游与零样本组合"}
    out += [f"- [{evidence_labels.get(path.stem, path.stem)}]({path.name})" for path in sorted(V9_RUN.glob("*.json"))]
    write_text(V9_RUN / "README.md", out)


def paired_latency_table(out, cases):
    out += ["", "### 与八代历史检查点同机配对", "",
            "配对计时共享二进制、绑核、输入张量和计时口径。两个版本的拓扑和所学权重均来自各自种子 0。"]
    table(out, ["任务", "八代拓扑", "八代半拓扑", "八代第 50／95／99 百分位（微秒）",
                "八代半第 50／95／99 百分位（微秒）", "中位延迟变化"])
    for task, row in cases.items():
        old = row["v8_paired"]
        current = row["latency"]
        keys = ("p50_us", "p95_us", "p99_us")
        latency = "／".join(number(current[key], 3) for key in keys)
        if old["measured"]:
            before = old["latency"]
            append_row(out, [task, topology_counts(old["topology"]), topology_counts(row["topology"]),
                             "／".join(number(before[key], 3) for key in keys), latency,
                             f"{current['p50_us'] / before['p50_us'] - 1:+.1%}"])
        else:
            append_row(out, [task, "待测", topology_counts(row["topology"]), "待测", latency, "待测"])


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
    colors = dict(zip(MODELS, ("#9c2909", "#d44119", "#075b8f", "#1e6f30", "#0c705c", "#b83b36", "#087f8c", "#23548a", "#bd651f", "#9c5680",
                               "#536a81", "#705daa", "#408444", "#6e6465", "#b0564d", "#56662a"), strict=True))
    fig = plt.figure(figsize=(22, 16), layout="constrained", facecolor="#f6f8fa")
    fig.get_layout_engine().set(w_pad=.16, h_pad=.19, wspace=.13, hspace=.17)
    grid = fig.add_gridspec(2, 2)
    radar = fig.add_subplot(grid[0, 0], projection="polar")
    compare, vision, edge = (fig.add_subplot(grid[i, j]) for i, j in ((0, 1), (1, 0), (1, 1)))
    current = summary[V9]
    headline = f"九代已计分 {current['measured']}/{len(spec['dimensions'])} 维"
    if current["measured"] == len(spec["dimensions"]):
        full = [family for family, row in summary.items() if row["measured"] == len(spec["dimensions"])]
        headline += f"　总榜{rank_label(full, summary, V9)}　{current['geometric']:.2f} 分"
    if cards[V9].get("arm", {}).get("gate") is False:
        headline += "　端侧门禁未全部通过"
    title = fig.suptitle(f"八维正交统一评测　｜　{headline}", fontproperties=bold, fontsize=23)
    footer = fig.supxlabel("端侧数据来自本机 ARM64 WSL2　｜　RK3588 实板验收待完成",
                           fontproperties=regular, fontsize=10, color="#334e60")
    titles = ("八维得分", "几何均值与最弱维", "二维视觉流三种子对照", "本机端侧延迟与任务准确率")
    panels = (radar, compare, vision, edge)
    axis_titles = [ax.set_title(name, fontproperties=bold, fontsize=17, loc="left")
                   for ax, name in zip(panels, titles, strict=True)]
    dimensions = spec["dimensions"]
    theta = np.arange(len(dimensions)) * 2 * np.pi / len(dimensions)
    radar.set_theta_offset(np.pi / 2)
    radar.set_theta_direction(-1)
    radar.set_xticks(theta, [d["label"] for d in dimensions], fontproperties=regular)
    radar.tick_params(axis="x", pad=12)
    radar.set_ylim(0, 102)
    rings = (25, 50, 75, 100)
    radar.set_yticks(rings, labels=("",) * len(rings))
    for value in rings:
        radar.annotate(str(value), (np.deg2rad(24), value), (2, 2), textcoords="offset points",
                       ha="left", va="bottom", fontproperties=regular, zorder=5,
                       bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    radar.grid(color="#d6e0e6", linewidth=.7)
    for family in MODELS:
        if not summary[family]["measured"]:
            continue
        values = [cards[family].get(d["id"], {}).get("score") for d in dimensions]
        values = np.array([np.nan if s is None else s for s in values])
        radar.plot(np.r_[theta, 2 * np.pi], np.r_[values, values[0]], label=SHORT[family],
                   color=colors[family], lw=2.8 if family == V9 else 1.25, marker="o", ms=3)
    radar.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncol=3, frameon=False, prop=regular)

    on_chart = [f for f in MODELS if summary[f]["measured"]]
    y = np.arange(len(on_chart))
    compare.barh(y - .17, [summary[f]["geometric"] for f in on_chart], .32, color="#087f8c", label="几何均值")
    compare.barh(y + .17, [summary[f]["weakest_score"] for f in on_chart], .32,
                 color="#c28d53", label="最弱维")
    for i, family in enumerate(on_chart):
        if summary[family]["geometric"] == summary[family]["weakest_score"] == 0:
            compare.text(1, i, "0", va="center", ha="left", fontproperties=regular)
            continue
        for key, offset in (("geometric", -.17), ("weakest_score", .17)):
            if summary[family][key] == 0:
                compare.text(1, i + offset, "0", va="center", ha="left", fontproperties=regular)
    compare.set_yticks(y, [f"{SHORT[f]}　{summary[f]['measured']}/8" for f in on_chart], fontproperties=regular)
    compare.invert_yaxis()
    compare.set_xlim(0, 103)
    compare.set_xlabel("已测维得分", fontproperties=regular)
    compare.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, frameon=False, prop=regular)

    specs = vision_groups(data)
    vision_ticks = regular.copy()
    vision_ticks.set_size(9)
    vision.set_xticks(np.arange(len(VISION_MODELS)), [SHORT[f] for f in VISION_MODELS], fontproperties=vision_ticks,
                      rotation=27, ha="right", rotation_mode="anchor")
    vision.set_xlim(-.5, len(VISION_MODELS) - .5)
    bounds = [100 * r["top1"] for g in specs.values() for r in g["records"]]
    low, high = (max(0, min(bounds) - 3), min(102, max(bounds) + 3)) if bounds else (0, 102)
    vision.set_ylim(low, high)
    vision.set_ylabel("首选准确率（%）", fontproperties=regular)
    for i, fam in enumerate(VISION_MODELS):
        key = "NeuroGraph v5" if fam == V5 else fam
        group = specs.get(key, {})
        for r in group.get("records", []):
            vision.scatter(i + (r["seed"] - 1) * .12, 100 * r["top1"], s=30, color=colors[fam], zorder=3)
        if sorted(r["seed"] for r in group.get("records", [])) == spec["seeds"]:
            avg, sd = average([r["top1"] for r in group["records"]])
            vision.errorbar(i, 100 * avg, yerr=100 * sd, capsize=6,
                            fmt="D", markersize=5, color="#152a38", zorder=4)
        elif not group.get("records"):
            vision.annotate("待测", (i, (low + high) / 2), ha="center", va="center", color="#536a81", fontproperties=regular)
    vision.legend(handles=[
        lines.Line2D([], [], marker="o", ls="", color="#087f8c", label="单种子"),
        lines.Line2D([], [], marker="D", ls="", color="#152a38", label="三种子均值与样本标准差"),
    ], loc="upper center", bbox_to_anchor=(.5, -.19), ncol=2, frameon=False, prop=regular)

    seen = set()
    for family, task, latency, accuracy, status in pareto:
        label = f"{SHORT[family]} {task}（{status}）"
        marker = {"通过": "o", "失败": "x", "历史": "s"}[status]
        options = dict(color=colors[family]) if status != "历史" else dict(
            facecolors="none", edgecolors=colors[family])
        edge.scatter(latency, 100 * accuracy, s=57, marker=marker, linewidths=1.7,
                     label=label if label not in seen else None, zorder=3, **options)
        seen.add(label)
    for task in (TRACKING_LABEL, "视觉流"):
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
        edge.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3, frameon=False, prop=vision_ticks)
    for ax in (compare, vision, edge):
        ax.grid(axis="y" if ax is not compare else "x", color="#d6e0e6", linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r".*Glyph .* missing.*")
        warnings.filterwarnings("error", message=r".*constrained_layout.*")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        labels = [title, footer, *axis_titles]
        for ax in panels:
            labels.extend((ax.xaxis.label, ax.yaxis.label, *ax.texts))
            for bounds, locations, captions in ((ax.get_xlim(), ax.get_xticks(), ax.get_xticklabels()),
                                                 (ax.get_ylim(), ax.get_yticks(), ax.get_yticklabels())):
                lower, upper = sorted(bounds)
                labels.extend(label for location, label in zip(locations, captions, strict=True)
                              if lower <= location <= upper)
            if legend := ax.get_legend():
                labels.extend(legend.get_texts())
        boxes = [(label.get_text(), label.get_window_extent(renderer))
                 for label in labels if label.get_visible() and label.get_text()]
        for i, (name, box) in enumerate(boxes):
            if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.x1 or box.y1 > fig.bbox.y1:
                raise ValueError(f"图中文字超出画布：{name}")
            for other, other_box in boxes[i + 1:]:
                if box.overlaps(other_box):
                    raise ValueError(f"图中文字重叠：{name}、{other}")
        output = HERE / "orthobench_v1_leaderboard.png"
        with NamedTemporaryFile(dir=HERE, suffix=".png", delete=False) as stream:
            staging = Path(stream.name)
        try:
            fig.savefig(staging, dpi=230)
            staging.replace(output)
        finally:
            staging.unlink(missing_ok=True)
    plt.close(fig)


def main():
    spec = read(HERE / "spec.json")
    data = {key: read(path) if path.exists() or key not in ("vision", "stage", "closure") else {}
            for key, path in SOURCES.items()}
    data["v55"] = {path.stem: read(path) for path in V55_RUN.glob("*.json")}
    data["v6"] = {path.stem: read(path) for path in V6_RUN.glob("*.json")}
    data["v7"] = {path.stem: read(path) for path in V7_RUN.glob("*.json")}
    data["v8"] = {path.stem: read(path) for path in V8_RUN.glob("*.json")}
    data["v85"] = {path.stem: read(path) for path in V85_RUN.glob("*.json")}
    paths = list(V9_RUN.glob("*.json"))
    if oversized := [p.name for p in paths if p.stat().st_size >= 2_000_000]:
        raise ValueError(f"九代证据超出大小限制：{oversized}")
    data["v9"] = {path.stem: read(path) for path in paths}
    for key in ("public", "v2", "v3", "v4", "control"):
        if data[key]["status"] != "complete":
            raise ValueError(f"Incomplete input archive: {SOURCES[key]}")
    if data["omni"]["missing"] or data["lunar"]["seeds"] != spec["seeds"]:
        raise ValueError("Unexpected archive seed coverage")
    cards, pareto = collect(spec, data)
    summary = aggregates(spec, cards)
    draw(spec, data, cards, summary, pareto)
    markdown(spec, data, cards, summary)
    v9_markdown(spec, data, cards, summary)


if __name__ == "__main__":
    main()
