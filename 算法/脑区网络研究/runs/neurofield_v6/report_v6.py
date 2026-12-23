"""从冻结的实测与归档生成阶段 C 中文报告，不执行训练或推理。"""

import json
import math
import re
from pathlib import Path
from statistics import geometric_mean, mean, stdev

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache"
V6_CACHE = CACHE / "neurofield_v6"
FIGURES = HERE / "figures"

V6 = "NeuroField v6"
V5 = "NeuroField v5"
V85 = "NeuroGraph v8.5"
ROPE = "RoPE-Transformer"
HISTORIC = "Transformer（历史因果变换器）"
FAMILIES = (V6, ROPE, "GatedDeltaNet", "RWKV7", "Mamba2")
LUNAR = "LunarLander-v3"
ETT = "ETTm1-H96"
VISION = "Patch-CIFAR-10"
MQAR = "MQAR-256"
TASKS = ("Parity", "A4", MQAR, VISION, ETT, LUNAR)
METRICS = ("L256", "L128", "L512", "top1", "clean", "nominal")
TASK_METRIC = dict(zip(TASKS, METRICS, strict=True))
TASK_LABELS = ("奇偶校验", "符号跟踪", "键值联想", "图块视觉", "时序预测", "闭环控制")
COLORS = ("#116b5c", "#36568a", "#dd8840", "#9362a8", "#af4b59")
ARM_LABELS = ("静态基线", "前向慢记忆", "慢记忆＋末层更新")
ARMS = ("Static", "ForwardOnly-SlowMem", "ForwardSlow+HeadOnline")
ARM_COLORS = ("#526887", "#dd8840", "#116b5c")
STAGE_NAMES = {
    "clean_initial": "初始干净", "sensor_drift": "传感漂移", "clean_recovery": "恢复干净",
    "nominal": "初始名义", "sensor_faults": "传感故障", "heavy_wind": "强风",
    "composite": "综合扰动", "nominal_return": "回归名义",
}
TIME_KEYS = ("count", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")
TIME_PARTS = ("forward_cpu", "online_update_cpu", "total_cpu")
FIGURE_NAMES = (
    "fig1_orthobench_radar_and_bars.png",
    "fig2_speed_and_scalability.png",
    "fig3_online_adaptation_tour.png",
    "fig4_ablation_evolution.png",
)
ABLATION_SOURCES = {
    "五代阶段甲": CACHE / "neurofield_v5/full",
    "六代初版开环": ROOT / "归档/neurofield_v6_initial_full",
    "六代耦合场": ROOT / "归档/neurofield_v6_before_20261205_041955/full",
    "六代统一自旋终版": V6_CACHE / "full",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def stats(values):
    values = list(values)
    return {
        "mean": mean(values) if values else None,
        "sample_sd": stdev(values) if len(values) >= 2 else None,
        "n": len(values),
    }


def pick(record, keys):
    return {key: record[key] for key in keys if key in record}


def test_values(task, record):
    test = record.get("test", {"top1": record.get("top1")})
    value_key = "mse" if task == ETT else "mean" if task == LUNAR else "accuracy"
    return {key: value[value_key] if isinstance(value, dict) else value for key, value in test.items()}


def run_record(task, record, seed):
    runtime = record.get("runtime", record.get("hardware", {}))
    result = {
        "seed": seed,
        "test": test_values(task, record),
        "gpu": runtime.get("gpu_name") or record.get("provenance", {}).get("gpu"),
        "device": record.get("device"),
        "runtime": pick(runtime, ("os", "arch", "python", "torch", "triton", "cuda")),
        **pick(record, ("parameters", "budget", "elapsed_seconds", "gradient_steps", "audit_seconds",
                        "peak_cuda_allocated_mib", "checkpoint_sha256", "dataset_sha256", "backend")),
    }
    if task == LUNAR and "history" in record:
        last = record["history"][-1]
        if last["transitions"] != record["transitions"]:
            raise ValueError(f"{task} 种子 {seed} 的滚动计时缺少最后一步")
        result["rollout_seconds"] = last["elapsed"]
        result["rollout_steps_s"] = record["transitions"] / last["elapsed"]
        result["transitions"] = record["transitions"]
    return result


def task_result(task, runs, dimension, sources):
    observed_keys = runs[0]["test"] if runs else {}
    budget = dimension["budget"]
    deviations = [(run["parameters"] / budget - 1) * 100 for run in runs]
    return {
        "sources": [relative(path) for path in sources],
        "seeds": [run["seed"] for run in runs],
        "runs": runs,
        "metrics": {key: stats(run["test"][key] for run in runs) for key in observed_keys},
        "parameters": stats(run["parameters"] for run in runs),
        "budget_deviation_percent": stats(deviations),
        "within_budget": all(-dimension.get("budget_lower_tolerance", dimension["budget_tolerance"]) * 100
                             <= value <= dimension["budget_tolerance"] * 100 for value in deviations)
        if runs else None,
        **{key: stats(run[key] for run in runs if key in run)
           for key in ("elapsed_seconds", "audit_seconds", "rollout_steps_s")},
    }


def load_runs(directory, task, seeds, dimension, required=False, family=None):
    runs, sources = [], []
    for seed in seeds:
        path = directory / task / f"s{seed}/result.json"
        if not path.is_file() and not required:
            continue
        record = read_json(path)
        if record["task"] != task or record["seed"] != seed or (family and record["family"] != family):
            raise ValueError(f"记录标识不匹配：{path}")
        runs.append(run_record(task, record, seed))
        sources.append(path)
    return task_result(task, runs, dimension, sources)


def load_history(dimensions):
    runs_dir = RESEARCH / "runs"
    graph, transformer = {}, {}
    public = runs_dir / "axiomnet_public_suite_v1/benchmark_summary.json"
    transformer_sources = {
        "A4": runs_dir / "axiomnet_v2/benchmark_summary.json",
        MQAR: public, ETT: public,
        VISION: RESEARCH / "ortho_bench/vision_cifar10.json",
        LUNAR: runs_dir / "axiomnet_v3/lunar_fair_baselines.json",
    }
    for task in TASKS:
        source = runs_dir / "neurograph_v85" / f"{task}.json"
        data = read_json(source)
        records = [run_record(task, row, seed)
                   for seed, row in zip(data["seeds"], data["records"], strict=True)]
        graph[task] = task_result(task, records, dimensions[task], [source])
        if task not in transformer_sources:
            transformer[task] = task_result(task, [], dimensions[task], [])
            continue
        source = transformer_sources[task]
        data = read_json(source)
        if task == LUNAR:
            family = data["models"]["CausalTransformer"]
            records = [{"seed": seed, "parameters": family["parameters"], "gpu": None,
                        "test": {key: metric["seed_means"][i] for key, metric in family["regimes"].items()}}
                       for i, seed in enumerate(data["seeds"])]
        else:
            if task == VISION:
                rows = data["families"]["CausalTransformer"]["records"]
            else:
                rows = data["cells"][task]["CausalTransformer"]
            if isinstance(rows, dict):
                rows = rows.values()
            records = [run_record(task, row, row["seed"]) for row in sorted(rows, key=lambda row: row["seed"])]
        transformer[task] = task_result(task, records, dimensions[task], [source])
    return {V85: graph, HISTORIC: transformer}


def verify_equivalence():
    equivalence = {}
    for name in ("n1x", "rtx5070ti"):
        path = V6_CACHE / f"equivalence_{name}.json"
        data = read_json(path)
        records = {}
        for task, row in data["records"].items():
            records[task] = {
                key: max(value.values()) if isinstance(value, dict) else value
                for key, value in row.items() if "_max_abs" in key or isinstance(value, bool)
            }
        equivalence[name] = {
            "source": relative(path), "runtime": data["runtime"], "records": records,
            "max_abs": {key: max(row[key] for row in records.values())
                        for key in next(iter(records.values())) if "_max_abs" in key},
            "checks": {key: all(row[key] for row in records.values())
                       for key in ("zero_reset_gradient", "exact_reset_tail", "bf16_finite", "inference_graph")},
        }
    return equivalence


def load_online():
    path = V6_CACHE / "online_tour/full_result.json"
    raw = read_json(path)
    online = {"source": relative(path), **pick(raw, ("seed", "runtime", "sources_sha256", "timing_protocol"))}
    for task in ("ett", "lunar"):
        source = raw[task]
        task_data = pick(source, ("stage_order", "initialization", "dataset_sha256", "horizon", "lookback",
                                  "official_test_csv_rows", "drift", "temporal_sgd", "critic_sgd",
                                  "preroll_rows", "label_only_tail_rows", "retention_formula"))
        arms = {}
        for arm in ARMS:
            row = source["arms"][arm]
            stage_fields = ("mean_mse", "mean_return", "forecasts", "episodes",
                            "head_updates_on_arrival", "head_updates", "incoming_slow_memory_l2",
                            "time_limit_episodes")
            stages = {}
            for stage in source["stage_order"]:
                values = row["stages"][stage]
                stages[stage] = {**pick(values, stage_fields),
                                 **{key: pick(values[key], TIME_KEYS) for key in TIME_PARTS}}
            count = sum(stage["total_cpu"]["count"] for stage in stages.values())
            weighted = {key: sum(item[key].get("mean_ms", 0) * item[key]["count"] for item in stages.values())
                             for key in TIME_PARTS}
            arms[arm] = {
                **pick(row, ("recovery", "head_updates", "head_parameter_delta_l2", "gradient_tape",
                             "actions_sha256", "predictions_sha256", "first_head_update")),
                "stages": stages, "timed_steps": count,
                "across_stages_ms_per_prediction": {key: value / count for key, value in weighted.items()},
            }
            if "label_only_tail_cpu" in row:
                arms[arm]["label_only_tail_cpu"] = pick(row["label_only_tail_cpu"], TIME_KEYS)
        task_data["arms"] = arms
        online[task] = task_data
    ett = online["ett"]["arms"]
    online["ett"]["head_vs_static_mse_percent"] = {
        stage: (ett[ARMS[2]]["stages"][stage]["mean_mse"] / ett[ARMS[0]]["stages"][stage]["mean_mse"] - 1) * 100
        for stage in online["ett"]["stage_order"]
    }
    return online


def load_scale():
    path = V6_CACHE / "scale_bench.json"
    data = read_json(path)
    if not data["complete"] or len(data["rows"]) != data["expected_rows"]:
        raise ValueError("规模实测缺少记录")
    timing = ("oom", "tokens_per_second", "cuda_median_ms", "wall_median_ms", "peak_allocated_mib")
    rows = [{**pick(row, ("family", "target_params", "params", "sequence_length", "axes", "config", "oom")),
             **{mode: pick(row[mode], timing) for mode in ("train", "decode")}}
            for row in data["rows"]]
    return {
        "source": relative(path), "runtime": data["runtime"], "protocol": data["protocol"],
        "rows": rows, "oom_count": sum(row["oom"] for row in rows),
        "gpu_before": data["gpu_before"], "gpu_after": data["gpu_after"],
    }


def load_kernel_bench():
    path = V6_CACHE / "diagnostics_20261205/candidate-cuda-cpuref-retry.log"
    if not path.exists():
        return None
    raw = path.read_bytes()
    log = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    spills = {name: {"variants": int(count), "max_registers": int(registers), "max_spills": int(spills)}
              for name, count, registers, spills in
              re.findall(r"(_(?:spin|coupled)_\w+): (\d+) variants, max registers=(\d+), max spills=(\d+)", log)}
    coupled = log.split("Coupled scan:", 1)[1]
    timings = {phase: {"triton_tokens_s": int(triton.replace(",", "")),
                       "pytorch_tokens_s": int(reference.replace(",", "")), "speedup": float(speedup)}
               for phase, triton, reference, speedup in
               re.findall(r"(forward(?:\+backward)?): Triton ([\d,]+) \| PyTorch ([\d,]+) \| ([\d.]+)x", coupled)}
    return {"source": relative(path), "variants": spills, "coupled_timings": timings}


def collect():
    spec_path = RESEARCH / "ortho_bench/spec.json"
    spec = read_json(spec_path)
    seeds = spec["seeds"]
    if spec["sample_sd_ddof"] != 1:
        raise ValueError("基准标准差规约已变更")
    dimensions = {row["task"]: row for row in spec["dimensions"] if row["id"] not in ("tour", "arm")}
    # Parity 独立诊断的预算见正式运行规约，机会水平为二元均匀猜测。
    parity_budget = read_json(V6_CACHE / "full/Parity/s0/result.json")["budget"]
    dimensions["Parity"] = {
        "task": "Parity", "budget": parity_budget,
        "budget_tolerance": dimensions["A4"]["budget_tolerance"],
        "metrics": [{"key": "L256", "low": .5, "high": 1., "weight": 1.}],
    }
    families = {family: {
        task: load_runs(V6_CACHE / "full" if family == V6 else CACHE / "sota_baselines_v2" / family,
                        task, seeds, dimensions[task], required=True, family=family)
        for task in TASKS
    } for family in FAMILIES}
    scores = {}
    for family, suite in families.items():
        points = {}
        for task, task_data in suite.items():
            points[task] = 0.
            for metric in dimensions[task]["metrics"]:
                value = task_data["metrics"][metric["key"]]["mean"]
                scaled = (value - metric["low"]) / (metric["high"] - metric["low"])
                points[task] += 100 * metric["weight"] * min(1., max(0., scaled))
        scores[family] = {
            "dimensions": points,
            "geometric_mean": geometric_mean(points.values()) if all(points.values()) else 0.,
            "arithmetic_mean": mean(points.values()),
            "weakest": min(points.values()),
            "within_budget": all(card["within_budget"] for card in suite.values()),
        }
    ablation = {
        name: {task: load_runs(folder, task, seeds, dimensions[task])
               for task in TASKS if task != VISION}
        for name, folder in ABLATION_SOURCES.items()
    }
    history = {
        V5: {task: load_runs(ABLATION_SOURCES["五代阶段甲"], task, seeds, dimensions[task]) for task in TASKS},
        **load_history(dimensions),
    }
    return {
        "spec_source": relative(spec_path), "spec_version": spec["version"], "seeds": seeds,
        "official_eight_dimension_score": None,
        "normalization": "五项沿用 OrthoBench 锚点和权重；Parity 为 0.5 至 1.0。按种子均值映射并截断，六维等权几何均值。",
        "dimensions": {task: dimensions[task] for task in TASKS},
        "counts": {"v6": sum(len(card["seeds"]) for card in families[V6].values()),
                   "comparisons": sum(len(card["seeds"]) for family in FAMILIES[1:] for card in families[family].values())},
        "six_dimension_scores": scores, "formal": families, "history": history, "ablation": ablation,
        "equivalence": verify_equivalence(), "kernel_bench": load_kernel_bench(),
        "online": load_online(), "scale": load_scale(),
    }



def setup_fonts():
    paths = (
        Path("/mnt/c/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/msyh.ttc"),
    )
    family = None
    for path in paths:
        if path.is_file():
            font_manager.fontManager.addfont(path)
            bold = path.with_name("msyhbd.ttc")
            if bold.is_file():
                font_manager.fontManager.addfont(bold)
            family = font_manager.FontProperties(fname=path).get_name()
            break
    installed = {font.name for font in font_manager.fontManager.ttflist}
    if family is None:
        family = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei")
                       if name in installed), None)
    if family is None:
        raise RuntimeError("找不到微软雅黑或已安装的简体中文无衬线字体")
    plt.rcParams.update({
        "font.family": family, "axes.unicode_minus": False, "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "text.color": "#17283c", "axes.labelcolor": "#17283c",
        "axes.edgecolor": "#a7b5c2", "xtick.color": "#35485a", "ytick.color": "#35485a",
        "axes.titleweight": "bold", "grid.color": "#dae3e9", "grid.linewidth": .7,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    return family


def figure_title(fig, title, subtitle):
    fig.text(.055, .952, title, fontsize=23, weight="bold", va="top")
    fig.text(.055, .898, subtitle, fontsize=11, va="top", color="#43596a")


def footer(fig, text):
    fig.text(.055, .041, text, fontsize=10, va="bottom", color="#43596a", linespacing=1.5)


def model_legend(fig, labels=FAMILIES, colors=COLORS):
    fig.legend(handles=[Patch(facecolor=color, label=label) for label, color in zip(labels, colors, strict=True)],
               loc="upper center", bbox_to_anchor=(.52, .862), ncol=len(labels), frameon=False)


def grid_y(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y")


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=240)
    plt.close(fig)


def display_scale(task):
    return 100 if task not in (ETT, LUNAR) else 1


def figure_orthobench(data):
    fig = plt.figure(figsize=(17, 9.6))
    figure_title(fig, "六项任务的三种子对照", "左侧为归一化维度分，右侧为原始指标和样本标准差。")
    model_legend(fig)
    left, right = fig.add_gridspec(1, 2, left=.07, right=.96, bottom=.16, top=.78,
                                  width_ratios=(1, 1.42), wspace=.22)
    radar = fig.add_subplot(left, projection="polar")
    radar.set_theta_offset(math.pi / 2)
    radar.set_theta_direction(-1)
    angles = [2 * math.pi * i / len(TASKS) for i in range(len(TASKS))]
    radar.set_xticks(angles, TASK_LABELS)
    radar.tick_params(axis="x", pad=11)
    radar.set_ylim(0, 100)
    radar.set_yticks([20, 40, 60, 80, 100])
    radar.set_rlabel_position(24)
    radar.spines["polar"].set_color("#a7b5c2")
    for family, color in reversed(list(zip(FAMILIES, COLORS, strict=True))):
        radius = [data["six_dimension_scores"][family]["dimensions"][task] for task in TASKS]
        radar.plot(angles + angles[:1], radius + radius[:1], color=color,
                   linewidth=2.8 if family == V6 else 1.4, marker="o", markersize=3)
        if family == V6:
            radar.fill(angles, radius, color=color, alpha=.10)

    panels = right.subgridspec(2, 3, hspace=.78, wspace=.47)
    task_notes = ("长度 256 准确率（%）", "长度 128 准确率（%）", "外推长度 512 准确率（%）",
                  "首选准确率（%）", "干净均方误差", "名义平均回报")
    for i, (task, key) in enumerate(TASK_METRIC.items()):
        ax = fig.add_subplot(panels[i // 3, i % 3])
        cards = [data["formal"][family][task] for family in FAMILIES]
        errors = [card["metrics"][key] for card in cards]
        multiplier = display_scale(task)
        values = [item["mean"] * multiplier for item in errors]
        deviations = [item["sample_sd"] * multiplier for item in errors]
        order = sorted(range(len(values)), key=lambda j: values[j], reverse=task != ETT)
        rank = order.index(0) + 1
        ax.bar(range(len(FAMILIES)), values, yerr=deviations, color=COLORS, width=.69,
               capsize=3, error_kw={"elinewidth": 1, "ecolor": "#23374c"}, zorder=3)
        ax.set_title(f"{task} · 终版第 {rank}", loc="left", fontsize=10, pad=8)
        ax.set_ylabel(task_notes[i], fontsize=9)
        ax.set_xticks([])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(axis="y", labelsize=8)
        ax.set_ylim(0, max(v + e for v, e in zip(values, deviations, strict=True)) * 1.12)
        grid_y(ax)
        deviation = cards[0]["budget_deviation_percent"]["mean"]
        ax.set_xlabel(f"终版参数偏差 {deviation:+.2f}%", fontsize=8, labelpad=5)

    footer(fig, "五项沿用 OrthoBench 固定锚点与权重，奇偶校验用 50% 至 100% 锚点，单项线性映射后截断到 0 至 100 分。\n"
           "时序维度两类均方误差各占一半。名义回报与吞吐详见图二，图块视觉终版高于 GatedDeltaNet 和 RWKV7。")
    save(fig, FIGURE_NAMES[0])


def scale_rows(scale, family, axis):
    return sorted((row for row in scale["rows"] if row["family"] == family and axis in row["axes"]),
                  key=lambda row: row["sequence_length"] if axis == "A" else row["params"])


def figure_speed(data):
    fig = plt.figure(figsize=(18, 10))
    figure_title(fig, "训练计时、控制吞吐与骨干扩展", "任务计时按各自设备记录，骨干扩展统一在 RTX Spark N1X 实测。")
    model_legend(fig)
    outer = fig.add_gridspec(1, 2, left=.064, right=.965, bottom=.14, top=.775,
                             width_ratios=(1, 1.37), wspace=.29)
    left = outer[0, 0].subgridspec(2, 1, hspace=.58)
    training = fig.add_subplot(left[0])
    lunar = fig.add_subplot(left[1])
    width = .15
    left_tasks = (MQAR, VISION, ETT)
    for i, (family, color) in enumerate(zip(FAMILIES, COLORS, strict=True)):
        cards = [data["formal"][family][task] for task in left_tasks]
        timing = [card["elapsed_seconds"] for card in cards]
        bars = training.bar([j + (i - 2) * width for j in range(3)], [item["mean"] for item in timing], width,
                            color=color, yerr=[item["sample_sd"] for item in timing], capsize=2, zorder=3)
        if family == V6:
            bars[-1].set_hatch("////")
            bars[-1].set_edgecolor("#17283c")
        control = data["formal"][family][LUNAR]["rollout_steps_s"]
        lunar.bar(i, control["mean"], yerr=control["sample_sd"], color=color, capsize=3, zorder=3)
        lunar.text(i, control["mean"] + control["sample_sd"] + 155, f"{control['mean']:,.0f}", ha="center", fontsize=9)
    training.set_xticks(range(3), left_tasks)
    training.set_title("三项全量训练计时", loc="left")
    training.set_ylabel("每种子耗时（秒）")
    training.set_ylim(0, training.get_ylim()[1] * 1.05)
    lunar.set_title(f"{LUNAR} 滚动吞吐", loc="left")
    lunar.set_xticks([])
    lunar.set_ylabel("吞吐（步／秒）")
    lunar.set_ylim(0, lunar.get_ylim()[1] * 1.12)
    grid_y(training)
    grid_y(lunar)

    scale = data["scale"]
    panels = outer[0, 1].subgridspec(2, 2, hspace=.59, wspace=.43)
    for i, axis in enumerate(("A", "B")):
        for j, (key, label) in enumerate((("tokens_per_second", "训练吞吐（词元／秒）"),
                                           ("peak_allocated_mib", "训练峰值显存（兆二进制字节）"))):
            ax = fig.add_subplot(panels[i, j])
            for family, color in zip(FAMILIES, COLORS, strict=True):
                rows = scale_rows(scale, family, axis)
                x = [row["sequence_length"] if axis == "A" else row["params"] / 1e6 for row in rows]
                y = [row["train"].get(key, math.nan) for row in rows]
                ax.plot(x, y, "o-", color=color, markersize=4, linewidth=2.4 if family == V6 else 1.4)
            ax.set_xscale("log", base=2 if axis == "A" else 10)
            if axis == "A":
                ax.set_xticks(scale["protocol"]["lengths"])
                ax.set_xlabel("序列长度（词元）")
            else:
                ax.set_xticks([p / 1e6 for p in scale["protocol"]["target_parameter_tiers"]])
                ax.set_xlabel("实测参数量（百万）")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            if j == 0:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10))
                label = "训练吞吐（词元／秒，对数刻度）"
            else:
                ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
            ax.tick_params(axis="both", labelsize=9)
            ax.set_title(label, loc="left", fontsize=10)
            grid_y(ax)
    footer(fig, "训练计时为三种子均值，误差棒为样本标准差。时序任务斜线柱在 N1X，其余时序柱与键值联想、图块视觉均在 RTX 5070 Ti。\n"
           "月面吞吐为环境交互步数除以训练滚动末条累计计时。扩展吞吐含前向与反向，曲线采用实际参数位置，峰值来自五次重复。")
    save(fig, FIGURE_NAMES[1])


def figure_online(data):
    online = data["online"]
    fig = plt.figure(figsize=(17, 10))
    figure_title(fig, "两项任务的单线程在线巡游", "两项任务均从终版种子 0 的正式检查点出发，三种运行方式使用同一初始权重。")
    model_legend(fig, ARM_LABELS, ARM_COLORS)
    layout = fig.add_gridspec(2, 2, left=.07, right=.955, bottom=.17, top=.785, hspace=.56, wspace=.3)
    predictions = fig.add_subplot(layout[0, 0])
    returns = fig.add_subplot(layout[0, 1])
    ett_cpu = fig.add_subplot(layout[1, 0])
    lunar_cpu = fig.add_subplot(layout[1, 1])
    width = .24
    for i, (arm, color) in enumerate(zip(ARMS, ARM_COLORS, strict=True)):
        for task, ax, key in (("ett", predictions, "mean_mse"), ("lunar", returns, "mean_return")):
            stages = list(online[task]["arms"][arm]["stages"].values())
            ax.bar([j + (i - 1) * width for j in range(len(stages))], [stage[key] for stage in stages],
                   width, color=color, zorder=3)
        for task, ax in (("ett", ett_cpu), ("lunar", lunar_cpu)):
            timing = online[task]["arms"][arm]["across_stages_ms_per_prediction"]
            forward, update = (timing[key] for key in TIME_PARTS[:2])
            residual = max(0., timing["total_cpu"] - forward - update)
            ax.bar(i, forward, .56, color=color, zorder=3)
            ax.bar(i, update, .56, bottom=forward, color="#17283c", zorder=3)
            if task == "ett":
                ax.bar(i, residual, .56, bottom=forward + update, color="#b9c6d1", zorder=3)
            ax.text(i, timing["total_cpu"] + (.035 if task == "ett" else .025),
                    f"{timing['total_cpu']:.3f}", ha="center", fontsize=10)

    for ax, task in ((predictions, "ett"), (returns, "lunar")):
        order = online[task]["stage_order"]
        ax.set_xticks(range(len(order)), [STAGE_NAMES[stage] for stage in order])
    ett_stages = online["ett"]["arms"][ARMS[0]]["stages"]
    counts = [row["forecasts"] for row in ett_stages.values()]
    predictions.set_title(f"{ETT} · {len(counts)} × {counts[0]:,} = {sum(counts):,} 拍", loc="left")
    predictions.set_ylabel("均方误差")
    predictions.set_ylim(0, .68)
    for i, stage in enumerate(online["ett"]["stage_order"][1:], start=1):
        mean_mse = online["ett"]["arms"][ARMS[2]]["stages"][stage]["mean_mse"]
        change = online["ett"]["head_vs_static_mse_percent"][stage]
        predictions.text(i + width, mean_mse + .016, f"{change:+.1f}%", ha="center", fontsize=10, color=ARM_COLORS[2])
    returns.set_title(f"{LUNAR} · 每阶段 16 回合", loc="left")
    returns.set_ylabel("每回合平均回报")
    for ax, task, title in ((ett_cpu, "ett", "时序预测逐拍耗时"), (lunar_cpu, "lunar", "月面着陆单步耗时")):
        ax.set_title(title, loc="left")
        ax.set_xticks(range(3), ARM_LABELS)
        ax.set_ylabel("按步加权平均（毫秒）")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.14)
        update = online[task]["arms"][ARMS[2]]["across_stages_ms_per_prediction"]["online_update_cpu"]
        ax.text(2, .16, f"末层 +{update:.3f} 毫秒", ha="center", color="white", fontsize=10, zorder=4)
    for ax in (predictions, returns, ett_cpu, lunar_cpu):
        grid_y(ax)
    footer(fig, "误差百分比相对静态基线。末层更新为耗时柱的深色部分，时序任务的浅灰部分为预测记录。\n"
           "单步计时覆盖模型计算与所示局部更新，仿真和评估另计。月面着陆末层只更新价值估计，两个慢记忆组的动作和回报相同。")
    save(fig, FIGURE_NAMES[2])


def figure_ablation(data):
    ablation = data["ablation"]
    fig = plt.figure(figsize=(17, 9.5))
    figure_title(fig, "从五代到六代统一自旋骨干", "四个阶段按各自落盘种子取均值，误差棒为样本标准差。")
    panels = fig.add_gridspec(2, 6, left=.07, right=.959, bottom=.16, top=.815, hspace=.61, wspace=.85)
    slots = ((0, slice(0, 2)), (0, slice(2, 4)), (0, slice(4, 6)), (1, slice(0, 3)), (1, slice(3, 6)))
    names = ("长度 128 准确率（%）", "长度 256 准确率（%）", "长度 512 准确率（%）",
             "干净均方误差", "名义平均回报")
    labels = ("五代", "开环", "耦合场", "自旋终版")
    for (row, columns), task, name in zip(slots, ("A4", "Parity", MQAR, ETT, LUNAR), names, strict=True):
        ax = fig.add_subplot(panels[row, columns])
        multiplier = display_scale(task)
        for i, stage in enumerate(ablation):
            card = ablation[stage][task]
            point = card["metrics"].get(TASK_METRIC[task])
            if point is None:
                ax.text(i, .12, "缺测", transform=ax.get_xaxis_transform(), ha="center")
                continue
            value = point["mean"] * multiplier
            error = (point["sample_sd"] or 0) * multiplier
            color = ("#526887", "#af4b59", "#dd8840", "#116b5c")[i]
            ax.bar(i, value, .58, yerr=error, color=color, capsize=3, zorder=3)
            digits = 4 if task == ETT else 1
            ax.annotate(f"{value:.{digits}f}／{point['n']} 种", (i, value + error),
                        xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(range(4), labels, fontsize=9)
        ax.set_title(task, loc="left")
        ax.set_ylabel(name, fontsize=9)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.16)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        grid_y(ax)
    footer(fig, "柱顶为均值／种子数。阶段间可能同时改变参数、训练配方和设备，早期单种子读数只提供历史旁证。\n"
           "开环至耦合场的键值联想提升来自归档。六代终版的奇偶校验仍有一颗种子退化，时序误差也没有随迭代单调下降。")
    save(fig, FIGURE_NAMES[3])



def pm(item, factor=1, digits=2, suffix=""):
    if not item or item["n"] == 0:
        return "缺测"
    average = f"{item['mean'] * factor:,.{digits}f}"
    if item["sample_sd"] is None:
        return f"{average}{suffix}（种子数 {item['n']}）"
    return f"{average} ± {item['sample_sd'] * factor:,.{digits}f}{suffix}"


def metric(card, task, key=None):
    factor = display_scale(task)
    return pm(card["metrics"].get(key or TASK_METRIC[task]), factor,
              digits=4 if task == ETT else 2, suffix="%" if factor == 100 else "")


def gpu_label(card):
    names = set()
    for run in card["runs"]:
        gpu = run["gpu"]
        if gpu and "N1X" in gpu:
            names.add("N1X")
        elif gpu and "5070 Ti" in gpu:
            names.add("5070 Ti")
        else:
            names.add(gpu or "型号未记录")
    return "、".join(sorted(names)) if names else "缺测"


def timing_cell(card, task):
    if not card["seeds"]:
        return "缺测"
    p = card["parameters"]["mean"]
    deviation = card["budget_deviation_percent"]["mean"]
    elapsed = pm(card["elapsed_seconds"], digits=1)
    extra = f"，{pm(card['rollout_steps_s'], digits=0)} 步／秒" if task == LUNAR and card["rollout_steps_s"]["n"] else ""
    return f"{p:,.0f}（{deviation:+.2f}%），{elapsed} 秒，{gpu_label(card)}{extra}" if elapsed != "缺测" else (
        f"{p:,.0f}（{deviation:+.2f}%），耗时缺测，{gpu_label(card)}")


def series(suite, task, key):
    return [run["test"][key] for run in suite[task]["runs"]]


def render_report(data, font):
    formal, history, scores = (data[key] for key in ("formal", "history", "six_dimension_scores"))
    suite = formal[V6]
    lunar = suite[LUNAR]
    mamba = formal["Mamba2"]
    tasks_with_history = {**formal, **history}
    max_deviation = max(abs(run["parameters"] / data["dimensions"][task]["budget"] - 1) * 100
                        for task, card in suite.items() for run in card["runs"])
    lunar_range = [run["rollout_steps_s"] for run in lunar["runs"]]
    counts = data["counts"]
    ranking = scores[V6]
    lines = [
        "# NeuroField v6 阶段 C 最终研究报告",
        "",
        "## 一、核心结论与六维总览",
        "",
        f"终版 {counts['v6']} 组、四种现代对照 {counts['comparisons']} 组，共 {sum(counts.values())} 组正式结果。"
        f"在这五个正式对照模型中，终版的 Parity 长度 256、A4 长度 128、MQAR-256 外推长度 512 与 ETTm1-H96 两类均方误差均居首。"
        f"LunarLander-v3 名义回报居第二，滚动吞吐为 {mean(lunar_range):,.0f} 步／秒，居首。"
        f"Patch-CIFAR-10 为 {metric(suite[VISION], VISION)}，高于 GatedDeltaNet 与 RWKV7，低于 RoPE-Transformer 与 Mamba2。",
        "",
        f"六维几何均值 **{ranking['geometric_mean']:.2f}／100**，算术均值 {ranking['arithmetic_mean']:.2f}，最低维 {ranking['weakest']:.2f}。"
        "现行 OrthoBench v1 为八维榜。本报告复用 A4、键值联想、视觉、时序和名义闭环五维的固定锚点及权重，"
        "增设二元奇偶校验的 50% 至 100% 锚点。先对各指标取种子均值，再按锚点线性映射并截断到 0 至 100 分，"
        "最后取六维等权几何均值，任一维为零则总分为零。流式语音、官方连续巡游和端侧二进制三维没有参与，官方八维总分留空。"
        "时序误差的锚点方向与准确率相反，干净和压力误差各占一半。 [OrthoBench 规范](../../ortho_bench/spec.json)",
        "",
        "| 模型 | 奇偶校验 | 符号跟踪 | 键值联想 | 图块视觉 | 时序预测 | 闭环控制 | 六维几何均值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family in FAMILIES:
        values = scores[family]
        lines.append("| " + " | ".join([family, *(f"{values['dimensions'][task]:.2f}" for task in TASKS),
                                         f"{values['geometric_mean']:.2f}"]) + " |")
    lines += [
        "",
        "下表为均值 ± 样本标准差，分母为种子数减一。准确率的标准差用百分点，时序为均方误差，月面为平均回报。"
        "未另标的结果均有三个种子。历史行保留各自训练协议，五代在阶段甲止损，"
        "A4、Parity 和月面保有三个种子，键值、图块视觉和时序各仅种子 0。现行规范的 JSON 无历史基线字段，"
        "两条历史参考线取自原始实验汇总及 OrthoBench 已收录记录。 [历史榜与协议](../../ortho_bench/README.md)",
        "",
        "| 模型 | Parity 长度 256 | A4 长度 128 | MQAR-256 长度 512 | Patch-CIFAR-10 首选 | ETTm1-H96 干净／压力 | LunarLander-v3 名义 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family, cards in tasks_with_history.items():
        cells = [metric(cards[task], task) if task != ETT else
                 f"{metric(cards[task], task)} ／ {metric(cards[task], task, 'sensor_stress')}" for task in TASKS]
        lines.append("| " + " | ".join([family, *cells]) + " |")
    lines += [
        "",
        f"下表单元顺序为实测参数、相对统一预算偏差、每种子耗时均值 ± 样本标准差、设备。终版最大绝对偏差 {max_deviation:.2f}%。"
        "A4、时序和月面的部分训练记录沿用各自预算字段，本表统一按规范预算重算。Parity 无官方维度，预算取正式记录，"
        "沿用 A4 的 10% 常规容差。训练秒数使用缓存的 `elapsed_seconds`，含各自脚本计入的验证或测试工作，"
        "五种正式模型仅月面另提供滚动计时。N1X 为 WSL2 上的 NVIDIA RTX Spark N1X，5070 Ti 为 Windows 上的笔记本 GPU。"
        "时序终版在 N1X，四个对照均在 5070 Ti，因此该行直接提供原始耗时，跨设备倍数缺乏同硬件依据。",
        "",
        "| 任务与统一预算 | NeuroField v6 | RoPE-Transformer | GatedDeltaNet | RWKV7 | Mamba2 |",
        "|---|---|---|---|---|---|",
    ]
    for task in TASKS:
        cells = [timing_cell(formal[family][task], task) for family in FAMILIES]
        lines.append("| " + " | ".join([f"{task} · {data['dimensions'][task]['budget']:,}", *cells]) + " |")
    mqar_time = suite[MQAR]["elapsed_seconds"]["mean"]
    vision_time = suite[VISION]["elapsed_seconds"]["mean"]
    lines += [
        "",
        f"5070 Ti 同卡记录中，终版 MQAR-256 为 {mqar_time:.1f} 秒，"
        f"Mamba2 为 {mamba[MQAR]['elapsed_seconds']['mean']:.1f} 秒，相差 "
        f"{mamba[MQAR]['elapsed_seconds']['mean'] / mqar_time:.2f} 倍。"
        f"视觉终版 {vision_time:.1f} 秒，RoPE-Transformer 为 {formal[ROPE][VISION]['elapsed_seconds']['mean']:.1f} 秒。"
        f"N1X 上，终版月面滚动吞吐 {min(lunar_range):,.0f} 至 {max(lunar_range):,.0f} 步／秒，"
        f"每种子 {lunar['runs'][0]['transitions']:,} 环境交互步。滚动吞吐以末条训练历史的累计计时作分母，"
        "含滚动与训练更新，可作为该训练循环的速度指标。正式任务统一口径的独立推理计时缺测，第三节和第四节给出各自协议下的推理数据。",
        "",
        f"![六维雷达与原指标](figures/{FIGURE_NAMES[0]})",
        "",
        f"A4 终版达到 {metric(suite['A4'], 'A4')}，四个现代对照均低于 9%。"
        f"视觉终版排第三，月面名义回报为 {metric(lunar, LUNAR)}，低于 Mamba2 的 {metric(mamba[LUNAR], LUNAR)}。",
        "",
        "## 二、统一架构与数值门禁",
        "",
        "**自拓扑微柱路由。** 每层用归一化状态经温度缩放计算所有微柱的软最大权重，使同一骨干能随输入调整各微柱的贡献。"
        "微柱执行门控非线性，权重乘以微柱数的平方根后通过稠密投影聚合。几何尺寸与执行图固定，路由为连续加权，所有微柱仍参与计算。",
        "",
        "**阻尼耦合矩阵记忆。** 上一拍的矩阵记忆用隐藏态校正后的查询读出，读出经能量压缩，与带符号门控的隐藏态共同形成下一拍候选。"
        "更新后的隐藏态再校正写入键与目标值。快矩阵先按 `α` 衰减，再以 `β∈(0,2)` 调节的校正误差做阻尼秩一写入。"
        "闭环反馈让读写依赖当前内部状态。在线开关可启用独立慢矩阵，慢矩阵按局部误差能量调节写入，保留因子为 0.999。",
        "",
        "**保轴极化 SU(2) 自旋相位场。** 输入投影生成逐头的单位四元数增量，部分头对实部作立方、对虚部乘以其模长平方，"
        "随后重新归一化，以强化靠近单位增量或半转的区间并保留虚部轴方向。逐拍哈密顿积累积顺序敏感的相位。"
        "读出使用四元数外积减去四分之一单位矩阵，投影后与矩阵记忆读出合并。"
        "四元数的有序乘法为符号状态提供了表达路径，现有阶段数据同时改变多项设计，单个机制的因果贡献仍待等条件消融。",
        "",
        "**结构容量自缩放。** 微柱扩张比控制初始微柱残差 `min(1,(2·inner/width)²)` 和读取增益 "
        "`min(1,(8·inner/(5·width))²)`。层数通过 `1/√layers` 缩放投影，"
        "相位残差再乘以深度跨度的六次幂，层内头几何控制初始相位增益。"
        "六任务共享上述计算，任务只决定数据适配、训练配置及标准读出头。 [终版骨干](model.py)",
        "",
        "Triton 分别融合耦合场扫描与四元数扫描。耦合场将矩阵、隐藏态及递归权重尽量驻留片上，反向用分块边界重放中间状态。"
        "下表按单卡取缓存覆盖任务中的最大绝对误差，按张量汇总梯度。"
        "FP32 前向门槛为严格小于 1×10⁻⁵，梯度逐张量检查绝对容差 1×10⁻⁵、相对容差 1×10⁻⁴。"
        "两张显卡分别读取 equivalence_n1x.json 与 equivalence_rtx5070ti.json。各记录的跨重置梯度为零，重置尾部精确、BF16 有限、CUDA Graph 推理复现通过，"
        "冻结在线路径与在线重启的最大误差均为零。 [门禁代码](run_suite.py#L118)",
        "",
        "| 设备 | 任务数 | 融合前向最大误差 | 分段前向最大误差 | 整模前向最大误差 | 整模梯度最大误差 | 分段梯度最大误差 | 在线参考最大误差 | 自旋模长最大误差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    error_keys = ("fused_forward_max_abs", "streamed_forward_max_abs", "full_model_forward_max_abs",
                  "full_model_gradient_max_abs", "streamed_gradient_max_abs", "online_reference_max_abs", "spin_norm_max_abs")
    for platform, device in (("n1x", "N1X"), ("rtx5070ti", "RTX 5070 Ti")):
        audit = data["equivalence"][platform]
        values = " | ".join(f"{audit['max_abs'][key]:.2e}" for key in error_keys)
        lines.append(f"| {device} | {len(audit['records'])} | {values} |")
    kernel = data["kernel_bench"]
    if kernel:
        paired = kernel["coupled_timings"]
        conditions = "批量 16、长度 256、16 头、每头 16 维、FP32"
        variants = "，".join(f"{label} {kernel['variants'][key]['variants']} 个变体"
                            for key, label in (("_coupled_forward", "耦合前向"), ("_coupled_backward", "耦合反向"),
                                               ("_spin_forward", "自旋前向"), ("_spin_backward", "自旋反向")))
        lines += [
            "",
            f"N1X 双扫描诊断记录中，{variants}的最大寄存器溢出数均为零。"
            f"同一诊断中的耦合场微基准（{conditions}），融合前向 "
            f"{paired['forward']['triton_tokens_s']:,} 词元／秒，对逐拍 PyTorch 参考为 {paired['forward']['speedup']:.2f} 倍。"
            f"前向加反向为 {paired['forward+backward']['triton_tokens_s']:,} 词元／秒和 "
            f"{paired['forward+backward']['speedup']:.2f} 倍。上述数值限于记录中的微基准形状和对照实现，整模以正式计时及规模实测为准。",
        ]

    online = data["online"]
    ett = online["ett"]
    ett_head = ett["arms"][ARMS[2]]
    lunar_online = online["lunar"]
    lunar_head = lunar_online["arms"][ARMS[2]]
    online_timing = ett_head["across_stages_ms_per_prediction"]
    phases = ett["stage_order"]
    change = ett["head_vs_static_mse_percent"]
    ticks = ett_head["timed_steps"]
    phase_ticks = ett_head["stages"][phases[0]]["forecasts"]
    episodes = lunar_head["stages"]["nominal"]["episodes"]
    lines += [
        "",
        "## 三、单线程在线巡游与学习信号",
        "",
        f"任务 722 在 N1X 主机的 WSL2 单线程中央处理器上加载每项任务的种子 0 正式检查点。"
        f"时序覆盖官方测试行，每种运行方式 {phase_ticks:,} × {len(phases)} = {ticks:,} 个预测拍，"
        f"月面每种运行方式分 {len(lunar_online['stage_order'])} 个阶段，每阶段 {episodes} 回合。"
        f"预测的 {ett['horizon']} 拍未来目标到齐后才更新末层。单独记录的 {ett['label_only_tail_rows']} 拍尾部只补齐标签，"
        "未进入下述逐拍平均。月面在回合之间重置快状态，自适应方式保留慢状态、末层方式保留价值头。",
        "",
        "| 任务与阶段 | 静态基线 | 前向慢记忆 | 慢记忆＋末层更新 |",
        "|---|---:|---:|---:|",
    ]
    for model_task, field, digits in ((ett, "mean_mse", 4), (lunar_online, "mean_return", 2)):
        for stage in model_task["stage_order"]:
            values = [model_task["arms"][arm]["stages"][stage][field] for arm in ARMS]
            label = "时序均方误差" if model_task is ett else "月面平均回报"
            lines.append(f"| {label} · {STAGE_NAMES[stage]} | " + " | ".join(f"{value:.{digits}f}" for value in values) + " |")
    lines += [
        "",
        "| 任务 | 运行方式 | 阶段 | 前向均值 | 末层更新均值 | 总耗时均值 | 总耗时第 50 百分位 | 第 95 百分位 | 第 99 百分位 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, model_task in ((ETT, ett), (LUNAR, lunar_online)):
        for arm, label in zip(ARMS, ARM_LABELS, strict=True):
            for stage, row in model_task["arms"][arm]["stages"].items():
                timings = [row["forward_cpu"]["mean_ms"], row["online_update_cpu"].get("mean_ms"),
                           *(row["total_cpu"][key] for key in ("mean_ms", "p50_ms", "p95_ms", "p99_ms"))]
                values = " | ".join(f"{value:.3f}" if value is not None else "—" for value in timings)
                lines.append(f"| {task} | {label} | {STAGE_NAMES[stage]} | {values} |")
    lunar_timing = lunar_head["across_stages_ms_per_prediction"]
    frozen_return = lunar_online["arms"][ARMS[0]]["stages"]["nominal_return"]["mean_return"]
    slow_return = lunar_head["stages"]["nominal_return"]["mean_return"]
    lines += [
        "",
        "上表单位为毫秒。前向含状态写入，月面前向还含动作采样。末层列为有更新步的均值，时序总耗时另含预测记录。"
        "逐阶段百分位直接使用缓存值，仿真、扰动生成和打分在测量区间之外。三种运行方式依次测量，逐步时延受主机调度影响。",
        "",
        f"**时序收益。** 前向慢记忆组在漂移期与恢复期的均方误差均略高于静态基线。"
        f"加入末层更新后，相对静态基线，漂移期均方误差变化 {change['sensor_drift']:+.1f}%，"
        f"恢复期 {change['clean_recovery']:+.1f}%。按预测拍加权，前向 {online_timing['forward_cpu']:.3f} 毫秒，"
        f"末层更新 **+{online_timing['online_update_cpu']:.3f} 毫秒／拍**"
        f"（前向时间的 {100 * online_timing['online_update_cpu'] / online_timing['forward_cpu']:.1f}%），"
        f"含预测记录的总计 {online_timing['total_cpu']:.3f} 毫秒／拍。"
        "缓存中的更新使用后续可见的干净、经训练集标准化的标签。若部署时只能取得同样受扰的传感器读数，这一条件仍需复验。",
        "",
        f"**月面边界。** 慢记忆改善了传感器故障组回报，但回归名义时只有 {slow_return:.2f}，静态为 {frozen_return:.2f}。"
        f"局部时序差分更新改变了价值头，共 {lunar_head['head_updates']:,} 次，每步成本 {lunar_timing['online_update_cpu']:.3f} 毫秒，"
        f"完整模型步进与更新平均 {lunar_timing['total_cpu']:.3f} 毫秒。"
        "策略头与骨干参数冻结，两组慢记忆策略的动作哈希和回报一致。该计时覆盖同一检查点的模型步进，月面仿真另计。",
        "",
        "离线时间反向传播负责让骨干和读写机制获得跨时间的信用分配。在线慢状态只依赖当前可见信号，"
        "可以吸收重复结构，也可能把持续扰动写入记忆。观察分布变化本身不足以区分环境漂移和测量故障。"
        "有延迟校正目标时，末层可用缓存特征和手算梯度调整读出，内存与计算开销限于状态、延迟缓冲和读出头。"
        "对于需要改变表示或策略动作的故障，还缺少相应对照。 [在线巡游实现](online_tour.py)",
        "",
        f"![在线巡游误差、回报和耗时](figures/{FIGURE_NAMES[2]})",
        "",
        f"时序漂移与恢复期的末层组误差分别为 {ett_head['stages']['sensor_drift']['mean_mse']:.4f} 与 "
        f"{ett_head['stages']['clean_recovery']['mean_mse']:.4f}。月面在两种慢记忆方式下的回归名义回报都是 {slow_return:.2f}。",
    ]
    lines += render_scale_and_limits(data, font)
    return "\n".join(lines) + "\n"



def render_scale_and_limits(data, font):
    scale = data["scale"]
    protocol = scale["protocol"]
    length_rows = scale_rows(scale, V6, "A")
    param_rows = scale_rows(scale, V6, "B")
    rope_rows = scale_rows(scale, ROPE, "A")
    shortest, longest = length_rows[0], length_rows[-1]
    rope_short, rope_long = rope_rows[0], rope_rows[-1]
    timing_ratio = longest["train"]["cuda_median_ms"] / shortest["train"]["cuda_median_ms"]
    rope_ratio = rope_long["train"]["cuda_median_ms"] / rope_short["train"]["cuda_median_ms"]
    lines = [
        "",
        "## 四、可规模性与计算复杂度",
        "",
        f"N1X 完成 {len(scale['rows'])} 个配置，显存耗尽 {scale['oom_count']} 次。每次批量 {protocol['batch']}，"
        f"预热 {protocol['warmups']} 次，测量 {protocol['repeats']} 次，取 CUDA 事件耗时中位数，"
        "峰值为重复测量中的最大已分配显存。骨干训练口径含前向和参数反向，省略优化器。"
        f"推理解码口径为预填充后 {protocol['decode_ticks']} 个有状态单词元步，耗时排除预填充，"
        "峰值含已有状态。输入为固定种子的合成激活，参数 FP32，启用 BF16 自动混合精度，"
        "采用即时执行，关闭 CUDA Graph 和编译。 [实测脚本](bench_scale.py)",
        "",
        "固定模型几何时，耦合场与自旋递推每拍的计算量对序列长度为常量，整段骨干为 $O(T)$。"
        "有状态解码的递推状态不随上下文增长，训练仍需保留随长度增长的激活和分块边界。"
        "RoPE-Transformer 的全序列稠密注意力计算随 $T$ 平方增长，融合注意力可避免显式分配完整注意力矩阵。"
        "带键值缓存时，单步注意力计算和缓存容量随上下文近似线性增长。端到端曲线同时受固定调度成本、"
        "设备利用率和注意力后端影响。",
        "",
        f"约三百万参数下，长度从 {shortest['sequence_length']} 增至 {longest['sequence_length']}，"
        f"终版训练时延增为 {timing_ratio:.2f} 倍，吞吐由 {shortest['train']['tokens_per_second']:,.0f} 增到 "
        f"{longest['train']['tokens_per_second']:,.0f} 词元／秒。"
        f"RoPE 同段训练时延增为 {rope_ratio:.2f} 倍，吞吐由 {rope_short['train']['tokens_per_second']:,.0f} 增到 "
        f"{rope_long['train']['tokens_per_second']:,.0f} 词元／秒。RoPE 在这组长度下训练绝对吞吐更高，"
        "实测区间与样本数量只支持描述该次曲线。终版解码状态理论上恒定，观测到的总分配峰值含框架和输入缓冲。",
        "",
        "| 扩展轴 | 设置 | 实际参数 | 训练词元／秒 | 训练峰值显存 | 解码词元／秒 | 解码峰值显存 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, rows in (("约三百万参数", length_rows), ("固定长度 512", param_rows)):
        for row in rows:
            setting = f"长度 {row['sequence_length']:,}" if rows is length_rows else f"目标 {row['target_params']:,}"
            train, decode = row["train"], row["decode"]
            lines.append(f"| {label} | {setting} | {row['params']:,} | {train['tokens_per_second']:,.0f} | "
                         f"{train['peak_allocated_mib']:.1f} | {decode['tokens_per_second']:.1f} | "
                         f"{decode['peak_allocated_mib']:.1f} |")
    lines += [
        "",
        f"显存单位为兆二进制字节。固定长度 512、目标三千万参数档的五模型解码对照依次为 "
        + "、".join(f"{family} {scale_rows(scale, family, 'B')[-1]['decode']['tokens_per_second']:.1f}"
                   for family in FAMILIES) + " 词元／秒。",
        "",
        f"![训练、控制和扩展曲线](figures/{FIGURE_NAMES[1]})",
        "",
        f"终版在 N1X 从 {param_rows[0]['params']:,} 扩展至 {param_rows[-1]['params']:,} 参数时，训练峰值由 "
        f"{param_rows[0]['train']['peak_allocated_mib']:.1f} 增至 {param_rows[-1]['train']['peak_allocated_mib']:.1f}。"
        f"在序列扩展轴，终版解码 {shortest['decode']['tokens_per_second']:.1f} 至 "
        f"{longest['decode']['tokens_per_second']:.1f} 词元／秒，RoPE 为 "
        f"{rope_short['decode']['tokens_per_second']:.1f} 至 {rope_long['decode']['tokens_per_second']:.1f}。",
        "",
        "## 五、版本消融与阶段跃迁",
        "",
        "| 阶段 | A4 长度 128 | Parity 长度 256 | MQAR-256 长度 512 | ETTm1-H96 干净误差 | LunarLander-v3 名义回报 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ablation_tasks = ("A4", "Parity", MQAR, ETT, LUNAR)
    for name, cards in data["ablation"].items():
        lines.append("| " + " | ".join([name, *(metric(cards[task], task) for task in ablation_tasks)]) + " |")
    stage_rows = data["ablation"]
    opened, coupled = stage_rows["六代初版开环"], stage_rows["六代耦合场"]
    formal = data["formal"]
    parity_s1 = series(formal[V6], "Parity", "L256")[1] * 100
    v6_composite = formal[V6][LUNAR]["metrics"]["composite"]["mean"]
    mamba_composite = formal["Mamba2"][LUNAR]["metrics"]["composite"]["mean"]
    checks = [
        ("N1X", data["equivalence"]["n1x"]["runtime"]),
        ("RTX 5070 Ti", data["equivalence"]["rtx5070ti"]["runtime"]),
    ]
    lines += [
        "",
        "开环与耦合场来自项目归档中的正式原值，具体种子、设备、源路径与参数在摘要中。阶段间可能同时改变训练配方、"
        "硬件与参数，早期时序和键值的若干点也只有一个种子。这些是阶段记录，可定位跃迁发生在哪个版本。",
        "",
        f"![四个阶段的可核实读数](figures/{FIGURE_NAMES[3]})",
        "",
        f"引入耦合场后，MQAR-256 长度 512 的单种子从 {metric(opened[MQAR], MQAR)} 到 "
        f"{metric(coupled[MQAR], MQAR)}，而 A4 的改善延续到统一自旋终版。"
        f"月面名义回报逐阶段上升，终版 Parity 仍只有两颗种子满分。",
        "",
        "## 六、局限、复现环境与 AGENTS.md 合规",
        "",
        f"- **跨种子稳定性。** Parity 长度 256 的种子 1 仅 {parity_s1:.2f}%。"
        f"从缓存重算，月面综合扰动终版 {v6_composite:+.2f}、Mamba2 {mamba_composite:+.2f}"
        "（按两位小数，研究台账使用约 +9.03），名义成绩无法替代抗扰成绩。",
        f"- **视觉与历史锚点。** 终版视觉 {formal[V6][VISION]['metrics']['top1']['mean']:.2%}，"
        f"Mamba2 为 {formal['Mamba2'][VISION]['metrics']['top1']['mean']:.2%}。"
        "历史 NeuroGraph v8.5 的干净与压力时序均方误差均更低，A4 和月面名义也更高。实验设置见历史记录。",
        "- **推理覆盖。** 在线巡游只有种子 0，规模曲线使用合成激活，正式对照只记录训练、验证和相应滚动耗时。"
        "这些测量缺少车载长跑、热稳态、整机功耗、调度抖动和可证明的最坏时延上界。",
        "",
        "实验环境以原始门禁记录为准。",
        "",
    ]
    for device, runtime in checks:
        lines.append(f"- {device} · `{runtime['os']}`，Python {runtime['python']}，"
                     f"PyTorch {runtime['torch']}，CUDA {runtime['cuda']}，Triton {runtime['triton']}。")
    lines += [
        "",
        f"规模实测代码基线为 `{scale['runtime']['git_head']}`，同时记录了脚本、模型与内核哈希。"
        "报告可在 WSL2 从仓库根目录按下述命令重建，生成器读取正式结果、历史归档与原始计时中的标量。",
        "",
        "```bash",
        '/root/.cache/agtc-neurofield-v2/venv/bin/python -W error "算法/脑区网络研究/runs/neurofield_v6/report_v6.py"',
        "```",
        "",
        f"图表使用 {font}。完整的三种子统计、各任务设备、规范锚点、归档路径、设备门禁、分阶段耗时百分位及参数规模实测均见"
        " [紧凑指标摘要](summary_v6.json)。",
        "",
        "**车载交付状态。** 本工作聚焦离线模型架构与算法验证，核心层采用固定形状状态与静态张量运算，"
        "无输入值驱动的控制分支，参考后端、调试及在线模式开关由调用方指定。"
        "当前 Python、PyTorch 与 Triton 研究代码用于开发机与主机实验。迁移链路为模型导出、"
        "固定状态逐拍读写和任务头的 C++ 或 Rust 编译实现，覆盖 `model.py`、`triton_scan.py` 与 `online_tour.py` 的对应语义。"
        "车载 C++／Rust 推理运行时移植与 RK3588 实板性能、功耗及故障恢复验收尚待完成。"
        "板端负载、控制周期、截止时间及延迟、抖动、资源、温度和功耗限值待定。"
        "当前主机与 WSL2 测试不能替代板端实测，车端验收待验证。 [项目约束](../../../../AGENTS.md)",
    ]
    return lines


def main():
    font = setup_fonts()
    data = collect()
    data["figure_font"] = font
    summary = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(summary) >= 500_000:
        summary = (json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    if len(summary) >= 500_000:
        raise ValueError(f"摘要超过 500 千字节上限：{len(summary):,} 字节")
    FIGURES.mkdir(exist_ok=True)
    for plot in (figure_orthobench, figure_speed, figure_online, figure_ablation):
        plot(data)
    (HERE / "summary_v6.json").write_bytes(summary)
    (HERE / "REPORT.md").write_text(render_report(data, font), encoding="utf-8", newline="\n")
    score = data["six_dimension_scores"][V6]["geometric_mean"]
    print(f"六维几何总分 {score:.2f}／100，摘要 {len(summary):,} 字节，字型 {font}。")


if __name__ == "__main__":
    main()

