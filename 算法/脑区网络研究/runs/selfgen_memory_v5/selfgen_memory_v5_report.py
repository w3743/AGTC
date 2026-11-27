"""Aggregate paired v5 results and render the research artifacts."""

import csv
import json
import os
from pathlib import Path
import statistics
from collections import defaultdict
import hashlib

ROOT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(ROOT / "selfgen_memory_v5_mplcache")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from selfgen_memory_v5_audit import audit_run, check_rows, verify_frozen_weights
from selfgen_memory_v5_study import A_ARMS, B_ARMS, C_ARMS, RHO, paired

NAMES = {
    "v5_mi_homeo_k2": "MI + homeostasis",
    "v5_mamba_blind_gate": "Blind-gated Mamba",
    "v5_transformer": "Transformer",
    "v5_protect_grow_residual": "Prototype + residual",
    "v5_protect_grow_cov": "Low-variance covariance",
    "v5_dynamic_pool_expand": "Dynamic pool (20)",
    "v5_fixed_pool_protect": "Fixed pool (16)",
    "v5_mamba_full_finetune": "Mamba, full fine-tune",
    "v5_transformer_full_finetune": "Transformer, full fine-tune",
    "v5_residual_reject_12": "拒识旧模式（12 槽）",
    "v5_residual_competing": "旧／新原型竞争（12 槽）",
    "v5_mamba_blind_gate_full_finetune": "盲门控 Mamba 全参微调",
}
COLORS = ("#126b68", "#db713e", "#455997", "#927350")
SCHEDULES = {"distributed_1of8": "分散 1/8", "late_1of8": "迟到 1/8"}
GROUPS = {"old": range(6), "mid": range(6, 8), "new": range(8, 10), "all": range(10)}


def rate(counts):
    pairs = list(counts)
    denominator = sum(n for _, n in pairs)
    return sum(k for k, _ in pairs) / denominator if denominator else None


def bank_rate(rows, streams, bank):
    tallies = [row["dispatch"][i] for row in rows for i in streams]
    return rate((row[bank], sum(row)) for row in tallies)


def acc(rows, group):
    return rate(row["per_stream"][str(i)] for row in rows for i in GROUPS[group]
                if str(i) in row["per_stream"])


def stat(values):
    vals = list(values)
    return dict(mean=statistics.mean(vals), sd=statistics.stdev(vals) if len(vals) > 1 else 0.,
                seeds=vals)


def combine(values):
    return {name: stat(sample) for name, sample in values.items() if None not in sample}


def index(records, arm, rho=None):
    return next(r for r in records if r["arm"] == arm and r.get("rho") == rho)


def row_metrics(row):
    values = {"accuracy": row["accuracy"], ("triple" if row["queries_per_trajectory"] == 3 else "all_correct"): row["all_correct"],
              "aged_512": rate([row["aged_512"]])}
    values.update({f"q{ix}": rate([pair]) for ix, pair in enumerate(row["per_query"], 1)})
    if "gate" in row:
        for t, g in row["gate"].items():
            values[f"precision_{t}"] = rate([(g["tp"], g["tp"] + g["fp"])])
            values[f"recall_{t}"] = rate([(g["tp"], g["positives"])])
            values[f"fpr_{t}"] = rate([(g["fp"], g["negatives"])])
    if "write_mi_bits" in row:
        values["route_mi_bits"] = row["write_mi_bits"]
    return values


def summarize(data):
    sets = list(data["seeds"].values())
    a, b, c = [], [], []
    for arm in A_ARMS:
        buckets = defaultdict(lambda: defaultdict(list))
        for seed in sets:
            for row in index(seed["A"], arm)["evaluations"]:
                key = row["length"], row["condition"], row["fleet"]
                for m, val in row_metrics(row).items():
                    buckets[key][m].append(val)
        for (length, condition, fleet), stats in buckets.items():
            a.append(dict(arm=arm, length=length, condition=condition, fleet=fleet,
                          **combine(stats)))
    for rho in RHO:
        for arm in B_ARMS:
            stats = defaultdict(list)
            for seed in sets:
                run = index(seed["B"], arm, rho)
                rows = run["evaluations"]
                for group in ("old", "mid", "all"):
                    stats[group].append(acc(rows, group))
                stats["old_reference"].append(acc(run["old_reference"], "old"))
                if "dispatch" in rows[0]:
                    stats["old_dispatch"].append(bank_rate(rows, GROUPS["old"], 0))
                    stats["new_dispatch"].append(bank_rate(rows, GROUPS["mid"], 1))
            b.append(dict(rho=rho, arm=arm, **combine(stats)))
    for arm in C_ARMS:
        stats = defaultdict(list)
        for seed in sets:
            run = index(seed["C"], arm)
            rows = run["evaluations"]
            for group in GROUPS:
                stats[group].append(acc(rows, group))
            stats["old_stage0"].append(acc(run["before"][0], "old"))
            stats["old_stage1"].append(acc(run["before"][1], "old"))
            stats["mid_stage1"].append(acc(run["before"][1], "mid"))
            if "dispatch" in rows[0]:
                for group, bank in zip(("old", "mid", "new"), (0, 1, 2), strict=True):
                    if rows[0]["pool"] == 20 or bank < 2:
                        stats[f"{group}_dispatch"].append(bank_rate(rows, GROUPS[group], bank))
        c.append(dict(arm=arm, **combine(stats)))
    return dict(A=a, B=b, C=c)



def load_followup(data):
    base = ROOT / "selfgen_memory_v5_artifacts" / "followup"
    if not base.exists():
        return None
    environment = json.loads((base / "selfgen_memory_v5_environment.json").read_text(encoding="utf-8"))
    source = ROOT / "selfgen_memory_v5_followup" / "selfgen_memory_v5_followup.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == environment["source_sha256"]
    outcomes, aggregate = {}, {}
    for seed, phases in data["seeds"].items():
        directory = base / f"seed{seed}"
        b = json.loads((directory / "selfgen_memory_v5_B.json").read_text(encoding="utf-8"))
        c = json.loads((directory / "selfgen_memory_v5_C.json").read_text(encoding="utf-8"))
        partnered = next(r for r in phases["B"] if r.get("rho") == .60)
        paired([partnered, *b])
        paired([phases["C"][0], c])
        assert b[0]["protected_detector"] == b[1]["protected_detector"]
        assert b[0]["incoming"] is None and b[1]["incoming"]["batches"] == 16
        assert b[0]["train"][1]["frozen_before"] == b[1]["train"][1]["frozen_before"]
        assert b[0]["train"][1]["stream_support"] == b[1]["train"][1]["stream_support"] == [6, 7]
        assert [stage["stream_support"] for stage in c["train"]] == [list(range(6)), [6, 7], [8, 9]]
        for record, is_b in [*((row, True) for row in b), (c, False)]:
            rows, weights = record["evaluations"], record["weights"]
            path = directory / weights["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == weights["sha256"]
            check_rows(record)
            verify_frozen_weights(path, record)
            key = record["arm"]
            bucket = aggregate.setdefault(key, defaultdict(list))
            for group in ("old", "mid", "all") if is_b else GROUPS:
                bucket[group].append(acc(rows, group))
            if is_b:
                bucket["old_dispatch"].append(bank_rate(rows, GROUPS["old"], 0))
                bucket["new_dispatch"].append(bank_rate(rows, GROUPS["mid"], 1))
            else:
                bucket["old_stage0"].append(acc(record["before"][0], "old"))
                bucket["mid_stage1"].append(acc(record["before"][1], "mid"))
        outcomes[seed] = {"B_followup": b, "C_followup": [c]}
    pilot_path = base.with_name("followup_pilot") / "seed0" / "selfgen_memory_v5_B.json"
    return dict(environment=environment, seeds=outcomes,
                pilot=json.loads(pilot_path.read_text(encoding="utf-8")),
                aggregate={arm: combine(stats) for arm, stats in aggregate.items()})


def all_experiments(data, seed):
    phases = data["seeds"][seed]
    if data.get("followup"):
        phases = {**phases, **data["followup"]["seeds"][seed]}
    return phases



def evaluation_count(row, metric):
    if metric == "accuracy":
        return row["total"][1]
    if metric in ("triple", "all_correct"):
        return row["trajectories"]
    if metric.startswith("q"):
        return row["per_query"][int(metric[1:]) - 1][1]
    if metric == "aged_512":
        return row["aged_512"][1]
    name, _, threshold = metric.partition("_")
    if threshold in row.get("gate", {}):
        gate = row["gate"][threshold]
        return {"precision": gate["tp"] + gate["fp"], "recall": gate["positives"],
                "fpr": gate["negatives"]}[name]
    return ""


def write_curves(data):
    fields = ("experiment", "seed", "arm", "rho", "stage", "kind", "step", "fleet",
              "length", "condition", "metric", "value", "sample_count", "sha256")
    out = ROOT / "curves.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for seed in data["seeds"]:
            for phase, records in all_experiments(data, seed).items():
                for record in records:
                    key = dict(experiment=phase, seed=seed, arm=record["arm"], rho=record.get("rho"))
                    for stage, tr in enumerate(record["train"]):
                        for step in tr["trends"]:
                            for metric in ("loss", "accuracy", "triple"):
                                writer.writerow(dict(**key, stage=stage, kind="train", step=step["step"],
                                                     metric=metric, value=step[metric],
                                                     sha256=tr["train_sha256"]))
                    previous_eval = record.get("before", [])
                    if "old_reference" in record:
                        previous_eval = [record["old_reference"]]
                    first_stage = len(record["train"]) - 1 - len(previous_eval)
                    for stage, rows in enumerate([*previous_eval, record["evaluations"]], first_stage):
                        for row in rows:
                            eval_key = dict(**key, stage=stage, kind="eval", fleet=row["fleet"],
                                            length=row["length"], condition=row["condition"],
                                            sha256=row["sha256"])
                            for m, v in row_metrics(row).items():
                                if v is not None:
                                    writer.writerow(dict(**eval_key, metric=m, value=v,
                                                         sample_count=evaluation_count(row, m)))
                            for stream, (correct, total) in row["per_stream"].items():
                                writer.writerow(dict(**eval_key, metric=f"stream_{stream}",
                                                     value=correct / total, sample_count=total))


def metric_line(ax, xs, rows, key, color, label, style="-"):
    means = [100 * row[key]["mean"] for row in rows]
    sd = [100 * row[key]["sd"] for row in rows]
    ax.errorbar(xs, means, yerr=sd, label=label, color=color, ls=style, lw=2, marker="o",
                ms=5, capsize=2)


def draw(agg, followup=None):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold"})
    fig, axs = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax in axs.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Percent")
    a, b, c = agg["A"], agg["B"], agg["C"]
    for ax, metric, title in ((axs[0, 0], "accuracy", "A · Per-answer accuracy"),
                              (axs[0, 1], "triple", "A · All three answers correct")):
        for k, arm in enumerate(A_ARMS):
            for condition, label, style in (("distributed_1of8", "distributed", "-"),
                                            ("late_1of8", "late", "--")):
                rows = [r for r in a if r["arm"] == arm and r["condition"] == condition
                        and r["fleet"] == "heldout"]
                metric_line(ax, (512, 1024), rows, metric, COLORS[k], NAMES[arm] if style == "-" else None,
                            style)
        ax.set_xticks([512, 1024])
        ax.set_xlabel("Prefix frames")
        ax.set_title(title, loc="left")
    axs[0, 0].legend(fontsize=7.5, loc="lower left")
    axs[0, 1].text(.53, .87, "Solid: distributed 1/8\nDashed: late 1/8",
                   transform=axs[0, 1].transAxes, fontsize=8.5)
    for ax, key, title in ((axs[0, 2], "old", "B · Old six streams"),
                           (axs[1, 0], "mid", "B · Two new streams")):
        for k, arm in enumerate(B_ARMS):
            rows = [r for r in b if r["arm"] == arm]
            metric_line(ax, RHO, rows, key, COLORS[k], NAMES[arm])
        ax.axhline(100 / 16, color="#999999", lw=1, ls=":")
        ax.set_xticks(RHO, ["0.00", "0.35", "0.60"])
        ax.set_xlabel("Latent overlap ρ")
        ax.set_title(title, loc="left")
    if followup:
        extra = followup["aggregate"]["v5_residual_competing"]
        for ax, key in ((axs[1, 0], "mid"), (axs[1, 1], "new_dispatch")):
            ax.errorbar([.60], [extra[key]["mean"] * 100], yerr=[extra[key]["sd"] * 100],
                        color="#272a2d", marker="D", ms=5, capsize=2, ls="none",
                        label="Incoming prototypes (follow-up)")
    axs[1, 0].legend(fontsize=7.3, loc="upper center")
    ax = axs[1, 1]
    for k, arm in enumerate(B_ARMS[:2]):
        metric_line(ax, RHO, [r for r in b if r["arm"] == arm], "new_dispatch", COLORS[k], NAMES[arm])
    ax.set_xticks(RHO, ["0.00", "0.35", "0.60"])
    ax.set_xlabel("Latent overlap ρ")
    ax.set_title("B · New events sent to new pool", loc="left")
    ax.legend(fontsize=7.5, loc="lower left")
    ax = axs[1, 2]
    tick = np.arange(4)
    width = .19
    for k, item in enumerate(c):
        groups = [item[group] for group in GROUPS]
        shift = (k - 1.5) * width
        ax.bar(tick + shift, [100 * i["mean"] for i in groups], width, color=COLORS[k],
               label=NAMES[item["arm"]], yerr=[100 * i["sd"] for i in groups],
               error_kw={"elinewidth": .8, "capsize": 2})
    ax.set_xticks(tick, ("Stage 0\n6 streams", "Stage 1\n2 streams", "Stage 2\n2 streams", "All 10"))
    ax.set_title("C · Final 10-stream prefix", loc="left")
    ax.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2)
    fig.suptitle("Selfgen memory v5 | Paired seeds 0–2, held-out synthetic vehicles", fontsize=17,
                 fontweight="bold")
    fig.supxlabel("Error bars show sample SD across three seeds. Chance per answer is 6.25%.",
                  fontsize=9)
    fig.savefig(ROOT / "selfgen_memory_v5_results.png", dpi=180)
    plt.close(fig)


def pct(row, metric, sd=True):
    if metric not in row:
        return "—"
    r = row[metric]
    return f'{100*r["mean"]:.2f} ± {100*r["sd"]:.2f}%' if sd else f'{100*r["mean"]:.2f}%'


def table(headers, rows):
    def row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([row(headers), row(["---"] * len(headers)), *(row(x) for x in rows)])


def point_delta(a, b, key):
    return f'{(a[key]["mean"] - b[key]["mean"])*100:+.2f}'


def followup_text(data):
    result = data.get("followup")
    if not result:
        return []
    scores = result["aggregate"]
    reject = "v5_residual_reject_12"
    compete = "v5_residual_competing"
    gated = "v5_mamba_blind_gate_full_finetune"
    return [
        "## 同预算补充复核",
        ("高重叠下，旧池拒识规则会接纳部分新事件。补充组从同一个 12 槽 Stage 0 检查点分叉，"
         "两臂均为 7,884 活跃 MAC，并与 B 的 ρ=0.60 共享正式训练和评估流。"
         "竞争臂在 Stage 1 前 16 批中暂存 32 维新流观测，前 8 批拟合四个新原型，"
         "后 8 批标定阈值，随后清空缓存。第 16 批起从满足余弦与重构阈值的旧、新原型中择优，"
         "保持旧原型逐位不变。拒识臂有同样数量的槽，其中的新原型槽处于禁用状态。"
         "两臂在预训练前都屏蔽初始池面向新查询的未训练读出。"),
        table(["ρ=0.60", "旧 6 流", "新 2 流", "8 流平均", "旧事件进旧池", "新事件进新池"],
              ((NAMES[arm], *(pct(scores[arm], m) for m in
                ("old", "mid", "all", "old_dispatch", "new_dispatch"))) for arm in (reject, compete))),
        ("seed 0 短跑中，两臂的新流答题准确率分别为 "
         f"{acc(result['pilot'][0]['evaluations'], 'mid'):.2%} 与 "
         f"{acc(result['pilot'][1]['evaluations'], 'mid'):.2%}。"),
        (f"竞争臂相对同形状拒识臂的新事件分流提高 {point_delta(scores[compete], scores[reject], 'new_dispatch').lstrip('+')}"
         f" 个百分点，新流答题提高 {point_delta(scores[compete], scores[reject], 'mid').lstrip('+')} 个百分点。"
         "补充复核的验证范围是 B 的 ρ=0.60，主表的 B/C 结果保留原先方法。"),
        ("为区分全参微调遗忘与普通 Mamba 的训练困难，C 同数据、同活跃预算追加 A 中的盲门控 Mamba，"
         "各阶段继续训练全部可训练参数。"),
        table(["C 的盲门控基线", "初始旧流", "Stage 1 结束时中流", "最终旧流", "最终中流", "最终新流", "最终十流"],
              [(NAMES[gated], *(pct(scores[gated], m) for m in
               ("old_stage0", "mid_stage1", "old", "mid", "new", "all")))]),
    ]


def write_report(data):
    a, b, c = [data["aggregate"][name] for name in "ABC"]
    evidence = data["audit"]
    replays = data.get("training_replay", {})
    compared_batches = sum(r["regenerated_batches"] for r in replays.values())
    pilot_root = ROOT / "selfgen_memory_v5_artifacts" / "pilot_verified" / "seed0"
    pilot = {phase: json.loads((pilot_root / f"selfgen_memory_v5_{phase}.json").read_text(encoding="utf-8"))
             for phase in "ABC"}
    cp, cf = c[:2]
    rows_a = [r for r in a if r["fleet"] == "heldout"]
    observations = [r["degradation"] for seed in data["seeds"].values()
                    for r in seed["A"][0]["evaluations"] if r["fleet"] == "heldout"]
    drop = sum(r["dropped"] for r in observations) / sum(r["channels"] for r in observations)
    thermal = statistics.mean(r["thermal_rms"] for r in observations)
    satur = statistics.mean(r["saturation_rms"] for r in observations)
    clips = sum(r["clipped"] for r in observations)
    plot = "![三种子答题、分流和三阶段结果](selfgen_memory_v5_results.png)"
    out = [
        "# selfgen_memory_v5",
        ("在 RTX 5070 Ti 上完成 A／B／C 的三个配对种子（0、1、2）。"
         f"两轮无回放后，动态池的十流共存总准确率为 {pct(cp, 'all')}，"
         f"固定池为 {pct(cf, 'all')}。第三阶段两流的差值为 {point_delta(cp, cf, 'new')} 个百分点。"
         "这些结果来自具有退化和留出车辆配置的合成传感实验。"),
        plot, "## 实验口径",
        ("每个种子生成独立固定的 32 维随机正交混叠。模型每帧只观察 32 个浮点值，"
         "读出时才收到查询流号。写入有效位、包位置、车型、传感通道掩码、阶段真值和数据生成参数"
         "均不作为模型输入。每个流首次写入一次，再在各流间随机安排四次不同值覆盖。"
         "每题有 16 类，按最近一次真实到达计算目标。训练长度 64、96、128，评估 512／1,024"
         " 帧的分散与迟到 1/8，两者每包仅收一帧。"),
        ("训练六个合成车辆配置，主表评估四个独立留出配置，A 另测四个强退化配置及配对的"
         "无附加退化前缀。每车固定的邻道耦合、逐通道增益和静态偏置作用于同一潜空间，"
         "再加入 tanh 压缩、截断、指数热漂移和慢周期漂移。每通道帧有 1.2% 概率保持上一帧值、"
         "0.25% 概率叠加脉冲。每集随机固定置零 4 或 5 个通道，期望掉线率恰为 15%。"
         "干净对照仍保留基础背景噪声、稀疏伪尖峰和包到达日程。"
         f"A 留出车型实际掉线 {drop:.2%}，热漂移和 tanh 压缩改变量的全帧 RMS "
         f"分别为 {thermal:.4f} 和 {satur:.4f} 个归一化单位，附加硬限幅触发 {clips} 次。"),
        ("正式每个预训练 1,280 步，每次适应 480 步，批大小 24。AdamW 的预训练／适应学习率"
         "为 0.003／0.004。512 帧每个场景和种子有 256 条轨迹，两种日程合计 512 条。"
         "A 每条轨迹问 3 题。B/C 从同一写入前缀询问全部在场流，每次读出独立提交 3 题，"
         "尾组用重复查询补齐，统计时丢弃补齐项。每个八流／十流轨迹分别重复执行三次／四次前缀计算。"
         "单位为三个种子的算术均值 ± 样本标准差，"
         "三种子分别保留在 summary.json。"),
        ("在短跑中，A 的微柱臂在留出车型的 512／1,024 帧两种日程平均为 "
         f"{statistics.mean(r['accuracy'] for r in pilot['A'][0]['evaluations']):.2%}。"
         "ρ=0.60 的短跑中，高重叠让一部分新事件被误认成旧模式。因此正式结果对分流和读出分别计数。"
         "短跑阶段使用更少步数，检查结果保留在 pilot_verified 中。"),
        "## A · 退化和跨配置外推",
        table(["模型", "帧长", "到达", "逐题", "第 1 题", "第 2 题", "第 3 题", "三题全对",
               "写门精准率", "写门召回率"],
              ((NAMES[r["arm"]], r["length"], SCHEDULES[r["condition"]],
                *(pct(r, m) for m in ("accuracy", "q1", "q2", "q3", "triple", "precision_0.1", "recall_0.1")))
               for r in rows_a)),
        ("写门指标按大于 0.1 的有效开门帧计算，真实包到达帧为正类。Mamba 统计其盲输入门。"
         "Transformer 用软注意力读取，因而此处写门指标为空。summary.json 另有大于 0 的开门统计、"
         "背景误开率、事件到查询至少 512 帧的子集以及微柱路由互信息。"),
        table(["模型", "帧长", "干净", "同车型留出轨迹", "留出车型", "强退化留出车型"],
              ((NAMES[arm], length, *(
                f"{statistics.mean(r['accuracy']['mean'] for r in a if r['arm'] == arm and r['length'] == length and r['fleet'] == fleet):.2%}"
                for fleet in ("clean", "seen", "heldout", "stress")))
               for arm in A_ARMS for length in (512, 1024))),
        "## B · 非正交重叠下的无回放新增",
        ("ρ 定义为单位新特征在旧支持空间上的投影范数。地址和每个载荷特征都独立满足"
         "该投影强度，正交盲混叠前后相同。第二跳对前两阶段联合支持计算。传感退化发生在"
         "混叠后，会改变观测余弦，因此表中的 ρ 是已知的潜空间控制量。"),
        table(["ρ", "模型", "旧 6 流", "新 2 流", "8 流平均", "旧事件留在旧池", "新事件进新池"],
              ((f'{r["rho"]:.2f}', NAMES[r["arm"]], *(pct(r, m) for m in
                ("old", "mid", "all", "old_dispatch", "new_dispatch"))) for r in b)),
        ("残差臂用高能、低尖峰占比的未标注旧帧拟合球面原型，联合判定最大正向余弦与"
         "投影到原型方向后的绝对重构误差。旧池无法解释时开放新池。各池还有独立的非线性"
         "一步预测残差写门。协方差对照沿用 v4 的七个最小特征值方向、归一化 L1 投影和"
         "0.995 分位阈值夹限。两个 B 微柱臂共用 Stage 0 的权重、形状和活跃边数，每个 ρ"
         " 都从该检查点分叉，训练只含 6–7。"),
        table(["预训练结构", "适应前旧六流单域前缀"],
              ((NAMES[r["arm"]], pct(r, "old_reference")) for r in b if r["rho"] == 0.)),
        ("由 ρ=0.00 到 0.60，残差臂新流准确率变化 "
         f"{point_delta(index(b, B_ARMS[0], .60), index(b, B_ARMS[0], 0.), 'mid')}"
         " 个百分点，协方差臂变化 "
         f"{point_delta(index(b, B_ARMS[1], .60), index(b, B_ARMS[1], 0.), 'mid')}"
         " 个百分点。正交条件也受通道损坏与温漂影响，表中分流率量化了这一部分失效。"),
        "## C · 6→8→10 流连续扩展",
        table(["模型", "Stage 0 旧 6 流", "Stage 1 中 2 流", "Stage 2 新 2 流", "十流平均"],
              ((NAMES[r["arm"]], *(pct(r, m) for m in GROUPS)) for r in c)),
        table(["模型", "初始 6 流前缀／旧流", "8 流前缀／旧流", "8 流前缀／中流",
               "十流前缀／旧事件进旧池", "中事件进中池", "新事件进新池"],
              ((NAMES[r["arm"]], *(pct(r, m) for m in
                ("old_stage0", "old_stage1", "mid_stage1", "old_dispatch", "mid_dispatch", "new_dispatch"))) for r in c)),
        ("Stage 0 分配 12 柱。按累计正写入量确认已用柱后封存整组，保留各柱的投影、"
         "状态更新、读出、路由、稳态状态与连线掩码。Stage 1 的 4 个空闲柱只用流 6–7"
         " 发育。两个容量臂共用这一检查点。Stage 2 只用流 8–9。动态臂在容量达到 16 后"
         "追加 4 柱，固定臂只训练两个新流的读出，允许读已有 16 柱状态。固定臂无新写池，"
         "低置信新事件回落到最近阶段的旧写池，会在混合轨迹上冲掉中流状态。"
         "主实验初始池的未训练新查询读出仍参与新流预测，其权重保持冻结。"
         "这里测到的是同时保护已占用池的容量边界，16 柱的其他重分配策略尚未验证。"),
        ("每个阶段的原型、阈值与协方差只能用同阶段的训练配置独立窗口拟合。"
         "进入下一阶段前释放原始标定窗口，之后只读取摘要。两个容量臂逐位比对先前池。"
         "B/C 全参基线的旧参数可继续更新。训练日志逐步汇总实际包流集合，"
         "确认 Stage 1 只有 6–7，Stage 2 只有 8–9。"),
        *followup_text(data),
        "## 计算、审计和可复现性",
        ("沿用 v4 的单前缀、三问活跃 MAC 口径，三种架构的正门帧为 7,884 MAC。"
         "微柱固定选择一个池中的两个不同柱。公共计入预测器、平方能量、写门与 16 个路由分数，共 1,188 MAC。"
         "每个活跃柱计入 2,560 个投影 MAC、3×40 个状态与残差合成 MAC，"
         "再逐条计入内部活跃边。A／B／C 的派发投影分别为 0／224／384 MAC，"
         "对应每柱最终内部活跃边 668／556／476。扩到 20 柱后仍按两个活跃柱计数。"
         "两份 FP32 柱状态由 5,120 字节增至 6,400 字节，读出权重和工作区另计。"),
        ("Mamba 计入输入嵌入、输入投影、深度卷积、选择性状态因子、步长和状态合成，"
         "盲门臂另计写门。Transformer 计入输入嵌入、K/V 和每帧贡献的三问注意力点积与加权和。"
         "激活、归一化、比较、索引、闭门短路、未摊入前缀的查询末端读出、存储与内存带宽"
         "另有实成本。生长前半段的边数低于正式推理预算。PyTorch 实验使用批量遮罩，"
         "另有逐帧稀疏 CPU 参考实现核对输出、两个目的柱和逐边 MAC。"
         "没有依据这些计数推断端到端时延或功耗。"),
        (f"独立审计复核 {evidence['records']} 条模型记录、{evidence['evaluation_rows']} 条评估记录、"
         f"{evidence['checksums']} 个阶段／评估／权重摘要，并重建 {evidence['regenerated_eval_batches']}"
         f" 个首份配对评估批次。{evidence['frozen_stages']} 个受保护适应阶段逐位核验通过。"
         f"另用最终动态权重逐帧复算 {evidence['sparse_checkpoint_frames']} 帧。"
         + (f"独立重建全部 {compared_batches:,} 个训练批次并比对阶段摘要。" if compared_batches else "") +
         "9 项 CPU 测试覆盖潜空间投影、传感退化、同前缀答案、原型与绝对残差、纯生长、"
         "跨两轮参数保护和扩容前后的逐帧活跃 MAC。"),
        (f"远端环境为 {data['environment']['device']}，显存 {data['environment']['gpu']['memory.total']} MiB，"
         f"PyTorch {data['environment']['torch']}，CUDA {data['environment']['cuda']}。"
         "CUDA 入口用单进程锁及 nvidia-smi 检查，三种子串行运行。"),
        ("在包含本目录 Python 源码的远端 venv 中可运行 "
         "`python -B test_selfgen_memory_v5.py`、`python -B selfgen_memory_v5_study.py pilot`、"
         "`python -B selfgen_memory_v5_study.py formal` 和 `python -B selfgen_memory_v5_report.py`。"
         "正式记录、权重和源文件摘要一起保留。"),
        "## 交付边界",
        ("本研究为桌面 GPU 上的离线模型与合成车辆压力测试，训练和评估流程使用 Python/PyTorch。"
         "模拟跨车漂移限制在同一潜空间下的传感器通道差异。实际车辆传感日志、独立整车域迁移、"
         "极端时间同步故障、RK3588 实际负载下的控制周期和尾延迟、资源、功耗、温度及异常恢复"
         "仍待实测，目标硬件预算与验收限值待定。"),
        ("Mamba 和 Transformer 结论限于本预算、模型实现、初始化与训练课程。单种子极端值、"
         "基线训练不收敛和随重叠变化的路由误差可从汇总文件追溯。三种子适合衡量重复性，"
         "样本标准差不构成跨车总体置信区间。"),
    ]
    (ROOT / "README.md").write_text("\n\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = audit_run(ROOT)
    data["aggregate"] = summarize(data)
    data["followup"] = load_followup(data)
    replays = ROOT / "selfgen_memory_v5_train_audit.json"
    if replays.exists():
        data["training_replay"] = json.loads(replays.read_text(encoding="utf-8"))
    (ROOT / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                                       encoding="utf-8")
    write_curves(data)
    draw(data["aggregate"], data["followup"])
    write_report(data)
    print(json.dumps(data["audit"], indent=2))
