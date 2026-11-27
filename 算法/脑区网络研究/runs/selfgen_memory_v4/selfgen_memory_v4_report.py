"""Validate paired experiment artifacts and generate the Chinese report and figure."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "selfgen_memory_v4_artifacts"
SEEDS = (0, 1, 2)
LENGTHS = (64, 128, 256, 512, 1024)
CONDITIONS = ("distributed_1of8", "distributed_2of8", "late_1of8", "late_2of8")
PRESSURES = ("分散 1/8", "分散 2/8", "迟到 1/8", "迟到 2/8")
COLUMNS, STATIC, UNGATED, TRANSFORMER = ("v4_mi_homeo_k2", "v4_static_k2", "v4_mamba_matched",
                                       "v4_transformer_matched")
MAMBA = "v4_mamba_matched_blind_gate"
ARMS = (COLUMNS, STATIC, MAMBA, TRANSFORMER, UNGATED)
PROTECTED, PROTECTED_INITIAL = "protect_grow_novel_write", "protect_grow"
METHODS = (PROTECTED, PROTECTED_INITIAL, "columns_full_finetune", "mamba_full_finetune",
           "transformer_full_finetune")
SCOPES = ("old", "new", "old_in_mixed", "new_in_mixed")
RATES, SAVES = (.0012, .003, .006), (0, 16, 32, 64, 128, 256)
LABEL = {COLUMNS: "Growing K=2", STATIC: "Static K=2", MAMBA: "Mamba + blind gate",
         TRANSFORMER: "Causal Transformer", UNGATED: "Mamba (initial)",
         PROTECTED: "Protect + novel write", PROTECTED_INITIAL: "Initial protect",
         "columns_full_finetune": "K=2 full", "mamba_full_finetune": "Mamba full",
         "transformer_full_finetune": "Transformer full"}
COLORS = dict(zip(ARMS, ("#08665e", "#67a293", "#ac4b21", "#6e58a3", "#78878d"), strict=True))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def same(values, label):
    check(len(set(values)) == 1, f"Pairing failed: {label}")
    return list(values)[0]


def mean(values):
    return float(np.mean(list(values)))


def bits(row):
    packed = np.frombuffer(bytes.fromhex(row["correct_packed"]), dtype=np.uint8)
    return np.unpackbits(packed, count=row["questions"]).reshape(-1, 3)


def paired_interval(rows, seed):
    rng = np.random.default_rng(seed)
    distribution = []
    for a, b in rows:
        delta = (bits(a).astype(float) - bits(b)).mean(1)
        sample = rng.integers(len(delta), size=(3000, len(delta)))
        distribution.append(delta[sample].mean(1))
    return np.quantile(np.mean(distribution, axis=0), [.025, .975]).tolist()


def main_data():
    training, evals, hashes = {}, {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            root = DATA / ("mamba_control" if arm == MAMBA else "formal")
            stem = f"{arm}_seed{seed}"
            train = read(root / (stem + ".json"))
            check(train["weights_sha256"] == sha(root / (stem + ".pt")), f"weights {stem}")
            check(train["prefix_macs"] == 7884, f"MACs {stem}")
            rows = read(root / (stem + "_eval.json"))
            expected = [(length, cond) for length in LENGTHS for cond in CONDITIONS]
            check([(row["length"], row["condition"]) for row in rows] == expected, f"grid {stem}")
            training[(seed, arm)] = train
            evals[(seed, arm)] = {(x["length"], x["condition"]): x for x in rows}
        hashes[seed] = dict(train=same([training[(seed, a)]["train_sha256"] for a in ARMS], seed),
                            evaluation={f"{l}_{c}": same([evals[(seed, a)][(l, c)]["sha256"]
                                                        for a in ARMS], (seed, l, c))
                                        for l in LENGTHS for c in CONDITIONS})
    return training, evals, hashes


def aggregate_main(evals):
    cells, by_length, paired, route = [], [], [], {}
    for length in LENGTHS:
        for arm in ARMS:
            arms = [evals[(s, arm)] for s in SEEDS]
            per_seed = [mean(group[(length, c)]["accuracy"] for c in CONDITIONS) for group in arms]
            by_length.append(dict(arm=arm, length=length, accuracy=mean(per_seed), seeds=per_seed))
            for cond in CONDITIONS:
                rows = [group[(length, cond)] for group in arms]
                aged_count = np.sum([x["aged_512"] for x in rows], axis=0).tolist()
                cells.append(dict(arm=arm, length=length, condition=cond,
                                  accuracy=mean(x["accuracy"] for x in rows),
                                  triple=mean(x["triple"] for x in rows),
                                  aged_512=aged_count, seeds=[x["accuracy"] for x in rows]))
        if length >= 512:
            for c, cond in enumerate(CONDITIONS):
                for a, arm in enumerate(ARMS[1:]):
                    rows = [(evals[(s, COLUMNS)][(length, cond)], evals[(s, arm)][(length, cond)])
                            for s in SEEDS]
                    delta = [x["accuracy"] - y["accuracy"] for x, y in rows]
                    paired.append(dict(arm=arm, length=length, condition=cond, delta=mean(delta),
                                       seed_deltas=delta, ci=paired_interval(rows, 711 + length + 4*c + a)))
    for arm in (COLUMNS, STATIC):
        route[arm] = []
        for seed in SEEDS:
            rows = [x for key, x in evals[(seed, arm)].items() if key[0] >= 512]
            joint = np.sum([x["routes"] for x in rows], axis=0)
            written = np.sum([x["writing_routes"] for x in rows], axis=0)
            gate = np.sum([x["gate_counts"] for x in rows], axis=0).tolist()
            route[arm].append(dict(seed=seed, counts=joint.tolist(), write_counts=written.tolist(),
                                   mi=mi(joint), write_mi=mi(written), gate_counts=gate))
    return dict(cells=cells, lengths=by_length, paired=paired, routing=route)


def mi(counts):
    joint = counts / counts.sum()
    expected = joint.sum(0)[None, :] * joint.sum(1)[:, None]
    occupied = joint > 0
    return float((joint[occupied] * np.log2(joint[occupied] / expected[occupied])).sum())


def non_dominated(points, older, newer):
    def dominates(a, b):
        av, bv = (a[older], a[newer]), (b[older], b[newer])
        return av[0] >= bv[0] and av[1] >= bv[1] and av != bv
    return [p for p in points if not any(dominates(q, p) for q in points)]


def continual_data():
    root = DATA / "continual"
    baselines, branches, seeds = {}, {}, {}
    updated_gate = DATA / "continual_gate"
    calibration, confirm = {}, {}
    for seed in SEEDS:
        baseline = read(root / f"selfgen_memory_v4_baseline_seed{seed}.json")
        baselines[seed] = baseline
        pre = [read(root / "selfgen_memory_v4_pretrain" / f"{arm}_seed{seed}.json")
               for arm in (COLUMNS, MAMBA, TRANSFORMER)]
        check(same([x["train_sha256"] for x in pre], seed) == baseline["old_pretrain_sha256"],
              f"Pretrain data {seed}")
        for row in pre:
            check(row["weights_sha256"] == sha(root / "selfgen_memory_v4_pretrain" /
                                             f"{row['arm']}_seed{seed}.pt"), "pretrain weights")
        adapt_hash = []
        for method in METHODS:
            for rate in RATES:
                directory = updated_gate if method == PROTECTED else root
                path = directory / f"{method}_seed{seed}_lr{rate:.4f}.json"
                info = read(path)
                adapt_hash.append(info["adaptation_sha256"])
                check(info["evaluation_sha256"] == baseline["hashes"], "Continual evaluation pairing")
                check(info["weights_sha256"] == sha(path.with_suffix(".pt")), "Continual weights")
                check(tuple(p["step"] for p in info["points"]) == SAVES, "Missing continual checkpoint")
                if method in (PROTECTED, PROTECTED_INITIAL):
                    check(all(p["frozen_scalars_bitwise"] > 0 for p in info["points"]),
                          "Protected branch missing bitwise audit")
                branches[(seed, method, rate)] = info
        seeds[seed] = dict(pretrain=baseline["old_pretrain_sha256"],
                           adaptation=same(adapt_hash, seed), evaluation=baseline["hashes"])
        calibration[seed] = read(updated_gate / f"selfgen_memory_v4_novelty_seed{seed}.json")
        followup = read(DATA / "continual_confirmation" / f"selfgen_memory_v4_confirmation_seed{seed}.json")
        expected = {(method, rate) for method in METHODS for rate in RATES}
        actual = {(r["method"], r["rate"]) for r in followup["records"]}
        check(expected == actual, "Missing confirmations")
        check(followup["hashes"] != baseline["hashes"], "Confirmation holdout domain")
        confirm[seed] = followup
    points = []
    for method in METHODS:
        for rate in RATES:
            records = [branches[(seed, method, rate)] for seed in SEEDS]
            for step, group in zip(SAVES, zip(*(r["points"] for r in records), strict=True), strict=True):
                acc = {scope: mean(item["evaluations"][scope]["accuracy"] for item in group)
                       for scope in SCOPES}
                arm = records[0]["arm"]
                base = mean(baselines[s]["baselines"][arm]["old"]["accuracy"] for s in SEEDS)
                points.append(dict(method=method, rate=rate, step=step, base_old=base,
                                   retention_delta=acc["old"] - base, **acc))
    adapted = [p for p in points if p["step"] > 0]
    isolated = non_dominated(adapted, "old", "new")
    mixed = non_dominated(adapted, "old_in_mixed", "new_in_mixed")
    return dict(baselines=baselines, branches=list(branches.values()), hashes=seeds,
                points=points, isolated_frontier=isolated, mixed_frontier=mixed,
                improved_novelty_calibration=calibration, confirmation=confirm)


def audits(training):
    lesions = {arm: [read(DATA / "lesion" / f"{arm}_seed{s}.json") for s in SEEDS]
               for arm in (COLUMNS, STATIC)}
    for a, b in zip(lesions[COLUMNS], lesions[STATIC], strict=True):
        check(a["calibration_sha256"] == b["calibration_sha256"] and
              a["holdout_sha256"] == b["holdout_sha256"], "Unpaired causal audit")
    root = DATA / "native"
    manifest = read(root / "selfgen_memory_v4_native_manifest.json")
    for seed, item in manifest.items():
        check(item["trained_columns_sha256"] == training[(int(seed), COLUMNS)]["weights_sha256"]
              and item["trained_mamba_sha256"] == training[(int(seed), MAMBA)]["weights_sha256"],
              "Native export did not use training checkpoints")
        check(sha(root / item["weights"]) == item["weights_sha256"], "Native weights transfer")
        for trace in item["traces"].values():
            check(sha(root / trace["file"]) == trace["file_sha256"], "Native trace transfer")
    hosts = {}
    for host in ("x86_64", "arm64_wsl2"):
        directory = root / host
        path = directory / "selfgen_memory_v4_native_summary.json"
        if host != "x86_64" and not path.exists():
            continue
        result = read(path)
        check(len(result["records"]) == 6, "Missing native cases")
        for row in result["records"]:
            check(row["verification"]["passed"] and sha(directory / row["raw"]) == row["raw_sha256"],
                  "Native verification or transfer failed")
        check(result["source_sha256"] == sha(ROOT / "selfgen_memory_v4_bench.cpp"), "Native C++ digest")
        hosts[host] = result
    return lesions, dict(manifest=manifest, hosts=hosts)


def save_curves(path, data):
    fields = ("stage", "arm", "seed", "step", "length", "condition", "scope", "lr",
              "accuracy", "triple", "train_ce", "val128", "mi_bits",
              "p50_us", "p95_us", "p99_us", "n", "sha256")
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for record in data["training"]:
            for row in record["trends"]:
                writer.writerow(dict(stage="training", arm=record["arm"], seed=record["seed"],
                                     sha256=record["train_sha256"], step=row["step"],
                                     accuracy=row["accuracy"], triple=row["triple"],
                                     train_ce=row["ce"], val128=row["val128"]))
        for group in data["evaluation"]:
            for row in group["rows"]:
                writer.writerow(dict(stage="evaluation", arm=group["arm"], seed=group["seed"],
                                     length=row["length"], condition=row["condition"],
                                     accuracy=row["accuracy"], triple=row["triple"],
                                     n=row["questions"], sha256=row["sha256"], mi_bits=row.get("mi")))
        for branch in data["continual"]["branches"]:
            for point in branch["points"]:
                for scope, row in point["evaluations"].items():
                    writer.writerow(dict(stage="continual", arm=branch["method"], seed=branch["seed"],
                                         step=point["step"], length=512, condition="late_1of8",
                                         scope=scope, lr=branch["rate"], accuracy=row["accuracy"],
                                         triple=row["triple"], n=row["questions"],
                                         train_ce=point["last_train_ce"],
                                         sha256=branch["evaluation_sha256"][scope]))
        for seed, result in data["continual"]["confirmation"].items():
            for row in result["records"]:
                for scope, stat in row["evaluations"].items():
                    writer.writerow(dict(stage="confirmation", arm=row["method"], seed=seed,
                                         step=row["step"], length=512, condition="late_1of8",
                                         scope=scope, lr=row["rate"], accuracy=stat["accuracy"],
                                         triple=stat["triple"], n=stat["questions"],
                                         sha256=result["hashes"][scope]))
        for host, group in data["native"]["hosts"].items():
            for run in group["records"]:
                for arm, model in run["timing"].items():
                    for scope, values in model.items():
                        writer.writerow(dict(stage="native", arm=arm, seed=run["seed"],
                                             length=run["length"], condition=host, scope=scope,
                                             p50_us=values["p50"], p95_us=values["p95"],
                                             p99_us=values["p99"], n=values["n"], sha256=run["raw_sha256"]))


def plot(data):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), layout="constrained")
    main, cl = data["main"], data["continual"]
    ax = axes[0, 0]
    counts = np.asarray(main["routing"][COLUMNS][0]["counts"])
    fraction = counts / counts.sum(1)[:, None]
    im = ax.imshow(fraction, cmap="YlGnBu", vmin=0, vmax=.5, aspect="auto")
    ax.set(xticks=range(16), yticks=range(8), xlabel="Microcolumn", ylabel="Hidden event stream",
           title=f"Routing specialization · seed 0 · {main['routing'][COLUMNS][0]['mi']:.2f} bit")
    fig.colorbar(im, ax=ax, shrink=.88, label="Fraction of Top-2 selections")
    ax = axes[0, 1]
    for arm in ARMS:
        rows = [r for r in main["lengths"] if r["arm"] == arm]
        x = [r["length"] for r in rows]
        y = [100*r["accuracy"] for r in rows]
        ax.fill_between(x, [100*min(r["seeds"]) for r in rows],
                        [100*max(r["seeds"]) for r in rows], alpha=.12, color=COLORS[arm])
        ax.plot(x, y, "-o", label=LABEL[arm], color=COLORS[arm], ms=3.8)
    ax.set_xscale("log", base=2)
    ax.axvspan(256, 1080, color="#172f49", alpha=.045)
    ax.set(xticks=LENGTHS, xticklabels=LENGTHS, ylim=(0, 103), xlabel="Observed frames",
           ylabel="Accuracy per question (%)", title="Held-out length extrapolation")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=.18)
    ax = axes[1, 0]
    for method, color in zip(METHODS, ("#08665e", "#78878d", "#619abb", "#ac4b21", "#6e58a3"), strict=True):
        pts = [p for p in cl["points"] if p["method"] == method and p["step"] > 0]
        ax.scatter([100*p["old"] for p in pts], [100*p["new"] for p in pts],
                   color=color, s=18, alpha=.48, label=LABEL[method])
        line = sorted(non_dominated(pts, "old", "new"), key=lambda p: p["old"])
        ax.plot([100*p["old"] for p in line], [100*p["new"] for p in line],
                color=color, lw=1.4)
        mixed = sorted(non_dominated(pts, "old_in_mixed", "new_in_mixed"),
                       key=lambda p: p["old_in_mixed"])
        ax.plot([100*p["old_in_mixed"] for p in mixed], [100*p["new_in_mixed"] for p in mixed],
                "--", color=color, marker="x", ms=3, alpha=.8)
    ax.set(xlim=(0, 101), ylim=(0, 101), xlabel="Old-stream accuracy (%)",
           ylabel="New-stream accuracy (%)", title="New writes without replay · 512 frames")
    ax.legend(loc="lower left", frameon=False, fontsize=8, borderaxespad=.9,
              title="Dashed: old and new share a trace", title_fontsize=8)
    ax.grid(alpha=.17)
    ax = axes[1, 1]
    host = data["native"]["hosts"]["x86_64"]["aggregate"]
    labels = ["512 p50", "512 p95", "512 p99", "1024 p50", "1024 p95", "1024 p99"]
    x = np.arange(6)
    for off, key, label, color in ((-.19, "columns", "Sparse K=2", COLORS[COLUMNS]),
                                   (.19, "mamba", "Gated Mamba", COLORS[MAMBA])):
        y = [host[str(n)][key]["prefix"][p] for n in (512, 1024) for p in ("p50", "p95", "p99")]
        ax.bar(x + off, y, .34, label=label, color=color, alpha=.9)
    ax.set_yscale("log")
    ax.set_ylim(top=2.25 * max(host[str(n)]["mamba"]["prefix"]["p99"] for n in (512, 1024)))
    ax.set(xticks=x, xticklabels=labels, ylabel="Microseconds per frame (log scale)",
           title="Native single-thread x86-64 latency")
    ax.tick_params(axis="x", labelrotation=22)
    ax.grid(axis="y", alpha=.17)
    ax.legend(loc="upper center", frameon=False, ncols=2)
    fig.suptitle("Self-generated event memory v4 · blind continuous observations",
                 fontsize=17, fontweight="bold")
    fig.savefig(ROOT / "selfgen_memory_v4_results.png", dpi=180)
    plt.close(fig)


def pct(x):
    return f"{100*x:.2f}%"


def pp(x):
    return f"{100*x:+.2f}"


def table(rows):
    header, *body = rows
    return ["| " + " | ".join(str(x) for x in row) + " |"
            for row in (header, ["---"] * len(header), *body)]


def headline_stats(data):
    main, cl, hosts = data["main"], data["continual"], data["native"]["hosts"]
    coords = {(r["arm"], r["length"]): r["accuracy"] for r in main["lengths"]}
    growth_diff = [coords[(COLUMNS, l)] - coords[(STATIC, l)] for l in (512, 1024)]
    best = {m: max((p for p in cl["points"] if p["method"] == m and p["step"] > 0),
                   key=lambda p: (p["new"], p["old"])) for m in METHODS}
    x86 = hosts["x86_64"]["aggregate"]
    return coords, growth_diff, best, x86


def section_main(lines, data):
    main = data["main"]
    lines += ["## 盲混叠长时记忆", "",
              "生成器每条轨迹写入八个初值和四次覆盖。每次发送原有八个候选位置，"
              "独立保留一个或两个接收帧。分散覆盖贯穿时间轴，迟到覆盖集中在最后 20% 区间。"
              "查询读取实际最后到达值。训练长度最多 128，正式留出为 64、128、256、512、1,024，"
              "每个种子每格 384 集，每集三题。", "",
              "训练模型只接收 32 维连续浮点前缀、查询时的整数问题和最后的答案。"
              "生成器把连续载荷、潜在流方向、低频漂移、全维高斯噪声和随机伪尖峰一起乘以随机正交矩阵。"
              "每种子固定一张矩阵，所有组共享该种子矩阵。伪尖峰与真实事件的能量区间相交。"
              "路由接受当前观测和一步预测误差，写门同样学习连续输入和预测误差的线性项及能量项。"
              "有效帧和流 ID 标注只用于运行后的评估。各组在最后一帧之后收到相同信息量的查询。", "",
              "训练统一使用 1,536 次 AdamW、批量 24、学习率 0.003。两种 K=2 都以模型自身写门强度"
              "加权估算路由互信息，并在前半程使用唤醒率 EMA 稳态阈值。发育组按休眠边的梯度纯增边八次，"
              "第 768 次更新后冻结拓扑。固定组从等度数掩码开始，其中固定每列柱间四条边，"
              "柱内每个神经元 12 或 13 条入边。固定和发育组共享初始化权重抽样，掩码及增长时点不同。", "",
              "初版 Mamba 的首个正式种子在长程留出接近随机水平。保留其全部结果，再追加盲门控 Mamba。"
              "追加前固定配方，在相同 7,884 MACs 下由连续观测学习的门调制 ZOH 时间步长。"
              "所有种子重训并使用同批次留出。后续持续学习和原生 C++ 以这一组为 Mamba 对照。"
              "Transformer 是单层两头全长 KV 因果注意力，拥有可学习的相对时距偏置。", "",
              "下表每格为三种子等权的逐题准确率 / 三题全对率。逐题随机水平 6.25%。", ""]
    rows = [["长度", "压力", "K=2 生长", "K=2 固定", "Mamba 盲门控", "Transformer", "Mamba 初版"]]
    lookup = {(r["arm"], r["length"], r["condition"]): r for r in main["cells"]}
    for length in (512, 1024):
        for condition, pressure in zip(CONDITIONS, PRESSURES, strict=True):
            cells = [lookup[(arm, length, condition)] for arm in ARMS]
            rows.append([length, pressure, *(f"{pct(x['accuracy'])} / {pct(x['triple'])}" for x in cells)])
    lines += table(rows) + ["", "配对差按生长 K=2 减对照计算，以百分点计。95% 区间在固定"
                           "训练种子内对整集成对自举 3,000 次并等权汇总，反映评估样本波动。", ""]
    rows = [["长度", "压力", "固定 K=2", "Mamba 盲门控", "Transformer"]]
    paired = {(p["arm"], p["length"], p["condition"]): p for p in main["paired"]}
    for length in (512, 1024):
        for cond, pressure in zip(CONDITIONS, PRESSURES, strict=True):
            row = [length, pressure]
            for arm in (STATIC, MAMBA, TRANSFORMER):
                x = paired[(arm, length, cond)]
                row.append(f"{pp(x['delta'])} [{pp(x['ci'][0])}, {pp(x['ci'][1])}]")
            rows.append(row)
    lines += table(rows)
    lines += ["", "1,024 帧中事件年龄至少 512 帧的逐题计数来自真实末次到达时间。", ""]
    rows = [["压力", "题数", "K=2 生长", "K=2 固定", "Mamba 盲门控", "Transformer"]]
    for cond, pressure in zip(CONDITIONS, PRESSURES, strict=True):
        counts = [lookup[(a, 1024, cond)]["aged_512"] for a in ARMS[:-1]]
        rows.append([pressure, counts[0][1], *(pct(h / total) for h, total in counts)])
    lines += table(rows) + ["", "### 互信息、写门和因果专精", "",
                            "按有效接收帧统计两个硬路由选择。随后用模型写门强度 ≥ 0.1 重算写入路由"
                            "互信息和命中率。均匀八流的互信息理论上限为 3 bit。", ""]
    rows = [["组", "种子", "Top-2 MI（bit）", "有效写入 MI（bit）", "事件开门率 ≥ 0.1",
             "背景开门率 ≥ 0.1"]]
    for arm in (COLUMNS, STATIC):
        for r in main["routing"][arm]:
            event, background, _, _, opened, leaked = r["gate_counts"]
            rows.append([arm, r["seed"], f"{r['mi']:.3f}", f"{r['write_mi']:.3f}",
                         pct(opened/event), pct(leaked/background)])
    lines += table(rows)
    lines += ["", "单柱双分离固定目标流 S0、S2。先在独立 192 集选择两个偏好相反的微柱，"
              "再在 384 个 512 帧迟到 1/8 留出集里，屏蔽该柱写入并保留其它柱及原路由。"
              "四项定向差的整集配对 95% 区间下界均大于零时通过。", ""]
    rows = [["组", "种子", "S0 / S2 偏好柱", "消融 A 后 S0 / S2 损失（pp）",
             "消融 B 后 S0 / S2 损失（pp）", "严格双分离"]]
    for arm, results in data["lesions"].items():
        for seed, x in enumerate(results):
            rows.append([arm, seed, " / ".join(map(str, x["columns"])),
                         *(" / ".join(pp(f) for f in ds) for ds in x["drops"]),
                         "通过" if x["passed"] else "未通过"])
    lines += table(rows)


def section_continual(lines, data, best):
    cl = data["continual"]
    lines += ["", "## 新写入语义的持续学习", "",
              "每个架构从头用同一前六流数据预训练。K=2 预训练时开放 12 柱，保留 4 个低容量空闲柱。"
              "后两流有独立载荷代码本，其信号与旧流信号严格正交。背景噪声仍覆盖全维空间。"
              "适应只训练新两流的初值、覆盖和最后到达值，逐批检查旧流零回放。"
              "新流事件到达时必须更新状态，未来查询只指定流。", "",
              "保护生长从切换前的两份独立无标注旧观测估计协方差和选择阈值。"
              "初版用四个低方差轴的最大绝对投影触发空闲池，并共享旧门。"
              "首轮显示新流路由和写门都有漏检，全部初版分支留档。"
              "后续版本改用七个低方差投影的绝对值和，以观测能量归一化。"
              "以这七个投影及一步预测残差能量训练空闲池路由，同时启用独立的无有效位写门。"
              "新分支沿用原有 256 路由 MACs 份额，分为 224 投影、28 读出和 4 残差权重。"
              "按帧选择其中一个全局写门。", "",
              "旧池输入投影、内部及入边、旧读出、一步预测与旧写门逐位保护。"
              "旧池的柱间入边只读取旧池，旧读出忽略空闲池。"
              "保护组每个评估点都执行逐位核对。对照 K=2 全量组也成长空闲池并开放全部参数，"
              "所有柱在同一个 Top-K 内竞争。Mamba 和 Transformer 进行全量更新。", "",
              "三学习率 0.0012、0.003、0.006，更新至 256 步。每个检查点在 512 帧迟到 1/8 的"
              "旧流独立、新流独立及二者同前缀的两个查询组评估，各 192 集。二混合组共享完全"
              "相同的传感前缀。独立新流包含两条流，三道题中一条会重复。"
              "以下列出每方法独立新流准确率最高的已更新点，以及同一点的混合性能。", ""]
    rows = [["方法", "学习率 / 更新", "旧流切换前", "旧流", "新流", "混合旧流", "混合新流"]]
    for method, p in best.items():
        rows.append([method, f"{p['rate']:.4f} / {p['step']}", pct(p["base_old"]),
                     *(pct(p[scope]) for scope in SCOPES)])
    lines += table(rows) + ["", "所有种子及学习率的逐点成绩、联合非支配点和实际增长曲线"
                           "均保存在 summary.json。横轴以绝对旧流准确率表示。"
                           "与各自切换前旧流分数的差额也另行记录。", ""]
    for k, label, old, new in (("isolated_frontier", "独立轨迹", "old", "new"),
                               ("mixed_frontier", "旧新共存轨迹", "old_in_mixed", "new_in_mixed")):
        pairs = [f"{p['method']}（{p['rate']:.4f} / {p['step']}，{pct(p[old])} / {pct(p[new])}）"
                 for p in sorted(cl[k], key=lambda x: -x[old])]
        lines.append(f"- **{label}联合前沿** " + "、".join(pairs) + "。")
    picked = best[PROTECTED]
    routed = collect_novel_coverage(cl, picked)
    lines += ["", f"在保护生长所选步数和学习率，混合前缀中 S6 / S7 的实质写入且进入"
              f"空闲池的有效到达比例为 {pct(routed[0])} / {pct(routed[1])}。", "",
              "另外用独立的 384 集一格、相同压力和长度复核 256 步权重。下表每方法采用上表"
              "选出的学习率。标明复核时的实际步数。", ""]
    rows = [["方法", "学习率 / 更新", "旧流", "新流", "混合旧流", "混合新流"]]
    for method, p in best.items():
        rows_for_method = [next(r for r in cl["confirmation"][seed]["records"]
                                if r["method"] == method and r["rate"] == p["rate"]) for seed in SEEDS]
        rows.append([method, f"{p['rate']:.4f} / 256",
                     *(pct(mean(r["evaluations"][scope]["accuracy"] for r in rows_for_method))
                       for scope in SCOPES)])
    lines += table(rows)
    lines += ["", "保护区参数逐位不变只保证参数冻结。新颖性投影的分流误差、"
              "混合前缀对预测残差的影响和少数高能背景误写仍可降低行为保留率。"
              "这里的 4 柱容量和旧新低重叠由实验预留，后续要评估重叠、新流数量扩大及可塑容量耗尽。"]


def collect_novel_coverage(cl, picked):
    records = [branch for branch in cl["branches"] if branch["method"] == PROTECTED
               and branch["rate"] == picked["rate"]]
    numerator, denominator = np.zeros(2), np.zeros(2)
    for record in records:
        item = next(pt for pt in record["points"] if pt["step"] == picked["step"])
        eval_ = item["evaluations"]["new_in_mixed"]
        numerator += np.asarray(eval_["writing_routes"])[6:, 12:].sum(1)
        denominator += np.asarray(eval_["routes"])[6:].sum(1)
    return numerator / denominator


def section_native(lines, data):
    native = data["native"]["hosts"]
    lines += ["", "## 原生 C++ 单线程逐帧推理", "",
              "从三种子的正式 FP32 检查点导出 K=2 与盲门控 Mamba 权重。C++ 对 K=2 写入时直接"
              "访问选中两柱及其 CSR 边，闭门帧更新一步预测的输入缓存后立即返回。"
              "Mamba 缓存因果卷积和选择性状态，复用每状态的静态衰减系数，并每状态仅执行一次 expm1。"
              "两者共用输入，逐帧对照列状态、局部前驱状态、写门及 Mamba 全状态，并对照查询 logits、"
              "活动帧选柱及输出类别。每长度每种子包含四种压力各一条轨迹。", "",
              "同一 C++20 源码使用 -O3 -march=native。计时线程固定到一个逻辑核，"
              "每个数据集预热两条轨迹后重复 24 次，交错模型执行顺序。计时包括逐帧路由和状态更新，"
              "三条末尾查询单独计时，无 I/O。下表从同长度三个种子合并原始测量，"
              "保留空计时器开销。Windows 默认时钟不足以解析部分闭门帧，最终以绑核后的不变 TSC "
              "测量，使用三次 80 ms 墙钟窗校准。WSL2 ARM64 使用本机单调时钟。", ""]
    rows = [["平台", "长度", "阶段", "K=2 p50 / p95 / p99（μs）",
             "Mamba p50 / p95 / p99（μs）", "每架构样本数"]]
    for host, report in native.items():
        for length in ("512", "1024"):
            numbers = report["aggregate"][length]
            for scope, display in (("prefix", "所有前缀帧"), ("event", "真事件帧"),
                                   ("write", "K=2 实际开门帧"), ("query", "末尾逐题")):
                a, b = (numbers[m][scope] for m in ("columns", "mamba"))
                check(a["n"] == b["n"], "Unmatched native timing subset")
                fmt = lambda x: " / ".join(f"{x[k]:.3f}" for k in ("p50", "p95", "p99"))
                rows.append([host, length, display, fmt(a), fmt(b), a["n"]])
    lines += table(rows) + [""]
    for host, report in native.items():
        rows = [row["verification"] for row in report["records"]]
        caps = {k: max(r[k] for r in rows) for k in ("columns_state_max", "columns_logits_max",
                                                    "mamba_state_max", "mamba_logits_max")}
        match = sum(r["predictions_equal"] for r in rows)
        routed = sum(r["active_routes_equal"] for r in rows)
        timer = max(r["clock_p50_us"] for r in rows)
        timer_source = rows[0]["clock_source"]
        cpu = report["before"]["architecture"]
        if host == "x86_64" and report["before"]["snapshot"]:
            cpu_record = report["before"]["snapshot"]["cpu"]
            cpu = cpu_record["Name"].strip()
        lines.append(f"- **{host}** · {cpu}。K=2 状态 / logits 最大绝对误差 "
                     f"{caps['columns_state_max']:.2e} / {caps['columns_logits_max']:.2e}，"
                     f"Mamba {caps['mamba_state_max']:.2e} / {caps['mamba_logits_max']:.2e}。"
                     f"{match} 个原生预测及 {routed} 个活动路由均匹配。空计时器 p50 最高 "
                     f"{timer:.3f} μs（{timer_source}）。")
    lines += ["", "原始逐帧计时和主机快照位于 native 子目录。稀疏逐帧 p50 受闭门帧比例影响，"
              "真事件子集和 K=2 实际开门的配对帧更接近高写入工况。"
              "主机快照提供测量前后的系统负载及可读取的时钟信息，"
              "CPU 温度、持续热稳态、功耗及车辆异常工况尚待实测。"]
    if "arm64_wsl2" not in native:
        lines.append("ARM64 WSL2 数据缺失，原生结论限于 x86-64。")


def write_markdown(data):
    coords, growth, best, x86 = headline_stats(data)
    pilot = data["pilot"]
    mi_mean = mean(r["mi"] for r in data["main"]["routing"][COLUMNS])
    strict = sum(r["passed"] for r in data["lesions"][COLUMNS])
    winner = best[PROTECTED]
    m = x86["1024"]["mamba"]["prefix"]["p50"]
    k = x86["1024"]["columns"]["prefix"]["p50"]
    write_k = x86["1024"]["columns"]["write"]["p50"]
    write_m = x86["1024"]["mamba"]["write"]["p50"]
    lines = ["# 自生成拓扑与盲混叠事件记忆 v4", "",
             "![路由热力图、长程外推、持续学习前沿和原生时延](selfgen_memory_v4_results.png)", "",
             f"- **盲混叠合成长程。** 发育 K=2 在 512 / 1,024 帧达到 "
             f"**{pct(coords[(COLUMNS, 512)])} / {pct(coords[(COLUMNS, 1024)])}**。"
             f"盲门控 Mamba 为 {pct(coords[(MAMBA,512)])} / {pct(coords[(MAMBA,1024)])}，"
             f"Transformer 为 {pct(coords[(TRANSFORMER,512)])} / {pct(coords[(TRANSFORMER,1024)])}。"
             f"相对固定 K=2 的均值差为 {pp(growth[0])} / {pp(growth[1])} pp。"
             f"流—柱互信息 {mi_mean:.3f} bit，严格单柱双分离 {strict}/3。",
             f"- **无回放新增写入。** 保护生长的新流最高点在独立轨迹达到旧 "
             f"**{pct(winner['old'])}** / 新 **{pct(winner['new'])}**，"
             f"同一点在混合前缀达到旧 {pct(winner['old_in_mixed'])} / 新 {pct(winner['new_in_mixed'])}。",
             f"- **原生 x86-64。** 1,024 帧单步 p50 为 **{k:.3f} / {m:.3f} μs**"
             f"（稀疏 K=2 / Mamba），K=2 实际开门帧为 {write_k:.3f} / {write_m:.3f} μs。"
             "两架构 FP32 状态与 logits 最大绝对误差均低于 1e-4。",
             "", f"seed 0 先完成 256 次更新的短跑，独立长程留出逐题均值 "
             f"{pct(pilot['cross_long_accuracy'])}、MI {pilot['mean_mi']:.3f} bit。"
             "按运行前设置的 30% 与 0.5 bit 双门槛转入正式实验。", ""]
    section_main(lines, data)
    section_continual(lines, data, best)
    section_native(lines, data)
    lines += ["", "## 预算、配对和复现", "",
              "预算口径包括传感前缀线性投影、稀疏边和递推内积或融合乘加。"
              "前缀线性写门及其能量归约计入门预算。归一化、索引、张量布局、逐元素乘法、非线性"
              "与仅出现三次的查询层开销独立计时。Transformer 的三道查询与每个前缀 KV 的"
              "打分及带权读取折合每前缀帧。", ""]
    lines += table([["组", "前缀逻辑 MACs", "分解"],
                    ["K=2 生长 / 固定", "7,884", "6,546 + 2 × (509 + 4 × 40)"],
                    ["Mamba 盲门控", "7,884", "32 × 35 + 77 × (35 + 4 + 2 × 8 + 2 × 16) + 65"],
                    ["Transformer", "7,884", "32 × 54 + 2 × 54² + 6 × 54"],
                    ["Mamba 初版", "7,884", "32 × 32 + 70 × (32 + 4 + 2 × 8 + 2 × 23)"]])
    lines += ["", "这是完整结构的逐帧固定上界，两种 K=2 的任意两柱在长程正式评估中成本一致。"
              "纯生长期每柱初始 127 条柱内边和一条柱间边，故早期训练和适应中的空闲柱成本较低。"
              "闭门短路还减少原生实际执行量。查询和 ARM64 的实测结果按平台分别报告。", "",
              "SHA-256 计入输入、查询、目标和生成元数据。每种子各主训练组、压力格、旧流预训练组、"
              "新流分支及对照评估均通过配对校验。单测涵盖混叠、无有效位、因果性、到达值、"
              "纯生长预算和保护区逐位冻结。", ""]
    hashes = [["种子", "主训练 SHA-256", "旧流预训练 SHA-256", "适应 SHA-256"]]
    for seed in SEEDS:
        hashes.append([seed, data['hashes'][seed]['train'], data['continual']['hashes'][seed]['pretrain'],
                       data['continual']['hashes'][seed]['adaptation']])
    lines += table(hashes)
    env = data["gpu_environment"]["formal"]
    lines += ["", f"GPU 环境为 {env['cuda_device']}、PyTorch {env['torch']}、CUDA "
              f"{env['cuda']}、驱动 {env['gpu']['driver_version']}。所有研究 CUDA 运行于"
              "远端、用串行锁保护。正式作业遇到一个外部 CUDA 进程时防冲突守卫退出，"
              "退场后从已验证 SHA 的检查点续跑。", "",
              "- GPU 复现依次运行 selfgen_memory_v4_study.py 的 "
              "pilot、formal、mamba_control、continual、lesion、continual_gate_pilot、"
              "continual_gate、continual_confirmation 模式。"
              "前缀扫描复用只读 v2 源码，导入前校验其 SHA-256。",
              "- CPU 复现运行 python -B -m unittest -v test_selfgen_memory_v4，"
              "随后用 selfgen_memory_v4_export.py 导出检查点和 FP32 样本，"
              "用 selfgen_memory_v4_native_runner.py 编译、验证与采样。",
              "- summary.json 保存种子级记录、压力格和置信区间、持续学习点、"
              "混合共存评估、权重与传感样本哈希和原生证据。"
              "curves.csv 保存训练、外推、适应和原生逐种子统计。",
              "", "### 结论范围", "",
              "盲传感数据仍是合成模型。每个训练种子内使用同一正交混叠，"
              "同域留出检验了长度、丢包、覆盖和伪尖峰，跨车辆混合漂移、"
              "传感器异步、非线性干扰与实际道路数据仍待验证。"
              "公开比较的是此处预算和课程下的实现。"
              "生长组与固定组的差分和逐种子不确定性应独立于架构间的大幅差距解读。"
              "RTX 5070 Ti 为桌面离线训练，C++ 为 x86-64 与可用的 WSL2 ARM64 主机离线基准。"
              "RK3588 的控制周期、截止时间、性能和故障恢复验收待实测。", ""]
    (ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    records, evals, hashes = main_data()
    lesions, native = audits(records)
    unit_log = (ROOT / "selfgen_memory_v4_tests.log").read_text(encoding="utf-8", errors="replace")
    check("Ran 6 tests" in unit_log and unit_log.rstrip().endswith("OK"), "Missing passing CPU unit tests")
    stages = ("pilot", "formal", "mamba_control", "continual", "lesion",
              "continual_gate_pilot", "continual_gate", "continual_confirmation")
    data = dict(pilot=read(DATA / "pilot" / "selfgen_memory_v4_pilot_result.json"),
                hashes=hashes, training=list(records.values()),
                evaluation=[dict(seed=s, arm=a, rows=list(rows.values()))
                            for (s, a), rows in evals.items()],
                main=aggregate_main(evals), continual=continual_data(), lesions=lesions, native=native,
                gpu_environment={stage: read(DATA / stage / "selfgen_memory_v4_environment.json")
                                 for stage in stages},
                unit_test_log_sha256=sha(ROOT / "selfgen_memory_v4_tests.log"),
                source_sha256={p.name: sha(p) for p in sorted(ROOT.glob("*selfgen_memory_v4*"))
                               if p.suffix in (".py", ".cpp")})
    check(data["pilot"]["passed"], "Seed zero pilot did not pass")
    (ROOT / "summary.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                                        encoding="utf-8")
    save_curves(ROOT / "curves.csv", data)
    plot(data)
    write_markdown(data)
    print("Validated artifacts and generated summary.json, curves.csv, PNG and README.md.")


if __name__ == "__main__":
    main()
