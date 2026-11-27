"""Aggregate the 3-seed records and render the research figure."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

NAMES = ("EdgeSelfGen-v2", "StaticSparse", "Blind-Gated MambaSSM", "CausalTransformer")
CASES = ("Seen vehicles", "Unseen vehicles", "Glare + nonvisual", "Mud + nonvisual", "Freeze + nonvisual",
         "Severe drag + low SoC", "Glare + severe drag + low SoC", "Freeze + severe drag",
         "Glare + nonvisual", "Mud + nonvisual", "Freeze + nonvisual", "Glare + slope + low SoC")
BLOCKS = ("1 Nominal", "2 Camera failure", "3 Rule 1 / slope", "4 Rule 2 / severe drag",
          "5a Return nominal", "5b Return rule 1 / slope")
LABELS = ("Recall %", "Offset RMSE cm", "Slip RMSE", "Safety acc %", "Safety F1 %")
DIGITS = (2, 3, 4, 2, 2)
SEEDS = range(3)
LESIONS = ("4 fastest τ", "4 slowest τ", "4 middle τ")


def strict_dissociation(lesion):
    fast, slow, _ = lesion
    return ((slow[:, 0] <= -20) & (np.abs(slow[:, 1]) <= .5) & (np.abs(slow[:, 2]) <= .015)
            & (np.abs(fast[:, 0]) <= 5) & (fast[:, 1] >= .5) & (fast[:, 2] >= .015))


def read(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def metrics(rows):
    d = {key: sum(m[key] for m in rows) for key in rows[0]}
    return np.array([100 * d["correct"] / d["recall_n"], (d["offset_sse"] / d["n"]) ** .5,
                     (d["slip_sse"] / d["n"]) ** .5, 100 * d["safe"] / d["n"],
                     200 * d["tp"] / max(2 * d["tp"] + d["fp"] + d["fn"], 1)])


def fmt(values, digits=2):
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


def cells(values):
    return [fmt(np.asarray(values)[:, i], DIGITS[i]) for i in range(len(values[0]))]


def table(lines, header, rows):
    lines.extend(["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"])
    lines.extend("| " + " | ".join(map(str, r)) + " |" for r in rows)
    lines.append("")


def topology(root, node_data):
    results = []
    draws, d = 4096, 48

    def gini(v):
        ordered = np.sort(v, axis=-1)
        rank = 2 * np.arange(1, d + 1) - d - 1
        return np.mean((ordered @ rank) / (d * ordered.sum(axis=-1)), axis=-1)

    for seed, f in enumerate(node_data):
        for graph in ("inside", "between"):
            initial, final = f[f"initial_{graph}"], f[graph]
            columns, original_count = initial.shape
            assert all(set(a).issubset(b) and len(np.unique(b)) == len(b) for a, b in zip(initial, final))
            extra = final.shape[-1] - original_count
            null = np.empty((draws, columns, d), dtype=np.int16)
            observed = np.stack([np.bincount(row % d, minlength=d) for row in final])
            rng = np.random.default_rng(502113 + seed)
            for col, edges in enumerate(initial):
                pool = np.arange((columns if graph == "between" else 1) * d * d)
                if graph == "between":
                    pool = pool[pool // (d * d) != col]
                remaining = np.setdiff1d(pool, edges)
                start = np.bincount(edges % d, minlength=d)
                for i in range(draws):
                    additions = rng.choice(remaining, extra, replace=False)
                    null[i, col] = start + np.bincount(additions % d, minlength=d)
            for name, func in (("Gini", gini), ("Hub", lambda v: np.max(v, axis=-1).mean(axis=-1))):
                val, draws_value = float(func(observed)), func(null)
                p = float((1 + (draws_value >= val).sum()) / (draws + 1))
                results.append(dict(seed=seed, graph=graph, stat=name, observed=val,
                                    null_mean=float(draws_value.mean()), null_sd=float(draws_value.std(ddof=1)),
                                    p=p, draws=draws))
    adjusted = 0
    for index, trial in enumerate(sorted(results, key=lambda a: a["p"])):
        adjusted = max(adjusted, min(1., trial["p"] * (len(results) - index)))
        trial["holm_p"] = adjusted
    (root / "topology_null.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def verify_timings(root, benches):
    drift = np.zeros(5)
    for (arch, seed, k, online), run in benches.items():
        path = root / f"{arch}_live_s{seed}_m{k}_{online}.json.ns"
        t = np.sort(np.fromfile(path, dtype="<u8"))
        l = run["latency"]
        assert len(t) == l["n"] == 691200 and int(t[-1]) == l["max_ns"]
        assert all(sum(count) == 115200 for count in run["context_ticks"])
        for p in (50, 95, 99):
            assert int(t[(len(t) * p + 99) // 100 - 1]) == l[f"p{p}_ns"]
        if arch == "x86":
            arm = benches["arm", seed, k, online]
            for a, b in zip(run["segments"], arm["segments"]):
                drift = np.maximum(drift, np.abs(metrics(a) - metrics(b)))
    return drift


def figure(root, runs, lesions, node_data):
    os.environ.setdefault("MPLCONFIGDIR", str((root / "mplconfig").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelsize": 9})
    colors = ["#215B7A", "#BA572C", "#10795C", "#855190"]
    fig, axs = plt.subplots(2, 3, figsize=(15.8, 8.6), layout="constrained")
    fig.suptitle("EdgeSelfGen v2  |  Live C++20 adaptation in synthetic vehicle streams",
                 fontsize=17, fontweight="bold")
    ax = axs[0, 0]
    initial = np.concatenate([v["initial_tau"] for v in node_data])
    learned = np.concatenate([v["tau"] for v in node_data])
    bins = np.linspace(min(initial.min(), learned.min()) - .008, max(initial.max(), learned.max()) + .008, 14)
    ax.hist(initial, bins=bins, histtype="step", color="#777777", linewidth=1.7, label="Initialization")
    ax.hist(learned, bins=bins, color=colors[0], alpha=.66, label="After Stage 0")
    for row, marker in zip(node_data, ("|", "1", "2")):
        ax.scatter(row["tau"], np.full(16, .4), s=30, marker=marker, color="#102e42", alpha=.65)
    ax.set(title="A  Learned retention across 3 seeds", xlabel="Per-column sigmoid(α)", ylabel="Column count")
    ax.legend(frameon=False, fontsize=8)

    for ax, ix, title in ((axs[0, 1], 0, "B  512-tick recall"), (axs[0, 2], 1, "C  Lateral offset"),
                         (axs[1, 0], 2, "D  Track slip")):
        count = len(runs["x86", 0, 0, 1]["segments"][0])
        steps = np.linspace(0, count, 7, dtype=int)
        x = np.concatenate([(steps[:-1] + steps[1:]) / 2 + s * count for s in range(6)])
        for kind, (name, color) in enumerate(zip(NAMES, colors)):
            for mode in (0, 1):
                seq = np.array([[metrics(r[steps[i]:steps[i+1]])[ix]
                                 for r in runs["x86", seed, kind, mode]["segments"] for i in range(6)]
                                for seed in SEEDS])
                mean, sd = seq.mean(0), seq.std(0, ddof=1)
                ax.plot(x, mean, color=color, linestyle="-" if mode else ":", alpha=1 if mode else .63,
                        linewidth=1.6 if mode else 1., label=name if mode else None)
                if mode:
                    ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=.12, linewidth=0)
        for i in range(1, 6):
            ax.axvline(i * count, color="#9c9c9c", linewidth=.65, alpha=.8)
        if ix == 0:
            ax.axhline(6.25, color="#222222", linewidth=.75, alpha=.7)
            ax.set_ylim(-2, 106)
        ax.set(title=title, xlabel="Live segment  •  solid online, dotted frozen",
               xticks=[(s + .5) * count for s in range(6)],
               xticklabels=["1", "2", "3", "4", "5a", "5b"], ylabel=LABELS[ix])
        if ix == 0:
            ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=7)

    ax = axs[1, 1]
    changes = lesions.mean(1)[:, :3]
    matrix = np.clip(changes * np.array([-1, 1, 1]) / np.array([20., .5, .015]), -3, 3)
    im = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3), aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{changes[i, j]:+.{DIGITS[j]}f}", ha="center", va="center",
                    color="white" if abs(matrix[i, j]) > 1.7 else "#171717", fontsize=10)
    ax.set(title="E  Causal lesions  |  Change vs intact", xticks=range(3),
           xticklabels=["Recall pp", "Offset cm", "Slip"], yticks=range(3),
           yticklabels=LESIONS)
    fig.colorbar(im, ax=ax, shrink=.76, label="Degradation / audit threshold")

    ax = axs[1, 2]
    for arch, shape, shift in (("x86", "o", -.13), ("arm", "s", .13)):
        for kind, color in enumerate(colors):
            for online, fill in ((0, "white"), (1, color)):
                values = [runs[arch, seed, kind, online]["latency"]["p99_ns"] / 1000 for seed in SEEDS]
                y = kind + shift + (.048 if online else -.048)
                ax.errorbar(np.mean(values), y, xerr=np.std(values, ddof=1), marker=shape, markeredgecolor=color,
                            markerfacecolor=fill, color=color, markersize=6, elinewidth=1, capsize=2)
    ax.set(title="F  CPU tail latency", xlabel="p99 per model tick (µs)  •  mean ± seed SD", xscale="log",
           yticks=range(4), yticklabels=["EdgeSelfGen", "StaticSparse", "MambaSSM", "Transformer"])
    ax.plot([], [], marker="o", color="#555555", linestyle="", label="x86_64")
    ax.plot([], [], marker="s", color="#555555", linestyle="", label="ARM64")
    ax.plot([], [], marker="o", markerfacecolor="white", color="#555555", linestyle="", label="step")
    ax.plot([], [], marker="o", color="#555555", linestyle="", label="step_and_learn")
    ax.axvline(12, color="#555555", linestyle=":", linewidth=.8)
    ax.legend(ncol=2, fontsize=7, frameon=False, loc="upper right")
    ax.invert_yaxis()
    fig.savefig(root / "edge_online_selfgen_v2_results.png", dpi=235, facecolor="white")
    plt.close(fig)


def summarize(root):
    evals = {(s, k): read(root, f"stage0_eval_s{s}_m{k}.json") for s in SEEDS for k in range(4)}
    train = {(s, k): read(root, f"stage0_seed{s}_model{k}.json") for s in SEEDS for k in range(4)}
    runs = {(arch, s, k, m): read(root, f"{arch}_live_s{s}_m{k}_{m}.json")
            for arch in ("x86", "arm") for s in SEEDS for k in range(4) for m in (0, 1)}
    drift = verify_timings(root, runs)
    node_data = [dict(np.load(root / f"stage0_seed{s}_model0.npz")) for s in SEEDS]
    null = topology(root, node_data)
    gate = read(root, "gate_pass.json")
    arm_gate = read(root, "gate_arm_pass.json")
    smoke = read(root, "smoke_gate.json")
    training_distribution = read(root, "edge_online_selfgen_v2_training_distribution.json")
    xmeta = read(root, "platform_x86.json")
    ameta = read(root, "platform_arm.json")
    assert xmeta["sources_sha256"] == ameta["sources_sha256"]
    assert xmeta["weights_sha256"] == ameta["weights_sha256"]
    cohort = np.array([[np.stack([metrics([x]) for x in evals[s, k]["cohorts"]])
                        for s in SEEDS] for k in range(4)])
    assert cohort.shape == (4, 3, len(CASES), len(LABELS))
    blocks = np.array([[[np.stack([metrics(a) for a in runs["x86", s, k, m]["segments"]])
                         for s in SEEDS] for m in (0, 1)] for k in range(4)])
    lesions = np.array([[metrics([evals[s, 0]["lesions"][i]["metrics"]]) - cohort[0, s, 1]
                         for s in SEEDS] for i in range(3)])
    old = np.array([[metrics([x]) for x in runs["x86", s, 0, 1]["probes"]] for s in SEEDS])
    worst = np.max([run["peak_reserved"] for run in train.values()]) / 2**30
    before = train[0, 0]
    live_n = runs["x86", 0, 0, 0]["latency"]["n"]
    live_e = xmeta["episodes_per_live_block"]
    check_growth = [x for seed in SEEDS for x in train[seed, 0]["growth"]]
    assert len(check_growth) == 12 and all(x["jump"] == x["native_jump"] == 0 for x in check_growth)
    double = strict_dissociation(lesions)
    tau_groups = [np.argsort(row["tau"]) for row in node_data]
    low_use = [100 * row["usage"][order[:4]].sum() / 3 for row, order in zip(node_data, tau_groups)]
    high_use = [100 * row["usage"][order[-4:]].sum() / 3 for row, order in zip(node_data, tau_groups)]
    counts = np.array([evals[s, 0]["unseen_route_counts"] for s in SEEDS])
    shares = 100 * counts / counts.sum(1, keepdims=True)
    route_mass = np.stack([shares[s, order].reshape(4, 4).sum(1) for s, order in enumerate(tau_groups)])
    platform_probes = {
        a: np.array([[metrics([r]) for r in runs[a, s, 0, 1]["probes"]] for s in SEEDS])
        for a in ("x86", "arm")
    }
    returns = {a: (p[:, 1::2, :3] - p[:, ::2, :3]) for a, p in platform_probes.items()}
    zero = {a: ((d[:, :, 0] >= 0) & (d[:, :, 1:] <= 0).all(2)) for a, d in returns.items()}
    exact_zero = {a: (d == 0).all(2) for a, d in returns.items()}
    end = [np.array([[metrics(runs["x86", s, k, 1]["segments"][j][-live_e // 5:])[0]
                     for s in SEEDS] for k in range(4)]) for j in (2, 3)]
    p99 = {a: np.array([runs[a, s, 0, 1]["latency"]["p99_ns"] / 1000 for s in SEEDS])
           for a in ("x86", "arm")}
    safety_pass = (blocks[0, 1, :, 3, 4] >= 95) & (blocks[0, 1, :, 3, 2] <= .015)
    data = dict(stage0_unseen=cohort[0, :, 1].tolist(), nominal_slope_return_deltas={a: d.tolist() for a, d in returns.items()},
                exact_return_seeds={a: exact_zero[a].sum(0).tolist() for a in exact_zero},
                nonworsening_return_seeds={a: zero[a].sum(0).tolist() for a in zero},
                acquisition_last20={"rule1": end[0].tolist(), "rule2": end[1].tolist()},
                strict_double_dissociation=double.tolist(), fast_slow_lesion_deltas=lesions[:2, :, :3].tolist(),
                severe_online_safety_gate=safety_pass.tolist(), p99_us={a: v.tolist() for a, v in p99.items()})
    (root / "edge_online_selfgen_v2_acceptance.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# EdgeSelfGen v2", "",
        "Synthetic vehicle research. Stage 0 ran on an RTX 5070 Ti Laptop GPU. "
        "The live C++20 learner ran on the x86_64 desktop host and WSL2 ARM64. **RK3588 real-board validation is pending.**", "",
        f"EdgeSelfGen reached {fmt(cohort[0, :, 1, 0])}% 512-tick recall on unseen vehicles, "
        f"{fmt(cohort[0, :, 1, 1], 3)} cm lateral RMSE and {fmt(cohort[0, :, 1, 2], 4)} slip RMSE. "
        f"Nonvisual recall with mid-fault writes averaged "
        f"{cohort[0, :, 2, 0].mean():.1f}% in glare, {cohort[0, :, 3, 0].mean():.1f}% in mud, "
        f"and {cohort[0, :, 4, 0].mean():.1f}% during frozen camera frames.", "",
        f"Matched nominal return changed recall, offset and slip by "
        f"{fmt(old[:, 1, 0] - old[:, 0, 0])} pp, {fmt(old[:, 1, 1] - old[:, 0, 1], 3)} cm "
        f"and {fmt(old[:, 1, 2] - old[:, 0, 2], 4)}. Earlier-rule return changed them by "
        f"{fmt(old[:, 3, 0] - old[:, 2, 0])} pp, {fmt(old[:, 3, 1] - old[:, 2, 1], 3)} cm "
        f"and {fmt(old[:, 3, 2] - old[:, 2, 2], 4)}. The strict double dissociation held in {int(double.sum())} of 3 seeds.", "",
        "![Timescales, learning curves, lesions and CPU timing](edge_online_selfgen_v2_results.png)", "",
        "## v1 → v2", "",
        "The v1 column comes from its published three-seed report. V2 used fresh formal stream and holdout draws from "
        "the same simulator and fault distributions, so these are historical deltas.", "",
    ]
    comparison = (
        ("Rule 1 live recall, last 20%", 27.08, end[0][0], 2, "%", " pp", "≥75% and outperform both online controls"),
        ("Rule 2 live recall, last 20%", 26.25, end[1][0], 2, "%", " pp", "≥75% and outperform both online controls"),
        ("Continuous 5b lateral RMSE", 14.146, blocks[0, 1, :, 5, 1], 3, " cm", " cm", "≤3.5 cm"),
        ("Stage-0 unseen lateral RMSE", 3.704, cohort[0, :, 1, 1], 3, " cm", " cm", "2.7–3.0 cm target"),
        ("Glare nonvisual recall", 100., cohort[0, :, 2, 0], 2, "%", " pp", "512-tick holdout"),
        ("Mud nonvisual recall", 97.48, cohort[0, :, 3, 0], 2, "%", " pp", "512-tick holdout"),
        ("Frozen-camera nonvisual recall", 100., cohort[0, :, 4, 0], 2, "%", " pp", "512-tick holdout"),
        ("Stage-0 triple-fault safety F1", 59.58, cohort[0, :, 6, 4], 2, "%", " pp", "Extrapolation"),
        ("Segment 4 full-block safety F1", 93.42, blocks[0, 1, :, 3, 4], 2, "%", " pp", "≥95% per seed"),
        ("Segment 4 full-block slip RMSE", .0101, blocks[0, 1, :, 3, 2], 4, "", "", "≤0.015 per seed"),
        ("Online p99 x86_64", 3.500, p99["x86"], 3, " µs", " µs", "Offline"),
        ("Online p99 WSL2 ARM64", 10.167, p99["arm"], 3, " µs", " µs", "<12 µs per seed"),
    )
    row = [(name, f"{v1:.{digits}f}{unit}", f"{fmt(v2, digits)}{unit}",
            f"{v2.mean() - v1:+.{digits}f}{delta_unit}", goal)
           for name, v1, v2, digits, unit, delta_unit, goal in comparison]
    row.extend((label, f"{initial}/3", f"{count}/3", f"{count - initial:+d} seeds", "3/3")
               for label, initial, count in (
                   ("Nominal matched zero forgetting", 3, int(zero["x86"][:, 0].sum())),
                   ("Earlier-rule matched zero forgetting", 0, int(zero["x86"][:, 1].sum())),
                   ("Strict timescale dissociation", 0, int(double.sum()))))
    memory_bytes = runs["x86", 0, 0, 0]["rss_model_bytes"]
    row.append(("Fixed model object", "552,272 B", f"{memory_bytes:,} B", f"{memory_bytes - 552272:+,} B", "Both CPU objects measured"))
    table(lines, ["EdgeSelfGen outcome", "v1", "v2", "Δ", "Target or interpretation"], row)
    lines.extend([
        f"The late Rule 1 recall of Mamba and Transformer was {end[0][2].mean():.2f}% and "
        f"{end[0][3].mean():.2f}%. The late Rule 2 recall of the same controls was {end[1][2].mean():.2f}% "
        f"and {end[1][3].mean():.2f}%. The full Segment 4 met both safety and slip limits in "
        f"{int(safety_pass.sum())}/3 EdgeSelfGen seeds.", "",
        "## Seed-0 smoke", "",
        f"The selected seed-0 checkpoint reached {smoke['metrics'][0]:.2f}% recall, "
        f"{smoke['metrics'][1]:.3f} cm offset RMSE and {smoke['metrics'][2]:.4f} slip RMSE. "
        "The smoke gate used separate recall and lateral-offset selectivity checks. "
        f"The fast and slow lesions changed recall by {smoke['fast_lesion'][0]:+.2f} and "
        f"{smoke['slow_lesion'][0]:+.2f} pp, and offset by "
        f"{smoke['fast_lesion'][1]:+.3f} and {smoke['slow_lesion'][1]:+.3f} cm. "
        f"The slow lesion changed slip by {smoke['slow_lesion'][2]:+.4f}. "
        "An independently salted holdout supplies the formal three-seed strict audit. "
        "The selected EdgeSelfGen seed-0 checkpoint was reused for the formal holdouts.", "",
        "## Gate", "",
        f"Single-frame raw LiDAR RMSE was {gate['raw_lidar']:.2f} cm. Causal confidence-weighted history plus odometry "
        f"reached {gate['causal_fusion']:.2f} cm, a {100 * gate['causal_improvement']:.1f}% reduction. "
        f"Charge-only, heat-only and compound rules scored {100 * gate['safety_charge_only']:.1f}%, "
        f"{100 * gate['safety_heat_only']:.1f}%, and {100 * gate['safety_compound']:.1f}% safety F1. "
        "The anti-shortcut stress probe found the specified heavy-drag, low-SoC, failed-camera combination in all "
        "32 holdout episodes. The complete training distribution audit found zero in "
        f"{sum(r['episodes'] for r in training_distribution):,} Stage-0 training episodes across the three seeds.", "",
    ])
    table(lines, ["Camera failure", "Query-frame accuracy", "Camera-only accuracy", "Verified in-fault events"], [
        (name, f"{100*gate['fault_shortcuts'][str(i)]['single_frame']:.2f}%",
         f"{100*gate['fault_shortcuts'][str(i)]['camera_only']:.2f}%",
         gate["fault_shortcuts"][str(i)]["verified_mid_failure_events"])
        for i, name in enumerate(("Glare", "Mud", "Frozen frame"), 2)])
    lines.extend([
        "Chance is 6.25%. Each classifier used 256 fitting and 128 held-out episodes per fault. Camera inputs remained nonzero "
        "and frozen spans lasted 60–180 ticks. Recall labels and fault flags were available to the audit. The model received raw "
        "sensor values and the query address, with camera reliability inferred through the learned full-input write gate.", "",
        f"All {len(gate['growth_trials'])} pretraining gate trials and {len(check_growth)} actual growth snapshots "
        "had exactly 0.0 maximum output jump in CPU PyTorch and C++20. "
        "Growth adds zero-weight edges and subsequent gradients can update them. CPU fixtures compare PyTorch step and an "
        f"independent NumPy mirror of online feedback against compiled C++20 on {arm_gate['fixture_ticks']:,} ticks. "
        "The online trace includes prototype centers, physical weights and biases, diagonal second moments and sample counts. "
        f"Cross-platform fixture differences were at most {max(arm_gate['cross_cpu_errors'].values()):.3g}. "
        f"The ARM64 error bound against Python was {max(arm_gate['arm_python_error_bounds'].values()):.3g}.", "",
    ])
    table(lines, ["Model", "Budgeted active forward MAC", "Step max abs err", "Online output max abs err", "Online weights max abs err"], [
        (NAMES[k], gate["max_forward_macs"][k], f"{x['step_max_abs']:.3g}", f"{x['online_output_max_abs']:.3g}",
         f"{x['online_weights_max_abs']:.3g}") for k, x in enumerate(gate["parity"])])
    lines.extend([
        "The forward kernel budget includes routed projections, maximum sparse-drive edge work, state updates, RMS normalization, "
        "context distance, online scoring and the longest KV context. It excludes scalar control and transcendental functions. "
        "The measured native timings include those operations and local learning updates.", "",
        "## Training and holdout protocol", "",
        f"Seeds 0, 1 and 2 ran serially with PyTorch {before['torch']} and CUDA {before['cuda']}. "
        f"Each architecture used {before['hyperparameters']['steps']:,} AdamW steps, {before['hyperparameters']['episodes']:,} "
        f"training episodes per seed and batch {before['hyperparameters']['batch']}. Peak allocator reservation was {worst:.2f} GiB. "
        "The memory loss covers both post-event auxiliary samples and explicit 512-tick queries. Half of full-length "
        "updates concatenate two windows for overwrite training. EdgeSelfGen grows from 25% to 100% through the first half and "
        "uses fixed topology during the second half. StaticSparse starts with the full fixed random topology.", "",
        "The simulated control loop runs at 20 Hz. LiDAR values are held between 5 Hz sweeps and foliage patches occlude wall "
        "sectors for 10–24 ticks. Each 576-tick episode contains two independently drawn 16-class addresses. A five-tick "
        "write waveform precedes query by 256 or 512 ticks. External queries carry the stream address. The safety target "
        "combines low SoC with a thermal or large-slip condition. Four held-out vehicle IDs shift LiDAR calibration and lateral "
        "dynamics. Severe drag represents extrapolation. The glare + slope + low-SoC holdout combines individually observed "
        "conditions whose joint pairing was excluded from Stage 0.", "",
        "All architectures receive the raw frame plus shared causal LiDAR-odometry and smoothed current estimates. The sparse models use one pool "
        "of 48-dimensional columns with a shuffled logit-spaced [0.08, 0.96] prior over sigmoid(α), magnitude-gated writes "
        "and per-column RMS-normalized readout. A retention-dependent leak and an input-dependent write gate control recurrent "
        "forgetting. Mutual information, a homeostatic usage EMA, short-term routing smoothness and write sparsity regularize training. "
        "One rotating wake slot is reserved each tick and a second reserve runs at half duty. Either slot can wake any column. "
        "Intra- and inter-column edges couple projected drives before state updates. All task heads share the same pooled "
        "representation. The compact Mamba "
        "baseline uses input-dependent diagonal discretization and gating. The Transformer uses two-head causal attention "
        "over a 520-tick KV ring, learned age slopes and query offsets conditioned on the same external stream address. "
        "The query address also selects the class heads for the other architectures.", "",
        "## Stage 0 held-out performance", "",
        f"Each cohort contains {xmeta['episodes_per_stage0_cohort']} episodes per seed with holdout salt "
        f"{xmeta['eval_salt']}. Tables report 3-seed mean ± sample SD.", "",
    ])
    table(lines, ["Cohort", "Delay (ticks)", "Model", *LABELS], [
        (case, 256 if 8 <= i <= 10 else 512, name, *cells(cohort[k, :, i]))
        for i, case in enumerate(CASES) for k, name in enumerate(NAMES)])
    lines.extend([
        f"EdgeSelfGen's compound alert F1 in the severe-drag, glare and low-SoC cohort was "
        f"{fmt(cohort[0, :, 6, 4])}%. This cohort combines severe physical extrapolation with nominally familiar sensor failures.", "",
    ])
    lines.extend([
        "## Continuous C++20 deployment", "",
        f"The run contains {live_e} synthetic episodes in each block and two blocks in Segment 5. The final stream uses "
        f"world salt {xmeta['stream_salt']}, distinct from the seed-0 learning-rate pilot. One native model advances continuously. "
        "The simulator generates physical and safety feedback each tick and memory feedback at query time. The control loop "
        "uses fixed-length state and preallocated arrays. Four online variants share the same eligibility and update code. "
        "A two-frame confirmation uses raw stream-marker contrast and packet cosine similarity. A normalized waveform survives "
        "until the next confirmed packet at that address. Memory feedback updates normalized class centers once per query. "
        "Physical feedback updates a three-output residual head with diagonal second-moment preconditioning and a bounded decay "
        "of the learning rate. These updates use the predicted output at the current tick and the feedback that arrives after it.", "",
        "EdgeSelfGen has two independently recruited groups. Their context prototypes compete over vibration, current, slip proxy, "
        "pitch, slip prediction innovation and the event envelope. Persistent novelty grows the resident pool from 16 to 20 to 24. "
        "The backbone retains its three active columns. The newest group's four narrow columns inherit projection rows at four "
        "retention ranks. One narrow column supplies a two-channel residual feature to its group head on each tick. "
        "Group 0's backbone and readout weights stay fixed. Group 1 consolidates after 90,000 physical updates and caps "
        "each address-class center at five updates. The newest recognized group is the only writable group. "
        "Each online control continually updates one unrestricted bank with the same optimizer and feedback.", "",
        "The event representation uses the simulator's observable address-marker convention. It never reads the rule mapping "
        "or a stage ID. The novel rules have orthogonal code components with 0.40 projection-norm overlap with the old subspace. "
        "The continuous runner calls the same model through all six blocks. C++20 generates the examples and runs inference, "
        "adaptation, probing and timing.", "",
    ])
    table(lines, ["Block", "Mode", "Model", *LABELS], [
        (segment, "Online" if m else "Frozen", NAMES[k], *cells(blocks[k, m, :, j]))
        for j, segment in enumerate(BLOCKS) for k in range(4) for m in (0, 1)])
    lines.extend(["### First and last 20% of each block", "",
                  "A negative change in RMSE indicates improvement.", ""])
    trajectory = []
    for j in range(6):
        for k in range(4):
            for m in (0, 1):
                seq = [runs["x86", s, k, m]["segments"][j] for s in SEEDS]
                n = len(seq[0]) // 5
                early = np.stack([metrics(x[:n]) for x in seq])
                late = np.stack([metrics(x[-n:]) for x in seq])
                trajectory.append((BLOCKS[j], NAMES[k], "Online" if m else "Frozen",
                                   *[f"{fmt(early[:, i], DIGITS[i])} → {fmt(late[:, i], DIGITS[i])}"
                                     f" (Δ {fmt(late[:, i] - early[:, i], DIGITS[i])})" for i in range(len(LABELS))]))
    table(lines, ["Block", "Model", "Mode", *LABELS], trajectory)
    lines.extend(["### Matched return-to-old probes", "",
                  "Frozen checkpoint copies at acquisition and after the final segment replay matched evaluation inputs "
                  "without learning. Each probe starts with clean recurrent state. Earlier-rule probes include 160 ticks "
                  "of context warmup that are excluded from scoring. Zero forgetting requires nondecreasing recall and "
                  "nonincreasing offset and slip RMSE within each paired seed. The native run above also reports the unsplit "
                  "continuous return segments, including transitions.", ""])
    retained = []
    for k, name in enumerate(NAMES):
        for m in (0, 1):
            z = np.array([[metrics([x]) for x in runs["x86", s, k, m]["probes"]] for s in SEEDS])
            for i, probe in ((0, "Nominal"), (2, "Earlier rule + slope")):
                delta = z[:, i+1] - z[:, i]
                no_loss = int(((delta[:, 0] >= 0) & (delta[:, 1:3] <= 0).all(1)).sum())
                retained.append((name, probe, "Online" if m else "Frozen", *cells(z[:, i, :3]), *cells(delta[:, :3]), f"{no_loss}/3"))
    table(lines, ["Model", "Probe", "Mode", "Acq. recall %", "Acq. offset cm", "Acq. slip",
                  "Δ recall pp", "Δ offset cm", "Δ slip", "Zero-forgetting seeds"], retained)
    lines.extend([
        f"Earlier-rule acquisition offset RMSE was {fmt(old[:, 2, 1], 3)} cm in frozen matched probes. "
        f"The online slope block reached {fmt(blocks[0, 1, :, 2, 1], 3)} cm while receiving per-tick feedback. "
        "These values measure the learned checkpoint and feedback-assisted tracking under different operating conditions.", "",
    ])
    table(lines, ["CPU", "Seed", "Tick at 20 resident", "Tick at 24 resident", "5a in Group 0",
                  "5b in Group 1", "Group 1 fingerprint stable", "Exact nominal return", "Exact earlier-rule return"], [
        (label, s, *run["recruit_ticks"], f"{run['context_ticks'][4][0] / (live_e * 576):.2%}",
         f"{run['context_ticks'][5][1] / (live_e * 576):.2%}",
         len({r[1] for r in run["group_fingerprints"][2:]}) == 1,
         *exact_zero[a][s]) for a, label in (("x86", "x86_64"), ("arm", "WSL2 ARM64"))
        for s in SEEDS for run in (runs[a, s, 0, 1],)])
    lines.extend(["## Topology and timescale audit", "",
                  "Each null draw adds uniformly sampled unoccupied edges conditional on the initial edges and final count "
                  "per destination column. Inter-column self-edges are excluded. Hub is the mean maximum receiver-feature "
                  "indegree. The conditional null uses 4,096 draws and Holm correction across 12 comparisons.", ""])
    table(lines, ["Seed", "Graph", "Statistic", "Observed", "Null mean ± SD", "Raw p", "Holm p"], [
        (r["seed"], r["graph"], r["stat"], f"{r['observed']:.4f}", f"{r['null_mean']:.4f} ± {r['null_sd']:.4f}",
         f"{r['p']:.5g}", f"{r['holm_p']:.5g}") for r in null])
    table(lines, ["Seed", "Initial τ min / median / max", "Learned τ min / median / max", "Sorted learned τ"], [
        (s, " / ".join(f"{x:.4f}" for x in np.quantile(row["initial_tau"], [0, .5, 1])),
         " / ".join(f"{x:.4f}" for x in np.quantile(row["tau"], [0, .5, 1])),
         ", ".join(f"{x:.4f}" for x in np.sort(row["tau"]))) for s, row in enumerate(node_data)])
    lines.extend([
        "The response-weighted growth rule directly favors concentration. Uniform edge significance characterizes this structural "
        "bias. Inactive columns hold state until selected. The leak, learned input gate and wake frequency jointly determine "
        "retention over wall-clock ticks. "
        f"The lowest-τ four columns received {fmt(low_use)}% of assignment mass by the final training EMA, "
        f"and the highest-τ four received {fmt(high_use)}%. Selection frequency therefore matters when interpreting lesions.", "",
        "Lesions suppress updates and sparse outputs of four selected columns for a full held-out episode. Original top-three "
        "selection stays in place. The audit requires slow-group lesion recall loss ≥20 pp with physical changes within "
        "0.5 cm and 0.015 slip, and fast-group lesion recall within 5 pp with offset and slip worsening by at least those physical "
        "thresholds in the same seed. The middle-τ lesion is a control.", "",
    ])
    table(lines, ["Seed", "Fastest wake mass %", "Lower middle %", "Upper middle %", "Slowest %",
                  "Strict dissociation"], [(s, *[f"{rate:.2f}" for rate in route_mass[s]], bool(double[s])) for s in SEEDS])
    table(lines, ["Lesion", "Seed", "Δ recall pp", "Δ offset cm", "Δ slip", "Δ safety acc pp", "Δ safety F1 pp"],
          [(label, s, *[f"{v:+.{d}f}" for v, d in zip(lesions[i, s], DIGITS)])
           for i, label in enumerate(LESIONS) for s in SEEDS])
    table(lines, ["Lesion", "Δ recall pp", "Δ offset cm", "Δ slip", "Δ safety acc pp", "Δ safety F1 pp"],
          [(label, *cells(lesions[i])) for i, label in enumerate(LESIONS)])
    lines.extend(["## Native CPU latency", "",
                  f"Each timing row summarizes {live_n:,} calls per seed under the same dataset and build settings on that host. "
                  "Nearest-rank percentiles were verified from unsorted little-endian uint64 nanosecond arrays. The max column "
                  "includes the worst single sample in parentheses. Timing encloses model calls including structural recruitment "
                  "and clock overhead. Sensor generation, metric aggregation and I/O occur outside the timed region.", ""])
    timing = []
    for arch, label in (("x86", "x86_64"), ("arm", "WSL2 ARM64")):
        for k, name in enumerate(NAMES):
            for m in (0, 1):
                x = [runs[arch, s, k, m]["latency"] for s in SEEDS]
                timing.append((label, name, "step_and_learn()" if m else "step()", live_n,
                               *[fmt([v[tag] / 1000 for v in x], 3) for tag in ("p50_ns", "p95_ns", "p99_ns")],
                               f"{fmt([v['max_ns'] / 1000 for v in x], 3)} ({max(v['max_ns'] for v in x) / 1000:.3f})"))
    table(lines, ["CPU", "Model", "Entry point", "N / seed", "p50 µs", "p95 µs", "p99 µs", "Max µs"], timing)
    table(lines, ["CPU", "EdgeSelfGen online p99 by seed (µs)", "Process peak RSS range (MiB)", "Process CPU time (s)"], [
        (label, ", ".join(f"{v:.3f}" for v in p99[a]),
         f"{min(v['peak_rss_bytes'] for v in u) / 2**20:.2f}–{max(v['peak_rss_bytes'] for v in u) / 2**20:.2f}",
         fmt([v["cpu_seconds"] for v in u], 2))
        for a, label in (("x86", "x86_64"), ("arm", "WSL2 ARM64"))
        for u in ([runs[a, s, 0, 1]["process_usage"] for s in SEEDS],) if all(u)])
    lines.extend([
        f"Cross-CPU segment metrics differed by at most {drift[0]:.4g} pp recall, {drift[1]:.4g} cm offset and "
        f"{drift[2]:.4g} slip. Fixed model object sizes were {runs['x86', 0, 0, 0]['rss_model_bytes']:,} bytes on x86_64 "
        f"and {runs['arm', 0, 0, 0]['rss_model_bytes']:,} bytes on ARM64. Hardware and compiler details are in the platform records.", "",
        "## Limitations and AGENTS.md compliance", "",
        "- These are offline research benchmarks on x86_64, WSL2 ARM64 and RTX 5070 Ti. The runtime, simulator and benchmark are "
        "C++20. Python and PyTorch run only for offline training, orchestration and analysis. No vehicle service was deployed. "
        "RK3588 real-board performance and acceptance are pending. The 20 Hz simulation and <12 µs ARM64 p99 budget are "
        "research settings. Board end-to-end deadlines, worst-case time, process memory, power and temperature budgets are pending.",
        "- The simulator uses expressive stream markers, discrete waveforms and synthetic feedback. This makes the adaptive "
        "memory comparison a test of protocol-aware local acquisition and context isolation. Road data with natural events, "
        "latency and missing labels is beyond this experiment. The safety score measures a simulated binary target.",
        "- The recruitment detector has two fixed spare groups and calibrates nominal context during startup. Confirmed "
        "packet evidence combines with kinematics to route groups. A static rotating sparse allocation and a retention prior "
        "are part of the architecture. The lesion test measures dependence on trained columns ordered by learned retention.",
        "- The compact selective SSM and limited-window Transformer are custom budget controls. The sparse MAC limit is an "
        "operational bound for the reported kernel calculation. Connection sparsity, history warmup and branching alter actual work.",
        "- CPU scheduling and thermal state affect measured tails. The reported maxima are samples, and cannot establish a "
        "worst-case deadline bound. Platform records contain compiler and weight hashes, CPU details and available host telemetry.", "",
        "Supporting files include the 12 weights, training curves, complete cohort and per-episode records, timing arrays, "
        "parity fixtures and random-growth audit.", "",
        "## Reproduction", "",
        "Build the native bench from the project directory with the platform compiler. Run the test script with the "
        "compiled benchmark path before starting training on the RTX host. The remote venv supplies PyTorch, NumPy "
        "and Matplotlib. The ARM64 host needs only g++ for the simulator and model.", "",
        "    g++ -std=c++20 -O3 -march=native -ffp-contract=off edge_online_selfgen_v2_bench.cpp -o edge_online_selfgen_v2_bench", "",
        "    python -B edge_online_selfgen_v2_tests.py --bench edge_online_selfgen_v2_bench.exe --work gate", "",
        "    python -B edge_online_selfgen_v2_train.py --bench edge_online_selfgen_v2_bench.exe --work smoke "
        f"--gate gate/gate_pass.json --seeds 0 --kinds 0 "
        f"--steps {before['hyperparameters']['steps']} "
        f"--episodes {before['hyperparameters']['episodes']} --progress 1000 --batch {before['hyperparameters']['batch']} "
        f"--offset-weight {before['hyperparameters']['offset_weight']} --slip-weight {before['hyperparameters']['slip_weight']} "
        f"--carry-every {before['hyperparameters']['carry_every']}", "",
        "    edge_online_selfgen_v2_bench.exe eval smoke/stage0_seed0_model0.ftbin smoke/stage0_eval_s0_m0.json 0 96", "",
        "    python -B edge_online_selfgen_v2_audit.py smoke smoke", "",
        "    python -B edge_online_selfgen_v2_formal.py --work formal --pilot smoke --gate gate/gate_pass.json "
        "--bench edge_online_selfgen_v2_bench.exe", "",
        "    python -B edge_online_selfgen_v2_run.py --root formal --platform x86 --bench edge_online_selfgen_v2_bench.exe", "",
        "The continuous runner launches separate native processes for frozen and adaptive checkpoints. A single adaptive "
        "EdgeSelfGen evaluation is reproducible directly without Python in the loop.", "",
        f"    ./edge_online_selfgen_v2_bench bench stage0_seed0_model0.ftbin edge_online_selfgen_v2_example.json "
        f"0 200 1 {xmeta['rate']} {xmeta['stream_salt']}", "",
        "The local PowerShell watcher collects the formal checkpoints and runs the ARM64 benchmarks. "
        "The synchronization script verifies the complete benchmark arrays through the report renderer and brings back the figure.", "",
    ])
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")
    figure(root, runs, lesions, node_data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    summarize(p.parse_args().root)
