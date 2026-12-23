"""Readable tables and scientific interpretation for the generated report."""
from statistics import mean

from models_v2 import GATED, DUAL
from run_v2 import FAMILIES, FORECAST, GUARDRAILS, LUNAR, PPO, TRACKING
from tracking import SAMPLES, STEPS


def lookup(data, task, regime, metric):
    return next(r for r in data["rows"] if (r["task"], r["regime"], r["metric"]) == (task, regime, metric))


def display(result, metric):
    digits = {"accuracy": 4, "bpb": 5, "mse": 5, "mae": 5, "return": 2}[metric]
    scale = 100 if metric == "accuracy" else 1

    def fmt(value):
        return f"{value * scale:,.{digits}f}"

    return f"{fmt(result['mean'])} ± {fmt(result['sd'])} [{', '.join(map(fmt, result['seeds']))}]"


def verdicts(data):
    parity = lookup(data, "Parity", "L256", "accuracy")
    a4 = lookup(data, "A4", "L128", "accuracy")
    hopper, walker = (lookup(data, t, "clean", "return") for t in PPO)
    ett = lookup(data, FORECAST, "clean", "mse")
    stress = lookup(data, FORECAST, "sensor_stress", "mse")
    lander = lookup(data, LUNAR, "sensor_faults", "return")
    clean = lookup(data, LUNAR, "nominal", "return")
    gates = [r["spike_steps"] for r in data["lunar_audit"]["v2"]]
    rate = 100 * sum(r["beta_eff_lt_005"] for r in gates) / sum(r["layer_head_observations"] for r in gates)
    paired = mean(r["paired_delta"]["beta_eff"] for r in gates)
    damping = mean(r["means"]["damping"] for r in gates)
    p = min(parity["v2"]["seeds"]) >= .99
    a = min(a4["v2"]["seeds"]) >= .90 and a4["v2"]["mean"] > a4["v1"]["mean"]
    torque = hopper["v2"]["mean"] >= 1500 and walker["v2"]["mean"] >= 900
    forecast = ett["v2"]["mean"] <= .39 and stress["v2"]["mean"] <= stress["v1"]["mean"]
    spikes = rate >= 50 and paired < 0 and lander["v2"]["mean"] > lander["v1"]["mean"]

    def tag(passed):
        return "met" if passed else "missed"

    return [
        f"- **State tracking.** Parity {tag(p)} the 99% criterion on every seed at L256. "
        f"A4 {tag(a)} the 90% criterion on every seed plus a mean above v1 at L128. "
        f"The three-seed means were {100*parity['v2']['mean']:.2f}% and {100*a4['v2']['mean']:.2f}%.",
        f"- **Continuous torque.** The pair {tag(torque)} the clean Hopper ≥1,500 and Walker2d ≥900 targets. "
        f"Mean returns were {hopper['v2']['mean']:.2f} and {walker['v2']['mean']:.2f}. "
        f"The best baselines reached {hopper['best_baseline']['mean']:.2f} and {walker['best_baseline']['mean']:.2f}.",
        f"- **Forecasting.** ETTm1 {tag(forecast)} the combined clean MSE ≤0.39 and stress MSE ≤v1 criterion. "
        f"Clean/stress MSE was {ett['v2']['mean']:.5f}/{stress['v2']['mean']:.5f} for v2 and "
        f"{ett['v1']['mean']:.5f}/{stress['v1']['mean']:.5f} for v1.",
        f"- **Spike shutoff.** v2 {tag(spikes)} the combined criterion of a majority of spike layer/head "
        f"gates below 0.05, negative mean paired Δβ_eff, and better fault return than v1. The pooled rate "
        f"was {rate:.4f}%, paired Δβ_eff averaged {paired:+.5f}, and the retained innovation factor "
        f"averaged {damping:.5f}. Clean/fault returns averaged {clean['v2']['mean']:.2f}/{lander['v2']['mean']:.2f}.",
    ]


ARCHITECTURE = """## Architecture

Both candidates stack the same block at every layer and retain v1's width, head count and task heads. Q/K/V projections use four-tap causal depthwise convolution followed by SiLU. The matrix gates read tanh-bounded pre-normalized inputs. Shared head RMSNorm and a separate SiLU amplitude gate stabilize the readout. DualState adds a half-width recurrent vector whose projected read joins the matrix read before the output gate. A smaller SwiGLU pays for the added projections. DualState computes its update and reset gates from the current normalized input. Gated carries only the matrix and the fixed four-tap convolution history.

With detached innovation norm s, the retained innovation factor is d = 1/(1 + softplus(λ)s), β_eff = 2 sigmoid(logit) sigmoid(τ − softplus(γ) log1p(s)), and the actual matrix write gain is g = β_eff d. For fixed g the homogeneous transition is α(I − gkkᵀ). For unit k its eigenvalue is α(1 − g) along k and α in orthogonal directions. Keys of norm less than one also preserve the bound. A negative mode requires g‖k‖² > 1. An exact reflection requires g = 2, α = 1 and a unit key in the limit. At s = 1 the initial brake and damping cap g at about 1.87 even with the base gate saturated, so a negative eigenvalue by itself does not guarantee long-horizon tracking. State dependence through s means the bound applies to the frozen-coefficient transition. v1 also has state-dependent surprise gates, so its nonnegative frozen eigenvalue alone cannot decide how it will score on these tests.

For a fixed trained block, finite weights on bounded gate inputs give a uniform α upper bound below one in real arithmetic. The affine injection has norm bounded by 2‖v‖, yielding a BIBO bound for bounded v. The vector step is a convex combination of the prior state and a tanh proposal. The brake approaches zero for large innovations. Input normalization and LunarLander's archived input tanh can compress raw spikes, so the policy audit measures realized gate suppression. Since β_base ≤ 2, a brake below 0.025 guarantees β_eff < 0.05 for any base gate. Initially this requires log1p(s) > (3 + log 39) / softplus(−3), about 137. The initialization therefore relies on learning stronger suppression for the observed scale of innovations.

The signed transition and gated output build on the published reference formulations. [Grazzi et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5a0ce3abb720b740419e193c87afd080-Abstract-Conference.html) · [Yang et al., ICLR 2025](https://research.nvidia.com/publication/2025-04_gated-delta-networks-improving-mamba2-delta-rule)
"""


def ablation(data):
    result = ["## Phase 1 · Seed 0", "",
              "| Task | Test regime / metric | AxiomV2-Gated | AxiomV2-DualState |", "|---|---|---:|---:|"]
    for task, families in data["phase1"]["candidate_ablation"].items():
        gated, dual = (families[f]["test"] for f in (GATED, DUAL))
        for regime, row in gated.items():
            for metric in (key for key in ("return", "mse", "mae") if key in row):
                result.append(f"| {task} | {regime} / {metric} | {row[metric]:.6g} | {dual[regime][metric]:.6g} |")
        if task == LUNAR:
            a, b = (r["sensor_faults"]["surprise_audit"]["spike_steps"] for r in (gated, dual))
            result.extend([
                f"| {task} | Spike gates below 0.05 (%) | {a['beta_eff_lt_005_pct']:.4f} | {b['beta_eff_lt_005_pct']:.4f} |",
                f"| {task} | Paired spike Δβ_eff | {a['paired_delta']['beta_eff']:+.5f} | {b['paired_delta']['beta_eff']:+.5f} |",
                f"| {task} | Spike retained innovation | {a['means']['damping']:.5f} | {b['means']['damping']:.5f} |",
            ])
    result.extend(["",
        "Gated takes priority when it reaches all three clean targets. DualState is selected if it reaches all "
        "three or produces gains of at least 500 Hopper return, 250 Walker2d return or 0.02 forecast MSE on at least one "
        "task without a regression of those "
        "magnitudes. SwiGLU width changes with the added state to keep the budget fixed. A seed-0 advantage "
        "provides evidence for the tested variant. Causal necessity would require additional controls.", "",
        "### State-tracking pilot", "",
        "| Task | Model | Selected LR | Validation L32 (%) | Test by increasing length (%) |",
        "|---|---|---:|---:|---|"])
    for task in TRACKING:
        for family in FAMILIES:
            lr = data["phase1"]["tracking_lr"][task][family]
            cell = next(r for r in data["phase1"]["seed0_trials"]
                        if (r["task"], r["family"], r["lr"]) == (task, family, lr))
            scores = ", ".join(f"{100 * r['accuracy']:.4f}" for r in cell["test"].values())
            result.append(f"| {task} | {family} | {lr:g} | {100*cell['validation']['accuracy']:.4f} | {scores} |")
    s5 = data["selection"]["s5_condition"]
    result.extend(["", f"The focused S5 gate requires A4 L128 accuracy of at least 90%. "
                       f"The winner and v1 measured {100*s5['winner_a4_l128']:.4f}% and {100*s5['v1_a4_l128']:.4f}%."])
    if s5["run"]:
        r = data["cells"]["S5-v2"][data["selection"]["winner"]][0]
        result.append("The 20,000-step S5 check measured " +
                      ", ".join(f"{key} {100*value['accuracy']:.4f}%" for key, value in r["test"].items()) + ".")
    else:
        result.append("The gate stayed closed.")
    result.extend(["", "### ETTm1 validation sweep", "",
                   "| Model | LR | Validation MSE | Selected LR |", "|---|---:|---:|---|"])
    for r in data["phase1"]["seed0_trials"]:
        if r["task"] == FORECAST:
            selected = r["lr"] == data["phase1"]["forecast_lr"][r["family"]]
            result.append(f"| {r['family']} | {r['lr']:g} | {r['validation']['mse']:.6f} | {'yes' if selected else ''} |")
    return result


def comparison(data, heading, tasks):
    result = [f"## {heading}", "",
              "Cells show mean ± sample SD [seed 0, seed 1, seed 2]. Accuracy is in percent.",
              "Each best baseline is the non-Axiom family with the strongest three-seed mean on that row.", "",
              "| Task | Test regime / metric | AxiomNet v1 | AxiomNet v2 | Best baseline |", "|---|---|---|---|---|"]
    for r in data["rows"]:
        if r["task"] in tasks:
            m, best = r["metric"], r["best_baseline"]
            result.append(f"| {r['task']} | {r['regime']} / {m} | {display(r['v1'], m)} | "
                          f"{display(r['v2'], m)} | {best['family']} {display(best, m)} |")
    return result


def guardrail_findings(data):
    result = []
    for r in data["rows"]:
        name = r["task"]
        if name not in GUARDRAILS:
            continue
        a, b = r["v2"]["mean"], r["v1"]["mean"]
        if name == "MQAR-256":
            passed = a >= .999
        elif name == "SpeechCommands-v2" and r["regime"] == "clean":
            passed = a >= .95 and a >= max(b, r["best_baseline"]["mean"])
        else:
            passed = a <= b if r["metric"] == "bpb" else a >= b
        units = "percentage points" if r["metric"] == "accuracy" else "bits per byte"
        delta = (a - b) * (100 if r["metric"] == "accuracy" else 1)
        result.append(f"- **{name} {r['regime']}** · {'met' if passed else 'missed'} ({delta:+.5f} {units} vs v1).")
    return result


def gate_table(data):
    result = ["## LunarLander surprise and Huber audit", "",
              "Each pair compares a corrupted input with its clean counterfactual from the same prior state. "
              "A spike step can also contain dropout or freezing on other channels. Strict clean excludes any "
              "injected fault. The JSON includes quantiles, the all-head shutoff rate, "
              "frequency of effective write gain above one, paired per-head differences and learned gate parameters.", "",
              "| Model | Seed | Spike steps | Layer/head observations | β_eff < 0.05 (%) | Paired Δβ_eff | "
              "Spike retained innovation | Clean retained innovation | Clean return | Fault return |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for family in ("v1", "v2"):
        for seed, row in enumerate(data["lunar_audit"][family]):
            spike = row if family == "v1" else row["spike_steps"]
            delta = spike["paired_beta_eff"] if family == "v1" else spike["paired_delta"]["beta_eff"]
            damping = "—" if family == "v1" else f"{spike['means']['damping']:.5f}"
            clean = row.get("strict_clean_steps", {}).get("means", {}).get("damping")
            clean = "—" if clean is None else f"{clean:.5f}"
            nominal = lookup(data, LUNAR, "nominal", "return")[family]["seeds"][seed]
            fault = lookup(data, LUNAR, "sensor_faults", "return")[family]["seeds"][seed]
            result.append(f"| {family} | {seed} | {spike['steps']} | {spike['layer_head_observations']} | "
                          f"{spike['beta_eff_lt_005_pct']:.4f} | {delta:+.5f} | {damping} | {clean} | {nominal:.2f} | {fault:.2f} |")
    return result


def cost_table(audit):
    result = ["## FP32 contracts and host cost", "",
              "Both kernels match eager forward and backward within 1e-5 absolute error on the audited "
              "inputs. Given identical projections, compiled recurrence streams and reset isolation "
              "are bitwise identical. Full-block tests match within 1e-5 across schedules, with "
              "shape-dependent floating-point GEMM rounding on CUDA. MuJoCo single-step graph capture matches direct policy execution bitwise on the tested rollout and scoring batch sizes.", "",
              f"{audit['host_latency_method']} Each p50/p95 uses 40 samples after five warmups. {audit['mac_method']}", "",
              "| Task | Model | Params | MACs per batch-1 input | Carry scalars | CPU p50 / p95 µs |",
              "|---|---|---:|---:|---:|---:|"]
    for task, families in audit["tasks"].items():
        for family, r in families.items():
            h = r["host_cpu"]
            result.append(f"| {task} | {family} | {r['parameters']:,} | {r['macs_batch1_task_input']:,} | "
                          f"{r['carry_elements_batch1']:,} | {h['p50_us']:.1f} / {h['p95_us']:.1f} |")
    return result


def readme(data, audit):
    winner = data["selection"]["winner"]
    return "\n".join([
        "# AxiomNet v2 on N1X", "",
        f"**Selected candidate · {winner}.** {data['selection']['reason']}",
        f"Confirmation contains {data['expected_confirmation_cells']} cells. "
        f"The experiment contains {data['total_new_cells']} new cells including learning-rate trials. "
        "Existing archives supply the public and LunarLander baselines.", "",
        "## Verdict by weakness", "", *verdicts(data), "", ARCHITECTURE, *ablation(data), "",
        *comparison(data, "Phase 2 · Breakthrough benchmarks", (*TRACKING, *PPO, FORECAST, LUNAR)), "",
        *comparison(data, "Phase 2 · Zero-regression guardrails", GUARDRAILS), "",
        "MQAR aims for 99.9% at both lengths. Speech aims for at least 95% clean and top mean. "
        "Other guardrails compare with the corresponding v1 mean.", "",
        *guardrail_findings(data), "", *gate_table(data), "", *cost_table(audit), "",
        "## Protocol and reproduction", "",
        f"- Parity and A4 use uniformly sampled group elements, lengths 4–32, all valid prefixes, "
        f"batch 128 and {STEPS:,} updates. Each test length uses {SAMPLES:,} held-out sequences. "
        "Seed-0 L32 validation selects the LR from 0.001 and 0.003 and breaks ties toward the smaller LR. "
        "Every 200 updates the tracking trainer records validation and keeps the latest tied checkpoint.",
        "- MuJoCo uses the archived CleanRL-style PPO implementation with 1.5M transitions per cell, "
        "32 held-out episodes per regime and the archived 25% joint velocity dropout.",
        "- LunarLander uses archived multi-pressure PPO, 513 updates of 64 × 32 transitions, 32 held-out "
        "episodes per regime, paired fault streams and the unguarded archived encoder.",
        "- ETTm1, MQAR, SpeechCommands and WikiText preserve the public suite's data, budgets and scoring. "
        "Guardrails reuse v1 learning rates. ETTm1 selects the full-training LR by validation MSE.",
        "- Seed 0 informs model selection. Seeds 1 and 2 replicate training independently. The three-seed "
        "means describe the measured runs and are not uncertainty bounds for a fresh selection.", "",
        "From WSL in the checkout, use the existing public-suite environment and verified cached datasets. "
        "The Lunar simulator uses box2d-py 2.3.8 and pygame-ce 2.5.6, installed under .cache/axiomnet_v2/deps.", "",
        "```bash",
        'suite="算法/脑区网络研究/runs/axiomnet_v2"',
        'bash "$suite/local.sh" verify_data',
        'bash "$suite/local.sh" verify_v2',
        'bash "$suite/local.sh" verify_stream',
        'bash "$suite/local.sh" run_v2 drive --workers 3',
        "```", "",
        "**RK3588 C++20 target-compiled runtime and real-board validation remain pending.** "
        "This is offline PyTorch research on N1X. Control period, deadlines, tail jitter, worst-case "
        "execution bounds, power, thermals and peak memory budgets require board evidence.", "",
        "[Benchmark records](benchmark_summary.json) · [Cost and parity audit](cost_audit.json) · "
        "[Comparison figure](axiomnet_v2_results.png)", "",
    ])
