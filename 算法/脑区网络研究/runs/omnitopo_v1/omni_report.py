"""Write the human-readable OmniTopo result with paired scaling and ablations."""
import json

import numpy as np

from omni_plot import chart
from omni_run import HERE, OMNI, read_json, require_pilot
from omni_scores import FAMILIES, METRICS, SCALED, SCALE_METRICS, collect, tour_values, values


def mean(vals, digits=2):
    return f"{np.mean(vals):.{digits}f}" if len(vals) == 3 else "—"


def table(out, columns, rows):
    out.extend(("", "| " + " | ".join(columns) + " |",
                "| " + " | ".join(["---"] * len(columns)) + " |"))
    out.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    out.append("")


def delta_cell(data, task, family, field, digits):
    low, high = [values(data, s, task, family, field) for s in (1, 10)]
    if len(low) != 3 or len(high) != 3:
        return "—"
    return f"{mean(low, digits)} → {mean(high, digits)} ({np.mean(high)-np.mean(low):+.{digits}f})"


def retention(data, scale, family, mode, regime=0):
    if family == OMNI and mode == "raw":
        mode = "nnls"
    return [r["returned"][mode][regime]["mean"] - r["after"][regime]["mean"]
            for r in data["standard"][str(scale)].get(family, ()) if mode in r["returned"]]


def outcomes(out, data):
    if data["missing"]:
        out.append(f"**Partial evidence.** {len(data['missing'])} expected formal case files are pending. "
                   "An em dash denotes an incomplete three-seed cell.")
        return
    wins = []
    for task, field, label, digits in (*METRICS, *SCALE_METRICS[-2:]):
        a = np.mean(values(data, 1, task, OMNI, field))
        controls = {f: np.mean(values(data, 1, task, f, field)) for f in FAMILIES[1:]}
        top = max(controls, key=controls.get)
        if a > controls[top]:
            wins.append(label)
    outcome = ", ".join(wins) if wins else "zero metrics"
    out.append(f"At 1×, OmniTopo had the highest three-seed mean on {outcome}. "
               "The per-task table shows the remaining gaps.")
    comparisons = []
    for task, field, label, digits in SCALE_METRICS:
        losers = []
        for family in SCALED:
            low, high = [np.array(values(data, s, task, family, field)) for s in (1, 10)]
            if len(low) == len(high) == 3 and high.mean() < low.mean():
                losers.append(f"{family} {high.mean()-low.mean():+.{digits}f}")
        if losers:
            comparisons.append(f"{label} ({', '.join(losers)})")
    out.append("Held-out regressions at 10× appeared on " + " · ".join(comparisons) + "." if comparisons
               else "All reported 10× means matched or improved on their corresponding 1× means.")
    for scale in (1, 10):
        own = np.mean(tour_values(data, scale, OMNI))
        best_family = max(SCALED[1:], key=lambda f: np.mean(tour_values(data, scale, f)))
        control = np.mean(tour_values(data, scale, best_family))
        r3 = np.mean(tour_values(data, scale, OMNI, regime=3))
        argmax = np.mean(tour_values(data, scale, OMNI, "argmax"))
        out.append(f"The {scale}× standard OmniTopo tour macro was {own:.2f}, versus "
                   f"{control:.2f} for {best_family}. OmniTopo hard argmax averaged "
                   f"{argmax:.2f} and NNLS frozen R3 averaged {r3:.2f}.")
    nnls, hard = (tour_values(data, 1, OMNI, mode, 3, composition=True) for mode in ("raw", "argmax"))
    paired = np.asarray(nnls)-hard
    largest = max(SCALED[1:], key=lambda f: np.mean(tour_values(data, 1, f, regime=3, composition=True)))
    versus = np.asarray(nnls) - tour_values(data, 1, largest, regime=3, composition=True)
    out.append(f"Against {largest}, the best composition control, NNLS led by {versus.mean():+.2f} "
               f"with {int((versus > 0).sum())}/3 seed wins.")
    out.append(f"On the unseen composite, NNLS minus hard argmax was {paired.mean():+.2f} points "
               f"with {int((paired > 0).sum())}/3 seed wins. This ablation shares the same checkpoint.")


def report(data):
    out = ["# OmniTopo v1", "",
           "Offline recurrent PPO on upstream POPGym and Gymnasium. All formal cells use 32 held-out "
           "episodes for each training seed 0, 1 and 2. The seed is the unit of replication.", "",
           "[Paired episodes](benchmark_summary.json) · [Numerical checks](verification.json) · "
           "[Scorecard](omnitopo_v1_results.png) · [Split-screen GIF](omnitopo_splitscreen.gif) · "
           "[Standalone replay](omnitopo_replay.html)", ""]
    outcomes(out, data)
    out.extend(("", "## Seed 0 configuration gate", "",
                "Both pilots used the full paired budgets and 32 held-out episodes starting at 95,000,000. "
                "The selected unified configuration bounds the shared post-FFN representation with tanh. "
                "All three gates passed before formal training. The seed 0 checkpoints were reused as-is."))
    table(out, ("Task", "Linear output", "Bounded output", "Gate"), (
        (task, f"{data['pilots']['linear'][task]['score']['mean']:.4f}",
         f"{row['score']['mean']:.4f}", f"{row['target']:.4f}")
        for task, row in data["pilots"]["tanh"].items()
    ))
    out.extend(("## 1× matched results", "",
                "Return is averaged across training-seed means. Raw and guarded faults use the same corruption draws."))
    table(out, ("Metric", *FAMILIES), (
        (label, *(mean(values(data, 1, task, f, field), d) for f in FAMILIES))
        for task, field, label, d in (*METRICS, *SCALE_METRICS[-2:])
    ))
    out.extend(("## Paired parameter scaling", "",
                "Each cell shows 1× → 10× with the signed change in parentheses. "
                "Seed deltas and matched training budgets are below. "
                "Distinguishing overfitting from PPO optimization difficulty requires evidence beyond held-out declines."))
    table(out, ("Metric", *SCALED), (
        (label, *(delta_cell(data, task, f, field, digits) for f in SCALED))
        for task, field, label, digits in SCALE_METRICS
    ))
    table(out, ("Family", "Cards 1×", "Cards 10×", "Lunar 1×", "Lunar 10×"), (
        (family, *(f"{data['nominal'][str(s)][task][family][0]['cost']['parameters']:,}"
                   if data["nominal"][str(s)][task][family] else "—"
                   for task in ("cards", "lunar") for s in (1, 10))) for family in SCALED
    ))
    out.extend(("### Concentration completion", "",
                "Matched pairs are counted at the end of each held-out episode. There are 26 pairs per deck."))
    table(out, ("Family", "Pairs 1×", "Pairs 10×", "Completed decks 1×", "Completed decks 10×"), (
        (f, *(mean(card_stat(data, s, f, "pairs_matched"), 2) for s in (1,10)),
         *(f"{np.mean(stat):.1%}" if len(stat) == 3 else "—" for s in (1,10)
           for stat in (card_stat(data, s, f, "complete"),))) for f in SCALED
    ))
    out.extend(("### Seed-level OmniTopo", ""))
    table(out, ("Scale", "Metric", "Seed 0", "Seed 1", "Seed 2"), (
        (f"{s}×", label, *([f"{v:.{digits}f}" for v in row] if len(row) == 3 else ["—"]*3))
        for s, metrics in ((1, (*METRICS, *SCALE_METRICS[-2:])), (10, SCALE_METRICS))
        for task, field, label, digits in metrics for row in (values(data, s, task, OMNI, field),)
    ))
    out.extend(("### Paired scaling deltas by seed", ""))
    table(out, ("Metric", "Family", "Seed 0", "Seed 1", "Seed 2"), (
        (label, f, *([f"{v:+.{digits}f}" for v in np.asarray(high)-low]
                     if len(low) == len(high) == 3 else ["—"]*3))
        for task, field, label, digits in SCALE_METRICS for f in SCALED
        for low, high in ((values(data, 1, task, f, field), values(data, 10, task, f, field)),)
    ))
    out.extend(("## Standard frozen return tour", "",
                "R0 retention is frozen R0 minus its immediate post-acquisition return. "
                "Guarded retention uses the raw acquisition reference. Every regime uses the same held-out seeds."))
    table(out, ("Scale", "Policy", "Route", "R0", "R1", "R2", "R3", "Macro", "R0 retention Δ"), (
        (f"{s}×", family, ("NNLS raw" if mode == "raw" and family == OMNI else mode),
         *(mean(tour_values(data, s, family, mode, r)) for r in range(4)),
         mean(tour_values(data, s, family, mode)), mean(retention(data, s, family, mode)))
        for s, families in ((1, FAMILIES), (10, SCALED)) for family in families
        for mode in (("raw", "argmax", "guarded") if family == OMNI else ("raw", "guarded"))
    ))
    table(out, ("Scale", "Seed", "Recruitment by phase / update", "R0 NNLS retention Δ", "Bitwise checks",
                "Peak policy + physics params"), (
        (f"{s}×", r["seed"], ", ".join(f"R{e['regime']}@{e['update']}" for e in r["events"]
                                     if e["event"][1] == "recruit") or "none",
         f"{r['returned']['nnls'][0]['mean']-r['after'][0]['mean']:+.2f}", r["frozen_checks"],
         f"{max(e['policy_parameters']+e['forward_parameters'] for e in r['growth']):,}")
        for s in (1,10) for r in data["standard"][str(s)].get(OMNI,())
    ))
    out.extend(("## Zero-shot gravity plus crosswind", "",
                "After nominal pretraining, the controlled tour gave every policy 262,144 transitions each on "
                "nominal, gravity −11.8, and crosswind 19 with zero turbulence. Frozen evaluation "
                "then combined gravity −11.8 with crosswind 19, the first time any policy saw the composite. "
                "The two OmniTopo routes share each checkpoint. Hard argmax applies a unit coefficient "
                "to the most active bank when the fit activates at least one bank."))
    table(out, ("1× policy", "Route", "Nominal", "Gravity", "Crosswind", "Composite",
                "Composite seeds 0 / 1 / 2"), (
        (family, ("NNLS raw" if mode == "raw" and family == OMNI else mode),
         *(mean(tour_values(data, 1, family, mode, r, composition=True)) for r in range(4)),
         " / ".join(f"{v:.2f}" for v in tour_values(data, 1, family, mode, 3, composition=True)) or "—")
        for family in SCALED for mode in (("raw", "argmax", "guarded") if family == OMNI else ("raw", "guarded"))
    ))
    if rows := data["composition"].get(OMNI, ()):
        out.append("Composite joint activation counts only in-flight ticks with two or more α coefficients "
                   "above 0.05. Positive coefficients indicate dynamics fit, which can differ from policy benefit.")
        table(out, ("Seed", "Mean α by slot", "Joint activation", "Recruitment by phase / update"), (
            (r["seed"], " / ".join(f"{a:.3f}" for a in r["returned"]["nnls"][3]["weights"]),
             f"{r['returned']['nnls'][3]['joint_weight_fraction']:.1%}",
             ", ".join(f"R{e['regime']}@{e['update']}" for e in r["events"]
                       if e["event"][1] == "recruit") or "none")
            for r in rows
        ))
    out.extend(("## Engineering evidence", ""))
    verify = HERE / "verification.json"
    if verify.exists():
        proof = read_json(verify)
        table(out, ("Scale", "Base policy", "Policy per adapter", "Forward model per bank",
                    "Birth jump", "Base effective / dense MACs", "Expanded effective / dense MACs", "Batch-1 CPU raw p50 / p99",
                    "Expanded raw p50 / p99"), (
            (f"{s}×", f"{n['base']:,}", f"{n['adapter']:,}", 343, f"{n['first_birth_jump']:.1f}",
             cost_cell(r, "raw", "base"), cost_cell(r, "expanded_raw", "expanded"),
             f"{r['raw']['us']['p50']:.1f} / {r['raw']['us']['p99']:.1f} µs",
             f"{r['expanded_raw']['us']['p50']:.1f} / {r['expanded_raw']['us']['p99']:.1f} µs"
             if "expanded_raw" in r else "—")
            for s, r in proof["engineering"].items() for n in (proof["sequence"][s],)
        ))
        table(out, ("Guard audit", "Random clean RMSE", "Omni nominal max clean RMSE", "Nominal runs"), (
            (task, f"{r['random']['overall_rmse'][0]:.8f}",
             f"{max(p['overall_rmse'][0] for p in r['policies'].values()):.8f}" if r["policies"] else "—",
             len(r["policies"])) for task, r in proof["guard"].items()
        ))
        table(out, ("Scale", "Expanded routing p50 / p99", "Forward MACs per airborne tick"), (
            (f"{s}×", f"{r['expanded_raw']['routing_us']['p50']:.1f} / "
             f"{r['expanded_raw']['routing_us']['p99']:.1f} µs", r["expanded"]["forward_macs_airborne"])
            for s, r in proof["engineering"].items()
            if "expanded_raw" in r and r["expanded_raw"].get("routing_us") is not None
        ))
    out.extend(("Dense MACs count a full 64-step attention window, recurrence, dense layers "
                "and all resident adapter kernels. Effective MACs count unmasked tokens and nonzero-weight adapters. The routing measurements cover the forward predictors and bounded fit. "
                "Host latency includes the Python controller and optionally the guard and routing. "
                "Each latency trace uses a single CPU thread, 200 warm-up steps and 1,800 measured steps.",
                "",
                "## Learning and routing protocol", "",
                "The simulator driver uses regime IDs for physics, reset seeds, and audit labels. Policy inputs "
                "contain observations and, after expansion, weights derived from past airborne transitions and "
                "commanded actions. The detector receives observations, commanded actions and reset flags. A synchronized "
                "reset clears transient evidence. The fixed first 4,096-tick clock defines nominal calibration, following v2.",
                "",
                "The shared block combines a selective SSM with a causal depthwise 4-tap convolution and "
                "64-token relative-bias attention. A gate fuses both streams before a SwiGLU FFN. "
                "Each bank adds independent hidden and actor/critic residuals. A new bank initializes both outputs "
                "to zero. Forward models predict action-conditioned residual acceleration about a kinematic "
                "integrator. Routing solves a bounded L1-penalized fit on an EMA of past objectives. The v2 novelty "
                "test also checks what is unexplained by the bounded residual projection. MemoryCurve v2 applies "
                "power-law retention and spacing credit. Bank 0 stays pinned.",
                "",
                "PPO uses 64 environments × 32 steps, four epochs, 32-environment minibatches, Adam with "
                "learning rate 0.0003 annealed by 85%, and the archived train/evaluation seeds. Nominal transition "
                "budgets are 1,572,864 for Concentration, 393,216 each for RepeatPrevious and CartPole, "
                "and 786,432 for Lunar. The tour uses 262,144 per regime. Control policies carry their Adam state from nominal PPO into their tour. OmniTopo updates Bank 0 during nominal "
                "tour calibration and only the open adapter afterward. Between acquisitions, trajectories are collected "
                "with all policy parameters frozen. MambaSSM 10× uses the same affine recurrence and its CUDA scan "
                "regroups FP32 arithmetic. CPU rollout uses the archived arithmetic.",
                "",
                "## Reproduction and RK3588 status", "",
                "Run from the research directory with the archived WSL environment. The run.sh phases are "
                "pilot, nominal, tours, score, verify, replay and report.",
                "",
                "This is offline PyTorch/Gymnasium/POPGym research. Onboard delivery requires a compiled C++20 "
                "implementation for RK3588. Real-board numerical parity, latency tails, resources, thermals "
                "and fault recovery remain pending. The vehicle control-period limits and real-time worst-case "
                "latency budget are pending."))
    return "\n".join(out) + "\n"


def card_stat(data, scale, family, key):
    rows = data["nominal"][str(scale)]["cards"][family]
    return [float(np.mean(row["nominal"][key])) for row in rows if key in row["nominal"]]


def cost_cell(row, measurement, nominal):
    if nominal not in row:
        return "—"
    effective = row[measurement].get("mean_effective_policy_macs")
    return f"{effective:,.0f} / {row[nominal]['macs']:,}" if effective is not None else f"{row[nominal]['macs']:,}"


def main():
    require_pilot()
    data = collect()
    path = HERE / "benchmark_summary.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                    encoding="utf8")
    temp.replace(path)
    chart(data)
    (HERE / "README.md").write_text(report(data), encoding="utf8")
    print(f"Report written with {len(data['missing'])} missing case files", flush=True)


if __name__ == "__main__":
    main()
