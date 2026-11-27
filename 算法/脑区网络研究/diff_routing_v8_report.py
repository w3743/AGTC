"""Score the v8 gates and generate the promotion evidence and figure."""
from statistics import mean as average

import numpy as np

from diff_routing_v2_report import CAPACITIES, OPS, aggregate_timing, mark, mean, table
from diff_routing_v5_report import RETURN, decisions, figure
from diff_routing_v6_report import GATE_LABELS, quality_row
import diff_routing_v7_io as v7
import diff_routing_v8_io as io
from diff_routing_v8_model import FLOOR, MGU, NAMES


def score(paired, train, parity, topology, transition, timings):
    decision = decisions(paired, train, parity, topology, transition, timings, names=NAMES)
    decision["candidate_activation"] = train["candidate_activation"]
    decision["fast_gate_floor_percent"] = FLOOR
    decision["training_fast_reach"] = min(sum(n > 0 for n in fit["training_fast_visits"])
                                         for fit in train["fits"] if fit["model"] == MGU)
    return decision


def f(value):
    return f"{value:.5f}" if value is not None else "—"


def screen_rows(screen):
    for label, row in screen["arms"].items():
        wrong = row["r4"]["early_by_group"]["wrong"]
        yield (label, f"{row['nominal_recall']:.2%} / {f(row['nominal_rmse'])}",
               f"{row['ood_recall']:.2%} / {f(row['ood_rmse'])}", f(row["early_return_rmse"]),
               f(wrong["stage0_base"]["rmse"] if wrong else None),
               f"{row['fit']['duration_seconds']:.1f}" if "fit" in row else "Reused")


def report(paired, train, parity, native, transition, timing, timings, decision, screen, recruitment):
    models = paired["models"]
    candidate = models[1]
    rows = {(r["stream"], r["model"]): r for r in transition["rows"]}
    limits = decision["paired_quality_limits"]
    verdict = ("The candidate met the offline promotion criteria." if decision["promotion"]
               else "The promotion gate remains closed.")
    eligible = screen["eligible_activations"]
    screen_eligibility = ("Activations meeting all screen quality targets were " + ", ".join(eligible) + "."
                          if eligible else "Both activations missed at least one screen quality target.")
    activation = train["candidate_activation"]
    baseline = v7.read("paired_summary")["models"][1]
    wrong_head_losses = sum(
        row["arms"]["v8_exact"]["wrong_base_rmse"] is not None
        and row["arms"]["main"]["wrong_base_rmse"] is not None
        and row["arms"]["v8_exact"]["wrong_base_rmse"] > row["arms"]["main"]["wrong_base_rmse"]
        for row in recruitment["rows"])

    def fault_metrics(kind, fault):
        metrics = [r["full"] for r in native["ood"] if (r["model"], r["fault"]) == (kind, fault)]
        assert len(metrics) == 3
        return f"{average(r['recall'] for r in metrics):.2%} / {f(average(r['rmse'] for r in metrics))}"

    lines = [
        "# diff_routing_v8 | End-to-end retrained floored MGU", "",
        f"**{sum(decision['gates'].values())}/10 promotion gates passed. {verdict}**", "",
        "![Paired quality, return errors and ARM64 timing](diff_routing_v8_results.png)", "",
        table(("Model", "Nominal recall / RMSE", "Strict OOD recall / RMSE", "Streams 0–2 return",
               "Streams 10–12 return"), [quality_row(m) for m in (models[0], baseline, candidate)]), "",
        table(("Promotion gate", "Result"), [(name, mark(passed)) for name, passed in decision["gates"].items()]), "",
        f"Exact paired quality limits were {limits['nominal_rmse']:.8f} nominal RMSE, "
        f"{limits['ood_recall']:.8%} OOD recall and {limits['ood_rmse']:.8f} OOD RMSE. "
        f"Early-return limits were {limits['return_rmse']:.8f} and {limits['fresh_return_rmse']:.8f}. "
        "Each gate uses the stricter of the mission threshold and the exact paired Main result.", "",
    ]
    lines += [
        "## Seed 1 activation screen", "",
        f"Each candidate ran the first {screen['optimizer_steps_per_candidate']} AdamW steps of the "
        f"{screen['full_schedule_steps']}-step schedule with the same initialization, batch order and floor 0.55. "
        f"The screen took {screen['elapsed_seconds']:.1f} seconds including builds, dataset and native evaluation. "
        "The Main row uses the complete archived fit.", "",
        table(("Activation", "Nominal recall / RMSE", "Strict OOD recall / RMSE", "Stream 1 early return",
               "R4 wrong-group base-head RMSE", "Fit seconds"), screen_rows(screen)), "",
        f"{screen_eligibility} "
        f"The predeclared rule selected **{activation}**. {screen['selection']} "
        "Stream 1 and Seed 1 quality overlap the formal protocol. Streams 10–12 were held out from selection.", "",
        "## Stage 0 and lifetime", "",
        f"The three formal fits started from seed-specific initialization with {activation} in the recurrence. "
        "The fast gate uses `0.55 + 0.45 × sigmoid(z)` from the first optimizer step. "
        "Slow modulation uses the raw sigmoid. Recruited fast columns subtract the prototype shift in the "
        "gate input. Every drive projection receives the full effective input. Exact Entmax-1.5 scores all "
        "15 original fast columns, with a cap of two active fast columns in native inference. The convex "
        "delta update clips FP32 state to [−1, 1] and has zero explicit `expm1` calls. The MAC tally counts "
        "one multiply-add per active fast gate for the floor.", "",
        "The fits used 3,072 nominal episodes per seed, 640 AdamW steps, batch 24, 10% dropout and zero OOD "
        "curriculum. All three dataset and batch-order hashes matched v2. The archived Main weights and curves "
        "matched their recorded hashes and all 30 paired native Main cohorts replayed exactly. The selected "
        "screen curve and the fresh formal Seed 1 curve matched bit-for-bit over the first 128 logged steps.", "",
        "Early return is the first 20% of each visit with learning disabled. Suite aggregates weight seeds and "
        "regimes equally. OOD aggregates weight seeds and faults equally.", "",
        table(("Model", "Seed", "Nominal RMSE", "OOD recall / RMSE", "Streams 0–2", "Streams 10–12",
               "Bit-exact covered groups"),
              [(m["name"], s["seed"], f(s["nominal_rmse"]), f"{s['ood_recall']:.2%} / {f(s['ood_rmse'])}",
                *(f(s[k]) for k in RETURN), f"{s['intact_frozen_groups']}/5 · {s['fresh_intact_frozen_groups']}/5")
               for m in models for s in m["seeds"]]), "",
        table(("Strict OOD cohort", "Main recall / RMSE", "v8 recall / RMSE"),
              [(name, fault_metrics(0, fault), fault_metrics(MGU, fault))
               for fault, name in enumerate(("Glare", "Mud", "Freeze"), 1)]), "",
        "## Seed 1 recruited fast-weight control", "",
        "At recruitment, native code checks bit equality of drive, edges, gate and rate for the three fast "
        "templates in each new bank. The control swaps those parameters for the Seed 1 v5 templates before "
        "the first use of each bank. Both arms share the v8 group 0, router, slow weights, frozen Stage-0 head "
        "and runtime. Each arm fits its lifetime readouts on the same stream.", "",
        table(("Stream", "Arm", "Wrong ticks", "Wrong-group RMSE", "Wrong-group base-head RMSE", "R4 return",
               "Suite return", "v8 copies / v5 swaps"),
              [(r["stream"], label, arm["wrong_ticks"], f(arm["wrong_rmse"]), f(arm["wrong_base_rmse"]),
                f(arm["r4_early_rmse"]), f(arm["suite_early_rmse"]),
                f"{arm['recruitment']['exact_stage0_fast_columns']} / {arm['recruitment']['donor_fast_columns']}"
                if arm["recruitment"] else "—")
               for r in recruitment["rows"] for label, arm in r["arms"].items()]), "",
        f"Wrong-group base-head RMSE with exact v8 copies exceeded paired Main on "
        f"{wrong_head_losses}/{len(recruitment['rows'])} streams. "
        "The v5-donor arm isolates the effect of recruited fast weights from changes shared across the retrained "
        "v8 backbone and activation.", "",
        "## Routing, stress, parity and topology", "",
        f"Maximum paired MAC spread was {decision['maximum_paired_mac_spread']:.3%}. "
        f"Minimum native support ≤2 was {decision['min_training_native_le2']:.3%} in training and "
        f"{decision['min_runtime_native_le2']:.3%} across runtime cohorts. Minimum reach was "
        f"{decision['training_fast_reach']}/15 in training and "
        f"{decision['min_runtime_initial_fast_reach']}/15 in runtime. The full-dimensional, support-boundary "
        f"and delayed-path gradchecks completed with zero STE. Extreme-stress peak absolute state was "
        f"{decision['stress_peak_abs_state']:.9f}. Peak R4 early-return absolute state was "
        f"{max(decision['r4_peak_abs_state'].values()):.9f}.", "",
        table(("API", "FP32 cases <1e-5", "Max absolute trace error"),
              [(op, f"{decision['fp32_pass_count'][op]}/15", f"{decision['max_fp32_trace_error'][op]:.4g}")
               for op in OPS]), "",
        table(("Model", "Holm p ≤ .05", "Nominal dissociation", "Glare dissociation"),
              [(NAMES[k], f"{row['holm_significant']}/6", f"{row['nominal_dissociation']}/3",
                f"{row['glare_dissociation']}/3") for k, row in decision["topology"].items()]), "",
        "The topology audit used 4,096 permutation draws per test, Holm correction across 12 tests and "
        "12 degree-preserving rewire draws per seed and condition.", "",
        "## N1X ARM64 C++20 latency", "",
        table(("Model", "API", *CAPACITIES, "Across capacities"),
              [(NAMES[k], op, *(f"{c['p50']:.2f} / {c['p99']:.2f}" for c in timings[k, op]["capacity"]),
                f"{timings[k, op]['p50']:.2f} / {timings[k, op]['p99']:.2f}") for k in NAMES for op in OPS]), "",
        f"Values are p50 / p99 in µs, pinned to CPU {timing['pin']} with GCC {parity['compiler']} "
        f"and `{' '.join(timing['flags'])}`. Two shuffled sweeps ran 49,152 timed calls per seed, "
        "capacity and API after three 4,096-call warmups per cell. Timing uses group 0 at each resident "
        "capacity. The gate uses medians of cell quantiles, paired wins or ties, ≤1.05× Main and p99 ≤11.5 µs. "
        "The timing JSON retains CPU and guest telemetry, percentile cells, raw sample hashes and observed maxima. "
        "The guest exposed GPU and memory telemetry. CPU temperature and frequency were unavailable.", "",
        "Candidate/Main aggregate p99 ratios were "
        f"{decision['latency_us']['step']['ratio']['p99']:.3f}× for `step()` and "
        f"{decision['latency_us']['step_and_learn']['ratio']['p99']:.3f}× for `step_and_learn()`.", "",
        "## Reproduction and deployment scope", "",
        f"Training source commit `{train['source_commit']}` and measurement commit "
        f"`{timing['measurement_commit']}`. Formal candidate fit times averaged "
        f"{average(r['duration_seconds'] for r in train['fits'] if r['model'] == MGU):.1f} seconds per seed. "
        "Run locally from the N1X worktree with the archived v2 Main and v5 Seed 1 files in their ignored raw directories.", "",
        "    PY=/opt/agtc-brain-cuda/bin/python",
        "    $PY diff_routing_v8_train.py --screen",
        "    $PY diff_routing_v8_train.py",
        "    $PY diff_routing_v8_tests.py --trained --skip-build",
        "    $PY diff_routing_v8_evaluate.py --core 5",
        "    $PY diff_routing_v8_report.py", "",
        "**Offline local N1X WSL2 desktop ARM64 research benchmark. RK3588 real-board validation is pending.** "
        "Python and PyTorch serve the offline training and reference. Native inference and online learning "
        "use C++20. Vehicle workload, control deadline, long-duration thermal and power behavior and "
        "worst-case runtime remain pending.", "",
        "[Decisions](promotion_gate.json) · [Seed 1 screen](screen_summary.json) · [Training](training_summary.json) · "
        "[Paired quality](paired_summary.json) · [Native cohorts](native_summary.json) · "
        "[Transitions](transition_audit.json) · [Recruitment control](recruitment_audit.json) · "
        "[Parity and stress](trained_parity.json) · [Topology](topology_audit.json) · "
        "[ARM64 latency](arm64_timing_summary.json)", "",
    ]
    (io.RUN / "README.md").write_text("\n".join(lines), encoding="utf-8")
    figure(models, rows, timings, decision, run=io.RUN, version="v8",
           subtitle=f"Retrained floored {activation} MGU", gate_labels=GATE_LABELS)


def main():
    io.require_n1x()
    paired, train, parity, topology, native, transition, timing, screen, recruitment = map(io.read, (
        "paired_summary", "training_summary", "trained_parity", "topology_audit", "native_summary", "transition_audit",
        "arm64_timing_summary", "screen_summary", "recruitment_audit"))
    assert train["source_sha256"] == parity["source_sha256"] == io.source_hashes()
    assert timing["executable_sha256"] == recruitment["executable_sha256"] == io.digest(io.EXE)
    assert timing["flags"] == parity["flags"] == io.flags(train["candidate_activation"])
    assert screen["selected_activation"] == train["candidate_activation"]
    screen_dir = io.RAW / f"screen_{train['candidate_activation']}"
    curve = f"curve_s{screen['seed']}_m{MGU}.npy"
    prefix = np.load(screen_dir / curve)
    formal = np.load(io.RAW / curve)
    steps = screen["optimizer_steps_per_candidate"]
    assert len(prefix) == steps and prefix.tobytes() == formal[:steps].tobytes()
    timings = aggregate_timing(timing, tuple(NAMES))
    decision = score(paired, train, parity, topology, transition, timings)
    decision["formal_seed1_screen_prefix_bit_exact"] = True
    io.save(io.RUN / "promotion_gate.json", decision)
    report(paired, train, parity, native, transition, timing, timings, decision, screen, recruitment)
    print(f"{sum(decision['gates'].values())}/10 gates passed")
    for name, passed in decision["gates"].items():
        print(f"{mark(passed)} {name}")


if __name__ == "__main__":
    main()
