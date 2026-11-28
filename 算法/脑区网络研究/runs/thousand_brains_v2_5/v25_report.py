"""Publish compact paired evidence and apply the manifold promotion gates."""

from collections import Counter
from importlib.metadata import version

import numpy as np

import public_benchmark as public
from clean_evaluate import check_scores
from public_benchmark_tour import TOUR_UPDATES
from v2_evaluate import MAMBA, TRANSFORMER
from v2_run import RAW as V2_RAW, V2 as PRIOR
from v25_model import FAN_IN, RMS_FLOOR, SPECIALIST_SIZE, WIDTH
from v25_run import BUDGETS, EPISODES, FIXED, HERE, RAW, SEEDS, TRAIN, V2, case_path, read, sha


ARCHIVES = ("public_benchmarks_v1", "thousand_brains_v1", "thousand_brains_clean_v1", "thousand_brains_v2")
FAMILIES = ("FreeTopo v1.1", "TBNet v1", "TBNet-Clean", PRIOR, V2, MAMBA, TRANSFORMER, "GRU")
METRICS = (
    ("cards", "nominal", "Concentration", 3),
    ("repeat", "nominal", "RepeatPrevious", 3),
    ("cart", "nominal", "CartPole nominal", 3),
    ("cart", "fault", "CartPole raw faults", 3),
    ("cart", "guard_fault", "CartPole guarded faults", 3),
    ("lunar", "nominal", "Lunar nominal", 2),
    ("lunar", "fault", "Lunar raw faults", 2),
    ("lunar", "guard_fault", "Lunar guarded faults", 2),
)
MODES = ("nominal", "fault", "guard_nominal", "guard_fault")
LIFECYCLE = ("consolidate", "spacing", "natural_death", "pressure_eviction", "unfinished_retired")
FORGETTING_LIMIT = 5.


def trial(task, seed, family):
    dest = case_path(task, seed, family)
    row = read(dest / "evaluation.json")
    assert row["updates"] == BUDGETS[task]
    assert sha(dest / "checkpoint.pt") == row["checkpoint_sha256"]
    assert 53_000 <= row["cost"]["parameters"] <= 64_000
    assert row["cost"]["edge_fraction"] == (1. if family == FIXED else FAN_IN / WIDTH)
    return row


def tour_case(seed):
    dest = case_path("lunar", seed)
    tour = read(dest / "tour.json")
    assert tour["updates"] == TOUR_UPDATES and len(tour["curves"]) == 4 * TOUR_UPDATES
    assert sha(dest / "tour.pt") == tour["checkpoint_sha256"]
    for mode in ("before", "after", "returned"):
        for item in tour[mode]:
            check_scores(item, seed)
    curves = tour.pop("curves")
    structure = tour.pop("structure")
    tour["specialists"] = [e for e in structure if e["kind"] == "specialist_clone"]
    tour["rigl"] = {k: sum(e.get(k, 0) for e in structure) for k in ("pruned", "regrown")}
    tour["banks"] = {k: v for k, v in tour.pop("routing").items() if k != "predictors"}
    tour["detector_trace"] = [
        dict(update=r["update"], regime=r["regime"], nominal_score=r["normalized_by_action"][0],
             evidence=r["action_evidence"], winner=r["winner"], training_bank=r["bank"])
        for r in curves if 365 <= r["update"] <= 435
    ]
    tour["recruitment"] = [e for e in tour["events"] if e["event"][1] == "recruit"]
    counts = Counter(e["event"][1] for e in tour["events"])
    tour["lifecycle_counts"] = {event: counts[event] for event in LIFECYCLE}
    tour["regime_bank"] = [0] + [next((e["event"][2] for e in tour["recruitment"] if e["regime"] == r), None)
                                  for r in range(1, 4)]
    tour["retention_delta"] = [a["mean"] - b["mean"] for a, b in zip(tour["returned"], tour["after"])]
    return tour


def collect():
    archived = read(HERE.parent / ARCHIVES[-1] / "benchmark_summary.json")
    assert archived["trainer"] == TRAIN and archived["updates"] == BUDGETS
    assert archived["seeds"] == list(SEEDS) and archived["episodes"] == EPISODES
    tasks = {}
    for task, group in archived["tasks"].items():
        tasks[task] = {family: [{k: v for k, v in row.items() if k in (*MODES, "guard_nominal_v1", "guard_fault_v1", "seed", "cost", "checkpoint_sha256")}
                                for row in rows] for family, rows in group.items()}
        tasks[task][V2] = [trial(task, s, V2) for s in SEEDS]
        for rows in tasks[task].values():
            for s, row in zip(SEEDS, rows, strict=True):
                for key in MODES:
                    if key in row:
                        check_scores(row[key], s)
    tours = {family: [{key: row[key] for key in ("after", "returned", "checkpoint_sha256")}
                      for row in rows] for family, rows in archived["tours"].items()}
    tours[V2] = [tour_case(s) for s in SEEDS]
    for rows in tours.values():
        for s, row in zip(SEEDS, rows, strict=True):
            for key in ("after", "returned"):
                for result in row[key]:
                    check_scores(result, s)
    pilot = {label: read(case_path(task, 0, family) / "pilot.json") for label, task, family in (
        ("lunar", "lunar", V2), ("repeat", "repeat", V2), ("dense_lunar", "lunar", FIXED))}
    for label, task, family in (("lunar", "lunar", V2), ("repeat", "repeat", V2), ("dense_lunar", "lunar", FIXED)):
        assert pilot[label]["score"]["seeds"] == list(range(95_000_000, 95_000_000 + EPISODES))
        assert pilot[label]["checkpoint_sha256"] == sha(case_path(task, 0, family) / "checkpoint.pt")
    return dict(parent="d7431a094d8da1e19a0057a030c7b20e498c5cf9", seed_ids=SEEDS, episodes=EPISODES,
                ppo=TRAIN, env_ids=public.TASKS, updates=BUDGETS, tour_updates_per_regime=TOUR_UPDATES,
                versions={k: version(k) for k in ("torch", "gymnasium", "popgym", "numpy")},
                configuration=dict(fan_in=FAN_IN, width=WIDTH, recurrent_rms_floor=RMS_FLOOR,
                                   specialist_columns=SPECIALIST_SIZE),
                archive_sha256={name: sha(HERE.parent / name / "benchmark_summary.json") for name in ARCHIVES},
                guard_calibration_sha256={task: sha(V2_RAW / f"guard-{task}.json") for task in ("cart", "lunar")},
                pilot=pilot, tasks=tasks, tours=tours, fixed=[trial("lunar", s, FIXED) for s in SEEDS],
                v2_r3_recruitment=[next(e["update"] for e in row["events"]
                                        if e["regime"] == 3 and e["event"][1] == "recruit")
                                   for row in archived["tours"][PRIOR]],
                v2_frozen_bank_ticks=archived["verification"]["frozen_return_bank_ticks"],
                sensor={t: read(RAW / f"sensor-{t}.json") for t in ("cart", "lunar")},
                verification=read(HERE / "verification.json"), replay=read(HERE / "replay_manifest.json"))


def scores(data, task, key, family):
    rows = data["fixed"] if family == FIXED else data["tasks"][task][family]
    return np.array([row[key]["mean"] for row in rows if key in row])


def tours(data, family, key="returned"):
    return np.asarray([[r["mean"] for r in row[key]] for row in data["tours"][family]])


def gates(data):
    repeat = scores(data, "repeat", "nominal", V2).mean()
    cart = scores(data, "cart", "nominal", V2).mean()
    lunar = scores(data, "lunar", "nominal", V2)
    guarded = scores(data, "lunar", "guard_fault", V2).mean()
    dense = scores(data, "lunar", "nominal", FIXED)
    detection = [sum(any(e["regime"] == regime for e in row["recruitment"]) for row in data["tours"][V2])
                 for regime in range(4)]
    macro = tours(data, V2).mean()
    transformer = tours(data, TRANSFORMER).mean()
    retention = tours(data, V2) - tours(data, V2, "after")
    forgetting = np.maximum(-retention, 0.).mean()
    mac = [row["held_out_policy_macs"]["effective_macs"] for row in data["tasks"]["lunar"][V2]]
    dense_mac = [row["held_out_policy_macs"]["effective_macs"] for row in data["fixed"]]
    savings = 1 - np.mean(mac) / np.mean(dense_mac)
    clean = data["sensor"]["lunar"]
    nominal_rmse = max(r["overall_rmse"][0] for r in clean["held_out_nominal"])
    random_rmse = clean["reference_probe"]["overall_rmse"][0]
    clean_bits = sum(sum(r["bit_changes"]) for r in (clean["reference_probe"], *clean["held_out_nominal"]))
    backbone = repeat >= .88 and cart >= .88 and lunar.mean() >= 155.
    tour_gate = detection == [0, 3, 3, 3] and macro > max(81.28, transformer) and forgetting <= FORGETTING_LIMIT
    efficiency = (lunar - dense).mean() >= -5. and savings >= .20
    bypass = nominal_rmse == random_rmse == clean_bits == 0 and guarded >= 155.
    return dict(go=bool(backbone and tour_gate and efficiency and bypass), passed=list(map(bool, (
                    backbone, tour_gate, efficiency, bypass))), repeat=float(repeat), cart=float(cart),
                lunar=float(lunar.mean()), guarded=float(guarded), frozen_macro=float(macro),
                transformer_macro=float(transformer), detection=detection,
                retention=float(retention.mean()), forgetting=float(forgetting),
                difference=float((lunar - dense).mean()), dense_lunar=float(dense.mean()),
                policy_macs=mac, dense_macs=dense_mac, mac_savings=float(savings),
                clean_nominal_rmse=nominal_rmse, clean_random_rmse=random_rmse, clean_bit_changes=clean_bits)


def value(values, decimals):
    return f"{values.mean():.{decimals}f}" if len(values) else "—"


def readme(data, result):
    verdict = "GO" if result["go"] else "NO-GO"
    detection = "/".join(map(str, result["detection"]))
    rows = [
        "# TBNet-v2.5 sensorimotor benchmark", "",
        f"**{verdict} for introducing the 3D learnable-curvature manifold `M_κ³`.**", "",
        "| Gate | Target | Measured | Result |", "| --- | --- | --- | --- |",
    ]
    details = [
        ("1. Unified backbone", "Repeat ≥0.88, Cart ≥0.88, Lunar ≥155 with one configuration",
         f"Repeat {result['repeat']:.3f}, Cart {result['cart']:.3f}, Lunar {result['lunar']:.2f}"),
        ("2. Continual tour", "0/3/3/3 detection, macro >81.28 and above Transformer, near-zero forgetting",
         f"{detection}, macro {result['frozen_macro']:.2f}, retention {result['retention']:+.2f}, mean drop {result['forgetting']:.2f}"),
        ("3. Efficiency", "Within 5 Lunar points of FixedDense or better, ≥20% fewer effective MACs",
         f"{result['difference']:+.2f} points, {result['mac_savings']:.1%} fewer MACs"),
        ("4. BypassGuard", "Exactly 0.0000 clean RMSE on nominal and random probes, guarded faults ≥155",
         f"{result['clean_nominal_rmse']:.4f} / {result['clean_random_rmse']:.4f} RMSE, faults {result['guarded']:.2f}"),
    ]
    for (gate, target, observed), passed in zip(details, result["passed"], strict=True):
        rows.append(f"| {gate} | {target} | {observed} | {'PASS' if passed else 'MISS'} |")
    rows += [
        "", "[Scorecard](thousand_brains_v2_5_results.png) · [Split-screen GIF](tbnet_v2_5_splitscreen.gif) · "
        "[Standalone replay](thousand_brains_v2_5_replay.html) · [Paired episode results](benchmark_summary.json) · "
        "[Numerical verification](verification.json)", "",
        "## Protocol and Seed 0 pilot", "",
        f"The same recurrent RMS floor ({RMS_FLOOR:.2f}), fan-in ({FAN_IN}/{WIDTH}), PPO settings and backbone "
        "configuration apply to continuous Box and one-hot Discrete observations. Observation and action interfaces "
        "retain their task dimensions and v2 action-count-dependent vote width. The sparse model starts with two columns "
        "and may grow to six. FixedDense starts with all six and 40/40 recurrence. Both allocate the same parameter "
        "count for each given task.", "",
        "PPO used the archived environment, minibatch, action and fault seeds. Each formal cell contains 32 held-out "
        "episodes for each training seed 0, 1 and 2. Budgets were 1,572,864 transitions for Concentration, 393,216 "
        "each for RepeatPrevious and CartPole, 786,432 for Lunar and 262,144 per tour regime. The training split and "
        "extra Concentration phase match the archive. Archived comparator scores are reused at the episode level.", "",
        "The pilot used the same training budgets and 32 episodes starting at 95,000,000. Formal evaluation starts at "
        "90,000,000, 90,010,000 and 90,020,000. The same pilot checkpoints were carried into formal evaluation with no "
        "config change after the pilot.", "",
        "| Pilot | Mean | Target | Outcome | Effective MACs/tick |", "| --- | ---: | ---: | --- | ---: |",
    ]
    for name, label in (("lunar", "Lunar v2.5"), ("repeat", "RepeatPrevious v2.5"), ("dense_lunar", "Lunar FixedDense")):
        row = data["pilot"][name]
        cost = f"{row['effective_macs']['effective_macs']:,.1f}" if row["effective_macs"] else "—"
        target = f"{row['target']:.2f}" if name != "dense_lunar" else "—"
        state = ("PASS" if row["passed"] else "MISS") if name != "dense_lunar" else "Comparator"
        rows.append(f"| {label} | {row['score']['mean']:.4f} | {target} | {state} | {cost} |")
    rows += ["", "## Paired results", "", "| Metric | " + " | ".join(FAMILIES) + " |",
             "| --- |" + " ---: |" * len(FAMILIES)]
    for task, key, metric, decimals in METRICS:
        rows.append("| " + metric + " | " + " | ".join(value(scores(data, task, key, f), decimals)
                                                        for f in FAMILIES) + " |")
    rows += ["", "LunarLander uses raw episodic return. POPGym uses the archived return scale. "
             "Blank comparisons had no archived score under that guard. Seed-wise scores, raw episode returns, "
             "landing/crash/timeout rates and archived checkpoint hashes are in the paired summary.", "",
             "## Frozen return tour", "",
             "| Policy | R0 | R1 | R2 | R3 | Macro | Retention Δ |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for family in FAMILIES:
        frozen = tours(data, family)
        delta = frozen - tours(data, family, "after")
        rows.append(f"| {family} | " + " | ".join(f"{x:.2f}" for x in frozen.mean(0)) +
                    f" | {frozen.mean():.2f} | {delta.mean():+.2f} |")
    rows += [
        "", "Retention Δ is frozen return minus immediate post-acquisition return, using the same episode seeds and "
        "action draws. The gate treats a mean per-seed, per-regime drop of at most 5 points as near-zero forgetting. "
        "Only losses count toward that mean so improvements elsewhere cannot cancel them.", "",
        "| Seed | All recruitment updates | Frozen R0/R1/R2/R3 | Retention Δ R0/R1/R2/R3 | "
        "Consolidate / spacing / death / eviction / unfinished | Live / allocated params |",
        "| ---: | --- | --- | --- | --- | --- |",
    ]
    for seed, row in zip(SEEDS, data["tours"][V2]):
        recruitment = ", ".join(f"R{e['regime']}→B{e['event'][2]} @ {e['update']}" for e in row["recruitment"])
        returns = " / ".join(f"{r['mean']:+.2f}" for r in row["returned"])
        delta = " / ".join(f"{d:+.2f}" for d in row["retention_delta"])
        lifecycle = " / ".join(str(row["lifecycle_counts"][k]) for k in LIFECYCLE)
        c = row["cost"]
        rows.append(f"| {seed} | {recruitment or 'None'} | {returns} | {delta} | {lifecycle} | "
                    f"{c['live_parameters']:,} / {c['total_parameters']:,} |")
    rows += ["", "| Seed | Return regime | Shares B0 / B1 / B2 / B3 / B4 | "
             "Assigned bank by acquisition label | R3 focus ticks noop / left / main / right |",
             "| ---: | ---: | --- | --- | --- |"]
    for seed, row in zip(SEEDS, data["tours"][V2]):
        for regime, returned in enumerate(row["returned"]):
            shares = " / ".join(f"{x:.1%}" for x in returned["bank_share"])
            assigned = row["regime_bank"][regime]
            focus = " / ".join(map(str, returned["focus_ticks"])) if regime == 3 else "—"
            rows.append(f"| {seed} | R{regime} | {shares} | {'—' if assigned is None else f'B{assigned}'} | {focus} |")
    prior_shares = [r[3][3] / sum(r[3]) for r in data["v2_frozen_bank_ticks"]]
    r3_shares = [r["returned"][3]["bank_share"][3] for r in data["tours"][V2]]
    delta_r3 = tours(data, V2).mean(0)[3] - tours(data, PRIOR).mean(0)[3]
    rows += [
        "", f"Frozen R3 gained {delta_r3:+.2f} points over v2. R3 recruitment at update 389 met the timing target in "
        "seeds 1 and 2. Seed 0 recruited B3 on the last R2 update. Seed 1 also recruited B2 on the last R1 update. "
        "These boundary triggers explain the two missing regime detections in the promotion count.", "",
        f"Frozen R3 B3 share by seed was {' / '.join(f'{x:.1%}' for x in r3_shares)}. "
        f"Archived v2 B3 shares were {' / '.join(f'{x:.1%}' for x in prior_shares)}. B3 identifies the third "
        "allocated slot. Its recruitment phase is recorded above because it can acquire the wrong regime. The highest "
        "B3 share remained below the 75% lower target.", "",
        "The 343-parameter predictors use airborne transitions and the previous commanded action. V2 training already "
        "tracked action-wise residual statistics. V2.5 calibrates the mean and p99 error independently for each action, "
        "maintains causal evidence windows, and scores the worst available action for novelty. Frozen routing weights the "
        "nominal model’s worst available action at 65% and each candidate’s worst available action at 35%. It uses Bank 0 "
        "until sufficient history exists. Action-wise focus and calibration are in the paired summary.", "",
        "The simulator driver uses regime IDs for physics, reset seeds and audit labels. The detector and router accept "
        "only observations, reset flags and the policy’s commanded actions. A fixed initial clock defines nominal "
        "calibration. Specialists copy the two highest-usage nominal columns, receive all routed voting mass when "
        "selected, and train with 22/40 RigL. Copying two columns preserves their weights and masks exactly. A "
        "six-column nominal mixture can produce different logits at the handover. MemoryCurve v2 controls specialist "
        "lifetimes. The tour checks consolidated column weights, masks, and predictor weights bitwise on every update. "
        "Live counts include admitted and reserved-in-use column weights plus resident predictors. Allocated counts "
        "include all 14 policy slots plus resident predictors, including inactive weights. The four optional predictor "
        "slots allocate only when recruited. Calibration arrays are stored separately from learned parameters.", "",
        "## Sparse ablation and numerical checks", "",
        "| Seed | v2.5 Lunar | FixedDense | Δ | v2.5 effective MACs/tick | FixedDense effective MACs/tick |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    net = scores(data, "lunar", "nominal", V2)
    dense = scores(data, "lunar", "nominal", FIXED)
    for s, a, b, mac, dense_mac in zip(SEEDS, net, dense, result["policy_macs"], result["dense_macs"]):
        rows.append(f"| {s} | {a:.2f} | {b:.2f} | {a-b:+.2f} | {mac:,.1f} | {dense_mac:,.1f} |")
    verification = data["verification"]
    rows += [
        "", "Effective MACs count live recurrent edges and supported columns per actual held-out Lunar policy tick, "
        "plus the shared stem, anchor, router and the two weighted reductions. The packed PyTorch reference still "
        "executes dense masked kernels. CPU timings cover that reference and a NumPy path that explicitly gathers live "
        "edges. Neither gate assumes a wall-clock speedup from the MAC count.", "",
        "| Policy | Resident params | Maximum FP32 CPU stream/sequence difference | "
        "Batch-one CPU packed p50/p99 µs range | Batch-one CPU sparse p50/p99 µs range |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for family, cases in verification["cost_cases"].items():
        diff = max(max(c["sequence_stream"]) for c in cases)
        timings = []
        for kernel in ("torch_packed", "numpy_sparse"):
            times = [r["cpu_us"][kernel] for r in cases]
            timings.append(" / ".join(f"{min(x[p] for x in times):.1f}–{max(x[p] for x in times):.1f}"
                                      for p in ("p50", "p99")))
        rows.append(f"| {family} | {cases[0]['cost']['parameters']:,} "
                    f"| {diff:.2e} | {timings[0]} | {timings[1]} |")
    rows += [
        "", "Mitosis at zero admission and RigL insertion at zero weight produced exact 0.0 actor, critic and "
        "recurrent-state jumps on CPU and CUDA. Removing a trained weak edge can change output. CPU/CUDA stream parity, "
        "packed/sparse parity, gradient agreement and timing sample counts are recorded in verification. "
        "The sensor audit found zero bit changes on clean held-out nominal Lunar flights and the independent random-action "
        "probe.", "", "## AGENTS.md and RK3588 real-board validation pending", "",
        "This is offline PyTorch/Gymnasium/POPGym research on WSL2. The onboard deliverable must be compiled C++20. "
        "RK3588 end-to-end control latency, tail behavior, determinism, power, temperature, fault recovery and vehicle "
        "acceptance remain pending. Control-cycle and end-to-end budgets are TBD. Host latency is a reproducible "
        "comparison on the recorded WSL2 machine.", "",
        "Run from the research root with the archived benchmark virtual environment and guard calibration in .cache.","", "```bash",
        "src=runs/thousand_brains_v2_5",
        "bash \"$src/pilot.sh\"",
        "bash \"$src/formal.sh\"",
        "for phase in evaluate verify replay report; do bash \"$src/run.sh\" \"$phase\"; done",
        "```", "",
    ]
    (HERE / "README.md").write_text("\n".join(rows), encoding="utf-8")


def main():
    from v25_scorecard import scorecard
    data = collect()
    result = data["outcome"] = gates(data)
    readme(data, result)
    scorecard(data, result)
    public.write_json(HERE / "benchmark_summary.json", data)
    print(result, flush=True)


if __name__ == "__main__":
    main()
