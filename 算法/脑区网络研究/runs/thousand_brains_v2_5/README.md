# TBNet-v2.5 sensorimotor benchmark

**NO-GO for introducing the 3D learnable-curvature manifold `M_κ³`.**

| Gate | Target | Measured | Result |
| --- | --- | --- | --- |
| 1. Unified backbone | Repeat ≥0.88, Cart ≥0.88, Lunar ≥155 with one configuration | Repeat 0.962, Cart 0.907, Lunar 101.80 | MISS |
| 2. Continual tour | 0/3/3/3 detection, macro >81.28 and above Transformer, near-zero forgetting | 0/3/2/2, macro 20.65, retention +3.85, mean drop 4.90 | MISS |
| 3. Efficiency | Within 5 Lunar points of FixedDense or better, ≥20% fewer effective MACs | -24.91 points, 23.2% fewer MACs | MISS |
| 4. BypassGuard | Exactly 0.0000 clean RMSE on nominal and random probes, guarded faults ≥155 | 0.0000 / 0.0000 RMSE, faults 92.14 | MISS |

[Scorecard](thousand_brains_v2_5_results.png) · [Split-screen GIF](tbnet_v2_5_splitscreen.gif) · [Standalone replay](thousand_brains_v2_5_replay.html) · [Paired episode results](benchmark_summary.json) · [Numerical verification](verification.json)

## Protocol and Seed 0 pilot

The same recurrent RMS floor (0.10), fan-in (22/40), PPO settings and backbone configuration apply to continuous Box and one-hot Discrete observations. Observation and action interfaces retain their task dimensions and v2 action-count-dependent vote width. The sparse model starts with two columns and may grow to six. FixedDense starts with all six and 40/40 recurrence. Both allocate the same parameter count for each given task.

PPO used the archived environment, minibatch, action and fault seeds. Each formal cell contains 32 held-out episodes for each training seed 0, 1 and 2. Budgets were 1,572,864 transitions for Concentration, 393,216 each for RepeatPrevious and CartPole, 786,432 for Lunar and 262,144 per tour regime. The training split and extra Concentration phase match the archive. Archived comparator scores are reused at the episode level.

The pilot used the same training budgets and 32 episodes starting at 95,000,000. Formal evaluation starts at 90,000,000, 90,010,000 and 90,020,000. The same pilot checkpoints were carried into formal evaluation with no config change after the pilot.

| Pilot | Mean | Target | Outcome | Effective MACs/tick |
| --- | ---: | ---: | --- | ---: |
| Lunar v2.5 | 119.9274 | 165.00 | MISS | 42,938.0 |
| RepeatPrevious v2.5 | 0.9688 | 0.88 | PASS | — |
| Lunar FixedDense | 49.1717 | — | Comparator | 55,895.5 |

## Paired results

| Metric | FreeTopo v1.1 | TBNet v1 | TBNet-Clean | TBNet-v2 | TBNet-v2.5 | MambaSSM | CausalTransformer | GRU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Concentration | -0.139 | -0.159 | -0.166 | -0.130 | -0.154 | -0.108 | -0.146 | -0.115 |
| RepeatPrevious | -0.257 | -0.084 | 0.839 | 0.944 | 0.962 | 0.981 | -0.445 | 0.157 |
| CartPole nominal | 0.803 | 0.784 | 0.751 | 0.926 | 0.907 | 0.810 | 0.487 | 0.883 |
| CartPole raw faults | 0.641 | 0.450 | 0.341 | 0.344 | 0.311 | 0.285 | 0.213 | 0.320 |
| CartPole guarded faults | — | — | 0.713 | 0.840 | 0.840 | 0.735 | 0.422 | — |
| Lunar nominal | 80.49 | 75.51 | 119.01 | 108.69 | 101.80 | 161.66 | 223.33 | 153.71 |
| Lunar raw faults | 67.61 | -68.13 | -4.22 | -35.42 | -34.06 | -19.50 | -19.58 | 9.77 |
| Lunar guarded faults | — | — | 140.32 | 108.25 | 92.14 | 132.86 | 220.32 | — |

LunarLander uses raw episodic return. POPGym uses the archived return scale. Blank comparisons had no archived score under that guard. Seed-wise scores, raw episode returns, landing/crash/timeout rates and archived checkpoint hashes are in the paired summary.

## Frozen return tour

| Policy | R0 | R1 | R2 | R3 | Macro | Retention Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FreeTopo v1.1 | 97.60 | -26.98 | 14.87 | -80.72 | 1.19 | -4.11 |
| TBNet v1 | 94.80 | -5.96 | 90.72 | -117.40 | 15.54 | +4.33 |
| TBNet-Clean | 130.85 | 11.06 | 118.13 | -60.98 | 49.77 | -4.53 |
| TBNet-v2 | 181.20 | 37.70 | 142.98 | -115.30 | 61.65 | -0.79 |
| TBNet-v2.5 | 128.18 | -4.79 | 39.97 | -80.75 | 20.65 | +3.85 |
| MambaSSM | 104.53 | 54.25 | 87.06 | -8.66 | 59.30 | -24.47 |
| CausalTransformer | 175.83 | 35.54 | 132.88 | -19.12 | 81.28 | -34.58 |
| GRU | 18.67 | -14.28 | 10.37 | -38.07 | -5.83 | -89.42 |

Retention Δ is frozen return minus immediate post-acquisition return, using the same episode seeds and action draws. The gate treats a mean per-seed, per-regime drop of at most 5 points as near-zero forgetting. Only losses count toward that mean so improvements elsewhere cannot cancel them.

| Seed | All recruitment updates | Frozen R0/R1/R2/R3 | Retention Δ R0/R1/R2/R3 | Consolidate / spacing / death / eviction / unfinished | Live / allocated params |
| ---: | --- | --- | --- | --- | --- |
| 0 | R1→B1 @ 133, R2→B2 @ 261, R2→B3 @ 384 | +37.28 / -98.36 / -117.01 / -121.09 | -32.12 / +67.99 / +1.54 / +0.00 | 4 / 0 / 0 / 0 / 0 | 110,545 / 128,053 |
| 1 | R1→B1 @ 133, R1→B2 @ 256, R3→B3 @ 389 | +202.70 / +45.64 / +169.06 / -82.68 | +0.33 / -16.42 / +35.20 / +0.00 | 4 / 0 / 0 / 0 / 0 | 110,545 / 128,053 |
| 2 | R1→B1 @ 133, R2→B2 @ 261, R3→B3 @ 389 | +144.57 / +38.36 / +67.84 / -38.48 | -8.10 / -2.16 / -0.01 / +0.00 | 4 / 0 / 0 / 0 / 0 | 110,545 / 128,053 |

| Seed | Return regime | Shares B0 / B1 / B2 / B3 / B4 | Assigned bank by acquisition label | R3 focus ticks noop / left / main / right |
| ---: | ---: | --- | --- | --- |
| 0 | R0 | 53.8% / 28.2% / 0.3% / 17.7% / 0.0% | B0 | — |
| 0 | R1 | 3.2% / 73.7% / 0.0% / 23.1% / 0.0% | B1 | — |
| 0 | R2 | 1.8% / 0.0% / 74.6% / 23.5% / 0.0% | B2 | — |
| 0 | R3 | 15.6% / 10.8% / 0.0% / 73.6% / 0.0% | — | 408 / 4120 / 717 / 329 |
| 1 | R0 | 73.3% / 7.0% / 0.0% / 19.6% / 0.0% | B0 | — |
| 1 | R1 | 16.4% / 25.0% / 0.0% / 58.6% / 0.0% | B1 | — |
| 1 | R2 | 31.4% / 9.5% / 48.5% / 10.5% / 0.0% | — | — |
| 1 | R3 | 17.7% / 26.8% / 0.0% / 55.5% / 0.0% | B3 | 800 / 1399 / 1895 / 1104 |
| 2 | R0 | 35.6% / 59.8% / 0.0% / 4.6% / 0.0% | B0 | — |
| 2 | R1 | 7.9% / 87.8% / 0.0% / 4.3% / 0.0% | B1 | — |
| 2 | R2 | 9.9% / 5.1% / 84.8% / 0.1% / 0.0% | B2 | — |
| 2 | R3 | 7.7% / 31.0% / 0.0% / 61.3% / 0.0% | B3 | 143 / 474 / 1157 / 2982 |

Frozen R3 gained +34.55 points over v2. R3 recruitment at update 389 met the timing target in seeds 1 and 2. Seed 0 recruited B3 on the last R2 update. Seed 1 also recruited B2 on the last R1 update. These boundary triggers explain the two missing regime detections in the promotion count.

Frozen R3 B3 share by seed was 73.6% / 55.5% / 61.3%. Archived v2 B3 shares were 46.8% / 0.0% / 44.2%. B3 identifies the third allocated slot. Its recruitment phase is recorded above because it can acquire the wrong regime. The highest B3 share remained below the 75% lower target.

The 343-parameter predictors use airborne transitions and the previous commanded action. V2 training already tracked action-wise residual statistics. V2.5 calibrates the mean and p99 error independently for each action, maintains causal evidence windows, and scores the worst available action for novelty. Frozen routing weights the nominal model’s worst available action at 65% and each candidate’s worst available action at 35%. It uses Bank 0 until sufficient history exists. Action-wise focus and calibration are in the paired summary.

The simulator driver uses regime IDs for physics, reset seeds and audit labels. The detector and router accept only observations, reset flags and the policy’s commanded actions. A fixed initial clock defines nominal calibration. Specialists copy the two highest-usage nominal columns, receive all routed voting mass when selected, and train with 22/40 RigL. Copying two columns preserves their weights and masks exactly. A six-column nominal mixture can produce different logits at the handover. MemoryCurve v2 controls specialist lifetimes. The tour checks consolidated column weights, masks, and predictor weights bitwise on every update. Live counts include admitted and reserved-in-use column weights plus resident predictors. Allocated counts include all 14 policy slots plus resident predictors, including inactive weights. The four optional predictor slots allocate only when recruited. Calibration arrays are stored separately from learned parameters.

## Sparse ablation and numerical checks

| Seed | v2.5 Lunar | FixedDense | Δ | v2.5 effective MACs/tick | FixedDense effective MACs/tick |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 122.01 | 80.12 | +41.89 | 42,938.0 | 55,898.0 |
| 1 | 98.80 | 115.51 | -16.71 | 42,938.0 | 55,898.0 |
| 2 | 84.60 | 184.52 | -99.92 | 42,938.0 | 55,898.0 |

Effective MACs count live recurrent edges and supported columns per actual held-out Lunar policy tick, plus the shared stem, anchor, router and the two weighted reductions. The packed PyTorch reference still executes dense masked kernels. CPU timings cover that reference and a NumPy path that explicitly gathers live edges. Neither gate assumes a wall-clock speedup from the MAC count.

| Policy | Resident params | Maximum FP32 CPU stream/sequence difference | Batch-one CPU packed p50/p99 µs range | Batch-one CPU sparse p50/p99 µs range |
| --- | ---: | ---: | --- | --- |
| TBNet-v2.5 | 56,649 | 9.54e-07 | 277.3–289.5 / 936.6–1093.7 | 348.9–353.6 / 1129.7–1439.2 |
| TBNet-v2.5-FixedDense | 56,649 | 2.38e-06 | 281.7–290.5 / 1206.2–1349.7 | 304.1–307.9 / 1004.1–1358.2 |

Mitosis at zero admission and RigL insertion at zero weight produced exact 0.0 actor, critic and recurrent-state jumps on CPU and CUDA. Removing a trained weak edge can change output. CPU/CUDA stream parity, packed/sparse parity, gradient agreement and timing sample counts are recorded in verification. The sensor audit found zero bit changes on clean held-out nominal Lunar flights and the independent random-action probe.

## AGENTS.md and RK3588 real-board validation pending

This is offline PyTorch/Gymnasium/POPGym research on WSL2. The onboard deliverable must be compiled C++20. RK3588 end-to-end control latency, tail behavior, determinism, power, temperature, fault recovery and vehicle acceptance remain pending. Control-cycle and end-to-end budgets are TBD. Host latency is a reproducible comparison on the recorded WSL2 machine.

Run from the research root with the archived benchmark virtual environment and guard calibration in .cache.

```bash
src=runs/thousand_brains_v2_5
bash "$src/pilot.sh"
bash "$src/formal.sh"
for phase in evaluate verify replay report; do bash "$src/run.sh" "$phase"; done
```
