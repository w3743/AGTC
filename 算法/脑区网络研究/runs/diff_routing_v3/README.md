# diff_routing_v3 | Bounded drive and normalized fast readout

**Retain the current `brain/main` architecture. RouteAB v3 missed promotion gates.**

![Paired training, OOD quality, lifetime returns and ARM64 latency](diff_routing_v3_results.png)

| Model | Nominal recall / RMSE | Strict OOD recall / RMSE | Original return RMSE | Independent return RMSE |
| --- | --- | --- | --- | --- |
| Main_TopK_STE | 100.00% / 0.02009 | 88.22% / 0.04872 | 0.07941 | 0.07423 |
| RouteAB_v3_Bounded | 100.00% / 0.02098 | 88.53% / 0.04253 | 0.20380 | 0.18588 |

| Promotion gate | Result |
| --- | --- |
| Paired data and MAC spread ≤5% | Pass |
| Exact Entmax, ≥98% native ≤2, reach ≥12/15 | Pass |
| Nominal recall and RMSE | Miss |
| Strict OOD recall and RMSE | Pass |
| Both tours grew to 32 and froze 5/5 covered groups | Pass |
| Early-return RMSE in both suites | Miss |
| R4 early-return RMSE in all three named streams | Miss |
| ARM64 p50 and p99 on both APIs | Pass |
| FP32 parity <1e-5 on every case | Pass |
| 4,096-draw Holm audit and both 3/3 dissociations | Pass |

Quality values average seeds 0–2 and equally weight each applicable fault or regime. The paired gates apply the tighter of the exact Main value and the requested numeric threshold. The R4 gate requires the full early window in each named stream to match or beat its paired Main result.

## Recurrence and Diag-RLS feature bound

The router scores all 15 initial fast columns with independent FP64 affine rows and exact Entmax-1.5. Training differentiates through the full projection. The native route records unclipped support and trims supports above two to the highest probabilities, with stable column-ID tie breaking.

PredCode supplies the only input to the affine drive and sigmoid gate. Each drive coordinate uses `u / (1 + 2|u|)` before adding recurrent edges from the previous state. With gain in [0, 1], a drive bound of 0.5 and absolute recurrent row sum ≤0.8, each update is a convex combination of the previous state and a value of magnitude at most `0.5 + 0.8 × 2.5 = 2.5`. Zero initialization gives an invariant state box of radius 2.5 in real arithmetic for arbitrary input amplitude. The native loader permits a 1e−6 row-sum tolerance and rejects invalid rates. The C++20 delta form `h += g × (drive + W h − h)` computes the same blend with one fewer state product. The bounded recurrence uses sigmoid and softsign with zero `expm1` calls.

For the mixed fast vector `v`, the readout uses `v / sqrt(1 + mean(v²) / 0.20²)` plus the slow state. The fast part has RMS below 0.20. With 56 channels this bounds each coordinate of the shared head and Diag-RLS residual feature by approximately `2.5 + 0.20 × sqrt(56) = 4.00` before appending the unit intercept. The RMS envelope smoothly compresses large fast responses and preserves their direction.

The maximum measured paired MAC spread was **4.35%**. Minimum training and evaluation native ≤2 fractions were **99.311%** and **99.200%**. The weakest evaluated seed/cohort reached **15/15** initial fast columns. The projection gradcheck, support boundary and delayed-output gradcheck passed.

## Nominal and strict OOD by seed

| Model | Seed | Nominal recall | Nominal RMSE | OOD recall | OOD RMSE | Original return | Independent return | Bit-exact groups |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 0 | 100.00% | 0.019590 | 89.44% | 0.046153 | 0.098410 | 0.099315 | 5 / 5 |
| Main_TopK_STE | 1 | 100.00% | 0.020694 | 84.62% | 0.046935 | 0.065324 | 0.057858 | 5 / 5 |
| Main_TopK_STE | 2 | 100.00% | 0.019999 | 90.61% | 0.053087 | 0.074510 | 0.065503 | 5 / 5 |
| RouteAB_v3_Bounded | 0 | 100.00% | 0.020520 | 87.56% | 0.039233 | 0.184974 | 0.178424 | 5 / 5 |
| RouteAB_v3_Bounded | 1 | 100.00% | 0.021383 | 87.88% | 0.040841 | 0.222388 | 0.192328 | 5 / 5 |
| RouteAB_v3_Bounded | 2 | 100.00% | 0.021048 | 90.14% | 0.047515 | 0.204031 | 0.186877 | 5 / 5 |

The v2 nominal mean penalty was spread unevenly across seeds. The historical paired nominal deltas were +0.000715, -0.000423, -0.000188. The bounded v3 deltas are +0.000930, +0.000689, +0.001049. The three paired fits and the joint architectural change leave the separate contribution of drive bounding and readout normalization undetermined.

Nominal RMSE differences against Main on the same holdout before and after 4,100 nominal feedback ticks.

| RouteAB version | Readout | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Mean Δ |
| --- | --- | --- | --- | --- | --- |
| v2 | Before feedback | -0.000227 | -0.001463 | -0.000567 | -0.000752 |
| v2 | After feedback | +0.000715 | -0.000423 | -0.000188 | +0.000035 |
| v3 | Before feedback | +0.001632 | +0.000577 | +0.002257 | +0.001489 |
| v3 | After feedback | +0.000930 | +0.000689 | +0.001049 | +0.000890 |

| Model | Late loss roughness | Last-64 training RMSE |
| --- | --- | --- |
| Main_TopK_STE | 0.000374 | 0.017738 |
| RouteAB_v3_Bounded | 0.001252 | 0.018531 |

## Regime 4 transitions

| Stream | Model | Wrong ticks | Early RMSE | Wrong-group RMSE | Correct-group RMSE | Peak wrong-group |state| | Peak wrong-group feature RMS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Main_TopK_STE | 39 | 0.07492 | 0.21737 | 0.06559 | 0.996 | 0.740 |
| 1 | RouteAB v2 (historical) | 39 | 0.43439 | — | — | — | — |
| 1 | RouteAB_v3_Bounded | 39 | 0.32553 | 0.84791 | 0.29438 | 0.832 | 0.394 |
| 11 | Main_TopK_STE | 39 | 0.07267 | 0.26971 | 0.05800 | 0.967 | 0.681 |
| 11 | RouteAB v2 (historical) | 39 | 0.30322 | — | — | — | — |
| 11 | RouteAB_v3_Bounded | 39 | 0.25811 | 0.91224 | 0.21184 | 0.617 | 0.339 |
| 2 | Main_TopK_STE | 51 | 0.09681 | 0.25301 | 0.08464 | 0.961 | 0.744 |
| 2 | RouteAB v2 (historical) | 51 | 0.22957 | — | — | — | — |
| 2 | RouteAB_v3_Bounded | 51 | 0.28457 | 0.71179 | 0.25255 | 0.732 | 0.357 |

Early means the first 20% of the return visit. Group splits use the group acquired for that regime. The historical RouteAB v2 rows come from the recorded v2 run. The current evaluation uses two arms.

## ARM64 latency and parity

| Model | API | 16 | 20 | 24 | 28 | 32 | Across capacities |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | step | 4.15 / 9.15 | 4.10 / 9.10 | 4.10 / 8.95 | 4.20 / 8.80 | 4.15 / 8.70 | 4.10 / 8.90 |
| Main_TopK_STE | step_and_learn | 4.20 / 10.40 | 4.20 / 10.50 | 4.20 / 10.20 | 4.20 / 9.60 | 4.20 / 10.35 | 4.20 / 10.30 |
| RouteAB_v3_Bounded | step | 3.80 / 7.85 | 3.80 / 7.85 | 3.80 / 9.25 | 3.80 / 8.30 | 3.80 / 8.60 | 3.80 / 8.20 |
| RouteAB_v3_Bounded | step_and_learn | 3.90 / 8.90 | 3.90 / 8.00 | 3.85 / 8.25 | 3.80 / 9.35 | 3.85 / 9.75 | 3.80 / 8.85 |

Values are p50 / p99 in µs. WSL2 N1X CPU 5 used GCC 15.2.0 and `-std=c++20 -O3 -march=native -ffp-contract=off -DDIFF_ROUTING_V3`. Each of two shuffled sweeps uses 49,152 measured calls per seed, capacity and API after three 4,096-call warmups. World generation and activity audits run outside the timed interval. Aggregate latency is the median of cell quantiles across capacities, seeds and sweeps. The target latency is both the absolute cap and the paired Main median. The local timing artifacts retain raw observations and environment snapshots.

The bounded arm passed 15/15 seed × capacity FP32 trace cases on both APIs. Maximum errors were 7.15e-07 for `step()` and 5.72e-06 for `step_and_learn()`. The largest |state| across the three finite extreme-input probes was 0.9122. Inactive-column state and frozen-group parameter checks compare bytes.

## Topology and interventions

| Model | Holm p ≤0.05 | Nominal dissociation | Glare dissociation |
| --- | --- | --- | --- |
| Main_TopK_STE | 6/6 | 3/3 | 3/3 |
| RouteAB_v3_Bounded | 5/6 | 3/3 | 3/3 |

Each test uses 4,096 source-label permutations. The Holm family contains 12 tests from the two arms. The statistic includes DevGrow's projection prior. A directional dissociation requires fast removal to harm tracking more and slow removal to harm recall more, with positive focal effects. The audit also records 12 degree-preserving rewire draws per seed and condition.

## Reproduction and scope

The N1X run uses the v2 World, the same 3,072 nominal episodes and 640 AdamW updates per seed, 10% Stage-0 dropout and zero OOD curriculum. All three nominal dataset SHA-256 and batch-order SHA-256 pairs match v2 exactly. The v2 Main weights and learning curves are verified by hash and reused. All 30 repeated Main native quality and lifetime records reproduce the original fields exactly. Calibration and lifetime acquisition use the same coverage-aware learner and feedback schedule.

Main paired baseline provenance is `9721646a058f1392b20964edf3542598d722df55`. Experiment code is at `9ac9f0def152fa5c7ef225260af525206d9d46f8`. Training started with the v3 changes in the working tree. The training, parity and timing JSONs record source and binary SHA-256 fingerprints. Python/PyTorch/CUDA trains offline. C++20 implements inference and online learning. All latency measurements are **offline N1X WSL2 ARM64 research benchmarks**. **RK3588 real-board validation is pending.** Vehicle workload budgets, sustained load, power, thermal behavior and hard latency bounds are pending.

[Gates](promotion_gate.json) · [Training](training_summary.json) · [Native cohorts](native_summary.json) · [Paired metrics](paired_summary.json) · [R4 audit](transition_audit.json) · [Parity](trained_parity.json) · [Topology](topology_audit.json) · [Timing](arm64_timing_summary.json)

    PY=/opt/agtc-brain-cuda/bin/python
    $PY diff_routing_v3_tests.py
    $PY diff_routing_v3_train.py --resume
    $PY diff_routing_v3_tests.py --trained --skip-build
    $PY diff_routing_v3_evaluate.py --core 5
    $PY diff_routing_v3_report.py

Reproduction uses the local v2 Main checkpoints, exports, learning curves and topology arrays. They can be regenerated with the v2 reproduction commands and verified against the committed v2 training summary.
