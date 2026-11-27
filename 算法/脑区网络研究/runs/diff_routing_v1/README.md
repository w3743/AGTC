# diff_routing_v1 | Exact Entmax and selective column ZOH

**Retain EdgeSelfGen-Scale on brain/main.** Each candidate missed at least one joint promotion criterion.

![Training, strict OOD, return recall and ARM64 latency](diff_routing_v1_results.png)

## Promotion decision vs brain/main

Values are mean ± sample SD across seeds 0–2. Recall is in percent. RMSE is in simulation units. Strict OOD averages glare, mud and visual freeze equally. The return aggregate weights the five regimes equally. The latency column gives the worst p99 across capacities, seeds and sweeps.

| Model | Nominal recall / RMSE | OOD recall / RMSE | Early return recall / RMSE | Covered bit-exact groups by seed | Worst p99 step / learn (µs) | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 100.00 ± 0.00 / 0.0201 ± 0.0006 | 88.22 ± 3.18 / 0.0487 ± 0.0038 | 94.84 ± 1.91 / 0.0794 ± 0.0171 | 5/5/5 | 11.50 / 11.80 | Retain reference |
| RouteA_Entmax_Sparse | 100.00 ± 0.00 / 0.0171 ± 0.0001 | 89.16 ± 2.53 / 0.0502 ± 0.0034 | 94.84 ± 1.91 / 0.0790 ± 0.0009 | 5/5/5 | 11.60 / 12.10 | Do not promote |
| RouteB_IntraSSM_TopK | 100.00 ± 0.00 / 0.0203 ± 0.0015 | 87.99 ± 4.14 / 0.0640 ± 0.0057 | 94.84 ± 1.91 / 0.1000 ± 0.0121 | 5/5/5 | 14.00 / 14.30 | Do not promote |
| RouteAB_Entmax_IntraSSM | 100.00 ± 0.00 / 0.0170 ± 0.0007 | 88.69 ± 3.33 / 0.0681 ± 0.0052 | 94.84 ± 1.91 / 0.0735 ± 0.0034 | 5/5/5 | 14.00 / 14.20 | Do not promote |
| Baseline_Dense_MambaSSM | 85.24 ± 1.46 / 0.0439 ± 0.0130 | 12.73 ± 4.02 / 0.1872 ± 0.0116 | 14.75 ± 6.19 / 0.4922 ± 0.1869 | 0/0/0 | 12.20 / 12.50 | Dense control |

Promotion requires comparable or better quality and training stability, all five groups covered and bit-exact, and both worst observed p99 values within the reference and the 12 µs ceiling. Three seeds provide descriptive evidence.

| Candidate | Smoothness | Nominal | Strict OOD | Retention | Latency |
| --- | --- | --- | --- | --- | --- |
| RouteA_Entmax_Sparse | Miss | Pass | Miss | Pass | Miss |
| RouteB_IntraSSM_TopK | Miss | Miss | Miss | Miss | Miss |
| RouteAB_Entmax_IntraSSM | Miss | Pass | Miss | Pass | Miss |

| Candidate | Δ nominal recall / RMSE | Δ OOD recall / RMSE | Δ return recall / RMSE | Δ late loss roughness | Δ worst learn p99 (µs) |
| --- | --- | --- | --- | --- | --- |
| RouteA_Entmax_Sparse | +0.00 pp / -0.0030 | +0.94 pp / +0.0015 | +0.00 pp / -0.0004 | -29.8% | 0.30 |
| RouteB_IntraSSM_TopK | +0.00 pp / +0.0002 | -0.23 pp / +0.0153 | +0.00 pp / +0.0206 | -36.8% | 2.50 |
| RouteAB_Entmax_IntraSSM | +0.00 pp / -0.0031 | +0.47 pp / +0.0194 | +0.00 pp / -0.0059 | -43.6% | 2.40 |

The paired reference shares Scale's world, PredCode, DevGrow and native learner. The historical Scale source uses fixed random routing buffers. This experiment trains the same initialized linear scores with a softmax STE while preserving hard Top-K inference. The historical strict-OOD report gave 88.53% recall and 0.0511 RMSE. Comparative statistics use the paired reference in this run. [Scale report](../edge_scale_v1/README.md)

Entmax uses a learned scalar location and smoothed distance to fast-column keys spaced 2.04 apart. The third unrounded score is at least 2.03 below the maximum and cannot enter positive Entmax-1.5 support at T=1. The solver computes the exact two-support threshold. The third active slot is a dedicated slow column. Fast-state exposure p(2−p) is differentiable, vanishes at p=0 and preserves exact identity dynamics there. Score geometry and route reachability differ from the linear Top-K reference. The bounded location can reach at most four of the 15 fast keys in the initial group. [Entmax-1.5](https://aclanthology.org/P19-1146/)

Selective columns use scalar input-dependent Δ, B gain and C gain, with a learned diagonal A per state channel. The exact ZOH integral simplifies to −expm1(ΔA) times the learned B gate because B carries a factor −A. The modular slow-state write prior is shared. Dense uses raw input, rank-24 and 50 states with a shared learner. Dense comparisons include the effect of PredCode and group isolation. [Selective SSM](https://arxiv.org/abs/2312.00752)

## Training smoothness and no-MI ablation

All principal fits used 640 AdamW steps, batch size 24, and 3,072 paired episodes per seed at 10% dropout and zero OOD curriculum. The seed-0 smoke required nominal recall ≥90% and RMSE ≤0.065, strict-OOD recall ≥65% and RMSE ≤0.085, and p99/max activity ≤3 for both Entmax arms. Its measured nominal mean-MAC spread was 4.82%. The seed-0 ablation sets the .003 MI and .002 EMA load coefficients to zero.

Variance is across pre-clip gradient L2 norms over 640 steps and averaged across seeds. Router parametrization and units differ. Loss roughness is the RMS successive change in task loss from steps 321–640. Thresholds use a trailing 64-step mean of batch recall and batch RMSE. Steps appear in seed order. A dash marks an unreached threshold.

| Model | Late loss roughness | Router grad variance | Backbone grad variance | 95% recall steps | 0.04 RMSE steps | Joint steps |
| --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 0.00037 | 6.673e-06 | 1.849e-01 | 70/71/72 | 77/80/76 | 77/80/76 |
| RouteA_Entmax_Sparse | 0.00026 | 5.692e-04 | 2.072e-01 | 70/71/72 | 70/70/69 | 70/71/72 |
| RouteB_IntraSSM_TopK | 0.00024 | 7.608e-06 | 1.889e-01 | 70/71/72 | 77/79/77 | 77/79/77 |
| RouteAB_Entmax_IntraSSM | 0.00021 | 5.480e-04 | 2.135e-01 | 70/72/72 | 70/70/69 | 70/72/72 |
| Baseline_Dense_MambaSSM | 0.00102 | — | 1.514e+00 | 160/170/168 | 186/242/246 | 186/242/246 |

| Model | Last 64 training batches recall (%) | Last 64 training batches RMSE |
| --- | --- | --- |
| Main_TopK_STE | 100.00 ± 0.00 | 0.01774 ± 0.00077 |
| RouteA_Entmax_Sparse | 100.00 ± 0.00 | 0.01538 ± 0.00053 |
| RouteB_IntraSSM_TopK | 100.00 ± 0.00 | 0.01589 ± 0.00056 |
| RouteAB_Entmax_IntraSSM | 100.00 ± 0.00 | 0.01450 ± 0.00029 |
| Baseline_Dense_MambaSSM | 100.00 ± 0.00 | 0.02215 ± 0.00067 |

| Model | MI + EMA | Late loss roughness | Router grad variance | Backbone grad variance | Nominal recall / RMSE | OOD recall / RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | On | 0.00033 | 5.518e-06 | 1.841e-01 | 100.00% / 0.0196 | 89.44% / 0.0462 |
| Main_TopK_STE | Off | 0.00033 | 5.519e-06 | 1.841e-01 | 100.00% / 0.0195 | 89.44% / 0.0462 |
| RouteA_Entmax_Sparse | On | 0.00023 | 1.345e-04 | 2.187e-01 | 100.00% / 0.0169 | 90.38% / 0.0485 |
| RouteA_Entmax_Sparse | Off | 0.00023 | 1.349e-04 | 2.187e-01 | 100.00% / 0.0169 | 90.38% / 0.0487 |

## Strict OOD and active compute

Calibration uses the same 4,100 nominal feedback ticks before each frozen holdout. Strict OOD draws 35% dropout and 5% ±7 impulses on non-held sensors and includes 120-tick holds. Visual fault measurements keep nonzero glare, mud or frozen-camera observations. The freeze nonvisual cohort requires a write and query within one frozen window.

| Model | Glare recall (%) | Mud recall (%) | Freeze recall (%) | Before calibration nominal recall / RMSE | Before calibration OOD recall / RMSE |
| --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 100.00 ± 0.00 | 67.24 ± 8.75 | 100.00 ± 0.00 | 100.00 ± 0.00 / 0.0182 ± 0.0009 | 85.02 ± 4.08 / 0.0514 ± 0.0048 |
| RouteA_Entmax_Sparse | 100.00 ± 0.00 | 69.81 ± 6.64 | 100.00 ± 0.00 | 100.00 ± 0.00 / 0.0154 ± 0.0005 | 85.57 ± 4.10 / 0.0525 ± 0.0048 |
| RouteB_IntraSSM_TopK | 100.00 ± 0.00 | 66.31 ± 12.02 | 100.00 ± 0.00 | 100.00 ± 0.00 / 0.0163 ± 0.0007 | 84.32 ± 5.33 / 0.0686 ± 0.0067 |
| RouteAB_Entmax_IntraSSM | 100.00 ± 0.00 | 68.41 ± 8.98 | 100.00 ± 0.00 | 100.00 ± 0.00 / 0.0147 ± 0.0003 | 84.40 ± 5.59 / 0.0716 ± 0.0066 |
| Baseline_Dense_MambaSSM | 11.71 ± 3.34 | 11.95 ± 3.93 | 19.27 ± 9.52 | 89.22 ± 4.15 / 0.0339 ± 0.0016 | 13.83 ± 5.11 / 0.1919 ± 0.0117 |

Peak active forward MAC spread is **4.82%** with **4.82% / 4.82% / 4.82%** for nominal mean work by seed. The MAC convention includes the head and initialized readout. The solver's multiply-accumulate arithmetic is in the count where applicable. The timing includes square roots, comparisons, gates, expm1, log1p and all other scalar overhead. The online learner is timed separately.

| Model | Max forward MAC | Nominal mean | OOD mean | Lifetime mean |
| --- | --- | --- | --- | --- |
| Main_TopK_STE | 9812 | 9812.0 | 9812.0 | 9812.0 |
| RouteA_Entmax_Sparse | 9773 | 9773.0 | 9773.0 | 9771.8 |
| RouteB_IntraSSM_TopK | 10244 | 10244.0 | 10244.0 | 10244.0 |
| RouteAB_Entmax_IntraSSM | 10205 | 10205.0 | 10205.0 | 10203.7 |
| Baseline_Dense_MambaSSM | 10032 | 10032.0 | 10032.0 | 10032.0 |

| Model | Cohort | Mean | p95 | p99 | Max | Ticks with 2 / 3 active |
| --- | --- | --- | --- | --- | --- | --- |
| RouteA_Entmax_Sparse | Nominal | 3.00000 | 3 | 3 | 3 | 0 / 49,152 |
| RouteA_Entmax_Sparse | Strict OOD | 3.00000 | 3 | 3 | 3 | 0 / 147,456 |
| RouteA_Entmax_Sparse | Lifetime | 2.99958 | 3 | 3 | 3 | 84 / 200,503 |
| RouteAB_Entmax_IntraSSM | Nominal | 3.00000 | 3 | 3 | 3 | 0 / 49,152 |
| RouteAB_Entmax_IntraSSM | Strict OOD | 3.00000 | 3 | 3 | 3 | 0 / 147,456 |
| RouteAB_Entmax_IntraSSM | Lifetime | 2.99957 | 3 | 3 | 3 | 87 / 200,500 |

Mean-work spread in the original lifetime streams is **4.84% / 4.83% / 4.83%**. Independent lifetime streams 10–12 give **4.85% / 4.83% / 4.82%**. The largest per-fault OOD mean-work spread is **4.82%**.

The initial lifetime pass had 15.66% / 12.70% / 12.69% spreads. Global route coordinates saturated in recruited groups, dropping a fast column for many ticks. The final runtime centers the four causal inputs on each recruited prototype and limits the location swing to 1.08 score units. It preserves the fixed key spacing and exact support proof. The change was made after examining the original lifetime streams. Fresh stream results provide a separate check. All calibrated, uncalibrated and ablation Stage-0 OOD records remained identical with the same frozen checkpoints. [Matching audit](matching_audit.json)

## Five-regime lifetime with bounded consolidation

A group may freeze after 4,100 feedback updates with coverage of all eight classes. The cap is 5,900 updates. A cap freeze with missing coverage is marked exhausted. Sensor-statistic novelty and dwell drive recruitment. C++20 sees sensor frames and acquisition feedback, with zero replay, BPTT or regime ID. The paired return order is shuffled by seed. The first 20% is counted from each transition. The bit check covers each consolidated group's prototype, parameters and learner. Active recurrent state evolves during inference.

| Model | Nominal | R1 | R2 | R3 | R4 |
| --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 91.67 ± 0.00 / 0.0421 ± 0.0141 | 100.00 ± 0.00 / 0.0873 ± 0.0236 | 96.67 ± 5.77 / 0.0730 ± 0.0128 | 88.89 ± 4.81 / 0.1006 ± 0.0253 | 96.97 ± 5.25 / 0.0940 ± 0.0179 |
| RouteA_Entmax_Sparse | 91.67 ± 0.00 / 0.0410 ± 0.0106 | 100.00 ± 0.00 / 0.0682 ± 0.0162 | 96.67 ± 5.77 / 0.0849 ± 0.0104 | 88.89 ± 4.81 / 0.1179 ± 0.0081 | 96.97 ± 5.25 / 0.0828 ± 0.0076 |
| RouteB_IntraSSM_TopK | 91.67 ± 0.00 / 0.0633 ± 0.0355 | 100.00 ± 0.00 / 0.1318 ± 0.0244 | 96.67 ± 5.77 / 0.0853 ± 0.0321 | 88.89 ± 4.81 / 0.0930 ± 0.0151 | 96.97 ± 5.25 / 0.1267 ± 0.0548 |
| RouteAB_Entmax_IntraSSM | 91.67 ± 0.00 / 0.0444 ± 0.0150 | 100.00 ± 0.00 / 0.0771 ± 0.0133 | 96.67 ± 5.77 / 0.0659 ± 0.0122 | 88.89 ± 4.81 / 0.0897 ± 0.0137 | 96.97 ± 5.25 / 0.0904 ± 0.0073 |
| Baseline_Dense_MambaSSM | 13.89 ± 12.73 / 0.6630 ± 0.1698 | 15.29 ± 6.64 / 0.6690 ± 0.4183 | 12.22 ± 10.72 / 0.5262 ± 0.4980 | 11.11 ± 4.81 / 0.3797 ± 0.1112 | 21.21 ± 5.25 / 0.2229 ± 0.0381 |

| Model | Resident trajectories, seeds 0–2 | Freeze credits, seeds 0–2 |
| --- | --- | --- |
| Main_TopK_STE | 16→20→24→28→32 / 16→20→24→28→32 / 16→20→24→28→32 | 4100,4100,4100,4100,5597 / 4100,4100,4100,4100,4100 / 4100,4100,4100,4100,4955 |
| RouteA_Entmax_Sparse | 16→20→24→28→32 / 16→20→24→28→32 / 16→20→24→28→32 | 4100,4100,4100,4100,5597 / 4100,4100,4100,4100,4100 / 4100,4100,4100,4100,4955 |
| RouteB_IntraSSM_TopK | 16→20→24→28→32 / 16→20→24→28→32 / 16→20→24→28→32 | 4100,4100,4100,4100,5597 / 4100,4100,4100,4100,4100 / 4100,4100,4100,4100,4955 |
| RouteAB_Entmax_IntraSSM | 16→20→24→28→32 / 16→20→24→28→32 / 16→20→24→28→32 | 4100,4100,4100,4100,5597 / 4100,4100,4100,4100,4100 / 4100,4100,4100,4100,4955 |
| Baseline_Dense_MambaSSM | 0→0→0→0→0 / 0→0→0→0→0 / 0→0→0→0→0 | — / — / — |

| Model, independent streams 10–12 | Early return recall / RMSE | Covered bit-exact groups by stream |
| --- | --- | --- |
| Main_TopK_STE | 93.59 ± 2.69 / 0.0742 ± 0.0221 | 5/5/5 |
| RouteA_Entmax_Sparse | 93.59 ± 2.69 / 0.0712 ± 0.0056 | 5/5/5 |
| RouteB_IntraSSM_TopK | 93.59 ± 2.69 / 0.0921 ± 0.0196 | 5/5/5 |
| RouteAB_Entmax_IntraSSM | 93.59 ± 2.69 / 0.0668 ± 0.0050 | 5/5/5 |
| Baseline_Dense_MambaSSM | 18.54 ± 3.32 / 0.4289 ± 0.1288 | 0/0/0 |

## ARM64 latency

WSL2 N1X, GCC 15.2.0, pinned CPU 5. Each capacity and API has 49,152 timed ticks per seed per sweep, collected in three groups of 16,384 after 4,096 warmup ticks each. Two shuffled sweeps measure the nominal route at every resident size with world generation outside the timed interval and unfrozen learning during the learn measurement. Dense retains fixed size. Cells show the median of six p50/p95/p99 values and the observed maximum in µs.

| Model | API | 16 columns | 20 columns | 24 columns | 28 columns | 32 columns |
| --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | step | 4.10 / 5.35 / 9.45 / 12355.70 | 4.10 / 5.35 / 9.80 / 1055.40 | 4.10 / 4.55 / 10.80 / 8302.50 | 4.15 / 4.50 / 9.60 / 5701.60 | 4.20 / 5.70 / 9.20 / 656.10 |
| Main_TopK_STE | step_and_learn | 4.20 / 5.80 / 9.45 / 7687.50 | 4.20 / 5.95 / 11.35 / 747.20 | 4.20 / 6.50 / 11.55 / 1100.00 | 4.20 / 4.65 / 10.00 / 1795.80 | 4.20 / 5.85 / 10.75 / 1536.50 |
| RouteA_Entmax_Sparse | step | 4.10 / 4.65 / 10.55 / 1820.20 | 4.15 / 5.75 / 10.30 / 730.60 | 4.10 / 4.30 / 10.55 / 7808.20 | 4.10 / 5.10 / 10.50 / 611.10 | 4.10 / 4.35 / 9.20 / 2547.00 |
| RouteA_Entmax_Sparse | step_and_learn | 4.20 / 4.90 / 9.65 / 642.50 | 4.20 / 5.80 / 10.15 / 894.50 | 4.15 / 5.35 / 9.40 / 1538.60 | 4.20 / 5.80 / 11.50 / 837.60 | 4.15 / 4.80 / 11.60 / 1044.20 |
| RouteB_IntraSSM_TopK | step | 4.70 / 6.65 / 13.90 / 880.00 | 4.70 / 6.05 / 13.85 / 2371.20 | 4.70 / 4.90 / 10.60 / 2894.70 | 4.65 / 5.10 / 12.20 / 810.00 | 4.70 / 7.00 / 12.30 / 3000.80 |
| RouteB_IntraSSM_TopK | step_and_learn | 4.70 / 6.35 / 12.70 / 1222.70 | 4.70 / 5.35 / 13.75 / 4552.70 | 4.70 / 5.60 / 11.40 / 1959.70 | 4.70 / 7.15 / 14.15 / 696.90 | 4.80 / 6.10 / 11.75 / 3866.40 |
| RouteAB_Entmax_IntraSSM | step | 4.70 / 5.15 / 10.20 / 2688.30 | 4.60 / 5.05 / 13.15 / 1014.90 | 4.70 / 5.80 / 13.80 / 5710.70 | 4.70 / 6.90 / 12.65 / 1318.20 | 4.65 / 5.35 / 10.15 / 1441.80 |
| RouteAB_Entmax_IntraSSM | step_and_learn | 4.70 / 6.05 / 10.50 / 811.90 | 4.70 / 4.85 / 12.00 / 5278.20 | 4.70 / 5.80 / 10.15 / 1293.20 | 4.70 / 4.95 / 12.95 / 1125.60 | 4.70 / 7.05 / 10.75 / 606.80 |
| Baseline_Dense_MambaSSM | step | 4.60 / 5.75 / 11.65 / 5714.40 | 4.60 / 5.55 / 10.35 / 2440.20 | 4.60 / 6.00 / 11.45 / 6812.30 | 4.60 / 4.85 / 9.70 / 1511.10 | 4.60 / 4.95 / 10.00 / 861.10 |
| Baseline_Dense_MambaSSM | step_and_learn | 4.70 / 5.60 / 11.95 / 639.10 | 4.70 / 6.20 / 12.35 / 5927.30 | 4.60 / 5.80 / 12.05 / 1230.10 | 4.60 / 4.90 / 10.55 / 1190.20 | 4.65 / 4.90 / 11.55 / 1282.60 |

| Model | Resident bytes at 16 / 32 labels | Learn p50 variation vs 16 | Learn p99 variation vs 16 | Learn p99 ≤12 µs |
| --- | --- | --- | --- | --- |
| Main_TopK_STE | 201,552 / 387,344 | 0.0% | 22.2% | 30/30 |
| RouteA_Entmax_Sparse | 201,552 / 387,344 | 1.2% | 20.2% | 29/30 |
| RouteB_IntraSSM_TopK | 214,544 / 413,328 | 2.1% | 11.4% | 13/30 |
| RouteAB_Entmax_IntraSSM | 214,544 / 413,328 | 0.0% | 23.3% | 20/30 |
| Baseline_Dense_MambaSSM | 52,288 / 52,288 | 2.1% | 11.7% | 17/30 |

The fixed five-group bound, at most 15 scored candidates and three active columns keep steady-state work constant over the tested pool range. Resident memory grows with allocation. Timing tails include scheduling and virtualization effects. WSL2 sensor availability is recorded in the timing summary.

## Topology and directional interventions

The conditional source-label permutation preserves graph structure under relabeling, source-degree distribution, target degree and weights. Holm correction covers 24 tests using 4,096 draws each. Development itself uses projection amplitudes, so this alignment incorporates the growth prior. Causal rewires preserve degrees and target-stub weights. Twelve draws per model, seed and condition apply after identical nominal calibration. A directional lesion pass requires fast removal to harm tracking more and slow removal to harm recall more, with both focal losses positive.

| Model | Holm p≤.05 | Nominal dissociation | Glare dissociation | Nominal rewire ΔRMSE | Glare rewire ΔRMSE |
| --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 6/6 | 3/3 | 3/3 | +0.01693 | +0.00145 |
| RouteA_Entmax_Sparse | 6/6 | 3/3 | 3/3 | +0.01971 | +0.00250 |
| RouteB_IntraSSM_TopK | 6/6 | 3/3 | 3/3 | +0.01134 | +0.00205 |
| RouteAB_Entmax_IntraSSM | 6/6 | 3/3 | 3/3 | +0.01424 | +0.00272 |

## Verification and reproduction

- Baseline commit `9721646a058f1392b20964edf3542598d722df55`. Stage-0 train and original pretraining gate commit `00ac356f161b81f24df40dd47544e52ab95d2b15`. Final native gate, runtime and evaluation commit `9f393c08c5f241cc621ecdd7e403f9a3bcb6b8a9`. The report commit is identified with `git log -1 -- runs/diff_routing_v1/README.md`. Dataset, batch order, weight and executable hashes are in the JSONs.
- All 75 model × seed × requested capacity cases passed both APIs. Largest traced absolute FP32 error **6.68e-06**. There were **1,107,744** bit-exact inactive-state probes. Exact Entmax gradchecks included a support boundary and delayed outputs. All 48 native recruitment, 36 initial growth and 36 trained growth checks preserved predictions exactly. Dense kept its fixed native size.
- The history-free probe scored 14.84% on nominal holdout queries against 12.5% chance. The world check verified 11,560 nonzero held sensor ticks.
- **AGENTS.md scope.** Python/PyTorch/CUDA is offline training and orchestration. C++20 is the native inference and online adaptation path. WSL2 N1X results are offline research. **RK3588 real-board validation is pending.** The vehicle control period, deadlines, resource, temperature and power budgets and hard timing bounds remain open.

```bash
/opt/agtc-brain-cuda/bin/python diff_routing_v1_tests.py
/opt/agtc-brain-cuda/bin/python diff_routing_v1_train.py --resume
/opt/agtc-brain-cuda/bin/python diff_routing_v1_evaluate.py --core 5
/opt/agtc-brain-cuda/bin/python diff_routing_v1_report.py
```

Evidence includes the [pretraining gate](pretraining_gate.json), [seed-0 smoke](seed0_smoke_gate.json), [training](training_summary.json), [native quality](native_summary.json), [paired quality](paired_summary.json), [topology audit](topology_audit.json) and [ARM64 timings](arm64_timing_summary.json). Per-step training curves, checkpoints, raw latency samples and logs stay in the local ignored raw directory.
