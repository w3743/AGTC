# diff_routing_v2 | Exact full-15D Entmax and bounded gated linear columns

**Retain EdgeSelfGen-Scale on `brain/main`. Both candidates missed promotion gates.**

![Paired learning, strict OOD, return tracking, reachability and ARM64 latency](diff_routing_v2_results.png)

| Model | Nominal recall / RMSE | Strict OOD recall / RMSE | Early return recall / RMSE | Independent early return recall / RMSE | Impulse-tick RMSE |
| --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 100.00% / 0.02009 | 88.22% / 0.04872 | 94.84% / 0.07941 | 93.59% / 0.07423 | 0.04874 |
| RouteA_Full15D_Entmax | 100.00% / 0.02208 | 88.53% / 0.05000 | 94.84% / 0.09039 | 93.59% / 0.08342 | 0.05001 |
| RouteAB_Full15D_Entmax_GatedLin | 100.00% / 0.02013 | 89.62% / 0.04736 | 94.84% / 0.12233 | 93.59% / 0.09510 | 0.04735 |

Quality values are means over seeds 0, 1 and 2. Each OOD fault and each lifetime regime receives equal weight in its respective aggregate. The paired tests compare these means, with 100% nominal recall required on every seed. Both lifetime stream sets must clear the retention and early-return gates. Impulse RMSE uses ticks with at least one newly injected impulse.

| Promotion gate | Route A | Route AB-Lite |
| --- | --- | --- |
| Measured MAC match | Pass | Pass |
| Exact projection, ≥95% native ≤2, reach ≥8/15 | Pass | Pass |
| Runtime mean, p99 and max ≤2 fast | Pass | Pass |
| ≥98% native ≤2 design target | Pass | Pass |
| Nominal recall and RMSE | Miss | Miss |
| Strict OOD recall and RMSE | Pass | Pass |
| 5/5 covered groups bit-exact in both tours | Pass | Pass |
| Early return in both tours | Miss | Miss |
| ARM64 p50/p99 and paired 10% margin | Pass | Pass |
| FP32 parity <1e−5 | Pass | Pass |

| Paired change vs Main | Nominal ΔRMSE | OOD Δrecall | OOD ΔRMSE | Lifetime return ΔRMSE | Independent return ΔRMSE |
| --- | --- | --- | --- | --- | --- |
| RouteA_Full15D_Entmax | +0.00198351 | +0.31 pp | +0.00128 | +0.01097 | +0.00920 |
| RouteAB_Full15D_Entmax_GatedLin | +0.00003451 | +1.40 pp | -0.00137 | +0.04292 | +0.02088 |

## Router, column recurrence and active work

The candidates score all 15 initial fast columns using independent trainable affine rows over the same four causal sensor-context inputs as the reference. The initial rows come from eight four-dimensional nominal training centroids, with seven nearby pairs and one lower-prior singleton. The initial prior gives both members of a pair room inside exact Entmax support. Each row can train independently. The temperature uses a nominal-only third-entry margin quantile, ramps from 85% to its final value over the first 128 updates, and then stays fixed. The objective adds a softplus-squared entropy penalty to the shared MI and EMA terms.

Training differentiates through the full sorted Entmax-1.5 projection. C++ sorts all available affinities, solves the closed-form threshold, and records native support before applying the budget. For support above two, the runtime retains the two largest probabilities and renormalizes them. Exact score ties favor lower column IDs. Clipping is evaluated separately from the continuously differentiable training map. [Entmax-1.5 paper](https://aclanthology.org/P19-1146/)

The trained affine matrices have centered rank four and 15 distinct affine rows on every candidate/seed. Entmax affine scores and thresholds use FP64 intermediates to resolve near ties at the calibrated temperature. Routing weights, column states, learner arithmetic and outputs use FP32. Timings include the FP64 router.

Fast-state exposure is `1 - (1 - p)^4` and vanishes at zero probability. Recruited banks clone three fast templates and one slow column. Entmax recruits center the inherited pair's affine difference on the local prototype and use the third template for large local excursions. The seed-0 pilot exposed excessive one-fast-column activity in recruited banks. The final experiment uses the revised affine initialization and faster nonzero exposure for both candidates. The pilot inspected seed-0 quality and stream 10. The evaluation cohorts for seeds 1 and 2 and streams 11 and 12 were first inspected after the revision.

AB-Lite uses a sigmoid per active column from PredCode's denoised input alone. Per-channel rates and exposure multiply the sigmoid. Each state update blends the previous state with an affine input plus the sparse **previous-state** drive. The learned slow gate uses the causal write flag to initialize a sharper write and slower hold. The training projection bounds the absolute recurrent row sum by 0.8. For a bounded input drive of magnitude at most B, this makes the state box of radius B/(1 − 0.8) invariant for gains in [0, 1].

| Forward MACs | Nominal | Glare | Mud | Freeze | Lifetime | Independent |
| --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 9,812 | 9,812 | 9,812 | 9,812 | 9,774 | 9,774 |
| RouteA_Full15D_Entmax | 9,809 | 9,812 | 9,812 | 9,811 | 9,772 | 9,772 |
| RouteAB_Full15D_Entmax_GatedLin | 10,121 | 10,124 | 10,124 | 10,123 | 10,084 | 10,084 |
| Largest paired spread | 3.18% | 3.19% | 3.19% | 3.18% | 3.19% | 3.21% |

Across paired seed/workload cells, observed mean forward work spans 9,770 to 10,125 MACs and the maximum spread is 3.21%. Counts include executed projections, recurrent edges, state and fully initialized learner readout arithmetic, and router arithmetic. Sort comparisons, divisions, square roots and nonlinearities are reflected in timing. Zero-weight fast lanes skip column computation.

The AB-Lite recurrent row-sum maxima by seed were 0.800/0.800/0.800. In a separate paired ±7 sensor-impulse probe, the p99 absolute sigmoid-gate shifts were 0.0120/0.0121/0.0120 and the largest shift was 0.0457.

| Model | Cohort | Initial fast columns by seed | Mean active fast | Max seed p99 | Minimum native ≤2 | Clipped ticks |
| --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | nominal | 9/10/11 of 15 | 2.0000 | 2 | 100.000% | 0 |
| Main_TopK_STE | glare | 9/11/12 of 15 | 2.0000 | 2 | 100.000% | 0 |
| Main_TopK_STE | mud | 9/11/12 of 15 | 2.0000 | 2 | 100.000% | 0 |
| Main_TopK_STE | freeze | 9/10/11 of 15 | 2.0000 | 2 | 100.000% | 0 |
| Main_TopK_STE | lifetime | 10/12/12 of 15 | 2.0000 | 2 | 100.000% | 0 |
| Main_TopK_STE | fresh_lifetime | 10/12/11 of 15 | 2.0000 | 2 | 100.000% | 0 |
| RouteA_Full15D_Entmax | nominal | 15/15/15 of 15 | 1.9976 | 2 | 99.286% | 328 |
| RouteA_Full15D_Entmax | glare | 15/15/15 of 15 | 1.9985 | 2 | 99.243% | 346 |
| RouteA_Full15D_Entmax | mud | 15/15/15 of 15 | 1.9985 | 2 | 99.243% | 346 |
| RouteA_Full15D_Entmax | freeze | 15/15/15 of 15 | 1.9984 | 2 | 99.200% | 355 |
| RouteA_Full15D_Entmax | lifetime | 15/15/15 of 15 | 1.9977 | 2 | 99.857% | 259 |
| RouteA_Full15D_Entmax | fresh_lifetime | 15/15/15 of 15 | 1.9979 | 2 | 99.854% | 276 |
| RouteAB_Full15D_Entmax_GatedLin | nominal | 15/15/15 of 15 | 1.9976 | 2 | 99.286% | 328 |
| RouteAB_Full15D_Entmax_GatedLin | glare | 15/15/15 of 15 | 1.9985 | 2 | 99.243% | 346 |
| RouteAB_Full15D_Entmax_GatedLin | mud | 15/15/15 of 15 | 1.9985 | 2 | 99.243% | 346 |
| RouteAB_Full15D_Entmax_GatedLin | freeze | 15/15/15 of 15 | 1.9984 | 2 | 99.200% | 354 |
| RouteAB_Full15D_Entmax_GatedLin | lifetime | 15/15/15 of 15 | 1.9977 | 2 | 99.857% | 259 |
| RouteAB_Full15D_Entmax_GatedLin | fresh_lifetime | 15/15/15 of 15 | 1.9979 | 2 | 99.854% | 276 |

Minimum training native ≤2 by arm was Main 100.000%, Route A 99.311%, Route AB-Lite 99.311%. The JSONs retain per-column visit counts and exact native support histograms.

## Quality by seed and consolidation

| Model | Seed | Nominal | OOD | Nonvisual glare/mud/freeze | Return | Independent return | Bit-exact groups |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 0 | 100.00% / 0.01959 | 89.44% / 0.04615 | 100.0% / 70.4% / 100.0% | 92.85% / 0.09841 | 96.52% / 0.09932 | 5 / 5 |
| Main_TopK_STE | 1 | 100.00% / 0.02069 | 84.62% / 0.04693 | 100.0% / 57.3% / 100.0% | 95.00% / 0.06532 | 93.03% / 0.05786 | 5 / 5 |
| Main_TopK_STE | 2 | 100.00% / 0.02000 | 90.61% / 0.05309 | 100.0% / 73.9% / 100.0% | 96.67% / 0.07451 | 91.21% / 0.06550 | 5 / 5 |
| RouteA_Full15D_Entmax | 0 | 100.00% / 0.02062 | 90.14% / 0.04614 | 100.0% / 71.8% / 100.0% | 92.85% / 0.08316 | 96.52% / 0.07149 | 5 / 5 |
| RouteA_Full15D_Entmax | 1 | 100.00% / 0.02273 | 85.55% / 0.05122 | 100.0% / 59.4% / 100.0% | 95.00% / 0.11920 | 93.03% / 0.11580 | 5 / 5 |
| RouteA_Full15D_Entmax | 2 | 100.00% / 0.02288 | 89.91% / 0.05265 | 100.0% / 71.8% / 100.0% | 96.67% / 0.06881 | 91.21% / 0.06298 | 5 / 5 |
| RouteAB_Full15D_Entmax_GatedLin | 0 | 100.00% / 0.02030 | 90.14% / 0.04293 | 100.0% / 72.5% / 100.0% | 92.85% / 0.05910 | 96.52% / 0.04613 | 5 / 5 |
| RouteAB_Full15D_Entmax_GatedLin | 1 | 100.00% / 0.02027 | 89.74% / 0.04632 | 100.0% / 72.7% / 100.0% | 95.00% / 0.18084 | 93.03% / 0.12009 | 5 / 5 |
| RouteAB_Full15D_Entmax_GatedLin | 2 | 100.00% / 0.01981 | 88.97% / 0.05282 | 100.0% / 67.6% / 100.0% | 96.67% / 0.12706 | 91.21% / 0.11909 | 5 / 5 |

Each fit uses 3,072 nominal episodes, 640 AdamW steps, identical batches within each seed, and 10% training dropout. The dataset and batch-order hashes match v1 for all three seeds. Native evaluation calibrates with 4,100 nominal feedback ticks and uses frozen holdouts with 35% dropout and 5% ±7 impulses on nonheld sensors, plus 120-tick sensor holds. Nonvisual freeze recall requires the write and query to occur within the same frozen window.

The five-regime tour expands to 32 columns via 16→20→24→28→32 on each completed trajectory. A group may freeze after 4,100 updates and class coverage, with a 5,900-update cap. Bit checks cover the frozen prototype, router, column parameters and learner. Recurrent state continues evolving on inference. The independent suite pairs training seeds 0–2 with streams 10–12.

The largest AB-Lite early-return RMSE gaps concentrate in a few stream/regime pairs. The wrong-group tick counts are shown in Main / A / AB-Lite order.

| Stream | Regime | Main RMSE | A RMSE | AB-Lite RMSE | Wrong-group ticks |
| --- | --- | --- | --- | --- | --- |
| 1 | R4 | 0.0749 | 0.1625 | 0.4344 | 39/39/39 |
| 11 | R4 | 0.0727 | 0.1553 | 0.3032 | 39/39/39 |
| 2 | R4 | 0.0968 | 0.0761 | 0.2296 | 51/51/51 |

| Model | Joint convergence step by seed | Late task-loss roughness | Last 64 RMSE |
| --- | --- | --- | --- |
| Main_TopK_STE | 77/80/76 | 0.000374 | 0.01774 |
| RouteA_Full15D_Entmax | 78/86/79 | 0.000410 | 0.01937 |
| RouteAB_Full15D_Entmax_GatedLin | 78/84/80 | 0.000281 | 0.01635 |

Joint convergence uses trailing 64-step means of ≥95% recall and ≤0.04 tracking RMSE.

## ARM64 latency and FP32 parity

| Model | API | 16 | 20 | 24 | 28 | 32 | Across sizes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | step | 4.20 / 8.70 | 4.20 / 8.85 | 4.20 / 8.50 | 4.20 / 9.25 | 4.15 / 8.55 | 4.20 / 8.60 |
| Main_TopK_STE | step_and_learn | 4.20 / 10.60 | 4.20 / 8.95 | 4.20 / 8.65 | 4.20 / 8.75 | 4.20 / 8.80 | 4.20 / 8.90 |
| RouteA_Full15D_Entmax | step | 4.20 / 8.70 | 4.20 / 8.65 | 4.20 / 9.10 | 4.20 / 10.85 | 4.20 / 8.90 | 4.20 / 9.05 |
| RouteA_Full15D_Entmax | step_and_learn | 4.25 / 8.90 | 4.30 / 9.00 | 4.20 / 9.05 | 4.25 / 10.05 | 4.20 / 9.05 | 4.20 / 9.10 |
| RouteAB_Full15D_Entmax_GatedLin | step | 3.80 / 8.55 | 3.80 / 7.80 | 3.70 / 7.85 | 3.75 / 8.50 | 3.70 / 8.90 | 3.75 / 8.05 |
| RouteAB_Full15D_Entmax_GatedLin | step_and_learn | 3.80 / 8.00 | 3.80 / 7.95 | 3.80 / 9.35 | 3.80 / 8.00 | 3.80 / 8.50 | 3.80 / 8.05 |

Cells show median p50 / p99 in µs. Testing pinned WSL2 N1X CPU 5 and used GCC 15.2.0 with `-std=c++20 -O3 -march=native -ffp-contract=off`. Each capacity and API has 49,152 timed calls per seed per sweep in three batches after 4,096 warmup calls each. Two shuffled sweeps use nominal traces with world generation and routing audit outside the timed interval. The learner remains active in its API measurement. The promotion comparison uses medians across capacity, seed and sweep. Raw distributions, per-capacity p95 and observed maxima remain available locally or in the timing JSON as appropriate.

All 45 trained model × seed × capacity cases passed under both APIs. The largest absolute error was 5.72e-06, with 834,702 bit-exact inactive-state probes. Gradcheck covered the exact projection, a support boundary and delayed model outputs. A separate numerical root solve covered all 15 support sizes, and a native all-positive tie verified projection, clipping and renormalization.

## Topology and interventions

| Model | Holm p ≤ 0.05 | Nominal dissociation | Glare dissociation | Nominal rewire ΔRMSE | Glare rewire ΔRMSE |
| --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 6/6 | 3/3 | 3/3 | +0.01693 | +0.00145 |
| RouteA_Full15D_Entmax | 6/6 | 3/3 | 3/3 | +0.01585 | +0.00388 |
| RouteAB_Full15D_Entmax_GatedLin | 3/6 | 3/3 | 3/3 | +0.03693 | +0.01493 |

Each null uses 4,096 source-label permutations. Holm correction covers 18 tests. The statistic measures projection and modality alignment and reflects the DevGrow prior. Degree-preserving rewires use 12 draws per seed and condition. Dissociation requires fast removal to harm tracking more and slow removal to harm recall more, with positive focal effects.

## Reproduction and scope

- Stage-0 and native runtime source `ed887e8f5d3fb4e45957b466949b0c36a5116efb`. Paired baseline provenance `9721646a058f1392b20964edf3542598d722df55`. Training and timing JSONs record source, weight, dataset and binary hashes.
- The reference uses the v1 paired linear Top-K STE training path with DevGrow, PredCode and the coverage-aware native learner. The historical Scale reference used fixed router buffers.
- Python/PyTorch/CUDA is offline experiment infrastructure. C++20 is the inference and online learning path. These are offline N1X WSL2 ARM64 research results. **RK3588 real-board validation is pending.** Vehicle deadlines, sustained-load behavior, power, temperature and hard timing bounds are pending.
- [Promotion gates](promotion.json), [paired data](paired_summary.json), [native cohorts](native_summary.json), [training](training_summary.json), [parity](trained_parity.json), [topology](topology_audit.json), [ARM64 timing](arm64_timing_summary.json). Local raw checkpoints, binaries, logs and latency traces are ignored.

```bash
PY=/opt/agtc-brain-cuda/bin/python
$PY diff_routing_v2_tests.py
$PY diff_routing_v2_train.py --resume
$PY diff_routing_v2_tests.py --trained --skip-build
$PY diff_routing_v2_evaluate.py --core 5
$PY diff_routing_v2_report.py
```
