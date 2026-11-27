# diff_routing_v5 | Prototype-centered Entmax MGU

**Keep the current brain/main architecture.**

![Paired quality, transitions and ARM64 latency](diff_routing_v5_results.png)

| Model | Nominal recall / RMSE | Strict OOD recall / RMSE | Original return | Independent return |
| --- | --- | --- | --- | --- |
| Main_TopK_STE | 100.00% / 0.02009 | 88.22% / 0.04872 | 0.07941 | 0.07423 |
| RouteAB_v5_EntmaxMGU | 100.00% / 0.01967 | 88.77% / 0.04401 | 0.12257 | 0.11924 |

| Promotion gate | Result |
| --- | --- |
| Exact v2 paired data and MAC spread ≤5% | Pass |
| Exact Entmax, ≥98% native ≤2 and reach 15/15 | Pass |
| Nominal recall and RMSE | Pass |
| Strict no-curriculum OOD recall and RMSE | Pass |
| Both suites grew to 32 and froze 5/5 covered groups | Pass |
| Early-return RMSE in both suites | Miss |
| Absolute state ≤1 under stress and on R4 early returns | Pass |
| ARM64 paired p50 and p99 on both APIs | Pass |
| FP32 parity <1e-5 on all 15 cases per API | Pass |
| 4,096-draw Holm audit and both 3/3 dissociations | Pass |

Quality means weight seeds and applicable faults or regimes equally. Gates use the tighter of the specified threshold and the exact paired Main result. The paired latency gate requires a win or tie at both aggregate quantiles on both APIs, a ratio ≤1.05× Main and aggregate p99 ≤11.5 µs.

## Recurrence and routing

Recruited fast columns subtract the current prototype minus group 0’s prototype over the first 18 PredCode channels. Group 0 and the slow column use the full PredCode input. The route combines the full weighted fast features with the slow state and the online head retains its Diag-RLS intercept.

For each active column, the sparse edges act on the previous state. Softsign bounds the sum of input projection, sparse recurrence and bias before the update. The gain is the product of a learned per-coordinate rate, the Entmax exposure and the input-dependent sigmoid gate. The slow column uses exposure 1. With zero initial state, candidate in [−1, 1] and gain in [0, 1], `h + gain * (candidate - h)` is a convex combination and preserves [−1, 1]. The FP32 implementation clamps roundoff at the endpoints. Softsign uses a division and avoids an extra transcendental in each state coordinate.

Maximum paired MAC spread was **3.21%**. The weakest training and runtime native ≤2 fractions were **99.311%** and **99.200%**. The weakest cohort reached **15/15** initial fast columns. The exact full-dimensional Entmax passed the projection, support-boundary and delayed-output gradchecks, with zero STE. Native inference retains the two largest probabilities when support exceeds two.

## Paired quality by seed

| Model | Seed | Nominal RMSE | OOD recall | OOD RMSE | Original return | Independent return | Frozen groups |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 0 | 0.019590 | 89.44% | 0.046153 | 0.098410 | 0.099315 | 5 / 5 |
| Main_TopK_STE | 1 | 0.020694 | 84.62% | 0.046935 | 0.065324 | 0.057858 | 5 / 5 |
| Main_TopK_STE | 2 | 0.019999 | 90.61% | 0.053087 | 0.074510 | 0.065503 | 5 / 5 |
| RouteAB_v5_EntmaxMGU | 0 | 0.018954 | 89.67% | 0.039726 | 0.121159 | 0.118957 | 5 / 5 |
| RouteAB_v5_EntmaxMGU | 1 | 0.020389 | 86.01% | 0.043596 | 0.123384 | 0.139517 | 5 / 5 |
| RouteAB_v5_EntmaxMGU | 2 | 0.019682 | 90.61% | 0.048706 | 0.123177 | 0.099232 | 5 / 5 |

## Regime 4 early returns

| Stream | Model | Wrong ticks | Early RMSE | Wrong-group RMSE | Correct-group RMSE | Wrong-group share of squared error | Wrong-group state peak | Correct-group state peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Main_TopK_STE | 39 | 0.07492 | 0.21737 | 0.06559 | 25.7% | 0.99609065 | 0.99961412 |
| 1 | RouteAB_v5_EntmaxMGU | 39 | 0.21744 | 1.12055 | 0.09598 | 81.1% | 0.68193036 | 0.69824439 |
| 11 | Main_TopK_STE | 39 | 0.07267 | 0.26971 | 0.05800 | 38.0% | 0.96704370 | 0.99933344 |
| 11 | RouteAB_v5_EntmaxMGU | 39 | 0.19559 | 0.97986 | 0.10986 | 69.3% | 0.62650818 | 0.68991011 |
| 2 | Main_TopK_STE | 51 | 0.09681 | 0.25301 | 0.08464 | 26.5% | 0.96120167 | 0.98333120 |
| 2 | RouteAB_v5_EntmaxMGU | 51 | 0.17161 | 0.73112 | 0.09507 | 70.5% | 0.64853293 | 0.68348289 |

Both models selected the wrong group on the same number of ticks in each of these streams. The v4 peak of 4.7711 came from its extreme-input probe. Its wrong-group R4 peaks on streams 1, 11 and 2 were 1.8802, 1.3646 and 1.3660. [v4 transition audit](../diff_routing_v4/transition_audit.json)

Peak absolute state in the three extreme-input probes was **0.99999529**. The probes include ±100 sensor draws in every group and ±1,000,000 control-channel inputs. State peaks measure the maximum absolute coordinate across the active columns.

## ARM64 C++20 timing and parity

| Model | API | 16 | 20 | 24 | 28 | 32 | Across capacities |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | step | 4.15 / 10.90 | 4.20 / 8.95 | 4.20 / 9.75 | 4.15 / 10.35 | 4.10 / 11.00 | 4.20 / 10.20 |
| Main_TopK_STE | step_and_learn | 4.25 / 11.60 | 4.20 / 9.90 | 4.20 / 10.20 | 4.20 / 10.80 | 4.20 / 9.90 | 4.20 / 10.50 |
| RouteAB_v5_EntmaxMGU | step | 3.80 / 8.60 | 3.80 / 8.75 | 3.80 / 8.20 | 3.80 / 9.50 | 3.80 / 9.60 | 3.80 / 9.35 |
| RouteAB_v5_EntmaxMGU | step_and_learn | 3.85 / 9.65 | 3.90 / 8.15 | 3.80 / 9.70 | 3.90 / 9.55 | 3.90 / 9.35 | 3.90 / 9.50 |

Values are p50 / p99 in µs. CPU 5 used GCC 15.2.0 and `-std=c++20 -O3 -march=native -ffp-contract=off -DDIFF_ROUTING_V5`. Two shuffled sweeps each time 49,152 calls per seed, capacity and API after three 4,096-call warmups. The workload exercises group 0 with each resident capacity. World generation and audit bookkeeping run outside the timed interval. Across-capacity values are medians of the cell quantiles across seeds, capacities and sweeps.

FP32 parity passed **15/15** step and **15/15** online-learning traces. Peak absolute errors were 8.34e-07 and 4.77e-06. The traces exercise every allocated group.

## Topology and interventions

| Model | Holm p ≤.05 | Nominal dissociation | Glare dissociation |
| --- | --- | --- | --- |
| Main_TopK_STE | 6/6 | 3/3 | 3/3 |
| RouteAB_v5_EntmaxMGU | 5/6 | 3/3 | 3/3 |

The audit uses 4,096 source-label permutations per test and Holm correction across 12 tests. The alignment statistics include the DevGrow projection prior. The lesion test requires positive focal effects and stronger tracking loss after fast removal and recall loss after slow removal. The audit records 12 degree-preserving rewires per seed and condition.

## Reproduction and scope

Main exports and curves come from v2 results commit `0dafb11c20b57d817160c8fe6b14127af95f279f` and brain/main provenance `9721646a058f1392b20964edf3542598d722df55`. All 30 Main native replay records and all three Stage-0 dataset and batch-order hashes matched v2. Stage 0 uses 3,072 nominal episodes, 640 AdamW steps per seed, 10% dropout and zero OOD curriculum. Training source was `5cecdda8034796b67dd813c410d14079ce951a61`. Trained parity ran at `04442f62a9d8281c9aae9c27ec67ff9b9b336f8f`. The training, parity and latency manifests record source and native binary digests.

Training uses Python/PyTorch/CUDA offline. Inference and online learning use C++20. These are **offline local N1X WSL2 ARM64 research benchmarks**. **RK3588 real-board validation is pending.** Vehicle workloads, control deadlines, sustained power and thermal behavior, and worst-case latency remain pending.

Run from the N1X research directory on the experiment branch with the local v2 Main files available. The original measurement used local isolated Git metadata at `runs/diff_routing_v5/raw/n1x-git/.git`. This report and the compact evidence are tracked on `brain/exp-diff-routing` in the normal N1X worktree.

    PY=/opt/agtc-brain-cuda/bin/python
    $PY diff_routing_v5_tests.py
    $PY diff_routing_v5_train.py --resume
    $PY diff_routing_v5_tests.py --trained --skip-build
    $PY diff_routing_v5_evaluate.py --core 5
    $PY diff_routing_v5_report.py

[Gates](promotion_gate.json) · [Pretraining](pretraining_gate.json) · [Training](training_summary.json) · [Paired metrics](paired_summary.json) · [Native cohorts](native_summary.json) · [R4 audit](transition_audit.json) · [Parity](trained_parity.json) · [Topology](topology_audit.json) · [Latency](arm64_timing_summary.json)
