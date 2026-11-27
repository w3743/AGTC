# diff_routing_v6 | Gate-only prototype centring

**9/10 promotion gates passed. Keep the current brain/main architecture.**

![Paired quality, return errors and ARM64 latency](diff_routing_v6_results.png)

| Model | Nominal recall / RMSE | Strict OOD recall / RMSE | Original return | Independent return |
| --- | --- | --- | --- | --- |
| Main_TopK_STE | 100.00% / 0.02009 | 88.22% / 0.04872 | 0.07941 | 0.07423 |
| RouteAB_v5_EntmaxMGU | 100.00% / 0.01967 | 88.77% / 0.04401 | 0.12257 | 0.11924 |
| RouteAB_v6_GateCentered | 100.00% / 0.01967 | 88.77% / 0.04401 | 0.11345 | 0.10446 |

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

The lifetime suites are Streams 0–2 and 10–12, with paired weights from Seeds 0–2. Early return covers the first 20% of each visit with online learning disabled. Aggregation weights seeds and applicable regimes or faults equally. Gates use the tighter of the requested limit and exact paired Main.

## Input change and Seed 0 selection

Recruited fast columns subtract the slot prototype shift over the first 18 PredCode channels for `W_g` only. The candidate projection `W_in` receives full PredCode input. Group 0 and the slow column use full input for both projections. The v5 convex softsign update, router, growth, and Diag-RLS readout are retained. The gate input and candidate input coincide in group 0, so the frozen Stage-0 weights are shared by all three MGU variants. Their C++20 nominal replays matched exactly.

| Seed 0 / Stream 0 | Mean early-return RMSE | R4 wrong-group RMSE |
| --- | --- | --- |
| Main Top-K STE | 0.09841048 | 0.25420 |
| v5 gate and drive centred | 0.12115918 | 0.38691 |
| v6 gate-only centring | 0.10832132 | 0.38691 |
| Full uncentred input | 0.10912008 | 0.38691 |

The selection metric was mean early-return RMSE across all five regimes. Gate-only won the two-variant diagnostic and was carried into the formal suite. The formal original suite includes the selection stream. Streams 10–12 give the independent check.

## Lifetime results

| Model | Seed | Nominal RMSE | OOD recall | OOD RMSE | Original return | Independent return | Bit-exact covered groups |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 0 | 0.019590 | 89.44% | 0.046153 | 0.098410 | 0.099315 | 5 / 5 |
| Main_TopK_STE | 1 | 0.020694 | 84.62% | 0.046935 | 0.065324 | 0.057858 | 5 / 5 |
| Main_TopK_STE | 2 | 0.019999 | 90.61% | 0.053087 | 0.074510 | 0.065503 | 5 / 5 |
| RouteAB_v6_GateCentered | 0 | 0.018954 | 89.67% | 0.039726 | 0.108321 | 0.096562 | 5 / 5 |
| RouteAB_v6_GateCentered | 1 | 0.020389 | 86.01% | 0.043596 | 0.122774 | 0.127364 | 5 / 5 |
| RouteAB_v6_GateCentered | 2 | 0.019682 | 90.61% | 0.048706 | 0.109246 | 0.089465 | 5 / 5 |

### R4 wrong-group and correct-group error

| Stream | Model | Wrong ticks | Early RMSE | Wrong-group RMSE | Correct-group RMSE | Wrong-group share of squared error | Wrong-group state peak | Correct-group state peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Main_TopK_STE | 39 | 0.07492 | 0.21737 | 0.06559 | 25.7% | 0.99609065 | 0.99961412 |
| 1 | RouteAB_v6_GateCentered | 39 | 0.21724 | 1.05166 | 0.11764 | 71.6% | 0.71194863 | 0.78450042 |
| 11 | Main_TopK_STE | 39 | 0.07267 | 0.26971 | 0.05800 | 38.0% | 0.96704370 | 0.99933344 |
| 11 | RouteAB_v6_GateCentered | 39 | 0.19350 | 1.00507 | 0.09905 | 74.5% | 0.69667810 | 0.77532244 |
| 2 | Main_TopK_STE | 51 | 0.09681 | 0.25301 | 0.08464 | 26.5% | 0.96120167 | 0.98333120 |
| 2 | RouteAB_v6_GateCentered | 51 | 0.16654 | 0.71627 | 0.09012 | 71.9% | 0.67977160 | 0.79291594 |

| Stream | Model | Wrong-group RMSE | Base-head RMSE | RMSE with intercept subtracted | Intercept RMS by tracking axis |
| --- | --- | --- | --- | --- | --- |
| 1 | main | 0.21737 | 0.25506 | 0.22093 | 0.08669 / 0.01123 |
| 1 | v5 | 1.12055 | 0.96026 | 0.85366 | 1.24763 / 0.04252 |
| 1 | v6 | 1.05166 | 0.92873 | 0.96297 | 0.29993 / 0.03163 |
| 11 | main | 0.26971 | 0.25551 | 0.28294 | 0.07484 / 0.02951 |
| 11 | v5 | 0.97986 | 1.05583 | 0.92054 | 0.67197 / 0.11894 |
| 11 | v6 | 1.00507 | 0.93344 | 0.97084 | 0.22222 / 0.06763 |
| 2 | main | 0.25301 | 0.42161 | 0.25931 | 0.04409 / 0.01489 |
| 2 | v5 | 0.73112 | 0.98440 | 0.62404 | 0.53181 / 0.07351 |
| 2 | v6 | 0.71627 | 0.71160 | 0.68703 | 0.10821 / 0.01434 |

The base-head probe evaluates the frozen Stage-0 head on the actual recurrent features. The intercept probe subtracts the active group’s fitted intercept from its prediction while leaving its fitted feature weights and recurrent trajectory in place.

Gate-only centring reduced the first-axis intercept on all three streams. The frozen base head still had wrong-group RMSE of **0.71–0.93**. Subtracting the remaining intercept left the wrong-group RMSE above Main on all three streams.

Across the formal early returns, recruited fast sigmoid tails (≤.05 or ≥.95) were **0.97%** on correct-group ticks (594/61,084) and **47.01%** on wrong-group ticks (738/1,570).

| R4 stream | Gate-only tail fraction | Gate-only wrong RMSE | Uncentred tail fraction | Uncentred wrong RMSE |
| --- | --- | --- | --- | --- |
| 1 | 42.31% | 1.05166 | 33.33% | 0.60221 |
| 11 | 42.31% | 1.00507 | 29.49% | 0.63042 |
| 2 | 68.63% | 0.71627 | 7.84% | 0.39536 |

The uncentred policy reduced both tail frequency and wrong-group RMSE on these streams, with RMSE still above Main. Each policy replay includes acquisition, so the frozen readouts and recurrent trajectories can differ.

## Routing, state and causal checks

Maximum paired MAC spread was **3.21%**. Minimum native ≤2 routing was **99.311%** in training and **99.200%** across runtime cohorts. The least-complete cohort reached **15/15** fast columns. Exact Entmax-1.5 passed the full-dimensional, support-boundary and delayed-route gradient checks with zero STE.

The highest absolute state in the three extreme-input tests was **0.99999529**. The probes include ±100 sensor draws in every group and ±1,000,000 control-channel inputs.

| Model | Holm p ≤ .05 | Nominal dissociation | Glare dissociation |
| --- | --- | --- | --- |
| Main_TopK_STE | 6/6 | 3/3 | 3/3 |
| RouteAB_v6_GateCentered | 5/6 | 3/3 | 3/3 |

Topology uses 4,096 source-label permutation draws for each of 12 Holm-adjusted tests. The lesion criterion requires a larger tracking loss after fast removal and a larger recall loss after slow removal, with both focal effects positive. There are 12 degree-preserving rewire draws per seed and condition.

## ARM64 C++20 timing and FP32 parity

| Model | API | 16 | 20 | 24 | 28 | 32 | Across capacities |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | step | 4.20 / 10.30 | 4.20 / 10.40 | 4.20 / 9.50 | 4.20 / 10.70 | 4.20 / 10.20 | 4.20 / 10.20 |
| Main_TopK_STE | step_and_learn | 4.20 / 11.35 | 4.20 / 10.60 | 4.20 / 11.60 | 4.20 / 10.80 | 4.30 / 9.70 | 4.20 / 11.00 |
| RouteAB_v6_GateCentered | step | 3.80 / 9.45 | 3.80 / 9.00 | 3.80 / 9.10 | 3.80 / 9.40 | 3.80 / 8.80 | 3.80 / 9.35 |
| RouteAB_v6_GateCentered | step_and_learn | 3.90 / 8.80 | 3.90 / 9.30 | 3.90 / 9.55 | 3.90 / 9.00 | 3.90 / 9.05 | 3.90 / 9.50 |

Values are p50 / p99 in µs on pinned CPU 5, GCC 15.2.0, `-std=c++20 -O3 -march=native -ffp-contract=off -DDIFF_ROUTING_V6=gate_only`. Per seed, capacity, API and sweep, 49,152 calls follow three 4,096-call warmups. The two shuffled sweeps exercise group 0 at each resident capacity. Reported aggregates are medians of the cell quantiles. WSL2 exposed GPU telemetry and guest memory snapshots. CPU frequency and CPU temperature were unavailable in the guest. The gate uses the paired aggregate win or tie, ≤1.05× Main and p99 ≤11.5 µs.

FP32 parity passed **15/15** for step and **15/15** for online learning, with peak errors **8.34e-07** and **5.25e-06**. Traces visit all allocated groups.

## Reproduction and deployment scope

The runner was compiled from `d8dc3770c7f091ebdd75e859aff5798aa4e19385` and reused all six exported checkpoints from the v5 evidence at `602218e3665f5468eaa8fa2d46fca9a494ca6608`. The manifests record the original fit provenance and all checkpoint hashes. Stage 0 used 3,072 nominal episodes per seed, 640 AdamW steps, 10% dropout and zero OOD curriculum. All three saved dataset and batch-order records matched v2 and all 30 paired Main native replays matched v2.

These are **offline local N1X WSL2 ARM64 research benchmarks**. Offline training used Python/PyTorch/CUDA. Inference and online learning use C++20. **RK3588 real-board validation is pending.** Vehicle workload, deadline, sustained thermal and power measurements, and worst-case latency remain pending.

From the local N1X worktree, with the ignored v5 raw checkpoints available:

    PY=/opt/agtc-brain-cuda/bin/python
    $PY diff_routing_v6_evaluate.py --diagnostic
    $PY diff_routing_v6_evaluate.py --prepare
    $PY diff_routing_v6_tests.py --trained --skip-build
    $PY diff_routing_v6_evaluate.py --core 5
    $PY diff_routing_v6_report.py

[Gate decisions](promotion_gate.json) · [Seed 0 diagnostic](diagnostic_summary.json) · [Checkpoint provenance](training_summary.json) · [Paired metrics](paired_summary.json) · [Native cohorts](native_summary.json) · [Transitions](transition_audit.json) · [Mechanism probes](mechanism_audit.json) · [Parity](trained_parity.json) · [Topology](topology_audit.json) · [Latency](arm64_timing_summary.json)
