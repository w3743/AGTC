# diff_routing_v4 | Prototype-centered fast drive and full readout

**Keep the current brain/main architecture. RouteAB v4 missed promotion gates.**

![Paired nominal, strict OOD, lifetime and ARM64 timing results](diff_routing_v4_results.png)

| Model | Nominal recall / RMSE | Strict OOD recall / RMSE | Original return | Independent return |
| --- | --- | --- | --- | --- |
| Main_TopK_STE | 100.00% / 0.02009 | 88.22% / 0.04872 | 0.07941 | 0.07423 |
| RouteAB_v4_Centered | 100.00% / 0.01949 | 88.29% / 0.04771 | 0.11864 | 0.10971 |

| Promotion gate | Result |
| --- | --- |
| Paired data and MAC spread ≤5% | Pass |
| Exact Entmax, ≥98% native ≤2 and reach 15/15 | Pass |
| Nominal recall and RMSE | Pass |
| Strict OOD recall and RMSE | Pass |
| Both suites grew to 32 and froze 5/5 covered groups | Pass |
| Early-return RMSE in both suites | Miss |
| R4 early-return RMSE in streams 1, 11 and 2 | Miss |
| ARM64 p50 and p99 on both APIs | Miss |
| FP32 parity <1e-5 on all 15 cases per API | Pass |
| 4,096-draw Holm audit and both 3/3 dissociations | Pass |

Quality values average seeds 0–2 with equal weight across applicable faults or regimes. Gates apply the tighter of the requested threshold and the exact paired Main result. Strict OOD requires an improvement on each metric.

## v3 R4 diagnosis

| Stream | R0 gate tail | R4 gate tail | R4 centered gate tail | R4 mean drive slope | R4 centered mean drive slope |
| --- | --- | --- | --- | --- | --- |
| 0 | 10.5% | 27.6% | 3.0% | 0.311 | 0.639 |
| 1 | 9.5% | 48.0% | 2.3% | 0.271 | 0.598 |
| 2 | 6.0% | 22.2% | 0.0% | 0.285 | 0.631 |
| 10 | 9.6% | 22.3% | 2.5% | 0.318 | 0.652 |
| 11 | 14.0% | 49.3% | 2.5% | 0.279 | 0.627 |
| 12 | 3.4% | 26.5% | 0.6% | 0.282 | 0.629 |

The probe replays the original v3 features, states and routing. It measures both affine inputs for the selected fast columns on correctly routed ticks in the first 20% of the R0 and R4 returns. Gate tails use sigmoid outputs ≤0.05 or ≥0.95. The drive slope is the derivative of the v3 softsign. The centered counterfactual keeps the observed route and weights fixed.

## v4 implementation and routing

Recruited fast columns subtract the current group's prototype minus group 0's prototype from the first 18 PredCode channels, broadcasting four offsets over blocks of 6, 6, 3 and 3. The affine drive and sigmoid gate use that local input. Group 0 and the slow column use the full PredCode input. The readout uses the full weighted fast sum plus the slow state and retains the learned per-group Diag-RLS intercept for shifted tracking targets. Prototypes use the existing causal adaptation and coverage freeze.

The drive uses `u / (1 + 0.5|u|)` before adding recurrent edges. Gains are in [0, 1] and recurrent row sums are at most 0.8 plus a 1e-6 load tolerance. The real-arithmetic invariant state radius is `2 / (1 - 0.800001)` for finite affine inputs. The normalized route and slow-state addition bound each readout feature by twice that radius. The full fast features have no RMS envelope.

| Stream | v4 R4 gate tail | v4 mean drive slope | v4 uncentered mean drive slope | v3 R4 Diag-RLS weight RMS | v4 R4 Diag-RLS weight RMS |
| --- | --- | --- | --- | --- | --- |
| 0 | 1.8% | 0.871 | 0.652 | 0.0948 | 0.0957 |
| 1 | 1.9% | 0.847 | 0.587 | 0.0931 | 0.1012 |
| 2 | 0.2% | 0.867 | 0.630 | 0.1041 | 0.0602 |
| 10 | 1.6% | 0.878 | 0.660 | 0.1026 | 0.0849 |
| 11 | 2.2% | 0.862 | 0.596 | 0.0815 | 0.0866 |
| 12 | 0.2% | 0.866 | 0.627 | 0.0573 | 0.0845 |

The trained v4 probe uses the same replay and measurement windows with the v4 drive derivative. Weight RMS covers both tracking correction vectors without their intercepts. The v3 and v4 weight RMS ranges overlap and individual streams move in both directions.

Maximum paired MAC spread was **3.21%**. The weakest training and evaluation native ≤2 fractions were **99.312%** and **99.200%**. The weakest evaluated seed/cohort reached **15/15** initial fast columns. Exact Entmax-1.5 passed projection, support boundary and delayed-output gradchecks. Native inference caps the support at two.

## Paired quality by seed

| Model | Seed | Nominal before | Nominal after | OOD recall | OOD RMSE | Original return | Independent return | Frozen groups |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 0 | 0.017645 | 0.019590 | 89.44% | 0.046153 | 0.098410 | 0.099315 | 5 / 5 |
| Main_TopK_STE | 1 | 0.019184 | 0.020694 | 84.62% | 0.046935 | 0.065324 | 0.057858 | 5 / 5 |
| Main_TopK_STE | 2 | 0.017667 | 0.019999 | 90.61% | 0.053087 | 0.074510 | 0.065503 | 5 / 5 |
| RouteAB_v4_Centered | 0 | 0.017540 | 0.018744 | 88.50% | 0.043946 | 0.110008 | 0.107603 | 5 / 5 |
| RouteAB_v4_Centered | 1 | 0.018071 | 0.020335 | 87.65% | 0.047304 | 0.117783 | 0.129517 | 5 / 5 |
| RouteAB_v4_Centered | 2 | 0.017919 | 0.019384 | 88.73% | 0.051869 | 0.128117 | 0.092020 | 5 / 5 |

## Regime 4 early returns

| Stream | Model | Wrong ticks | Early RMSE | Wrong-group RMSE | Correct-group RMSE | Wrong-group share of squared error | Peak correct feature RMS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Main_TopK_STE | 39 | 0.07492 | 0.21737 | 0.06559 | 25.7% | 0.803 |
| 1 | RouteAB_v4_Centered | 39 | 0.22189 | 1.14485 | 0.09744 | 81.3% | 0.854 |
| 11 | Main_TopK_STE | 39 | 0.07267 | 0.26971 | 0.05800 | 38.0% | 0.786 |
| 11 | RouteAB_v4_Centered | 39 | 0.18399 | 0.93299 | 0.10043 | 71.0% | 0.820 |
| 2 | Main_TopK_STE | 51 | 0.09681 | 0.25301 | 0.08464 | 26.5% | 0.748 |
| 2 | RouteAB_v4_Centered | 51 | 0.16491 | 0.69290 | 0.09429 | 68.6% | 0.612 |

On v4, wrongly routed ticks contributed 81.3%, 71.0%, 68.6% of squared early-return error in streams 1, 11 and 2, respectively. The wrong-tick counts match Main in those streams.

## ARM64 C++20 timing and parity

| Model | API | 16 | 20 | 24 | 28 | 32 | Across capacities |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | step | 4.10 / 9.05 | 4.20 / 9.60 | 4.15 / 10.15 | 4.20 / 9.15 | 4.10 / 10.35 | 4.20 / 9.25 |
| Main_TopK_STE | step_and_learn | 4.20 / 10.80 | 4.20 / 9.05 | 4.20 / 10.00 | 4.20 / 11.40 | 4.20 / 10.15 | 4.20 / 10.25 |
| RouteAB_v4_Centered | step | 3.80 / 9.05 | 3.80 / 8.50 | 3.70 / 9.40 | 3.80 / 8.95 | 3.80 / 9.35 | 3.80 / 9.30 |
| RouteAB_v4_Centered | step_and_learn | 3.85 / 9.80 | 3.80 / 9.35 | 3.85 / 9.55 | 3.80 / 9.40 | 3.80 / 9.75 | 3.80 / 9.70 |

Values are p50 / p99 in µs. CPU 5 used GCC 15.2.0 and `-std=c++20 -O3 -march=native -ffp-contract=off -DDIFF_ROUTING_V4`. Each of two shuffled sweeps uses 49,152 calls per seed, capacity and API after three 4,096-call warmups. The benchmark exercises group 0 with each resident capacity. World generation and audit bookkeeping run outside the timed interval. Aggregate latency is the median of cell quantiles across seeds, capacities and sweeps.

| Model | API | R4 p50 (µs) | R4 p99 (µs) |
| --- | --- | --- | --- |
| Main_TopK_STE | step | 4.10 | 9.95 |
| Main_TopK_STE | step_and_learn | 4.20 | 11.20 |
| RouteAB_v4_Centered | step | 3.70 | 9.20 |
| RouteAB_v4_Centered | step_and_learn | 3.80 | 8.35 |

The supplemental latency run selects a recruited group on every timed R4 tick. It uses 49,152 timed calls per seed and capacity from 20 to 32, with nominal and R4 warmups. The promotion latency gate uses the paired group-0 workload above.

RouteAB v4 passed **15/15** step and **15/15** online-learning FP32 traces. Peak absolute errors were 9.54e-07 and 5.72e-06. Traces exercise every allocated group. Maximum |state| was 4.7711 in the three extreme-input probes.

## Topology and interventions

| Model | Holm p ≤.05 | Nominal dissociation | Glare dissociation |
| --- | --- | --- | --- |
| Main_TopK_STE | 6/6 | 3/3 | 3/3 |
| RouteAB_v4_Centered | 3/6 | 3/3 | 3/3 |

The audit uses 4,096 source-label permutations per test and Holm correction across 12 tests. The alignment statistics include DevGrow's projection prior. The lesion test requires positive focal effects and a stronger tracking loss after fast removal and recall loss after slow removal. The evidence also includes 12 degree-preserving rewires per seed and condition.

## Reproduction and scope

The experiment uses Main from v2 results commit `0dafb11c20b57d817160c8fe6b14127af95f279f` and brain/main provenance `9721646a058f1392b20964edf3542598d722df55`. All 30 Main native replay records matched v2. All three training dataset and batch-order hashes matched v2. Trained Main exports and curves were reused. Stage 0 uses the v2 World, 3,072 nominal episodes, 640 AdamW updates per seed, 10% dropout and zero OOD curriculum. Trained parity ran from `af7f6715be2488c7d1f196a78f39e7ddc22f54f5`. Training began before the implementation commit. Its source fingerprints match that commit, and the manifests record the native binary SHA-256.

Training uses Python/PyTorch/CUDA offline. Inference and the online learner use C++20. These are **offline N1X WSL2 ARM64 research benchmarks**. **RK3588 real-board validation is pending.** Vehicle workloads and deadlines, sustained power and thermal performance, and worst-case latency remain pending.

    PY=/opt/agtc-brain-cuda/bin/python
    $PY diff_routing_v4_diagnose.py
    $PY diff_routing_v4_tests.py
    $PY diff_routing_v4_train.py --resume
    $PY diff_routing_v4_tests.py --trained --skip-build
    $PY diff_routing_v4_diagnose.py --trained-v4
    $PY diff_routing_v4_evaluate.py --core 5
    $PY diff_routing_v4_report.py

Reproduction uses the local v2 Main files and v3 candidate checkpoints. Their original run instructions describe how to regenerate them and the manifests record their hashes.

[Gates](promotion_gate.json) · [v3 diagnosis](diagnosis_v3_r4.json) · [Training](training_summary.json) · [Native cohorts](native_summary.json) · [Paired metrics](paired_summary.json) · [R4 audit](transition_audit.json) · [v4 affine audit](affine_audit_v4_r4.json) · [Parity](trained_parity.json) · [Topology](topology_audit.json) · [Timing](arm64_timing_summary.json) · [Recruited timing](arm64_recruited_timing_summary.json)
