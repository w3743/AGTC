# diff_routing_v8 | End-to-end retrained floored MGU

**8/10 promotion gates passed. The promotion gate remains closed.**

![Paired quality, return errors and ARM64 timing](diff_routing_v8_results.png)

| Model | Nominal recall / RMSE | Strict OOD recall / RMSE | Streams 0–2 return | Streams 10–12 return |
| --- | --- | --- | --- | --- |
| Main_TopK_STE | 100.00% / 0.02009 | 88.22% / 0.04872 | 0.07941 | 0.07423 |
| RouteAB_v7_FlooredMGU | 100.00% / 0.01861 | 88.92% / 0.04365 | 0.09963 | 0.09051 |
| RouteAB_v8_Retrained | 100.00% / 0.01883 | 87.98% / 0.05085 | 0.07820 | 0.06923 |

| Promotion gate | Result |
| --- | --- |
| Exact v2 paired data and MAC spread ≤5% | Pass |
| Exact Entmax, ≥98% native ≤2 and reach 15/15 | Pass |
| Nominal recall and RMSE | Pass |
| Strict no-curriculum OOD recall and RMSE | Miss |
| Both suites grew to 32 and froze 5/5 covered groups | Pass |
| Early-return RMSE in both suites | Pass |
| Absolute state ≤1 under stress and on R4 early returns | Pass |
| ARM64 paired p50 and p99 on both APIs | Miss |
| FP32 parity <1e-5 on all 15 cases per API | Pass |
| 4,096-draw Holm audit and both 3/3 dissociations | Pass |

Exact paired quality limits were 0.02009000 nominal RMSE, 88.22077766% OOD recall and 0.04872000 OOD RMSE. Early-return limits were 0.07941000 and 0.07422561. Each gate uses the stricter of the mission threshold and the exact paired Main result.

## Seed 1 activation screen

Each candidate ran the first 128 AdamW steps of the 640-step schedule with the same initialization, batch order and floor 0.55. The screen took 130.8 seconds including builds, dataset and native evaluation. The Main row uses the complete archived fit.

| Activation | Nominal recall / RMSE | Strict OOD recall / RMSE | Stream 1 early return | R4 wrong-group base-head RMSE | Fit seconds |
| --- | --- | --- | --- | --- | --- |
| main | 100.00% / 0.02069 | 84.62% / 0.04693 | 0.06532 | 0.25506 | Reused |
| tanh | 100.00% / 0.02703 | 86.01% / 0.05487 | 0.07201 | 0.19863 | 44.2 |
| softsign | 100.00% / 0.02770 | 87.41% / 0.04765 | 0.08600 | 0.39873 | 44.4 |

Both activations missed at least one screen quality target. The predeclared rule selected **tanh**. Lowest Stream 1 mean early-return RMSE among candidates meeting the nominal and strict OOD targets, or among both if neither qualifies. Lower OOD RMSE breaks a tie. Stream 1 and Seed 1 quality overlap the formal protocol. Streams 10–12 were held out from selection.

## Stage 0 and lifetime

The three formal fits started from seed-specific initialization with tanh in the recurrence. The fast gate uses `0.55 + 0.45 × sigmoid(z)` from the first optimizer step. Slow modulation uses the raw sigmoid. Recruited fast columns subtract the prototype shift in the gate input. Every drive projection receives the full effective input. Exact Entmax-1.5 scores all 15 original fast columns, with a cap of two active fast columns in native inference. The convex delta update clips FP32 state to [−1, 1] and has zero explicit `expm1` calls. The MAC tally counts one multiply-add per active fast gate for the floor.

The fits used 3,072 nominal episodes per seed, 640 AdamW steps, batch 24, 10% dropout and zero OOD curriculum. All three dataset and batch-order hashes matched v2. The archived Main weights and curves matched their recorded hashes and all 30 paired native Main cohorts replayed exactly. The selected screen curve and the fresh formal Seed 1 curve matched bit-for-bit over the first 128 logged steps.

Early return is the first 20% of each visit with learning disabled. Suite aggregates weight seeds and regimes equally. OOD aggregates weight seeds and faults equally.

| Model | Seed | Nominal RMSE | OOD recall / RMSE | Streams 0–2 | Streams 10–12 | Bit-exact covered groups |
| --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | 0 | 0.01959 | 89.44% / 0.04615 | 0.09841 | 0.09932 | 5/5 · 5/5 |
| Main_TopK_STE | 1 | 0.02069 | 84.62% / 0.04693 | 0.06532 | 0.05786 | 5/5 · 5/5 |
| Main_TopK_STE | 2 | 0.02000 | 90.61% / 0.05309 | 0.07451 | 0.06550 | 5/5 · 5/5 |
| RouteAB_v8_Retrained | 0 | 0.01828 | 89.91% / 0.04724 | 0.07921 | 0.06532 | 5/5 · 5/5 |
| RouteAB_v8_Retrained | 1 | 0.01941 | 85.08% / 0.05124 | 0.08978 | 0.08235 | 5/5 · 5/5 |
| RouteAB_v8_Retrained | 2 | 0.01879 | 88.97% / 0.05408 | 0.06560 | 0.06001 | 5/5 · 5/5 |

| Strict OOD cohort | Main recall / RMSE | v8 recall / RMSE |
| --- | --- | --- |
| Glare | 100.00% / 0.04982 | 100.00% / 0.05230 |
| Mud | 67.24% / 0.05734 | 66.06% / 0.05964 |
| Freeze | 97.43% / 0.03901 | 97.90% / 0.04063 |

## Seed 1 recruited fast-weight control

At recruitment, native code checks bit equality of drive, edges, gate and rate for the three fast templates in each new bank. The control swaps those parameters for the Seed 1 v5 templates before the first use of each bank. Both arms share the v8 group 0, router, slow weights, frozen Stage-0 head and runtime. Each arm fits its lifetime readouts on the same stream.

| Stream | Arm | Wrong ticks | Wrong-group RMSE | Wrong-group base-head RMSE | R4 return | Suite return | v8 copies / v5 swaps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | main | 39 | 0.21737 | 0.25506 | 0.07492 | 0.06532 | — |
| 1 | v7 | 39 | 0.48497 | 0.65443 | 0.14073 | — | — |
| 1 | v8_exact | 39 | 0.34794 | 0.46278 | 0.11949 | 0.08978 | 12 / 0 |
| 1 | v8_v5_fast_donor | 39 | 0.33244 | 0.44591 | 0.12319 | 0.09148 | 12 / 12 |
| 11 | main | 39 | 0.26971 | 0.25551 | 0.07267 | 0.05786 | — |
| 11 | v7 | 39 | 0.52487 | 0.69025 | 0.13014 | — | — |
| 11 | v8_exact | 39 | 0.38013 | 0.47382 | 0.11348 | 0.08235 | 12 / 0 |
| 11 | v8_v5_fast_donor | 39 | 0.35704 | 0.45656 | 0.11204 | 0.08334 | 12 / 12 |

Wrong-group base-head RMSE with exact v8 copies exceeded paired Main on 2/2 streams. The v5-donor arm isolates the effect of recruited fast weights from changes shared across the retrained v8 backbone and activation.

## Routing, stress, parity and topology

Maximum paired MAC spread was 3.227%. Minimum native support ≤2 was 99.311% in training and 99.200% across runtime cohorts. Minimum reach was 15/15 in training and 15/15 in runtime. The full-dimensional, support-boundary and delayed-path gradchecks completed with zero STE. Extreme-stress peak absolute state was 1.000000000. Peak R4 early-return absolute state was 0.999371469.

| API | FP32 cases <1e-5 | Max absolute trace error |
| --- | --- | --- |
| step | 15/15 | 1.311e-06 |
| step_and_learn | 15/15 | 5.245e-06 |

| Model | Holm p ≤ .05 | Nominal dissociation | Glare dissociation |
| --- | --- | --- | --- |
| Main_TopK_STE | 6/6 | 3/3 | 3/3 |
| RouteAB_v8_Retrained | 3/6 | 3/3 | 3/3 |

The topology audit used 4,096 permutation draws per test, Holm correction across 12 tests and 12 degree-preserving rewire draws per seed and condition.

## N1X ARM64 C++20 latency

| Model | API | 16 | 20 | 24 | 28 | 32 | Across capacities |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | step | 4.15 / 9.65 | 4.10 / 10.20 | 4.10 / 10.55 | 4.10 / 10.05 | 4.20 / 9.15 | 4.10 / 9.80 |
| Main_TopK_STE | step_and_learn | 4.20 / 9.00 | 4.20 / 9.40 | 4.20 / 10.75 | 4.20 / 9.35 | 4.20 / 10.80 | 4.20 / 9.35 |
| RouteAB_v8_Retrained | step | 4.30 / 10.20 | 4.25 / 10.90 | 4.30 / 10.40 | 4.30 / 9.25 | 4.20 / 12.20 | 4.30 / 10.70 |
| RouteAB_v8_Retrained | step_and_learn | 4.30 / 9.90 | 4.30 / 9.25 | 4.30 / 12.05 | 4.30 / 10.45 | 4.30 / 9.95 | 4.30 / 10.00 |

Values are p50 / p99 in µs, pinned to CPU 5 with GCC 15.2.0 and `-std=c++20 -O3 -march=native -ffp-contract=off -DDIFF_ROUTING_V8=1`. Two shuffled sweeps ran 49,152 timed calls per seed, capacity and API after three 4,096-call warmups per cell. Timing uses group 0 at each resident capacity. The gate uses medians of cell quantiles, paired wins or ties, ≤1.05× Main and p99 ≤11.5 µs. The timing JSON retains CPU and guest telemetry, percentile cells, raw sample hashes and observed maxima. The guest exposed GPU and memory telemetry. CPU temperature and frequency were unavailable.

Candidate/Main aggregate p99 ratios were 1.092× for `step()` and 1.070× for `step_and_learn()`.

## Reproduction and deployment scope

Training source commit `c1a5ebcd6aaf7c2f21adcab87ca23d7243f35fbf` and measurement commit `c1a5ebcd6aaf7c2f21adcab87ca23d7243f35fbf`. Formal candidate fit times averaged 205.5 seconds per seed. Run locally from the N1X worktree with the archived v2 Main and v5 Seed 1 files in their ignored raw directories.

    PY=/opt/agtc-brain-cuda/bin/python
    $PY diff_routing_v8_train.py --screen
    $PY diff_routing_v8_train.py
    $PY diff_routing_v8_tests.py --trained --skip-build
    $PY diff_routing_v8_evaluate.py --core 5
    $PY diff_routing_v8_report.py

**Offline local N1X WSL2 desktop ARM64 research benchmark. RK3588 real-board validation is pending.** Python and PyTorch serve the offline training and reference. Native inference and online learning use C++20. Vehicle workload, control deadline, long-duration thermal and power behavior and worst-case runtime remain pending.

[Decisions](promotion_gate.json) · [Seed 1 screen](screen_summary.json) · [Training](training_summary.json) · [Paired quality](paired_summary.json) · [Native cohorts](native_summary.json) · [Transitions](transition_audit.json) · [Recruitment control](recruitment_audit.json) · [Parity and stress](trained_parity.json) · [Topology](topology_audit.json) · [ARM64 latency](arm64_timing_summary.json)
