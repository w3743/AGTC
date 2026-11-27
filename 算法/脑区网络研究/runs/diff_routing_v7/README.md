# diff_routing_v7 | Positive fast-gate floor

**9/10 promotion gates passed. Promotion gate remains closed.**

![Quality, transitions and ARM64 latency](diff_routing_v7_results.png)

| Model | Nominal recall / RMSE | Strict OOD recall / RMSE | Original return | Independent return |
| --- | --- | --- | --- | --- |
| Main_TopK_STE | 100.00% / 0.02009 | 88.22% / 0.04872 | 0.07941 | 0.07423 |
| RouteAB_v7_FlooredMGU | 100.00% / 0.01861 | 88.92% / 0.04365 | 0.09963 | 0.09051 |

Strict OOD RMSE reduction versus paired Main was 10.42%. The original and independent early-return RMSE limits were 0.07941000 and 0.07422561.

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

## Floor selection

The fast modulation is 0.45 + 0.55 × sigmoid(z), with the same slow gate, exact Entmax-1.5 router, gate-only prototype centering and convex softsign recurrence as v6. All fast columns use the floor, including group 0. The ordinary route exposure and learned rate still multiply this modulation. The affine map adds a scalar multiply and add per active fast gate, counted as one MAC in the audit. It adds zero projection or recurrent-edge MACs and zero exponentials.

The screen used frozen Seed 0 weights on Streams 0 and 1. It prioritized floors that matched or beat Seed 0 Main in nominal and OOD quality, then minimized mean early-return RMSE. The selected floor was 0.45. The original formal suite overlaps the screen. Streams 10–12 were held out from floor selection.

| Floor % | Nominal RMSE | OOD recall / RMSE | Mean return RMSE | R4 S0 wrong | R4 S0 correct | R4 S1 wrong | R4 S1 correct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (v6) | 0.01895 | 89.67% / 0.03973 | 0.09487 | 0.38691 | 0.10979 | 0.21241 | 0.08468 |
| main | 0.01959 | 89.44% / 0.04615 | 0.09378 | 0.25420 | 0.10364 | 0.47293 | 0.10388 |
| 30 | 0.01826 | 89.91% / 0.03953 | 0.09055 | 0.38654 | 0.10657 | 0.20585 | 0.08344 |
| 35 | 0.01816 | 89.91% / 0.03950 | 0.09013 | 0.38649 | 0.10632 | 0.20487 | 0.08327 |
| 45 | 0.01796 | 89.91% / 0.03946 | 0.08942 | 0.38641 | 0.10595 | 0.20300 | 0.08294 |

## Lifetime and R4 transition audit

The two lifetime suites use Streams 0–2 and 10–12, with paired weights from Seeds 0–2. Early return is the first 20% of each visit, with online learning disabled. Aggregation weights seeds and applicable regimes or faults equally.

| Floor % | Original return RMSE | Independent return RMSE |
| --- | --- | --- |
| 30 | 0.10104 (Miss) | 0.09158 (Miss) |
| 35 | 0.10050 (Miss) | 0.09116 (Miss) |
| 45 | 0.09963 (Miss) | 0.09051 (Miss) |

The sensitivity replays used the same frozen checkpoints after the formal floor selection. The full quality, parity, topology and timing run uses the selected floor.

| Model | Seed | Original return | Independent return | Bit-exact groups (original / independent) |
| --- | --- | --- | --- | --- |
| Main_TopK_STE | 0 | 0.09841 | 0.09932 | 5/5 · 5/5 |
| Main_TopK_STE | 1 | 0.06532 | 0.05786 | 5/5 · 5/5 |
| Main_TopK_STE | 2 | 0.07451 | 0.06550 | 5/5 · 5/5 |
| RouteAB_v7_FlooredMGU | 0 | 0.10089 | 0.09101 | 5/5 · 5/5 |
| RouteAB_v7_FlooredMGU | 1 | 0.10534 | 0.09928 | 5/5 · 5/5 |
| RouteAB_v7_FlooredMGU | 2 | 0.09268 | 0.08125 | 5/5 · 5/5 |

| Stream | Model | Wrong ticks | First correct tick | Early RMSE | Wrong-group RMSE | Correct-group RMSE | Wrong-group base-head RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Main_TopK_STE | 34 | 34 | 0.11032 | 0.25420 | 0.10364 | 0.23524 |
| 0 | RouteAB_v7_FlooredMGU | 34 | 34 | 0.12202 | 0.38641 | 0.10595 | 0.37782 |
| 0 | RouteAB_v6_GateCentered | 34 | 34 | 0.12531 | 0.38691 | 0.10979 | 0.37815 |
| 1 | Main_TopK_STE | 39 | 39 | 0.07492 | 0.21737 | 0.06559 | 0.25506 |
| 1 | RouteAB_v7_FlooredMGU | 39 | 39 | 0.14073 | 0.48497 | 0.11410 | 0.65443 |
| 1 | RouteAB_v6_GateCentered | 39 | 39 | 0.21724 | 1.05166 | 0.11764 | 0.92873 |
| 2 | Main_TopK_STE | 51 | 51 | 0.09681 | 0.25301 | 0.08464 | 0.42161 |
| 2 | RouteAB_v7_FlooredMGU | 51 | 51 | 0.10556 | 0.32238 | 0.08598 | 0.52362 |
| 2 | RouteAB_v6_GateCentered | 51 | 51 | 0.16654 | 0.71627 | 0.09012 | 0.71160 |
| 10 | Main_TopK_STE | 71 | 71 | 0.11964 | 0.27967 | 0.10376 | 0.16062 |
| 10 | RouteAB_v7_FlooredMGU | 71 | 71 | 0.09053 | 0.27376 | 0.06700 | 0.26025 |
| 10 | RouteAB_v6_GateCentered | 71 | 71 | 0.09275 | 0.27799 | 0.06921 | 0.26065 |
| 11 | Main_TopK_STE | 39 | 39 | 0.07267 | 0.26971 | 0.05800 | 0.25551 |
| 11 | RouteAB_v7_FlooredMGU | 39 | 39 | 0.13014 | 0.52487 | 0.09794 | 0.69025 |
| 11 | RouteAB_v6_GateCentered | 39 | 39 | 0.19350 | 1.00507 | 0.09905 | 0.93344 |
| 12 | Main_TopK_STE | 72 | 72 | 0.07796 | 0.22461 | 0.05984 | 0.22147 |
| 12 | RouteAB_v7_FlooredMGU | 72 | 72 | 0.09950 | 0.29315 | 0.07497 | 0.30635 |
| 12 | RouteAB_v6_GateCentered | 72 | 72 | 0.13628 | 0.49568 | 0.07606 | 0.44284 |

The first correct-group tick matched v6 in all six R4 streams.

The frozen Stage-0 head is evaluated on each run’s actual recurrent features. The v6 control reproduced all 30 historical tour visits with additional low-tail counts.

| Arm | Group selection | Recruited fast-gate samples | Raw sigmoid ≤.05 | Raw sigmoid ≥.95 | Effective modulation range |
| --- | --- | --- | --- | --- | --- |
| v6 | wrong | 1570 | 12.29% | 34.71% | 0.00018969–0.999992 |
| v6 | correct | 61084 | 0.00% | 0.97% | 0.193423–0.982956 |
| v7 | wrong | 1570 | 12.29% | 34.71% | 0.450104–0.999996 |
| v7 | correct | 61084 | 0.00% | 0.97% | 0.556383–0.990626 |

The v6 wrong-group tail rate combines 12.29% low tails and 34.71% high tails. The floor bounds the active fast modulation before multiplication by rate and route exposure. Inactive columns still retain their state.

## Routing, stress, topology and FP32

Maximum paired MAC spread was 3.23%. Native support ≤2 reached at least 99.311% at training time and 99.200% in runtime cohorts. With 15/15 minimum fast-column reachability, the full-dimensional, boundary and delayed-path Entmax gradient checks passed with zero STE. Peak absolute state under stress was 0.999995291.

| Model | Holm p ≤ .05 | Nominal dissociation | Glare dissociation |
| --- | --- | --- | --- |
| Main_TopK_STE | 6/6 | 3/3 | 3/3 |
| RouteAB_v7_FlooredMGU | 5/6 | 3/3 | 3/3 |

The topology audit used 4,096 permutation draws per test, Holm correction across 12 tests, and 12 degree-preserving rewire draws per seed and condition.

| API | FP32 cases <1e-5 | Maximum absolute error |
| --- | --- | --- |
| step | 15/15 | 8.345e-07 |
| step_and_learn | 15/15 | 5.245e-06 |

## N1X ARM64 C++20 latency

| Model | API | 16 | 20 | 24 | 28 | 32 | Across capacities |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main_TopK_STE | step | 4.20 / 9.20 | 4.20 / 9.80 | 4.20 / 11.35 | 4.15 / 10.75 | 4.20 / 11.45 | 4.20 / 11.15 |
| Main_TopK_STE | step_and_learn | 4.20 / 9.85 | 4.20 / 9.35 | 4.20 / 10.50 | 4.20 / 10.65 | 4.20 / 9.75 | 4.20 / 9.75 |
| RouteAB_v7_FlooredMGU | step | 3.80 / 9.10 | 3.80 / 7.85 | 3.80 / 8.10 | 3.80 / 8.35 | 3.80 / 8.85 | 3.80 / 8.30 |
| RouteAB_v7_FlooredMGU | step_and_learn | 3.90 / 9.25 | 3.90 / 9.45 | 3.90 / 9.45 | 3.90 / 8.55 | 3.90 / 8.80 | 3.90 / 9.30 |

Values are p50 / p99 in µs on CPU 5, GCC 15.2.0 with `-std=c++20 -O3 -march=native -ffp-contract=off -DDIFF_ROUTING_V7=45`. Each seed, capacity, API and sweep has 49,152 timed calls after three 4,096-call warmups. The two shuffled sweeps exercise group 0 at each resident capacity. The gate uses medians of the cell quantiles, paired wins or ties on both quantiles, ≤1.05× paired Main and p99 ≤11.5 µs. WSL2 telemetry includes GPU and guest memory snapshots. CPU temperature and frequency were unavailable inside the guest.

## Reproduction and deployment scope

Runner source commit `95812c5d0aefbcd665726267bc2cc6386315f2e7`. Checkpoints were reused from v5 evidence `602218e3665f5468eaa8fa2d46fca9a494ca6608`, including the exact v2 Main checkpoints. Stage 0 used 3,072 nominal episodes per seed, 640 AdamW steps, 10% dropout and zero OOD curriculum. Dataset and batch-order hashes matched v2. All 30 paired Main native cohorts matched v2.

**Offline local N1X WSL2 ARM64 research benchmark. RK3588 real-board validation is pending.** Python/PyTorch is the offline graph and reference. Native inference and online learning use C++20. Vehicle workload, deadline, sustained thermal and power measurements and worst-case latency remain pending.

From the N1X worktree, with the ignored v5 checkpoints available.

    PY=/opt/agtc-brain-cuda/bin/python
    $PY diff_routing_v7_evaluate.py --diagnostic
    $PY diff_routing_v7_evaluate.py --prepare
    $PY diff_routing_v7_tests.py --trained --skip-build
    $PY diff_routing_v7_evaluate.py --core 5
    $PY diff_routing_v7_report.py

[Gate decisions](promotion_gate.json) · [Floor screen](diagnostic_summary.json) · [Checkpoint provenance](training_summary.json) · [Paired metrics](paired_summary.json) · [Native cohorts](native_summary.json) · [R4 transitions](transition_audit.json) · [Gate mechanism](mechanism_audit.json) · [FP32 parity](trained_parity.json) · [Topology](topology_audit.json) · [Latency](arm64_timing_summary.json)
