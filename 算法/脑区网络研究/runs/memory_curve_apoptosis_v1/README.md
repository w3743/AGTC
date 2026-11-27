# FreeTopo memory-curve apoptosis

**Research result.** The fixed MemoryCurve policy freed slots and improved first acquisition in the nine-regime stream. It lost the original rare expert before the final tour in every run and failed both published Adv F3 recall gates. The default reproduced v1.0.

![Retrievability and stability traces, paired quality comparisons, and pinned ARM64 timing](memory_curve_apoptosis_v1_results.png)

## Policy and controls

All arms used the same SHA-256-verified Stage-0 weights for seeds 0–2. Each policy saw the same ordered observations, target values, feedback masks, delays, and corruptions for a given seed and protocol. The experiment fingerprinted those inputs on replay. The runtime received 48-channel frames and causal deliveries. Suite A regime labels were used by the simulator and scorer.

| Policy | Fixed parameters used in every suite |
| --- | --- |
| None | v1.0, five slots, no retirement |
| NaiveTTL-Short | Death after 6,000 idle ticks, oldest eligible bank under pressure |
| NaiveTTL-Long | Death after 64,000 idle ticks, oldest eligible bank under pressure |
| MemoryCurve | Smin 1, probation 800, consolidation 5,600, maximum 64,000. Death threshold R = 0.15, α = 2, γ = 2. Minimum gap 256 ticks, 16 consecutive selections. Open acquisition protection requires accepted feedback within 64 ticks and age ≤8,400 ticks. |

The prior memory lifetimes at the death threshold are approximately 4,533 probationary idle ticks and 31,733 consolidated idle ticks. The TTL arms bracket the prior consolidated lifetime. Parameters were fixed before running the paired streams. MemoryCurve uses the v1.0 competition and novelty detector. It ranks pressure victims by minimum retrievability, breaking ties by lower slot index.

The first selection after a qualifying gap latches \(R=S/(S+\Delta t)\). The streak averages a routing margin scaled by physical-innovation agreement. A generation-matched physical delivery sourced within the streak can strengthen that tick’s quality using its stored prediction residual. A low residual can inform confirmation on a frozen bank without updating its learner. Losing selection clears the streak and retains idle age. Confirmation resets idle age and applies \(S\leftarrow\min(S_{\max}, S[1+\alpha (1-R)^2\bar q])\). The lifecycle uses FP32 division and multiplication. Bank 0 stays pinned. Retirement clears the slot and increments its generation, and reuse advances the generation again. The last generation is reserved for retirement to prevent wraparound reuse.

To opt in, load the usual v1 checkpoint, set `ApoptosisConfig::policy`, and call `Runtime::configure_apoptosis(config)` before streaming. A successful load resets streaming state and retains the configured policy. `allocated` and `columns()` report live capacity. Inspect `bank[g].active` across all five slots. `open_group == groups` means there is no open acquisition. Learned state, tickets and policy state are outside the `.ftbin` v1 format.

## A · Nine continuous regimes

The stream includes nominal, a rare recurring regime, four one-shot regimes, three late recurring regimes, and two 180-tick cue disturbances during nominal operation. State and RNG streams continue across boundaries. F2 supplies 20% of physical feedback and 50% of query labels with an eight-tick delay. F3 adds 10% corruption with incorrect labels and signed \(5\sigma\) physical outliers. The final tour gives zero feedback and visits the rare, three late recurring, and nominal regimes. Metrics macro-average visits and seeds. Recall is percent and RMSE uses simulator units.

| Tier | Policy | First acquisition, all nine | First 20% of final tour | First 20% of rare final visit |
| --- | --- | ---: | ---: | ---: |
| F2 | None | 44.53% / 0.07258 | 41.88% / 0.07767 | 100.00% / 0.02658 |
| F2 | NaiveTTL-Short | 78.08% / 0.04346 | 20.67% / 0.08876 | 9.09% / 0.07264 |
| F2 | NaiveTTL-Long | 79.90% / 0.04513 | 71.52% / 0.05197 | 33.33% / 0.05072 |
| F2 | MemoryCurve | **82.13% / 0.04063** | 66.67% / 0.05608 | 33.33% / 0.06013 |
| F3 | None | 41.94% / 0.07519 | 41.88% / 0.08145 | 93.94% / 0.02687 |
| F3 | NaiveTTL-Short | 72.85% / 0.04515 | 23.70% / 0.09026 | 15.15% / 0.07239 |
| F3 | NaiveTTL-Long | 74.14% / 0.04717 | **68.48% / 0.05374** | 33.33% / 0.05323 |
| F3 | MemoryCurve | **76.02% / 0.04216** | 62.42% / 0.05891 | 33.33% / 0.06229 |

The first rare return followed about 31,000 idle ticks and triggered a boost at \(R\approx0.153\) in all six MemoryCurve runs. In the plotted F3 seed, stability rose from 5,600 to 11,282. Pressure later removed the original expert at \(R\approx0.211\). Pressure removed it before the final tour in 6/6 runs. The fixture scheduled two acquisition returns and a final return. Only the first was consistently a near-threshold confirmed return of the original bank. Some later boosts occurred during other regimes. A consecutive causal routing decision can remain confidently wrong.

MemoryCurve logged 9 natural deaths and 16 pressure evictions per tier, with 53 F2 boosts and 55 F3 boosts. TTL-Long had 23 pressure evictions and zero natural deaths per tier. TTL-Short recorded 40 natural deaths per tier and finished every run with bank 0 alone. Each F3 seed admitted a probationary expert around the second cue disturbance that later died. F3 MemoryCurve trailed TTL-Long by 6.06 percentage points on the early final tour. Wider stream generalization remains unmeasured. [Per-visit metrics and lifecycle events](lifetime_audit.json)

## B · RouteAB transfer

This reused the published RouteAB world, shuffled return order, acquisition and tour lengths, and clean feedback. Streams 0–2 and 10–12 use the corresponding three original fit seeds. Early return is the first fifth of each feedback-free visit.

| Policy | Streams 0–2 | Streams 10–12 | Mean live slots 0–2 / 10–12 | Pressure evictions 0–2 / 10–12 |
| --- | ---: | ---: | ---: | ---: |
| None | 69.54% / 0.17924 | 75.40% / 0.15209 | 4.06 / 4.06 | 0 / 0 |
| NaiveTTL-Short | 31.98% / 0.28425 | 32.58% / 0.29334 | 2.52 / 2.30 | 0 / 0 |
| NaiveTTL-Long | **74.79% / 0.14806** | 73.08% / 0.14377 | 4.06 / 4.06 | 2 / 2 |
| MemoryCurve | 72.93% / 0.16416 | 73.08% / 0.14377 | 3.88 / 4.06 | 2 / 2 |

MemoryCurve gained 3.39 points on streams 0–2 and lost 2.32 on 10–12. RMSE improved on both. The published RouteAB v7/v8 recall was 94.84% and 93.59% for the two cohorts. Transfer recovery was partial. [Per-stream results and core replays](transfer_audit.json)

## C · Published core gates

| Policy | Strict OOD | Adv Suite I F3 | Adv Suite II F3 |
| --- | ---: | ---: | ---: |
| None | 88.84% / 0.04355 | 93.20% / 0.02319 | 86.64% / 0.03926 |
| MemoryCurve | 88.84% / 0.04355 | **66.06% / 0.03915** | **63.18% / 0.05531** |

The original header at `f8205b78` and the current default produced identical bytes for all checked outputs, features, routes and legacy counters on 1,185,037 ticks across the core and RouteAB streams. Strict OOD acquires only the pinned bank. In Adv I and II, MemoryCurve lost 27.14 and 23.45 recall points after 10 natural deaths across six runs, with zero pressure evictions. Several acquisition and tour absences exceed the unboosted 31.7k-tick lifetime. Immediate output continuity on a death tick coexists with later loss of recall when the missing regime returns. The 90% and 84% Adv gates both fail.

## D · Systems and timing

| Gate | Outcome |
| --- | --- |
| Same-tick death output | **Pass.** 130 natural deaths in Suites A and B. The counterfactual suppressed only natural retirement. All 10 FP32 outputs matched bit-for-bit at each tested death, with maximum difference exactly 0. |
| Delayed tickets | **Pass.** 12/12 attempts targeting old generations were rejected, covering dead and recycled slots over both policies and three seeds. Reuse controls had bit-exact output, working states and learned portfolio. Duplicate retries were stale. |
| Pinned expert | **Pass.** Bank 0 stayed active with \(R=1\), no idle aging, and byte-identical portfolio and working state during 105,001 idle ticks per seed. |
| Spacing and acquisition | **Pass.** Continuous stay and a one-tick glitch each added zero stability. \(R=0.69991\) added 144.084 and \(R=0.15001\) added 1,155.975 with verified quality. Fresh feedback protection, probation timeout, consolidation promotion, and pressure ranking across sparse slots passed on all three seeds. |
| Allocation | **Pass.** Zero wrapped allocator calls over 6,117,836 calls across all 48 Suite A and B cases. The probe covers C++ allocation and five linked C allocators, detects all six positive controls, and gates on runtime calls after loading. |
| Independent NumPy | **Pass.** 12,000 ticks per policy with independently computed admission, death, eviction, idle aging and confirmation. Active masks, death ticks and integer counters matched. Maximum FP32 discrepancy was \(4.92\times10^{-8}\) after decimal serialization. The fixture controls routing evidence. |
| ARM64 median/tail budget | **p50/p99 pass in the final sweep.** Maximum paired increases were 0.10 µs at p50 and p99. The p95 increase reached 1.80 µs and a prior full sweep reached +0.40 µs at p99. The broader tail budget was not demonstrated. |

The runtime reserves 220,672 bytes, 424 above v1.0, for all capacities. ARM64 timing used vCPU 5, four shuffled sweeps across seeds 0–2, 8,192 warm-up calls per cell and 196,608 timed calls per policy, API and capacity. Both policies routed to Bank 0 with equal inputs and live capacity. The learning workload supplied physical feedback on every tick. The benchmark covers steady operation with dormant, consolidated banks. Death, boost and recruitment events ran in the allocation and correctness workloads. Times are p50 / p95 / p99 / maximum wall time in µs.

| Columns | API | None | MemoryCurve |
| ---: | --- | ---: | ---: |
| 16 | `step` | 3.9 / 6.5 / 8.2 / 742.6 | 3.9 / 5 / 8.1 / 3,475.7 |
| 16 | `step_and_learn` | 4.1 / 5.6 / 8.5 / 736.8 | 4.1 / 5 / 8.4 / 3,004.2 |
| 20 | `step` | 3.9 / 5.9 / 8.2 / 1,443.5 | 4 / 6.1 / 8.1 / 403.4 |
| 20 | `step_and_learn` | 4.1 / 5.2 / 8.7 / 1,441.2 | 4.1 / 7 / 8.6 / 461.4 |
| 24 | `step` | 4 / 5.6 / 8.1 / 495.2 | 4 / 5 / 8 / 258.7 |
| 24 | `step_and_learn` | 4.1 / 5.6 / 8.5 / 808.8 | 4.1 / 5.9 / 8.4 / 1,656.1 |
| 28 | `step` | 4 / 6.8 / 8.2 / 387.7 | 4 / 5.5 / 8.1 / 3,275.6 |
| 28 | `step_and_learn` | 4.1 / 6.2 / 8.5 / 728.9 | 4.1 / 6.2 / 8.4 / 558.4 |
| 32 | `step` | 4 / 5.6 / 8.2 / 1,119.3 | 4 / 5.3 / 8.1 / 461.4 |
| 32 | `step_and_learn` | 4.1 / 6.1 / 8.4 / 1,254.4 | 4.1 / 6.1 / 8.5 / 372.6 |

The wall-clock results include WSL scheduling and measurement cost. WSL did not expose per-core frequency or CPU temperature, and this is a CPU-only run. Sample maxima do not establish a real-time upper bound. [Systems evidence](systems_audit.json) · [Timing cells and raw digest](timing_summary.json) · [Gates](gates.json)

## Reproduction

From the research root inside local Ubuntu 26.04 WSL2 ARM64:

```bash
/opt/agtc-brain-cuda/bin/python runs/memory_curve_apoptosis_v1/run.py --core 5
/opt/agtc-brain-cuda/bin/python runs/memory_curve_apoptosis_v1/plot.py
```

The runner compiles with `-std=c++20 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror`, validates the three checkpoints, runs all paired replays, and compares the `None` traces to the original header byte-for-byte. The ignored `raw/` directory holds the per-tick Suite A slot generations, \(R\), \(S\), slot counts and event counters, original and current byte traces, and raw timing samples. [Build, source, input and raw trace hashes](manifest.json) · [Compact paired scorecard](quality_summary.json)

## AGENTS.md · RK3588 acceptance pending

All validation and timing here are **offline WSL2 ARM64**. Deployment scope is the single C++20 header with standard-library dependencies. Host Python and NumPy generate and verify the offline evidence. RK3588 hardware, compiler configuration, clock and thermal conditions, build and weight provenance, sensor and feedback contracts, control period and deadline, tail latency, jitter, throughput, power and resource budgets remain to be established on the target.

The RK3588 gate requires paired nominal, peak, sustained, fault and recovery workloads with raw timing and operating conditions recorded. A defensible upper bound and verification of the independent vehicle protection path remain pending. The offline Adv recall failure is a research blocker for enabling MemoryCurve.
