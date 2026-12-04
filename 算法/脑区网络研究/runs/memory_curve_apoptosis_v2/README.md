# FreeTopo MemoryCurve v2

The original rare expert received three verified boosts and survived the final rare visit in all six F2/F3 runs. Wrong-regime boosts on obsolete banks fell from 46 to 0. Strict OOD and Adv I/II F3 matched the `None` quality results with zero Adv deaths or evictions. RouteAB showed a recall/RMSE trade-off on streams 0–2. The ARM64 p95 overhead exceeded the inherited 0.20 µs budget in three cells.

![MemoryCurve v2 trajectories, paired quality benchmarks, and pinned ARM64 latency](memory_curve_apoptosis_v2_results.png)

## Policy and pairing

`ApoptosisPolicy::MemoryCurve` opts into v2 through `Runtime::configure_apoptosis` before streaming. The runtime remains a single C++20 header with standard-library dependencies. The configuration and learned state are outside the `.ftbin` v1 format. The same SHA-256-verified checkpoints and stream fingerprints matched the historical v1 cases in A (6), B (6), and C (18). The replay uses the original v1 Suite A world and schedules directly. Simulator regime labels enter scoring and tracing only. [Build and input hashes](manifest.json)

| Mechanism | v1 | v2 |
| --- | --- | --- |
| Spacing | 16 selections, weighted by routing margin and innovation | 16 consecutive matches with the selected bank, plus a completed matched write inside the streak. Dynamics-only routing uses innovation distance below 0.65 as evidence. |
| Pressure victim | Minimum \(R\) | Minimum \(R(S/S_{\rm cons})^2\), lower slot wins ties. The current winner and bank 0 are protected. |
| Probation \(S\), death \(R\) | 800, 0.15 | 800, 0.15 |
| Consolidated \(S\), death \(R\) | 5,600, 0.15 | 12,000, 0.10 |
| Spacing \(\alpha\), exponent \(\gamma\), cap \(S_{\max}\) | 2, 2, 64,000 | 3, 2, 128,000 |

With \(R=S/(S+d)\), the strict death threshold is crossed after about 4,533 idle ticks in probation and 108,000 when consolidated. At full match quality, the gain \(S[1+3(1-R)^2]\) gives a 2.56× stability multiplier after a 31k gap and up to 3.43× near the consolidated horizon. These settings, the 256-tick minimum gap, the 16-tick confirmation length, and the 64-tick feedback/8,400-tick acquisition limits were fixed before replay and used in every suite. Lifecycle arithmetic uses FP32 division and multiplication.

Confirmation requires a cue match of at least 0.70 and innovation distance at most 1.12 in joint routing. Cue-only routing uses the same cue threshold. A mismatch, novelty alarm or open acquisition blocks or clears the candidate. Idle age is retained through a failed streak. Generation-checked physical deliveries can strengthen the quality of an eligible streak. Retirement occurs after a routing handoff so the selected bank completes its output. Recycled slots increment their generation and clear their learner and working state.

## A · Nine continuous regimes

Recall / physical RMSE, macro-averaged over visits and seeds. The first acquisition includes all nine regimes. The early final metrics score the first 20% of the feedback-free visits.

| Tier | Policy | First acquisition | Early final tour | Early rare visit |
| --- | --- | ---: | ---: | ---: |
| F2 | None | 44.53% / 0.07258 | 41.88% / 0.07767 | 100.00% / 0.02658 |
| F2 | NaiveTTL-Short | 78.08% / 0.04346 | 20.67% / 0.08876 | 9.09% / 0.07264 |
| F2 | NaiveTTL-Long | 79.90% / 0.04513 | 71.52% / 0.05197 | 33.33% / 0.05072 |
| F2 | MemoryCurve-v1 | 82.13% / 0.04063 | 66.67% / 0.05608 | 33.33% / 0.06013 |
| F2 | **MemoryCurve-v2** | **82.13% / 0.04055** | **80.61% / 0.04403** | **100.00% / 0.02685** |
| F3 | None | 41.94% / 0.07519 | 41.88% / 0.08145 | 93.94% / 0.02687 |
| F3 | NaiveTTL-Short | 72.85% / 0.04515 | 23.70% / 0.09026 | 15.15% / 0.07239 |
| F3 | NaiveTTL-Long | 74.14% / 0.04717 | 68.48% / 0.05374 | 33.33% / 0.05323 |
| F3 | MemoryCurve-v1 | 76.02% / 0.04216 | 62.42% / 0.05891 | 33.33% / 0.06229 |
| F3 | **MemoryCurve-v2** | **76.02% / 0.04206** | **71.52% / 0.04909** | **93.94% / 0.02707** |

| Lifecycle metric across six runs | v1 → v2 |
| --- | ---: |
| Original rare generation survived the final rare visit | 0/6 → 6/6 |
| Wrong-regime boosts on generations recruited in obsolete regimes 2–5 | 46 → 0 |
| All boosts during a different simulator regime from recruitment | 72 → 2 |
| Natural deaths / pressure evictions | 18 / 32 → 15 / 37 |
| All spacing boosts | 108 → 41 |

In F3 seed 0 the rare generation rose from \(S=12{,}000\) to 25,222 at tick 53,037. At tick 99,529 pressure retired the unboosted regime-4 bank. The rare generation reached \(S=69{,}871\) on the final visit. All four obsolete generations in that trace reached the consolidated floor and stayed at 12,000 until eviction. The two remaining regime-label discrepancies both boosted a recurring regime-8 bank three ticks after a switch to regime 6 in seed 0 (F2 and F3). The causal gate still saw agreement at that boundary, which is consistent with cue and innovation carryover. The obsolete-bank result covers this fixture and the tested seeds. [Per-generation events and paired scores](quality_summary.json) · Per-visit recall and RMSE (archived at commit `e11f7f4e` / local `raw/`)

## A+ · Ultra-long dormancy

The fixed v2 policy ran two dynamics-only fixture arms with two live slots, including bank 0. An unboosted consolidated bank died at idle tick **108,001** with \(R=0.09999917\) in 3/3 seeds. A verified 105,000-tick return started at \(R=0.10256\) and raised \(S\) from 12,000 to 40,994. The rehearsed bank survived the same **120,001-tick** dormancy in 3/3 seeds with \(R=0.25463\). Both arms had zero pressure evictions. [Dormancy audit](dormancy_audit.json)

## B · RouteAB transfer

| Policy | Early return on streams 0–2 | Early return on streams 10–12 |
| --- | ---: | ---: |
| None | 69.54% / 0.17924 | 75.40% / 0.15209 |
| NaiveTTL-Short | 31.98% / 0.28425 | 32.58% / 0.29334 |
| NaiveTTL-Long | 74.79% / 0.14806 | 73.08% / 0.14377 |
| MemoryCurve-v1 | 72.93% / 0.16416 | 73.08% / 0.14377 |
| **MemoryCurve-v2** | **76.26% / 0.17445** | **73.08% / 0.14305** |

Against v1, v2 gained 3.33 percentage points on streams 0–2 while RMSE worsened by 0.01029. On streams 10–12, recall held and RMSE improved by 0.00073. That cohort still trails `None` by 2.32 recall points. Both v2 cohorts recorded two pressure evictions. Per-stream audit (archived at commit `e11f7f4e` / local `raw/`).

## C · Published core gates

| Gate | None from the current header | v1 → v2 | Result |
| --- | ---: | ---: | --- |
| Strict OOD ≥88% and RMSE ≤0.048 | 88.84% / 0.04355 | 88.84% / 0.04355 → 88.84% / 0.04355 | Pass |
| Adv I F3 ≥90% | 93.20% / 0.02319 | 66.06% / 0.03915 → 93.20% / 0.02319 | Pass |
| Adv II F3 ≥84% | 86.64% / 0.03926 | 63.18% / 0.05531 → 86.64% / 0.03926 | Pass |
| Adv natural deaths, I / II | 0 / 0 | 5 / 5 → 0 / 0 | Pass |
| Adv pressure evictions, I / II | 0 / 0 | 0 / 0 → 0 / 0 | Pass |

The `None` replay was byte-identical to `f8205b78` on 1,185,037 ticks across core and RouteAB, including all ten outputs, features, routes, selected groups and legacy counters. All three Stage-0 checkpoints loaded directly. [Exact trace hashes](systems_audit.json)

## D · Systems and pinned ARM64 latency

| Gate | Result | Evidence |
| --- | --- | --- |
| Build flags | Pass | GCC 15.2 compiled the experiment, original baseline and compatibility binaries with `-std=c++20 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror`. |
| Same-tick output continuity | Pass | 130/130 natural deaths across A, A+, B and C, including 20 v2 deaths. All outputs matched a counterfactual with natural retirement suppressed, with maximum jump exactly 0.0. |
| Delayed generations | Pass | 12/12 stale-generation tickets rejected in dead and recycled slots. Reuse controls matched outputs, states and portfolio bytes. |
| Bank 0 immortality | Pass | 120,001 idle ticks per seed, pinned state and portfolio preserved in all three seeds. |
| Spacing rejection and ordering | Pass | Continuous stay, one-tick glitch, wrong cue and wrong innovation fallback added zero boost. A stale cue alone and open acquisition also blocked confirmation. Early and near-death recalls added 3,240.13 and 29,157.30 stability respectively. |
| Weighted eviction | Pass | Across three seeds, probation went first. The rehearsed 2× expert survived the next eviction despite lower raw \(R\) than the one-shot victim. |
| Full A+B allocation | Pass | Zero wrapped calls in 6,117,836 runtime calls across 48 replays, including positive detection of all six allocation probes. |
| NumPy lifecycle parity | Pass | Exact per-tick integer state, death ticks and FP32 values on 12,000 scripted ticks per arm (v2 and TTL). v2 covered 51 natural deaths, including 14 consolidated, 126 pressure evictions and 42 boosts. |
| ARM64 p50 and p99 overhead ≤0.20 µs | Pass | Largest paired increases were +0.10 µs at p50 and +0.20 µs at p99. |
| ARM64 p50, p95 and p99 overhead ≤0.20 µs | **Fail** | p95 increased by up to +1.60 µs. |

The native benchmark used WSL2 ARM64 on the RTX Spark N1X host, pinned to vCPU 5. Four shuffled sweeps across three seeds included 8,192 warm-up calls per cell and 196,608 timed calls per arm, API and live capacity. Both arms had matched capacity and inputs, chose bank 0, and ran physical feedback every tick in `step_and_learn`. This is a steady-load CPU timing baseline. The other suites exercised eviction, death, and boost correctness. The runtime reserves 220,680 bytes, 8 more than v1. The timer-pair median was 0.20 µs, peak process RSS was 44,992 KiB, and WSL exposed no per-core frequency or thermal sensors. Sample maxima include scheduling and measurement cost.

Values are p50 / p95 / p99 / maximum wall time in µs.

| Live columns | API | None | MemoryCurve-v2 |
| ---: | --- | ---: | ---: |
| 16 | `step` | 3.9 / 6.8 / 8.1 / 1,452.9 | 3.9 / 5.6 / 8.1 / 3,352.4 |
| 16 | `step_and_learn` | 4.1 / 8.1 / 8.6 / 387.6 | 4.1 / 7.7 / 8.4 / 2,208.7 |
| 20 | `step` | 3.9 / 7.7 / 8.1 / 1,150.8 | 4.0 / 5.9 / 8.1 / 1,931.9 |
| 20 | `step_and_learn` | 4.1 / 7.3 / 8.4 / 1,111.0 | 4.1 / 8.1 / 8.5 / 239.1 |
| 24 | `step` | 4.0 / 5.9 / 8.1 / 504.4 | 4.0 / 5.9 / 8.1 / 334.6 |
| 24 | `step_and_learn` | 4.1 / 7.1 / 8.6 / 407.8 | 4.1 / 7.1 / 8.4 / 258.3 |
| 28 | `step` | 4.0 / 6.4 / 8.1 / 465.7 | 4.0 / 6.0 / 8.2 / 908.2 |
| 28 | `step_and_learn` | 4.1 / 6.2 / 8.4 / 931.9 | 4.1 / 7.0 / 8.5 / 250.3 |
| 32 | `step` | 4.0 / 6.8 / 8.1 / 285.1 | 4.0 / 6.8 / 8.2 / 453.3 |
| 32 | `step_and_learn` | 4.1 / 5.8 / 8.4 / 2,963.7 | 4.1 / 7.4 / 8.6 / 261.7 |

[Machine-readable gates](gates.json) · [Systems audit](systems_audit.json) · Timing cells and raw digest (archived at commit `e11f7f4e` / local `raw/`)

## Reproduction

Run from the research root in WSL2 ARM64.

```bash
/opt/agtc-brain-cuda/bin/python runs/memory_curve_apoptosis_v2/run.py --core 5
/opt/agtc-brain-cuda/bin/python runs/memory_curve_apoptosis_v2/plot.py
```

The ignored `raw/` directory holds the binaries, per-tick Suite A bank trajectories, original and current byte traces, Python parity inputs and raw timing samples. `--summarize-only` regenerates the committed summaries from those files. The historical figures and artifacts are retained at `e11f7f4e`. [MemoryCurve v1 experiment](../memory_curve_apoptosis_v1/README.md)

## AGENTS.md · RK3588 acceptance pending

All quality, lifecycle, and latency evidence is offline. The RK3588 build, runtime integration, actual sensor and feedback contracts, control period and deadline, and latency, jitter, throughput, resource, power and temperature budgets remain pending on the target. Target qualification requires paired nominal, peak, sustained, fault and recovery loads with build provenance, raw data and operating conditions recorded. Worst-case execution bounds and the independent vehicle protection path remain unverified. The WSL2 sweep leaves the broader tail gate open, and vehicle acceptance remains pending.
