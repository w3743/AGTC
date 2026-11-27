# EdgeSelfGen-Adv adversarial stress test

**The full adversarial result does not support promoting Scale as-is.** Its physical-statistics router has no regime signal in Suite I, and its slow column is predefined. With the joint router and the original warm-start roles, Adv reached **93.87% / 0.0249** under F3 in Suite I and **86.64% / 0.0373** in Suite II. The symmetric variant passed the directional lesion test in **2/3 nominal** and **2/3 glare** seeds for the global timescale extrema. Among columns active at least 5% of discovery ticks, it passed in **3/3** and **3/3**, respectively. [Architecture decision and gaps 1–2](../../ARCHITECTURE_DECISION.md)

Local ARM64 parity passed **150/150** primary API cases at **5.72e-06** maximum absolute FP32 error across the primary and symmetry cases. The Adv latency margins held in **3/4** API × measurement-pass cells. All data in this report were generated on local WSL2 N1X.

![Early return recall, physical classifier audit, OOD, timescales, lesions, and ARM64 latency](edge_adversarial_v1_results.png)

## Suite I and Suite II

Suite I changes the cue family and the eight-class rule `(pattern + 3 × regime) mod 8`. The physical process, drive, noise and dropout have the same generating law in every regime. A common orthogonal mixing spreads each cue across the modality channels. The corresponding carrier vectors have cosine 0.45 across regimes. This number specifies carrier overlap. The complete subspaces also share some directions.

The paired audit found **0** mismatching physical frames across **500** five-way counterfactual replays. The 18-channel input windows were bit-identical, so mean, variance and autocorrelation matched exactly. On a separate balanced test of 1,500 independently seeded windows, the physical-only linear classifier reached **19.33%** and the 32-unit MLP **20.00%**. Both were fitted on 2,500 other windows using moments, six autocorrelation lags, cross-channel covariances, dropout fractions and downsampled inputs. The 17–23% gate **passed**. [Classifier confusion matrices and generator audit](physical_audit.json)

Suite II uses cue families [0, 1, 1, 2, 2] and dynamics [0, 0, 1, 1, 2]. Cue-only changes and dynamics-only changes of the observable inputs alternate at acquisition boundaries, with the label rule changing each time. Gains, drag and coupling change about zero equilibrium. Each seed has an independently shuffled, paired return tour. The stream and model run continuously through the tour with feedback disabled and recurrent state carried through boundaries.

The joint router combines write-window cue similarity with causal physical forecast-innovation moments. It scores half of each cue bank per tick and publishes the scores after the second tick. Separate modality checks let the router downweight disagreement with the camera. Two consecutive compatible novel write events can admit a group. A known cue family can seed the new bank on a dynamics-only shift. The runtime has no stage ID, boundary flag, online backpropagation or replay. Delayed tickets hold a single source feature and bank ID for feedback delivery.

Adv reached 16 → 20 → 24 → 28 → 32 in **18/18** suite × tier × seed runs. **90/90** frozen banks stayed byte-identical through the tour. Freeze requires 3,600 local ticks, 600 delivered physical samples and all eight observed classes. The 8,400-tick cap fired for 5 banks. Coverage counts observed labels, which can include flips.

| F3 suite | Router | Early return recall / RMSE | Query route accuracy¹ | Final columns by seed |
| --- | --- | ---: | ---: | --- |
| 1 | Joint | 93.87% / 0.0249 | 98.93% | 32 / 32 / 32 |
| 1 | Cue only | 93.87% / 0.0249 | — | 32 / 32 / 32 |
| 1 | Physical residual only | 21.16% / 0.0694 | — | 16 / 16 / 16 |
| 1 | Single adaptive bank | 21.16% / 0.0474 | — | 16 / 16 / 16 |
| 2 | Joint | 86.64% / 0.0373 | 97.99% | 32 / 32 / 32 |
| 2 | Cue only | 55.08% / 0.0425 | — | 24 / 24 / 24 |
| 2 | Physical residual only | 54.44% / 0.0589 | — | 24 / 24 / 24 |
| 2 | Single adaptive bank | 20.61% / 0.0607 | — | 16 / 16 / 16 |

Suite 1 F3 first correct routes took 0–120 ticks when reached, with 0/15 visits missing the expected route entirely.

Suite 2 F3 first correct routes took 0–466 ticks when reached, with 0/15 visits missing the expected route entirely.

¹ Query route accuracy uses the acquisition birth-order mapping and all return queries. Recall uses the first 20% of each visit, including scheduled carryover queries. Routing depends on a change in observable cues when physics match. If both channels retain their generating law and only the hidden class rule changes, a feedback-free router has no observation that identifies the rule.

## F1, F2 and F3 with a shared C++20 learner

F1 supplies clean targets at every tick and labels at every query, after the output. F2 independently selects one physical target per five ticks and one label per two queries. Both arrive eight ticks after the source. F3 pairs those masks and corrupts one selected example per ten in each modality. A class flip is uniform over the seven wrong classes. Physical corruption adds independently signed ±5 stationary target standard deviations to each axis. The two-axis scale comes from independent 32,768-tick stationary streams. The tour starts with pending feedback discarded.

Every model uses the same online learner. It combines diagonal RLS with a 0.18 Huber residual cap and confidence weighting, plus normalized class centers that discount conflicting labels. The update targets the original bank and input features even if the current route has changed. Frozen banks reject the update. The fixed models use one adaptive bank.

| Model | Ordinary forward MAC ceiling | Cue scoring tick ceiling |
| --- | ---: | ---: |
| EdgeSelfGen-Adv | 9,941 | 10,279 |
| EdgeSelfGen-NoPredCode | 9,885 | 10,223 |
| StaticSparse-Fixed16 | 9,852 | 9,852 |
| Blind-Gated MambaSSM | 10,065 | 10,065 |
| CausalTransformer | 9,952 | 9,952 |

Forward MAC ceilings span **4.33%** using the lowest ordinary ceiling as the denominator. They include the warmed readout, longest attention cache, and routing on the 12-tick write schedule. The Mamba state width is 59 and the Transformer feed-forward width is 20. Scalar comparisons, nonlinearities and training updates are outside the MAC count. The CPU call timings include those costs when executed. [MAC accounting outputs](macs.json)

### Suite 1

Each cell gives recall / two-coordinate tracking RMSE, with mean ± sample SD across the three seeds after macro-averaging the five regimes.

| Model | F1 early return | F2 early return | F3 early return | F3 late acquisition |
| --- | ---: | ---: | ---: | ---: |
| EdgeSelfGen-Adv | 100.00 ± 0.00% / 0.0238 ± 0.0006 | 98.06 ± 3.36% / 0.0221 ± 0.0005 | 93.87 ± 1.31% / 0.0249 ± 0.0011 | 90.59 ± 0.66% / 0.0245 ± 0.0025 |
| EdgeSelfGen-NoPredCode | 100.00 ± 0.00% / 0.0286 ± 0.0032 | 98.06 ± 3.36% / 0.0269 ± 0.0030 | 94.41 ± 2.17% / 0.0291 ± 0.0023 | 89.27 ± 2.16% / 0.0290 ± 0.0029 |
| StaticSparse-Fixed16 | 25.12 ± 5.33% / 0.0360 ± 0.0027 | 20.61 ± 1.05% / 0.0336 ± 0.0018 | 20.61 ± 1.05% / 0.0338 ± 0.0021 | 21.09 ± 1.88% / 0.0261 ± 0.0004 |
| Blind-Gated MambaSSM | 18.15 ± 6.65% / 0.0722 ± 0.0177 | 21.64 ± 4.76% / 0.0385 ± 0.0009 | 21.03 ± 2.17% / 0.0389 ± 0.0009 | 33.09 ± 6.91% / 0.0309 ± 0.0024 |
| CausalTransformer | 32.95 ± 8.33% / 0.0418 ± 0.0054 | 34.31 ± 3.84% / 0.0389 ± 0.0063 | 33.86 ± 8.07% / 0.0416 ± 0.0085 | 33.95 ± 3.96% / 0.0305 ± 0.0012 |

| Adv regime | F1 early return | F2 early return | F3 early return |
| --- | ---: | ---: | ---: |
| 0 | 100.00% / 0.0223 | 100.00% / 0.0202 | 91.16% / 0.0240 |
| 1 | 100.00% / 0.0237 | 93.33% / 0.0220 | 87.27% / 0.0243 |
| 2 | 100.00% / 0.0226 | 100.00% / 0.0231 | 96.97% / 0.0237 |
| 3 | 100.00% / 0.0262 | 100.00% / 0.0229 | 93.94% / 0.0279 |
| 4 | 100.00% / 0.0241 | 96.97% / 0.0223 | 100.00% / 0.0246 |

### Suite 2

Each cell gives recall / two-coordinate tracking RMSE, with mean ± sample SD across the three seeds after macro-averaging the five regimes.

| Model | F1 early return | F2 early return | F3 early return | F3 late acquisition |
| --- | ---: | ---: | ---: | ---: |
| EdgeSelfGen-Adv | 93.42 ± 2.06% / 0.0410 ± 0.0003 | 90.88 ± 3.60% / 0.0355 ± 0.0035 | 86.64 ± 3.22% / 0.0373 ± 0.0035 | 88.15 ± 2.64% / 0.0338 ± 0.0021 |
| EdgeSelfGen-NoPredCode | 93.42 ± 2.06% / 0.0476 ± 0.0012 | 90.88 ± 3.60% / 0.0434 ± 0.0037 | 87.24 ± 3.60% / 0.0449 ± 0.0031 | 86.81 ± 3.19% / 0.0423 ± 0.0026 |
| StaticSparse-Fixed16 | 23.15 ± 1.17% / 0.0571 ± 0.0045 | 20.61 ± 1.05% / 0.0558 ± 0.0037 | 20.05 ± 1.74% / 0.0558 ± 0.0043 | 21.09 ± 1.88% / 0.0430 ± 0.0011 |
| Blind-Gated MambaSSM | 23.30 ± 0.80% / 0.1714 ± 0.0851 | 25.68 ± 1.80% / 0.0779 ± 0.0025 | 24.57 ± 1.10% / 0.0770 ± 0.0016 | 30.74 ± 4.05% / 0.0655 ± 0.0033 |
| CausalTransformer | 24.11 ± 10.91% / 0.0663 ± 0.0120 | 33.00 ± 3.56% / 0.0503 ± 0.0023 | 31.33 ± 7.77% / 0.0512 ± 0.0030 | 31.90 ± 1.00% / 0.0442 ± 0.0012 |

| Adv regime | F1 early return | F2 early return | F3 early return |
| --- | ---: | ---: | ---: |
| 0 | 100.00% / 0.0231 | 100.00% / 0.0210 | 91.16% / 0.0246 |
| 1 | 90.86% / 0.0314 | 81.41% / 0.0295 | 81.16% / 0.0299 |
| 2 | 87.88% / 0.0450 | 81.82% / 0.0435 | 72.73% / 0.0465 |
| 3 | 97.22% / 0.0443 | 97.22% / 0.0396 | 94.19% / 0.0409 |
| 4 | 91.16% / 0.0612 | 93.94% / 0.0437 | 93.94% / 0.0448 |

[Per-seed acquisition and return metrics for every model and regime, routing, exact feedback counts and freeze coverage](lifetime_summary.json)

| Suite | Tier | Physical sampled | Query labels sampled | Physical corruptions | Label flips | Stale deliveries |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | F1 | 100.00% | 100.00% | 0.00% | 0.00% | 0 |
| 1 | F2 | 20.00% | 50.00% | 0.00% | 0.00% | 0 |
| 1 | F3 | 20.00% | 50.00% | 10.00% | 10.12% | 0 |
| 2 | F1 | 100.00% | 100.00% | 0.00% | 0.00% | 0 |
| 2 | F2 | 20.00% | 50.00% | 0.00% | 0.00% | 0 |
| 2 | F3 | 20.00% | 50.00% | 10.00% | 10.12% | 0 |

Rates pool the three independent seed streams. Feedback schedule and content fingerprints match across architectures.

## Symmetric retention and held-out double dissociation

The symmetric Adv variant uses the same native joint router and online learner. Each of the initial 16 columns has full-modality input, per-column RMSNorm, the same learnable retention equation and a common initial retention of 0.95 (τ = 19.50 active ticks). The context-gate weights all start at zero. Random projection, sparse edges and route coefficients are exchangeable. Top-3 routing and a shared write-phase information and usage objective apply equally to all columns. Offline DevGrow expands 8 → 16 → 24 → 32 intra-column edges from zero-weight additions.

An independent 8,192-tick discovery stream ranks retention among columns active at least 5% of ticks. The held-out run removes one selected column contribution at a time after common calibration, with unchanged routing and recurrent state updates. The directional test requires the slow lesion to cause more recall loss, and the fast lesion to worsen tracking more, with both focal effects positive.

| Seed | All columns τ min / median / max | Fast / slow τ | Fast / slow discovery usage | Nominal recall loss pp | Nominal ΔRMSE | Glare recall loss pp | Glare ΔRMSE | Pass nominal / glare |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 6.4 / 27.1 / 80.3 | 12.3 / 80.3 | 6.8% / 38.8% | -0.35 / +2.45 | +0.0029 / -0.0056 | +0.35 / +3.50 | +0.0008 / -0.0052 | yes / yes |
| 1 | 9.6 / 24.2 / 87.8 | 11.4 / 84.0 | 14.3% / 32.2% | +0.35 / +2.11 | +0.0073 / -0.0009 | -0.35 / +2.46 | +0.0055 / -0.0053 | yes / yes |
| 2 | 8.2 / 19.8 / 77.4 | 8.2 / 77.4 | 6.0% / 58.6% | +0.35 / +7.39 | +0.0033 / +0.0001 | +0.00 / +3.87 | +0.0007 / -0.0038 | yes / yes |

τ is computed from the mean retention coefficient across all between-write discovery contexts. Inactive columns hold their state, so τ describes the timescale of state updates. The spread and lesion directions provide evidence of specialization under the shared task and routing objective. Routing exposure differs across lesion targets, and the range alone does not establish a bimodal distribution or isolate τ as the sole cause.

| Seed | Global fastest / slowest column | Discovery usage fast / slow | Nominal recall loss pp | Nominal ΔRMSE | Glare recall loss pp | Glare ΔRMSE | Pass nominal / glare |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 3 / 6 | 3.8% / 38.8% | +0.00 / +2.45 | +0.0029 / -0.0056 | +0.35 / +3.50 | +0.0011 / -0.0052 | yes / yes |
| 1 | 8 / 6 | 4.5% / 0.0% | +0.00 / +0.00 | +0.0032 / +0.0000 | -0.35 / +0.00 | +0.0009 / +0.0000 | no / no |
| 2 | 5 / 4 | 6.0% / 58.6% | +0.35 / +7.39 | +0.0033 / +0.0001 | +0.00 / +3.87 | +0.0007 / -0.0038 | yes / yes |

The global analysis includes dormant columns. Seed 1's global slowest column was never selected in discovery, and removing it changed neither held-out metric. Its retention did not translate into a causal memory role.

The 4,096-draw null relabels source nodes within each column, retaining target stubs, their weights and the source-degree distribution. Holm correction covers two measures across the three seeds. Developmental edge selection uses projection amplitudes, so the null measures alignment under that growth rule.

| Seed | Projection observed / null mean / Holm p | Modality observed / null mean / Holm p |
| --- | ---: | ---: |
| 0 | 0.25964 / 0.16435 / 0.00146 | 0.88444 / 0.85605 / 0.00146 |
| 1 | 0.29180 / 0.16543 / 0.00146 | 0.88633 / 0.85561 / 0.00146 |
| 2 | 0.28248 / 0.15971 / 0.00146 | 0.88298 / 0.85546 / 0.00146 |

The symmetric variant reached 74.31% / 0.0858 in Suite I F3 and 64.77% / 0.1762 in Suite II F3. Its strict OOD score was 75.42% / 0.1115. Relative to warm-start Adv, F3 recall changed by -19.56 and -21.87 pp in suites I and II. The lesion result therefore leaves a substantial performance gap for the fully symmetric architecture. [Lesions and all retention values](symmetry_summary.json), [topology null](topology_null.json), [symmetric lifetime](symmetry_lifetime_summary.json), [symmetric OOD](symmetry_ood_summary.json)

## Strict nominal-only OOD

All checkpoints saw only the nominal regime during training at 10% dropout. After equal 4,100-tick nominal calibration, the frozen tests apply 35% dropout, 5% additive ±7 impulses on unfrozen slots and 120-tick holds on four physical channels. Glare and mud impair the camera throughout their streams. The camera-freeze cohort also holds 13 visual channels. Strict freeze recall requires the hold to start before the write and last through the query. Every scored in-fault query had a nonzero visual stream.

| Model | Nominal recall / RMSE | Mean OOD recall / RMSE | Glare write + query recall | Mud write + query recall | Camera freeze write + query recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| EdgeSelfGen-Adv | 100.00% / 0.0217 | 88.45% / 0.0511 | 100.00% | 67.70% | 100.00% |
| EdgeSelfGen-NoPredCode | 100.00% / 0.0274 | 41.30% / 0.2577 | 16.16% | 40.29% | 68.75% |
| StaticSparse-Fixed16 | 100.00% / 0.0272 | 41.30% / 0.2577 | 16.16% | 40.99% | 70.50% |
| Blind-Gated MambaSSM | 83.36% / 0.0408 | 12.41% / 0.1714 | 11.71% | 11.71% | 11.78% |
| CausalTransformer | 100.00% / 0.0359 | 14.59% / 0.6427 | 14.05% | 14.98% | 13.17% |
| Paired Scale | 100.00% / 0.0217 | 88.53% / 0.0511 | 100.00% | 67.94% | 100.00% |

| Paired Adv comparator | OOD recall change | OOD RMSE change | Seeds with wins on both |
| --- | ---: | ---: | ---: |
| NoPredCode | +47.16 pp | -80.2% | 3/3 |
| Mamba | +76.04 pp | -70.2% | 3/3 |
| Transformer | +73.86 pp | -92.0% | 3/3 |
| Scale | -0.08 pp | ≈0.0% | 0/3 |

The three Adv fault cohorts contain 427 / 427 / 64 eligible glare / mud / freeze queries across the seeds. [Cohort metrics, corruption and nonzero write counts](ood_summary.json)

## Native latency and parity

N1X Cortex-X925 vCPU 0 was pinned during timing. Build flags were `-std=c++20 -O3 -march=native -ffp-contract=off` with g++ 15.2. Each cell has 16,384 calls × three repetitions × three seeds, with 8,192 warmup and calibration calls per repetition. The timing path covers the natural frequency of cue scores, with an open bank and dense updates for `step_and_learn()`. The second pass reverses capacity order and interchanges Adv and Scale. Percentiles use nearest rank.

| API | Pass | Adv p99 µs at 16 / 20 / 24 / 28 / 32 | Scale p99 µs | Adv max p50 / p99 deviation | Margins |
| --- | ---: | --- | --- | ---: | --- |
| `step()` | 1 | 9.700 / 9.200 / 8.600 / 8.600 / 8.600 | 8.900 / 9.200 / 8.700 / 8.800 / 8.400 | 2.4% / 11.3% | pass |
| `step_and_learn()` | 1 | 11.000 / 11.000 / 9.200 / 11.400 / 10.600 | 9.200 / 9.400 / 10.100 / 11.300 / 9.600 | 2.4% / 16.4% | pass |
| `step()` | 2 | 8.600 / 8.500 / 8.500 / 8.700 / 9.100 | 9.100 / 9.900 / 9.600 / 8.500 / 9.500 | 2.4% / 5.8% | pass |
| `step_and_learn()` | 2 | 12.100 / 11.300 / 9.700 / 9.400 / 10.900 | 9.300 / 10.000 / 10.200 / 9.700 / 10.700 | 2.3% / 22.3% | fail |

The comparison uses Scale's ±10% p50 and ±20% p99 margins relative to the corresponding 16-column measurement. K=3, the five-slot bank bound and the two-tick cue schedule bound steady inference work. Ready slots affect cue-event work within that bound. Resident bytes rise from 219,168 to 404,960. Creation of a new group is outside timing. Scheduler and virtualization effects remain in tails. Synchronized CPU temperature, frequency and power and proven worst-case execution time are unavailable. [All timing cells, baseline sizes, p50/p95/p99/max and event tails](timing_summary.json)

The largest tail deviation was -22.3% at 28 columns in pass 2 of `step_and_learn()`. The flat-latency margins did not hold in every pass. The per-call nanosecond files are retained in the local scratch directory.

ARM64 native `step()` and `step_and_learn()` passed independent NumPy FP32 traces for all five models × three seeds × five requested capacities, with an absolute limit of **< 1e-5** for every float and exact integer routing and learner counters. The three extra symmetric `step()` traces passed. Fixed baselines keep the same physical size across capacity requests. [Per-field parity and checkpoint SHA-256s](parity.json)

The initial parity attempt exceeded the threshold on one Mamba logit by reaching 1.38 × 10⁻⁵ absolute error. The FP32 reference now evaluates Mamba's elementary functions in double precision and rounds their results to FP32 before state updates. This removes the NumPy float-vector approximation discrepancy. The native Mamba step, validation stimuli and tolerance stayed the same.

## Reproduction and scope

In local Ubuntu-26.04 WSL2 from the research directory, run:

```sh
export OPENBLAS_NUM_THREADS=2
scratch=.cache/edge_adversarial_v1/local_n1x
/opt/agtc-brain-cuda/bin/python -u edge_adversarial_v1_run.py "$scratch/scale" "$scratch" /usr/bin/g++-15
/opt/agtc-brain-cuda/bin/python edge_adversarial_v1_report.py "$scratch" runs/edge_adversarial_v1
```

The experiment fits each of 15 primary and three symmetric checkpoints for 640 optimizer steps, batch 24, with 3,072 nominal episodes per seed. Python/CUDA are used offline. The native path handles inference and online updates in C++20. [Build, CPU, GPU, command line and source hashes](provenance_manifest.json), [primary training](nominal_training_summary.json), [symmetric training](sym_training_summary.json)

**AGENTS.md scope. All performance and learning results are offline WSL2 N1X desktop ARM64 research. RK3588 real-board validation remains pending.** Target build, servo workload, target deadlines, end-to-end jitter, resource use, power and thermals, and abnormal-path and recovery acceptance remain pending.
