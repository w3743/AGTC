# TBNet-Clean paired benchmark

**Verdict. Defer the learnable-curvature manifold $M_\kappa^3$.** The stripped core is competitive on selected workloads, with a strong delayed-recall result and a positive sparse-vs-fixed ablation. The nominal flight, independent clean-sensor probe and continual recruitment results leave failure modes that curvature would confound.

- RepeatPrevious reached **0.8390**. The saved NoEdgeMem mean was 0.8281. Lunar nominal reached **119.01**, below the 180–220 target. The weakest seed was 64.20.
- Lunar sensor faults reached **140.37** with the common guard, versus **-4.22** raw. The guard put Transformer at **204.03**. All six sets of guarded nominal episode returns equalled their raw counterparts on CartPole and LunarLander.
- The guarded input RMSE threshold succeeded on the 96 nominal flights per task. The independent random-action Lunar probe failed with **0.127** overall clean RMSE. The guard classified legitimate observations as spikes.
- The frozen continual tour averaged **49.77**. Calibration eliminated R0 recruitment in this protocol. R1 recruited in one seed, R2 in all three, and R3 in one. R3 frozen mean was -60.98.
- The joint mitosis and RigL variant beat Fixed12 by **+59.43** nominal return and used **10.6%** fewer effective MACs on the shared input stream. Its sparse host runtime remained slower than Fixed12's batch-one runtime at median latency.

[Scorecard](thousand_brains_clean_v1_results.png) · [Split-screen GIF](tbnet_clean_splitscreen.gif) · [Standalone replay](thousand_brains_clean_replay.html) · [Paired episode results](benchmark_summary.json) · [Verification](verification.json)

## Paired public benchmark

Each seed cell averages 32 held-out episodes. The final column gives the mean and sample standard deviation across seeds 0–2. All comparison figures use the archived episode returns. The guarded control loads each original checkpoint by SHA-256 and uses the same frozen task calibration as TBNet-Clean.

| Task | Policy | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
| --- | --- | --- | --- | --- | --- |
| Concentration | TBNet-Clean | -0.1896 | -0.1496 | -0.1599 | -0.1664 ± 0.0208 |
| Concentration | TBNet v1 | -0.1529 | -0.1487 | -0.1743 | -0.1587 ± 0.0137 |
| Concentration | FreeTopo v1.1 | -0.1334 | -0.1310 | -0.1514 | -0.1386 ± 0.0112 |
| Concentration | MambaSSM | -0.1262 | -0.0775 | -0.1217 | -0.1085 ± 0.0269 |
| Concentration | CausalTransformer | -0.1346 | -0.1659 | -0.1364 | -0.1456 ± 0.0175 |
| Concentration | GRU | -0.1133 | -0.1151 | -0.1166 | -0.1150 ± 0.0017 |
| RepeatPrevious | TBNet-Clean | 0.9219 | 0.7513 | 0.8438 | 0.8390 ± 0.0854 |
| RepeatPrevious | TBNet v1 | -0.1172 | 0.0951 | -0.2305 | -0.0842 ± 0.1652 |
| RepeatPrevious | FreeTopo v1.1 | -0.2044 | -0.2943 | -0.2734 | -0.2574 ± 0.0470 |
| RepeatPrevious | MambaSSM | 1.0000 | 0.9674 | 0.9753 | 0.9809 ± 0.0170 |
| RepeatPrevious | CausalTransformer | -0.4753 | -0.3607 | -0.5000 | -0.4453 ± 0.0743 |
| RepeatPrevious | GRU | 0.1615 | 0.1497 | 0.1589 | 0.1567 ± 0.0062 |
| CartPole · nominal | TBNet-Clean | 0.7731 | 0.7439 | 0.7364 | 0.7511 ± 0.0194 |
| CartPole · nominal | TBNet v1 | 0.8422 | 0.9194 | 0.5914 | 0.7843 ± 0.1715 |
| CartPole · nominal | FreeTopo v1.1 | 0.8111 | 0.7397 | 0.8575 | 0.8028 ± 0.0593 |
| CartPole · nominal | MambaSSM | 0.8706 | 0.5661 | 0.9923 | 0.8097 ± 0.2196 |
| CartPole · nominal | CausalTransformer | 0.4433 | 0.5522 | 0.4658 | 0.4871 ± 0.0575 |
| CartPole · nominal | GRU | 0.9705 | 0.8405 | 0.8394 | 0.8834 ± 0.0754 |
| CartPole · nominal | TBNet-Clean + Guard | 0.7731 | 0.7439 | 0.7364 | 0.7511 ± 0.0194 |
| CartPole · faults | TBNet-Clean | 0.3402 | 0.3861 | 0.2956 | 0.3406 ± 0.0452 |
| CartPole · faults | TBNet v1 | 0.4241 | 0.5681 | 0.3566 | 0.4496 ± 0.1081 |
| CartPole · faults | FreeTopo v1.1 | 0.6563 | 0.6631 | 0.6023 | 0.6406 ± 0.0333 |
| CartPole · faults | MambaSSM | 0.3959 | 0.1505 | 0.3086 | 0.2850 ± 0.1244 |
| CartPole · faults | CausalTransformer | 0.1567 | 0.1602 | 0.3223 | 0.2131 ± 0.0946 |
| CartPole · faults | GRU | 0.4456 | 0.1978 | 0.3172 | 0.3202 ± 0.1239 |
| CartPole · faults | TBNet-Clean + Guard | 0.6927 | 0.7081 | 0.7384 | 0.7131 ± 0.0233 |
| CartPole · faults | MambaSSM + Guard | 0.7975 | 0.4391 | 0.9686 | 0.7351 ± 0.2702 |
| CartPole · faults | CausalTransformer + Guard | 0.3964 | 0.4736 | 0.3948 | 0.4216 ± 0.0450 |
| LunarLander · nominal | TBNet-Clean | 64.20 | 122.83 | 170.00 | 119.01 ± 53.00 |
| LunarLander · nominal | TBNet v1 | 123.66 | 108.47 | -5.60 | 75.51 ± 70.65 |
| LunarLander · nominal | FreeTopo v1.1 | 93.14 | 143.82 | 4.51 | 80.49 ± 70.52 |
| LunarLander · nominal | MambaSSM | 183.41 | 137.28 | 164.29 | 161.66 ± 23.18 |
| LunarLander · nominal | CausalTransformer | 234.26 | 218.23 | 217.48 | 223.33 ± 9.48 |
| LunarLander · nominal | GRU | 118.03 | 143.19 | 199.92 | 153.71 ± 41.95 |
| LunarLander · nominal | TBNet-Clean + Guard | 64.20 | 122.83 | 170.00 | 119.01 ± 53.00 |
| LunarLander · faults | TBNet-Clean | -15.97 | 9.74 | -6.43 | -4.22 ± 12.99 |
| LunarLander · faults | TBNet v1 | -48.73 | -78.26 | -77.41 | -68.13 ± 16.81 |
| LunarLander · faults | FreeTopo v1.1 | 120.52 | 135.85 | -53.55 | 67.61 ± 105.21 |
| LunarLander · faults | MambaSSM | -13.78 | -16.59 | -28.13 | -19.50 ± 7.61 |
| LunarLander · faults | CausalTransformer | -36.00 | 2.82 | -25.56 | -19.58 ± 20.09 |
| LunarLander · faults | GRU | -18.14 | 45.48 | 1.96 | 9.77 ± 32.52 |
| LunarLander · faults | TBNet-Clean + Guard | 83.92 | 141.63 | 195.56 | 140.37 ± 55.83 |
| LunarLander · faults | MambaSSM + Guard | 154.61 | 134.49 | 83.42 | 124.17 ± 36.70 |
| LunarLander · faults | CausalTransformer + Guard | 197.75 | 222.11 | 192.23 | 204.03 ± 15.90 |


| Raw condition | Best saved family | Mean Δ vs TBNet v1 | Δ vs best s0 | s1 | s2 | Mean Δ vs best |
| --- | --- | --- | --- | --- | --- | --- |
| Concentration | MambaSSM | -0.0077 | -0.0634 | -0.0721 | -0.0382 | -0.0579 |
| RepeatPrevious | MambaSSM | +0.9232 | -0.0781 | -0.2161 | -0.1315 | -0.1419 |
| CartPole · nominal | GRU | -0.0332 | -0.1973 | -0.0966 | -0.1030 | -0.1323 |
| CartPole · faults | FreeTopo v1.1 | -0.1090 | -0.3161 | -0.2770 | -0.3067 | -0.2999 |
| LunarLander · nominal | CausalTransformer | +43.50 | -170.06 | -95.40 | -47.48 | -104.31 |
| LunarLander · faults | FreeTopo v1.1 | +63.91 | -136.49 | -126.12 | +47.12 | -71.83 |


| Fault condition | Common guard lift | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
| --- | --- | --- | --- | --- | --- |
| popgym-PositionOnlyCartPoleEasy-v0 | TBNet-Clean | 0.3525 | 0.3220 | 0.4428 | 0.3724 ± 0.0628 |
| popgym-PositionOnlyCartPoleEasy-v0 | MambaSSM | 0.4016 | 0.2886 | 0.6600 | 0.4501 ± 0.1904 |
| popgym-PositionOnlyCartPoleEasy-v0 | CausalTransformer | 0.2397 | 0.3134 | 0.0725 | 0.2085 ± 0.1235 |
| LunarLander-v3 | TBNet-Clean | 99.88 | 131.90 | 201.99 | 144.59 ± 52.22 |
| LunarLander-v3 | MambaSSM | 168.39 | 151.08 | 111.56 | 143.67 ± 29.13 |
| LunarLander-v3 | CausalTransformer | 233.75 | 219.29 | 217.79 | 223.61 ± 8.81 |

Lunar nominal and fault landing, crash, timeout, and return ≥200 fractions are available per seed in the paired results. The 32 episodes within a seed share the trained checkpoint. The three seed-level differences are descriptive.

## Continual flight

Each regime provides 262,144 transitions. With clean observations only, the first 4,096 vector ticks hold the nominal bank open for calibration. The detector uses a causal sensor signature and the 99th percentile of nominal ensemble distance, with a 15% margin and a floor of 0.25. A synchronized sensor reset pauses recruitment for 128 ticks. External regime indices select the simulator and log event locations. Novelty, admission and MemoryCurve v2 lifecycle decisions use observations and training evidence. All consolidated parameter slices stayed bitwise fixed.

| Policy | Frozen R0 | Frozen R1 | Frozen R2 | Frozen R3 | Frozen macro | Macro retention Δ |
| --- | --- | --- | --- | --- | --- | --- |
| TBNet-Clean | 130.85 ± 43.41 | 11.06 ± 51.02 | 118.13 ± 70.33 | -60.98 ± 25.43 | 49.77 ± 46.16 | -4.53 ± 3.37 |
| TBNet v1 | 94.80 ± 41.46 | -5.96 ± 58.74 | 90.72 ± 24.53 | -117.40 ± 25.63 | 15.54 ± 29.67 | 4.33 ± 25.07 |
| FreeTopo v1.1 | 97.60 ± 64.15 | -26.98 ± 20.52 | 14.87 ± 105.48 | -80.72 ± 47.71 | 1.19 ± 35.58 | -4.11 ± 12.35 |
| MambaSSM | 104.53 ± 84.28 | 54.25 ± 86.04 | 87.06 ± 62.21 | -8.66 ± 21.80 | 59.30 ± 60.93 | -24.47 ± 32.24 |
| CausalTransformer | 175.83 ± 11.43 | 35.54 ± 57.84 | 132.88 ± 35.81 | -19.12 ± 45.76 | 81.28 ± 23.85 | -34.58 ± 28.23 |
| GRU | 18.67 ± 132.35 | -14.28 ± 44.83 | 10.37 ± 140.17 | -38.07 ± 27.21 | -5.83 ± 83.89 | -89.42 ± 71.26 |


| Seed | R0 p99 / cutoff | Recruitment | Final columns | Post-acquisition R0–R3 | Frozen R0–R3 | Macro | MemoryCurve final retention |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 3.376 / 3.882 | R2 at update 275 | 13 | 77.59 / -17.96 / 33.87 / -89.73 | 84.50 / -42.86 / 37.53 / -89.73 | -2.64 | B0 1.000, B1 0.746 |
| 1 | 2.029 / 2.333 | R1 at update 135, R2 at update 265 | 14 | 160.06 / 27.98 / 167.00 / -51.77 | 137.49 / 17.50 / 167.00 / -51.77 | 67.55 | B0 1.000, B1 1.000, B2 0.746 |
| 2 | 2.514 / 2.891 | R2 at update 263, R3 at update 391 | 14 | 172.03 / 62.78 / 151.08 / -41.44 | 170.55 / 58.56 / 149.87 / -41.44 | 84.38 | B0 1.000, B1 0.746, B2 1.000 |

Retention Δ is frozen return minus post-acquisition return, averaged over regimes. The per-bank retention column is the internal $S/(S+age)$ at the end of training. The tour reserves 16 columns for continuity with TBNet v1’s 12 + 4 layout. The nominal budget remains 12 columns.

## Mitosis and RigL ablation

Both variants have the same resident parameter capacity, Entmax-1.5 consensus, nonlinear local votes, direct observations, sharp recurrence and warmed active-edge L1. Clean starts with four sparse columns. Fixed12 starts with twelve columns and all recurrent edges live. The ablation measures their combined initialization, growth and topology changes. It leaves individual effects of mitosis and rewiring unresolved.

| Model | Seed | Nominal | Raw faults | Allocated params | Live edges / fraction | Effective MACs | Packed MACs | Birth updates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TBNet-Clean | 0 | 64.20 | -15.97 | 55032 | 1440 / 20.83% | 42,106 | 53220 | 32 / 48 / 64 / 80 / 96 / 112 / 128 / 144 |
| TBNet-Clean | 1 | 122.83 | 9.74 | 55032 | 1440 / 20.83% | 45,636 | 53220 | 32 / 48 / 64 / 80 / 96 / 112 / 128 / 144 |
| TBNet-Clean | 2 | 170.00 | -6.43 | 55032 | 1440 / 20.83% | 45,295 | 53220 | 32 / 48 / 64 / 80 / 96 / 112 / 128 / 144 |
| TBNet-Clean-Fixed12 | 0 | 40.62 | -6.25 | 55032 | 6912 / 100.00% | 48,896 | 53220 | Fixed |
| TBNet-Clean-Fixed12 | 1 | 49.38 | 32.87 | 55032 | 6912 / 100.00% | 48,836 | 53220 | Fixed |
| TBNet-Clean-Fixed12 | 2 | 88.74 | 16.67 | 55032 | 6912 / 100.00% | 51,097 | 53220 | Fixed |

Nominal paired deltas were +23.59 / +73.45 / +81.26. Raw fault deltas were -9.72 / -23.13 / -23.11. The training probe takes a separate backward pass over the current clean PPO rollout at each structural checkpoint. After pruning, four newly admitted edges use the highest absolute task-loss gradients among previously inactive candidates and one comes from the remaining candidates uniformly. New weights and optimizer moments are exactly zero. Structural pruning itself can change the output.

| Task | Capacity | TBNet v1 | FreeTopo v1.1 | MambaSSM | Transformer | GRU |
| --- | --- | --- | --- | --- | --- | --- |
| popgym-ConcentrationEasy-v0 | 61824 | 62328 | 64031 | 63253 | 64245 | 60637 |
| popgym-RepeatPreviousEasy-v0 | 54912 | 54912 | 56303 | 55525 | 56517 | 52909 |
| popgym-PositionOnlyCartPoleEasy-v0 | 54888 | 55008 | 53186 | 55203 | 56195 | 52587 |
| LunarLander-v3 | 55032 | 55176 | 53764 | 55781 | 56773 | 53165 |

All four capacities sit within the requested range and within ±10% of every saved public baseline for the same task. Effective MACs count routed dense dot products, routed live recurrence, routing scores and weighted votes on the same 1,549 observations. Bias adds, Entmax sorting, nonlinearities, memory traffic and guard work are outside the count. The packed PyTorch training implementation still executes dense recurrent products. The sparse batch-one host path actually skips unrouted columns and pruned edges.

## Guard and sensor distortion

The guard fits value quantiles and MAD, absolute step-delta quantiles and MAD, and maximum clean equal-value streaks. Calibration pools 27 clean pilot episodes per task across the three guarded backbones and their three seeds. Pilot seeds start at 93,000,000. Inference repairs NaNs, extrapolation outliers, anomalous zeros and continuous holds using one-step damped extrapolation. Binary and constant channels skip hold and dropout tests. Exact-valued dropouts that look like valid symbols remain ambiguous. Guard state ends at episode reset and the calibration stays frozen.

| Task | Pilot samples | Held-out clean samples | Clean closed-loop RMSE | Bit changes | Identical returns | Random probe samples | Guard clean RMSE | Raw fault RMSE | Guard fault RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cart | 3866 | 14422 | 0.000000 | 0 | 96/96 | 325 | 0.000000 | 0.771878 | 0.018140 |
| lunar | 11609 | 43232 | 0.000000 | 0 | 96/96 | 1549 | 0.126955 | 1.021406 | 0.138155 |


| Lunar channel | FreeTopo nominal | TBNet v1 nominal | Guard nominal | Raw fault | Guard fault | FreeTopo fault | TBNet v1 fault |
| --- | --- | --- | --- | --- | --- | --- | --- |
| x | 0.000474 | 0.000606 | 0.000000 | 0.922535 | 0.015588 | 0.013663 | 0.174371 |
| y | 0.001494 | 0.007587 | 0.000000 | 1.153273 | 0.036512 | 0.034782 | 0.203459 |
| vx | 0.002566 | 0.016566 | 0.000000 | 0.956859 | 0.027028 | 0.024971 | 0.125935 |
| vy | 0.012043 | 0.047020 | 0.049592 | 1.030957 | 0.063283 | 0.052092 | 0.289777 |
| angle | 0.004691 | 0.040757 | 0.015832 | 1.085231 | 0.062991 | 0.043679 | 0.294565 |
| angular vel. | 0.356078 | 0.359335 | 0.355289 | 1.039488 | 0.366971 | 0.360079 | 0.383422 |
| left contact | 0.040167 | 0.110752 | 0.000000 | 1.027071 | 0.076225 | 0.080889 | 0.110752 |
| right contact | 0.034076 | 0.100728 | 0.000000 | 0.934594 | 0.044008 | 0.052120 | 0.123950 |

Nominal TBNet-Clean without a guard has exactly zero input distortion by construction. The guarded controller passed the nominal return and distortion targets on its clean held-out flights. In the matched random-action Lunar probe, 26 valid channel values were changed, including 12 angular-velocity values. The resulting angular RMSE was 0.355, close to the two archived filters. CartPole passed the random-probe clean check as well. The Lunar fault angular RMSE also remained slightly worse than FreeTopo’s archived filter on that observation-only probe. High fault return did not establish universally transparent sensor recovery.

## Numerical verification and host latency

Isolated mitosis and zero-weight regrowth changed actor and critic by exactly 0.0 in the packed CPU, packed CUDA and sparse CPU checks. Entmax passed a float64 gradient check with exact support zeros. A dormant recurrent edge’s PPO probe gradient agreed with its finite difference. The guard checks cover nonfinite values, spikes, zero dropouts, holds, binary/constant bypass, signed-zero preservation and frozen statistics.
- `stream_cpu` maximum absolute actor / critic / state differences were 0 / 0 / 0.
- `stream_cuda` maximum absolute actor / critic / state differences were 0.00269 / 0.000277 / 0.
- `sparse_vs_packed` maximum absolute actor / critic / state differences were 3.81e-06 / 5.96e-07 / 1.01e-06.

| Lunar model | Seed | Packed p50/p95/p99/max (µs) | Batch-one p50/p95/p99/max (µs) |
| --- | --- | --- | --- |
| TBNet-Clean | 0 | 176.6 / 290.1 / 629.2 / 1079.6 | 139.9 / 184.5 / 390.4 / 2461.8 |
| TBNet-Clean | 1 | 177.3 / 256.0 / 949.0 / 1809.6 | 149.8 / 307.0 / 694.6 / 1429.8 |
| TBNet-Clean | 2 | 180.9 / 279.7 / 969.3 / 1916.1 | 147.4 / 251.2 / 481.2 / 1020.7 |
| TBNet-Clean-Fixed12 | 0 | 178.9 / 243.7 / 580.2 / 1909.5 | 123.8 / 206.1 / 726.8 / 1442.0 |
| TBNet-Clean-Fixed12 | 1 | 177.8 / 314.7 / 865.6 / 1685.7 | 128.3 / 181.0 / 337.8 / 991.0 |
| TBNet-Clean-Fixed12 | 2 | 181.8 / 296.9 / 673.0 / 8013.0 | 123.2 / 211.3 / 493.8 / 1203.3 |

Timed on the WSL2 N1X CPU, one thread, 200 warm-up calls and 1,000 single-observation samples per checkpoint and path. The batch-one Fixed12 path uses dense BLAS for its recurrent graph. The batch-one Clean path uses gathered sparse products. Fewer MACs did not yield lower median latency against Fixed12. These are wall-clock samples under the host scheduler. They exclude the test-time guard and have no worst-case bound.

## Reproduction

The original rollout, GAE, PPO minibatch order and budgets are shared. Concentration switches simulator/action/minibatch streams with the original +50 seed offset after 393,216 transitions and restarts the learning-rate schedule while carrying weights and Adam state. Training receives only nominal inputs. The tour receives clean sensor inputs across the four flight regimes and includes the original R3 actuator condition. Faults use the archived test-only RNG and episode protocol, starting after the clean reset observation.

```bash
bash runs/thousand_brains_clean_v1/run.sh train
bash runs/thousand_brains_clean_v1/run.sh tour
bash runs/thousand_brains_clean_v1/run.sh evaluate
bash runs/thousand_brains_clean_v1/run.sh verify
bash runs/thousand_brains_clean_v1/run.sh replay
bash runs/thousand_brains_clean_v1/run.sh report
```

Raw checkpoints, update logs, guard pilot records and intermediate scores are under `.cache/thousand_brains_clean_v1`. The replays show policy seed 0, environment seed 90000000, with the four paired frozen regimes and the common guard on the new backbone and both guarded controls in the fault scene.

## AGENTS.md and RK3588 validation

This is offline PyTorch, Gymnasium and POPGym research. Onboard delivery must be compiled C++20. RK3588 real-board numerical parity, control deadlines, tail latency and jitter, sustained CPU/thermal/power behavior, fault response and safe recovery validation remain pending. Target control-cycle bounds and on-board budgets remain unset. [Project requirements](../../../../AGENTS.md)
