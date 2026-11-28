# TBNet v1 public benchmark

TBNet is an offline PyTorch actor-critic built from identical columns. Each column owns its input traces, sparse recurrent traces and a nonlinear local actor/critic. Exact entmax-1.5 combines the signed logit and value votes.

- TBNet led none of the public metrics. It beat FreeTopo on RepeatPrevious in all three seeds and improved the mean four-regime return, driven mainly by R2. The tour macro improved in one of three seeds. TBNet finished last on Concentration, nominal and faulted LunarLander, and R3 return.
- RepeatPrevious scored -0.084 against -0.494 random and 0.981 MambaSSM. This run did not solve the task.
- Clean Lunar angular-velocity RMSE was 0.359 versus 0.356 for FreeTopo v1.1. The new sensor rule missed the clean-distortion target and reduced raw fault angular RMSE from 1.039 to 0.383. FreeTopo filtered fault angular RMSE was 0.360.
- [Scorecard](thousand_brains_v1_results.png) · [Standalone replay](thousand_brains_replay.html) · [Split-screen GIF](tbnet_lunarlander_splitscreen.gif) · [Audit](mechanism_audit.json) · [Scores and provenance](benchmark_summary.json)

## Held-out scores

Each cell is the three-seed mean followed by scores for policy seeds 0 / 1 / 2. Each score averages the same 32 held-out episodes. The return-time macro equally weights R0–R3.

| Task | TBNet | FreeTopo v1.1 | MambaSSM | CausalTransformer | GRU |
| --- | --- | --- | --- | --- | --- |
| Concentration | -0.159 (-0.153 / -0.149 / -0.174) | -0.139 (-0.133 / -0.131 / -0.151) | -0.108 (-0.126 / -0.078 / -0.122) | -0.146 (-0.135 / -0.166 / -0.136) | -0.115 (-0.113 / -0.115 / -0.117) |
| RepeatPrevious | -0.084 (-0.117 / 0.095 / -0.230) | -0.257 (-0.204 / -0.294 / -0.273) | 0.981 (1.000 / 0.967 / 0.975) | -0.445 (-0.475 / -0.361 / -0.500) | 0.157 (0.161 / 0.150 / 0.159) |
| CartPole | 0.78 (0.84 / 0.92 / 0.59) | 0.80 (0.81 / 0.74 / 0.86) | 0.81 (0.87 / 0.57 / 0.99) | 0.49 (0.44 / 0.55 / 0.47) | 0.88 (0.97 / 0.84 / 0.84) |
| CartPole faults | 0.45 (0.42 / 0.57 / 0.36) | 0.64 (0.66 / 0.66 / 0.60) | 0.29 (0.40 / 0.15 / 0.31) | 0.21 (0.16 / 0.16 / 0.32) | 0.32 (0.45 / 0.20 / 0.32) |
| LunarLander | 75.51 (123.66 / 108.47 / -5.60) | 80.49 (93.14 / 143.82 / 4.51) | 161.66 (183.41 / 137.28 / 164.29) | 223.33 (234.26 / 218.23 / 217.48) | 153.71 (118.03 / 143.19 / 199.92) |
| LunarLander faults | -68.13 (-48.73 / -78.26 / -77.41) | 67.61 (120.52 / 135.85 / -53.55) | -19.50 (-13.78 / -16.59 / -28.13) | -19.58 (-36.00 / 2.82 / -25.56) | 9.77 (-18.14 / 45.48 / 1.96) |
| Tour return R0 | 94.80 (118.86 / 46.93 / 118.62) | 97.60 (113.82 / 152.08 / 26.89) | 104.53 (168.77 / 9.11 / 135.73) | 175.83 (188.05 / 174.02 / 165.41) | 18.67 (-30.49 / -82.05 / 168.57) |
| Tour return R1 | -5.96 (-42.15 / -37.55 / 61.82) | -26.98 (-35.80 / -3.52 / -41.63) | 54.25 (150.07 / -16.40 / 29.07) | 35.54 (63.11 / -30.93 / 74.44) | -14.28 (-47.11 / -32.52 / 36.79) |
| Tour return R2 | 90.72 (63.60 / 97.18 / 111.37) | 14.87 (49.92 / 98.37 / -103.68) | 87.06 (146.70 / 22.57 / 91.91) | 132.88 (91.71 / 150.17 / 156.75) | 10.37 (-37.36 / -99.69 / 168.17) |
| Tour return R3 | -117.40 (-143.83 / -115.71 / -92.66) | -80.72 (-109.17 / -107.36 / -25.64) | -8.66 (1.42 / -33.68 / 6.28) | -19.12 (-41.28 / -49.58 / 33.50) | -38.07 (-65.86 / -36.85 / -11.49) |
| Tour return macro | 15.54 (-0.88 / -2.28 / 49.79) | 1.19 (4.70 / 34.89 / -36.01) | 59.30 (116.74 / -4.60 / 65.75) | 81.28 (75.40 / 60.92 / 107.53) | -5.83 (-45.21 / -62.78 / 90.51) |

| Task | TBNet − FreeTopo | Seeds ahead | Highest mean |
| --- | --- | --- | --- |
| Concentration | -0.020 | 0/3 | MambaSSM |
| RepeatPrevious | 0.173 | 3/3 | MambaSSM |
| CartPole | -0.02 | 2/3 | GRU |
| CartPole faults | -0.19 | 0/3 | FreeTopo v1.1 |
| LunarLander | -4.98 | 1/3 | CausalTransformer |
| LunarLander faults | -135.74 | 0/3 | FreeTopo v1.1 |
| Tour return R0 | -2.80 | 2/3 | CausalTransformer |
| Tour return R1 | 21.03 | 1/3 | MambaSSM |
| Tour return R2 | 75.85 | 2/3 | CausalTransformer |
| Tour return R3 | -36.68 | 0/3 | MambaSSM |
| Tour return macro | 14.35 | 1/3 | CausalTransformer |

## What the mechanisms did

| Ablation task | Ablation | TBNet | Ablation return | TBNet − ablation |
| --- | --- | --- | --- | --- |
| RepeatPrevious | NoEdgeMem | -0.084 (-0.117 / 0.095 / -0.230) | 0.828 (0.922 / 0.833 / 0.729) | -0.912 (-1.039 / -0.738 / -0.960) |
| Lunar nominal | RandomWire | 75.51 (123.66 / 108.47 / -5.60) | 96.78 (-52.45 / 137.66 / 205.13) | -21.27 (176.10 / -29.19 / -210.73) |
| Lunar faults | RandomWire | -68.13 (-48.73 / -78.26 / -77.41) | -8.87 (-55.69 / -71.32 / 100.39) | -59.26 (6.96 / -6.94 / -177.80) |

Removing learned edge retention improved RepeatPrevious in all three seeds. RandomWire also beat full TBNet on Lunar nominal and under faults in two of three seeds. The largest Lunar ablation difference came from seed 2.

NoEdgeMem replaces each recurrent trace with the latest source activation while retaining the recurrence, slot budget and structural policy. RandomWire replaces the Hebbian candidate ranking with random ranking at the same regrowth checkpoints. The runs used the full paired training budgets. Mitosis and pruning were observed directly and had no independent ablation. Their contribution to return is unresolved.

| Task | Final columns | Live slots (%) | Births | Retirements | Pruned | Regrown |
| --- | --- | --- | --- | --- | --- | --- |
| cards | 12 / 10 / 12 | 78.0 / 76.9 / 76.0 | 17 / 22 / 21 | 9 / 16 / 13 | 2476 / 1849 / 2387 | 2045 / 1351 / 1902 |
| repeat | 10 / 10 / 10 | 86.6 / 86.4 / 84.3 | 6 / 6 / 6 | 0 / 0 / 0 | 570 / 592 / 695 | 423 / 447 / 538 |
| cart | 7 / 7 / 7 | 83.7 / 86.2 / 86.3 | 3 / 3 / 3 | 0 / 0 / 0 | 581 / 637 / 593 | 463 / 526 / 468 |
| lunar | 12 / 12 / 12 | 85.1 / 86.4 / 85.4 | 8 / 8 / 8 | 0 / 0 / 0 | 2099 / 2144 / 2198 | 1945 / 2026 / 2047 |

Each nominal run starts with four columns. Birth, retirement and reused slots can change the denominator of live slot fraction. Edge events count operations, including repeated changes at the same location. Retention begins with a symmetric uniform logit prior (γ 5/50/95th percentiles 0.027 / 0.500 / 0.973).

Energy uses exponentially averaged routing-weighted local vote magnitude, a base tax and a live-edge tax. The first structural checkpoint is update 32. Later checkpoints prune weak weights and regrow at zero with an 80% co-activity / 20% exploratory target. Splits require sufficient energy, routing usage, column age and unfinished critic learning. Starvation shrinks a column's edges before retirement.

Lunar recurrent γ finished at 0.027 / 0.521 / 0.974 (mean of seed 5/50/95th percentiles), close to the initialization quantiles. Mean base input γ was 0.00091. Clean effective means were 0.013 for angular velocity and 0.958 / 0.959 for the contacts. The gap between base and effective retention comes from surprise and repeated values.

| Lunar channel | FreeTopo clean | TBNet clean s0 | s1 | s2 | TBNet fault s0 | s1 | s2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| x | 0.00047 | 0.00001 | 0.00181 | 0.00001 | 0.05321 | 0.34587 | 0.12404 |
| y | 0.00149 | 0.00002 | 0.02272 | 0.00002 | 0.05909 | 0.31443 | 0.23686 |
| vx | 0.00257 | 0.01542 | 0.01887 | 0.01541 | 0.08084 | 0.16456 | 0.13240 |
| vy | 0.01204 | 0.04938 | 0.04230 | 0.04938 | 0.28716 | 0.31186 | 0.27032 |
| angle | 0.00469 | 0.03710 | 0.04807 | 0.03710 | 0.24312 | 0.34307 | 0.29750 |
| angular velocity | 0.35608 | 0.35829 | 0.36141 | 0.35830 | 0.38225 | 0.38644 | 0.38158 |
| left contact | 0.04017 | 0.11075 | 0.11075 | 0.11075 | 0.11075 | 0.11075 | 0.11075 |
| right contact | 0.03408 | 0.10163 | 0.09892 | 0.10163 | 0.10163 | 0.16858 | 0.10163 |

The sensor probe used the original benchmark's 1,549 clean observations and matching corruptions. The TBNet estimate is the current entmax-weighted sum of input traces. Surprise can reject genuine discontinuities. The causal, bounded scale estimator sees the observation stream itself and can absorb contamination. A four-step exact hold can occur on legitimate constant channels such as the contact flags. The router scores clipped raw observations, so faults can also change the voting set.

Lunar TBNet clustering was 0.2796 against 0.2769 under the null. Modularity was 0.1529 against 0.1498, with signed co-activity alignment 0.0657 against 0.0140. Each null rewires off-diagonal directed edges and preserves every node's in- and out-degree. Clustering is directed. Modularity uses a greedy community partition. The alignment metric is signed H normalized by the diagonal of H. Tests are descriptive and uncorrected.

| Task / variant | Statistic | Observed | Null | Conditional p↑ | Seed sign-flip p↑ |
| --- | --- | --- | --- | --- | --- |
| cards/TBNet | directed clustering | 0.2292 | 0.2357 | 1.000 | 0.875 |
| cards/TBNet | directed modularity | 0.1733 | 0.1698 | 0.070 | 0.125 |
| cards/TBNet | signed coactivity cosine | 0.0158 | 0.0069 | 0.030 | 0.250 |
| repeat/TBNet | directed clustering | 0.2699 | 0.2693 | 0.340 | 0.500 |
| repeat/TBNet | directed modularity | 0.1589 | 0.1522 | 0.020 | 0.500 |
| repeat/TBNet | signed coactivity cosine | 0.0086 | 0.0076 | 0.470 | 0.375 |
| cart/TBNet | directed clustering | 0.2739 | 0.2714 | 0.140 | 0.500 |
| cart/TBNet | directed modularity | 0.1512 | 0.1519 | 0.640 | 0.625 |
| cart/TBNet | signed coactivity cosine | -0.0060 | -0.0113 | 0.260 | 0.375 |
| lunar/TBNet | directed clustering | 0.2796 | 0.2769 | 0.070 | 0.250 |
| lunar/TBNet | directed modularity | 0.1529 | 0.1498 | 0.130 | 0.250 |
| lunar/TBNet | signed coactivity cosine | 0.0657 | 0.0140 | 0.010 | 0.125 |
| repeat/NoEdgeMem | directed clustering | 0.2718 | 0.2685 | 0.070 | 0.375 |
| repeat/NoEdgeMem | directed modularity | 0.1531 | 0.1525 | 0.390 | 0.375 |
| repeat/NoEdgeMem | signed coactivity cosine | 0.0081 | -0.0010 | 0.030 | 0.250 |
| lunar/RandomWire | directed clustering | 0.2784 | 0.2784 | 0.540 | 0.500 |
| lunar/RandomWire | directed modularity | 0.1458 | 0.1478 | 0.780 | 0.750 |
| lunar/RandomWire | signed coactivity cosine | 0.0301 | 0.0206 | 0.070 | 0.375 |

Lunar co-activity aligned with the learned graph relative to the conditional null (p = 0.01). Clustering (p = 0.07) and modularity (p = 0.13) had weak evidence. The seed-level sign-flip test has resolution 1/8, with co-activity p = 0.125. Treat the effect as a structural signal from these trained graphs.

## Continual flight

R0 is nominal, R1 increases gravity with wind, R2 lowers gravity with wind, and R3 adds intermittent side-engine authority. The original causal signature and MemoryCurve v2 handle novelty, age, spacing and eviction. A new bank recruits a full column cloned from a nominal donor. The nominal voters remain available in each bank. Each newborn enters with zero route mass and receives a 12-update admission ramp. PPO freezes the complete weights of consolidated columns. Simulator regime IDs select environments only.

MemoryCurve recruited during R0 in two seeds. Recruitment timing therefore did not cleanly track the regime boundaries. All three seeds scored below −90 on frozen R3 return.

The tour reserves 73,568 scalar model parameters, including unused slots. MemoryCurve fingerprints are persistent routing state and appear in the summary. The tour starts with the nominal checkpoint and runs 262,144 transitions per regime. Return evaluation freezes all resident columns. The table gives the peak updated column slices per regime, including the initial nominal cohort.

| Seed | Recruitment regimes | Final columns | Frozen params | Unused params | Peak trainable R0 / R1 / R2 / R3 | Post-acquisition return | Frozen return |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | R0 / R1 / R3 / R3 | 16 | 73568 | 0 | 55176 / 4598 / 4598 / 4598 | 21.1 / -71.0 / 78.7 / -143.8 | 118.9 / -42.1 / 63.6 / -143.8 |
| 1 | R1 / R2 / R2 / R3 | 16 | 73568 | 0 | 55176 / 4598 / 4598 / 4598 | 91.2 / -92.5 / 79.5 / -115.7 | 46.9 / -37.5 / 97.2 / -115.7 |
| 2 | R0 / R1 / R2 / R3 | 16 | 73568 | 0 | 55176 / 4598 / 4598 / 4598 | 171.6 / 79.0 / 129.3 / -92.7 | 118.6 / 61.8 / 111.4 / -92.7 |

## Cost and verification

| Task | TBNet capacity | Final trainable column slices | Inactive slot params | FreeTopo / Mamba / Transformer / GRU capacity |
| --- | --- | --- | --- | --- |
| cards | 62328 | 62328 / 51940 / 62328 | 0 / 10388 / 0 | 64031 / 63253 / 64245 / 60637 |
| repeat | 54912 | 45760 / 45760 / 45760 | 9152 / 9152 / 9152 | 56303 / 55525 / 56517 / 52909 |
| cart | 55008 | 32088 / 32088 / 32088 | 22920 / 22920 / 22920 | 53186 / 55203 / 56195 / 52587 |
| lunar | 55176 | 55176 / 55176 / 55176 | 0 / 0 / 0 | 53764 / 55781 / 56773 / 53165 |

Capacity counts every allocated scalar, including inactive slots and masked recurrent weights. Trainable slices count available columns in the packed optimizer. The categorical tasks use base input retention and leave the two surprise parameters per input connection unused.

| Lunar seed | Route cols | Route edges | Sparse MAC | All live slots | Dense graph MAC | Packed p50 / p95 / p99 µs | Sparse p50 / p95 / p99 µs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 11.52 | 1881.7 | 50339 | 53108 | 62324 | 258.9 / 558.0 / 1411.4 | 474.7 / 948.8 / 2139.4 |
| 1 | 10.26 | 1695.9 | 44854 | 53108 | 62324 | 274.4 / 496.8 / 855.9 | 427.2 / 710.6 / 2137.2 |
| 2 | 11.22 | 1833.5 | 49006 | 53108 | 62324 | 253.8 / 393.9 / 830.8 | 473.7 / 684.4 / 1774.4 |

TBNet used 48,067 effective MACs per Lunar step, 22.9% below the dense directed graph. This convention counts dot products, weighted consensus and one multiply-add per scalar trace update. It excludes the standalone multiply in each trace update, route sorting and other scalar operations. The sparse batch-one path visits only the active entmax support and live edges. PPO and batched evaluation execute padded slots and dormant columns in masked tensors. Sparse streaming took 1.83× as long as packed streaming at median p50. Timings use one Torch thread, 200 warm-up and 1,000 calls per seed.

Packed stream/sequence parity, dormant-state preservation and isolated zero-jump tests passed. Actor and critic maximum differences for mitosis and zero-weight edge addition were exactly 0.0 in both runtimes. Sparse vs packed max absolute difference was 1.2e-07. Pruning nonzero connections can change the policy.

CUDA high-precision-setting tests also had exact zero jumps for births and edge additions. The maximum sequence/stream logit or value difference was 8.6e-05. A separate PPO step updated an admitted child while the frozen columns changed by exactly 0.

## Protocol and reproduction

Reference commit `f46575f7`. Training uses the original simulator, observation encoders, paired environment seeds, rollout / GAE and PPO settings, 64 environments × 32 steps × 4 epochs, 32 environments per minibatch. Per-seed transitions were 1,572,864 Concentration, 393,216 RepeatPrevious, 393,216 CartPole, and 786,432 Lunar nominal. Concentration resets simulator streams and the learning-rate schedule after 393,216 transitions, retaining parameters and Adam. The additional TBNet objectives are a warmed mean active-edge L1 and route concentration penalty, both scaled to 0.0005.

Evaluation uses common categorical sampling uniforms. Lunar corruption starts with the first observation after reset and uses 25% zero dropout, 5% additive ±5 spikes, and 8-step holds. CartPole uses 20% dropout and 5% additive ±4 spikes. The four-regime return reuses the same paired episodes after sequential training. Graph readouts, probe seeds and replays did not select checkpoints.

The six replay scenes share policy seed 0 and environment seed 90000000. Each pane shows the corresponding held-out episode. The scene picker covers nominal, faults and all four frozen return regimes.

Run these commands from the research directory in WSL2. Raw checkpoints, per-update logs and structural events are in `.cache/thousand_brains_v1`.

```bash
bash runs/thousand_brains_v1/run.sh
export PYTHONPATH=.:runs/thousand_brains_v1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.cache/public_bench_venv/bin/python runs/thousand_brains_v1/tbnet_audit.py
.cache/public_bench_venv/bin/python runs/thousand_brains_v1/tbnet_report.py
.cache/public_bench_venv/bin/python runs/thousand_brains_v1/tbnet_replay.py
```

This is offline PyTorch/Gymnasium/POPGym research. Onboard delivery must be compiled C++20. RK3588 real-board numeric parity, latency and jitter, sustained thermal/power behavior, sensor fault and safe recovery validation remain pending. Target control deadlines and board budgets are unset. [Project requirements](../../../../AGENTS.md)
