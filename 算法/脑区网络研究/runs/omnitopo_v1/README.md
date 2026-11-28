# OmniTopo v1

Offline recurrent PPO on upstream POPGym and Gymnasium. All formal cells use 32 held-out episodes for each training seed 0, 1 and 2. The seed is the unit of replication.

[Paired episodes](benchmark_summary.json) · [Numerical checks](verification.json) · [Scorecard](omnitopo_v1_results.png) · [Split-screen GIF](omnitopo_splitscreen.gif) · [Standalone replay](omnitopo_replay.html)

At 1×, OmniTopo had the highest three-seed mean on Tour raw macro, Tour guarded macro. The per-task table shows the remaining gaps.
Held-out regressions at 10× appeared on Lunar clean, raw (CausalTransformer -25.25) · Lunar clean, guarded (CausalTransformer -25.25) · Lunar faults, raw (CausalTransformer -2.85, GRU -0.67) · Lunar faults, guarded (CausalTransformer -64.98).
The 1× standard OmniTopo tour macro was 98.80, versus 81.28 for CausalTransformer. OmniTopo hard argmax averaged 102.66 and NNLS frozen R3 averaged -19.32.
The 10× standard OmniTopo tour macro was 103.43, versus 116.85 for MambaSSM. OmniTopo hard argmax averaged 115.26 and NNLS frozen R3 averaged -11.64.
Against CausalTransformer, the best composition control, NNLS led by +3.24 with 1/3 seed wins.
On the unseen composite, NNLS minus hard argmax was +22.83 points with 2/3 seed wins. This ablation shares the same checkpoint.

## Seed 0 configuration gate

Both pilots used the full paired budgets and 32 held-out episodes starting at 95,000,000. The selected unified configuration bounds the shared post-FFN representation with tanh. All three gates passed before formal training. The seed 0 checkpoints were reused as-is.

| Task | Linear output | Bounded output | Gate |
| --- | --- | --- | --- |
| lunar | 278.7087 | 221.4510 | 200.0000 |
| repeat | 0.9974 | 0.9674 | 0.9000 |
| cart | 0.8673 | 0.9508 | 0.8800 |

## 1× matched results

Return is averaged across training-seed means. Raw and guarded faults use the same corruption draws.

| Metric | OmniTopo | CausalTransformer | MambaSSM | GRU | FreeTopo v1.1 | TBNet-v2 |
| --- | --- | --- | --- | --- | --- | --- |
| Concentration | -0.158 | -0.146 | -0.108 | -0.115 | -0.139 | -0.130 |
| RepeatPrevious | 0.976 | -0.445 | 0.981 | 0.157 | -0.257 | 0.944 |
| CartPole clean, raw | 0.872 | 0.487 | 0.810 | 0.883 | 0.803 | 0.926 |
| CartPole clean, guarded | 0.872 | 0.487 | 0.810 | 0.883 | 0.803 | 0.926 |
| CartPole faults, raw | 0.320 | 0.213 | 0.285 | 0.320 | 0.641 | 0.344 |
| CartPole faults, guarded | 0.778 | 0.422 | 0.735 | 0.779 | 0.665 | 0.840 |
| Lunar clean, raw | 166.61 | 223.33 | 161.66 | 153.71 | 80.49 | 108.69 |
| Lunar clean, guarded | 166.61 | 223.33 | 161.66 | 153.71 | 80.49 | 108.69 |
| Lunar faults, raw | -18.52 | -19.58 | -19.50 | 9.77 | 67.61 | -35.42 |
| Lunar faults, guarded | 116.98 | 220.32 | 132.86 | 153.16 | 68.37 | 108.25 |
| Tour raw macro | 98.80 | 81.28 | 59.30 | -5.83 | 1.19 | 61.65 |
| Tour guarded macro | 98.80 | 81.28 | 59.30 | -5.83 | 1.59 | 61.65 |

## Paired parameter scaling

Each cell shows 1× → 10× with the signed change in parentheses. Seed deltas and matched training budgets are below. Distinguishing overfitting from PPO optimization difficulty requires evidence beyond held-out declines.

| Metric | OmniTopo | CausalTransformer | MambaSSM | GRU |
| --- | --- | --- | --- | --- |
| Concentration | -0.158 → -0.103 (+0.055) | -0.146 → -0.131 (+0.015) | -0.108 → -0.035 (+0.074) | -0.115 → -0.036 (+0.079) |
| Lunar clean, raw | 166.61 → 223.75 (+57.14) | 223.33 → 198.08 (-25.25) | 161.66 → 191.96 (+30.31) | 153.71 → 227.34 (+73.63) |
| Lunar clean, guarded | 166.61 → 223.75 (+57.14) | 223.33 → 198.08 (-25.25) | 161.66 → 191.96 (+30.31) | 153.71 → 227.34 (+73.63) |
| Lunar faults, raw | -18.52 → 0.97 (+19.49) | -19.58 → -22.43 (-2.85) | -19.50 → -4.23 (+15.27) | 9.77 → 9.10 (-0.67) |
| Lunar faults, guarded | 116.98 → 163.89 (+46.91) | 220.32 → 155.34 (-64.98) | 132.86 → 183.63 (+50.76) | 153.16 → 187.41 (+34.25) |
| Tour raw macro | 98.80 → 103.43 (+4.63) | 81.28 → 97.00 (+15.72) | 59.30 → 116.85 (+57.55) | -5.83 → 84.68 (+90.51) |
| Tour guarded macro | 98.80 → 103.43 (+4.63) | 81.28 → 97.00 (+15.72) | 59.30 → 116.85 (+57.55) | -5.83 → 84.68 (+90.51) |


| Family | Cards 1× | Cards 10× | Lunar 1× | Lunar 10× |
| --- | --- | --- | --- | --- |
| OmniTopo | 63,909 | 581,761 | 57,973 | 563,313 |
| CausalTransformer | 64,245 | 580,137 | 56,773 | 557,257 |
| MambaSSM | 63,253 | 576,381 | 55,781 | 553,501 |
| GRU | 60,637 | 589,593 | 53,165 | 566,713 |

### Concentration completion

Matched pairs are counted at the end of each held-out episode. There are 26 pairs per deck.

| Family | Pairs 1× | Pairs 10× | Completed decks 1× | Completed decks 10× |
| --- | --- | --- | --- | --- |
| OmniTopo | 14.55 | 15.50 | 0.0% | 0.0% |
| CausalTransformer | 14.76 | 15.02 | 0.0% | 0.0% |
| MambaSSM | 15.40 | 16.69 | 0.0% | 0.0% |
| GRU | 15.28 | 16.65 | 0.0% | 0.0% |

### Seed-level OmniTopo


| Scale | Metric | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- | --- |
| 1× | Concentration | -0.166 | -0.161 | -0.146 |
| 1× | RepeatPrevious | 0.967 | 0.987 | 0.973 |
| 1× | CartPole clean, raw | 0.968 | 0.663 | 0.985 |
| 1× | CartPole clean, guarded | 0.968 | 0.663 | 0.985 |
| 1× | CartPole faults, raw | 0.410 | 0.285 | 0.264 |
| 1× | CartPole faults, guarded | 0.873 | 0.592 | 0.868 |
| 1× | Lunar clean, raw | 206.48 | 122.16 | 171.18 |
| 1× | Lunar clean, guarded | 206.48 | 122.16 | 171.18 |
| 1× | Lunar faults, raw | -16.58 | -25.11 | -13.86 |
| 1× | Lunar faults, guarded | 149.95 | 95.17 | 105.82 |
| 1× | Tour raw macro | 139.66 | 49.72 | 107.03 |
| 1× | Tour guarded macro | 139.66 | 49.72 | 107.03 |
| 10× | Concentration | -0.080 | -0.131 | -0.098 |
| 10× | Lunar clean, raw | 205.30 | 237.87 | 228.07 |
| 10× | Lunar clean, guarded | 205.30 | 237.87 | 228.07 |
| 10× | Lunar faults, raw | 7.69 | -16.27 | 11.49 |
| 10× | Lunar faults, guarded | 160.34 | 147.71 | 183.62 |
| 10× | Tour raw macro | 37.84 | 116.51 | 155.95 |
| 10× | Tour guarded macro | 37.84 | 116.51 | 155.95 |

### Paired scaling deltas by seed


| Metric | Family | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- | --- |
| Concentration | OmniTopo | +0.087 | +0.030 | +0.048 |
| Concentration | CausalTransformer | -0.005 | +0.055 | -0.005 |
| Concentration | MambaSSM | +0.105 | +0.038 | +0.078 |
| Concentration | GRU | +0.083 | +0.081 | +0.072 |
| Lunar clean, raw | OmniTopo | -1.18 | +115.71 | +56.89 |
| Lunar clean, raw | CausalTransformer | -77.06 | -13.19 | +14.50 |
| Lunar clean, raw | MambaSSM | +38.78 | +42.74 | +9.39 |
| Lunar clean, raw | GRU | +127.37 | +91.13 | +2.38 |
| Lunar clean, guarded | OmniTopo | -1.18 | +115.71 | +56.89 |
| Lunar clean, guarded | CausalTransformer | -77.06 | -13.19 | +14.50 |
| Lunar clean, guarded | MambaSSM | +38.78 | +42.74 | +9.39 |
| Lunar clean, guarded | GRU | +127.37 | +91.13 | +2.38 |
| Lunar faults, raw | OmniTopo | +24.27 | +8.84 | +25.35 |
| Lunar faults, raw | CausalTransformer | +29.93 | -20.46 | -18.02 |
| Lunar faults, raw | MambaSSM | +5.38 | +13.95 | +26.50 |
| Lunar faults, raw | GRU | +0.59 | -7.64 | +5.04 |
| Lunar faults, guarded | OmniTopo | +10.39 | +52.53 | +77.80 |
| Lunar faults, guarded | CausalTransformer | -71.37 | -86.38 | -37.21 |
| Lunar faults, guarded | MambaSSM | +42.56 | +57.62 | +52.11 |
| Lunar faults, guarded | GRU | +81.81 | +49.55 | -28.60 |
| Tour raw macro | OmniTopo | -101.82 | +66.79 | +48.92 |
| Tour raw macro | CausalTransformer | +58.78 | -2.81 | -8.83 |
| Tour raw macro | MambaSSM | -57.55 | +110.65 | +119.56 |
| Tour raw macro | GRU | +165.96 | +79.48 | +26.09 |
| Tour guarded macro | OmniTopo | -101.82 | +66.79 | +48.92 |
| Tour guarded macro | CausalTransformer | +58.78 | -2.81 | -8.83 |
| Tour guarded macro | MambaSSM | -57.55 | +110.65 | +119.56 |
| Tour guarded macro | GRU | +165.96 | +79.48 | +26.09 |

## Standard frozen return tour

R0 retention is frozen R0 minus its immediate post-acquisition return. Guarded retention uses the raw acquisition reference. Every regime uses the same held-out seeds.

| Scale | Policy | Route | R0 | R1 | R2 | R3 | Macro | R0 retention Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1× | OmniTopo | NNLS raw | 193.34 | 78.26 | 142.94 | -19.32 | 98.80 | -4.62 |
| 1× | OmniTopo | argmax | 200.88 | 70.24 | 140.98 | -1.44 | 102.66 | 2.92 |
| 1× | OmniTopo | guarded | 193.34 | 78.26 | 142.94 | -19.32 | 98.80 | -4.62 |
| 1× | CausalTransformer | raw | 175.83 | 35.54 | 132.88 | -19.12 | 81.28 | -16.61 |
| 1× | CausalTransformer | guarded | 175.83 | 35.54 | 132.88 | -19.12 | 81.28 | -16.61 |
| 1× | MambaSSM | raw | 104.53 | 54.25 | 87.06 | -8.66 | 59.30 | -61.89 |
| 1× | MambaSSM | guarded | 104.53 | 54.25 | 87.06 | -8.66 | 59.30 | -61.89 |
| 1× | GRU | raw | 18.67 | -14.28 | 10.37 | -38.07 | -5.83 | -136.46 |
| 1× | GRU | guarded | 18.67 | -14.28 | 10.37 | -38.07 | -5.83 | -136.46 |
| 1× | FreeTopo v1.1 | raw | 97.60 | -26.98 | 14.87 | -80.72 | 1.19 | -11.24 |
| 1× | FreeTopo v1.1 | guarded | 97.60 | -26.98 | 14.87 | -79.13 | 1.59 | -11.24 |
| 1× | TBNet-v2 | raw | 181.20 | 37.70 | 142.98 | -115.30 | 61.65 | -5.55 |
| 1× | TBNet-v2 | guarded | 181.20 | 37.70 | 142.98 | -115.30 | 61.65 | -5.55 |
| 10× | OmniTopo | NNLS raw | 202.15 | 117.58 | 105.65 | -11.64 | 103.43 | 0.78 |
| 10× | OmniTopo | argmax | 225.45 | 137.89 | 103.39 | -5.69 | 115.26 | 24.08 |
| 10× | OmniTopo | guarded | 202.15 | 117.58 | 105.65 | -11.64 | 103.43 | 0.78 |
| 10× | CausalTransformer | raw | 187.91 | 64.37 | 120.00 | 15.71 | 97.00 | -13.56 |
| 10× | CausalTransformer | guarded | 187.91 | 64.37 | 120.00 | 15.71 | 97.00 | -13.56 |
| 10× | MambaSSM | raw | 185.38 | 100.85 | 149.52 | 31.65 | 116.85 | 0.87 |
| 10× | MambaSSM | guarded | 185.38 | 100.85 | 149.52 | 31.65 | 116.85 | 0.87 |
| 10× | GRU | raw | 154.42 | 56.47 | 93.97 | 33.86 | 84.68 | -70.02 |
| 10× | GRU | guarded | 154.42 | 56.47 | 93.97 | 33.86 | 84.68 | -70.02 |


| Scale | Seed | Recruitment by phase / update | R0 NNLS retention Δ | Bitwise checks | Peak policy + physics params |
| --- | --- | --- | --- | --- | --- |
| 1× | 0 | R1@133, R2@261, R3@389 | -4.69 | 512 | 91,217 |
| 1× | 1 | R1@133, R2@261 | -9.15 | 512 | 80,250 |
| 1× | 2 | R1@133, R2@298 | -0.02 | 512 | 80,250 |
| 10× | 0 | R1@133, R2@268, R3@391 | -31.28 | 512 | 834,337 |
| 10× | 1 | R1@133, R2@261, R3@426 | +5.99 | 512 | 834,337 |
| 10× | 2 | R1@133, R2@284 | +27.62 | 512 | 744,110 |

## Zero-shot gravity plus crosswind

After nominal pretraining, the controlled tour gave every policy 262,144 transitions each on nominal, gravity −11.8, and crosswind 19 with zero turbulence. Frozen evaluation then combined gravity −11.8 with crosswind 19, the first time any policy saw the composite. The two OmniTopo routes share each checkpoint. Hard argmax applies a unit coefficient to the most active bank when the fit activates at least one bank.

| 1× policy | Route | Nominal | Gravity | Crosswind | Composite | Composite seeds 0 / 1 / 2 |
| --- | --- | --- | --- | --- | --- | --- |
| OmniTopo | NNLS raw | 183.66 | 197.55 | 143.54 | 122.64 | 146.56 / 91.57 / 129.79 |
| OmniTopo | argmax | 213.09 | 212.36 | 144.52 | 99.81 | 110.55 / 53.73 / 135.16 |
| OmniTopo | guarded | 183.66 | 197.55 | 143.54 | 122.64 | 146.56 / 91.57 / 129.79 |
| CausalTransformer | raw | 230.20 | 170.50 | 178.33 | 119.40 | 125.78 / 99.80 / 132.63 |
| CausalTransformer | guarded | 230.20 | 170.50 | 178.33 | 119.40 | 125.78 / 99.80 / 132.63 |
| MambaSSM | raw | 198.07 | 121.52 | 154.35 | 84.69 | 96.52 / 83.61 / 73.95 |
| MambaSSM | guarded | 198.07 | 121.52 | 154.35 | 84.69 | 96.52 / 83.61 / 73.95 |
| GRU | raw | 194.35 | 116.19 | 111.09 | 56.33 | 21.04 / 26.71 / 121.24 |
| GRU | guarded | 194.35 | 116.19 | 111.09 | 56.33 | 21.04 / 26.71 / 121.24 |

Composite joint activation counts only in-flight ticks with two or more α coefficients above 0.05. Positive coefficients indicate dynamics fit, which can differ from policy benefit.

| Seed | Mean α by slot | Joint activation | Recruitment by phase / update |
| --- | --- | --- | --- |
| 0 | 0.519 / 0.641 / 0.000 / 0.000 | 49.5% | R1@140, R2@263 |
| 1 | 0.760 / 0.649 / 0.000 / 0.000 | 60.4% | R1@133, R2@261 |
| 2 | 0.786 / 0.905 / 0.000 / 0.000 | 77.4% | R1@141, R2@264 |

## Engineering evidence


| Scale | Base policy | Policy per adapter | Forward model per bank | Birth jump | Base effective / dense MACs | Expanded effective / dense MACs | Batch-1 CPU raw p50 / p99 | Expanded raw p50 / p99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1× | 57,973 | 10,624 | 343 | 0.0 | 62,593 / 65,408 | 80,903 / 96,815 | 316.2 / 1457.6 µs | 748.5 / 2954.8 µs |
| 10× | 563,313 | 89,884 | 343 | 0.0 | 582,301 / 591,096 | 720,462 / 859,371 | 525.2 / 2180.3 µs | 1037.6 / 3490.4 µs |


| Guard audit | Random clean RMSE | Omni nominal max clean RMSE | Nominal runs |
| --- | --- | --- | --- |
| lunar | 0.00000000 | 0.00000000 | 6 |
| cart | 0.00000000 | 0.00000000 | 3 |


| Scale | Expanded routing p50 / p99 | Forward MACs per airborne tick |
| --- | --- | --- |
| 1× | 132.1 / 608.9 µs | 1304 |
| 10× | 89.2 / 604.5 µs | 1304 |

Dense MACs count a full 64-step attention window, recurrence, dense layers and all resident adapter kernels. Effective MACs count unmasked tokens and nonzero-weight adapters. The routing measurements cover the forward predictors and bounded fit. Host latency includes the Python controller and optionally the guard and routing. Each latency trace uses a single CPU thread, 200 warm-up steps and 1,800 measured steps.

## Learning and routing protocol

The simulator driver uses regime IDs for physics, reset seeds, and audit labels. Policy inputs contain observations and, after expansion, weights derived from past airborne transitions and commanded actions. The detector receives observations, commanded actions and reset flags. A synchronized reset clears transient evidence. The fixed first 4,096-tick clock defines nominal calibration, following v2.

The shared block combines a selective SSM with a causal depthwise 4-tap convolution and 64-token relative-bias attention. A gate fuses both streams before a SwiGLU FFN. Each bank adds independent hidden and actor/critic residuals. A new bank initializes both outputs to zero. Forward models predict action-conditioned residual acceleration about a kinematic integrator. Routing solves a bounded L1-penalized fit on an EMA of past objectives. The v2 novelty test also checks what is unexplained by the bounded residual projection. MemoryCurve v2 applies power-law retention and spacing credit. Bank 0 stays pinned.

PPO uses 64 environments × 32 steps, four epochs, 32-environment minibatches, Adam with learning rate 0.0003 annealed by 85%, and the archived train/evaluation seeds. Nominal transition budgets are 1,572,864 for Concentration, 393,216 each for RepeatPrevious and CartPole, and 786,432 for Lunar. The tour uses 262,144 per regime. Control policies carry their Adam state from nominal PPO into their tour. OmniTopo updates Bank 0 during nominal tour calibration and only the open adapter afterward. Between acquisitions, trajectories are collected with all policy parameters frozen. MambaSSM 10× uses the same affine recurrence and its CUDA scan regroups FP32 arithmetic. CPU rollout uses the archived arithmetic.

## Reproduction and RK3588 status

Run from the research directory with the archived WSL environment. The run.sh phases are pilot, nominal, tours, score, verify, replay and report.

This is offline PyTorch/Gymnasium/POPGym research. Onboard delivery requires a compiled C++20 implementation for RK3588. Real-board numerical parity, latency tails, resources, thermals and fault recovery remain pending. The vehicle control-period limits and real-time worst-case latency budget are pending.
