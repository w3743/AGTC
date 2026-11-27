# FreeTopo on public PPO benchmarks

Three paired training seeds per model, with 32 held-out episodes per seed and condition. The training task, transition count, PPO schedule and scoring code were shared within each cohort.

## Results and replay

![Public benchmark results](public_benchmarks_v1_results.png)

- [Interactive replay](public_benchmarks_replay.html) · four LunarLander views and a step-by-step game of Concentration.
- [LunarLander split-screen GIF](lunarlander_splitscreen.gif) · one fixed held-out episode per condition.
- [Machine-readable results](benchmark_summary.json) · all held-out returns, exact seeds, training curves, checkpoint SHA-256 digests and bank events.
- [Numerical verification](verification.json) · streaming and sequence parity, Entmax gradient check and lifecycle boundary checks.

The replay uses environment seed **90000000**, policy seed **0** and fixed paired action-sampling uniforms. Each quadrant shows the upstream RGB render and actual rewards. The sensor-fault replay switches on after 25 actions to show onset. The fault tables start corrupting at the first observation after reset. The replay keeps terminal frames visible while the other flights finish. Concentration shows the two public card colors and the observed flips and matches. Landed refers to the Box2D terminal state. The 200-point success metric is separate.

## What transferred from the synthetic results?

- **ConcentrationEasy nominal.** MambaSSM and GRU beat FreeTopo by three-seed mean. MambaSSM led with -0.108 versus -0.139 and scored higher in 3/3 paired seeds.
- **RepeatPreviousEasy nominal.** MambaSSM and GRU beat FreeTopo by three-seed mean. MambaSSM led with 0.981 versus -0.257 and scored higher in 3/3 paired seeds.
- **PositionOnlyCartPoleEasy nominal.** GRU and MambaSSM beat FreeTopo by three-seed mean. GRU led with 0.883 versus 0.803 and scored higher in 2/3 paired seeds.
- **PositionOnlyCartPoleEasy sensor faults.** FreeTopo led by mean at 0.641, ahead of GRU at 0.320 in 3/3 paired seeds.
- **LunarLander-v3 nominal.** CausalTransformer, MambaSSM, and GRU beat FreeTopo by three-seed mean. CausalTransformer led with 223.33 versus 80.49 and scored higher in 3/3 paired seeds.
- **LunarLander-v3 sensor faults.** FreeTopo led by mean at 67.61, ahead of GRU at 9.77 in 2/3 paired seeds.
- **Flight tour return R0.** CausalTransformer and MambaSSM beat FreeTopo by three-seed mean. CausalTransformer led with 175.83 versus 97.60 and scored higher in 3/3 paired seeds.
- **Flight tour return R1.** MambaSSM, CausalTransformer, and GRU beat FreeTopo by three-seed mean. MambaSSM led with 54.25 versus -26.98 and scored higher in 2/3 paired seeds.
- **Flight tour return R2.** CausalTransformer and MambaSSM beat FreeTopo by three-seed mean. CausalTransformer led with 132.88 versus 14.87 and scored higher in 3/3 paired seeds.
- **Flight tour return R3.** MambaSSM, CausalTransformer, and GRU beat FreeTopo by three-seed mean. MambaSSM led with -8.66 versus -80.72 and scored higher in 3/3 paired seeds.
- **Flight tour return macro mean.** CausalTransformer and MambaSSM beat FreeTopo by three-seed mean. CausalTransformer led with 81.28 versus 1.19 and scored higher in 3/3 paired seeds.

FreeTopo had the smallest average deterioration across the flight tour (-4.11 points from end-of-acquisition scores). Its acquisition scores averaged 5.30 and its final return averaged 1.19. Preserving low scores offers limited evidence of useful continual control.
Concentration met the descriptive learning gate of at least +0.050 over random on average with improvement in all three paired seeds. The highest mean belonged to MambaSSM, with paired gains of 0.073 / 0.100 / 0.054 and mean **0.076 ± 0.023**. A return advantage can come from avoiding repeated flips. This experiment did not isolate a learned card-matching strategy.

These runs test task-specific memory and control under the stated PPO setup. Three seeds leave close ranks uncertain. The benchmark cannot tell us whether the earlier synthetic gains would recur with different public tasks, a different RL interface or a longer training curriculum.
In RepeatPreviousEasy, the requested suit is the fourth entry from the end of the hand. The general four-tap input convolution in MambaSSM can directly access the corresponding lag. Success on this task is evidence of short-delay recall.

## Suite 1 · POPGym

Entries list **seed 0 / seed 1 / seed 2**, followed by **mean ± sample SD** across seed means. Nominal environments use upstream defaults and raw episodic rewards. PositionOnlyCartPoleEasy was selected as the third task because it adds a fast, continuous-observation POMDP and leaves a meaningful public sensor-fault test alongside two categorical memory games.

| Model | Concentration | RepeatPrevious | PositionOnlyCartPole | CartPole faults |
| --- | ---: | ---: | ---: | ---: |
| Uniform random | -0.199 / -0.178 / -0.175<br>**-0.184 ± 0.013** | -0.460 / -0.503 / -0.521<br>**-0.494 ± 0.031** | 0.098 / 0.111 / 0.109<br>**0.106 ± 0.007** | — |
| FreeTopo | -0.133 / -0.131 / -0.151<br>**-0.139 ± 0.011** | -0.204 / -0.294 / -0.273<br>**-0.257 ± 0.047** | 0.811 / 0.740 / 0.858<br>**0.803 ± 0.059** | 0.656 / 0.663 / 0.602<br>**0.641 ± 0.033** |
| MambaSSM | -0.126 / -0.078 / -0.122<br>**-0.108 ± 0.027** | 1.000 / 0.967 / 0.975<br>**0.981 ± 0.017** | 0.871 / 0.566 / 0.992<br>**0.810 ± 0.220** | 0.396 / 0.150 / 0.309<br>**0.285 ± 0.124** |
| CausalTransformer | -0.135 / -0.166 / -0.136<br>**-0.146 ± 0.018** | -0.475 / -0.361 / -0.500<br>**-0.445 ± 0.074** | 0.443 / 0.552 / 0.466<br>**0.487 ± 0.057** | 0.157 / 0.160 / 0.322<br>**0.213 ± 0.095** |
| GRU | -0.113 / -0.115 / -0.117<br>**-0.115 ± 0.002** | 0.161 / 0.150 / 0.159<br>**0.157 ± 0.006** | 0.970 / 0.840 / 0.839<br>**0.883 ± 0.075** | 0.446 / 0.198 / 0.317<br>**0.320 ± 0.124** |

Concentration and RepeatPrevious expose categorical observations. The continuous fault protocol is inapplicable to both games. CartPole uses independent 20% zero dropout and additive ±4 impulses with 5% probability per channel per step. CartPole corruption is eval-only.

### Concentration budget check

| Model | 393,216 steps | 1,572,864 steps | Extended − initial |
| --- | ---: | ---: | ---: |
| FreeTopo | -0.201 / -0.180 / -0.177<br>**-0.186 ± 0.013** | -0.133 / -0.131 / -0.151<br>**-0.139 ± 0.011** | 0.068 / 0.049 / 0.025<br>**0.047 ± 0.021** |
| MambaSSM | -0.178 / -0.182 / -0.181<br>**-0.180 ± 0.002** | -0.126 / -0.078 / -0.122<br>**-0.108 ± 0.027** | 0.051 / 0.105 / 0.059<br>**0.072 ± 0.029** |
| CausalTransformer | -0.164 / -0.180 / -0.187<br>**-0.177 ± 0.012** | -0.135 / -0.166 / -0.136<br>**-0.146 ± 0.018** | 0.029 / 0.014 / 0.050<br>**0.031 ± 0.018** |
| GRU | -0.183 / -0.185 / -0.151<br>**-0.173 ± 0.019** | -0.113 / -0.115 / -0.117<br>**-0.115 ± 0.002** | 0.069 / 0.070 / 0.034<br>**0.058 ± 0.021** |

After the initial training curves tracked random, all twelve Concentration runs continued from their own policy and Adam checkpoint using the original PPO settings with a fresh, paired training seed block and a shared reset of the learning-rate schedule. Both checkpoints are reported. The extended budget remains below the published 15-million-step scale. [POPGym paper](https://arxiv.org/abs/2303.01859) · [Published PPO comparison](https://openreview.net/pdf?id=It4KL6XnPq)

## Suite 2A and 2B · LunarLander-v3

Stage 2A uses default discrete LunarLander-v3 physics. The success threshold is **episodic reward ≥200**. Crash is a terminal hull contact or leaving the horizontal bounds. Time-limit truncations are separate. Frozen policies receive the same episode seeds and action-sampling uniforms in both conditions. Stage 2B injects 25% zero dropout and 5% ±5 impulses independently per channel, plus 8-step freezes initiated with 3% probability per non-frozen channel. Freeze takes precedence and uses the last clean value before onset. Observations inside Box2D remain unchanged. [Gymnasium LunarLander](https://gymnasium.farama.org/v1.2.2/environments/box2d/lunar_lander/)

| Model | Condition | Return | ≥200 (%) | Crash (%) | Timeout (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FreeTopo | Nominal | 93.14 / 143.82 / 4.51<br>**80.49 ± 70.52** | 21.9 / 53.1 / 0.0<br>**25.0 ± 26.7** | 25.0 / 25.0 / 40.6<br>**30.2 ± 9.0** | 25.0 / 0.0 / 40.6<br>**21.9 ± 20.5** |
| FreeTopo | Faults | 120.52 / 135.85 / -53.55<br>**67.61 ± 105.21** | 31.2 / 40.6 / 0.0<br>**24.0 ± 21.3** | 18.8 / 31.2 / 65.6<br>**38.5 ± 24.3** | 21.9 / 0.0 / 28.1<br>**16.7 ± 14.8** |
| MambaSSM | Nominal | 183.41 / 137.28 / 164.29<br>**161.66 ± 23.18** | 65.6 / 46.9 / 59.4<br>**57.3 ± 9.5** | 9.4 / 34.4 / 31.2<br>**25.0 ± 13.6** | 18.8 / 15.6 / 3.1<br>**12.5 ± 8.3** |
| MambaSSM | Faults | -13.78 / -16.59 / -28.13<br>**-19.50 ± 7.61** | 0.0 / 0.0 / 0.0<br>**0.0 ± 0.0** | 96.9 / 93.8 / 100.0<br>**96.9 ± 3.1** | 3.1 / 6.2 / 0.0<br>**3.1 ± 3.1** |
| CausalTransformer | Nominal | 234.26 / 218.23 / 217.48<br>**223.33 ± 9.48** | 87.5 / 68.8 / 87.5<br>**81.2 ± 10.8** | 9.4 / 3.1 / 9.4<br>**7.3 ± 3.6** | 3.1 / 28.1 / 3.1<br>**11.5 ± 14.4** |
| CausalTransformer | Faults | -36.00 / 2.82 / -25.56<br>**-19.58 ± 20.09** | 0.0 / 0.0 / 0.0<br>**0.0 ± 0.0** | 93.8 / 90.6 / 100.0<br>**94.8 ± 4.8** | 6.2 / 9.4 / 0.0<br>**5.2 ± 4.8** |
| GRU | Nominal | 118.03 / 143.19 / 199.92<br>**153.71 ± 41.95** | 40.6 / 37.5 / 68.8<br>**49.0 ± 17.2** | 34.4 / 18.8 / 12.5<br>**21.9 ± 11.3** | 6.2 / 3.1 / 12.5<br>**7.3 ± 4.8** |
| GRU | Faults | -18.14 / 45.48 / 1.96<br>**9.77 ± 32.52** | 9.4 / 18.8 / 3.1<br>**10.4 ± 7.9** | 90.6 / 75.0 / 96.9<br>**87.5 ± 11.3** | 0.0 / 3.1 / 0.0<br>**1.0 ± 1.8** |

| Model | Fault minus nominal return | Paired seed wins over uniform random in nominal |
| --- | ---: | ---: |
| FreeTopo | 27.38 / -7.97 / -58.06<br>**-12.88 ± 42.93** | 3/3 |
| MambaSSM | -197.18 / -153.87 / -192.42<br>**-181.16 ± 23.75** | 3/3 |
| CausalTransformer | -270.27 / -215.41 / -243.05<br>**-242.91 ± 27.43** | 3/3 |
| GRU | -136.17 / -97.72 / -197.96<br>**-143.95 ± 50.57** | 3/3 |

Uniform random nominal return was -183.46 / -188.59 / -215.43 and mean **-195.83 ± 17.17**.

### Sensor filter diagnostic

On independent random-action trajectories, we compared the filter's output with the original observations under matched inputs. RMSE pools channels in native observation units and therefore weights larger-scale channels more heavily.

| Task | Paired observations | Clean after PredCode | Corrupted input | Corrupted after PredCode |
| --- | ---: | ---: | ---: | ---: |
| popgym-PositionOnlyCartPoleEasy-v0 | 325 | 0.0013 | 0.7719 | 0.0082 |
| LunarLander-v3 | 1549 | 0.1273 | 1.0214 | 0.1349 |

A filter can reduce impulse error while discarding valid discontinuities or flattening repeated measurements. The public observations contain genuine zero values and abrupt dynamics, so the filter's assumptions are imperfect. On clean LunarLander, angular velocity had 0.356 RMSE under the filter, the largest clean error of the eight channels. The full models also differ in their recurrent representation and optimization landscape. These data establish which policies fail the tasks and quantify the signal distortion. Attribution of the return gap to PredCode requires a retrained ablation.

## Suite 2C · Sequential online flight tour

All four start from their frozen Stage 2A snapshots and consume **262,144 new simulator transitions per regime** with the same PPO minibatch and LR schedule. Each update uses the current rollout only. The frozen return pass runs 32 episodes per seed in each regime with fresh recurrent state and no updates or lifecycle changes. Regime identifiers select simulator settings and are excluded from the policies' inputs.

| Regime | Gravity | Wind power | Turbulence | Side-thruster intervention |
| --- | ---: | ---: | ---: | --- |
| R0 Nominal | −10 | off | off | — |
| R1 Heavy + Crosswind | −11.5 | 19 | 1.0 | — |
| R2 Low g + Turbulence | −6 | 5 | 2.0 | — |
| R3 Side fault + Wind | −10 | 17 | 1.5 | Each side-engine command becomes no-op on 50% of steps in expectation |

The R3 action wrapper models intermittent authority at the command boundary. The upstream engine impulse and Box2D dynamics remain intact.

### Frozen return tour

| Model | R0 | R1 | R2 | R3 | Macro mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| FreeTopo | 113.82 / 152.08 / 26.89<br>**97.60 ± 64.15** | -35.80 / -3.52 / -41.63<br>**-26.98 ± 20.52** | 49.92 / 98.37 / -103.68<br>**14.87 ± 105.48** | -109.17 / -107.36 / -25.64<br>**-80.72 ± 47.71** | 4.70 / 34.89 / -36.01<br>**1.19 ± 35.58** |
| MambaSSM | 168.77 / 9.11 / 135.73<br>**104.53 ± 84.28** | 150.07 / -16.40 / 29.07<br>**54.25 ± 86.04** | 146.70 / 22.57 / 91.91<br>**87.06 ± 62.21** | 1.42 / -33.68 / 6.28<br>**-8.66 ± 21.80** | 116.74 / -4.60 / 65.75<br>**59.30 ± 60.93** |
| CausalTransformer | 188.05 / 174.02 / 165.41<br>**175.83 ± 11.43** | 63.11 / -30.93 / 74.44<br>**35.54 ± 57.84** | 91.71 / 150.17 / 156.75<br>**132.88 ± 35.81** | -41.28 / -49.58 / 33.50<br>**-19.12 ± 45.76** | 75.40 / 60.92 / 107.53<br>**81.28 ± 23.85** |
| GRU | -30.49 / -82.05 / 168.57<br>**18.67 ± 132.35** | -47.11 / -32.52 / 36.79<br>**-14.28 ± 44.83** | -37.36 / -99.69 / 168.17<br>**10.37 ± 140.17** | -65.86 / -36.85 / -11.49<br>**-38.07 ± 27.21** | -45.21 / -62.78 / 90.51<br>**-5.83 ± 83.89** |

### Pre-adaptation scores on first arrival

| Model | R0 | R1 | R2 | R3 | Macro mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| FreeTopo | 93.14 / 143.82 / 4.51<br>**80.49 ± 70.52** | -53.37 / -18.27 / -19.90<br>**-30.51 ± 19.81** | 33.76 / 88.41 / 49.40<br>**57.19 ± 28.15** | -135.38 / -69.27 / -30.47<br>**-78.37 ± 53.05** | -15.46 / 36.17 / 0.88<br>**7.20 ± 26.39** |
| MambaSSM | 183.41 / 137.28 / 164.29<br>**161.66 ± 23.18** | -22.35 / 13.06 / 49.42<br>**13.38 ± 35.89** | 219.10 / 149.92 / 202.27<br>**190.43 ± 36.08** | -76.53 / -61.24 / -74.16<br>**-70.64 ± 8.23** | 75.91 / 59.76 / 85.45<br>**73.71 ± 12.99** |
| CausalTransformer | 234.26 / 218.23 / 217.48<br>**223.33 ± 9.48** | 35.48 / 37.43 / 98.70<br>**57.20 ± 35.95** | 210.40 / 185.22 / 200.47<br>**198.70 ± 12.68** | -49.51 / 8.28 / -54.67<br>**-31.97 ± 34.95** | 107.66 / 112.29 / 115.50<br>**111.81 ± 3.94** |
| GRU | 118.03 / 143.19 / 199.92<br>**153.71 ± 41.95** | -44.11 / 50.68 / 50.31<br>**18.96 ± 54.62** | 108.52 / 175.14 / 135.47<br>**139.71 ± 33.51** | -159.73 / -77.66 / -75.26<br>**-104.22 ± 48.09** | 5.68 / 72.84 / 77.61<br>**52.04 ± 40.22** |

### Scores immediately after the regime budget

| Model | R0 | R1 | R2 | R3 | Macro mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| FreeTopo | 120.63 / 144.87 / 61.01<br>**108.84 ± 43.16** | -46.71 / -7.54 / -3.94<br>**-19.39 ± 23.72** | 55.65 / 85.72 / -103.96<br>**12.47 ± 101.95** | -109.17 / -107.36 / -25.64<br>**-80.72 ± 47.71** | 5.10 / 28.92 / -18.13<br>**5.30 ± 23.53** |
| MambaSSM | 176.47 / 126.19 / 196.61<br>**166.42 ± 36.27** | 124.83 / 95.55 / 83.07<br>**101.15 ± 21.44** | 133.49 / 20.68 / 74.23<br>**76.13 ± 56.43** | 1.42 / -33.68 / 6.28<br>**-8.66 ± 21.80** | 109.05 / 52.18 / 90.05<br>**83.76 ± 28.95** |
| CausalTransformer | 212.86 / 166.33 / 198.14<br>**192.44 ± 23.78** | 159.11 / 83.59 / 75.00<br>**105.90 ± 46.28** | 223.61 / 178.62 / 150.40<br>**184.21 ± 36.92** | -41.28 / -49.58 / 33.50<br>**-19.12 ± 45.76** | 138.57 / 94.74 / 114.26<br>**115.86 ± 21.96** |
| GRU | 94.47 / 148.94 / 221.98<br>**155.13 ± 63.98** | 75.99 / 114.58 / 133.58<br>**108.05 ± 29.35** | -81.55 / 208.78 / 200.51<br>**109.25 ± 165.29** | -65.86 / -36.85 / -11.49<br>**-38.07 ± 27.21** | 5.76 / 108.86 / 136.15<br>**83.59 ± 68.77** |

### Frozen return minus immediately after acquisition

| Model | R0 | R1 | R2 | R3 | Macro mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| FreeTopo | -6.81 / 7.20 / -34.11<br>**-11.24 ± 21.01** | 10.91 / 4.01 / -37.69<br>**-7.59 ± 26.30** | -5.73 / 12.64 / 0.29<br>**2.40 ± 9.37** | 0.00 / 0.00 / 0.00<br>**0.00 ± 0.00** | -0.41 / 5.97 / -17.88<br>**-4.11 ± 12.35** |
| MambaSSM | -7.70 / -117.08 / -60.89<br>**-61.89 ± 54.70** | 25.24 / -111.95 / -54.01<br>**-46.90 ± 68.87** | 13.21 / 1.89 / 17.69<br>**10.93 ± 8.14** | 0.00 / 0.00 / 0.00<br>**0.00 ± 0.00** | 7.69 / -56.78 / -24.30<br>**-24.47 ± 32.24** |
| CausalTransformer | -24.81 / 7.70 / -32.73<br>**-16.61 ± 21.42** | -96.00 / -114.52 / -0.56<br>**-70.36 ± 61.15** | -131.90 / -28.45 / 6.35<br>**-51.33 ± 71.91** | 0.00 / 0.00 / 0.00<br>**0.00 ± 0.00** | -63.18 / -33.82 / -6.74<br>**-34.58 ± 28.23** |
| GRU | -124.96 / -230.99 / -53.41<br>**-136.46 ± 89.35** | -123.10 / -147.10 / -96.79<br>**-122.33 ± 25.16** | 44.19 / -308.47 / -32.34<br>**-98.88 ± 185.51** | 0.00 / 0.00 / 0.00<br>**0.00 ± 0.00** | -50.97 / -171.64 / -45.64<br>**-89.42 ± 71.26** |

### FreeTopo bank activity

| Seed | Recruits | Consolidations | Spaced boosts | Deaths | Pressure evictions | Final banks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3 | 4 | 0 | 0 | 0 | 4 |
| 1 | 4 | 4 | 0 | 0 | 0 | 5 |
| 2 | 3 | 4 | 0 | 0 | 0 | 4 |

The tours exercised recruitment and consolidation. All three had zero spaced boosts, natural deaths and pressure evictions. Evidence for spacing and apoptosis comes from the scripted boundary tests. The public tour measured the full strategy's returns.

Bank 0 counts toward consolidation and is pinned. Other slots use the v2 retrievability formula `R = S / (S + d)`, probation/consolidation stability 800/12,000, thresholds 0.15/0.10, 16 consecutive matches after a 256-tick gap and the quadratic boost capped at 128,000. Pressure eviction minimizes `R * (S / 12000)²`. A detector tick is one position in the vectorized rollout with pooled causal innovation features. Training uses the pool only to estimate novelty and bank prototypes. Each policy action and frozen evaluation route uses its own flight's observation history. A PPO transition count substitutes for the native labeled-feedback coverage gate. These four regimes are short relative to the consolidated death horizon of 108,001 idle detector ticks. The report records the events actually exercised. [Native v2 reference](../memory_curve_apoptosis_v2/README.md)

## Model size and forward cost

Entries are exact trainable parameter counts for the nominal policies and steady-state dense forward MACs per step. MACs cover linear maps, weighted reductions and recurrence updates. They exclude nonlinearities, normalization, sorting, copies and simulator work. Transformer uses 64 cached tokens at steady state. FreeTopo executes dense tensor kernels even when the mathematical route is sparse.

| Model | Concentration params / MAC | RepeatPrevious params / MAC | CartPole params / MAC | LunarLander params / MAC |
| --- | ---: | ---: | ---: | ---: |
| FreeTopo | 64,031 / 67,360 | 56,303 / 59,680 | 53,186 / 52,864 | 53,764 / 53,440 |
| MambaSSM | 63,253 / 65,120 | 55,525 / 57,440 | 55,203 / 57,120 | 55,781 / 57,696 |
| CausalTransformer | 64,245 / 72,160 | 56,517 / 64,480 | 56,195 / 64,160 | 56,773 / 64,736 |
| GRU | 60,637 / 60,004 | 52,909 / 52,324 | 52,587 / 52,004 | 53,165 / 52,580 |

| Model | Tour resident parameters | WSL CPU p50 µs | WSL CPU p95 µs | WSL CPU p99 µs |
| --- | ---: | ---: | ---: | ---: |
| FreeTopo | 56,189 | 255.90 | 326.64 | 890.47 |
| MambaSSM | 55,781 | 163.40 | 198.04 | 651.59 |
| CausalTransformer | 56,773 | 209.00 | 272.62 | 890.05 |
| GRU | 53,165 | 117.30 | 189.22 | 367.95 |

CPU latency is the median of the three seed-specific quantiles, batch one, one Torch CPU thread, 200 warm-up and 1,000 measured calls per seed using nominal LunarLander observations. This measures the offline Python policy path. It excludes environment stepping and does not establish a worst-case deadline. The tour FreeTopo reserves five residual actor-critic heads (2,425 parameters). Only the open head is adapted online, with 485 parameters and immutable snapshots of consolidated heads. Baselines keep all policy weights and optimizer moments available for PPO across the tour. This is a comparison of two continual-learning strategies under equal experience and resident model-size budgets.

## Protocol and reproducibility

- **FreeTopo public adaptation.** Sixteen columns use bounded softsign MGU, a slow lane, the original 0.45 gain floor and exact pre-cap 15-way Entmax-1.5. Full Entmax support is used, as requested. The original C++ runtime caps it to two fast columns after projection. Three sparse recurrent neighbors per unit are fixed and their weights trained. Box observations use independent adaptive innovation clamping. Categorical inputs bypass the continuous filter. Both memory games use an eight-row Delta-Rule memory with learned soft read/write addresses from observations. The native reference uses explicit event keys and a different sensor schema. The tour changes the native context cue, coverage and online learner to observation-only signatures and PPO residual heads. Its event results apply to this adaptation of the v1.1 mechanisms. [Native architecture](../../ARCHITECTURE_DECISION.md)
- **Baselines.** MambaSSM is a one-layer Mamba-style selective diagonal SSM with a causal depthwise convolution and input-dependent step size and B/C. It uses a PyTorch scan. CausalTransformer uses one four-head relative-bias causal block with a 64-token KV window. GRU uses the standard reset/update formulation. All four use the same observation encoder, current-observation skip, actor-critic head layout and sampling rule.
- **Training.** 64 independent public env instances, 32 steps per rollout, 32 sequences per minibatch, four PPO epochs, Adam with LR 0.0003 decaying to about 0.000045, γ 0.99, GAE λ 0.95, ratio clip 0.2, entropy 0.01, value coefficient 0.5, gradient norm clip 0.5. Advantage normalization is shared. Training uses a scale of 0.01 for LunarLander rewards and 1 for POPGym. Every result reports the original reward units. Final checkpoints are selected by transition count. The test seeds were fixed before training. No OOD observation was used in training.
- **Budgets.** 393,216 transitions per seed for RepeatPrevious and CartPole, 1,572,864 for Concentration including its extension, and 786,432 for nominal LunarLander. The tour adds 1,048,576 transitions per seed. All three stage-one POPGym tasks and LunarLander start from scratch. The retained comparison uses 50,331,648 training transitions.
- **Observation interface.** Discrete observations are one-hot, MultiDiscrete values are scaled per component, and Box features use upstream values. No task identity, hidden deck state, heuristic demonstrations or action masks enter PPO. Rendering reads match state for the replay alone.
- **Sensor buffer correction.** An initial FreeTopo run could retain a view of a simulator input that was overwritten after inference, falsely triggering hold rejection. PredCode now owns its previous observation. All three FreeTopo LunarLander policies were retrained from their initial seeds, then reran the flight tour. The CartPole trainer already passed independent observation snapshots. Its frozen evaluation was repeated with the ownership fix. Pre-fix results were excluded from the final tables and archived in the ignored raw directory.

| Phase | Launch HEAD | Command |
| --- | --- | --- |
| Initial PPO | `27c3c3a564755733f473e6da7ee3973a99d5f343` | `bash public_benchmark_run.sh train` |
| Continual tour | `8fce721c4908b7a3bcc0c283bc595e54980e9798` | `bash public_benchmark_run.sh tour` |
| Concentration continuation | `b094ce3bce591050424ed1c19734b04dcaa82917` | `bash public_benchmark_run.sh extend-cards` |
| FreeTopo LunarLander reruns after buffer fix | `157abc5fdb9715800d248adbbf57298bdfa618ea` | `public_benchmark.py train --task lunar --family FreeTopo`, then tour per seed |

WSL2 ARM64, Python 3.12.16, torch 2.14.1+cu130, CUDA 13.0, NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU). Upstream packages and checkpoints are listed in the machine-readable summary.

```bash
# From the research directory in WSL2. Install SWIG first if it is unavailable.
/opt/agtc-brain-cuda/bin/python -m venv --without-pip .cache/public_bench_venv
echo /opt/agtc-brain-cuda/lib/python3.12/site-packages > .cache/public_bench_venv/lib/python3.12/site-packages/base-torch.pth
uv pip install --python .cache/public_bench_venv/bin/python 'gymnasium[box2d]==1.2.2' 'popgym==1.0.7' 'pygame==2.6.1' 'imageio==2.38.2' 'matplotlib==3.11.2' 'pillow==13.0.0' 'numpy==2.5.5'
.cache/public_bench_venv/bin/python public_benchmark.py smoke
.cache/public_bench_venv/bin/python public_benchmark_verify.py
bash public_benchmark_run.sh train
bash public_benchmark_run.sh extend-cards
bash public_benchmark_run.sh tour
.cache/public_bench_venv/bin/python public_benchmark_metrics.py
.cache/public_bench_venv/bin/python public_benchmark_visuals.py
.cache/public_bench_venv/bin/python public_benchmark_report.py
```

## AGENTS.md · RK3588 validation pending

This is offline WSL2 research. The onboard implementation must be compiled C++20 for the RK3588 deployment. Real-board numeric parity, sustained latency, jitter, power, thermal limits, sensor-fault behavior and safe-stop/recovery validation remain pending. The target control period, deadlines and resource limits have yet to be set for this public policy. The board baseline and board acceptance remain open. [Project requirements](../../../../AGENTS.md) · [Native acceptance checklist](../../freetopo_v1/README.md#rk3588-acceptance)
