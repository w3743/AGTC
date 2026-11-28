# TBNet-v2 sensorimotor benchmark

**NO-GO for introducing `M_κ³`.** TBNet-v2 averaged 108.69 on nominal LunarLander, 0.9440 on RepeatPrevious and 61.65 on the frozen flight tour. R0/R1/R2/R3 recruitment was 0 / 3 / 3 / 3 of 3 seeds. The independent clean random-action Lunar probe measured 0.0000 RMSE.

| Gate | Result |
| --- | --- |
| Nominal Lunar ≥180 and RepeatPrevious ≥0.82 | Miss |
| No R0 recruitment, all three shifts detected and frozen macro above Transformer | Miss |
| Clean RMSE limits and ≥150 guarded Lunar return for v2, Mamba and Transformer | Miss |
| Match or beat FixedDense at lower effective MACs | Miss |

**Offline evidence.** PyTorch, Gymnasium and POPGym research on WSL2. Onboard delivery must be compiled C++20. RK3588 latency, temperature, determinism, fault behavior and vehicle acceptance remain pending.

[Scorecard](thousand_brains_v2_results.png) · [Split-screen GIF](tbnet_v2_splitscreen.gif) · [Standalone replay](thousand_brains_v2_replay.html) · [Episode-level results](benchmark_summary.json) · [Numerical verification](verification.json)

## Protocol and pilot

Concentration 1,572,864. RepeatPrevious and CartPole 393,216 each. Lunar nominal 786,432. Continual flight 262,144 per regime. Every formal seed cell averages 32 held-out episodes. Seeds 0, 1 and 2, paired environment resets, action draws, fault streams and PPO budgets match the archived benchmark. CartPole returns retain the upstream normalized scale. Mean ± SD is across the three trained seeds.

The nominal model starts with two homogeneous 40-unit pre-normalized GRU-like columns, admits up to six by metabolic mitosis and keeps eight live recurrent inputs per gate unit through RigL. Entmax-1.5 weights the column states into an RMS-normalized consensus. Each supported column votes using its state and the lateral difference from consensus. A two-layer observation anchor and bounded routed critic residual smooth critic changes. FixedDense keeps the same shared path and resident capacity with all six columns and dense recurrence from the start.

Pilot training used seed 0 with full paired transition budgets. Pilot evaluation used 32 distinct episodes beginning at 95,000,000. The formal episode stream starts at 90,000,000. Pilot targets were 170 Lunar and 0.80 RepeatPrevious.

| Pilot | Design | Lunar | RepeatPrevious |
| --- | --- | ---: | ---: |
| A | Three columns, SiLU observation anchor | 147.88 | 0.8685 |
| B | Consensus added to a wider shared anchor | 94.51 | 0.7695 |
| C | Three columns, tanh anchor | 126.12 | 0.7344 |
| D | Two columns, stronger update gate | 163.25 | 0.9635 |
| E | Wider tanh anchor and tanh votes | 126.94 | 0.5911 |
| F | Two columns, reduced critic residual and tapered RigL | 112.30 | 0.9753 |
| G | Two columns, larger recurrent RMS floor | 181.06 | 0.5299 |

The presweep selection uses D for one-hot observations and G for continuous observations. The recurrent RMS floor is the only difference between D (0.10) and G (0.20). No uniform pilot cleared both targets. This input-type setting was selected from the pilots. The Lunar and Repeat seed-0 checkpoints are reused in the formal score with a fresh held-out episode stream.

## Public tasks and zero-curriculum sensor faults

| Task | Policy | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
| --- | --- | ---: | ---: | ---: | ---: |
| Concentration | FreeTopo v1.1 | -0.1334 | -0.1310 | -0.1514 | -0.1386 ± 0.0112 |
| Concentration | TBNet v1 | -0.1529 | -0.1487 | -0.1743 | -0.1587 ± 0.0137 |
| Concentration | TBNet-Clean | -0.1896 | -0.1496 | -0.1599 | -0.1664 ± 0.0208 |
| Concentration | TBNet-v2 | -0.1238 | -0.1514 | -0.1151 | -0.1301 ± 0.0190 |
| Concentration | MambaSSM | -0.1262 | -0.0775 | -0.1217 | -0.1085 ± 0.0269 |
| Concentration | CausalTransformer | -0.1346 | -0.1659 | -0.1364 | -0.1456 ± 0.0175 |
| Concentration | GRU | -0.1133 | -0.1151 | -0.1166 | -0.1150 ± 0.0017 |
| RepeatPrevious | FreeTopo v1.1 | -0.2044 | -0.2943 | -0.2734 | -0.2574 ± 0.0470 |
| RepeatPrevious | TBNet v1 | -0.1172 | 0.0951 | -0.2305 | -0.0842 ± 0.1652 |
| RepeatPrevious | TBNet-Clean | 0.9219 | 0.7513 | 0.8438 | 0.8390 ± 0.0854 |
| RepeatPrevious | TBNet-v2 | 0.9727 | 0.9036 | 0.9557 | 0.9440 ± 0.0360 |
| RepeatPrevious | MambaSSM | 1.0000 | 0.9674 | 0.9753 | 0.9809 ± 0.0170 |
| RepeatPrevious | CausalTransformer | -0.4753 | -0.3607 | -0.5000 | -0.4453 ± 0.0743 |
| RepeatPrevious | GRU | 0.1615 | 0.1497 | 0.1589 | 0.1567 ± 0.0062 |
| CartPole nominal | FreeTopo v1.1 | 0.8111 | 0.7397 | 0.8575 | 0.8028 ± 0.0593 |
| CartPole nominal | TBNet v1 | 0.8422 | 0.9194 | 0.5914 | 0.7843 ± 0.1715 |
| CartPole nominal | TBNet-Clean | 0.7731 | 0.7439 | 0.7364 | 0.7511 ± 0.0194 |
| CartPole nominal | TBNet-v2 | 0.9711 | 0.8711 | 0.9359 | 0.9260 ± 0.0507 |
| CartPole nominal | MambaSSM | 0.8706 | 0.5661 | 0.9923 | 0.8097 ± 0.2196 |
| CartPole nominal | CausalTransformer | 0.4433 | 0.5522 | 0.4658 | 0.4871 ± 0.0575 |
| CartPole nominal | GRU | 0.9705 | 0.8405 | 0.8394 | 0.8834 ± 0.0754 |
| CartPole raw faults | FreeTopo v1.1 | 0.6563 | 0.6631 | 0.6023 | 0.6406 ± 0.0333 |
| CartPole raw faults | TBNet v1 | 0.4241 | 0.5681 | 0.3566 | 0.4496 ± 0.1081 |
| CartPole raw faults | TBNet-Clean | 0.3402 | 0.3861 | 0.2956 | 0.3406 ± 0.0452 |
| CartPole raw faults | TBNet-v2 | 0.3492 | 0.3817 | 0.2998 | 0.3436 ± 0.0412 |
| CartPole raw faults | MambaSSM | 0.3959 | 0.1505 | 0.3086 | 0.2850 ± 0.1244 |
| CartPole raw faults | CausalTransformer | 0.1567 | 0.1602 | 0.3223 | 0.2131 ± 0.0946 |
| CartPole raw faults | GRU | 0.4456 | 0.1978 | 0.3172 | 0.3202 ± 0.1239 |
| CartPole guarded | TBNet-Clean | 0.6927 | 0.7081 | 0.7384 | 0.7131 ± 0.0233 |
| CartPole guarded | TBNet-v2 | 0.8666 | 0.7509 | 0.9031 | 0.8402 ± 0.0794 |
| CartPole guarded | MambaSSM | 0.7975 | 0.4391 | 0.9686 | 0.7351 ± 0.2702 |
| CartPole guarded | CausalTransformer | 0.3964 | 0.4736 | 0.3948 | 0.4216 ± 0.0450 |
| Lunar nominal | FreeTopo v1.1 | 93.14 | 143.82 | 4.51 | 80.49 ± 70.52 |
| Lunar nominal | TBNet v1 | 123.66 | 108.47 | -5.60 | 75.51 ± 70.65 |
| Lunar nominal | TBNet-Clean | 64.20 | 122.83 | 170.00 | 119.01 ± 53.00 |
| Lunar nominal | TBNet-v2 | 132.86 | 71.47 | 121.74 | 108.69 ± 32.71 |
| Lunar nominal | MambaSSM | 183.41 | 137.28 | 164.29 | 161.66 ± 23.18 |
| Lunar nominal | CausalTransformer | 234.26 | 218.23 | 217.48 | 223.33 ± 9.48 |
| Lunar nominal | GRU | 118.03 | 143.19 | 199.92 | 153.71 ± 41.95 |
| Lunar raw faults | FreeTopo v1.1 | 120.52 | 135.85 | -53.55 | 67.61 ± 105.21 |
| Lunar raw faults | TBNet v1 | -48.73 | -78.26 | -77.41 | -68.13 ± 16.81 |
| Lunar raw faults | TBNet-Clean | -15.97 | 9.74 | -6.43 | -4.22 ± 12.99 |
| Lunar raw faults | TBNet-v2 | -55.59 | -10.82 | -39.84 | -35.42 ± 22.71 |
| Lunar raw faults | MambaSSM | -13.78 | -16.59 | -28.13 | -19.50 ± 7.61 |
| Lunar raw faults | CausalTransformer | -36.00 | 2.82 | -25.56 | -19.58 ± 20.09 |
| Lunar raw faults | GRU | -18.14 | 45.48 | 1.96 | 9.77 ± 32.52 |
| Lunar guarded | TBNet-Clean | 83.92 | 141.28 | 195.77 | 140.32 ± 55.93 |
| Lunar guarded | TBNet-v2 | 177.53 | 49.56 | 97.65 | 108.25 ± 64.64 |
| Lunar guarded | MambaSSM | 154.62 | 133.54 | 110.43 | 132.86 ± 22.11 |
| Lunar guarded | CausalTransformer | 223.79 | 222.27 | 214.90 | 220.32 ± 4.75 |

The same upgraded guard is applied to v2, Clean, Mamba and Transformer. The saved nominal and raw baseline returns are reused. The reference probe uses the original 16 random-action flights. The Lunar guard calibrates a widened innovation envelope and separate airborne/contact continuity tolerances on 256 disjoint clean exploratory flights. Gyroscope spikes retain the original innovation threshold and must pass the continuity test to be rescued. CartPole uses the original calibrated position guard.

| Probe | Clean input RMSE, old → new | Raw fault RMSE | Guarded fault RMSE, old → new |
| --- | ---: | ---: | ---: |
| cart random action | 0.0000 → 0.0000 | 0.7719 | 0.0181 → 0.0181 |
| lunar random action | 0.1270 → 0.0000 | 1.0214 | 0.1382 → 0.1238 |

| Nominal guard probe | Episodes | Changed channels across all steps | Max seed RMSE |
| --- | ---: | ---: | ---: |
| cart · TBNet-v2 | 96 | 0 | 0.00000 |
| cart · TBNet-Clean | 96 | 0 | 0.00000 |
| lunar · TBNet-v2 | 96 | 0 | 0.00000 |
| lunar · TBNet-Clean | 96 | 0 | 0.00000 |

## Continual flight and MemoryCurve v2

| Policy | Frozen R0 | Frozen R1 | Frozen R2 | Frozen R3 | Macro | Retention Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FreeTopo v1.1 | 97.60 ± 64.15 | -26.98 ± 20.52 | 14.87 ± 105.48 | -80.72 ± 47.71 | 1.19 ± 35.58 | -4.11 ± 12.35 |
| TBNet v1 | 94.80 ± 41.46 | -5.96 ± 58.74 | 90.72 ± 24.53 | -117.40 ± 25.63 | 15.54 ± 29.67 | 4.33 ± 25.07 |
| TBNet-Clean | 130.85 ± 43.41 | 11.06 ± 51.02 | 118.13 ± 70.33 | -60.98 ± 25.43 | 49.77 ± 46.16 | -4.53 ± 3.37 |
| TBNet-v2 | 181.20 ± 2.60 | 37.70 ± 68.24 | 142.98 ± 52.76 | -115.30 ± 74.37 | 61.65 ± 38.51 | -0.79 ± 4.38 |
| MambaSSM | 104.53 ± 84.28 | 54.25 ± 86.04 | 87.06 ± 62.21 | -8.66 ± 21.80 | 59.30 ± 60.93 | -24.47 ± 32.24 |
| CausalTransformer | 175.83 ± 11.43 | 35.54 ± 57.84 | 132.88 ± 35.81 | -19.12 ± 45.76 | 81.28 ± 23.85 | -34.58 ± 28.23 |
| GRU | 18.67 ± 132.35 | -14.28 ± 44.83 | 10.37 ± 140.17 | -38.07 ± 27.21 | -5.83 ± 83.89 | -89.42 ± 71.26 |

Retention Δ is frozen return minus immediate post-acquisition return. Each forward model has 343 parameters. It estimates velocity deltas from observations and the commanded action via online MSE, and reconstructs position deltas via the simulator's kinematic units. Airborne transitions supply residuals. The detector tracks action-wise residual bias and MSE, calibrates nominal p99 with a 15% margin and confirms the anomaly before recruitment. The initial calibration window is a fixed causal clock. Regime IDs are used by the simulator driver and audit log. Frozen routing uses independent per-episode EMA, with Bank 0 as the warm-up fallback. Frozen bank predictors and weights stayed bitwise fixed.

A seed-0 detector diagnostic recruited a duplicate immediately after settling R2. The final detector uses the existing 256-tick MemoryCurve gap as a cooldown after any non-nominal consolidation. This change used the training event trace. The final return episodes use the paired archive stream.

| Seed | Recruitment | Frozen R0/R1/R2/R3 | Macro | Retention Δ R0/R1/R2/R3 | Consolidate / spacing / death / eviction / unfinished | Resident forward / total params |
| --- | --- | --- | ---: | --- | --- | ---: |
| 0 | R1→B1 @ 133, R2→B2 @ 261, R3→B3 @ 396 | +179.82 / +7.89 / +82.18 / -106.39 | 40.87 | -5.47 / -1.49 / -0.05 / +0.00 | 4 / 0 / 0 / 0 / 0 | 1,372 / 93,037 |
| 1 | R1→B1 @ 133, R2→B2 @ 261, R3→B3 @ 471 | +179.59 / -10.57 / +176.61 / -193.71 | 37.98 | +1.70 / -0.34 / +0.00 / +14.61 | 3 / 1 / 0 / 0 / 1 | 1,029 / 92,694 |
| 2 | R1→B1 @ 133, R2→B2 @ 261, R3→B3 @ 389 | +184.19 / +115.77 / +170.16 / -45.78 | 106.08 | -12.89 / -2.27 / -3.27 / +0.00 | 4 / 0 / 0 / 0 / 0 | 1,372 / 93,037 |

Seed 1 recruited in R3 at update 471 and retired the unconsolidated bank at the end of the tour. The other two seeds retained an R3 bank. Recruitment counts are distinct from consolidation and from control quality. Full-capacity tour storage is 93,380 parameters, including five 343-parameter predictors.

| Seed | Frozen R0 Bank 0 share | Frozen R1 Bank 1 share | Frozen R2 Bank 2 share | Frozen R3 Bank 3 share |
| --- | ---: | ---: | ---: | ---: |
| 0 | 77.8% | 63.3% | 98.1% | 46.8% |
| 1 | 70.4% | 71.6% | 95.2% | 0.0% |
| 2 | 75.9% | 70.5% | 95.4% | 44.2% |

## Mitosis, RigL and host execution

| Policy | Lunar seed 0 | Seed 1 | Seed 2 | Mean ± SD | Resident params | Live edges | Effective MACs/step | Packed MACs/step | CPU sparse p50 / p99 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TBNet-v2 | 132.86 | 71.47 | 121.74 | 108.69 ± 32.71 | 56,649 | 20% | 32,847 | 55,898 | 327.5 / 1323.5 |
| TBNet-v2-FixedDense | 116.58 | 130.75 | 199.02 | 148.78 ± 44.08 | 56,649 | 100% | 55,204 | 55,898 | 307.6 / 1128.8 |

The joint ablation changed Lunar return by **-40.09** and effective MACs by **-40.5%**. It compares mitosis and RigL jointly. The host input stream is common to both policies. Effective MACs count routed linear maps, live recurrent edges and weighted reductions. Packed PyTorch computes through masked dense tensors. Host timing includes RMS, gates, Entmax, masking and framework overhead. Host timing used one pinned WSL2 CPU and one PyTorch thread. The JSON reports per-seed samples and p50/p95/p99.

CPU and CUDA checks measured exact 0.0 jumps for zero-mass mitosis and zero-weight regrowth in actor, critic and recurrent state. RigL pruning is a separate weight removal. Sequence/stream and sparse/packed differences are reported in the verification JSON.

## Reproduction

Run from the research directory in WSL2. The script uses the existing public benchmark environment. Training requires both seed-0 pilot gates and verifies the pilot checkpoint hashes. Checkpoints, working logs and full traces live in the ignored research `.cache/thousand_brains_v2` directory.

```bash
bash runs/thousand_brains_v2/run.sh pilot
bash runs/thousand_brains_v2/run.sh train
for seed in 0 1 2; do bash runs/thousand_brains_v2/run.sh tour "$seed"; done
bash runs/thousand_brains_v2/run.sh evaluate
taskset -c 3 bash runs/thousand_brains_v2/run.sh verify
bash runs/thousand_brains_v2/run.sh replay
bash runs/thousand_brains_v2/run.sh report
```

Set `V2_PROFILE=a` through `V2_PROFILE=g` when running the pilot to regenerate a candidate in its own cache. The charts use archived records for the six original policies. Replay renders simulator states schematically and checks all replayed returns against the paired data.
