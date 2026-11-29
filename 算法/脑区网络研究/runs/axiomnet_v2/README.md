# AxiomNet v2 on N1X

**Selected candidate · AxiomV2-Gated.** Seed 0 showed insufficient evidence to justify the extra state.
Confirmation contains 51 cells. The experiment contains 75 new cells including learning-rate trials. Existing archives supply the public and LunarLander baselines.

## Verdict by weakness

- **State tracking.** Parity missed the 99% criterion on every seed at L256. A4 missed the 90% criterion on every seed plus a mean above v1 at L128. The three-seed means were 50.33% and 8.28%.
- **Continuous torque.** The pair missed the clean Hopper ≥1,500 and Walker2d ≥900 targets. Mean returns were 762.06 and 434.25. The best baselines reached 2327.26 and 1019.83.
- **Forecasting.** ETTm1 missed the combined clean MSE ≤0.39 and stress MSE ≤v1 criterion. Clean/stress MSE was 0.42111/0.53072 for v2 and 0.42242/0.54165 for v1.
- **Spike shutoff.** v2 missed the combined criterion of a majority of spike layer/head gates below 0.05, negative mean paired Δβ_eff, and better fault return than v1. The pooled rate was 0.0000%, paired Δβ_eff averaged +0.05472, and the retained innovation factor averaged 0.98137. Clean/fault returns averaged 75.01/35.68.

## Architecture

Both candidates stack the same block at every layer and retain v1's width, head count and task heads. Q/K/V projections use four-tap causal depthwise convolution followed by SiLU. The matrix gates read tanh-bounded pre-normalized inputs. Shared head RMSNorm and a separate SiLU amplitude gate stabilize the readout. DualState adds a half-width recurrent vector whose projected read joins the matrix read before the output gate. A smaller SwiGLU pays for the added projections. DualState computes its update and reset gates from the current normalized input. Gated carries only the matrix and the fixed four-tap convolution history.

With detached innovation norm s, the retained innovation factor is d = 1/(1 + softplus(λ)s), β_eff = 2 sigmoid(logit) sigmoid(τ − softplus(γ) log1p(s)), and the actual matrix write gain is g = β_eff d. For fixed g the homogeneous transition is α(I − gkkᵀ). For unit k its eigenvalue is α(1 − g) along k and α in orthogonal directions. Keys of norm less than one also preserve the bound. A negative mode requires g‖k‖² > 1. An exact reflection requires g = 2, α = 1 and a unit key in the limit. At s = 1 the initial brake and damping cap g at about 1.87 even with the base gate saturated, so a negative eigenvalue by itself does not guarantee long-horizon tracking. State dependence through s means the bound applies to the frozen-coefficient transition. v1 also has state-dependent surprise gates, so its nonnegative frozen eigenvalue alone cannot decide how it will score on these tests.

For a fixed trained block, finite weights on bounded gate inputs give a uniform α upper bound below one in real arithmetic. The affine injection has norm bounded by 2‖v‖, yielding a BIBO bound for bounded v. The vector step is a convex combination of the prior state and a tanh proposal. The brake approaches zero for large innovations. Input normalization and LunarLander's archived input tanh can compress raw spikes, so the policy audit measures realized gate suppression. Since β_base ≤ 2, a brake below 0.025 guarantees β_eff < 0.05 for any base gate. Initially this requires log1p(s) > (3 + log 39) / softplus(−3), about 137. The initialization therefore relies on learning stronger suppression for the observed scale of innovations.

The signed transition and gated output build on the published reference formulations. [Grazzi et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5a0ce3abb720b740419e193c87afd080-Abstract-Conference.html) · [Yang et al., ICLR 2025](https://research.nvidia.com/publication/2025-04_gated-delta-networks-improving-mamba2-delta-rule)

## Phase 1 · Seed 0

| Task | Test regime / metric | AxiomV2-Gated | AxiomV2-DualState |
|---|---|---:|---:|
| Hopper-v5 | clean / return | 707.254 | 890.238 |
| Hopper-v5 | velocity_dropout / return | 654.697 | 716.515 |
| Walker2d-v5 | clean / return | 447.679 | 424.462 |
| Walker2d-v5 | velocity_dropout / return | 474.156 | 388.262 |
| ETTm1-H96 | clean / mse | 0.411675 | 0.420806 |
| ETTm1-H96 | clean / mae | 0.426995 | 0.428193 |
| ETTm1-H96 | sensor_stress / mse | 0.525221 | 0.520559 |
| ETTm1-H96 | sensor_stress / mae | 0.490218 | 0.485904 |
| LunarLander-v3 | nominal / return | 44.211 | 203.302 |
| LunarLander-v3 | sensor_faults / return | 46.1485 | 119.039 |
| LunarLander-v3 | heavy_wind / return | -12.2008 | 2.85747 |
| LunarLander-v3 | composite / return | -37.144 | -5.31406 |
| LunarLander-v3 | Spike gates below 0.05 (%) | 0.0000 | 0.0000 |
| LunarLander-v3 | Paired spike Δβ_eff | +0.07020 | +0.03568 |
| LunarLander-v3 | Spike retained innovation | 0.98152 | 0.98158 |

Gated takes priority when it reaches all three clean targets. DualState is selected if it reaches all three or produces gains of at least 500 Hopper return, 250 Walker2d return or 0.02 forecast MSE on at least one task without a regression of those magnitudes. SwiGLU width changes with the added state to keep the budget fixed. A seed-0 advantage provides evidence for the tested variant. Causal necessity would require additional controls.

### State-tracking pilot

| Task | Model | Selected LR | Validation L32 (%) | Test by increasing length (%) |
|---|---|---:|---:|---|
| Parity | AxiomNet | 0.001 | 51.5625 | 48.1934, 49.2920, 48.6816, 49.1943 |
| Parity | AxiomV2-Gated | 0.001 | 100.0000 | 100.0000, 78.3936, 51.0742, 50.1221 |
| Parity | AxiomV2-DualState | 0.001 | 100.0000 | 100.0000, 79.9561, 50.7324, 50.4395 |
| Parity | MambaSSM | 0.001 | 93.3105 | 93.1152, 51.4893, 49.2188, 50.0244 |
| Parity | CausalTransformer | 0.003 | 59.3262 | 56.5918, 49.4629, 49.4141, 51.1719 |
| Parity | GRU | 0.001 | 100.0000 | 100.0000, 99.9756, 100.0000, 100.0000 |
| A4 | AxiomNet | 0.003 | 9.0332 | 7.7881, 8.7402, 7.6660 |
| A4 | AxiomV2-Gated | 0.003 | 9.4727 | 8.4961, 9.6436, 7.9102 |
| A4 | AxiomV2-DualState | 0.003 | 25.9766 | 24.4629, 25.5615, 24.8291 |
| A4 | MambaSSM | 0.001 | 9.1309 | 8.6426, 9.0820, 8.0322 |
| A4 | CausalTransformer | 0.003 | 22.2168 | 22.5586, 8.1787, 8.1543 |
| A4 | GRU | 0.003 | 100.0000 | 100.0000, 100.0000, 100.0000 |

The focused S5 gate requires A4 L128 accuracy of at least 90%. The winner and v1 measured 7.9102% and 7.6660%.
The gate stayed closed.

### ETTm1 validation sweep

| Model | LR | Validation MSE | Selected LR |
|---|---:|---:|---|
| AxiomV2-Gated | 0.0001 | 0.465880 | yes |
| AxiomV2-DualState | 0.0001 | 0.472546 | yes |
| AxiomV2-Gated | 0.0005 | 0.487715 |  |
| AxiomV2-DualState | 0.0005 | 0.492988 |  |
| AxiomV2-Gated | 0.001 | 0.514730 |  |
| AxiomV2-DualState | 0.001 | 0.489464 |  |

## Phase 2 · Breakthrough benchmarks

Cells show mean ± sample SD [seed 0, seed 1, seed 2]. Accuracy is in percent.
Each best baseline is the non-Axiom family with the strongest three-seed mean on that row.

| Task | Test regime / metric | AxiomNet v1 | AxiomNet v2 | Best baseline |
|---|---|---|---|---|
| Parity | L32 / accuracy | 48.9665 ± 0.6750 [48.1934, 49.2676, 49.4385] | 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] | GRU 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] |
| Parity | L64 / accuracy | 50.0326 ± 0.8938 [49.2920, 49.7803, 51.0254] | 84.6273 ± 5.4658 [78.3936, 86.8896, 88.5986] | GRU 99.9919 ± 0.0141 [99.9756, 100.0000, 100.0000] |
| Parity | L128 / accuracy | 48.8444 ± 0.3697 [48.6816, 48.5840, 49.2676] | 51.2370 ± 0.2033 [51.0742, 51.1719, 51.4648] | GRU 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] |
| Parity | L256 / accuracy | 49.2432 ± 0.3444 [49.1943, 48.9258, 49.6094] | 50.3255 ± 0.3315 [50.1221, 50.7080, 50.1465] | GRU 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] |
| A4 | L32 / accuracy | 7.5358 ± 0.2188 [7.7881, 7.3975, 7.4219] | 8.6589 ± 0.2033 [8.4961, 8.8867, 8.5938] | GRU 52.8076 ± 41.0763 [100.0000, 33.3252, 25.0977] |
| A4 | L64 / accuracy | 8.9355 ± 0.5631 [8.7402, 8.4961, 9.5703] | 8.9030 ± 0.6442 [9.6436, 8.4717, 8.5938] | GRU 52.2054 ± 41.5651 [100.0000, 32.1045, 24.5117] |
| A4 | L128 / accuracy | 7.8369 ± 0.1485 [7.6660, 7.9102, 7.9346] | 8.2845 ± 0.3251 [7.9102, 8.4961, 8.4473] | GRU 52.2542 ± 41.4911 [100.0000, 31.8115, 24.9512] |
| Hopper-v5 | clean / return | 653.49 ± 312.00 [553.60, 403.66, 1,003.20] | 762.06 ± 57.09 [707.25, 757.72, 821.20] | GRU 2,327.26 ± 1,423.06 [3,234.24, 3,060.42, 687.11] |
| Hopper-v5 | velocity_dropout / return | 563.82 ± 218.89 [479.21, 399.86, 812.38] | 673.55 ± 41.05 [654.70, 645.31, 720.64] | GRU 2,204.81 ± 1,313.79 [3,030.91, 2,893.67, 689.84] |
| Walker2d-v5 | clean / return | 603.34 ± 75.49 [617.23, 670.92, 521.87] | 434.25 ± 36.93 [447.68, 462.59, 392.48] | GRU 1,019.83 ± 266.41 [1,070.21, 1,257.44, 731.83] |
| Walker2d-v5 | velocity_dropout / return | 577.86 ± 99.38 [605.77, 660.31, 467.51] | 438.94 ± 33.26 [474.16, 434.58, 408.07] | GRU 813.71 ± 72.39 [869.27, 731.84, 840.02] |
| ETTm1-H96 | clean / mse | 0.42242 ± 0.00510 [0.41653, 0.42551, 0.42521] | 0.42111 ± 0.00978 [0.41168, 0.43120, 0.42046] | PatchTST 0.33404 ± 0.00424 [0.33799, 0.32956, 0.33457] |
| ETTm1-H96 | clean / mae | 0.43100 ± 0.00203 [0.42972, 0.42993, 0.43334] | 0.43089 ± 0.00342 [0.42699, 0.43339, 0.43228] | DLinear 0.37196 ± 0.00179 [0.37026, 0.37178, 0.37383] |
| ETTm1-H96 | sensor_stress / mse | 0.54165 ± 0.01103 [0.52907, 0.54617, 0.54971] | 0.53072 ± 0.00597 [0.52522, 0.52987, 0.53707] | PatchTST 0.42293 ± 0.00318 [0.42590, 0.41957, 0.42332] |
| ETTm1-H96 | sensor_stress / mae | 0.49859 ± 0.00361 [0.49445, 0.50115, 0.50016] | 0.49166 ± 0.00482 [0.49022, 0.48772, 0.49703] | DLinear 0.42535 ± 0.00263 [0.42338, 0.42433, 0.42833] |
| LunarLander-v3 | nominal / return | 192.25 ± 13.49 [205.18, 193.31, 178.27] | 75.01 ± 54.45 [44.21, 42.94, 137.87] | CausalTransformer 103.64 ± 46.90 [113.16, 52.71, 145.06] |
| LunarLander-v3 | sensor_faults / return | 20.33 ± 14.09 [29.39, 4.10, 27.51] | 35.68 ± 9.34 [46.15, 28.23, 32.65] | MambaSSM 65.13 ± 45.45 [72.10, 106.69, 16.59] |
| LunarLander-v3 | heavy_wind / return | 51.91 ± 47.73 [90.74, 66.38, -1.37] | 20.48 ± 43.44 [-12.20, 3.87, 69.77] | CausalTransformer 56.42 ± 32.61 [92.25, 48.51, 28.50] |
| LunarLander-v3 | composite / return | -20.84 ± 31.97 [15.69, -43.69, -34.53] | -13.59 ± 22.99 [-37.14, -12.40, 8.79] | CausalTransformer -15.89 ± 39.67 [9.33, 4.63, -61.61] |

## Phase 2 · Zero-regression guardrails

Cells show mean ± sample SD [seed 0, seed 1, seed 2]. Accuracy is in percent.
Each best baseline is the non-Axiom family with the strongest three-seed mean on that row.

| Task | Test regime / metric | AxiomNet v1 | AxiomNet v2 | Best baseline |
|---|---|---|---|---|
| MQAR-256 | L256 / accuracy | 99.9863 ± 0.0146 [99.9939, 99.9695, 99.9954] | 99.7889 ± 0.1123 [99.7726, 99.9084, 99.6857] | CausalTransformer 99.9990 ± 0.0018 [100.0000, 100.0000, 99.9969] |
| MQAR-256 | L512 / accuracy | 99.9858 ± 0.0078 [99.9924, 99.9771, 99.9878] | 99.7991 ± 0.0957 [99.7894, 99.8993, 99.7086] | CausalTransformer 97.8139 ± 0.7922 [97.7676, 97.0459, 98.6282] |
| SpeechCommands-v2 | clean / accuracy | 95.1567 ± 0.1048 [95.2658, 95.1477, 95.0568] | 94.7388 ± 0.0454 [94.7388, 94.7842, 94.6933] | CausalTransformer 94.7569 ± 0.2368 [94.5116, 94.7751, 94.9841] |
| SpeechCommands-v2 | noise_5db / accuracy | 56.9408 ± 2.6009 [54.4025, 59.6002, 56.8196] | 44.4374 ± 3.7709 [45.6156, 47.4784, 40.2181] | CausalTransformer 56.1230 ± 1.3986 [57.6011, 55.9473, 54.8205] |
| SpeechCommands-v2 | time_dropout / accuracy | 63.8710 ± 1.0977 [63.7256, 65.0341, 62.8532] | 62.5504 ± 0.4911 [62.2899, 63.1168, 62.2444] | CausalTransformer 61.6992 ± 1.2177 [60.4907, 62.9259, 61.6811] |
| WikiText-2 | L256 / bpb | 1.79278 ± 0.00614 [1.78776, 1.79096, 1.79962] | 1.78574 ± 0.00561 [1.78259, 1.79221, 1.78240] | MambaSSM 1.78618 ± 0.00483 [1.78664, 1.78113, 1.79075] |
| WikiText-2 | L512 / bpb | 1.77571 ± 0.00658 [1.77043, 1.77361, 1.78308] | 1.76793 ± 0.00647 [1.76407, 1.77541, 1.76432] | MambaSSM 1.76947 ± 0.00520 [1.77014, 1.76396, 1.77430] |
| WikiText-2 | L1024 / bpb | 1.76687 ± 0.00652 [1.76172, 1.76468, 1.77420] | 1.75871 ± 0.00672 [1.75457, 1.76646, 1.75509] | MambaSSM 1.76118 ± 0.00555 [1.76195, 1.75529, 1.76631] |

MQAR aims for 99.9% at both lengths. Speech aims for at least 95% clean and top mean. Other guardrails compare with the corresponding v1 mean.

- **MQAR-256 L256** · missed (-0.19735 percentage points vs v1).
- **MQAR-256 L512** · missed (-0.18667 percentage points vs v1).
- **SpeechCommands-v2 clean** · missed (-0.41799 percentage points vs v1).
- **SpeechCommands-v2 noise_5db** · missed (-12.50341 percentage points vs v1).
- **SpeechCommands-v2 time_dropout** · missed (-1.32061 percentage points vs v1).
- **WikiText-2 L256** · met (-0.00705 bits per byte vs v1).
- **WikiText-2 L512** · met (-0.00777 bits per byte vs v1).
- **WikiText-2 L1024** · met (-0.00816 bits per byte vs v1).

## LunarLander surprise and Huber audit

Each pair compares a corrupted input with its clean counterfactual from the same prior state. A spike step can also contain dropout or freezing on other channels. Strict clean excludes any injected fault. The JSON includes quantiles, the all-head shutoff rate, frequency of effective write gain above one, paired per-head differences and learned gate parameters.

| Model | Seed | Spike steps | Layer/head observations | β_eff < 0.05 (%) | Paired Δβ_eff | Spike retained innovation | Clean retained innovation | Clean return | Fault return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 | 0 | 2026 | 16208 | 0.0000 | -0.00326 | — | — | 205.18 | 29.39 |
| v1 | 1 | 1591 | 12728 | 0.0000 | +0.04893 | — | — | 193.31 | 4.10 |
| v1 | 2 | 2567 | 20536 | 0.0000 | +0.05271 | — | — | 178.27 | 27.51 |
| v2 | 0 | 4271 | 34168 | 0.0000 | +0.07020 | 0.98152 | 0.99138 | 44.21 | 46.15 |
| v2 | 1 | 3036 | 24288 | 0.0000 | +0.02403 | 0.98187 | 0.99111 | 42.94 | 28.23 |
| v2 | 2 | 4295 | 34360 | 0.0000 | +0.06992 | 0.98072 | 0.99052 | 137.87 | 32.65 |

## FP32 contracts and host cost

Both kernels match eager forward and backward within 1e-5 absolute error on the audited inputs. Given identical projections, compiled recurrence streams and reset isolation are bitwise identical. Full-block tests match within 1e-5 across schedules, with shape-dependent floating-point GEMM rounding on CUDA. MuJoCo single-step graph capture matches direct policy execution bitwise on the tested rollout and scoring batch sizes.

WSL CPU, FP32 eager inference, one Torch thread, batch 1, task-native input. Each p50/p95 uses 40 samples after five warmups. Dense linear, depthwise convolution, and recurrent matrix products. Elementwise operations excluded.

| Task | Model | Params | MACs per batch-1 input | Carry scalars | CPU p50 / p95 µs |
|---|---|---:|---:|---:|---:|
| Parity | AxiomNet | 167,810 | 5,738,496 | 4,864 | 5263.6 / 10437.5 |
| Parity | AxiomV2-Gated | 167,890 | 5,738,496 | 6,400 | 5919.1 / 9198.2 |
| Parity | AxiomV2-DualState | 167,506 | 5,713,920 | 6,528 | 11065.3 / 17381.0 |
| A4 | AxiomNet | 169,100 | 5,758,976 | 4,864 | 5768.6 / 7819.1 |
| A4 | AxiomV2-Gated | 169,180 | 5,758,976 | 6,400 | 6654.5 / 9144.0 |
| A4 | AxiomV2-DualState | 168,796 | 5,734,400 | 6,528 | 12084.5 / 17562.2 |
| S5-v2 | AxiomNet | 162,004 | 5,276,160 | 4,320 | 5861.0 / 10658.3 |
| S5-v2 | AxiomV2-Gated | 161,840 | 5,268,480 | 5,760 | 7197.9 / 10775.2 |
| S5-v2 | AxiomV2-DualState | 162,200 | 5,268,480 | 5,880 | 12856.8 / 17705.8 |
| Hopper-v5 | AxiomNet | 74,739 | 79,740 | 2,160 | 497.5 / 675.2 |
| Hopper-v5 | AxiomV2-Gated | 74,657 | 79,620 | 2,880 | 612.5 / 1249.0 |
| Hopper-v5 | AxiomV2-DualState | 74,837 | 79,620 | 2,940 | 821.8 / 1408.5 |
| Walker2d-v5 | AxiomNet | 75,285 | 80,280 | 2,160 | 482.9 / 864.8 |
| Walker2d-v5 | AxiomV2-Gated | 75,203 | 80,160 | 2,880 | 593.8 / 944.5 |
| Walker2d-v5 | AxiomV2-DualState | 75,383 | 80,160 | 2,940 | 753.5 / 1343.4 |
| ETTm1-H96 | AxiomNet | 199,253 | 19,557,120 | 5,440 | 14208.3 / 20345.8 |
| ETTm1-H96 | AxiomV2-Gated | 199,609 | 19,583,232 | 7,072 | 14990.8 / 19724.4 |
| ETTm1-H96 | AxiomV2-DualState | 199,201 | 19,504,896 | 7,208 | 29901.7 / 34950.8 |
| LunarLander-v3 | AxiomNet | 63,765 | 68,152 | 1,904 | 432.3 / 494.0 |
| LunarLander-v3 | AxiomV2-Gated | 63,913 | 68,264 | 2,576 | 542.5 / 1090.1 |
| LunarLander-v3 | AxiomV2-DualState | 63,745 | 67,928 | 2,632 | 722.6 / 1562.8 |
| MQAR-256 | AxiomNet | 303,284 | 80,080,896 | 8,064 | 39512.9 / 47418.7 |
| MQAR-256 | AxiomV2-Gated | 303,048 | 79,994,880 | 10,080 | 41397.2 / 55320.4 |
| MQAR-256 | AxiomV2-DualState | 303,552 | 79,994,880 | 10,248 | 73493.3 / 89225.0 |
| SpeechCommands-v2 | AxiomNet | 449,067 | 48,517,976 | 12,064 | 15904.3 / 26626.1 |
| SpeechCommands-v2 | AxiomV2-Gated | 449,603 | 48,559,992 | 14,560 | 17882.2 / 24345.0 |
| SpeechCommands-v2 | AxiomV2-DualState | 448,979 | 48,433,944 | 14,768 | 30934.2 / 40504.3 |
| WikiText-2 | AxiomNet | 1,484,728 | 382,816,256 | 20,064 | 64847.7 / 73038.8 |
| WikiText-2 | AxiomV2-Gated | 1,485,802 | 383,049,728 | 25,536 | 74516.3 / 84937.6 |
| WikiText-2 | AxiomV2-DualState | 1,484,434 | 382,349,312 | 25,992 | 123965.8 / 147454.0 |

## Protocol and reproduction

- Parity and A4 use uniformly sampled group elements, lengths 4–32, all valid prefixes, batch 128 and 1,200 updates. Each test length uses 4,096 held-out sequences. Seed-0 L32 validation selects the LR from 0.001 and 0.003 and breaks ties toward the smaller LR. Every 200 updates the tracking trainer records validation and keeps the latest tied checkpoint.
- MuJoCo uses the archived CleanRL-style PPO implementation with 1.5M transitions per cell, 32 held-out episodes per regime and the archived 25% joint velocity dropout.
- LunarLander uses archived multi-pressure PPO, 513 updates of 64 × 32 transitions, 32 held-out episodes per regime, paired fault streams and the unguarded archived encoder.
- ETTm1, MQAR, SpeechCommands and WikiText preserve the public suite's data, budgets and scoring. Guardrails reuse v1 learning rates. ETTm1 selects the full-training LR by validation MSE.
- Seed 0 informs model selection. Seeds 1 and 2 replicate training independently. The three-seed means describe the measured runs and are not uncertainty bounds for a fresh selection.

From WSL in the checkout, use the existing public-suite environment and verified cached datasets. The Lunar simulator uses box2d-py 2.3.8 and pygame-ce 2.5.6, installed under .cache/axiomnet_v2/deps.

```bash
suite="算法/脑区网络研究/runs/axiomnet_v2"
bash "$suite/local.sh" verify_data
bash "$suite/local.sh" verify_v2
bash "$suite/local.sh" verify_stream
bash "$suite/local.sh" run_v2 drive --workers 3
```

**RK3588 C++20 target-compiled runtime and real-board validation remain pending.** This is offline PyTorch research on N1X. Control period, deadlines, tail jitter, worst-case execution bounds, power, thermals and peak memory budgets require board evidence.

[Benchmark records](benchmark_summary.json) · [Cost and parity audit](cost_audit.json) · [Comparison figure](axiomnet_v2_results.png)
