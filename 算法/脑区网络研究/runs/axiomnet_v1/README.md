# AxiomNet v1

[Scorecard](axiomnet_v1_results.png) · [Seed evidence](benchmark_summary.json) · [Host cost](cost_audit.json) · [CPU parity](cpu_verification.json)

Complete three-seed cells across the primary tables: **76/76**. Cells show mean ± sample SD followed by seed 0, 1, 2 values. A lone seed has no SD. Accuracy and forgetting use percentage points. Returns are undiscounted.

## What the experiment established

- **Sequence.** AxiomNet reached 96.92% on psMNIST and 25.44% when trained directly on MQAR-256. The latter result had substantial seed variance (SD 24.16 points). CausalTransformer led MQAR-128. CausalTransformer led extrapolation from 128 to 256 tokens.
- **Control.** The best mean nominal Walker return was -23.32 after 1.05M transitions per seed. This limits the value of the Walker robustness ranking. AxiomNet led nominal LunarLander, and MambaSSM led under extreme sensor faults. AxiomNet and the archived OmniTopo checkpoints saw different Lunar training distributions. Their measured fault returns were 20.33 for AxiomNet, -1.35 for raw OmniTopo, and 155.29 for guarded OmniTopo. RepeatPrevious means were near ceiling for both AxiomNet and OmniTopo.
- **Vision.** AxiomNet's clean CIFAR-10 accuracy was 86.25%. ResNet led clean accuracy, and AxiomNet led 4/4 tested corruptions by mean accuracy. AxiomNet's expanding prototype head averaged 55.60% across the incremental stream. Under the same prototype procedure ResNet reached 57.73%.
- **Emergence.** Across 569,440 layer/head observations at spike steps, 0 write gates were below 0.05. Clearing matrix carry reduced Lunar fault return. The matrix carried useful history, while the trained gates failed to provide a reliable spike shutoff.

[Four-policy GIF](bipedal_and_lunar_splitscreen.gif) · [Standalone interactive replay](axiomnet_replay.html) · [Replay evidence](replay_manifest.json)

## Sequence

AxiomNet trailed CausalTransformer on MQAR 128. AxiomNet led on MQAR 256. AxiomNet trailed CausalTransformer on 128 → 256. AxiomNet trailed CausalTransformer on 128 + noise. AxiomNet led on psMNIST.

| Metric | AxiomNet | MambaSSM | CausalTransformer | GRU |
| --- | --- | --- | --- | --- |
| MQAR 128 | 66.38 ± 48.76 [10.12, 92.66, 96.36] | 7.00 ± 0.26 [6.80, 6.91, 7.29] | 98.52 ± 0.13 [98.39, 98.52, 98.64] | 6.71 ± 0.10 [6.71, 6.61, 6.80] |
| MQAR 256 | 25.44 ± 24.16 [6.63, 17.01, 52.68] | 1.57 ± 0.02 [1.57, 1.54, 1.59] | 3.44 ± 0.30 [3.21, 3.31, 3.78] | 1.74 ± 0.07 [1.79, 1.77, 1.66] |
| 128 → 256 | 34.19 ± 25.36 [4.92, 48.02, 49.63] | 3.14 ± 0.06 [3.07, 3.16, 3.19] | 49.88 ± 0.31 [49.67, 49.74, 50.23] | 3.20 ± 0.04 [3.15, 3.22, 3.22] |
| 128 + noise | 66.43 ± 48.83 [10.08, 92.90, 96.32] | 6.94 ± 0.25 [6.70, 6.94, 7.19] | 98.61 ± 0.14 [98.48, 98.62, 98.75] | 6.71 ± 0.17 [6.78, 6.52, 6.84] |
| psMNIST | 96.92 ± 0.12 [96.85, 96.85, 97.05] | 94.49 ± 0.55 [94.25, 94.11, 95.12] | 90.75 ± 0.84 [90.53, 90.04, 91.68] | 92.59 ± 0.68 [91.87, 92.70, 93.21] |

## Control

AxiomNet trailed GRU on Walker clean. AxiomNet trailed GRU on Walker sensor. AxiomNet trailed GRU on Walker weak leg. AxiomNet led on Lunar clean. AxiomNet trailed MambaSSM on Lunar sensor. AxiomNet trailed CausalTransformer on Lunar heavy/wind. AxiomNet trailed CausalTransformer on Lunar composite. AxiomNet led on RepeatPrevious.

| Metric | AxiomNet | MambaSSM | CausalTransformer | GRU |
| --- | --- | --- | --- | --- |
| Walker clean | -98.31 ± 14.20 [-93.72, -86.97, -114.24] | -94.81 ± 22.71 [-91.10, -74.19, -119.15] | -102.16 ± 40.36 [-55.58, -124.30, -126.61] | -23.32 ± 85.96 [55.08, -9.80, -115.24] |
| Walker sensor | -80.98 ± 11.51 [-69.77, -92.77, -80.39] | -79.90 ± 17.64 [-99.18, -64.59, -75.93] | -93.20 ± 31.05 [-64.65, -88.69, -126.26] | -35.49 ± 68.79 [10.87, -2.81, -114.53] |
| Walker weak leg | -99.69 ± 9.60 [-91.87, -110.40, -96.81] | -56.69 ± 33.42 [-89.41, -58.07, -22.61] | -88.33 ± 47.94 [-34.58, -103.77, -126.65] | -21.14 ± 79.92 [59.08, -21.75, -100.76] |
| Lunar clean | 192.25 ± 13.49 [205.18, 193.31, 178.27] | 40.08 ± 72.44 [79.46, 84.29, -43.52] | 103.64 ± 46.90 [113.16, 52.71, 145.06] | 66.14 ± 83.07 [-18.19, 147.88, 68.74] |
| Lunar sensor | 20.33 ± 14.09 [29.39, 4.10, 27.51] | 65.13 ± 45.45 [72.10, 106.69, 16.59] | 46.22 ± 38.90 [89.52, 34.89, 14.24] | -31.11 ± 21.03 [-55.14, -22.11, -16.08] |
| Lunar heavy/wind | 51.91 ± 47.73 [90.74, 66.38, -1.37] | -38.03 ± 52.82 [-4.79, -10.36, -98.94] | 56.42 ± 32.61 [92.25, 48.51, 28.50] | -11.84 ± 33.24 [-46.81, 19.35, -8.05] |
| Lunar composite | -20.84 ± 31.97 [15.69, -43.69, -34.53] | -23.63 ± 16.40 [-41.28, -8.88, -20.73] | -15.89 ± 39.67 [9.33, 4.63, -61.61] | -72.07 ± 6.45 [-68.82, -67.89, -79.49] |
| RepeatPrevious | 0.987 ± 0.009 [0.977, 0.991, 0.992] | 0.973 ± 0.018 [0.977, 0.953, 0.990] | -0.378 ± 0.153 [-0.207, -0.504, -0.422] | 0.083 ± 0.098 [0.111, -0.026, 0.164] |

## Vision

AxiomNet trailed ResNet on Clean. AxiomNet led on Gaussian. AxiomNet led on Cutout. AxiomNet led on Motion blur. AxiomNet led on Box blur. AxiomNet led on Avg. incremental. AxiomNet led on Final seen. AxiomNet led on Forgetting ↓.

| Metric | AxiomNet | ViT | ResNet |
| --- | --- | --- | --- |
| Clean | 86.25 ± 0.07 [86.22, 86.33, 86.20] | 82.43 ± 0.47 [82.94, 82.02, 82.34] | 92.40 ± 0.13 [92.54, 92.29, 92.37] |
| Gaussian | 33.61 ± 1.26 [35.02, 32.62, 33.18] | 32.11 ± 0.85 [31.15, 32.38, 32.79] | 15.97 ± 1.43 [16.97, 16.60, 14.33] |
| Cutout | 67.97 ± 1.12 [68.73, 66.68, 68.49] | 66.86 ± 1.64 [68.49, 65.22, 66.88] | 22.47 ± 3.26 [23.54, 18.81, 25.07] |
| Motion blur | 55.44 ± 1.42 [53.80, 56.26, 56.26] | 52.95 ± 1.24 [51.83, 52.75, 54.28] | 54.16 ± 1.38 [53.96, 52.89, 55.62] |
| Box blur | 57.97 ± 0.61 [57.61, 58.68, 57.62] | 57.33 ± 0.85 [58.14, 56.45, 57.41] | 53.27 ± 2.12 [50.84, 54.23, 54.73] |
| Avg. incremental | 55.60 ± 0.69 [55.90, 54.81, 56.10] | 40.67 ± 0.13 [40.54, 40.66, 40.80] | 43.86 ± 0.03 [43.88, 43.83, 43.87] |
| Final seen | 33.84 ± 0.68 [34.24, 33.05, 34.22] | 18.41 ± 0.03 [18.43, 18.37, 18.43] | 19.56 ± 0.06 [19.59, 19.60, 19.50] |
| Forgetting ↓ | 14.30 ± 0.99 [14.52, 15.16, 13.21] | 88.83 ± 0.25 [88.55, 88.94, 89.01] | 95.53 ± 0.03 [95.55, 95.55, 95.50] |

## MQAR last-write audit

Each OOD sample adds one new value for an existing key before any query. The latest value is the target. The stale row measures retrieval of the original value. The other-queries row measures recall for unchanged bindings.

| Metric | AxiomNet | MambaSSM | CausalTransformer | GRU |
| --- | --- | --- | --- | --- |
| 128 · Latest value | 4.00 ± 1.19 [3.22, 5.37, 3.42] | 5.03 ± 0.55 [4.39, 5.32, 5.37] | 2.43 ± 0.65 [2.59, 1.71, 2.98] | 11.04 ± 0.48 [11.43, 11.18, 10.50] |
| 128 · Stale value | 63.74 ± 46.84 [9.72, 88.43, 93.07] | 6.07 ± 0.69 [5.27, 6.45, 6.49] | 95.56 ± 1.56 [95.65, 97.07, 93.95] | 5.99 ± 0.73 [6.05, 5.22, 6.69] |
| 128 · Other queries | 66.41 ± 48.82 [10.07, 92.86, 96.30] | 6.80 ± 0.13 [6.68, 6.79, 6.94] | 98.45 ± 0.16 [98.30, 98.42, 98.62] | 6.71 ± 0.08 [6.71, 6.64, 6.80] |
| 256 · Latest value | 8.68 ± 4.25 [4.05, 9.57, 12.40] | 1.81 ± 0.44 [1.81, 2.25, 1.37] | 10.03 ± 1.63 [8.15, 10.79, 11.13] | 1.63 ± 0.12 [1.76, 1.51, 1.61] |
| 256 · Stale value | 24.71 ± 22.69 [7.03, 16.80, 50.29] | 1.48 ± 0.25 [1.51, 1.71, 1.22] | 3.29 ± 0.46 [3.27, 2.83, 3.76] | 1.68 ± 0.25 [1.90, 1.71, 1.42] |
| 256 · Other queries | 25.49 ± 24.16 [6.63, 17.11, 52.73] | 1.57 ± 0.03 [1.56, 1.56, 1.60] | 3.51 ± 0.27 [3.31, 3.41, 3.82] | 1.78 ± 0.10 [1.89, 1.71, 1.74] |

## Split-CIFAR-10 crossed training controls

Every column reports the cumulative accuracy across labels seen through that task, in %. The same backbone is evaluated with both incremental methods.

| Backbone | Training method | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 | Forgetting |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AxiomNet | prototype | 94.02 ± 0.16 [93.95, 93.90, 94.20] | 65.09 ± 0.98 [65.48, 63.98, 65.83] | 47.01 ± 0.88 [47.10, 46.08, 47.83] | 38.06 ± 0.89 [38.73, 37.05, 38.40] | 33.84 ± 0.68 [34.24, 33.05, 34.22] | 14.30 ± 0.99 [14.52, 15.16, 13.21] |
| AxiomNet | finetune | 94.70 ± 0.17 [94.50, 94.80, 94.80] | 43.53 ± 0.21 [43.53, 43.75, 43.33] | 30.74 ± 0.17 [30.68, 30.93, 30.62] | 24.35 ± 0.07 [24.39, 24.27, 24.40] | 19.18 ± 0.03 [19.16, 19.21, 19.16] | 92.85 ± 0.17 [92.79, 93.05, 92.73] |
| ViT | prototype | 90.68 ± 0.92 [90.15, 90.15, 91.75] | 51.55 ± 0.51 [52.10, 51.45, 51.10] | 35.99 ± 0.59 [36.63, 35.87, 35.48] | 28.17 ± 0.82 [29.05, 28.04, 27.43] | 23.80 ± 0.53 [24.40, 23.60, 23.41] | 11.78 ± 0.91 [10.92, 12.74, 11.67] |
| ViT | finetune | 91.18 ± 0.42 [90.85, 91.05, 91.65] | 40.81 ± 0.13 [40.70, 40.77, 40.95] | 29.19 ± 0.20 [28.97, 29.27, 29.33] | 23.74 ± 0.11 [23.76, 23.84, 23.62] | 18.41 ± 0.03 [18.43, 18.37, 18.43] | 88.83 ± 0.25 [88.55, 88.94, 89.01] |
| ResNet | prototype | 98.05 ± 0.23 [98.25, 97.80, 98.10] | 66.76 ± 1.34 [68.30, 66.00, 65.97] | 48.77 ± 1.43 [50.40, 47.70, 48.22] | 39.50 ± 1.28 [40.96, 38.88, 38.65] | 35.56 ± 1.02 [36.74, 34.94, 35.00] | 14.01 ± 0.73 [14.53, 13.17, 14.34] |
| ResNet | finetune | 98.15 ± 0.43 [98.40, 97.65, 98.40] | 45.29 ± 0.31 [45.00, 45.62, 45.25] | 31.72 ± 0.11 [31.83, 31.70, 31.62] | 24.56 ± 0.01 [24.57, 24.55, 24.56] | 19.56 ± 0.06 [19.59, 19.60, 19.50] | 95.53 ± 0.03 [95.55, 95.55, 95.50] |

## Archived OmniTopo v1 overlap

The re-evaluations share the held-out episode and fault streams. OmniTopo used the archived nominal training protocol and AxiomNet used the multi-pressure protocol for LunarLander. Any Lunar return gap therefore combines architecture and training-distribution effects. The guarded row applies the archived BypassGuard to OmniTopo and repeats the same raw AxiomNet cell.

| Metric | AxiomNet | OmniTopo v1 |
| --- | --- | --- |
| Lunar clean | 192.25 ± 13.49 [205.18, 193.31, 178.27] | 166.61 ± 42.35 [206.48, 122.16, 171.18] |
| Lunar sensor | 20.33 ± 14.09 [29.39, 4.10, 27.51] | -1.35 ± 24.83 [21.36, -27.86, 2.45] |
| Lunar heavy/wind | 51.91 ± 47.73 [90.74, 66.38, -1.37] | 9.75 ± 29.52 [43.79, -8.87, -5.66] |
| Lunar composite | -20.84 ± 31.97 [15.69, -43.69, -34.53] | -4.29 ± 27.35 [26.18, -26.73, -12.32] |
| RepeatPrevious | 0.987 ± 0.009 [0.977, 0.991, 0.992] | 0.976 ± 0.010 [0.967, 0.987, 0.973] |
| Lunar sensor, BypassGuard | 20.33 ± 14.09 [29.39, 4.10, 27.51] | 155.29 ± 57.25 [208.51, 94.71, 162.63] |

## Surprise audit

bipedal suppressed its average write gate on 1/3 measured seeds with paired mean change +0.0043. lunar suppressed its average write gate on 1/3 measured seeds with paired mean change +0.0328.

| Task | Seed | Spike steps | Mean β clean | Mean β spike | Paired Δβ on spike steps | Direct surprise Δβ | β < .05 on spike steps | Heads with uβ < 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bipedal | 0 | 20938 | 0.5229 | 0.5069 | +0.0007 | +0.0003 | 0.00% | 3/8 |
| bipedal | 1 | 20874 | 0.4826 | 0.4777 | -0.0029 | +0.0005 | 0.00% | 3/8 |
| bipedal | 2 | 23184 | 0.4776 | 0.4796 | +0.0150 | +0.0003 | 0.00% | 2/8 |
| lunar | 0 | 2026 | 0.4770 | 0.4772 | -0.0033 | -0.0049 | 0.00% | 8/8 |
| lunar | 1 | 1591 | 0.4075 | 0.4621 | +0.0489 | -0.0043 | 0.00% | 7/8 |
| lunar | 2 | 2567 | 0.4137 | 0.4652 | +0.0527 | -0.0036 | 0.00% | 8/8 |

Paired Δβ replays the clean observation with the same pre-step memory and convolution state on the faulted trajectory. Negative values mean lower writes during the same injected spike. Gate coefficients, per-layer/head means, quantiles and histograms are in the seed evidence.

## Persistent fast-matrix ablation

The lesion clears the matrix before each step and retains the causal convolution and current-token read. Both policies use the same learned weights and paired seeds. Direct surprise Δβ above varies the surprise term in the write logit while holding its same-step input projection fixed.

| Metric | Full AxiomNet | Clear matrix each tick |
| --- | --- | --- |
| Walker clean | -98.31 ± 14.20 [-93.72, -86.97, -114.24] | -84.29 ± 12.18 [-70.46, -89.03, -93.39] |
| Walker sensor | -80.98 ± 11.51 [-69.77, -92.77, -80.39] | -72.69 ± 9.73 [-73.76, -81.83, -62.47] |
| Walker weak leg | -99.69 ± 9.60 [-91.87, -110.40, -96.81] | -74.20 ± 10.58 [-62.13, -78.60, -81.86] |
| Lunar clean | 192.25 ± 13.49 [205.18, 193.31, 178.27] | 111.39 ± 75.21 [194.84, 48.85, 90.48] |
| Lunar sensor | 20.33 ± 14.09 [29.39, 4.10, 27.51] | -21.98 ± 17.02 [-15.81, -41.22, -8.89] |
| Lunar heavy/wind | 51.91 ± 47.73 [90.74, 66.38, -1.37] | -2.76 ± 25.30 [26.03, -21.42, -12.90] |
| Lunar composite | -20.84 ± 31.97 [15.69, -43.69, -34.53] | -42.94 ± 19.82 [-31.50, -65.83, -31.49] |

## Complete-model costs

| Task | Family | Parameters | vs AxiomNet | Effective MACs | Host p50 µs | Host p95 µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| mqar128 | AxiomNet | 146,184 | +0.0% | 17,735,680 | 11769.0 | 22885.1 |
| mqar128 | MambaSSM | 148,912 | +1.9% | 16,428,224 | 4064.3 | 4582.2 |
| mqar128 | CausalTransformer | 142,976 | -2.2% | 18,855,936 | 1356.7 | 2044.9 |
| mqar128 | GRU | 151,280 | +3.5% | 16,719,872 | 10397.3 | 24105.1 |
| mqar256 | AxiomNet | 146,184 | +0.0% | 35,471,360 | 27952.2 | 30387.9 |
| mqar256 | MambaSSM | 148,912 | +1.9% | 32,853,184 | 10006.1 | 10807.8 |
| mqar256 | CausalTransformer | 142,976 | -2.2% | 43,479,040 | 4281.9 | 6447.4 |
| mqar256 | GRU | 151,280 | +3.5% | 33,439,744 | 23188.2 | 32567.2 |
| psmnist | AxiomNet | 131,730 | +0.0% | 108,192,800 | 85579.4 | 161888.0 |
| psmnist | MambaSSM | 125,818 | -4.5% | 99,904,960 | 29408.1 | 32685.0 |
| psmnist | CausalTransformer | 127,082 | -3.5% | 205,528,048 | 19041.1 | 21920.8 |
| psmnist | GRU | 132,506 | +0.6% | 101,839,504 | 73896.7 | 93324.6 |
| bipedal | AxiomNet | 66,009 | +0.0% | 70,392 | 527.0 | 931.2 |
| bipedal | MambaSSM | 63,709 | -3.5% | 65,590 | 240.6 | 294.3 |
| bipedal | CausalTransformer | 62,061 | -6.0% | 69,990 | 328.8 | 1567.1 |
| bipedal | GRU | 69,181 | +4.8% | 68,502 | 170.1 | 198.7 |
| lunar | AxiomNet | 63,765 | +0.0% | 68,152 | 527.0 | 1194.5 |
| lunar | MambaSSM | 62,681 | -1.7% | 64,566 | 250.3 | 466.2 |
| lunar | CausalTransformer | 61,033 | -4.3% | 68,966 | 314.4 | 377.8 |
| lunar | GRU | 68,153 | +6.9% | 67,478 | 185.2 | 422.5 |
| lunar | OmniTopo | 57,973 | -9.1% | 65,408 | 439.7 | 1130.3 |
| repeat | AxiomNet | 56,093 | +0.0% | 59,852 | 522.2 | 877.5 |
| repeat | MambaSSM | 55,525 | -1.0% | 57,440 | 238.8 | 508.9 |
| repeat | CausalTransformer | 56,517 | +0.8% | 64,480 | 303.0 | 617.9 |
| repeat | GRU | 52,909 | -5.7% | 52,324 | 159.1 | 344.3 |
| repeat | OmniTopo | 57,717 | +2.9% | 65,152 | 403.0 | 466.7 |
| CIFAR-10 | AxiomNet | 1,573,530 | +0.0% | 103,220,800 | 24237.1 | 37303.0 |
| CIFAR-10 | ViT | 1,512,026 | -3.9% | 104,351,456 | 6903.5 | 10191.2 |
| CIFAR-10 | ResNet | 1,564,090 | -0.6% | 237,258,624 | 8733.4 | 18844.6 |

## Model and stability

Each pre-normalized AxiomBlock uses one causal depthwise four-tap convolution, normalized per-head queries and keys, a surprise-gated delta-rule matrix and a SwiGLU residual. Query, key and value share the same input projection path across domains. All heads use the same equations. Initial retention half-lives are log-spaced from 2 to 256 ticks. Both learned surprise coefficients start at zero. Surprise is measured against the prediction before retention and is detached only through the gate input during backpropagation. The CUDA backward implements that same derivative.

For fixed gate values, one step writes `M' = α M (I − β k kᵀ) + β v kᵀ`. The eigenvalues of the right-hand update are 1 on directions orthogonal to k and `1 − β‖k‖²` along k. Since `‖k‖ ≤ 1` and `0 ≤ β ≤ 1`, its spectral norm is at most 1. Including retention bounds the norm of this conditioned linear term by α. Gates depend on the pre-step memory through surprise, so the bound applies to the conditioned linear term. The full state-dependent dynamics would require a separate Lipschitz bound.

For fixed layer count, width D, and H heads of width d, one streaming tick uses three fixed-size matrix operations per layer and fixed dense projections. The retained state per layer contains `H·d² + 3·D` FP32 elements with convolution, or `H·d²` without it. Both the one-tick work and retained state are independent of prior sequence length T. The training scan stores intermediate states for backpropagation. Total sequence training cost grows with T.

## Benchmark protocol

- **Sequence.** Zoology-style MQAR uses 128 tokens, disjoint key/value alphabets, unique keys and values within each example, context of alternating key/value tokens, power-law query placement, and random fillers. The 128- and 256-token tasks use 16 and 32 pairs. Each model trains on 128,000 generated examples per length. Length-OOD reuses the 128 checkpoint with 32 pairs at 256 tokens and measures joint length/density extrapolation. Noise-OOD overwrites a quarter of the filler draws with four low-index distractor tokens and preserves all actual context and queries. The separate last-write audit inserts one repeated key with a new target into each of 2,048 held-out examples per seed and length. psMNIST uses a single documented 784-pixel permutation for all splits and all models, all 60,000 official training images, and all 10,000 official test images. Each family trains ten epochs with batch size 64. Every frame is one scalar pixel. The MambaSSM CUDA implementation uses a chunked selective scan on this 784-step benchmark. Its state transition and gradients agree with the underlying eager recurrence within the reported FP32 tolerance. [Zoology paper](https://arxiv.org/abs/2312.04927) · [Upstream generator](https://github.com/HazyResearch/zoology/blob/main/zoology/data/multiquery_ar.py)
- **Control.** Both Box2D tasks use 1,050,624 transitions per architecture and training seed, with 64 synchronous environments and a horizon of 32. PPO uses four epochs, clipped objective, GAE, Adam and paired seed schedules. Walker uses a trainable diagonal Gaussian, tanh action squashing and the corresponding log-density correction. Its training environment is standard BipedalWalker-v3. Test-only faults affect hull angle/angular velocity, hull velocity, and all ten LiDAR channels. Per-channel dropout, additive signed spikes and block freezes use independent draws where eligible. A freeze takes priority, and the telemetry records visible fault events. The weak-leg evaluation scales the first two joint commands by 0.7 to reduce their motor torque limits. The stock reward charges for the scaled commands. LunarLander-v3 uses the standard discrete engine commands. Each training episode randomizes gravity and wind, adds mild observation noise, and injects 7% dropout, 2% ±1 spikes and 3-tick freezes (1.2% per eligible channel per tick). Test regimes are clean, strong sensor faults (25% dropout, 5% ±5 spikes and 8-tick freezes), heavy gravity/wind and the heavy-gravity/wind composite with the selected side engine's impulse halved. Extreme gravity extends the stock constructor range by configuring and verifying the Box2D world directly. Bare heavy-wind and composite use gravity −12.2 and wind 20. Angular turbulence is zero. RepeatPrevious is upstream POPGym and uses 393,216 steps. Each scored seed uses 32 held-out episodes per regime. Test policies are frozen. Walker uses the deterministic tanh of the Gaussian mean, and discrete agents use paired categorical draws. [Gymnasium LunarLander](https://gymnasium.farama.org/environments/box2d/lunar_lander/) · [POP Gym](https://github.com/proroklab/popgym)
- **Vision.** CIFAR-10 uses all official images. Train 25 clean epochs with shared reflect-padded random crops, flips, label smoothing, AdamW and cosine learning rates. Models are AxiomNet with six identical raster blocks, noncausal ViT at the same patch scale, and a residual convolutional net. Frozen clean checkpoints see Gaussian noise σ=0.15 in [0,1] pixel space, exactly 16 occluded 4×4 patches per image, a horizontal 5-tap motion blur, and a 3×3 box blur. Incremental learning starts from a fresh seed and observes exactly two classes per task in CIFAR-10 label order, eight epochs for each trained task. All methods predict over all seen labels. The frozen-head method learns the backbone on task 1, freezes parameters and normalization statistics, and appends normalized feature prototypes from current-class samples. A class mean is a running delta update towards the current feature with step size 1/n. Class prototypes store no past images. The requested AxiomNet-prototype versus ViT/ResNet fine-tuning comparison changes both architecture and continual learner. Seed evidence includes the crossed controls so these effects can be inspected separately. Forgetting is the average of each prior task's best earlier accuracy minus its final accuracy. [CIFAR-10 official dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- **Cost and scope.** Parameter counts include trainable input and task heads plus any policy standard deviations. Effective MACs are analytic dot-product and recurrence counts and exclude biases, non-multiply-accumulate elementwise work, softmax, indexing, and simulator or environment wrappers. Host timing uses batch-one PyTorch FP32 on one N1X WSL2 CPU thread. Control measures steady-state per tick. Sequence and vision measure the full input length or image. Host timing is subject to scheduler and concurrent training load.
- **Historical comparison.** The local v1 checkpoints are re-evaluated under the same current regimes and paired held-out episode seeds where supported. OmniTopo's additional modular adaptation path and historical tour settings are analyzed in its own evidence. These overlap rows keep the exact archived weights and compare them to frozen AxiomNet, with the guarded condition called out separately. [OmniTopo v1 archived report](../omnitopo_v1/README.md)

## Reproduction

Run from the brain research directory. Use one invocation per lane.

```bash
bash runs/axiomnet_v1/run.sh mqar128
bash runs/axiomnet_v1/run.sh mqar256
bash runs/axiomnet_v1/run.sh psmnist --batch 64
bash runs/axiomnet_v1/run.sh bipedal
bash runs/axiomnet_v1/run.sh lunar
bash runs/axiomnet_v1/run.sh repeat
bash runs/axiomnet_v1/run.sh historical
bash runs/axiomnet_v1/run.sh vision
.cache/public_bench_venv/bin/python runs/axiomnet_v1/measure.py --timing
.cache/public_bench_venv/bin/python runs/axiomnet_v1/overwrite_audit.py
.cache/public_bench_venv/bin/python runs/axiomnet_v1/replay.py
.cache/public_bench_venv/bin/python runs/axiomnet_v1/report.py
```

Vision used the remote RTX 5070 Ti Laptop GPU under Windows with PyTorch 2.8.0+cu128 and Triton Windows 3.4.0.post21. The other lanes used the N1X with WSL2 Ubuntu 26.04 and PyTorch 2.14.1+cu130. The Windows launcher is `vision_batch.py`. Transfer the vision code and dataset to the remote experiment cache and return the compact per-seed JSON. The CIFAR-10 archive matched torchvision's MD5 `c58f30108f718f92721af3b95e74349a`. References to the local and remote cache assume separate paths. Raw datasets, checkpoints, and full logs remain under `.cache/`.

## RK3588 real-board validation pending

This is offline PyTorch research. Any onboard delivery requires a target-compiled C++20 inference runtime and RK3588 real-board validation. Control period, deadline, end-to-end p99, worst-case bound, peak memory, thermal/power thresholds, integration dependencies, failure and recovery acceptance, and the comparable RK3588 baseline are pending. The recorded workstation measurements are for offline research.
