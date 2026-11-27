# arch_select_v3 · Fair-supervision PredDelta-FreeTopo

**Decision.** Keep EdgeSelfGen-Scale on `brain/main`. PredDelta-v3 is an offline exact-anchor candidate with evaluated seed(s) 0, 1, 2. The seed-0 smoke passed. EdgeSelfGen-Scale reported 88.53% strict-OOD recall, 0.0511 tracking RMSE, and five bit-identical learned groups across three seeds on its own tasks. A direct promotion comparison on the same sensor and return probes remains open. [Selected backbone](../../ARCHITECTURE_DECISION.md)

![Exact-age, tracking, live return and latency bake-off](arch_select_v3_bakeoff.png)

## Promotion criteria

| Protocol | Nominal ≥75% at each age | OOD ≥55% at each age | Rank 1 matched / including reference | RMSE reduction vs Mamba ≥20% | Strict joint zero-forgetting | All 3 learned groups unchanged | Held-out lesions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 84.0%/72.6% | 65.6%/68.4% | Yes / No | 9.4% | 3/3 | 3/3 | 3/3 |
| B | 84.4%/70.8% | 65.3%/67.4% | Yes / Yes | 10.7% | 3/3 | 3/3 | 3/3 |

Protocol A missed the 75% nominal minimum at age 1024.
Protocol A missed the 20% mean OOD tracking improvement over Mamba.
Protocol A had higher OOD RMSE than Mamba in seed 2.
The long-window reference led Protocol A tracking at 0.1601 RMSE with 38,238 MACs per tick.
Protocol B missed the 75% nominal minimum at age 1024.
Protocol B missed the 20% mean OOD tracking improvement over Mamba.

## Stage-0 comparison

Protocol A gives all models the same query cross-entropy, two-axis tracking MSE, and event BCE. It also fits the same 19→9 auxiliary head on each model's task outputs, with per-tick key cross-entropy and write BCE weighted by 0.25. Protocol B omits that head and both label tensors. Training uses 720 updates of 32 × 256 ticks, 2,688 clips per seed, identical minibatch schedules, and 10% nominal replacement. Training anchors span ages 2–240. The query masks select scored ticks in both protocols. No OOD clips or OOD-derived targets enter the optimizer. The Stage-0 record stores corpus, schedule, label and checkpoint digests.

All models receive the same raw minibatches and causal amplitude/repetition filter. PredDelta-v3 additionally uses the simulator's sensor calibration to demix physical coordinates in anonymous address and payload order. Key and payload axis permutation separates the coordinate ordering from the target classes. The candidate hard-selects an address from the fixed physical layout, and delayed query gradients learn the payload and label mapping. The event gate combines multichannel payload coherence, key strength and sensor availability with a bounded learned correction. The physical layout and gate are architectural priors. Identical labels and loss isolate the extra label confound from v2. The comparison tests the complete candidate including the calibration, so its gain cannot be assigned solely to the Delta Rule.

PredCode suppresses samples outside the designed sensor range and channels repeating their previous value. A causal fault EWMA changes the compensation for both tracking traces and write acceptance. Under sensor damage an occupied address requires new evidence beyond its previous quality. An empty address has a lower evidence threshold. The fixed engineering choices were checked on separate development streams, including an OOD diagnostic. The observed age-512 and age-1024 probes initialize the reserved address at tick 0. This differs from remembering a late write arriving after a sustained sensor fault. Ordinary OOD query accuracy is included in the tables.

The one-hot Delta address reduces its update to `W[k] += gate * (value - W[k])`. Recall precedes the write, and a zero gate preserves the stored weights exactly. One content-addressed column and two competitive tracking columns supply separate readout contributions.

The main MAC ledger counts the frozen inference kernel, including PredDelta's calibrated projections, at the capacities used by the frozen comparison. The two growth candidates use 20 resident columns and the fixed models use 16. PredDelta has a wider kernel at 24 columns, which the live, lesion, and timing probes exercise separately. Common thresholding and repeated-sample comparisons are outside the MAC count. Live competition and feedback add work, measured in the complete native API. The 512-position reference reaches age 511 when the query is included and sits outside the matched MAC family.

| Model | Frozen comparison columns | MACs at 16 columns | MACs at 20 | MACs at 24 |
| --- | --- | --- | --- | --- |
| PredDelta-v3 | 20 | 10,426 | 10,554 | 10,682 |
| C1_DevGrow_Vector | 20 | 10,135 | 10,271 | 10,407 |
| B1_StaticSparse | 16 | 10,103 | — | — |
| B2_BlindGated_MambaSSM | 16 | 10,410 | — | — |
| B3_CausalTransformer | 16 | 10,398 | — | — |
| B3_LongWin_512 | 16 | 38,238 | — | — |

## Exact-age frozen inference

Each set has 96 held-out episodes per seed and one reserved-key query per episode. Nominal and OOD targets are paired. Strict OOD uses 35% random replacements, 5% single-channel ±7 impulses, and 120-tick channel freezes. Tracking RMSE starts at tick 64. Tables show mean ± sample SD over evaluated seeds. Query and event AP use all scored ticks. Exact anchor chance is 6.25%.

### Protocol A

| Model | Sensor condition | Exact age | Exact anchor % | All queries % | Tracking RMSE | Event AP % |
| --- | --- | --- | --- | --- | --- | --- |
| PredDelta-v3 | nominal | 512 | 84.03 ± 2.41 | 86.83 ± 0.12 | 0.1427 ± 0.0004 | 66.12 ± 7.38 |
| PredDelta-v3 | nominal | 1024 | 72.57 ± 3.35 | 85.68 ± 0.25 | 0.1465 ± 0.0028 | 68.54 ± 2.21 |
| PredDelta-v3 | ood | 512 | 65.62 ± 1.04 | 20.21 ± 0.49 | 0.1834 ± 0.0025 | 22.20 ± 2.93 |
| PredDelta-v3 | ood | 1024 | 68.40 ± 3.66 | 18.04 ± 0.34 | 0.1816 ± 0.0045 | 20.71 ± 4.39 |
| C1_DevGrow_Vector | nominal | 512 | 5.56 ± 0.60 | 9.30 ± 0.20 | 0.1273 ± 0.0029 | 31.57 ± 3.71 |
| C1_DevGrow_Vector | nominal | 1024 | 5.56 ± 3.66 | 8.86 ± 0.32 | 0.1274 ± 0.0022 | 28.72 ± 1.57 |
| C1_DevGrow_Vector | ood | 512 | 6.25 ± 1.04 | 7.69 ± 0.14 | 0.2187 ± 0.0044 | 23.85 ± 3.15 |
| C1_DevGrow_Vector | ood | 1024 | 6.25 ± 4.54 | 7.48 ± 0.17 | 0.2051 ± 0.0025 | 24.54 ± 2.70 |
| B1_StaticSparse | nominal | 512 | 8.68 ± 2.62 | 8.74 ± 0.34 | 0.1622 ± 0.0003 | 28.47 ± 4.61 |
| B1_StaticSparse | nominal | 1024 | 7.29 ± 3.13 | 8.35 ± 0.17 | 0.1644 ± 0.0015 | 27.61 ± 2.24 |
| B1_StaticSparse | ood | 512 | 7.64 ± 0.60 | 7.49 ± 0.09 | 0.2266 ± 0.0055 | 22.90 ± 4.18 |
| B1_StaticSparse | ood | 1024 | 5.90 ± 1.20 | 7.11 ± 0.13 | 0.2098 ± 0.0007 | 24.46 ± 3.27 |
| B2_BlindGated_MambaSSM | nominal | 512 | 5.21 ± 2.08 | 6.53 ± 0.38 | 0.1200 ± 0.0096 | 30.54 ± 5.87 |
| B2_BlindGated_MambaSSM | nominal | 1024 | 5.21 ± 1.80 | 6.72 ± 0.58 | 0.1245 ± 0.0052 | 28.26 ± 1.69 |
| B2_BlindGated_MambaSSM | ood | 512 | 6.94 ± 2.17 | 6.36 ± 0.24 | 0.2070 ± 0.0180 | 26.26 ± 4.68 |
| B2_BlindGated_MambaSSM | ood | 1024 | 4.17 ± 2.76 | 6.49 ± 0.14 | 0.1960 ± 0.0159 | 25.75 ± 2.90 |
| B3_CausalTransformer | nominal | 512 | 7.29 ± 1.04 | 6.54 ± 0.28 | 0.1948 ± 0.0031 | 27.54 ± 3.36 |
| B3_CausalTransformer | nominal | 1024 | 3.12 ± 1.80 | 6.50 ± 0.34 | 0.1924 ± 0.0016 | 25.38 ± 2.30 |
| B3_CausalTransformer | ood | 512 | 6.60 ± 4.70 | 6.49 ± 0.08 | 0.2557 ± 0.0015 | 22.82 ± 2.28 |
| B3_CausalTransformer | ood | 1024 | 4.17 ± 1.80 | 6.41 ± 0.13 | 0.2487 ± 0.0025 | 21.86 ± 3.03 |
| B3_LongWin_512 | nominal | 512 | 5.90 ± 0.60 | 6.34 ± 0.38 | 0.1118 ± 0.0054 | 30.45 ± 4.67 |
| B3_LongWin_512 | nominal | 1024 | 6.25 ± 2.76 | 6.34 ± 0.18 | 0.1276 ± 0.0038 | 28.76 ± 2.22 |
| B3_LongWin_512 | ood | 512 | 7.64 ± 2.41 | 6.28 ± 0.24 | 0.1585 ± 0.0039 | 26.91 ± 4.42 |
| B3_LongWin_512 | ood | 1024 | 6.25 ± 2.08 | 6.36 ± 0.18 | 0.1618 ± 0.0037 | 26.88 ± 2.05 |

### Protocol B

| Model | Sensor condition | Exact age | Exact anchor % | All queries % | Tracking RMSE | Event AP % |
| --- | --- | --- | --- | --- | --- | --- |
| PredDelta-v3 | nominal | 512 | 84.38 ± 2.08 | 87.00 ± 0.14 | 0.1425 ± 0.0005 | 66.69 ± 6.79 |
| PredDelta-v3 | nominal | 1024 | 70.83 ± 2.08 | 85.63 ± 0.08 | 0.1462 ± 0.0027 | 68.92 ± 3.06 |
| PredDelta-v3 | ood | 512 | 65.28 ± 1.20 | 20.42 ± 0.63 | 0.1825 ± 0.0022 | 22.72 ± 2.22 |
| PredDelta-v3 | ood | 1024 | 67.36 ± 2.17 | 17.97 ± 0.34 | 0.1804 ± 0.0045 | 21.04 ± 4.82 |
| B2_BlindGated_MambaSSM | nominal | 512 | 5.56 ± 3.18 | 6.99 ± 0.99 | 0.1191 ± 0.0104 | 29.62 ± 4.97 |
| B2_BlindGated_MambaSSM | nominal | 1024 | 6.94 ± 1.59 | 7.02 ± 0.83 | 0.1234 ± 0.0055 | 28.51 ± 1.55 |
| B2_BlindGated_MambaSSM | ood | 512 | 6.25 ± 0.00 | 6.45 ± 0.32 | 0.2083 ± 0.0145 | 26.33 ± 4.60 |
| B2_BlindGated_MambaSSM | ood | 1024 | 6.94 ± 1.20 | 6.60 ± 0.18 | 0.1980 ± 0.0126 | 26.20 ± 2.59 |
| B3_CausalTransformer | nominal | 512 | 5.90 ± 2.62 | 7.15 ± 0.68 | 0.1939 ± 0.0035 | 27.41 ± 3.92 |
| B3_CausalTransformer | nominal | 1024 | 7.64 ± 1.59 | 7.37 ± 0.72 | 0.1915 ± 0.0012 | 25.49 ± 2.22 |
| B3_CausalTransformer | ood | 512 | 6.94 ± 2.62 | 6.71 ± 0.37 | 0.2539 ± 0.0011 | 23.04 ± 2.21 |
| B3_CausalTransformer | ood | 1024 | 10.76 ± 1.20 | 6.93 ± 0.39 | 0.2467 ± 0.0024 | 22.21 ± 2.65 |

### Transformer boundary control at exact age 511

| Model | Sensor condition | Exact anchor % | Tracking RMSE |
| --- | --- | --- | --- |
| B3_CausalTransformer | nominal | 7.29 ± 3.13 | 0.1909 ± 0.0015 |
| B3_CausalTransformer | ood | 5.56 ± 0.60 | 0.2470 ± 0.0024 |
| B3_LongWin_512 | nominal | 7.29 ± 3.13 | 0.1128 ± 0.0017 |
| B3_LongWin_512 | ood | 5.90 ± 1.59 | 0.1569 ± 0.0061 |

### PredDelta write-gate audit

The reserved address has no true write after the first tick in these episodes. The later-write column counts episodes with any subsequent positive gate on that address. Impulse queries contain at least one injected impulse on a non-frozen channel. These are observed gate rates on the original probes.

| Protocol | Sensors | Age | Initial bind gate % | Later reserved write % of episodes | Ordinary query gate % | Impulse query gate % | Final query address correct % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | nominal | 512 | 100.00 ± 0.00 | 34.38 ± 6.83 | 0.67 ± 0.08 | — | 99.65 ± 0.60 |
| A | nominal | 1024 | 100.00 ± 0.00 | 60.07 ± 3.01 | 0.69 ± 0.00 | — | 99.31 ± 0.60 |
| A | ood | 512 | 97.22 ± 1.20 | 14.93 ± 5.35 | 0.24 ± 0.02 | 0.19 ± 0.02 | 89.24 ± 2.17 |
| A | ood | 1024 | 97.57 ± 2.41 | 12.15 ± 2.17 | 0.12 ± 0.00 | 0.09 ± 0.00 | 87.50 ± 1.04 |
| B | nominal | 512 | 100.00 ± 0.00 | 34.38 ± 6.83 | 0.67 ± 0.08 | — | 99.65 ± 0.60 |
| B | nominal | 1024 | 100.00 ± 0.00 | 60.07 ± 3.01 | 0.69 ± 0.00 | — | 99.31 ± 0.60 |
| B | ood | 512 | 97.22 ± 1.20 | 14.93 ± 5.35 | 0.24 ± 0.02 | 0.19 ± 0.02 | 89.24 ± 2.17 |
| B | ood | 1024 | 97.57 ± 2.41 | 12.15 ± 2.17 | 0.12 ± 0.00 | 0.09 ± 0.00 | 87.50 ± 1.04 |

## v2 to v3

Published v2 values are rounded and use additional candidate-only descriptor labels. The tracking and memory models, inputs, and live stream also changed. [Architecture selection v2](../arch_select_v2/README.md)

| Protocol | Condition | Age | v2 anchor % | v3 anchor % | Δ pp | v2 RMSE | v3 RMSE | Δ RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | nominal | 512 | 75.3 | 84.03 ± 2.41 | +8.73 ± 2.41 | 0.126 | 0.1427 ± 0.0004 | +0.0167 ± 0.0004 |
| A | nominal | 1024 | 74.7 | 72.57 ± 3.35 | -2.13 ± 3.35 | 0.126 | 0.1465 ± 0.0028 | +0.0205 ± 0.0028 |
| A | ood | 512 | 8.7 | 65.62 ± 1.04 | +56.93 ± 1.04 | 0.356 | 0.1834 ± 0.0025 | -0.1726 ± 0.0025 |
| A | ood | 1024 | 7.6 | 68.40 ± 3.66 | +60.80 ± 3.66 | 0.339 | 0.1816 ± 0.0045 | -0.1574 ± 0.0045 |
| B | nominal | 512 | 75.3 | 84.38 ± 2.08 | +9.08 ± 2.08 | 0.126 | 0.1425 ± 0.0005 | +0.0165 ± 0.0005 |
| B | nominal | 1024 | 74.7 | 70.83 ± 2.08 | -3.87 ± 2.08 | 0.126 | 0.1462 ± 0.0027 | +0.0202 ± 0.0027 |
| B | ood | 512 | 8.7 | 65.28 ± 1.20 | +56.58 ± 1.20 | 0.356 | 0.1825 ± 0.0022 | -0.1735 ± 0.0022 |
| B | ood | 1024 | 7.6 | 67.36 ± 2.17 | +59.76 ± 2.17 | 0.339 | 0.1804 ± 0.0045 | -0.1586 ± 0.0045 |

## Live C++20 acquisition and return

Both PredDelta-v3 protocols run the same continuous 14,336-tick stream per seed. It uses Nominal → Rule 1 → Rule 2 → Return Nominal → Return Rule 1. Each recruited group keeps its own Delta binding state, learnable class centers, diagonal-RLS readout and regime prototype. Center competition uses the PredCode-cleaned sensor residual. The learner freezes at full coverage and ≥1,200 updates or at the 1,800-update cap. Both return blocks receive zero feedback. Sensor-driven writes into each group's episodic working slot continue during returns and are separate from the immutable learned feedback slot. Bit checks cover the consolidated feedback weights, class centers, Diag-RLS and prototype.

Acquisition compares novel-block last 20% with its first 10%. Strict joint retention requires query accuracy to be nondecreasing and tracking RMSE to be nonincreasing on both returns, using the last 20% of each block. The two windows contain independent draws on a continuous physical trajectory. Frozen bytes and strict realized return metrics answer distinct questions.

| Protocol | Comparison | Memory Δ pp | RMSE Δ | Both metrics pass |
| --- | --- | --- | --- | --- |
| A | Acquire Rule 1 | +77.80 ± 4.53 | +0.0351 ± 0.0202 | 0/3 |
| A | Acquire Rule 2 | +58.41 ± 12.93 | +0.0223 ± 0.0161 | 0/3 |
| A | Return Nominal | +9.13 ± 11.48 | -0.0161 ± 0.0102 | 3/3 |
| A | Return Rule 1 | +5.62 ± 3.61 | -0.0294 ± 0.0302 | 3/3 |
| B | Acquire Rule 1 | +77.70 ± 4.57 | +0.0314 ± 0.0207 | 0/3 |
| B | Acquire Rule 2 | +58.41 ± 12.93 | +0.0230 ± 0.0317 | 0/3 |
| B | Return Nominal | +8.71 ± 10.74 | -0.0146 ± 0.0118 | 3/3 |
| B | Return Rule 1 | +5.62 ± 3.61 | -0.0309 ± 0.0317 | 3/3 |

| Protocol | Block | Final-window recall % | Final-window RMSE |
| --- | --- | --- | --- |
| A | Rule 1 | 85.87 ± 2.73 | 0.1524 ± 0.0270 |
| A | Rule 2 | 88.09 ± 3.98 | 0.1753 ± 0.0231 |
| A | Return Nominal | 93.27 ± 4.28 | 0.1129 ± 0.0095 |
| A | Return Rule 1 | 91.49 ± 0.89 | 0.1229 ± 0.0036 |
| B | Rule 1 | 85.87 ± 2.73 | 0.1529 ± 0.0319 |
| B | Rule 2 | 88.09 ± 3.98 | 0.1724 ± 0.0334 |
| B | Return Nominal | 93.27 ± 4.28 | 0.1130 ± 0.0098 |
| B | Return Rule 1 | 91.49 ± 0.89 | 0.1219 ± 0.0071 |

Recall improved during acquisition in both novel blocks. Mean tracking RMSE increased from the initial to the final window in both blocks and both protocols.

| Protocol | Seed | Return Nominal Δ pp / Δ RMSE | Return Rule 1 Δ pp / Δ RMSE | First 20% return recall N / R1 | Frozen / coverage | Strict joint |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0 | +2.43 / -0.0227 | +4.91 / -0.0190 | 7.8% / 44.5% | 3/3 · 16/16/16 | Pass |
| B | 0 | +2.43 / -0.0217 | +4.91 / -0.0200 | 7.8% / 44.5% | 3/3 · 16/16/16 | Pass |
| A | 1 | +2.58 / -0.0213 | +9.53 / -0.0635 | 53.5% / 41.3% | 3/3 · 16/16/16 | Pass |
| B | 1 | +2.58 / -0.0211 | +9.53 / -0.0666 | 53.5% / 41.3% | 3/3 · 16/16/16 | Pass |
| A | 2 | +22.39 / -0.0043 | +2.42 / -0.0059 | 45.3% / 15.4% | 3/3 · 16/16/16 | Pass |
| B | 2 | +21.11 / -0.0010 | +2.42 / -0.0062 | 45.3% / 15.4% | 3/3 · 16/16/16 | Pass |

| Protocol | Return | v2 Δ pp / Δ RMSE | v3 Δ pp / Δ RMSE | v3 − v2 |
| --- | --- | --- | --- | --- |
| A | Nominal | -49.8 / +0.365 | +9.13 ± 11.48 / -0.0161 ± 0.0102 | +58.93 pp / -0.3811 |
| A | Rule 1 | -75.7 / +0.309 | +5.62 ± 3.61 / -0.0294 ± 0.0302 | +81.32 pp / -0.3384 |
| B | Nominal | -49.8 / +0.365 | +8.71 ± 10.74 / -0.0146 ± 0.0118 | +58.51 pp / -0.3796 |
| B | Rule 1 | -75.7 / +0.309 | +5.62 ± 3.61 / -0.0309 ± 0.0317 | +81.32 pp / -0.3399 |

Earlier runtime checks caught an over-sensitive detector, a mismatch between the Stage-0 anonymous latent bank and the live class-space bank, and an unregularized Diag-RLS correction that drifted across physical trajectories. The initial seed-0 smoke failed both joint returns. The final learner decodes live writes in class space, requires nearest-center coherence and a margin, and bounds its tracking update.

## Held-out causal audit

Disjoint three-column lesions are selected on ten calibration episodes. The audit compares intended-task damage on 36 separately sampled nominal episodes using a paired 4,096-draw bootstrap. Both lower 95% confidence limits must exceed zero. The architecture gives association and tracking columns distinct roles, so a pass establishes causal dependence under the intervention. The parent-tag topology test conditions on growth times and eligible older columns. The tags carry no functional synapses.

| Protocol | Seed | Memory CE contrast | Tracking MSE contrast | Held-out pass |
| --- | --- | --- | --- | --- |
| A | 0 | +0.56696 | +0.09935 | Pass |
| B | 0 | +0.56533 | +0.10244 | Pass |
| A | 1 | +0.54420 | +0.05714 | Pass |
| B | 1 | +0.55538 | +0.06709 | Pass |
| A | 2 | +0.57142 | +0.05127 | Pass |
| B | 2 | +0.58622 | +0.06782 | Pass |

| Protocol | Parent Gini Holm p | Peak outdegree Holm p | Conditional draws |
| --- | --- | --- | --- |
| A | 1.00000 | 1.00000 | 4096 |
| B | 1.00000 | 1.00000 | 4096 |

## Pretraining checks and native latency

The five matched kernels spread 4.46% relative to their minimum. The causal vs single-frame tracking ratios were 3.84× / 4.05× at age 512 and 3.87× / 4.43× at age 1024. Single-frame exact-anchor accuracy was 6.64% / 6.84%. Both recruitment prefixes matched capacity-limited controls including the birth tick. FP32 parity set a strict 1e-5 limit on native outputs and state. Pretraining differences for both candidate APIs were 0 and 0. An isolated native write retained bit-identical memory features through age 4,096. 33/33 trained API cases (maximum absolute error 0) passed. [Raw audit](raw_sensor_tracking_audit.json) [Pretraining gate](pretraining_gate.json) [Seed-0 smoke](smoke_gate.json)

Timing uses the Protocol A candidate and 131,072 end-to-end calls per CPU affinity, seed, resident capacity, and API. `step_and_learn()` remains callable after the learner freezes. The update-only column covers calls that actually changed online parameters. Maxima are observed samples. [Timing summary](timing_summary.json) [Host environment](environment.json)

| Resident columns | API | Seeds | p50 µs | p95 µs | p99 µs | max µs | Largest max µs | Active update p99 µs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | step() | 3 | 4.03 ± 0.06 | 4.30 ± 0.10 | 9.37 ± 0.97 | 5293.30 ± 7851.13 | 14359.00 | — |
| 16 | step_and_learn() | 3 | 4.13 ± 0.06 | 4.77 ± 0.81 | 10.53 ± 3.27 | 12993.27 ± 10707.84 | 20172.90 | 5.97 ± 2.54 |
| 20 | step() | 3 | 4.10 ± 0.00 | 4.57 ± 0.15 | 10.57 ± 2.20 | 751.80 ± 130.92 | 853.90 | — |
| 20 | step_and_learn() | 3 | 4.07 ± 0.06 | 5.30 ± 1.25 | 10.20 ± 2.69 | 858.77 ± 13.63 | 874.50 | 8.07 ± 2.85 |
| 24 | step() | 3 | 4.10 ± 0.00 | 4.73 ± 0.58 | 9.84 ± 1.11 | 25777.53 ± 43026.37 | 75460.00 | — |
| 24 | step_and_learn() | 3 | 4.07 ± 0.06 | 6.50 ± 1.04 | 11.63 ± 2.16 | 1365.00 ± 588.58 | 1970.30 | 10.93 ± 4.04 |

The largest host sample was 75.46 ms for seed 0 at 24 columns in `step()`. The run recorded per-call elapsed time and aggregate host resources. Attribution of this sample awaits scheduler and runtime tracing.

### AGENTS.md and RK3588 acceptance

These results are offline N1X CUDA training and desktop ARM64 WSL2 C++20 benchmarks. Python is offline training, analysis and orchestration. The vehicle build, control period, end-to-end and tail limits, jitter, sustained power and temperature, abnormal/recovery behavior and real-time worst-case response all await RK3588 measurement and acceptance. [Repository AGENTS.md](../../../../AGENTS.md)

## Reproduction

Run from the research directory in local Ubuntu-26.04 WSL2. Check the seed-0 smoke exit status before training seeds 1 and 2.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=/opt/agtc-brain-cuda/bin/python
$p -B arch_select_v3_tracking_check.py
$p -B arch_select_v3_tests.py
$p -B arch_select_v3_train.py --seeds 0 --kinds 3 5
$p -B arch_select_v3_eval.py smoke
$p -B arch_select_v3_train.py
$p -B arch_select_v3_eval.py full
$p -B arch_select_v3_tests.py --trained
$p -B arch_select_v3_eval.py timing
$p -B arch_select_v3_report.py
```

Per-seed native results and source/checkpoint hashes accompany this report. [Evidence manifest](evidence_manifest.json) [Promotion summary](promotion_summary.json)
