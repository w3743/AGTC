# AGTC abstract architecture selection

## Decision

**Advance B3 Causal Transformer as the provisional AGTC offline integration backbone. Keep C3 FastWeight DeltaCols as the leading self-generating memory candidate.** This choice prioritizes live acquisition across both rule shifts, repeatability across seeds and native tail latency. All seven architectures failed the joint retention gate in all three seeds. Exact age-512/1024 memory remained close to chance overall. An on-vehicle backbone decision remains open.

- **B3** led both live novel blocks in final-window memory accuracy, at **21.4% and 23.0%**, with gains of **9.6 and 11.0 percentage points**. It had the lowest mean native p99 for step and step-and-learn, **10.20 µs and 10.90 µs**. It exceeded Static Sparse on nominal memory by 19.1 points and on final-window accuracy in both novel blocks by 9.7 and 9.6 points. Mamba tracked both novel blocks more accurately and led nominal event average precision, 33.4% versus 29.4%. B3's mean nominal memory was 30.5%, versus Mamba's 32.5% and C3's 36.6%.
- **C3** led mean nominal memory at **36.6% ± 0.9%**. It beat Static Sparse and Transformer in all three seeds, by 25.2 and 6.1 points on average. Mamba won two seeds and lost the remaining seed by 28.5 points. C3's exact nominal anchors averaged 7.1% against 6.25% chance. Its OOD tracking RMSE of 0.476 was worse than Static Sparse (0.404) and close to Transformer (0.473). Novel-rule tracking and acquisition also trailed the leading baselines.
- **C2** had the lowest OOD tracking RMSE, **0.376 ± 0.006** versus Mamba's **0.490 ± 0.015**, and the highest OOD event average precision. OOD memory stayed close to chance across all seven. **C4** installed 16 live functional edges in one seed and had a Holm-adjusted Gini result of 0.0273. It showed zero strict held-out double-dissociation or joint-retention passes. The fixed-birth intervention found changes close to zero in the final windows.
- **C1** improved nominal memory by 9.1 points over Static Sparse and met the double-dissociation test in two seeds. Its corrected growth Gini and hub p-values were 0.091 and 1.000. Self-generation improved some nominal tasks, with the size and direction of the advantage depending on the capability.

## Seven architectures × five capabilities

Entries give mean ± sample SD over seeds 0, 1 and 2. Offline and online evaluation ran the exported Stage-0 checkpoints in the ARM64 C++20 executable.

P1 and P2 give all-query accuracy %, exact age-512/1024 accuracy %, tracking RMSE and event average precision %. P3 gives Rule 1 and Rule 2 last-20% minus first-10% memory accuracy in percentage points and tracking RMSE, followed by joint strict retention passes. P4 gives recruitment events by seed, held-out lesion passes, and Holm-adjusted Gini and hub p-values. P5 gives p99 latency in µs for both APIs.

| Architecture | P1 · Nominal | P2 · OOD | P3 · Live | P4 · Growth / lesion | P5 · Native p99 |
| --- | --- | --- | --- | --- | --- |
| C1_DevGrow_Vector | 20.5 ± 1.0 / 6.1 ± 2.1 / 0.203 ± 0.005 / 24.1 ± 2.7 | 7.4 ± 0.0 / 6.2 ± 0.5 / 0.397 ± 0.004 / 8.4 ± 0.9 | +4.8 ± 2.9 / -0.032 ± 0.064<br>+2.1 ± 3.8 / +0.054 ± 0.039<br>0/3 | 2/1/1; 2/3; 0.091/1.000 | 13.80 ± 0.20 / 14.53 ± 0.15 |
| C2_PredCode_FreeTopo | 11.0 ± 0.4 / 6.1 ± 2.2 / 0.167 ± 0.004 / 25.0 ± 3.9 | 7.4 ± 0.1 / 6.2 ± 1.0 / 0.376 ± 0.006 / 10.4 ± 2.1 | -1.8 ± 4.0 / -0.033 ± 0.036<br>+5.7 ± 3.8 / +0.037 ± 0.037<br>0/3 | 0/1/0; 0/3; 1.000/1.000 | 15.10 ± 0.20 / 15.83 ± 0.38 |
| C3_FastWeight_DeltaCols | 36.6 ± 0.9 / 7.1 ± 1.5 / 0.230 ± 0.006 / 24.9 ± 3.7 | 7.2 ± 0.1 / 8.3 ± 1.9 / 0.476 ± 0.001 / 7.9 ± 1.1 | +1.9 ± 2.3 / -0.009 ± 0.071<br>+2.2 ± 1.0 / +0.043 ± 0.128<br>0/3 | 0/1/1; 1/3; 1.000/1.000 | 13.27 ± 0.25 / 14.27 ± 0.12 |
| C4_SynaptoGen_Hybrid | 30.5 ± 0.4 / 7.6 ± 3.4 / 0.189 ± 0.003 / 27.5 ± 4.2 | 7.5 ± 0.3 / 4.2 ± 0.5 / 0.466 ± 0.012 / 8.7 ± 1.8 | +5.0 ± 3.9 / -0.052 ± 0.045<br>+5.7 ± 0.9 / +0.006 ± 0.084<br>0/3 | 0/2/1; 0/3; 0.027/1.000 | 14.70 ± 0.10 / 15.57 ± 0.25 |
| B1_StaticSparse | 11.4 ± 0.4 / 5.2 ± 2.3 / 0.244 ± 0.004 / 22.0 ± 2.5 | 7.1 ± 0.1 / 7.3 ± 3.4 / 0.404 ± 0.011 / 9.5 ± 0.9 | +0.7 ± 1.4 / -0.019 ± 0.044<br>+3.4 ± 1.7 / +0.054 ± 0.062<br>0/3 | — | 13.87 ± 0.15 / 14.43 ± 0.23 |
| B2_BlindGated_MambaSSM | 32.5 ± 21.6 / 5.4 ± 1.1 / 0.190 ± 0.010 / 33.4 ± 4.2 | 6.7 ± 0.2 / 7.1 ± 0.8 / 0.490 ± 0.015 / 7.0 ± 1.8 | +8.8 ± 9.4 / -0.063 ± 0.038<br>+8.9 ± 7.9 / +0.020 ± 0.030<br>0/3 | — | 18.53 ± 0.49 / 18.87 ± 0.50 |
| B3_CausalTransformer | 30.5 ± 0.2 / 6.9 ± 2.1 / 0.212 ± 0.002 / 29.4 ± 3.7 | 7.4 ± 0.3 / 6.4 ± 0.8 / 0.473 ± 0.015 / 9.4 ± 1.6 | +9.6 ± 2.7 / -0.035 ± 0.050<br>+11.0 ± 0.8 / +0.012 ± 0.051<br>0/3 | — | 10.20 ± 0.17 / 10.90 ± 0.44 |

## P1 and P2 · Mixed streams and OOD corruption

Eight interleaved keys are bound at episode start. Other keys continue to overwrite. Non-write payloads are equal-energy decoys. One reserved key has its first and only binding queried at exactly age 512 or age 1024. Accuracy uses non-write queries of age ≥2. Event positives require both the physical threshold and the stored class subset. Frozen tracking scores begin at tick 64.

An independent current-frame quadratic decoder reached 5.94% memory accuracy against 6.25% chance. The single-frame tracking comparator's RMSE was 3.22× and 3.48× the causal filter’s by axis, with the same uncorrupted latent observations and gain given to both. Threshold-only and context-only oracle event precision were 30.5% and 18.0%.

A supplemental comparator using exactly the raw nominal inputs achieved causal RMSE ratios of 3.23× and 2.88×. The second raw-sensor axis fell below 3× in this check.

Each seed uses identical training examples and minibatches across all seven models. Nominal inputs have 10% nonzero channel replacement and mild Gaussian noise. OOD applies 35% replacement, 5% high impulses and per-channel 120-tick freezes. Replacement and impulse rates refer to masks sampled before freezes. Paired nominal and OOD episodes share targets. Each condition uses 96 independent sequences per seed and horizon.

| Architecture | Sensors | 512 acc / anchor / RMSE / AP | 1024 acc / anchor / RMSE / AP |
| --- | --- | --- | --- |
| C1_DevGrow_Vector | nominal | 21.5 ± 1.3 / 4.9 ± 1.2 / 0.205 ± 0.007 / 21.4 ± 2.5 | 19.5 ± 0.6 / 7.3 ± 3.1 / 0.202 ± 0.004 / 26.8 ± 2.9 |
| C1_DevGrow_Vector | ood | 7.7 ± 0.0 / 6.6 ± 2.2 / 0.390 ± 0.003 / 6.8 ± 0.9 | 7.1 ± 0.1 / 5.9 ± 1.2 / 0.405 ± 0.005 / 10.0 ± 1.1 |
| C2_PredCode_FreeTopo | nominal | 11.3 ± 0.3 / 6.9 ± 3.7 / 0.167 ± 0.005 / 22.3 ± 4.2 | 10.8 ± 0.5 / 5.2 ± 2.8 / 0.166 ± 0.003 / 27.7 ± 3.7 |
| C2_PredCode_FreeTopo | ood | 7.7 ± 0.3 / 6.2 ± 1.0 / 0.368 ± 0.010 / 9.4 ± 2.8 | 7.1 ± 0.0 / 6.2 ± 1.8 / 0.384 ± 0.005 / 11.4 ± 1.5 |
| C3_FastWeight_DeltaCols | nominal | 39.6 ± 0.6 / 6.6 ± 4.2 / 0.227 ± 0.006 / 24.3 ± 3.8 | 33.6 ± 1.2 / 7.6 ± 2.6 / 0.233 ± 0.006 / 25.5 ± 3.7 |
| C3_FastWeight_DeltaCols | ood | 7.3 ± 0.2 / 10.8 ± 2.6 / 0.464 ± 0.005 / 6.7 ± 1.3 | 7.0 ± 0.1 / 5.9 ± 1.2 / 0.489 ± 0.003 / 9.0 ± 1.2 |
| C4_SynaptoGen_Hybrid | nominal | 32.4 ± 0.4 / 7.3 ± 5.2 / 0.188 ± 0.005 / 25.6 ± 4.7 | 28.7 ± 0.4 / 8.0 ± 1.6 / 0.191 ± 0.003 / 29.3 ± 3.6 |
| C4_SynaptoGen_Hybrid | ood | 7.7 ± 0.4 / 2.4 ± 0.6 / 0.454 ± 0.009 / 7.5 ± 2.1 | 7.2 ± 0.3 / 5.9 ± 0.6 / 0.479 ± 0.015 / 9.9 ± 1.6 |
| B1_StaticSparse | nominal | 11.8 ± 0.5 / 6.2 ± 1.8 / 0.239 ± 0.005 / 19.5 ± 2.4 | 11.1 ± 0.3 / 4.2 ± 2.8 / 0.249 ± 0.004 / 24.5 ± 2.6 |
| B1_StaticSparse | ood | 7.3 ± 0.2 / 8.7 ± 4.2 / 0.398 ± 0.016 / 7.5 ± 1.4 | 6.8 ± 0.1 / 5.9 ± 2.6 / 0.409 ± 0.007 / 11.5 ± 0.9 |
| B2_BlindGated_MambaSSM | nominal | 33.6 ± 22.7 / 3.5 ± 1.6 / 0.190 ± 0.010 / 30.4 ± 2.7 | 31.4 ± 20.5 / 7.3 ± 2.8 / 0.190 ± 0.010 / 36.4 ± 5.8 |
| B2_BlindGated_MambaSSM | ood | 6.6 ± 0.4 / 5.9 ± 1.2 / 0.482 ± 0.015 / 5.8 ± 1.6 | 6.8 ± 0.2 / 8.3 ± 1.8 / 0.497 ± 0.016 / 8.3 ± 2.1 |
| B3_CausalTransformer | nominal | 30.9 ± 0.4 / 5.9 ± 2.6 / 0.210 ± 0.004 / 26.8 ± 3.8 | 30.2 ± 0.2 / 8.0 ± 2.6 / 0.213 ± 0.001 / 32.0 ± 3.7 |
| B3_CausalTransformer | ood | 7.6 ± 0.4 / 7.6 ± 1.6 / 0.466 ± 0.019 / 8.1 ± 2.3 | 7.1 ± 0.2 / 5.2 ± 2.8 / 0.479 ± 0.011 / 10.6 ± 1.0 |

## P3 · Feedback and return tests

Each checkpoint runs one uninterrupted 16,384-tick stream through nominal, OOD, Rule 1, Rule 2, return nominal and return Rule 1. The forward call receives only sensors. All models use the same normalized eligibility update after prediction, with persistent state and weights, zero BPTT and zero replay. Both novel codebooks have cosine overlap 0.45 with nominal. Live candidates begin at 16 columns and use the same boundary-blind sustained-error trigger.

Each return compares its final 20% against the final 20% of the previous matching block. A strict seed pass requires non-decreasing accuracy and non-increasing tracking RMSE on both returns. Frozen-control traces quantify score drift across different samples in the stream.

| Architecture | Rule 1 Δ pp / RMSE | Rule 2 Δ pp / RMSE | Return nominal Δ pp / RMSE | Return Rule 1 Δ pp / RMSE | Joint strict passes / 3 |
| --- | --- | --- | --- | --- | --- |
| C1_DevGrow_Vector | +4.8 ± 2.9 / -0.032 ± 0.064 | +2.1 ± 3.8 / +0.054 ± 0.039 | +1.5 ± 1.9 / -0.008 ± 0.021 | +0.9 ± 3.5 / +0.005 ± 0.016 | 0 |
| C2_PredCode_FreeTopo | -1.8 ± 4.0 / -0.033 ± 0.036 | +5.7 ± 3.8 / +0.037 ± 0.037 | -0.7 ± 1.2 / +0.007 ± 0.025 | +4.5 ± 2.1 / +0.012 ± 0.007 | 0 |
| C3_FastWeight_DeltaCols | +1.9 ± 2.3 / -0.009 ± 0.071 | +2.2 ± 1.0 / +0.043 ± 0.128 | +2.2 ± 5.6 / +0.032 ± 0.035 | +0.5 ± 1.3 / +0.007 ± 0.058 | 0 |
| C4_SynaptoGen_Hybrid | +5.0 ± 3.9 / -0.052 ± 0.045 | +5.7 ± 0.9 / +0.006 ± 0.084 | +0.8 ± 6.3 / +0.004 ± 0.010 | -3.2 ± 2.5 / +0.003 ± 0.043 | 0 |
| B1_StaticSparse | +0.7 ± 1.4 / -0.019 ± 0.044 | +3.4 ± 1.7 / +0.054 ± 0.062 | +0.4 ± 1.0 / -0.003 ± 0.006 | +1.0 ± 4.9 / +0.004 ± 0.005 | 0 |
| B2_BlindGated_MambaSSM | +8.8 ± 9.4 / -0.063 ± 0.038 | +8.9 ± 7.9 / +0.020 ± 0.030 | -3.4 ± 8.0 / -0.001 ± 0.027 | -8.0 ± 4.9 / +0.006 ± 0.022 | 0 |
| B3_CausalTransformer | +9.6 ± 2.7 / -0.035 ± 0.050 | +11.0 ± 0.8 / +0.012 ± 0.051 | -0.3 ± 8.4 / -0.002 ± 0.010 | -2.5 ± 0.9 / +0.002 ± 0.035 | 0 |

One- and two-to-four-shot bins count scored feedback of the same class within the current novel block. Age two is a query two ticks after its last single binding write. Cells give online and frozen accuracy in percent. Early-shot bins are small and may include knowledge retained from earlier blocks.

| Architecture | Rule | One feedback | Two–four feedback | Age 2 query |
| --- | --- | --- | --- | --- |
| C1_DevGrow_Vector | rule1 | 4.2 ± 3.6 / 12.5 ± 6.2 | 9.0 ± 3.2 / 15.3 ± 1.2 | 12.0 ± 4.4 / 9.6 ± 0.9 |
| C1_DevGrow_Vector | rule2 | 8.3 ± 7.2 / 10.4 ± 9.5 | 11.1 ± 1.2 / 8.3 ± 4.2 | 13.7 ± 4.1 / 9.1 ± 3.6 |
| C2_PredCode_FreeTopo | rule1 | 4.2 ± 3.6 / 14.6 ± 3.6 | 7.6 ± 1.2 / 12.5 ± 4.2 | 6.5 ± 2.2 / 5.8 ± 3.6 |
| C2_PredCode_FreeTopo | rule2 | 4.2 ± 3.6 / 12.5 ± 6.2 | 6.2 ± 7.5 / 14.6 ± 9.1 | 11.0 ± 2.7 / 9.6 ± 4.9 |
| C3_FastWeight_DeltaCols | rule1 | 8.3 ± 3.6 / 8.3 ± 3.6 | 8.3 ± 5.5 / 10.4 ± 3.6 | 13.1 ± 2.8 / 10.0 ± 2.0 |
| C3_FastWeight_DeltaCols | rule2 | 8.3 ± 3.6 / 12.5 ± 6.2 | 9.0 ± 4.3 / 7.6 ± 6.0 | 12.8 ± 1.1 / 9.9 ± 2.7 |
| C4_SynaptoGen_Hybrid | rule1 | 12.5 ± 12.5 / 10.4 ± 9.5 | 11.1 ± 8.4 / 12.5 ± 9.5 | 13.0 ± 3.2 / 6.5 ± 0.6 |
| C4_SynaptoGen_Hybrid | rule2 | 4.2 ± 3.6 / 6.2 ± 6.2 | 13.2 ± 6.4 / 13.2 ± 3.2 | 15.1 ± 5.9 / 10.3 ± 3.4 |
| B1_StaticSparse | rule1 | 8.3 ± 7.2 / 2.1 ± 3.6 | 6.2 ± 2.1 / 10.4 ± 6.2 | 7.4 ± 2.6 / 8.1 ± 2.2 |
| B1_StaticSparse | rule2 | 6.2 ± 6.2 / 8.3 ± 3.6 | 6.2 ± 2.1 / 9.7 ± 2.4 | 9.1 ± 4.2 / 12.1 ± 3.6 |
| B2_BlindGated_MambaSSM | rule1 | 4.2 ± 3.6 / 12.5 ± 6.2 | 1.4 ± 1.2 / 6.2 ± 4.2 | 10.8 ± 4.2 / 6.9 ± 1.2 |
| B2_BlindGated_MambaSSM | rule2 | 6.2 ± 6.2 / 8.3 ± 9.5 | 3.5 ± 4.3 / 3.5 ± 6.0 | 11.7 ± 1.6 / 4.6 ± 2.8 |
| B3_CausalTransformer | rule1 | 8.3 ± 9.5 / 12.5 ± 10.8 | 2.1 ± 2.1 / 4.9 ± 1.2 | 18.8 ± 3.5 / 8.1 ± 1.2 |
| B3_CausalTransformer | rule2 | 12.5 ± 10.8 / 14.6 ± 13.0 | 11.8 ± 9.8 / 11.8 ± 4.3 | 17.5 ± 1.4 / 6.0 ± 4.0 |

## P4 · Self-generation and specialization

The 4,096-draw conditional null preserves recruitment timing, eligible older columns, parent counts and the number of links for each wired destination. Functional links require ≥5 pre/post coactivations for eligibility. It tests out-degree Gini and maximum out-degree, with Holm correction across four candidates and two statistics. C1–C3 contribute parent tags. C4 contributes tags and functional synapses.

Single-column readout silencing on ten calibration episodes ranks columns by standardized memory cross-entropy harm minus tracking MSE harm. The top and bottom three define disjoint slow and fast groups. On 36 fresh episodes per seed, both paired contrasts need a bootstrap 95% lower limit above zero plus positive damage to the intended task. The intervention preserves routing and state updates.

| Architecture | Recruitments by seed | Synapses by seed | Gini / hub | Holm adjusted p | Memory CE contrast | Tracking MSE contrast | Double dissociation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C1_DevGrow_Vector | 2/1/1 | 0/0/0 | 0.830 / 1.33 | 0.0906 / 1.0000 | +0.0743 ± 0.0603 | +0.04753 ± 0.00345 | 2/3 |
| C2_PredCode_FreeTopo | 0/1/0 | 0/0/0 | 0.278 / 0.33 | 1.0000 / 1.0000 | -0.0188 ± 0.0123 | +0.04563 ± 0.04223 | 0/3 |
| C3_FastWeight_DeltaCols | 0/1/1 | 0/0/0 | 0.556 / 0.67 | 1.0000 / 1.0000 | +0.0104 ± 0.1232 | +0.06953 ± 0.02047 | 1/3 |
| C4_SynaptoGen_Hybrid | 0/2/1 | 0/16/0 | 0.552 / 3.00 | 0.0273 / 1.0000 | -0.0089 ± 0.0154 | +0.00327 ± 0.00480 | 0/3 |

| C4 wired minus bare, fixed births | Final 20% Δ memory pp | Final 20% Δ tracking RMSE |
| --- | --- | --- |
| rule1 | +0.00 ± 0.00 | +0.0000 ± 0.0000 |
| rule2 | +0.00 ± 0.00 | +0.0000 ± 0.0000 |
| return_nominal | +0.00 ± 0.00 | -0.0000 ± 0.0000 |
| return_rule1 | +0.00 ± 0.00 | +0.0000 ± 0.0001 |

Paired differences below use identical seeds and are candidate minus Static Sparse. The live columns compare acquisition changes. The paired JSON adds Mamba and Transformer comparisons, return blocks, event AP and per-seed signs.

| Candidate − B1 | P1 acc pp | P1 anchor pp | P1 RMSE | P2 acc pp | P2 anchor pp | P2 RMSE | P3 Rule 1 pp / RMSE | P3 Rule 2 pp / RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C1_DevGrow_Vector | +9.1 ± 0.8 | +0.9 ± 1.2 | -0.041 ± 0.001 | +0.3 ± 0.1 | -1.0 ± 3.9 | -0.006 ± 0.015 | +4.1 ± 4.0 / -0.014 ± 0.020 | -1.3 ± 2.8 / +0.000 ± 0.023 |
| C2_PredCode_FreeTopo | -0.4 ± 0.8 | +0.9 ± 3.7 | -0.077 ± 0.003 | +0.4 ± 0.1 | -1.0 ± 4.1 | -0.027 ± 0.006 | -2.6 ± 5.1 / -0.014 ± 0.013 | +2.3 ± 2.4 / -0.017 ± 0.026 |
| C3_FastWeight_DeltaCols | +25.2 ± 0.9 | +1.9 ± 3.8 | -0.014 ± 0.003 | +0.1 ± 0.1 | +1.0 ± 3.2 | +0.073 ± 0.010 | +1.2 ± 0.9 / +0.010 ± 0.030 | -1.3 ± 2.6 / -0.011 ± 0.068 |
| C4_SynaptoGen_Hybrid | +19.1 ± 0.6 | +2.4 ± 5.5 | -0.055 ± 0.006 | +0.4 ± 0.2 | -3.1 ± 3.9 | +0.063 ± 0.022 | +4.3 ± 3.6 / -0.034 ± 0.004 | +2.3 ± 2.2 / -0.048 ± 0.023 |

## P5 · MAC accounting, parity and timing

The conservative ledger spans **9,767–10,232 MACs/tick**, a **4.76%** spread relative to the minimum. The original gate used 4.40%. The conservative audit also counts scalar reliability, plasticity and attention-logit affine terms. The shared feedback learner adds 462 MACs for eligibility, normalization and the readout update. Other scalar and structural work is included in runtime timing. The Transformer uses a fixed 32-position causal window with startup padding. DeltaCols use fixed-size 16×16 matrices.

Parity compares every output element, routing mask and final adaptive weight against an FP32 reference on 1,650 sequential OOD ticks per model and API. The untrained gate uses native PyTorch FP32 kernels as the reference for all seven. Trained Mamba uses an independent ordered scalar FP32 reference. Its direct comparison against default PyTorch vector math exceeded 1e-5 and is retained separately. C4 parity uses the native edge install times and weights as the reference graph. The two forced recruitment events have bitwise-identical predictions against their controls on the event tick.

| Architecture | Active MACs | Gate step | Gate learn | Trained step | Trained learn | Trained online weights |
| --- | --- | --- | --- | --- | --- | --- |
| C1_DevGrow_Vector | 9799/9935/10071 | 5.96e-07 | 7.75e-07 | 3.58e-06 | 3.34e-06 | 8.94e-08 |
| C2_PredCode_FreeTopo | 9943/10083/10223 | 3.58e-07 | 7.15e-07 | 2.86e-06 | 2.86e-06 | 9.69e-08 |
| C3_FastWeight_DeltaCols | 9802/9938/10074 | 5.96e-07 | 9.54e-07 | 6.85e-06 | 5.72e-06 | 1.79e-07 |
| C4_SynaptoGen_Hybrid | 9946/10092/10232 | 2.98e-07 | 5.96e-07 | 8.58e-06 | 4.77e-06 | 1.34e-07 |
| B1_StaticSparse | 9767 | 5.96e-07 | 6.78e-07 | 2.86e-06 | 2.86e-06 | 1.34e-07 |
| B2_BlindGated_MambaSSM | 9946 | 5.36e-07 | 1.07e-06 | 1.91e-06 | 1.91e-06 | 5.96e-08 |
| B3_CausalTransformer | 10174 | 5.96e-07 | 6.56e-07 | 5.25e-06 | 4.77e-06 | 1.49e-07 |

| Architecture | Method | p50 µs | p95 µs | p99 µs | Max µs mean ± SD | Highest observed µs |
| --- | --- | --- | --- | --- | --- | --- |
| C1_DevGrow_Vector | step | 6.27 ± 0.61 | 8.07 ± 0.06 | 13.80 ± 0.20 | 554.53 ± 77.64 | 643.10 |
| C1_DevGrow_Vector | step_and_learn | 6.33 ± 0.91 | 8.50 ± 0.17 | 14.53 ± 0.15 | 531.97 ± 117.79 | 662.70 |
| C2_PredCode_FreeTopo | step | 7.07 ± 0.38 | 8.67 ± 0.12 | 15.10 ± 0.20 | 769.50 ± 310.63 | 1108.50 |
| C2_PredCode_FreeTopo | step_and_learn | 7.43 ± 0.38 | 8.97 ± 0.15 | 15.83 ± 0.38 | 543.43 ± 73.41 | 595.10 |
| C3_FastWeight_DeltaCols | step | 6.43 ± 0.06 | 7.50 ± 0.36 | 13.27 ± 0.25 | 576.33 ± 63.54 | 644.70 |
| C3_FastWeight_DeltaCols | step_and_learn | 6.77 ± 0.15 | 8.03 ± 0.32 | 14.27 ± 0.12 | 2026.00 ± 1824.52 | 4049.80 |
| C4_SynaptoGen_Hybrid | step | 7.00 ± 0.10 | 7.97 ± 0.15 | 14.70 ± 0.10 | 564.73 ± 22.26 | 588.70 |
| C4_SynaptoGen_Hybrid | step_and_learn | 6.90 ± 0.26 | 8.63 ± 0.40 | 15.57 ± 0.25 | 585.53 ± 96.61 | 661.80 |
| B1_StaticSparse | step | 6.63 ± 0.15 | 8.10 ± 0.10 | 13.87 ± 0.15 | 639.87 ± 119.65 | 777.80 |
| B1_StaticSparse | step_and_learn | 6.40 ± 0.50 | 8.40 ± 0.17 | 14.43 ± 0.23 | 3069.20 ± 4086.97 | 7783.90 |
| B2_BlindGated_MambaSSM | step | 7.73 ± 0.97 | 11.63 ± 0.25 | 18.53 ± 0.49 | 1297.07 ± 624.96 | 2016.00 |
| B2_BlindGated_MambaSSM | step_and_learn | 7.80 ± 0.72 | 11.77 ± 0.31 | 18.87 ± 0.50 | 835.97 ± 129.62 | 983.30 |
| B3_CausalTransformer | step | 5.03 ± 0.06 | 8.03 ± 0.06 | 10.20 ± 0.17 | 623.03 ± 162.68 | 718.90 |
| B3_CausalTransformer | step_and_learn | 5.43 ± 0.32 | 8.27 ± 0.12 | 10.90 ± 0.44 | 475.80 ± 155.16 | 621.00 |

GCC 15.2.0 with C++20, -O3, -march=native and -ffp-contract=off. Timing used one pinned WSL2 aarch64 CPU on the RTX Spark N1X host. Each API ran 131,072 timed ticks per seed after warming a separate runner. Each call was wrapped by CLOCK_MONOTONIC_RAW samples. Raw timings, process CPU time, cumulative child RSS high-water marks and available thermal/frequency data are retained. The observed maximum includes host scheduling and measurement overhead.

## Reproducibility and AGTC scope

Stage-0 uses 1,440 optimizer updates of 48 × 64 ticks and 2,688 unique nominal sequences per seed. Candidates phase in four reserve columns starting at 25% and four more starting at 62.5%, reaching full eligibility by the last update. Frozen C1–C4 evaluation uses 24 columns. Live C1–C4 start at 16. Both births exclude the new columns on their event tick, then ramp them over 192 ticks. Reserve weights were learned during development. Parent tags record salience. C4 installs up to two signed links per new column using actual older-column pre- and newborn post-activation statistics.

The 480-update screening iteration exposed weak fast-weight signal. The final protocol bounded and normalized delta keys and moved Hebbian wiring to actual newborn activation. The seven-architecture gate ran again before all 21 final fits. The screening checkpoints are archived separately.

This offline research benchmark uses abstract synthetic sensors and a standalone C++20 runner. RK3588 real-board validation, target control periods and deadlines, sustained power and thermal budgets, and worst-case response remain pending.

```sh
python -B arch_select_v1_tests.py
python -B arch_select_v1_train.py
python -B arch_select_v1_eval.py --screen --capability --parity --timing
python -B arch_select_v1_followup.py
python -B arch_select_v1_tracking_check.py
python -B arch_select_v1_report.py
```

Use /opt/agtc-brain-cuda/bin/python for the offline stages. See [gate evidence](gate.json), [paired differences](paired_differences.json), [growth null](growth_holm.json), [verification summary](arch_select_v1_verification.json), and [native environment](environment.json). Per-seed folders hold the .ftbin, live predictions and timing samples.
