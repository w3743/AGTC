# AGTC PredDelta-FreeTopo architecture bake-off

## Architecture decision

Advance PredDelta-FreeTopo as an offline frozen backbone candidate. Keep protected live learning in research pending consistent retention on both returns. PredDelta-FreeTopo recorded nominal exact-age accuracy of 75.3 ± 4.7% at 512 and 74.7 ± 4.3% at 1,024. Under strict OOD its exact-anchor accuracy averaged 8.2 ± 0.8% across ages, with 6.25% chance. Its OOD tracking RMSE delta relative to Mamba was -0.10 ± 0.04. Joint retention passed in 0/3 seeds. The target-board decision awaits RK3588 evidence.

| Seed 0 native gate | Observed | Threshold | Result |
| --- | --- | --- | --- |
| Nominal exact age-512 anchor | 80.21% | ≥70% | Pass |
| Strict OOD tracking RMSE, equally weighted over ages | 0.35022 | < Mamba 0.44705 | Pass |

The gate used 96 matched episodes per condition and age, with checkpoint and raw metric records in [smoke.json](smoke.json).

## Architecture and comparability

PredDelta uses a nominal predictive filter for tracking and a separate full-modality event/key/value descriptor for associative storage. The descriptor is fitted with nominal key and write annotations, extra auxiliary supervision specific to PredDelta. Its comparison includes that supervision along with the memory architecture. Isolating their contributions requires a matched auxiliary-supervision ablation.

PredDelta discretizes the decoded key onto fixed orthonormal 16-dimensional addresses. It routes one winner to a stable key slot and selects two competitive winners. The active delta memory has zero decay when the calibrated write gate is zero. A one-tick exact key overwrite requires gate × plasticity = 1, and a spurious write can still change retained content.

All online learners use a common sensory adapter fitted on separate nominal data. Protected routing also uses task-informed circular autocorrelations computed from the calibrated class axes. Runtime receives sensor frames and post-prediction feedback through separate calls. The online associative cache can learn from ordinary query feedback as well as from write labels. The learner receives feedback after prediction on all ticks. Online learning uses fixed-size state, zero replay and zero backpropagation through time. Live accuracy measures next-answer adaptation in the presence of this feedback.

Each Stage-0 fit uses 720 optimizer updates of 32 clips of 256 ticks. Each seed corpus has 2,688 nominal clips with training anchors at ages 2 through 240. Native exact-age evaluation uses held-out clips and shared targets across corruption conditions.

## Five-model capability scorecard

Cells use the mean ± sample SD over seeds 0–2. An em dash marks unavailable or out-of-scope evidence. P1/P2 give query accuracy %, anchor accuracy %, tracking RMSE and event AP %, averaged equally across ages. P3 gives Rule 1 / Rule 2 acquisition in pp and both-return strict passes. P4 gives held-out lesion passes and Holm-adjusted Gini / hub p-values. P5 gives step / protected step-and-learn p99 in µs.

| Architecture | P1 nominal | P2 strict OOD | P3 live | P4 causal audit | P5 native p99 |
| --- | --- | --- | --- | --- | --- |
| PredDelta_FreeTopo | 70.6 ± 0.7 / 75.0 ± 2.9 / 0.126 ± 0.002 / 50.7 ± 1.3 | 7.6 ± 0.2 / 8.2 ± 0.8 / 0.348 ± 0.002 / 14.6 ± 1.5 | -4.9 ± 5.6 / +2.6 ± 7.9 / 0/3 | 3/3 / 1.0000 / 1.0000 | 13.97 ± 0.42 / 15.57 ± 0.49 |
| C1_DevGrow_Vector | 10.2 ± 0.2 / 6.4 ± 2.1 / 0.128 ± 0.003 / 29.7 ± 1.3 | 6.9 ± 0.2 / 5.6 ± 2.6 / 0.381 ± 0.003 / 12.1 ± 1.1 | +1.9 ± 1.5 / -0.1 ± 0.8 / 0/3 | 0/3 / 0.5897 / 0.7440 | 14.83 ± 0.31 / 16.88 ± 0.37 |
| B1_StaticSparse | 10.4 ± 0.1 / 6.8 ± 0.0 / 0.161 ± 0.001 / 28.1 ± 1.1 | 6.8 ± 0.0 / 7.1 ± 1.3 / 0.384 ± 0.004 / 12.1 ± 0.8 | +1.5 ± 1.2 / -0.2 ± 0.4 / 0/3 | — / — | 16.40 ± 0.00 / 16.60 ± 0.44 |
| B2_BlindGated_MambaSSM | 7.0 ± 0.8 / 6.1 ± 1.2 / 0.121 ± 0.008 / 29.1 ± 1.8 | 6.4 ± 0.1 / 6.8 ± 1.9 / 0.451 ± 0.037 / 10.0 ± 2.3 | +1.6 ± 1.3 / -0.2 ± 0.7 / 0/3 | — / — | 25.63 ± 0.32 / 26.23 ± 0.49 |
| B3_CausalTransformer | 7.3 ± 0.6 / 6.6 ± 1.3 / 0.193 ± 0.001 / 26.4 ± 0.9 | 6.5 ± 0.1 / 5.9 ± 2.2 / 0.421 ± 0.007 / 11.3 ± 0.4 | +1.7 ± 1.6 / -0.3 ± 0.8 / 0/3 | — / — | 10.30 ± 0.17 / 11.67 ± 0.40 |

## P1 and P2 · Matched exact-age episodes

Frozen inference uses paired targets at each age. The anchors come from a reserved key queried at exactly 512 or 1,024 ticks. Tracking starts at tick 64. Training clips use nominal corruption. Strict OOD applies 35% sampled replacement, 5% sampled impulses and 120-tick freezes.

| Architecture | Sensors | Age | Query accuracy % | Exact anchor % | RMSE | Event AP % |
| --- | --- | --- | --- | --- | --- | --- |
| PredDelta_FreeTopo | nominal | 512 | 70.9 ± 1.3 | 75.3 ± 4.7 | 0.126 ± 0.004 | 51.9 ± 6.4 |
| PredDelta_FreeTopo | nominal | 1024 | 70.3 ± 0.3 | 74.7 ± 4.3 | 0.126 ± 0.002 | 49.5 ± 3.9 |
| PredDelta_FreeTopo | ood | 512 | 7.8 ± 0.2 | 8.7 ± 3.2 | 0.356 ± 0.008 | 14.3 ± 5.5 |
| PredDelta_FreeTopo | ood | 1024 | 7.4 ± 0.2 | 7.6 ± 3.3 | 0.339 ± 0.004 | 14.8 ± 2.7 |
| C1_DevGrow_Vector | nominal | 512 | 10.2 ± 0.1 | 5.6 ± 0.6 | 0.129 ± 0.004 | 30.8 ± 4.3 |
| C1_DevGrow_Vector | nominal | 1024 | 10.2 ± 0.2 | 7.3 ± 3.8 | 0.128 ± 0.003 | 28.6 ± 1.7 |
| C1_DevGrow_Vector | ood | 512 | 6.9 ± 0.2 | 6.6 ± 3.2 | 0.386 ± 0.005 | 10.7 ± 3.4 |
| C1_DevGrow_Vector | ood | 1024 | 6.9 ± 0.2 | 4.5 ± 2.6 | 0.376 ± 0.008 | 13.5 ± 1.3 |
| B1_StaticSparse | nominal | 512 | 10.4 ± 0.3 | 6.6 ± 2.6 | 0.160 ± 0.001 | 28.7 ± 4.3 |
| B1_StaticSparse | nominal | 1024 | 10.3 ± 0.0 | 6.9 ± 2.6 | 0.162 ± 0.001 | 27.6 ± 2.2 |
| B1_StaticSparse | ood | 512 | 6.8 ± 0.1 | 8.0 ± 2.2 | 0.390 ± 0.004 | 10.9 ± 3.4 |
| B1_StaticSparse | ood | 1024 | 6.8 ± 0.1 | 6.2 ± 1.0 | 0.378 ± 0.009 | 13.3 ± 1.8 |
| B2_BlindGated_MambaSSM | nominal | 512 | 7.0 ± 0.9 | 5.6 ± 3.2 | 0.119 ± 0.010 | 29.6 ± 5.0 |
| B2_BlindGated_MambaSSM | nominal | 1024 | 7.0 ± 0.8 | 6.6 ± 1.2 | 0.124 ± 0.005 | 28.6 ± 1.5 |
| B2_BlindGated_MambaSSM | ood | 512 | 6.3 ± 0.0 | 5.2 ± 3.8 | 0.460 ± 0.037 | 9.1 ± 4.0 |
| B2_BlindGated_MambaSSM | ood | 1024 | 6.5 ± 0.2 | 8.3 ± 0.0 | 0.442 ± 0.036 | 11.0 ± 2.3 |
| B3_CausalTransformer | nominal | 512 | 7.2 ± 0.7 | 5.6 ± 2.2 | 0.194 ± 0.003 | 27.4 ± 3.9 |
| B3_CausalTransformer | nominal | 1024 | 7.4 ± 0.7 | 7.6 ± 1.6 | 0.191 ± 0.001 | 25.5 ± 2.2 |
| B3_CausalTransformer | ood | 512 | 6.5 ± 0.1 | 5.2 ± 2.8 | 0.420 ± 0.005 | 10.9 ± 3.2 |
| B3_CausalTransformer | ood | 1024 | 6.5 ± 0.1 | 6.6 ± 1.6 | 0.423 ± 0.010 | 11.7 ± 2.4 |
| B3_LongWin_512 | nominal | 512 | 6.3 ± 0.1 | 5.9 ± 1.6 | 0.112 ± 0.006 | 30.9 ± 4.3 |
| B3_LongWin_512 | nominal | 1024 | 6.3 ± 0.5 | 6.6 ± 2.2 | 0.129 ± 0.004 | 28.9 ± 2.1 |
| B3_LongWin_512 | ood | 512 | 6.3 ± 0.1 | 5.2 ± 4.2 | 0.403 ± 0.008 | 12.4 ± 3.9 |
| B3_LongWin_512 | ood | 1024 | 6.4 ± 0.2 | 8.0 ± 1.2 | 0.379 ± 0.019 | 15.4 ± 2.0 |

A 512-position causal window includes the query tick and reaches 511 ticks into the past. Both required anchors lie outside that direct lookback. The optional exact age-511 probe compares both Transformer checkpoints at the boundary.

| Transformer | Sensors | Exact age-511 accuracy % | Tracking RMSE |
| --- | --- | --- | --- |
| B3_CausalTransformer | nominal | 5.6 ± 4.7 | 0.190 ± 0.002 |
| B3_CausalTransformer | ood | 4.5 ± 1.2 | 0.433 ± 0.008 |
| B3_LongWin_512 | nominal | 5.9 ± 3.2 | 0.113 ± 0.002 |
| B3_LongWin_512 | ood | 6.2 ± 2.1 | 0.410 ± 0.006 |

| Exact age | Axis 1 frame/causal RMSE | Axis 2 frame/causal RMSE | Single-frame anchor accuracy |
| --- | --- | --- | --- |
| 512 | 3.84× | 4.05× | 6.64% |
| 1024 | 3.87× | 4.43× | 6.84% |

The raw nominal sensor audit retains the generator and split details. [raw_sensor_tracking_audit.json](raw_sensor_tracking_audit.json)

## P3 · Continual native feedback and recovery

One uninterrupted 16,384-tick stream covers nominal, OOD, Rule 1, Rule 2 and both returns. Novel acquisition compares the first 10% with the final 20%. Each return compares its final 20% with the corresponding preceding block. A joint pass requires non-decreasing accuracy and non-increasing tracking RMSE on both paired returns. Candidate learn mode uses protected recruitment. Baselines use the fixed-capacity version of the same feedback learner.

| Architecture | Mode | Comparison | Memory Δ pp | Tracking Δ RMSE | Joint passes |
| --- | --- | --- | --- | --- | --- |
| PredDelta_FreeTopo | step | acquisition rule1 | +2.1 ± 5.8 | -0.021 ± 0.037 | 1/3 |
| PredDelta_FreeTopo | step | acquisition rule2 | -1.2 ± 6.1 | -0.078 ± 0.100 | 1/3 |
| PredDelta_FreeTopo | step | retention nominal | +4.1 ± 6.3 | +0.010 ± 0.015 | 1/3 |
| PredDelta_FreeTopo | step | retention rule1 | +3.3 ± 6.6 | +0.010 ± 0.052 | 1/3 |
| PredDelta_FreeTopo | fixed | acquisition rule1 | +2.4 ± 4.6 | -0.000 ± 0.010 | 1/3 |
| PredDelta_FreeTopo | fixed | acquisition rule2 | +2.1 ± 4.1 | -0.029 ± 0.020 | 1/3 |
| PredDelta_FreeTopo | fixed | retention nominal | +6.0 ± 3.7 | -0.000 ± 0.005 | 1/3 |
| PredDelta_FreeTopo | fixed | retention rule1 | +5.0 ± 2.2 | -0.008 ± 0.016 | 1/3 |
| PredDelta_FreeTopo | learn | acquisition rule1 | -4.9 ± 5.6 | -0.007 ± 0.013 | 0/3 |
| PredDelta_FreeTopo | learn | acquisition rule2 | +2.6 ± 7.9 | +0.023 ± 0.015 | 0/3 |
| PredDelta_FreeTopo | learn | retention nominal | -49.8 ± 11.3 | +0.365 ± 0.118 | 0/3 |
| PredDelta_FreeTopo | learn | retention rule1 | -75.7 ± 5.7 | +0.309 ± 0.031 | 0/3 |
| C1_DevGrow_Vector | step | acquisition rule1 | -1.1 ± 2.0 | +0.005 ± 0.056 | 0/3 |
| C1_DevGrow_Vector | step | acquisition rule2 | +0.7 ± 1.9 | -0.081 ± 0.109 | 0/3 |
| C1_DevGrow_Vector | step | retention nominal | -1.8 ± 3.2 | -0.023 ± 0.036 | 0/3 |
| C1_DevGrow_Vector | step | retention rule1 | +2.8 ± 2.1 | -0.024 ± 0.073 | 0/3 |
| C1_DevGrow_Vector | fixed | acquisition rule1 | +1.8 ± 1.4 | -0.016 ± 0.031 | 0/3 |
| C1_DevGrow_Vector | fixed | acquisition rule2 | -0.2 ± 0.7 | -0.015 ± 0.021 | 0/3 |
| C1_DevGrow_Vector | fixed | retention nominal | -0.5 ± 0.4 | +0.009 ± 0.004 | 0/3 |
| C1_DevGrow_Vector | fixed | retention rule1 | +0.1 ± 0.4 | -0.003 ± 0.004 | 0/3 |
| C1_DevGrow_Vector | learn | acquisition rule1 | +1.9 ± 1.5 | +0.026 ± 0.027 | 0/3 |
| C1_DevGrow_Vector | learn | acquisition rule2 | -0.1 ± 0.8 | +0.001 ± 0.045 | 0/3 |
| C1_DevGrow_Vector | learn | retention nominal | -94.3 ± 3.3 | +0.285 ± 0.022 | 0/3 |
| C1_DevGrow_Vector | learn | retention rule1 | -89.1 ± 7.8 | +0.241 ± 0.112 | 0/3 |
| B1_StaticSparse | step | acquisition rule1 | +0.2 ± 3.0 | +0.017 ± 0.057 | 0/3 |
| B1_StaticSparse | step | acquisition rule2 | +2.4 ± 2.2 | -0.068 ± 0.077 | 0/3 |
| B1_StaticSparse | step | retention nominal | -2.4 ± 1.7 | -0.059 ± 0.065 | 0/3 |
| B1_StaticSparse | step | retention rule1 | +1.4 ± 4.8 | +0.003 ± 0.087 | 0/3 |
| B1_StaticSparse | fixed | acquisition rule1 | +1.5 ± 1.2 | -0.023 ± 0.027 | 0/3 |
| B1_StaticSparse | fixed | acquisition rule2 | -0.2 ± 0.4 | -0.014 ± 0.033 | 0/3 |
| B1_StaticSparse | fixed | retention nominal | -0.5 ± 0.4 | +0.013 ± 0.002 | 0/3 |
| B1_StaticSparse | fixed | retention rule1 | -0.2 ± 0.4 | +0.008 ± 0.006 | 0/3 |
| B1_StaticSparse | learn | acquisition rule1 | +1.5 ± 1.2 | -0.023 ± 0.027 | 0/3 |
| B1_StaticSparse | learn | acquisition rule2 | -0.2 ± 0.4 | -0.014 ± 0.033 | 0/3 |
| B1_StaticSparse | learn | retention nominal | -0.5 ± 0.4 | +0.013 ± 0.002 | 0/3 |
| B1_StaticSparse | learn | retention rule1 | -0.2 ± 0.4 | +0.008 ± 0.006 | 0/3 |
| B2_BlindGated_MambaSSM | step | acquisition rule1 | -2.6 ± 2.5 | -0.007 ± 0.092 | 0/3 |
| B2_BlindGated_MambaSSM | step | acquisition rule2 | +1.6 ± 2.6 | -0.061 ± 0.097 | 0/3 |
| B2_BlindGated_MambaSSM | step | retention nominal | +1.9 ± 5.4 | -0.044 ± 0.059 | 0/3 |
| B2_BlindGated_MambaSSM | step | retention rule1 | +2.6 ± 1.6 | +0.010 ± 0.121 | 0/3 |
| B2_BlindGated_MambaSSM | fixed | acquisition rule1 | +1.6 ± 1.3 | -0.011 ± 0.016 | 0/3 |
| B2_BlindGated_MambaSSM | fixed | acquisition rule2 | -0.2 ± 0.7 | -0.026 ± 0.027 | 0/3 |
| B2_BlindGated_MambaSSM | fixed | retention nominal | -0.5 ± 0.4 | -0.000 ± 0.010 | 0/3 |
| B2_BlindGated_MambaSSM | fixed | retention rule1 | +0.2 ± 0.1 | -0.010 ± 0.008 | 0/3 |
| B2_BlindGated_MambaSSM | learn | acquisition rule1 | +1.6 ± 1.3 | -0.011 ± 0.016 | 0/3 |
| B2_BlindGated_MambaSSM | learn | acquisition rule2 | -0.2 ± 0.7 | -0.026 ± 0.027 | 0/3 |
| B2_BlindGated_MambaSSM | learn | retention nominal | -0.5 ± 0.4 | -0.000 ± 0.010 | 0/3 |
| B2_BlindGated_MambaSSM | learn | retention rule1 | +0.2 ± 0.1 | -0.010 ± 0.008 | 0/3 |
| B3_CausalTransformer | step | acquisition rule1 | +0.5 ± 1.6 | +0.006 ± 0.068 | 0/3 |
| B3_CausalTransformer | step | acquisition rule2 | -1.1 ± 1.5 | -0.063 ± 0.091 | 0/3 |
| B3_CausalTransformer | step | retention nominal | -3.2 ± 2.9 | +0.006 ± 0.031 | 0/3 |
| B3_CausalTransformer | step | retention rule1 | -1.9 ± 3.9 | +0.001 ± 0.095 | 0/3 |
| B3_CausalTransformer | fixed | acquisition rule1 | +1.7 ± 1.6 | -0.038 ± 0.054 | 0/3 |
| B3_CausalTransformer | fixed | acquisition rule2 | -0.3 ± 0.8 | -0.009 ± 0.049 | 0/3 |
| B3_CausalTransformer | fixed | retention nominal | -0.9 ± 0.4 | -0.013 ± 0.020 | 0/3 |
| B3_CausalTransformer | fixed | retention rule1 | -0.1 ± 0.6 | +0.018 ± 0.026 | 0/3 |
| B3_CausalTransformer | learn | acquisition rule1 | +1.7 ± 1.6 | -0.038 ± 0.054 | 0/3 |
| B3_CausalTransformer | learn | acquisition rule2 | -0.3 ± 0.8 | -0.009 ± 0.049 | 0/3 |
| B3_CausalTransformer | learn | retention nominal | -0.9 ± 0.4 | -0.013 ± 0.020 | 0/3 |
| B3_CausalTransformer | learn | retention rule1 | -0.1 ± 0.6 | +0.018 ± 0.026 | 0/3 |

Live windows without positive events have undefined average precision. Raw window and delta records represent this as null.

| Architecture | Live block | First 10% memory % | Final 20% memory % | Final 20% tracking RMSE |
| --- | --- | --- | --- | --- |
| PredDelta_FreeTopo | nominal | 92.9 ± 1.5 | 88.6 ± 4.7 | 0.064 ± 0.011 |
| PredDelta_FreeTopo | ood | 21.1 ± 4.6 | 20.2 ± 3.2 | 0.129 ± 0.023 |
| PredDelta_FreeTopo | rule1 | 86.5 ± 2.6 | 81.5 ± 4.4 | 0.073 ± 0.008 |
| PredDelta_FreeTopo | rule2 | 77.3 ± 5.6 | 79.8 ± 3.1 | 0.090 ± 0.013 |
| PredDelta_FreeTopo | return_nominal | 84.9 ± 5.4 | 38.8 ± 12.5 | 0.430 ± 0.110 |
| PredDelta_FreeTopo | return_rule1 | 15.3 ± 7.3 | 5.8 ± 3.9 | 0.382 ± 0.032 |
| C1_DevGrow_Vector | nominal | 98.2 ± 0.4 | 98.9 ± 0.2 | 0.054 ± 0.005 |
| C1_DevGrow_Vector | ood | 27.4 ± 1.1 | 26.4 ± 5.5 | 0.204 ± 0.019 |
| C1_DevGrow_Vector | rule1 | 96.5 ± 1.2 | 98.4 ± 0.5 | 0.122 ± 0.009 |
| C1_DevGrow_Vector | rule2 | 98.2 ± 0.3 | 98.1 ± 0.5 | 0.106 ± 0.023 |
| C1_DevGrow_Vector | return_nominal | 99.0 ± 0.7 | 4.6 ± 3.3 | 0.339 ± 0.028 |
| C1_DevGrow_Vector | return_rule1 | 7.7 ± 4.8 | 9.3 ± 8.2 | 0.364 ± 0.120 |
| B1_StaticSparse | nominal | 98.2 ± 0.4 | 98.9 ± 0.2 | 0.065 ± 0.009 |
| B1_StaticSparse | ood | 26.1 ± 2.6 | 26.0 ± 5.1 | 0.157 ± 0.025 |
| B1_StaticSparse | rule1 | 96.8 ± 0.9 | 98.3 ± 0.3 | 0.089 ± 0.009 |
| B1_StaticSparse | rule2 | 98.3 ± 0.2 | 98.1 ± 0.3 | 0.084 ± 0.023 |
| B1_StaticSparse | return_nominal | 98.9 ± 0.4 | 98.4 ± 0.3 | 0.078 ± 0.007 |
| B1_StaticSparse | return_rule1 | 98.5 ± 1.3 | 98.1 ± 0.7 | 0.097 ± 0.012 |
| B2_BlindGated_MambaSSM | nominal | 98.2 ± 0.4 | 98.9 ± 0.2 | 0.052 ± 0.008 |
| B2_BlindGated_MambaSSM | ood | 26.5 ± 3.5 | 26.1 ± 4.5 | 0.193 ± 0.044 |
| B2_BlindGated_MambaSSM | rule1 | 96.6 ± 1.0 | 98.2 ± 0.4 | 0.067 ± 0.009 |
| B2_BlindGated_MambaSSM | rule2 | 98.2 ± 0.3 | 98.0 ± 0.5 | 0.063 ± 0.010 |
| B2_BlindGated_MambaSSM | return_nominal | 98.5 ± 0.7 | 98.4 ± 0.3 | 0.051 ± 0.003 |
| B2_BlindGated_MambaSSM | return_rule1 | 98.5 ± 1.3 | 98.4 ± 0.3 | 0.056 ± 0.003 |
| B3_CausalTransformer | nominal | 98.2 ± 0.4 | 99.0 ± 0.3 | 0.096 ± 0.011 |
| B3_CausalTransformer | ood | 26.5 ± 2.7 | 26.1 ± 4.4 | 0.269 ± 0.026 |
| B3_CausalTransformer | rule1 | 96.5 ± 1.2 | 98.1 ± 0.4 | 0.103 ± 0.014 |
| B3_CausalTransformer | rule2 | 98.3 ± 0.4 | 98.0 ± 0.4 | 0.096 ± 0.033 |
| B3_CausalTransformer | return_nominal | 98.5 ± 0.7 | 98.2 ± 0.2 | 0.083 ± 0.018 |
| B3_CausalTransformer | return_rule1 | 98.5 ± 1.3 | 98.0 ± 0.8 | 0.121 ± 0.012 |

### PredDelta return endpoints and group assignments

The paired controls use the same stream and checkpoint. Frozen learner checks cover readout, diagonal precision and associative binding. Separate recurrent states can evolve from sensor input when a group is active.

| PredDelta mode | Return nominal memory % | Return nominal RMSE | Return Rule 1 memory % | Return Rule 1 RMSE |
| --- | --- | --- | --- | --- |
| step | 67.6 ± 7.1 | 0.114 ± 0.009 | 9.6 ± 6.5 | 0.142 ± 0.045 |
| fixed | 94.6 ± 2.8 | 0.064 ± 0.015 | 93.8 ± 2.1 | 0.072 ± 0.019 |
| learn | 38.8 ± 12.5 | 0.430 ± 0.110 | 5.8 ± 3.9 | 0.382 ± 0.032 |
| shared_learner | 94.5 ± 2.7 | 0.068 ± 0.014 | 92.9 ± 3.5 | 0.073 ± 0.018 |
| shared_capacity | 37.2 ± 13.7 | 0.429 ± 0.110 | 8.5 ± 8.4 | 0.252 ± 0.043 |
| no_growth | 94.6 ± 2.8 | 0.064 ± 0.015 | 93.8 ± 2.1 | 0.072 ± 0.019 |
| no_second_growth | 38.2 ± 13.4 | 0.428 ± 0.111 | 80.3 ± 7.8 | 0.087 ± 0.017 |
| no_binding | 68.0 ± 6.6 | 0.430 ± 0.110 | 4.0 ± 3.3 | 0.382 ± 0.032 |
| no_readout | 47.5 ± 12.4 | 0.115 ± 0.007 | 6.3 ± 4.1 | 0.271 ± 0.013 |
| one_way | 88.6 ± 1.3 | 0.078 ± 0.011 | 73.6 ± 8.4 | 0.087 ± 0.011 |

| Protected PredDelta block | Group 0 share % | Group 1 share % | Group 2 share % |
| --- | --- | --- | --- |
| nominal | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| ood | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| rule1 | 28.9 ± 16.7 | 71.1 ± 16.7 | 0.0 ± 0.0 |
| rule2 | 3.9 ± 6.7 | 18.4 ± 10.7 | 77.7 ± 9.4 |
| return_nominal | 49.9 ± 16.3 | 0.0 ± 0.0 | 50.1 ± 16.3 |
| return_rule1 | 32.6 ± 6.8 | 67.4 ± 6.8 | 0.0 ± 0.0 |

| Candidate | Seed | Final 20% nominal return to group 0 % | Final 20% Rule 1 return to group 1 % |
| --- | --- | --- | --- |
| PredDelta_FreeTopo | 0 | 100.0 | 100.0 |
| PredDelta_FreeTopo | 1 | 100.0 | 100.0 |
| PredDelta_FreeTopo | 2 | 100.0 | 100.0 |
| C1_DevGrow_Vector | 0 | 100.0 | 100.0 |
| C1_DevGrow_Vector | 1 | 100.0 | 100.0 |
| C1_DevGrow_Vector | 2 | 100.0 | 100.0 |

| Candidate | Bit-identical frozen learners | Recruitments by seed | Bit-identical birth checks |
| --- | --- | --- | --- |
| PredDelta_FreeTopo | 6/6 | 2 / 2 / 2 | 6/6 |
| C1_DevGrow_Vector | 6/6 | 2 / 2 / 2 | 6/6 |

Disabling the episodic binding path changed final nominal-return memory by +29.1 ± 5.9 pp. Binding changes live outputs even when the sensory group detector is held fixed. An improvement under this intervention is consistent with stale associative entries on return. The occupancy trace separately shows how often the intended group was selected.

Rule 1 reached the +30 pp lower acquisition target in 0/3 seeds. Compare first and final windows above to account for the learner's starting level.

Rule 2 reached the +30 pp lower acquisition target in 0/3 seeds. Compare first and final windows above to account for the learner's starting level.

## P4 · Conditional growth and held-out specialization

Calibration ranks individual columns by standardized memory cross-entropy harm minus tracking MSE harm. The highest and lowest three form disjoint lesions. The lesion groups are ranked on 10 calibration episodes. The 36 independent held-out episodes require positive intended-task damage and both paired 95% lower bootstrap limits above zero. Silencing removes a column's readout contributions while preserving routing and recurrent updates. This tests the trained frozen pool. The bootstrap and conditional parent-assignment reference each use 4,096 draws. Holm correction covers Gini and hub across the candidates. Parent tags describe recruitment ancestry. The design installs no functional synapses, so the null concerns parent assignments.

| Candidate | Held-out memory CE contrast | Held-out tracking MSE contrast | Double dissociation | Identifiable growth seeds |
| --- | --- | --- | --- | --- |
| PredDelta_FreeTopo | +0.29425 ± 0.05574 | +0.02245 ± 0.01075 | 3/3 | 3/3 |
| C1_DevGrow_Vector | +0.00150 ± 0.00376 | -0.00327 ± 0.04503 | 0/3 | 3/3 |

| Candidate | Observed out-degree Gini | Observed peak out-degree | Holm Gini p | Holm hub p |
| --- | --- | --- | --- | --- |
| PredDelta_FreeTopo | 0.7153 | 1.67 | 1.0000 | 1.0000 |
| C1_DevGrow_Vector | 0.7569 | 2.00 | 0.5897 | 0.7440 |

The conditional design and pooled test statistics are available. [growth_holm.json](growth_holm.json)

| PredDelta minus baseline | Nominal anchor age 512 pp | Nominal anchor age 1024 pp | OOD RMSE age 512 | OOD RMSE age 1024 | Rule 1 / Rule 2 live acquisition pp |
| --- | --- | --- | --- | --- | --- |
| B1_StaticSparse | +68.8 ± 7.3 | +67.7 ± 5.8 | -0.034 ± 0.005 | -0.039 ± 0.009 | -6.4 ± 6.7 / +2.8 ± 8.3 |
| B2_BlindGated_MambaSSM | +69.8 ± 7.3 | +68.1 ± 3.2 | -0.104 ± 0.039 | -0.103 ± 0.035 | -6.5 ± 6.9 / +2.7 ± 8.5 |
| B3_CausalTransformer | +69.8 ± 6.8 | +67.0 ± 5.9 | -0.064 ± 0.004 | -0.084 ± 0.012 | -6.6 ± 7.2 / +2.9 ± 8.6 |

Matched-seed PredDelta minus Static Sparse, Mamba and Transformer deltas are in [paired_differences.json](paired_differences.json).

## P5 · Runtime and reproducibility

Native timing reports p50, p95, p99 and the observed maximum. Each measured model and API uses 131,072 ticks per seed on a pinned CPU. These offline results include host scheduling and clock overhead. RK3588 acceptance, control deadline, sustained power and thermal budgets, and worst-case bounds remain pending.

The five matched frozen inference kernels span 10,103 to 10,410 MACs/tick with all columns eligible, a 3.04% spread relative to the minimum. Protected learning restricts routing to 16 eligible columns in group 0 and four in each recruited group, with three winners in all groups. The approximate four-eligible-column core counts are 9,712 for PredDelta and 9,727 for C1. Prototype matching, sensory decoding and diagonal RLS add work in live mode. The 5% match applies to the frozen core ledger. Timed learning includes the complete runtime API.

| Architecture | Columns available | Kernel MACs/tick |
| --- | --- | --- |
| PredDelta_FreeTopo | 16 / 20 / 24 | 10,120 / 10,256 / 10,392 |
| C1_DevGrow_Vector | 16 / 20 / 24 | 10,135 / 10,271 / 10,407 |
| B1_StaticSparse | 16 | 10,103 |
| B2_BlindGated_MambaSSM | 16 | 10,410 |
| B3_CausalTransformer | 16 | 10,398 |
| B3_LongWin_512 | 16 | 38,238 |

| Architecture | API | p50 µs | p95 µs | p99 µs | max µs | Largest observed max µs |
| --- | --- | --- | --- | --- | --- | --- |
| PredDelta_FreeTopo | bench-step | 6.83 ± 0.12 | 9.13 ± 0.93 | 13.97 ± 0.42 | 660.47 ± 259.24 | 950.40 |
| PredDelta_FreeTopo | bench-learn | 7.40 ± 0.26 | 9.60 ± 0.44 | 15.57 ± 0.49 | 725.33 ± 119.49 | 820.70 |
| C1_DevGrow_Vector | bench-step | 7.53 ± 0.42 | 9.40 ± 0.44 | 14.83 ± 0.31 | 545.30 ± 133.20 | 696.40 |
| C1_DevGrow_Vector | bench-learn | 7.83 ± 0.12 | 10.50 ± 0.50 | 16.88 ± 0.37 | 587.67 ± 53.84 | 643.90 |
| B1_StaticSparse | bench-step | 7.50 ± 0.17 | 9.83 ± 0.32 | 16.40 ± 0.00 | 505.07 ± 19.70 | 524.80 |
| B1_StaticSparse | bench-learn | 7.90 ± 0.10 | 10.43 ± 0.81 | 16.60 ± 0.44 | 702.27 ± 176.27 | 891.00 |
| B2_BlindGated_MambaSSM | bench-step | 9.87 ± 0.15 | 13.13 ± 0.45 | 25.63 ± 0.32 | 1406.43 ± 1520.37 | 3162.00 |
| B2_BlindGated_MambaSSM | bench-learn | 10.30 ± 0.26 | 13.63 ± 0.31 | 26.23 ± 0.49 | 546.30 ± 23.13 | 572.70 |
| B3_CausalTransformer | bench-step | 6.10 ± 1.06 | 8.27 ± 0.12 | 10.30 ± 0.17 | 532.07 ± 67.44 | 609.70 |
| B3_CausalTransformer | bench-learn | 6.93 ± 0.25 | 8.93 ± 0.06 | 11.67 ± 0.40 | 495.17 ± 75.00 | 540.50 |
| B3_LongWin_512 | bench-step | 20.47 ± 2.45 | 27.97 ± 0.98 | 45.43 ± 3.61 | 1227.17 ± 754.31 | 2096.50 |
| B3_LongWin_512 | bench-learn | 19.67 ± 0.06 | 28.50 ± 0.61 | 44.37 ± 0.84 | 1765.90 ± 1388.81 | 3365.90 |

Pure step timing starts with 16 available columns. Protected learning starts with 16 and can recruit to 20 and 24. Raw timing records include the observed column counts and conditional p99 within each count.

| Protected candidate learning | Columns | Conditional p99 µs |
| --- | --- | --- |
| PredDelta_FreeTopo | 16 | 17.80 ± 2.93 |
| PredDelta_FreeTopo | 20 | 16.77 ± 2.19 |
| PredDelta_FreeTopo | 24 | 15.53 ± 0.50 |
| C1_DevGrow_Vector | 16 | 18.07 ± 3.52 |
| C1_DevGrow_Vector | 20 | 17.87 ± 4.37 |
| C1_DevGrow_Vector | 24 | 16.90 ± 0.10 |

| Protected candidate learning | Active group | Eligible columns | Conditional p99 µs |
| --- | --- | --- | --- |
| PredDelta_FreeTopo | 0 | 16 | 15.70 ± 0.36 |
| PredDelta_FreeTopo | 1 | 4 | 14.90 ± 0.66 |
| PredDelta_FreeTopo | 2 | 4 | 16.27 ± 0.50 |
| C1_DevGrow_Vector | 0 | 16 | 17.67 ± 0.68 |
| C1_DevGrow_Vector | 1 | 4 | 16.07 ± 0.84 |
| C1_DevGrow_Vector | 2 | 4 | 17.21 ± 0.53 |

| Long minus short Transformer | Matched p99 Δ µs |
| --- | --- |
| bench-step | +35.13 ± 3.44 |
| bench-learn | +32.70 ± 0.90 |

Timing ran on pinned CPU 2 with g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0 in Linux-6.18.58.1-microsoft-standard-WSL2-aarch64-with-glibc2.43. Compiler flags, host topology, affinity and binary digest are available. [environment.json](environment.json)

| Independent trained FP32 comparison | API | Seeds | Ticks | Core max error | Learner max error | Strict 1e-5 |
| --- | --- | --- | --- | --- | --- | --- |
| PredDelta_FreeTopo | step | 3 | 4950 | 0 | — | Pass |
| PredDelta_FreeTopo | learn | 3 | 49152 | 0 | 0 | Pass |
| C1_DevGrow_Vector | step | 3 | 4950 | 0 | — | Pass |
| C1_DevGrow_Vector | learn | 3 | 49152 | 0 | 0 | Pass |
| B1_StaticSparse | step | 3 | 4950 | 0 | — | Pass |
| B1_StaticSparse | learn | 3 | 4950 | 0 | 0 | Pass |
| B2_BlindGated_MambaSSM | step | 3 | 4950 | 0 | — | Pass |
| B2_BlindGated_MambaSSM | learn | 3 | 4950 | 0 | 0 | Pass |
| B3_CausalTransformer | step | 3 | 4950 | 0 | — | Pass |
| B3_CausalTransformer | learn | 3 | 4950 | 0 | 0 | Pass |
| B3_LongWin_512 | step | 3 | 4950 | 0 | — | Pass |
| B3_LongWin_512 | learn | 3 | 4950 | 0 | 0 | Pass |

The isolated PredDelta fixture retained bitwise fast-weight state at ages 512, 1024, 4096 with a zero write gate. A full-strength overwrite switched recall from class 0 to class 1 in one tick.

Native FP32 verification evidence. [random_parity_seed0.json](random_parity_seed0.json) [trained_parity_seed0.json](trained_parity_seed0.json) [trained_parity_seed1.json](trained_parity_seed1.json) [trained_parity_seed2.json](trained_parity_seed2.json)

### AGENTS.md compliance

This deliverable covers offline research. Training used the RTX Spark N1X CUDA environment under WSL2. Inference and feedback learning ran in the desktop ARM64 C++20 executable. All changes are scoped to the research workspace and its artifacts. RK3588 control deadlines, end-to-end and tail latency budgets, sustained power and temperature, and worst-case response remain pending target-board validation.

Per-seed directories carry the exported .ftbin, checkpoint metadata and any completed probe traces. [evidence_manifest.json](evidence_manifest.json) records source and artifact hashes. The long-window reference is evaluated on P1/P2 with separate timing. It sits outside the matched five-model MAC comparison.

Run from the research directory with the ARM64 CUDA environment and a pinned, otherwise idle CPU for the timing phase.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B arch_select_v2_tracking_check.py
python -B arch_select_v2_verify.py --random --seeds 0
python -B arch_select_v2_train.py --seeds 0 --kinds 3 5
python -B arch_select_v2_eval.py smoke
python -B arch_select_v2_train.py
python -B arch_select_v2_eval.py full
python -B arch_select_v2_verify.py
python -B arch_select_v2_eval.py timing
python -B arch_select_v2_report.py
```

## v1 → v2

PredDelta is compared against v1 C3, its fast-weight predecessor. Revised physics, training horizons and live learner change between versions. Differences therefore reflect the combined benchmark and architecture changes.

| v2 architecture | Probe | Metric | v1 | v2 | v2 − v1 |
| --- | --- | --- | --- | --- | --- |
| PredDelta_FreeTopo | nominal 512 | anchor | 6.6 ± 4.2 | 75.3 ± 4.7 | +68.8 ± 8.9 |
| PredDelta_FreeTopo | nominal 512 | rmse | 0.227 ± 0.006 | 0.126 ± 0.004 | -0.101 ± 0.007 |
| PredDelta_FreeTopo | nominal 1024 | anchor | 7.6 ± 2.6 | 74.7 ± 4.3 | +67.0 ± 3.3 |
| PredDelta_FreeTopo | nominal 1024 | rmse | 0.233 ± 0.006 | 0.126 ± 0.002 | -0.107 ± 0.008 |
| PredDelta_FreeTopo | ood 512 | anchor | 10.8 ± 2.6 | 8.7 ± 3.2 | -2.1 ± 3.1 |
| PredDelta_FreeTopo | ood 512 | rmse | 0.464 ± 0.005 | 0.356 ± 0.008 | -0.108 ± 0.011 |
| PredDelta_FreeTopo | ood 1024 | anchor | 5.9 ± 1.2 | 7.6 ± 3.3 | +1.7 ± 3.9 |
| PredDelta_FreeTopo | ood 1024 | rmse | 0.489 ± 0.003 | 0.339 ± 0.004 | -0.149 ± 0.005 |
| PredDelta_FreeTopo | acquisition rule1 | memory | 1.9 ± 2.3 | -4.9 ± 5.6 | -6.8 ± 7.8 |
| PredDelta_FreeTopo | acquisition rule1 | rmse | -0.009 ± 0.071 | -0.007 ± 0.013 | +0.002 ± 0.064 |
| PredDelta_FreeTopo | acquisition rule2 | memory | 2.2 ± 1.0 | 2.6 ± 7.9 | +0.4 ± 8.9 |
| PredDelta_FreeTopo | acquisition rule2 | rmse | 0.043 ± 0.128 | 0.023 ± 0.015 | -0.019 ± 0.143 |
| PredDelta_FreeTopo | retention nominal | memory | 2.2 ± 5.6 | -49.8 ± 11.3 | -52.0 ± 8.6 |
| PredDelta_FreeTopo | retention nominal | rmse | 0.032 ± 0.035 | 0.365 ± 0.118 | +0.333 ± 0.130 |
| PredDelta_FreeTopo | retention rule1 | memory | 0.5 ± 1.3 | -75.7 ± 5.7 | -76.2 ± 6.6 |
| PredDelta_FreeTopo | retention rule1 | rmse | 0.007 ± 0.058 | 0.309 ± 0.031 | +0.302 ± 0.090 |
| PredDelta_FreeTopo | joint retention | passes | 0/3 | 0/3 | — |
| PredDelta_FreeTopo | held-out lesion | passes | 1/3 | 3/3 | — |
| PredDelta_FreeTopo | bench-step | p99 | 13.267 ± 0.252 | 13.967 ± 0.416 | +0.700 ± 0.265 |
| PredDelta_FreeTopo | bench-learn | p99 | 14.267 ± 0.115 | 15.567 ± 0.493 | +1.300 ± 0.458 |
| C1_DevGrow_Vector | nominal 512 | anchor | 4.9 ± 1.2 | 5.6 ± 0.6 | +0.7 ± 0.6 |
| C1_DevGrow_Vector | nominal 512 | rmse | 0.205 ± 0.007 | 0.129 ± 0.004 | -0.076 ± 0.009 |
| C1_DevGrow_Vector | nominal 1024 | anchor | 7.3 ± 3.1 | 7.3 ± 3.8 | -0.0 ± 4.2 |
| C1_DevGrow_Vector | nominal 1024 | rmse | 0.202 ± 0.004 | 0.128 ± 0.003 | -0.074 ± 0.007 |
| C1_DevGrow_Vector | ood 512 | anchor | 6.6 ± 2.2 | 6.6 ± 3.2 | +0.0 ± 4.5 |
| C1_DevGrow_Vector | ood 512 | rmse | 0.390 ± 0.003 | 0.386 ± 0.005 | -0.003 ± 0.005 |
| C1_DevGrow_Vector | ood 1024 | anchor | 5.9 ± 1.2 | 4.5 ± 2.6 | -1.4 ± 1.6 |
| C1_DevGrow_Vector | ood 1024 | rmse | 0.405 ± 0.005 | 0.376 ± 0.008 | -0.029 ± 0.013 |
| C1_DevGrow_Vector | acquisition rule1 | memory | 4.8 ± 2.9 | 1.9 ± 1.5 | -2.9 ± 3.7 |
| C1_DevGrow_Vector | acquisition rule1 | rmse | -0.032 ± 0.064 | 0.026 ± 0.027 | +0.059 ± 0.085 |
| C1_DevGrow_Vector | acquisition rule2 | memory | 2.1 ± 3.8 | -0.1 ± 0.8 | -2.2 ± 4.2 |
| C1_DevGrow_Vector | acquisition rule2 | rmse | 0.054 ± 0.039 | 0.001 ± 0.045 | -0.052 ± 0.068 |
| C1_DevGrow_Vector | retention nominal | memory | 1.5 ± 1.9 | -94.3 ± 3.3 | -95.9 ± 3.3 |
| C1_DevGrow_Vector | retention nominal | rmse | -0.008 ± 0.021 | 0.285 ± 0.022 | +0.293 ± 0.040 |
| C1_DevGrow_Vector | retention rule1 | memory | 0.9 ± 3.5 | -89.1 ± 7.8 | -90.0 ± 10.7 |
| C1_DevGrow_Vector | retention rule1 | rmse | 0.005 ± 0.016 | 0.241 ± 0.112 | +0.236 ± 0.115 |
| C1_DevGrow_Vector | joint retention | passes | 0/3 | 0/3 | — |
| C1_DevGrow_Vector | held-out lesion | passes | 2/3 | 0/3 | — |
| C1_DevGrow_Vector | bench-step | p99 | 13.800 ± 0.200 | 14.833 ± 0.306 | +1.033 ± 0.231 |
| C1_DevGrow_Vector | bench-learn | p99 | 14.533 ± 0.153 | 16.876 ± 0.365 | +2.343 ± 0.220 |
| B1_StaticSparse | nominal 512 | anchor | 6.2 ± 1.8 | 6.6 ± 2.6 | +0.3 ± 4.3 |
| B1_StaticSparse | nominal 512 | rmse | 0.239 ± 0.005 | 0.160 ± 0.001 | -0.078 ± 0.005 |
| B1_StaticSparse | nominal 1024 | anchor | 4.2 ± 2.8 | 6.9 ± 2.6 | +2.8 ± 0.6 |
| B1_StaticSparse | nominal 1024 | rmse | 0.249 ± 0.004 | 0.162 ± 0.001 | -0.087 ± 0.003 |
| B1_StaticSparse | ood 512 | anchor | 8.7 ± 4.2 | 8.0 ± 2.2 | -0.7 ± 4.9 |
| B1_StaticSparse | ood 512 | rmse | 0.398 ± 0.016 | 0.390 ± 0.004 | -0.008 ± 0.019 |
| B1_StaticSparse | ood 1024 | anchor | 5.9 ± 2.6 | 6.2 ± 1.0 | +0.3 ± 3.7 |
| B1_StaticSparse | ood 1024 | rmse | 0.409 ± 0.007 | 0.378 ± 0.009 | -0.032 ± 0.003 |
| B1_StaticSparse | acquisition rule1 | memory | 0.7 ± 1.4 | 1.5 ± 1.2 | +0.8 ± 0.6 |
| B1_StaticSparse | acquisition rule1 | rmse | -0.019 ± 0.044 | -0.023 ± 0.027 | -0.004 ± 0.035 |
| B1_StaticSparse | acquisition rule2 | memory | 3.4 ± 1.7 | -0.2 ± 0.4 | -3.6 ± 2.1 |
| B1_StaticSparse | acquisition rule2 | rmse | 0.054 ± 0.062 | -0.014 ± 0.033 | -0.068 ± 0.067 |
| B1_StaticSparse | retention nominal | memory | 0.4 ± 1.0 | -0.5 ± 0.4 | -0.9 ± 0.6 |
| B1_StaticSparse | retention nominal | rmse | -0.003 ± 0.006 | 0.013 ± 0.002 | +0.016 ± 0.004 |
| B1_StaticSparse | retention rule1 | memory | 1.0 ± 4.9 | -0.2 ± 0.4 | -1.1 ± 5.3 |
| B1_StaticSparse | retention rule1 | rmse | 0.004 ± 0.005 | 0.008 ± 0.006 | +0.004 ± 0.010 |
| B1_StaticSparse | joint retention | passes | 0/3 | 0/3 | — |
| B1_StaticSparse | held-out lesion | passes | — | — | — |
| B1_StaticSparse | bench-step | p99 | 13.867 ± 0.153 | 16.400 ± 0.000 | +2.533 ± 0.153 |
| B1_StaticSparse | bench-learn | p99 | 14.433 ± 0.231 | 16.600 ± 0.436 | +2.167 ± 0.603 |
| B2_BlindGated_MambaSSM | nominal 512 | anchor | 3.5 ± 1.6 | 5.6 ± 3.2 | +2.1 ± 1.8 |
| B2_BlindGated_MambaSSM | nominal 512 | rmse | 0.190 ± 0.010 | 0.119 ± 0.010 | -0.071 ± 0.018 |
| B2_BlindGated_MambaSSM | nominal 1024 | anchor | 7.3 ± 2.8 | 6.6 ± 1.2 | -0.7 ± 2.6 |
| B2_BlindGated_MambaSSM | nominal 1024 | rmse | 0.190 ± 0.010 | 0.124 ± 0.005 | -0.067 ± 0.015 |
| B2_BlindGated_MambaSSM | ood 512 | anchor | 5.9 ± 1.2 | 5.2 ± 3.8 | -0.7 ± 2.6 |
| B2_BlindGated_MambaSSM | ood 512 | rmse | 0.482 ± 0.015 | 0.460 ± 0.037 | -0.022 ± 0.037 |
| B2_BlindGated_MambaSSM | ood 1024 | anchor | 8.3 ± 1.8 | 8.3 ± 0.0 | -0.0 ± 1.8 |
| B2_BlindGated_MambaSSM | ood 1024 | rmse | 0.497 ± 0.016 | 0.442 ± 0.036 | -0.055 ± 0.039 |
| B2_BlindGated_MambaSSM | acquisition rule1 | memory | 8.8 ± 9.4 | 1.6 ± 1.3 | -7.2 ± 9.2 |
| B2_BlindGated_MambaSSM | acquisition rule1 | rmse | -0.063 ± 0.038 | -0.011 ± 0.016 | +0.052 ± 0.045 |
| B2_BlindGated_MambaSSM | acquisition rule2 | memory | 8.9 ± 7.9 | -0.2 ± 0.7 | -9.1 ± 8.6 |
| B2_BlindGated_MambaSSM | acquisition rule2 | rmse | 0.020 ± 0.030 | -0.026 ± 0.027 | -0.046 ± 0.045 |
| B2_BlindGated_MambaSSM | retention nominal | memory | -3.4 ± 8.0 | -0.5 ± 0.4 | +2.8 ± 7.7 |
| B2_BlindGated_MambaSSM | retention nominal | rmse | -0.001 ± 0.027 | -0.000 ± 0.010 | +0.001 ± 0.022 |
| B2_BlindGated_MambaSSM | retention rule1 | memory | -8.0 ± 4.9 | 0.2 ± 0.1 | +8.2 ± 5.0 |
| B2_BlindGated_MambaSSM | retention rule1 | rmse | 0.006 ± 0.022 | -0.010 ± 0.008 | -0.017 ± 0.029 |
| B2_BlindGated_MambaSSM | joint retention | passes | 0/3 | 0/3 | — |
| B2_BlindGated_MambaSSM | held-out lesion | passes | — | — | — |
| B2_BlindGated_MambaSSM | bench-step | p99 | 18.533 ± 0.493 | 25.633 ± 0.321 | +7.100 ± 0.755 |
| B2_BlindGated_MambaSSM | bench-learn | p99 | 18.867 ± 0.503 | 26.233 ± 0.493 | +7.367 ± 0.709 |
| B3_CausalTransformer | nominal 512 | anchor | 5.9 ± 2.6 | 5.6 ± 2.2 | -0.3 ± 3.2 |
| B3_CausalTransformer | nominal 512 | rmse | 0.210 ± 0.004 | 0.194 ± 0.003 | -0.017 ± 0.005 |
| B3_CausalTransformer | nominal 1024 | anchor | 8.0 ± 2.6 | 7.6 ± 1.6 | -0.3 ± 3.3 |
| B3_CausalTransformer | nominal 1024 | rmse | 0.213 ± 0.001 | 0.191 ± 0.001 | -0.022 ± 0.001 |
| B3_CausalTransformer | ood 512 | anchor | 7.6 ± 1.6 | 5.2 ± 2.8 | -2.4 ± 3.2 |
| B3_CausalTransformer | ood 512 | rmse | 0.466 ± 0.019 | 0.420 ± 0.005 | -0.046 ± 0.016 |
| B3_CausalTransformer | ood 1024 | anchor | 5.2 ± 2.8 | 6.6 ± 1.6 | +1.4 ± 3.9 |
| B3_CausalTransformer | ood 1024 | rmse | 0.479 ± 0.011 | 0.423 ± 0.010 | -0.056 ± 0.003 |
| B3_CausalTransformer | acquisition rule1 | memory | 9.6 ± 2.7 | 1.7 ± 1.6 | -8.0 ± 1.3 |
| B3_CausalTransformer | acquisition rule1 | rmse | -0.035 ± 0.050 | -0.038 ± 0.054 | -0.004 ± 0.005 |
| B3_CausalTransformer | acquisition rule2 | memory | 11.0 ± 0.8 | -0.3 ± 0.8 | -11.3 ± 0.1 |
| B3_CausalTransformer | acquisition rule2 | rmse | 0.012 ± 0.051 | -0.009 ± 0.049 | -0.021 ± 0.071 |
| B3_CausalTransformer | retention nominal | memory | -0.3 ± 8.4 | -0.9 ± 0.4 | -0.6 ± 8.1 |
| B3_CausalTransformer | retention nominal | rmse | -0.002 ± 0.010 | -0.013 ± 0.020 | -0.011 ± 0.030 |
| B3_CausalTransformer | retention rule1 | memory | -2.5 ± 0.9 | -0.1 ± 0.6 | +2.4 ± 1.2 |
| B3_CausalTransformer | retention rule1 | rmse | 0.002 ± 0.035 | 0.018 ± 0.026 | +0.016 ± 0.010 |
| B3_CausalTransformer | joint retention | passes | 0/3 | 0/3 | — |
| B3_CausalTransformer | held-out lesion | passes | — | — | — |
| B3_CausalTransformer | bench-step | p99 | 10.200 ± 0.173 | 10.300 ± 0.173 | +0.100 ± 0.300 |
| B3_CausalTransformer | bench-learn | p99 | 10.900 ± 0.436 | 11.667 ± 0.404 | +0.767 ± 0.208 |
