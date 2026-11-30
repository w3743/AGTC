# NeuroGraph v2 on RTX Spark N1X

Seed-0 offline experiment under WSL2. Suite status **complete**. 18/18 selected cells and 23/23 runs including learning-rate trials. 14/14 verification gates passed.

NeuroGraph v2 gives each column independently normalized basal and apical input. The signed delayed input is an RMS-bounded residual whose learned per-column scale starts at 0.5 before tanh. Basal routes include IN and forward edges. The four-tap causal GRU input starts at identity and carries three normalized samples with reset masking. Seed input reaches GRUs through sensory Delta columns. Direct IN-to-GRU edges remain eligible for salience-based growth.

Static holds the seed topology. NoFeedback permits mitosis and basal edge changes and keeps recurrence inside each column. The experiments use the same training seeds, data order, horizons, evaluation splits, stress protocols and selection criteria as the archived recipes. Each v2 ablation uses the selected v2 SelfOrg LR. The archived v1 and v3 arms retain their own published learning rates and allocated widths. Accuracy differences are percentage points. MSE and MAE differences are signed in native units, so lower scores favor the new arm. LunarLander deltas are in return points.

## NeuroGraph v2 versus NeuroGraph v1

| Task / regime / metric | v2 SelfOrg | v2 Static | v2 NoFeedback | v1 SelfOrg | SelfOrg Δ |
|---|---:|---:|---:|---:|---:|
| Parity / L32 / accuracy | 100.00 | 100.00 | 100.00 | 100.00 | +0.00 |
| Parity / L64 / accuracy | 100.00 | 100.00 | 100.00 | 100.00 | +0.00 |
| Parity / L128 / accuracy | 100.00 | 100.00 | 100.00 | 100.00 | +0.00 |
| Parity / L256 / accuracy | 100.00 | 100.00 | 100.00 | 100.00 | +0.00 |
| A4 / L32 / accuracy | 80.15 | 8.98 | 8.45 | 100.00 | -19.85 |
| A4 / L64 / accuracy | 61.89 | 8.94 | 8.30 | 99.95 | -38.06 |
| A4 / L128 / accuracy | 46.51 | 8.35 | 8.23 | 99.95 | -53.44 |
| MQAR-256 / L256 / accuracy | 4.35 | 4.83 | 4.35 | 10.41 | -6.07 |
| MQAR-256 / L512 / accuracy | 4.08 | 4.66 | 4.09 | 10.15 | -6.07 |
| SpeechCommands-v2 / clean / accuracy | 93.45 | 93.14 | 93.20 | 92.29 | +1.16 |
| SpeechCommands-v2 / noise_5db / accuracy | 45.96 | 36.31 | 40.85 | 35.83 | +10.13 |
| SpeechCommands-v2 / time_dropout / accuracy | 59.33 | 59.31 | 61.30 | 56.73 | +2.60 |
| LunarLander-v3 / nominal / return | 60.31 | 111.67 | -1.69 | 106.13 | -45.82 |
| LunarLander-v3 / sensor_faults / return | 13.82 | 54.03 | 29.36 | 52.85 | -39.03 |
| LunarLander-v3 / heavy_wind / return | 33.96 | 39.17 | 14.98 | 37.61 | -3.65 |
| LunarLander-v3 / composite / return | -4.83 | -4.73 | -15.35 | -15.35 | +10.51 |
| ETTm1-H96 / clean / mse | 0.3819 | 0.3844 | 0.3819 | 0.3794 | +0.0025 |
| ETTm1-H96 / clean / mae | 0.4083 | 0.4073 | 0.4082 | 0.4056 | +0.0026 |
| ETTm1-H96 / sensor_stress / mse | 0.4727 | 0.4861 | 0.4727 | 0.4793 | -0.0066 |
| ETTm1-H96 / sensor_stress / mae | 0.4585 | 0.4624 | 0.4585 | 0.4611 | -0.0025 |

## NeuroGraph v2 SelfOrg versus AxiomNet

| Task / regime / metric | v2 SelfOrg | v3 Unified | Δ Unified | v3 CleanGate | Δ CleanGate | AxiomNet v1 | Δ v1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parity / L32 / accuracy | 100.00 | 100.00 | +0.00 | 89.48 | +10.52 | 48.19 | +51.81 |
| Parity / L64 / accuracy | 100.00 | 100.00 | +0.00 | 48.56 | +51.44 | 49.29 | +50.71 |
| Parity / L128 / accuracy | 100.00 | 100.00 | +0.00 | 49.22 | +50.78 | 48.68 | +51.32 |
| Parity / L256 / accuracy | 100.00 | 100.00 | +0.00 | 48.61 | +51.39 | 49.19 | +50.81 |
| A4 / L32 / accuracy | 80.15 | 25.00 | +55.15 | 7.76 | +72.39 | 7.79 | +72.36 |
| A4 / L64 / accuracy | 61.89 | 24.61 | +37.28 | 9.20 | +52.69 | 8.74 | +53.15 |
| A4 / L128 / accuracy | 46.51 | 25.17 | +21.34 | 7.76 | +38.75 | 7.67 | +38.84 |
| MQAR-256 / L256 / accuracy | 4.35 | 98.92 | -94.58 | 61.37 | -57.02 | 99.99 | -95.65 |
| MQAR-256 / L512 / accuracy | 4.08 | 98.88 | -94.80 | 61.37 | -57.29 | 99.99 | -95.91 |
| SpeechCommands-v2 / clean / accuracy | 93.45 | 94.88 | -1.44 | 94.39 | -0.95 | 95.27 | -1.82 |
| SpeechCommands-v2 / noise_5db / accuracy | 45.96 | 46.74 | -0.78 | 55.39 | -9.43 | 54.40 | -8.44 |
| SpeechCommands-v2 / time_dropout / accuracy | 59.33 | 60.00 | -0.67 | 64.76 | -5.43 | 63.73 | -4.40 |
| LunarLander-v3 / nominal / return | 60.31 | 236.17 | -175.86 | 65.28 | -4.97 | 205.18 | -144.87 |
| LunarLander-v3 / sensor_faults / return | 13.82 | 92.54 | -78.72 | 28.34 | -14.52 | 29.39 | -15.58 |
| LunarLander-v3 / heavy_wind / return | 33.96 | 103.18 | -69.22 | 38.82 | -4.86 | 90.74 | -56.78 |
| LunarLander-v3 / composite / return | -4.83 | 76.10 | -80.93 | -2.95 | -1.88 | 15.69 | -20.52 |
| ETTm1-H96 / clean / mse | 0.3819 | 0.4027 | -0.0208 | 0.4030 | -0.0211 | 0.4165 | -0.0346 |
| ETTm1-H96 / clean / mae | 0.4083 | 0.4183 | -0.0101 | 0.4207 | -0.0124 | 0.4297 | -0.0215 |
| ETTm1-H96 / sensor_stress / mse | 0.4727 | 0.5045 | -0.0318 | 0.5304 | -0.0577 | 0.5291 | -0.0564 |
| ETTm1-H96 / sensor_stress / mae | 0.4585 | 0.4780 | -0.0194 | 0.4932 | -0.0347 | 0.4945 | -0.0359 |

- A4 length extrapolation. v2 SelfOrg 46.51 (Δ -53.44 vs v1 SelfOrg). v2 NoFeedback scored 8.23.
- MQAR associative recall. v2 SelfOrg 4.35 (Δ -6.07 vs v1 SelfOrg). v2 NoFeedback scored 4.35.
- SpeechCommands 5 dB noise. v2 SelfOrg 45.96 (Δ +10.13 vs v1 SelfOrg). v2 NoFeedback scored 40.85.
- LunarLander nominal return. v2 SelfOrg 60.31 (Δ -45.82 vs v1 SelfOrg). v2 NoFeedback scored -1.69.
- ETTm1 clean fit. v2 SelfOrg 0.3819 (Δ +0.0025 vs v1 SelfOrg). v2 NoFeedback scored 0.3819.

The JSON includes every inspected metric for all v2 and v1 arms, all signed deltas and paired LunarLander episode returns against the baselines with published episode-level data. Accuracy scores and deltas are stored as fractions. The PNG shows the six scorecard series and terminal SelfOrg graphs.

## Allocated capacity, active work and LR selection

| Task | Seed / capacity | Width / FFN | v2 allocated | v3 Unified / CleanGate | LR trials and selected LR |
|---|---:|---:|---:|---:|---|
| Parity | 3 / 6 | 40 / 152 | 167,908 | 161,218 / 162,142 | 0.001 → 1.00000, 0.003 → 1.00000 · selected 0.001 |
| A4 | 3 / 6 | 40 / 152 | 168,718 | 162,188 / 163,352 | 0.001 → 0.80127, 0.003 → 0.35107 · selected 0.001 |
| MQAR-256 | 4 / 6 | 72 / 80 | 298,370 | 296,656 / 301,664 | 0.001 → 0.04353 · selected 0.001 |
| SpeechCommands-v2 | 4 / 6 | 72 / 200 | 447,237 | 450,435 / 455,815 | 0.001 → 0.93848 · selected 0.001 |
| LunarLander-v3 | 2 / 4 | 32 / 96 | 62,557 | 62,613 / 61,717 | 0.0003 · selected 0.0003 |
| ETTm1-H96 | 3 / 6 | 56 / 80 | 201,919 | 209,669 / 194,245 | 0.0001 → 0.44151, 0.0005 → 0.45688, 0.001 → 0.49588 · selected 0.0001 |

| Task / arm | Active model params selected → terminal | Backbone MACs/tick selected → terminal |
|---|---:|---:|
| Parity / v2 SelfOrg | 166,408 → 166,408 | 169,240 → 169,240 |
| Parity / v2 Static | 82,650 → 82,650 | 84,752 → 84,752 |
| Parity / v2 NoFeedback | 166,626 → 166,626 | 169,632 → 169,632 |
| A4 / v2 SelfOrg | 140,409 → 140,409 | 141,316 → 141,316 |
| A4 / v2 Static | 83,460 → 83,460 | 84,752 → 84,752 |
| A4 / v2 NoFeedback | 138,984 → 140,496 | 141,392 → 141,472 |
| MQAR-256 / v2 SelfOrg | 246,229 → 246,229 | 243,188 → 243,188 |
| MQAR-256 / v2 Static | 202,088 → 202,088 | 195,376 → 195,376 |
| MQAR-256 / v2 NoFeedback | 246,456 → 246,456 | 243,616 → 243,616 |
| SpeechCommands-v2 / v2 SelfOrg | 369,711 → 369,711 | 373,808 → 373,808 |
| SpeechCommands-v2 / v2 Static | 299,115 → 299,115 | 299,056 → 299,056 |
| SpeechCommands-v2 / v2 NoFeedback | 369,479 → 369,479 | 373,360 → 373,360 |
| LunarLander-v3 / v2 SelfOrg | 46,199 → 46,199 | 47,172 → 47,172 |
| LunarLander-v3 / v2 Static | 31,261 → 31,261 | 31,420 → 31,420 |
| LunarLander-v3 / v2 NoFeedback | 31,297 → 31,297 | 31,484 → 31,484 |
| ETTm1-H96 / v2 SelfOrg | 133,960 → 166,947 | 130,828 → 163,420 |
| ETTm1-H96 / v2 Static | 103,685 → 103,685 | 98,000 → 98,000 |
| ETTm1-H96 / v2 NoFeedback | 133,777 → 103,745 | 130,480 → 98,112 |

Allocated counts include every dormant slot and task wrapper. Active parameter counts include live columns, participating route parameters and the task wrapper. The MAC proxy measures scheduled backbone projections and route mixing per example per tick. Elementwise norms, sorting, activation functions, memory traffic and task wrappers contribute additional runtime.

## Development and topology churn

An outgoing ramp suspends the source column's memory aging. A newborn edge starts aging after its last ramp observation. Newborns receive six full post-ramp observations before they can expire. Learning updates 0–65% permit growth and memory-based retirement. Growth closes at ceil(0.65 × planned updates), and edits close at ceil(0.82 × planned updates). Consolidation finishes in-flight ramps and fades. The controller starts a new retirement only when the remaining observation intervals can finish it. The forecast early-stopping rule can end a run before reaching its planned phase boundary.

| Task / arm | Basal / apical sprouts | Mitoses / column deaths | Edge deaths | Live seed → selected → terminal | Freeze / last edit |
|---|---:|---:|---:|---:|---:|
| Parity / v2 SelfOrg | 3 / 2 | 3 / 0 | 11 | 3 → 6 → 6 | 984 / 950 |
| Parity / v2 Static | 0 / 0 | 0 / 0 | 0 | 3 → 3 → 3 | — / — |
| Parity / v2 NoFeedback | 9 / 0 | 3 / 0 | 5 | 3 → 6 → 6 | 984 / 950 |
| A4 / v2 SelfOrg | 2 / 3 | 3 / 1 | 10 | 3 → 5 → 5 | 984 / 850 |
| A4 / v2 Static | 0 / 0 | 0 / 0 | 0 | 3 → 3 → 3 | — / — |
| A4 / v2 NoFeedback | 8 / 0 | 3 / 1 | 7 | 3 → 5 → 5 | 984 / 850 |
| MQAR-256 / v2 SelfOrg | 13 / 13 | 3 / 2 | 37 | 4 → 5 → 5 | 4100 / 4000 |
| MQAR-256 / v2 Static | 0 / 0 | 0 / 0 | 0 | 4 → 4 → 4 | — / — |
| MQAR-256 / v2 NoFeedback | 22 / 0 | 3 / 2 | 29 | 4 → 5 → 5 | 4100 / 4000 |
| SpeechCommands-v2 / v2 SelfOrg | 1 / 8 | 1 / 0 | 8 | 4 → 5 → 5 | 13592 / 10700 |
| SpeechCommands-v2 / v2 Static | 0 / 0 | 0 / 0 | 0 | 4 → 4 → 4 | — / — |
| SpeechCommands-v2 / v2 NoFeedback | 23 / 0 | 1 / 0 | 22 | 4 → 5 → 5 | 13592 / 11400 |
| LunarLander-v3 / v2 SelfOrg | 4 / 7 | 4 / 3 | 24 | 2 → 3 → 3 | 3366 / 3200 |
| LunarLander-v3 / v2 Static | 0 / 0 | 0 / 0 | 0 | 2 → 2 → 2 | — / — |
| LunarLander-v3 / v2 NoFeedback | 10 / 0 | 6 / 6 | 26 | 2 → 2 → 2 | 3366 / 3200 |
| ETTm1-H96 / v2 SelfOrg | 4 / 5 | 3 / 1 | 13 | 3 → 4 → 5 | 8824 / 2450 |
| ETTm1-H96 / v2 Static | 0 / 0 | 0 / 0 | 0 | 3 → 3 → 3 | — / — |
| ETTm1-H96 / v2 NoFeedback | 6 / 0 | 2 / 2 | 10 | 3 → 4 → 3 | 8824 / 2000 |

MQAR-256 SelfOrg reserved delayed edges into D0 at optimizer steps 200, 400, 1200, 1600, 2200, 2400, 3200. A delayed edge can still affect the column through its residual. Its arrival leaves the basal simplex invariant, as checked in the isolation gate.

SpeechCommands SelfOrg v1 recorded 12 column births and 11 column deaths. v2 recorded 1 births and 0 deaths over 16,575 optimizer steps. The JSON gives edit timestamps, individual retirement causes and terminal graphs.

For each target d, the basal mask is the set of admitted sources with s = IN or s < d. The apical mask is the set of admitted sources with d ≤ s < capacity. At fixed query and basal parameters, every basal score and every basal mask bit is invariant under changes to the apical mask, keys and admissions. Entmax therefore returns identical weights at every basal position. The apical scatter adds exactly zero there. The CPU and CUDA gate checks both sprouting and activation. When a column has no active apical edge, the model skips its feedback projection and residual.

For apical raw mean square m, the residual RMS is |tanh(scale)| × sqrt(m / (1 + m)), which is below 1. A newly reserved edge at zero admission causes an exact zero output jump and receives a zero gain gradient at that instant. The gate checks a nonzero gain gradient once its admission and route support are positive while its gain remains zero. The dormant-edge salience test compares the three-factor score against autograd, including the apical-normalization Jacobian and delayed reset masking.

## Silicon timing audit

| Task / arm | Wall seconds | Peak CUDA allocated MiB | Eager / watch / capture / replay |
|---|---:|---:|---:|
| Parity / v2 SelfOrg | 106.66 | 341.0 | 38 / 19 / 19 / 1143 |
| Parity / v2 Static | 31.64 | 247.1 | 2 / 0 / 1 / 1198 |
| Parity / v2 NoFeedback | 38.37 | 371.0 | 38 / 19 / 19 / 1143 |
| A4 / v2 SelfOrg | 62.04 | 312.3 | 34 / 19 / 17 / 1147 |
| A4 / v2 Static | 29.31 | 153.8 | 2 / 0 / 1 / 1198 |
| A4 / v2 NoFeedback | 35.73 | 298.8 | 34 / 19 / 17 / 1147 |
| MQAR-256 / v2 SelfOrg | 1597.50 | 1362.1 | 156 / 81 / 78 / 4763 |
| MQAR-256 / v2 Static | 235.25 | 816.0 | 2 / 0 / 1 / 4998 |
| MQAR-256 / v2 NoFeedback | 296.55 | 1257.8 | 150 / 81 / 75 / 4769 |
| SpeechCommands-v2 / v2 SelfOrg | 1688.96 | 2528.0 | 163 / 271 / 69 / 16141 |
| SpeechCommands-v2 / v2 Static | 566.45 | 2155.0 | 27 / 0 / 1 / 16548 |
| SpeechCommands-v2 / v2 NoFeedback | 690.74 | 2426.0 | 183 / 271 / 79 / 16121 |
| LunarLander-v3 / v2 SelfOrg | 263.15 | 160.7 | 116 / 67 / 58 / 3921 |
| LunarLander-v3 / v2 Static | 166.63 | 83.0 | 2 / 0 / 1 / 4102 |
| LunarLander-v3 / v2 NoFeedback | 188.14 | 158.3 | 124 / 67 / 62 / 3913 |
| ETTm1-H96 / v2 SelfOrg | 209.23 | 483.6 | 55 / 53 / 25 / 2582 |
| ETTm1-H96 / v2 Static | 66.55 | 236.4 | 8 / 0 / 1 / 3220 |
| ETTm1-H96 / v2 NoFeedback | 68.46 | 446.1 | 45 / 53 / 20 / 2592 |

| Adaptive arm / task | Myelination replay / warmup / remainder / watch |
|---|---:|
| v2 SelfOrg / Parity | 217 / 0 / 0 / 0 |
| v2 NoFeedback / Parity | 217 / 0 / 0 / 0 |
| v2 SelfOrg / A4 | 217 / 0 / 0 / 0 |
| v2 NoFeedback / A4 | 217 / 0 / 0 / 0 |
| v2 SelfOrg / MQAR-256 | 901 / 0 / 0 / 0 |
| v2 NoFeedback / MQAR-256 | 901 / 0 / 0 / 0 |
| v2 SelfOrg / SpeechCommands-v2 | 2979 / 0 / 5 / 0 |
| v2 NoFeedback / SpeechCommands-v2 | 2979 / 0 / 5 / 0 |
| v2 SelfOrg / LunarLander-v3 | 739 / 0 / 0 / 0 |
| v2 NoFeedback / LunarLander-v3 | 739 / 0 / 0 / 0 |
| v2 SelfOrg / ETTm1-H96 | 0 / 0 / 0 / 0 |
| v2 NoFeedback / ETTm1-H96 | 0 / 0 / 0 / 0 |

The single-worker scheduler recorded 0 overlapping v2 cell intervals. Wall time includes data loading, held-out scoring and checkpoint I/O. Cold Python startup occurs between the recorded cell intervals. Display activity shares the device. Published v1 includes overlapping cells, so its wall times describe that recorded run configuration. CUDA capture calls are setup events. Evaluation, remainder batches and post-resume warmups are tracked separately from capture-eligible full batches. Process peak memory is distinct from device memory sampled by NVIDIA-SMI.


| SelfOrg task | v2 wall s | v1 wall s | v3 Unified wall s | v3 CleanGate wall s |
|---|---:|---:|---:|---:|
| Parity | 106.66 | 109.66 | 13.67 | 38.55 |
| A4 | 62.04 | 53.55 | 12.01 | 10.24 |
| MQAR-256 | 1597.50 | 1292.27 | 787.33 | 493.61 |
| SpeechCommands-v2 | 1688.96 | 1174.32 | 1464.48 | 1250.14 |
| LunarLander-v3 | 263.15 | 291.90 | 152.94 | 177.39 |
| ETTm1-H96 | 209.23 | 205.69 | 79.78 | 63.15 |

| CPU streaming arm | p50 ms | p99 ms | samples |
|---|---:|---:|---:|
| axiom_v3_unified | 0.555 | 2.017 | 600 |
| neurograph_dag | 0.476 | 1.284 | 600 |
| neurograph_scc | 0.537 | 3.071 | 600 |
| neurograph_scc_with_dormant_output | 0.758 | 2.927 | 600 |
| neurograph_scc_block_skip | 0.565 | 1.649 | 600 |

| GPU training arm / T | eager p50 / p99 ms | replay p50 / p99 ms | eager / replay n |
|---|---:|---:|---:|
| axiom_v3_unified / 32 | 17.933 / 20.008 | 5.914 / 6.548 | 7 / 12 |
| neurograph_dag / 32 | 19.928 / 24.214 | 1.549 / 1.959 | 7 / 12 |
| neurograph_scc / 32 | 120.990 / 127.272 | 9.179 / 10.369 | 7 / 12 |
| axiom_v3_unified / 161 | 19.558 / 19.974 | 4.372 / 4.986 | 7 / 12 |
| neurograph_dag / 161 | 19.993 / 23.260 | 4.037 / 5.831 | 7 / 12 |
| neurograph_scc / 161 | 520.964 / 603.449 | 42.621 / 44.434 | 7 / 12 |
| axiom_v3_unified / 256 | 20.557 / 21.043 | 6.214 / 7.272 | 7 / 12 |
| neurograph_dag / 256 | 20.822 / 22.015 | 6.584 / 7.211 | 7 / 12 |
| neurograph_scc / 256 | 833.354 / 866.251 | 68.177 / 69.639 | 7 / 12 |

NVIDIA-SMI logged 450 samples at 20 s intervals. Observed ranges were gpu_utilization_pct 0–96, gpu_memory_mib 3792–9009, memory_capacity_mib 79872–79872, temperature_c 47.7–71.3, sm_mhz 227–2541, watts 0.93–49.3.

## Experimental and AGENTS.md scope

This pilot uses one training seed. The difference between SelfOrg and NoFeedback also includes their resulting differences in basal routing, births and retirements. The four changes together distinguish v2 from v1. Architecture-specific attribution and training-seed variability need separate experiments.

Python, PyTorch and Triton in this directory support offline development-machine research under AGENTS.md. RK3588 deployment, acceptance, control deadlines, worst-case latency bounds, thermal and fault recovery tests remain open. Any deployment requires an approved compiled vehicle runtime and target hardware measurement.

Reproduce with local.sh verify_ng, local.sh run_ng and local.sh report_ng on the N1X WSL worktree. Verification includes exact CPU/CUDA handoffs, FP32 stream parity, Triton backward, salience, replay equivalence, maturation and the dataset/budget checks. Source hashes, test intervals and held-out results are recorded in benchmark_summary.json and verification.json.
