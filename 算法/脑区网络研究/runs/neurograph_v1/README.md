# NeuroGraph v1 Phase 2

Seed 0 on NVIDIA RTX Spark N1X under WSL2. Suite status **complete**. 18/18 selected cells scored, 23/23 total runs including LR trials, 12/12 verification gates passed.

SelfOrg adapts edges and columns. Static trains weights on the shared initial graph. NoFeedback adapts columns and feedforward edges. It disables one-tick graph feedback and retains recurrence within each column. All three arms share the initial weights, allocated parameter count, task wrapper and selected SelfOrg LR.

Selection maximizes validation accuracy on Parity and A4 and minimizes validation MSE on ETTm1-H96. Ties use the smaller LR. Forecast uses the archived five-epoch sweep with the published early-stop rule, then trains the full recipe from the same seed at the selected LR. MQAR, SpeechCommands and LunarLander use fixed published rates. Archived AxiomNet v3 columns use each candidate's own previously selected LR. The verified ETTm1 and SpeechCommands inputs match all 10 published data digests.

## Held-out performance

Accuracy is a fraction. PPO returns are means over 32 episodes per regime. MSE and MAE are lower-is-better. The JSON preserves unrounded values, raw signed deltas and Lunar per-episode return deltas where seeds can be verified. The archived v1 references are from v1 control for Lunar, v2's v1 reruns for tracking, and the public suite's AxiomNet rows for the supervised tasks.

| Task | Held-out condition | Metric | SelfOrg | Static | NoFeedback | v3 Unified | v3 CleanGate | v1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Parity | L32 | accuracy | 1 | 1 | 1 | 1 | 0.894775391 | 0.481933594 |
| Parity | L64 | accuracy | 1 | 1 | 1 | 1 | 0.485595703 | 0.492919922 |
| Parity | L128 | accuracy | 1 | 1 | 1 | 1 | 0.4921875 | 0.486816406 |
| Parity | L256 | accuracy | 1 | 1 | 1 | 1 | 0.486083984 | 0.491943359 |
| A4 | L32 | accuracy | 1 | 0.999511719 | 0.998291016 | 0.25 | 0.0776367188 | 0.0778808594 |
| A4 | L64 | accuracy | 0.999511719 | 0.998535156 | 0.998046875 | 0.24609375 | 0.0920410156 | 0.0874023438 |
| A4 | L128 | accuracy | 0.999511719 | 0.995117188 | 0.994873047 | 0.251708984 | 0.0776367188 | 0.0766601562 |
| MQAR-256 | L256 | accuracy | 0.104125977 | 0.791381836 | 0.995483398 | 0.989227295 | 0.61366272 | 0.999938965 |
| MQAR-256 | L512 | accuracy | 0.101486206 | 0.788711548 | 0.995773315 | 0.98878479 | 0.613723755 | 0.999923706 |
| SpeechCommands-v2 | clean | accuracy | 0.922853249 | 0.921944571 | 0.923852794 | 0.948841436 | 0.943934575 | 0.952657883 |
| SpeechCommands-v2 | noise_5db | accuracy | 0.358291686 | 0.333757383 | 0.380736029 | 0.467423898 | 0.553930032 | 0.544025443 |
| SpeechCommands-v2 | time_dropout | accuracy | 0.567287597 | 0.552021808 | 0.558564289 | 0.6 | 0.647614721 | 0.637255793 |
| LunarLander-v3 | nominal | return | 106.13477 | 50.2744187 | -17.7428387 | 236.173614 | 65.2830964 | 205.183 |
| LunarLander-v3 | sensor_faults | return | 52.8510816 | 51.2071763 | 39.5201414 | 92.54359 | 28.3359335 | 29.3943802 |
| LunarLander-v3 | heavy_wind | return | 37.6125079 | 4.07389537 | 0.260554474 | 103.180556 | 38.8204951 | 90.7362354 |
| LunarLander-v3 | composite | return | -15.3474317 | -53.1375555 | -21.4999432 | 76.100783 | -2.95433218 | 15.6877029 |
| ETTm1-H96 | clean | mse | 0.379404629 | 0.382792737 | 0.380072837 | 0.402749181 | 0.402959393 | 0.416527964 |
| ETTm1-H96 | clean | mae | 0.405648937 | 0.40787811 | 0.406143194 | 0.418334379 | 0.420693315 | 0.429721832 |
| ETTm1-H96 | sensor_stress | mse | 0.479278903 | 0.477783672 | 0.474470881 | 0.504486658 | 0.530441561 | 0.529074297 |
| ETTm1-H96 | sensor_stress | mae | 0.461062788 | 0.460630665 | 0.458711898 | 0.477960832 | 0.493209257 | 0.494454762 |

### Paired comparisons

- SelfOrg relative to NeuroGraph-Static improved 12, declined 4, and tied 4 of 20 metrics. Conditions and metrics within a task are correlated.
- SelfOrg relative to NeuroGraph-NoFeedback improved 10, declined 6, and tied 4 of 20 metrics. Conditions and metrics within a task are correlated.
- SelfOrg relative to AxiomV3-Unified improved 7, declined 9, and tied 4 of 20 metrics. Conditions and metrics within a task are correlated.
- SelfOrg relative to AxiomV3-CleanGate improved 13, declined 7, and tied 0 of 20 metrics. Conditions and metrics within a task are correlated.
- SelfOrg relative to AxiomNet v1 improved 12, declined 8, and tied 0 of 20 metrics. Conditions and metrics within a task are correlated.

Raw deltas below subtract each reference from SelfOrg. Positive MSE deltas indicate higher error.

| Task | Condition | Metric | Δ Static | Δ NoFeedback | Δ v3 Unified | Δ v3 CleanGate | Δ v1 |
|---|---|---|---:|---:|---:|---:|---:|
| Parity | L256 | accuracy | +0 | +0 | +0 | +0.51391602 | +0.50805664 |
| A4 | L128 | accuracy | +0.0043945312 | +0.0046386719 | +0.74780273 | +0.921875 | +0.92285156 |
| MQAR-256 | L512 | accuracy | -0.68722534 | -0.89428711 | -0.88729858 | -0.51223755 | -0.8984375 |
| SpeechCommands-v2 | clean | accuracy | +0.00090867787 | -0.00099954566 | -0.025988187 | -0.021081327 | -0.029804634 |
| SpeechCommands-v2 | noise_5db | accuracy | +0.024534303 | -0.022444343 | -0.10913221 | -0.19563835 | -0.18573376 |
| LunarLander-v3 | nominal | return | +55.860351 | +123.87761 | -130.03884 | +40.851673 | -99.04823 |
| LunarLander-v3 | sensor_faults | return | +1.6439052 | +13.33094 | -39.692508 | +24.515148 | +23.456701 |
| LunarLander-v3 | composite | return | +37.790124 | +6.1525115 | -91.448215 | -12.3931 | -31.035135 |
| ETTm1-H96 | sensor_stress | mse | +0.0014952306 | +0.0048080214 | -0.025207755 | -0.051162658 | -0.049795394 |

Parity hit the accuracy ceiling with all three NeuroGraph variants. The extra columns and feedback produced no measured accuracy gain at this ceiling.

A4 L128 reached 99.9512% with SelfOrg, 99.5117% with Static and 99.4873% with NoFeedback. The strongest archived v3 candidate reached 25.1709%. Static closes most of the gap using the shared NeuroGraph column architecture and initial graph.

MQAR L512 reached 10.1486% with SelfOrg, 78.8712% with Static and 99.5773% with NoFeedback. The measured feedback contrast is -89.4287 percentage points. Enabling feedback changes the subsequent growth and pruning trajectory, so this contrast measures the whole intervention.

Lunar nominal return changed by +55.8604 from Static to SelfOrg and by +123.8776 from NoFeedback to SelfOrg. The SelfOrg return was -130.0388 relative to archived v3 Unified.

ETTm1 lowest NeuroGraph MSE was 0.379405 (SelfOrg) on clean data and 0.474471 (NoFeedback) under sensor stress.

At 5 dB noise, NoFeedback led the NeuroGraph arms at 38.0736%. SelfOrg scored 35.8292%, and the strongest archived v3 candidate scored 55.3930%.

| Task | LR trials (validation) | Selected LR | Target | Allocated | Width / inner | Slots initially active / capacity |
|---|---|---:|---:|---:|---:|---:|
| Parity | 0.001 (1), 0.003 (1) | 0.001 | 168000 | 167422 | 40 / 152 | 3 / 6 |
| A4 | 0.001 (0.977051), 0.003 (1) | 0.003 | 168000 | 168232 | 56 / 56 | 3 / 6 |
| MQAR-256 | 0.001 (0.104111) | 0.001 | 300000 | 298676 | 56 / 104 | 4 / 8 |
| SpeechCommands-v2 | 0.001 (0.93137) | 0.001 | 450000 | 454775 | 56 / 224 | 4 / 8 |
| LunarLander-v3 | 0.0003 | 0.0003 | 64000 | 63897 | 24 / 96 | 3 / 6 |
| ETTm1-H96 | 0.0001 (0.432575), 0.0005 (0.463243), 0.001 (0.470736) | 0.0001 | 200000 | 201241 | 56 / 80 | 3 / 6 |

## Topology evolution

The PNG draws terminal SelfOrg graphs. Gold rings mark living columns born by mitosis. Dotted arrows show retired links absent at the terminal checkpoint. Crosses mark retired slots. The JSON also records the topology at the validation-selected checkpoint used for each held-out score. A reserved edge includes a newborn at zero admission and any fading edge awaiting release.

| Task / variant | Alive initial → terminal (selected) | Inter-column active terminal / reserved | Feedback active | Largest terminal SCC | Sprouts F / FB | Mitoses | Edge / column retirements | Backbone MACs/tick selected / terminal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Parity / SelfOrg | 3 → 6 (6) | 13 / 13 | 5 | 2 | 5 / 8 | 5 | 16 / 2 | 169,636 / 169,636 |
| Parity / Static | 3 → 3 (3) | 2 / 2 | 0 | 0 | 0 / 0 | 0 | 0 / 0 | 84,676 / 84,676 |
| Parity / NoFeedback | 3 → 6 (6) | 12 / 12 | 0 | 0 | 15 / 0 | 5 | 13 / 2 | 169,556 / 169,556 |
| A4 / SelfOrg | 3 → 5 (5) | 10 / 11 | 2 | 2 | 8 / 3 | 3 | 10 / 1 | 143,444 / 143,556 |
| A4 / Static | 3 → 3 (3) | 2 / 2 | 0 | 0 | 0 / 0 | 0 | 0 / 0 | 85,764 / 85,764 |
| A4 / NoFeedback | 3 → 5 (5) | 9 / 9 | 0 | 0 | 11 / 0 | 4 | 12 / 2 | 143,220 / 143,444 |
| MQAR-256 / SelfOrg | 4 → 5 (5) | 9 / 10 | 4 | 2 | 20 / 17 | 4 | 48 / 3 | 183,220 / 183,220 |
| MQAR-256 / Static | 4 → 4 (4) | 5 / 5 | 0 | 0 | 0 / 0 | 0 | 0 / 0 | 146,932 / 146,932 |
| MQAR-256 / NoFeedback | 4 → 6 (6) | 11 / 12 | 0 | 0 | 30 / 0 | 4 | 36 / 2 | 220,404 / 219,844 |
| SpeechCommands-v2 / SelfOrg | 4 → 5 (6) | 5 / 5 | 2 | 2 | 22 / 22 | 12 | 96 / 11 | 340,468 / 283,684 |
| SpeechCommands-v2 / Static | 4 → 4 (4) | 5 / 5 | 0 | 0 | 0 / 0 | 0 | 0 / 0 | 227,572 / 227,572 |
| SpeechCommands-v2 / NoFeedback | 4 → 5 (5) | 5 / 5 | 0 | 0 | 43 / 0 | 23 | 94 / 22 | 283,796 / 283,796 |
| LunarLander-v3 / SelfOrg | 3 → 4 (4) | 8 / 8 | 4 | 2 | 10 / 6 | 2 | 18 / 1 | 42,916 / 42,916 |
| LunarLander-v3 / Static | 3 → 3 (3) | 2 / 2 | 0 | 0 | 0 / 0 | 0 | 0 / 0 | 32,068 / 32,068 |
| LunarLander-v3 / NoFeedback | 3 → 4 (4) | 5 / 5 | 0 | 0 | 15 / 0 | 7 | 24 / 6 | 42,820 / 42,820 |
| ETTm1-H96 / SelfOrg | 3 → 4 (4) | 6 / 6 | 3 | 2 | 4 / 5 | 3 | 18 / 2 | 130,116 / 130,564 |
| ETTm1-H96 / Static | 3 → 3 (3) | 2 / 2 | 0 | 0 | 0 / 0 | 0 | 0 / 0 | 97,860 / 97,860 |
| ETTm1-H96 / NoFeedback | 3 → 4 (4) | 3 / 3 | 0 | 0 | 4 / 0 | 4 | 9 / 3 | 130,004 / 130,340 |

The controller budgets incoming edges (including IN) at four per column, reserved inter-column edges at `round(2.2 × alive)`, and reserved one-tick feedback edges at `max(2, alive)`. Multi-column SCCs contain at most two slots, and at least one living slot stays outside all feedback SCCs. A stronger proposal can initiate tapering of a weaker synapse while its budget slot remains occupied. A subsequent decision can fill the slot after zero-admission removal. Observed-gradient steps occur every 50 updates. Longer recipes space creation and retirement decisions across observation intervals. The caps apply throughout the admission ramps. Each change to a ramp or fade invalidates the corresponding CUDA Graph.

- Parity smoke ended with 9 active inter-column edges across 4 live slots and a largest feedback SCC of 2. Held-out loss moved from 0.742573 to 0.000664272 over 105 updates.
- MQAR-256 smoke ended with 9 active inter-column edges across 5 live slots and a largest feedback SCC of 1. Held-out loss moved from 4.3386 to 4.20705 over 70 updates.

## Silicon timing audit

N1X timing uses synchronized forward, cross entropy, backward and fused AdamW at batch 8 with BF16 autocast and FP32 recurrent state. Each row uses seven eager and twelve replay samples after three warmups. P99 is a descriptive sample quantile. Replay excludes capture, data loading, evaluation, topology edits and watched updates.

| Sequence length | Arm | Eager p50 / p99 (ms) | Replay p50 / p99 (ms) | p50 speedup |
|---:|---|---:|---:|---:|
| 32 | axiom v3 unified | 18.088 / 22.051 | 5.274 / 6.421 | 3.43× |
| 32 | neurograph dag | 16.532 / 21.143 | 1.408 / 1.684 | 11.74× |
| 32 | neurograph scc | 75.766 / 91.502 | 6.637 / 8.504 | 11.42× |
| 161 | axiom v3 unified | 18.056 / 18.770 | 4.078 / 5.193 | 4.43× |
| 161 | neurograph dag | 17.993 / 19.509 | 3.953 / 4.266 | 4.55× |
| 161 | neurograph scc | 364.796 / 403.137 | 32.833 / 100.055 | 11.11× |
| 256 | axiom v3 unified | 20.076 / 20.685 | 5.587 / 6.456 | 3.59× |
| 256 | neurograph dag | 19.731 / 21.231 | 5.409 / 6.232 | 3.65× |
| 256 | neurograph scc | 599.777 / 619.104 | 52.134 / 63.761 | 11.50× |

| Task / variant | Wall seconds | Peak CUDA allocated (MiB) | Eager / watch / capture / replay |
|---|---:|---:|---:|
| Parity / SelfOrg | 109.66 | 390.7 | 46 / 24 / 23 / 1130 |
| Parity / Static | 12.64 | 269.9 | 2 / 0 / 1 / 1198 |
| Parity / NoFeedback | 19.04 | 380.6 | 46 / 24 / 23 / 1130 |
| A4 / SelfOrg | 53.55 | 338.2 | 46 / 24 / 23 / 1130 |
| A4 / Static | 12.68 | 233.3 | 2 / 0 / 1 / 1198 |
| A4 / NoFeedback | 18.75 | 328.6 | 46 / 24 / 23 / 1130 |
| MQAR-256 / SelfOrg | 1292.27 | 1048.3 | 194 / 100 / 97 / 4706 |
| MQAR-256 / Static | 204.36 | 716.6 | 2 / 0 / 1 / 4998 |
| MQAR-256 / NoFeedback | 289.65 | 1020.0 | 194 / 100 / 97 / 4706 |
| SpeechCommands-v2 / SelfOrg | 1174.32 | 2407.5 | 261 / 331 / 118 / 15983 |
| SpeechCommands-v2 / Static | 542.92 | 2089.0 | 27 / 0 / 1 / 16548 |
| SpeechCommands-v2 / NoFeedback | 645.23 | 2361.5 | 257 / 331 / 116 / 15987 |
| LunarLander-v3 / SelfOrg | 291.90 | 152.3 | 160 / 82 / 80 / 3862 |
| LunarLander-v3 / Static | 228.44 | 146.3 | 2 / 0 / 1 / 4102 |
| LunarLander-v3 / NoFeedback | 248.68 | 151.6 | 160 / 82 / 80 / 3862 |
| ETTm1-H96 / SelfOrg | 205.69 | 396.1 | 68 / 64 / 31 / 3096 |
| ETTm1-H96 / Static | 39.83 | 291.2 | 8 / 0 / 1 / 3220 |
| ETTm1-H96 / NoFeedback | 48.60 | 381.1 | 66 / 64 / 30 / 3098 |

The timing gate compares eager and cached optimizer updates across a topology edit and two watched updates in FP32 and BF16. The held-out replay check changes weights, indices and topology between batches. See `verification.json` for tolerances, raw errors, runtime versions and GPU samples. Cell wall times include loaders, evaluation and checkpoint writes, and Lunar timing counters reflect the current process after any resume.

The separate 20-second GPU sampling log recorded 300 samples, with observed peaks of 96% device utilization, 8,732 MiB device memory, and 71.4 °C. Samples include display activity and gaps between cells.

The following cells overlapped. Their wall times include shared-device scheduling.

- LunarLander-v3 / NeuroGraph-SelfOrg / full / 0.0003 and MQAR-256 / NeuroGraph-SelfOrg / full / 0.001 overlapped for 6 seconds.
- MQAR-256 / NeuroGraph-SelfOrg / full / 0.001 and LunarLander-v3 / NeuroGraph-Static / full / 0.0003 overlapped for 229 seconds.
- MQAR-256 / NeuroGraph-SelfOrg / full / 0.001 and LunarLander-v3 / NeuroGraph-NoFeedback / full / 0.0003 overlapped for 136 seconds.

The parallel MQAR trial saved epoch 5 before returning to the serial schedule. Stopped the secondary worker at the fifth durable epoch after GPU utilization reached 95% for several consecutive samples.

## Scope and limitations

This is a single-seed matched pilot. The ablations estimate within-seed changes under this recipe and initial graph. They leave training-seed variability, behavior under independently tuned ablation LRs, and acceptance-cycle performance open. The archive comparisons combine architectural differences and the allocation of parameters across active and dormant slots. Backbone MAC counts omit task heads, non-MAC operations and memory traffic.

`AGENTS.md` scope is offline training, simulation and evaluation only. A compiled vehicle runtime, RK3588 latency and resource budgets, hardware fault and recovery testing, and on-vehicle acceptance remain pending.

## Reproduction

From the worktree root inside WSL2, use the archived N1X environment and cached datasets.

```bash
entry=算法/脑区网络研究/runs/neurograph_v1/local.sh
bash "$entry" verify_ng
bash "$entry" run_ng
bash "$entry" report_ng
```

The pilot reuses matching result records and resumes checkpoints under `.cache/neurograph_v1/pilot`. Each cell keeps its training log, source digests and plasticity history alongside the checkpoint.

[Benchmark data](benchmark_summary.json) · [Verification](verification.json) · [Full-size figure](neurograph_v1_results.png)
