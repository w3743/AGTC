# NeuroGraph RK3588 edge runtime

The runtime is a single C++20 header for the NeuroGraph backbone. The offline audit runs native AArch64 code on a pinned WSL2 vCPU and compares it with streaming FP32 PyTorch on CPU. The self-organization experiment trains on the remote RTX 5070 Ti Laptop GPU and replays selected and terminal backbone exports on the same WSL2 CPU. RK3588 board acceptance is pending.

[Runtime](rk3588_runtime.hpp) · [Benchmark](rk3588_bench.cpp) · [Verifier](rk3588_verify.py) · [CPU audit](rk3588_audit.json) · [180-update screen](silicon_cost_summary.json) · [Full-budget trainer](silicon_cost_full.py) · [Full-budget results](silicon_cost_full_summary.json)

<!-- measured-summary-start -->
## C++20 ARM64 runtime verification

The local audit recorded **passed** on pinned WSL2 vCPU 5 with g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0 and CPU PyTorch 2.14.1+cu130. The largest error over 21 local FP32 replay cases was **9.29832458e-06** on Speech-trained. Every local case ran 256 ticks with eight resets, including silence and low-amplitude intervals.

- Heap audit detected **0 C++ / 0 C allocations** for 200,000 calls to step and **0 C++ / 0 C allocations** for the same number of calls to step_and_learn. The positive control detected 3 C++ and 5 C calls. The learner exercised 18 births, 40 edge deaths and 17 column deaths during that audit.
- The dedicated lifecycle replay measured a maximum absolute jump of **0.0** for manual recruitment, **0.0** for automatic recruitment, **0.0** across 3 edge deaths and **0.0** across 1 column deaths. The counterfactual next-tick differences for tested automatic birth and removal were also zero. The rare column and its OUT edge survived with spacing enabled. Both died in the paired no-spacing control. Rare column stability was 64 before return and 158.706146 after reacquisition.
- The synthetic drift MSE went from **0.307566156334** with frozen weights to **0.000355123646922** with online adaptation, a **866×** reduction. The monitored OUT gain multiplier ended at 1.06531715.

### FP32 replay by geometry

Numbers are maximum absolute errors. The trained column uses the existing v3 checkpoint.

| Geometry | Trained v3 | v3 dense | v3 sparse | Modulatory dense | Modulatory sparse |
| --- | ---: | ---: | ---: | ---: | ---: |
| LunarLander | 1.1920929e-06 | 1.1920929e-06 | 7.15255737e-07 | 1.1920929e-06 | 8.34465027e-07 |
| A4 | 8.34465027e-07 | 1.66893005e-06 | 1.1920929e-06 | 1.66893005e-06 | 1.1920929e-06 |
| MQAR | 1.07288361e-06 | 1.43051147e-06 | 1.43051147e-06 | 1.43051147e-06 | 9.53674316e-07 |
| Speech | 9.29832458e-06 | 1.90734863e-06 | 1.43051147e-06 | 1.90734863e-06 | 1.43051147e-06 |

### Original WSL2 fixture timing and static storage

The original v3 sparse fixtures measured **6.5–29.0 µs/tick p50**. The table preserves that run's p50 / p95 / p99 / maximum in microseconds per tick. The refreshed audit measured 4.5–22.7 µs/tick p50 on those v3 sparse fixtures and records the current executable and raw sample digests. WSL exposed no per-core frequency reading. Observed maxima include host scheduling delays.

| Geometry | Mode | Active columns dense / sparse | Dense (us) | Sparse (us) | p50 speedup | MAC reduction | Static bytes (KiB) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| LunarLander | v3 | 4 / 2 | 13.000 / 20.100 / 64.700 / 8438.101 | 6.500 / 6.700 / 7.200 / 248.901 | 2.000x | 50.07% | 271,808 (265.4375) |
| LunarLander | Modulatory | 4 / 2 | 13.100 / 17.400 / 31.400 / 919.600 | 6.500 / 6.800 / 15.700 / 476.100 | 2.015x | 50.08% | 271,808 (265.4375) |
| A4 | v3 | 6 / 3 | 21.200 / 37.701 / 65.100 / 507.301 | 13.000 / 21.300 / 35.100 / 305.401 | 1.631x | 50.02% | 738,112 (720.8125) |
| A4 | Modulatory | 6 / 3 | 30.100 / 49.400 / 89.600 / 767.300 | 15.100 / 15.400 / 29.800 / 957.900 | 1.993x | 50.02% | 738,112 (720.8125) |
| MQAR | v3 | 6 / 3 | 46.400 / 72.300 / 127.000 / 1057.201 | 16.000 / 41.800 / 91.200 / 9352.702 | 2.900x | 50.06% | 1,244,864 (1215.6875) |
| MQAR | Modulatory | 6 / 3 | 46.800 / 80.800 / 192.600 / 10501.002 | 22.700 / 23.700 / 46.100 / 483.500 | 2.062x | 50.06% | 1,244,864 (1215.6875) |
| Speech | v3 | 6 / 3 | 54.800 / 91.000 / 139.000 / 704.400 | 29.000 / 36.600 / 59.400 / 411.700 | 1.890x | 50.42% | 2,114,432 (2064.8750) |
| Speech | Modulatory | 6 / 3 | 75.300 / 133.800 / 325.899 / 6548.197 | 33.800 / 52.000 / 89.100 / 8458.699 | 2.228x | 50.42% | 2,114,432 (2064.8750) |

The default-capacity instance reserves **4,004,864 bytes (3911.000 KiB)**. The LunarLander specialization fits within the nominal 512 KiB L2 capacity. The other three specializations fit within the nominal 3 MiB L3 capacity. The default-capacity instance exceeds that L3 capacity.

## RTX 5070 Ti 180-update screen

14/14 matched pairs were measured. SiliconCostSelfOrg used fewer executed terminal MACs in 8/14 pairs, had lower measured p50 in 2/14, and had lower or equal MACs with improved or equal primary test quality and at least one improvement in 7/14. The cyclic SCC column count fell in 6 pairs and rose in 2. The 180-update budget limits conclusions, especially for A4 and MQAR near chance.

An order-balanced repeat used the same audited binary and vCPU, alternating which policy ran first across pairs. Two 10,000-tick runs per terminal arm gave a pooled 20,000-tick p50. SiliconCost had lower pooled p50 in 7/14 pairs. The change from the first pass shows that the WSL2 latency ranking depends on the sweep. The paired JSON preserves both sweeps and their raw samples.

Each paired cell below is Uniform / SiliconCost. MACs are 10,000-tick means from the native replay. Times are terminal p50 in microseconds per tick. See the paired JSON for exact scores in every stress condition and all p50/p95/p99/max measurements for both snapshots.

| Task | Mode | Seed | Primary terminal score | Active columns | MAC/tick | ARM64 p50 (us) | DAG depth | Cyclic slots |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| Parity | v3 | 0 | 100.0000% / 100.0000% | 6 / 5 | 168,533.8 / 140,896.6 | 16.900 / 19.300 | 3 / 4 | 2 / 2 |
| Parity | v3 | 1 | 100.0000% / 100.0000% | 4 / 6 | 112,143.0 / 168,513.2 | 18.700 / 24.300 | 3 / 3 | 1 / 2 |
| Parity | Modulatory | 0 | 100.0000% / 100.0000% | 5 / 5 | 140,575.5 / 140,375.1 | 16.500 / 23.600 | 2 / 2 | 3 / 1 |
| Parity | Modulatory | 1 | 100.0000% / 100.0000% | 5 / 5 | 140,261.8 / 140,154.8 | 16.200 / 17.300 | 2 / 2 | 1 / 1 |
| A4 | v3 | 0 | 8.3333% / 8.8542% | 4 / 3 | 112,153.3 / 84,415.3 | 12.900 / 14.200 | 3 / 2 | 1 / 2 |
| A4 | v3 | 1 | 6.5104% / 6.2500% | 4 / 4 | 112,459.3 / 112,459.6 | 11.000 / 11.200 | 3 / 3 | 2 / 1 |
| A4 | Modulatory | 0 | 6.2500% / 5.9896% | 3 / 4 | 84,313.0 / 112,154.9 | 14.200 / 18.500 | 2 / 2 | 2 / 0 |
| A4 | Modulatory | 1 | 5.9896% / 5.4688% | 3 / 4 | 84,420.0 / 112,156.0 | 10.400 / 16.600 | 2 / 2 | 2 / 0 |
| MQAR-256 | v3 | 0 | 1.7090% / 1.7660% | 6 / 5 | 292,660.0 / 243,392.0 | 19.800 / 37.400 | 3 / 3 | 1 / 1 |
| MQAR-256 | Modulatory | 0 | 1.6195% / 1.6032% | 4 / 4 | 195,448.0 / 194,856.0 | 23.300 / 17.400 | 2 / 2 | 3 / 0 |
| SpeechCommands-v2 | v3 | 0 | 36.4583% / 35.6771% | 5 / 5 | 415,724.3 / 415,328.3 | 42.500 / 58.200 | 2 / 3 | 1 / 1 |
| SpeechCommands-v2 | Modulatory | 0 | 36.9792% / 38.0208% | 5 / 5 | 415,143.3 / 415,143.3 | 29.300 / 58.400 | 2 / 2 | 0 / 0 |
| ETTm1-H96 | v3 | 0 | 0.4051032 / 0.4055454 | 4 / 3 | 125,372.0 / 94,104.0 | 21.700 / 11.100 | 2 / 2 | 2 / 2 |
| ETTm1-H96 | Modulatory | 0 | 0.4046381 / 0.4045598 | 4 / 4 | 125,140.0 / 125,140.0 | 12.900 / 14.500 | 2 / 2 | 1 / 0 |

Independent CPU FP32 stress replay of the evolved snapshots passed in 52/56 exports. A failed replay leaves cross-runtime numerical equivalence open for that export. Its GPU score and measured CPU time are still recorded.

| Evolved export with FP32 error above the gate | Snapshot | Max absolute error |
| --- | --- | ---: |
| SpeechCommands-v2 v3 seed 0 UniformSelfOrg | terminal | 0.00109705329 |
| SpeechCommands-v2 v3 seed 0 UniformSelfOrg | selected | 0.00109705329 |
| SpeechCommands-v2 v3 seed 0 SiliconCostSelfOrg | terminal | 2.27540731e-05 |
| SpeechCommands-v2 v3 seed 0 SiliconCostSelfOrg | selected | 2.27540731e-05 |

The first MQAR attempt reached a length-32 validation call and failed before producing any trial result. The reported MQAR pairs use corrected length-256 validation. The later script also harmonized the static router MAC estimate with the C++ implementation and reused terminal GPU evaluation when selected and terminal weights were identical. Both arms in each reported pair have the same source hash.

<!-- measured-summary-end -->

![WSL2 streaming latency, MAC reduction, score versus compute, and evolved topologies](rk3588_edge_results.png)

## RTX 5070 Ti full-budget paired comparison

Both arms use the Modulatory Cross-Stream backbone, fixed task dimensions and learning-rate recipe, the same task seed and initial state, and a dedicated deterministic training-data generator. The CPU collection checks initial hashes and sampled batch hashes across the shared prefix. ETTm1-H96 uses the archived 20-epoch ceiling with validation patience 4, so arms may stop after different numbers of updates. Full-budget runs report the measured test scores alongside the requested score targets.

| Task | Width / inner | Seeds | Base LR | Update recipe | Held-out conditions |
| --- | --- | --- | --- | --- | --- |
| Parity | 48 / 96 | 0, 1 | 0.001 | 1,200 updates, batch 128 | L32, L64, L128, L256 |
| A4 | 48 / 96 | 0, 1 | 0.003 | 1,200 updates, batch 128 | L32, L64, L128 |
| MQAR-256 | 72 / 80 | 0 | 0.001 | 20 × 250 updates, batch 64 | L256, L512 |
| ETTm1-H96 | 56 / 80 | 0, 1 | 0.0001 | Up to 20 epochs, batch 64 | Clean and sensor stress, MSE and MAE |
| SpeechCommands-v2 | 72 / 200 | 0 | 0.001 | 25 epochs, 16,575 updates, batch 128 | Clean, 5 dB noise, 25-frame time dropout |

Parity and A4 use the archived masked prefix objective and last-token held-out score, with 4,096 examples per test length. MQAR, ETTm1-H96 and Speech use the full archived hold-outs and cosine LR schedule. Speech uses the v2 allocation of four initially active columns in six slots. Its SiliconCost arm also bars delayed Delta self-loops throughout training. This pair measures the combined effect of the cost policy and edge restriction. Each Speech test condition scores all 11,005 examples. GPU scores include the task encoder and readout.

The selected and terminal exports each contain the NGV3FP32 backbone and its modulation manifest. The ARM64 measurements use the same synthetic feature tape at each width and two 10,000-tick sweeps per snapshot and arm. The order is ABBA or BAAB. Percentiles pool both sweeps. Both benchmarks compile the same runtime with `-O3 -mcpu=cortex-a76 -ffp-contract=off`. Speech uses a separate `Runtime<6, 72, 200, 4, 18>` executable. Executed MACs count the projections, recurrence and routed products. Static RAM is the runtime instance's `sizeof` at the task's fixed capacity.

<!-- full-budget-results-start -->
8/8 pairs measured. 26/32 completed native FP32 replays passed the strict 1e-5 threshold.

Cells are Uniform → SiliconCost. Accuracy is shown in percent. ETT scores are MSE / MAE. Latency is p50 / p95 / p99 in µs/tick. Structural fields give active columns / DAG depth / cyclic SCC slots.

| Task, seed | Export | Test scores | Executed MACs/tick | Columns / depth / cyclic slots | ARM64 latency | FP32 max abs error | Static KiB |
| --- | --- | --- | ---: | --- | --- | --- | ---: |
| Parity, 0 | selected | L32 100.0000% → 100.0000%<br>L64 100.0000% → 100.0000%<br>L128 100.0000% → 100.0000%<br>L256 100.0000% → 100.0000% | 167,831.4080 → 167,831.4080 | 6 / 2 / 2 → 6 / 2 / 2 | 18.100 / 27.900 / 41.800 → 18.200 / 28.000 / 45.300 | 7.1525574e-07 → 7.1525574e-07 | 697.2500 |
| Parity, 0 | terminal | L32 100.0000% → 100.0000%<br>L64 100.0000% → 100.0000%<br>L128 100.0000% → 100.0000%<br>L256 100.0000% → 100.0000% | 167,831.4080 → 167,831.4080 | 6 / 2 / 2 → 6 / 2 / 2 | 19.300 / 44.400 / 58.600 → 19.300 / 28.000 / 42.400 | 7.1525574e-07 → 7.1525574e-07 | 697.2500 |
| Parity, 1 | selected | L32 100.0000% → 100.0000%<br>L64 100.0000% → 100.0000%<br>L128 100.0000% → 100.0000%<br>L256 100.0000% → 100.0000% | 84,206.8768 → 84,206.8768 | 3 / 1 / 0 → 3 / 1 / 0 | 9.800 / 11.900 / 28.300 → 9.800 / 14.400 / 20.000 | 3.5762787e-07 → 3.5762787e-07 | 697.2500 |
| Parity, 1 | terminal | L32 100.0000% → 100.0000%<br>L64 100.0000% → 100.0000%<br>L128 100.0000% → 100.0000%<br>L256 100.0000% → 100.0000% | 84,206.8768 → 84,206.8768 | 3 / 1 / 0 → 3 / 1 / 0 | 9.800 / 10.100 / 22.600 → 9.800 / 14.000 / 26.800 | 3.5762787e-07 → 3.5762787e-07 | 697.2500 |
| A4, 0 | selected | L32 99.1211% → 99.7803%<br>L64 97.5098% → 98.9990%<br>L128 95.1660% → 98.0957% | 168,473.2832 → 140,554.7744 | 6 / 2 / 2 → 5 / 2 / 2 | 19.500 / 28.500 / 57.300 → 16.500 / 46.600 / 52.500 | 1.7106533e-05 → 0.00011581182 | 697.2500 |
| A4, 0 | terminal | L32 98.5107% → 99.7803%<br>L64 97.1680% → 98.9990%<br>L128 93.7500% → 98.0957% | 168,480.3680 → 140,554.7744 | 6 / 2 / 2 → 5 / 2 / 2 | 20.000 / 32.400 / 62.800 → 16.700 / 50.000 / 54.700 | 2.3573637e-05 → 0.00011581182 | 697.2500 |
| A4, 1 | selected | L32 99.9756% → 100.0000%<br>L64 99.8779% → 100.0000%<br>L128 99.7070% → 99.9756% | 168,355.2448 → 140,612.8000 | 6 / 2 / 2 → 5 / 2 / 2 | 9.800 / 12.400 / 34.900 → 8.300 / 11.400 / 25.900 | 2.270937e-05 → 4.4703484e-06 | 697.2500 |
| A4, 1 | terminal | L32 99.9756% → 100.0000%<br>L64 99.8779% → 100.0000%<br>L128 99.7070% → 99.9756% | 168,355.2448 → 140,612.8000 | 6 / 2 / 2 → 5 / 2 / 2 | 9.800 / 10.500 / 19.700 → 8.200 / 9.100 / 16.600 | 2.270937e-05 → 4.4703484e-06 | 697.2500 |
| MQAR-256, 0 | selected | L256 98.3856% → 98.3795%<br>L512 98.3566% → 98.3673% | 244,128.1632 → 243,973.5360 | 5 / 3 / 2 → 5 / 2 / 0 | 36.300 / 58.200 / 105.100 → 31.900 / 49.400 / 86.500 | 1.1920929e-06 → 1.0728836e-06 | 1215.6875 |
| MQAR-256, 0 | terminal | L256 98.3856% → 98.3887%<br>L512 98.3566% → 98.3795% | 244,128.1632 → 243,974.0832 | 5 / 3 / 2 → 5 / 2 / 0 | 37.800 / 62.700 / 130.600 → 37.800 / 59.600 / 110.900 | 1.1920929e-06 → 1.1920929e-06 | 1215.6875 |
| ETTm1-H96, 0 | selected | clean 0.377580 / 0.400395 → 0.377350 / 0.400689<br>sensor_stress 0.491493 / 0.464429 → 0.492499 / 0.465216 | 130,626.3216 → 130,626.3216 | 4 / 2 / 2 → 4 / 2 / 0 | 15.200 / 23.700 / 42.700 → 22.200 / 30.100 / 61.500 | 1.475215e-06 → 8.3446503e-07 | 815.3125 |
| ETTm1-H96, 0 | terminal | clean 0.461611 / 0.433833 → 0.452387 / 0.430805<br>sensor_stress 0.620941 / 0.519692 → 0.612651 / 0.518504 | 130,737.0912 → 130,703.8816 | 4 / 2 / 3 → 4 / 2 / 2 | 15.300 / 17.100 / 34.400 → 15.400 / 16.100 / 33.600 | 2.6226044e-06 → 4.0531158e-06 | 815.3125 |
| ETTm1-H96, 1 | selected | clean 0.399974 / 0.419133 → 0.399968 / 0.419127<br>sensor_stress 0.486867 / 0.466791 → 0.486862 / 0.466787 | 130,347.5248 → 130,347.5248 | 4 / 2 / 1 → 4 / 2 / 0 | 22.100 / 36.000 / 47.100 → 15.200 / 28.100 / 42.000 | 9.5367432e-07 → 1.5571713e-06 | 815.3125 |
| ETTm1-H96, 1 | terminal | clean 0.425792 / 0.433445 → 0.416236 / 0.426647<br>sensor_stress 0.587395 / 0.527906 → 0.561237 / 0.516507 | 130,627.5632 → 130,751.5632 | 4 / 2 / 3 → 4 / 3 / 2 | 15.300 / 22.700 / 42.400 → 14.800 / 22.200 / 34.100 | 9.5367432e-07 → 1.0728836e-06 | 815.3125 |
| SpeechCommands-v2, 0 | selected | clean 92.8214% → 93.4212%<br>noise_5db 38.4098% → 40.5725%<br>time_dropout 59.1549% → 59.6365% | 372,392.0000 → 372,536.0000 | 5 / 2 / 2 → 5 / 2 / 0 | 38.300 / 68.500 / 112.300 → 38.300 / 59.500 / 110.700 | 1.847744e-06 → 1.847744e-06 | 1823.1875 |
| SpeechCommands-v2, 0 | terminal | clean 92.9214% → 93.4484%<br>noise_5db 38.3826% → 39.5729%<br>time_dropout 59.0459% → 59.7547% | 372,392.0000 → 372,536.0000 | 5 / 2 / 2 → 5 / 2 / 0 | 38.900 / 75.800 / 115.800 → 39.400 / 78.700 / 121.300 | 1.9073486e-06 → 2.2053719e-06 | 1823.1875 |

| Task, seed | Actual GPU updates | Selected update | GPU training wall, seconds |
| --- | --- | --- | --- |
| Parity, 0 | 1,200 → 1,200 | 1,200 → 1,200 | 78.578 → 61.952 |
| Parity, 1 | 1,200 → 1,200 | 1,200 → 1,200 | 37.954 → 45.251 |
| A4, 0 | 1,200 → 1,200 | 1,000 → 1,200 | 43.377 → 42.624 |
| A4, 1 | 1,200 → 1,200 | 1,200 → 1,200 | 43.687 → 41.514 |
| MQAR-256, 0 | 5,000 → 5,000 | 5,000 → 4,750 | 1355.677 → 595.299 |
| ETTm1-H96, 0 | 3,228 → 3,228 | 1,076 → 1,076 | 354.797 → 167.127 |
| ETTm1-H96, 1 | 2,690 → 2,690 | 538 → 538 | 246.313 → 162.548 |
| SpeechCommands-v2, 0 | 16,575 → 16,575 | 14,586 → 15,249 | 1718.546 → 404.749 |

SiliconCost lowered terminal executed MACs in 4/8 pairs, measured WSL2 p50 in 3/8, and cyclic slots in 4/8.

![Accuracy and MSE versus ARM64 p50 and executed MACs with seed-0 terminal topologies](rk3588_full_pareto.png)
<!-- full-budget-results-end -->

Parity found no compute advantage across the two matched seeds. The selected A4 checkpoints exceeded 95% at every test length in both arms. Six of the eight A4 exports exceeded the native FP32 stress threshold, which leaves their cross-runtime numerical equivalence open.

In MQAR, both policies exceeded 98% at both test lengths. SiliconCost removed both cyclic slots and shortened the instantaneous critical path by one column. It cut the measured GPU training loop by 56.1%. The selected checkpoint had a lower ARM64 p50, and the terminal comparison tied at 37.8 µs/tick. The MAC reduction was under 0.1%.

ETTm1 stopped at epoch 6 for both seed-0 arms and epoch 5 for both seed-1 arms. The selected forecasts achieved lower clean and sensor-stress errors than their terminal forecasts. At selection, clean MSE changed by less than 0.00024 in either pair, and the latency difference changed sign across seeds. The terminal SiliconCost forecasts reduced both clean and sensor-stress MSE and MAE in both seeds.

Speech completed all 16,575 updates per arm, and the collector matched 75 sampled batch hashes. SiliconCost improved selected clean, 5 dB and time-dropout accuracy by 0.5997, 2.1627 and 0.4816 percentage points. Its GPU training loop took 404.749 s versus 1718.546 s for Uniform. It eliminated the two-slot cycle between Delta slots 0 and 2. Executed MACs increased by 144 per tick at both checkpoints. The selected p50 tied at 38.3 µs/tick, while the terminal p50 rose from 38.9 to 39.4 µs/tick. The Speech row in the Pareto figure uses time-dropout accuracy.

All four Speech exports passed the strict FP32 gate on the 256-tick synthetic backbone tape. Delta slot 4 was active and had no direct self-loop in either arm's exports. The supplemental PyTorch probe perturbed each of its 72 previous-output features by one ULP in both directions over two 32-tick windows. The largest absolute response across both windows fell from 2.1457672e-06 to 9.5367432e-07 at selection and from 1.7881393e-06 to 9.5367432e-07 at the terminal checkpoint. The largest directional gain across all four exports was 544× in Uniform, and the SiliconCost maximum was 192×. These measurements cover the tested directions and cannot isolate the effect of the edge restriction from the cost policy.

## Runtime contract

- Instantiate a runtime in static storage or in a caller-owned aligned arena. The default capacity is 8 columns, width 96, inner width 224, 4 heads and head dimension 24. The audit uses tighter template bounds for installed geometries. Give `load` a span containing one complete little-endian `NGV3FP32` export. A successful load owns its copy of the data. A failed load invalidates the runtime. The loader checks version, tensor names, shapes, types, byte ranges, 32-byte payload offsets, finite coefficients, admissible topology and column kinds.
- Each observation contains `width()` finite FP32 features at the trained feature scale. `step` returns a reference to one width-vector in runtime storage. Reset clears the convolution histories, Delta state, GRU state and one-tick feedback. It preserves weights, learned readout parameters and lifecycle state. The binary covers the backbone boundary. Task encoders, heads, application input validation and vehicle actuation belong to the application.
- The loader packs projections in four-output tiles. AArch64 NEON uses four independent tiles per inner loop when possible. Explicit fused multiply-add accumulates each output in a fixed order. The build uses `-ffp-contract=off` for ordinary expressions. Delta heads apply the soft-floored output norm separately to each read vector. GRU uses PyTorch's reset, update and proposal gate order. Tap-major convolution weights keep the four history reads contiguous.
- Basal edges consume same-tick output in increasing slot order. Apical edges consume the preceding tick and use their own analytical entmax-1.5 simplex. The v3 exporter identifies delayed edges by slot order. With `modulatory_cross_stream=true`, the loader takes compartment membership from `edge_apical_mask`. The isolated PyTorch reference used here marks all cross-stream inter-column bridges apical and one tick delayed. Compatibility evidence covers that declared format and reference. Independent parity against a checkpoint from the running v4 worker remains unverified.
- Structural reachability starts at OUT and traverses positive-admission, nonzero-gain edges. A dormant or structurally disconnected column never runs. A zero-gain edge can remain a simplex competitor because its admission still changes other masses. Its vector product is skipped. Admission-zero and entmax-zero products are skipped. A row with no effective apical product avoids apical arithmetic. Recurrent state advances for structurally reachable columns even when their current OUT mass is zero, so a later nonzero mass can use the updated carry.
- A tick runs each scheduled column at most once. The static column ceiling is the sum of the loaded Delta and GRU MAC counts. Router work is bounded by at most two sorts of at most 9 scores per row and at most 80 possible edge products over the entire graph. The online path adds bounded scans and a fixed finite number of graph-reachability checks. These are operation-count bounds. A wall-clock WCET bound requires RK3588 execution-time and interference evidence.

## Online adaptation

`configure_online` controls opt-in features. `step_and_learn` returns the pre-update prediction and accepts a supervised target in the same feature space. It applies per-coordinate normalized LMS to the diagonal affine output and a bounded local gain multiplier for each participating edge. OUT-edge feedback uses the local output derivative. Inward-edge feedback uses the signed local feature and broadcast error. The method uses no backpropagation. A null or nonfinite target advances inference without an update. Use an instance from one control thread.

MemoryCurve v2 retains \(R=S/(S+d)\) after \(d\) idle observation ticks. Confirmed spaced use applies \(S \gets S[1+3(1-R)^2]\) with a consolidated floor and a cap. Retirement uses low utility together with retention below 0.15 in probation or 0.10 after consolidation. The scheduler ranks candidates by edge utility per estimated edge bytes or column utility per column MACs plus incident edge bytes. It reserves a surviving structural IN-to-OUT path. A smoothstep envelope reaches exactly zero before removal. A recruited slot starts with zero admission, fresh carry and an incremented generation. With lifecycle enabled, later learning ticks ramp its IN and OUT edges. Automatic recruitment additionally requires sustained high target error. The rare-regime fixture compares the same observation tape with spacing enabled and disabled.

Zero-jump tests compare the event tick and, for automatic birth and physical removal, the following tick against a counterfactual with the same input, initial state and zero admission. The synthetic drift target changes the scale and bias of a frozen backbone stream. The drift evidence measures this fixture's adaptation error.

## Compute-cost comparison

Each pair shares the same host, seed, initial model digest, initial topology, fixed LR, optimizer, batch, update budget and sampled data digest. UniformSelfOrg ranks candidates by salience and retires by raw utility. SiliconCostSelfOrg divides candidate salience by \(1 + 0.75\,\Delta D + 3\,S + 0.25\,C_e\). \(\Delta D\) is the exact change in longest path through the same-tick DAG. \(S\) flags an SCC created or enlarged in the full causal graph. \(C_e\) is the edge traffic estimate relative to one instantaneous edge, with a delayed edge charged one additional FP32 vector for feedback storage. The edge costs use 12 bytes per feature for an instantaneous edge and 16 for a delayed edge. Column and edge retirement use the same MemoryCurve policy and normalize SiliconCostSelfOrg utility by relative column MACs plus incident-byte cost or relative edge bytes. Coefficients are fixed experiment settings. The cost function uses topology, arithmetic and byte counts. The topology drawings arrange slots by stream and index for readability.

Training uses the archived task definitions and data splits. The comparison is a fixed-budget screen of 180 optimizer updates per arm. Parity and A4 train on length 32 and test on the last token at length 256 and 128 respectively. MQAR trains and validates at length 256 and tests at 256 and 512. Speech evaluates clean, archived 5 dB noise and 25-frame time dropout. ETTm1-H96 evaluates clean and sensor stress with 10% sensor masking and Gaussian noise with standard deviation 0.25 in normalized space. Evaluation uses 384 deterministic examples per condition. For Speech and ETTm1 the examples are sampled from their designated split. Selection is by validation at updates 60, 120 and 180, with the first checkpoint retained in a tie. Terminal evaluation always uses update 180.

The paired JSON includes both snapshots, every test condition, sample counts, exact source hashes, initial and data digests, graph events, active columns, DAG depth and layer widths, cyclic SCC counts, and C++ timings. The ARM64 timing tape uses fixed synthetic backbone inputs for every export at a given width. The measured MAC count includes projections, Delta matrix operations, convolution and route products. It excludes normalization, nonlinearities and sort. It is an energy proxy. The GPU accuracy and MSE are measured through the original task encoders and heads.

## Speech stress-parity diagnosis

The two unique Speech models in the 180-update screen each contribute a duplicate selected and terminal failure. The original reset schedule is the acceptance tape. With carry reset each tick the maximum errors were 2.65240669e-06 for Uniform and 1.54972076e-06 for SiliconCost. Both passed with resets every 16 ticks and exceeded the threshold with resets every 32 ticks. [Original reset diagnostic](../../../../.cache/neurograph_rk3588_edge/stress_diagnose.json)

The targeted probe fed PyTorch the C++ carry before each tick. This bounded the observed one-step output error on the two tapes at 3.03983688e-06 and 2.07126141e-06. Both models kept the same entmax routing support over all 256 ticks. Replacing the explicit NEON linear FMA with unfused multiplication and addition increased the full-tape errors to 0.00220753253 and 5.89936972e-05. The runtime retains its original inference arithmetic.

At the native error peaks, replacing one C++ transition at a time by its Torch counterpart gives a telescoping sum of signed output changes. Summing their absolute values gives finite-tape bounds of 0.00266537070 for Uniform at tick 186 and 0.000151798129 for SiliconCost at tick 103. PyTorch alone amplified a one-ULP carry perturbation (1.19209290e-07) over 32 ticks into 7.57873058e-05 and 5.76674938e-06, corresponding to directional gains of 635.75× and 48.375× and finite-time log gains of 0.20171 and 0.12122 per tick. These statistics apply to the tested state directions and tapes. [Probe](rk3588_stress_probe.py) · [Current audit](rk3588_audit.json)

The corresponding 32-tick PyTorch autograd rows from initial carry to the peak output feature have L1 norms of 20,952.71 and 804.81. The coordinate derivatives at the perturbed features were +19.87 and +0.887. The observed finite FP32 gains include rounding in subsequent ticks.

Both perturbations were in the previous output of Delta slot 4, features 89 and 90 respectively. Holding just that slot's delayed self-loop input to its unperturbed value reduced both measured perturbation responses to zero. On identical operands from ten sampled ticks, the native FMA router and slot-4 QKV projections matched PyTorch bit for bit. The input RMS normalization differed by up to 4.76837158e-07, and slot-4 query/key L2 normalization already differed at tick 0 by up to 5.96046448e-08. The C++ L2 kernel multiplies by a rounded reciprocal while Torch divides by the norm. Seven combinations of direct L2 division, direct SiLU division and reciprocal multiplication in the RMS mean all left both full-tape errors above the gate. These observations locate arithmetic differences and the feedback path that amplifies them. The refreshed 56-export audit remains at **52/56**. [Isolated operators](../../../../.cache/neurograph_rk3588_edge/speech-stress/operators.json) · [Arithmetic variants](../../../../.cache/neurograph_rk3588_edge/stress-rounding-variants/errors.json)

## Reproduction and board acceptance

- Run the offline verifier from the project using an AArch64 WSL2 Python environment with CPU PyTorch, NumPy, Triton for imports and Matplotlib for the chart. The verifier sets `CUDA_VISIBLE_DEVICES=-1`, calls GCC with the requested Cortex-A76 flags and GNU allocation wrappers, and records the executable, source and raw sample hashes. Add `--stress-exports` with the downloaded screen export directory to repeat the 56 original stress replays. Use `--speech-diagnostic` with the targeted probe's evidence JSON to attach its traces.
- On the authorized Windows host, run `silicon_cost_experiment.py` with Python 3.11 and the archived task data in place. The recorded runs used a serial launcher in `.cache/neurograph_rk3588_edge/remote_entry.py` and a queued launcher in the same cache. The training script checks host and GPU identity before training. Copy `result.json`, `terminal.bin`, and `selected.bin` for each finished arm into one local cache directory arranged by task, mode, seed and arm. Run the verifier with `--collect` pointing to that directory to reproduce local replay, timing, the summary and the figure.
- The first training revision is preserved in `.cache/neurograph_rk3588_edge/silicon_cost_experiment-pilot.py`. Its SHA-256 matches the first-stage trial records.
- On the authorized RTX 5070 Ti host, use the run cache's `full_remote.py` launcher with Python 3.11 and the archived task files. To reproduce Speech alone, pass `--tasks SpeechCommands-v2 --seed 0`. Download each completed arm's `result.json`, `selected.bin` and `terminal.bin` to `.cache/neurograph_rk3588_edge/full-remote-results/<task>/modulatory_cross_stream/<seed>/<arm>/`. On the local ARM64 CPU, pass that results directory to `rk3588_full_replay.py`. The collector uses the audited binary for the first four tasks, builds the Speech benchmark, verifies the exports and writes the compact JSON and figure. [Full-budget collector](rk3588_full_replay.py)
- The supplemental WSL2 checks use `latency_repeat.py`, `stress_diagnose.py`, and `attach_supplemental.py` in the same cache directory. The supplemental checks replay existing exports and reuse the audited benchmark.
- The timing audit uses batch 1, a pinned vCPU, 1,024 warm-up ticks and 10,000 timed ticks per topology. It takes nearest-rank p50, p95 and p99 plus the observed maximum from the raw samples. Timer overhead is recorded without subtracting it. Process CPU time and peak RSS accompany each timing run. The `sizeof` result covers owned static storage. The 512 KiB L2 and 3 MiB L3 comparisons are capacity checks. Actual residency depends on code, stack, live weights, cache mapping and concurrent workloads.
- Onboard delivery scope is the C++20 header and exported FP32 arrays. The first reproducible baseline is the dense fixture on the native WSL2 host. The vehicle control cycle and deadline, required p99 and worst-case budgets, board power and temperature limits, and target workload remain pending. RK3588 hardware latency, jitter under competition and long runs, power, thermal throttling, application fault recovery and vehicle safe-stop acceptance remain pending.

