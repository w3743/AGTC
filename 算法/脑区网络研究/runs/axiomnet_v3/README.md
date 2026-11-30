# AxiomNet v3 on local N1X

**Selected candidate · AxiomV3-Unified.** Both candidates missed strength criteria. The ranking selected the confirmation candidate with that limitation.
The confirmation includes 39 cells. The complete experiment includes 58 new cells with validation sweeps. Each archive comparison uses the published seeds.

## Fair 2-Layer LunarLander-v3 Baseline Verification

All four policies used the same multi-pressure PPO recipe for 1,050,624 transitions per seed and 32 held-out episodes per regime and seed. The archived comparison below uses the original one-layer baselines. This table gives the matched two-layer comparison.

| Policy | Parameters | Nominal | Sensor faults | Heavy wind | Composite |
|---|---:|---:|---:|---:|---:|
| AxiomNet v3 | 62,613 | 208.2964 ± 26.6278 | 22.2254 ± 62.5404 | 53.3848 ± 47.6702 | -4.1791 ± 71.9942 |
| GRU | 66,461 | 195.7201 ± 23.9499 | 29.2429 ± 58.3027 | 50.0510 ± 60.2443 | -30.9276 ± 29.3619 |
| CausalTransformer (RoPE) | 63,733 | 204.3026 ± 6.6839 | 113.4684 ± 24.0036 | 85.5505 ± 29.4420 | 17.8425 ± 14.2975 |
| MambaSSM (2x) | 57,997 | 113.5789 ± 117.6303 | 47.7333 ± 49.6927 | 34.4742 ± 34.6839 | -31.9356 ± 35.3436 |

Mean ± sample SD across training seeds 0, 1 and 2. [Exact seed means and checkpoints](lunar_fair_baselines.json).

[Competition gallery](videos/competition_gallery.html) · [Hopper MP4](videos/hopper_competition.mp4) · [Walker2d MP4](videos/walker2d_competition.mp4) · [LunarLander MP4](videos/lunarlander_competition.mp4) · [Replay manifest](videos/video_manifest.json)

## Results by benchmark

- **Parity.** L256 averaged 100.0000%. v1 measured 49.2432%. v2 measured 50.3255%. best baseline measured 100.0000%. All seeds reached 99% at L256. Across 4 accuracy regimes, v3 led v1 on 4 and tied on 0. Across 4 accuracy regimes, v3 led v2 on 3 and tied on 1. Across 4 accuracy regimes, v3 led best baseline on 1 and tied on 3.
- **A4.** L128 averaged 35.4492%. v1 measured 7.8369%. v2 measured 8.2845%. best baseline measured 52.2542%. The minimum seed accuracy fell below 90% at L128. Across 3 accuracy regimes, v3 led v1 on 3 and tied on 0. Across 3 accuracy regimes, v3 led v2 on 3 and tied on 0. Across 3 accuracy regimes, v3 led best baseline on 0 and tied on 0.
- **Hopper-v5.** clean averaged 839.7432792 return. v1 measured 653.4884265 return. v2 measured 762.0561225 return. best baseline measured 2,327.2553777 return. Across 2 return regimes, v3 led v1 on 1 and tied on 0. Across 2 return regimes, v3 led v2 on 1 and tied on 0. Across 2 return regimes, v3 led best baseline on 0 and tied on 0.
- **Walker2d-v5.** clean averaged 662.4188274 return. v1 measured 603.3401532 return. v2 measured 434.2512130 return. best baseline measured 1,019.8252172 return. Across 2 return regimes, v3 led v1 on 2 and tied on 0. Across 2 return regimes, v3 led v2 on 2 and tied on 0. Across 2 return regimes, v3 led best baseline on 0 and tied on 0.
- **ETTm1-H96.** clean averaged 0.394410 mse. v1 measured 0.422418 mse. v2 measured 0.421110 mse. best baseline measured 0.334038 mse. Across 2 mse regimes, v3 led v1 on 2 and tied on 0. Across 2 mse regimes, v3 led v2 on 2 and tied on 0. Across 2 mse regimes, v3 led best baseline on 0 and tied on 0.
- **LunarLander-v3.** sensor_faults averaged 22.2254250 return. v1 measured 20.3344542 return. v2 measured 35.6758540 return. best baseline measured 65.1265976 return. Across 4 return regimes, v3 led v1 on 4 and tied on 0. Across 4 return regimes, v3 led v2 on 3 and tied on 0. Across 4 return regimes, v3 led best baseline on 2 and tied on 0.
- **RepeatPrevious.** clean averaged 0.9865451 return. v1 measured 0.9865451 return. best baseline measured 0.9813368 return.
- **RepeatFirst.** clean averaged 0.9873366 return. v1 measured 0.9579248 return. best baseline measured 0.9889706 return.
- **MQAR-256.** L512 averaged 99.1516%. v1 measured 99.9858%. v2 measured 99.7991%. best baseline measured 97.8139%. Across 2 accuracy regimes, v3 led v1 on 0 and tied on 0. Across 2 accuracy regimes, v3 led v2 on 0 and tied on 0. Across 2 accuracy regimes, v3 led best baseline on 1 and tied on 0.
- **SpeechCommands-v2.** noise_5db averaged 48.5476%. v1 measured 56.9408%. v2 measured 44.4374%. best baseline measured 56.1230%. Across 3 accuracy regimes, v3 led v1 on 0 and tied on 0. Across 3 accuracy regimes, v3 led v2 on 2 and tied on 0. Across 3 accuracy regimes, v3 led best baseline on 1 and tied on 0.
- **WikiText-2.** L1024 averaged 1.752907 bpb. v1 measured 1.766867 bpb. v2 measured 1.758707 bpb. best baseline measured 1.761185 bpb. Across 3 bpb regimes, v3 led v1 on 3 and tied on 0. Across 3 bpb regimes, v3 led v2 on 3 and tied on 0. Across 3 bpb regimes, v3 led best baseline on 3 and tied on 0.
- **CIFAR-10.** clean averaged 90.3700%. v1 measured 91.2900%. best baseline measured 94.8600%. Across 5 accuracy regimes, v3 led v1 on 2 and tied on 0. Across 5 accuracy regimes, v3 led best baseline on 1 and tied on 0.
- **CIFAR-100.** clean averaged 66.5100%. v1 measured 68.4833%. best baseline measured 74.7100%. Across 5 accuracy regimes, v3 led v1 on 2 and tied on 0. Across 5 accuracy regimes, v3 led best baseline on 3 and tied on 0.

| Task | Regime / metric | Reference | v3 mean | Reached |
|---|---|---:|---:|---|
| Hopper-v5 | clean / return | ≥ 1,500.0000000 | 839.7432792 | No |
| Walker2d-v5 | clean / return | ≥ 900.0000000 | 662.4188274 | No |
| ETTm1-H96 | clean / mse | ≤ 0.390000 | 0.394410 | No |
| ETTm1-H96 | sensor_stress / mse | ≤ 0.541649 | 0.489582 | Yes |
| LunarLander-v3 | sensor_faults / return | ≥ 20.3344542 | 22.2254250 | Yes |
| MQAR-256 | L256 / accuracy | ≥ 99.9000 | 99.1781 | No |
| MQAR-256 | L512 / accuracy | ≥ 99.9000 | 99.1516 | No |
| SpeechCommands-v2 | clean / accuracy | ≥ 95.0000 | 94.7630 | No |
| SpeechCommands-v2 | noise_5db / accuracy | ≥ 57.0000 | 48.5476 | No |
| WikiText-2 | L1024 / bpb | ≤ 1.760000 | 1.752907 | Yes |
| CIFAR-10 | clean / accuracy | ≥ 91.2900 | 90.3700 | No |
| CIFAR-100 | clean / accuracy | ≥ 68.4833 | 66.5100 | No |

## Architecture and v2 forensics

Both candidates apply a four-tap causal depthwise convolution to RMS-normalized inputs, then project signed Q/K/V. L2-normalized queries and keys can point anywhere on the sphere. Negative values survive the value projection. v2 applied SiLU before the split, compressing the negative tails above about −0.278. Its reported speech and recall degradation coincided with that design and several other changes, so the archive cannot isolate the SiLU effect. [v2 implementation](../axiomnet_v2/models_v2.py) · [v2 benchmark](../axiomnet_v2/benchmark_summary.json)

The gates add a learned multiple of detached log1p surprise, measured as the norm of the difference between the value and the pre-retention prediction. Each head has maximum beta 1 + sigmoid(s), initialized at s = −3. The actual beta multiplies that maximum by sigmoid of the beta gate. The update is `M′ = αM + β(v − αMk)kᵀ`, and the read is `M′q`. For a fixed gate pair and unit key k, the matrix transition has eigenvalue α(1 − β) along k and α orthogonal to k. Its magnitude stays at most α. The bound also holds for shorter keys, and describes the frozen coefficients only. Reflection is reachable as a limit when alpha tends to one and beta tends to two. v2's brake and innovation damping prevented that limit at finite surprise and its spike audit measured zero gates below 0.05.

The read uses read × rsqrt(1 + mean(read²)) before a SiLU amplitude gate. The normalization stage preserves zero and has gain at most one. CleanGate uses a 2× SwiGLU expansion. Unified adds a full-width nn.GRU before the matrix, with previous state in both gates and the proposal. Its memory residual has a learned per-channel scale initialized at 0.25. Each Unified block keeps a 1.5× or 2× SwiGLU expansion. The GRU uses FP32 under outer BF16 autocast, fused on contiguous spans, and masks each row's state before an explicit reset. The inference carry per layer is fixed by width and heads. Training saves activations proportional to sequence length.
The comparison measures each parameter-matched block as a whole. Width and block structure both vary.

## Phase 1 · Nine tasks at seed 0

Accuracy is percent. The table shows the complete held-out results at each selected learning rate.

| Task | Regime / metric | CleanGate | Unified |
|---|---|---:|---:|
| Parity | L32 / accuracy | 89.4775 | 100.0000 |
| Parity | L64 / accuracy | 48.5596 | 100.0000 |
| Parity | L128 / accuracy | 49.2188 | 100.0000 |
| Parity | L256 / accuracy | 48.6084 | 100.0000 |
| A4 | L32 / accuracy | 7.7637 | 25.0000 |
| A4 | L64 / accuracy | 9.2041 | 24.6094 |
| A4 | L128 / accuracy | 7.7637 | 25.1709 |
| Hopper-v5 | clean / return | 794.3012489 | 676.9109972 |
| Hopper-v5 | velocity_dropout / return | 611.8273148 | 580.8340265 |
| Walker2d-v5 | clean / return | 625.4090911 | 482.0137242 |
| Walker2d-v5 | velocity_dropout / return | 481.4321532 | 436.3160106 |
| ETTm1-H96 | clean / mse | 0.402959 | 0.402749 |
| ETTm1-H96 | clean / mae | 0.420693 | 0.418334 |
| ETTm1-H96 | sensor_stress / mse | 0.530442 | 0.504487 |
| ETTm1-H96 | sensor_stress / mae | 0.493209 | 0.477961 |
| LunarLander-v3 | nominal / return | 65.2830964 | 236.1736144 |
| LunarLander-v3 | sensor_faults / return | 28.3359335 | 92.5435900 |
| LunarLander-v3 | heavy_wind / return | 38.8204951 | 103.1805565 |
| LunarLander-v3 | composite / return | -2.9543322 | 76.1007830 |
| MQAR-256 | L256 / accuracy | 61.3663 | 98.9227 |
| MQAR-256 | L512 / accuracy | 61.3724 | 98.8785 |
| SpeechCommands-v2 | clean / accuracy | 94.3935 | 94.8841 |
| SpeechCommands-v2 | noise_5db / accuracy | 55.3930 | 46.7424 |
| SpeechCommands-v2 | time_dropout / accuracy | 64.7615 | 60.0000 |
| WikiText-2 | L256 / bpb | 1.789277 | 1.779677 |
| WikiText-2 | L512 / bpb | 1.770865 | 1.761140 |
| WikiText-2 | L1024 / bpb | 1.761389 | 1.751263 |

The selection first minimizes the number of missed strength domains. The cross-domain ranking averages equal-weight task scores measured against v1 seed 0, using predeclared practical scales and clipping each scaled improvement to ±3. Longest tracking lengths and LunarLander sensor faults have higher weights within their task. Remaining ties use cumulative shortfall, then the simpler model. The JSON records the scoring weights and all validation and held-out trials.

| Candidate | Cross-domain score | Strength domains missed |
|---|---:|---|
| AxiomV3-CleanGate | -0.27170 | MQAR-256, SpeechCommands-v2, WikiText-2 |
| AxiomV3-Unified | 0.16822 | MQAR-256, SpeechCommands-v2 |

| Task | LR · CleanGate | LR · Unified |
|---|---:|---:|
| Parity | 0.001 | 0.001 |
| A4 | 0.001 | 0.003 |
| Hopper-v5 | 0.0003 | 0.0003 |
| Walker2d-v5 | 0.0003 | 0.0003 |
| ETTm1-H96 | 0.0001 | 0.0001 |
| LunarLander-v3 | 0.0003 | 0.0003 |
| MQAR-256 | 0.001 | 0.001 |
| SpeechCommands-v2 | 0.001 | 0.001 |
| WikiText-2 | 0.003 | 0.003 |

The learned beta ceilings at the selected tracking checkpoints constrain the maximum possible write gain. Actual token-level gain also depends on the beta gate.

| Task | CleanGate head range | Unified head range |
|---|---:|---:|
| Parity | 1.048654–1.122553 | 1.048553–1.059820 |
| A4 | 1.043076–1.127645 | 1.046991–1.116063 |

The largest AxiomV3-CleanGate parity ceiling was 1.122553. For a unit key this bounds the magnitude of any negative frozen key eigenvalue by 0.122553, far from a reflection.

The largest AxiomV3-Unified parity ceiling was 1.059820. For a unit key this bounds the magnitude of any negative frozen key eigenvalue by 0.059820, far from a reflection.

The winner reached 25.1709% in seed 0 and 35.4492% across three seeds on A4 L128. The 90% confirmation gate kept S5 out of Phase 2.

## Phase 2 · Three seeds

Values show mean ± sample SD [seed 0, seed 1, seed 2]. Accuracy is in percent. Each baseline represents the strongest published three-seed mean for that row. Dashes mark absent comparable archives. v2 published no POPGym or CIFAR confirmation. The archived S5 pilot used a different budget.

| Task | Regime / metric | v1 | v2 | v3 | Best published baseline |
|---|---|---|---|---|---|
| Parity | L32 / accuracy | 48.9665 ± 0.6750 [48.1934, 49.2676, 49.4385] | 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] | 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] | GRU 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] |
| Parity | L64 / accuracy | 50.0326 ± 0.8938 [49.2920, 49.7803, 51.0254] | 84.6273 ± 5.4658 [78.3936, 86.8896, 88.5986] | 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] | GRU 99.9919 ± 0.0141 [99.9756, 100.0000, 100.0000] |
| Parity | L128 / accuracy | 48.8444 ± 0.3697 [48.6816, 48.5840, 49.2676] | 51.2370 ± 0.2033 [51.0742, 51.1719, 51.4648] | 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] | GRU 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] |
| Parity | L256 / accuracy | 49.2432 ± 0.3444 [49.1943, 48.9258, 49.6094] | 50.3255 ± 0.3315 [50.1221, 50.7080, 50.1465] | 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] | GRU 100.0000 ± 0.0000 [100.0000, 100.0000, 100.0000] |
| A4 | L32 / accuracy | 7.5358 ± 0.2188 [7.7881, 7.3975, 7.4219] | 8.6589 ± 0.2033 [8.4961, 8.8867, 8.5938] | 46.5332 ± 36.4961 [25.0000, 88.6719, 25.9277] | GRU 52.8076 ± 41.0763 [100.0000, 33.3252, 25.0977] |
| A4 | L64 / accuracy | 8.9355 ± 0.5631 [8.7402, 8.4961, 9.5703] | 8.9030 ± 0.6442 [9.6436, 8.4717, 8.5938] | 41.6829 ± 29.3611 [24.6094, 75.5859, 24.8535] | GRU 52.2054 ± 41.5651 [100.0000, 32.1045, 24.5117] |
| A4 | L128 / accuracy | 7.8369 ± 0.1485 [7.6660, 7.9102, 7.9346] | 8.2845 ± 0.3251 [7.9102, 8.4961, 8.4473] | 35.4492 ± 18.1845 [25.1709, 56.4453, 24.7314] | GRU 52.2542 ± 41.4911 [100.0000, 31.8115, 24.9512] |
| Hopper-v5 | clean / return | 653.4884265 ± 311.9993833 [553.6039344, 403.6625433, 1,003.1988018] | 762.0561225 ± 57.0948333 [707.2539473, 757.7182565, 821.1961638] | 839.7432792 ± 498.0423546 [676.9109972, 1,398.8208306, 443.4980100] | GRU 2,327.2553777 ± 1,423.0619940 [3,234.2359891, 3,060.4179559, 687.1121882] |
| Hopper-v5 | velocity_dropout / return | 563.8195121 ± 218.8879635 [479.2140690, 399.8617676, 812.3826996] | 673.5490786 ± 41.0530216 [654.6972213, 645.3079635, 720.6420511] | 520.1369970 ± 96.5508009 [580.8340265, 570.7758894, 408.8010752] | GRU 2,204.8077045 ± 1,313.7929669 [3,030.9131818, 2,893.6688759, 689.8410557] |
| Walker2d-v5 | clean / return | 603.3401532 ± 75.4864337 [617.2259747, 670.9196528, 521.8748320] | 434.2512130 ± 36.9347613 [447.6788763, 462.5937644, 392.4809984] | 662.4188274 ± 223.0083175 [482.0137242, 911.7540555, 593.4887027] | GRU 1,019.8252172 ± 266.4053168 [1,070.2075980, 1,257.4419502, 731.8261033] |
| Walker2d-v5 | velocity_dropout / return | 577.8645635 ± 99.3801035 [605.7711860, 660.3079343, 467.5145704] | 438.9352158 ± 33.2574109 [474.1564158, 434.5781317, 408.0710999] | 598.6406222 ± 173.7651559 [436.3160106, 781.9419008, 577.6639551] | GRU 813.7088752 ± 72.3919985 [869.2655940, 731.8408707, 840.0201607] |
| ETTm1-H96 | clean / mse | 0.422418 ± 0.005103 [0.416528, 0.425514, 0.425213] | 0.421110 ± 0.009777 [0.411675, 0.431197, 0.420459] | 0.394410 ± 0.010341 [0.402749, 0.382839, 0.397641] | PatchTST 0.334038 ± 0.004241 [0.337990, 0.329558, 0.334566] |
| ETTm1-H96 | clean / mae | 0.430998 ± 0.002030 [0.429722, 0.429932, 0.433339] | 0.430886 ± 0.003416 [0.426995, 0.433387, 0.432278] | 0.413924 ± 0.006249 [0.418334, 0.406773, 0.416666] | DLinear 0.371957 ± 0.001794 [0.370258, 0.371779, 0.373833] |
| ETTm1-H96 | sensor_stress / mse | 0.541649 ± 0.011032 [0.529074, 0.546166, 0.549705] | 0.530721 ± 0.005972 [0.525221, 0.529868, 0.537073] | 0.489582 ± 0.013067 [0.504487, 0.480099, 0.484161] | PatchTST 0.422931 ± 0.003184 [0.425904, 0.419571, 0.423316] |
| ETTm1-H96 | sensor_stress / mae | 0.498586 ± 0.003612 [0.494455, 0.501146, 0.500156] | 0.491657 ± 0.004818 [0.490218, 0.487722, 0.497030] | 0.468218 ± 0.008632 [0.477961, 0.461526, 0.465169] | DLinear 0.425346 ± 0.002630 [0.423379, 0.424325, 0.428333] |
| LunarLander-v3 | nominal / return | 192.2519883 ± 13.4885446 [205.1830001, 193.3052945, 178.2676702] | 75.0069573 ± 54.4472146 [44.2109550, 42.9370339, 137.8728830] | 208.2963699 ± 26.6277965 [236.1736144, 205.5909118, 183.1245835] | CausalTransformer 103.6428856 ± 46.9043060 [113.1615177, 52.7093273, 145.0578119] |
| LunarLander-v3 | sensor_faults / return | 20.3344542 ± 14.0882968 [29.3943802, 4.1032770, 27.5057054] | 35.6758540 ± 9.3355151 [46.1484835, 28.2271051, 32.6519733] | 22.2254250 ± 62.5403559 [92.5435900, -27.1748961, 1.3075811] | MambaSSM 65.1265976 ± 45.4488255 [72.1003615, 106.6854780, 16.5939533] |
| LunarLander-v3 | heavy_wind / return | 51.9148009 ± 47.7290641 [90.7362354, 66.3823323, -1.3741650] | 20.4792566 ± 43.4373806 [-12.2008360, 3.8676005, 69.7710054] | 53.3847546 ± 47.6701877 [103.1805565, 48.8026203, 8.1710869] | CausalTransformer 56.4206942 ± 32.6052056 [92.2522095, 48.5137486, 28.4961245] |
| LunarLander-v3 | composite / return | -20.8432983 ± 31.9667053 [15.6877029, -43.6897061, -34.5278917] | -13.5870627 ± 22.9883918 [-37.1439954, -12.4043195, 8.7871269] | -4.1790923 ± 71.9942392 [76.1007830, -25.6233967, -63.0146631] | CausalTransformer -15.8854411 ± 39.6712553 [9.3278180, 4.6293299, -61.6134712] |
| RepeatPrevious | clean / return | 0.9865451 ± 0.0104438 [0.9856771, 0.9973958, 0.9765625] | — | 0.9865451 ± 0.0086697 [0.9908854, 0.9921875, 0.9765625] | CausalTransformer 0.9813368 ± 0.0078486 [0.9739583, 0.9895833, 0.9804688] |
| RepeatFirst | clean / return | 0.9579248 ± 0.0135545 [0.9436275, 0.9595588, 0.9705882] | — | 0.9873366 ± 0.0060452 [0.9914216, 0.9803922, 0.9901961] | GRU 0.9889706 ± 0.0064847 [0.9816176, 0.9938725, 0.9914216] |
| MQAR-256 | L256 / accuracy | 99.9863 ± 0.0146 [99.9939, 99.9695, 99.9954] | 99.7889 ± 0.1123 [99.7726, 99.9084, 99.6857] | 99.1781 ± 0.6578 [98.9227, 98.6862, 99.9252] | CausalTransformer 99.9990 ± 0.0018 [100.0000, 100.0000, 99.9969] |
| MQAR-256 | L512 / accuracy | 99.9858 ± 0.0078 [99.9924, 99.9771, 99.9878] | 99.7991 ± 0.0957 [99.7894, 99.8993, 99.7086] | 99.1516 ± 0.6810 [98.8785, 98.6496, 99.9268] | CausalTransformer 97.8139 ± 0.7922 [97.7676, 97.0459, 98.6282] |
| SpeechCommands-v2 | clean / accuracy | 95.1567 ± 0.1048 [95.2658, 95.1477, 95.0568] | 94.7388 ± 0.0454 [94.7388, 94.7842, 94.6933] | 94.7630 ± 0.1513 [94.8841, 94.8114, 94.5934] | CausalTransformer 94.7569 ± 0.2368 [94.5116, 94.7751, 94.9841] |
| SpeechCommands-v2 | noise_5db / accuracy | 56.9408 ± 2.6009 [54.4025, 59.6002, 56.8196] | 44.4374 ± 3.7709 [45.6156, 47.4784, 40.2181] | 48.5476 ± 2.2042 [46.7424, 51.0041, 47.8964] | CausalTransformer 56.1230 ± 1.3986 [57.6011, 55.9473, 54.8205] |
| SpeechCommands-v2 | time_dropout / accuracy | 63.8710 ± 1.0977 [63.7256, 65.0341, 62.8532] | 62.5504 ± 0.4911 [62.2899, 63.1168, 62.2444] | 60.4210 ± 0.4929 [60.0000, 60.2999, 60.9632] | CausalTransformer 61.6992 ± 1.2177 [60.4907, 62.9259, 61.6811] |
| WikiText-2 | L256 / bpb | 1.792783 ± 0.006136 [1.787762, 1.790964, 1.799624] | 1.785735 ± 0.005612 [1.782591, 1.792215, 1.782400] | 1.780563 ± 0.005351 [1.779677, 1.775710, 1.786301] | MambaSSM 1.786176 ± 0.004826 [1.786643, 1.781133, 1.790752] |
| WikiText-2 | L512 / bpb | 1.775707 ± 0.006582 [1.770432, 1.773606, 1.783082] | 1.767934 ± 0.006473 [1.764073, 1.775407, 1.764322] | 1.762391 ± 0.005714 [1.761140, 1.757406, 1.768627] | MambaSSM 1.769465 ± 0.005204 [1.770142, 1.763956, 1.774298] |
| WikiText-2 | L1024 / bpb | 1.766867 ± 0.006524 [1.761719, 1.764678, 1.774204] | 1.758707 ± 0.006722 [1.754572, 1.766463, 1.755086] | 1.752907 ± 0.005946 [1.751263, 1.747955, 1.759502] | MambaSSM 1.761185 ± 0.005553 [1.761950, 1.755289, 1.766315] |
| CIFAR-10 | clean / accuracy | 91.2900 ± 0.0300 [91.2600, 91.2900, 91.3200] | — | 90.3700 ± 0.3200 [90.6900, 90.3700, 90.0500] | ResNet 94.8600 ± 0.1931 [94.8200, 94.6900, 95.0700] |
| CIFAR-10 | gaussian / accuracy | 18.3867 ± 1.2299 [19.8000, 17.5600, 17.8000] | — | 26.5867 ± 3.4154 [30.3300, 23.6400, 25.7900] | ViT 24.3133 ± 4.0738 [21.6200, 29.0000, 22.3200] |
| CIFAR-10 | cutout / accuracy | 76.4367 ± 0.4496 [76.3300, 76.9300, 76.0500] | — | 74.3267 ± 0.3301 [74.4200, 74.6000, 73.9600] | ResNet 83.1400 ± 0.6655 [83.8200, 83.1100, 82.4900] |
| CIFAR-10 | motion / accuracy | 46.5733 ± 3.0902 [43.0800, 47.6900, 48.9500] | — | 46.0333 ± 2.3136 [43.9800, 45.5800, 48.5400] | ViT 47.0300 ± 1.0713 [46.1700, 46.6900, 48.2300] |
| CIFAR-10 | box / accuracy | 28.1633 ± 2.0024 [25.8800, 29.6200, 28.9900] | — | 31.5733 ± 1.4629 [30.8100, 30.6500, 33.2600] | ViT 32.5833 ± 0.4271 [32.1000, 32.7400, 32.9100] |
| CIFAR-100 | clean / accuracy | 68.4833 ± 0.4579 [68.2600, 69.0100, 68.1800] | — | 66.5100 ± 0.5367 [67.1200, 66.1100, 66.3000] | ResNet 74.7100 ± 0.4612 [74.9300, 75.0200, 74.1800] |
| CIFAR-100 | gaussian / accuracy | 5.4833 ± 0.0603 [5.4900, 5.4200, 5.5400] | — | 5.8767 ± 0.6397 [6.3900, 5.1600, 6.0800] | ViT 5.5667 ± 0.6558 [6.2800, 5.4300, 4.9900] |
| CIFAR-100 | cutout / accuracy | 48.1767 ± 0.4693 [47.6400, 48.5100, 48.3800] | — | 44.4100 ± 0.4838 [44.9600, 44.2200, 44.0500] | ResNet 54.4667 ± 1.4925 [53.6200, 56.1900, 53.5900] |
| CIFAR-100 | motion / accuracy | 24.2567 ± 0.4466 [24.6800, 24.3000, 23.7900] | — | 23.6233 ± 0.3258 [23.7700, 23.2500, 23.8500] | ViT 23.3467 ± 0.7295 [23.1300, 24.1600, 22.7500] |
| CIFAR-100 | box / accuracy | 16.4400 ± 0.7410 [16.9500, 15.5900, 16.7800] | — | 16.4967 ± 0.5343 [15.8800, 16.8200, 16.7900] | ViT 16.0967 ± 0.7778 [16.0200, 16.9100, 15.3600] |

### LunarLander gate response

The paired delta compares the corrupted observation with its clean counterpart at the same pre-step recurrent state. Strict clean excludes every injected fault. Each count pools layers and heads. The audit records the response of the learned gates to the archived fault protocol.

| Seed | Spike steps | Spike heads with β < 0.05 (%) | Mean spike β | Paired Δβ | Mean clean β |
|---:|---:|---:|---:|---:|---:|
| 0 | 1,717 | 0.0000 | 0.56145 | -0.02759 | 0.58875 |
| 1 | 1,187 | 0.0000 | 0.55502 | -0.04948 | 0.59769 |
| 2 | 1,717 | 0.0000 | 0.58476 | -0.03638 | 0.60808 |

## FP32 parity and host cost

The Triton recurrence was bitwise identical on N1X across the tested CUDA stream splits and reset schedules given the same projections. Full blocks allow 1e-5 absolute error across batch and chunk shapes. The JSON includes forward, gradient and state errors, graph replay and raw CPU latency samples.

WSL torch eager FP32 CPU inference, one thread, batch 1, 5 warmups and 40 calls.
Dense and convolution products, both GRU affine transforms, three delta matrix products. Elementwise operations, bias additions and lookups excluded.

| Task | Candidate | Params | Width / FFN | MACs per task input | Carry scalars | CPU p50 / p95 µs |
|---|---|---:|---:|---:|---:|---:|
| Parity | AxiomV3-CleanGate | 162,142 | 60 / 120 | 5,510,400 | 4,320 | 4113.9 / 5956.4 |
| Parity | AxiomV3-Unified | 161,218 | 48 / 96 | 5,311,488 | 3,072 | 6989.2 / 8152.8 |
| A4 | AxiomV3-CleanGate | 163,352 | 60 / 120 | 5,529,600 | 4,320 | 4180.6 / 5810.8 |
| A4 | AxiomV3-Unified | 162,188 | 48 / 96 | 5,326,848 | 3,072 | 7477.4 / 9659.3 |
| Hopper-v5 | AxiomV3-CleanGate | 71,559 | 56 / 112 | 75,880 | 1,904 | 441.4 / 628.2 |
| Hopper-v5 | AxiomV3-Unified | 74,399 | 48 / 72 | 76,752 | 1,536 | 545.2 / 620.0 |
| Walker2d-v5 | AxiomV3-CleanGate | 72,069 | 56 / 112 | 76,384 | 1,904 | 458.9 / 937.2 |
| Walker2d-v5 | AxiomV3-Unified | 74,837 | 48 / 72 | 77,184 | 1,536 | 562.0 / 606.4 |
| ETTm1-H96 | AxiomV3-CleanGate | 194,245 | 64 / 128 | 18,926,592 | 4,864 | 11918.8 / 20290.5 |
| ETTm1-H96 | AxiomV3-Unified | 209,669 | 56 / 84 | 19,966,464 | 4,032 | 19551.1 / 24026.4 |
| LunarLander-v3 | AxiomV3-CleanGate | 61,717 | 52 / 104 | 65,468 | 1,664 | 436.2 / 805.6 |
| LunarLander-v3 | AxiomV3-Unified | 62,613 | 44 / 66 | 64,548 | 1,320 | 531.0 / 761.7 |
| RepeatPrevious | AxiomV3-CleanGate | 61,561 | 52 / 104 | 65,260 | 1,664 | 475.5 / 841.4 |
| RepeatPrevious | AxiomV3-Unified | 62,481 | 44 / 66 | 64,372 | 1,320 | 561.2 / 700.4 |
| RepeatFirst | AxiomV3-CleanGate | 61,561 | 52 / 104 | 65,260 | 1,664 | 430.0 / 759.2 |
| RepeatFirst | AxiomV3-Unified | 62,481 | 44 / 66 | 64,372 | 1,320 | 526.5 / 560.2 |
| MQAR-256 | AxiomV3-CleanGate | 301,664 | 80 / 160 | 79,298,560 | 7,360 | 31225.0 / 36541.3 |
| MQAR-256 | AxiomV3-Unified | 296,656 | 64 / 128 | 76,283,904 | 5,120 | 53090.1 / 60814.3 |
| SpeechCommands-v2 | AxiomV3-CleanGate | 455,815 | 100 / 200 | 48,954,700 | 11,200 | 13435.4 / 16209.8 |
| SpeechCommands-v2 | AxiomV3-Unified | 450,435 | 80 / 160 | 47,082,160 | 7,680 | 23877.7 / 27083.4 |
| WikiText-2 | AxiomV3-CleanGate | 1,461,952 | 144 / 288 | 376,160,256 | 18,144 | 53302.6 / 64755.7 |
| WikiText-2 | AxiomV3-Unified | 1,552,456 | 120 / 240 | 395,857,920 | 13,680 | 106938.1 / 128467.1 |
| CIFAR-10 | AxiomV3-CleanGate | 1,564,026 | 152 / 304 | 102,554,096 | 20,064 | 15603.5 / 19695.5 |
| CIFAR-10 | AxiomV3-Unified | 1,562,874 | 128 / 192 | 101,254,400 | 15,360 | 29369.3 / 37301.4 |
| CIFAR-100 | AxiomV3-CleanGate | 1,577,796 | 152 / 304 | 102,567,776 | 20,064 | 15210.7 / 16849.5 |
| CIFAR-100 | AxiomV3-Unified | 1,574,484 | 128 / 192 | 101,265,920 | 15,360 | 28902.4 / 35277.0 |
| S5-v2 | AxiomV3-CleanGate | 176,420 | 60 / 120 | 5,736,960 | 4,320 | 4262.7 / 6183.9 |
| S5-v2 | AxiomV3-Unified | 172,664 | 48 / 96 | 5,492,736 | 3,072 | 7129.6 / 8938.4 |

## Protocol and reproduction

- Parity and A4 reuse the v2 prefix-product protocol and test streams, 1,200 updates and 4,096 held-out examples per length. The highest validation L32 accuracy selects each candidate's learning rate. ETTm1 chooses the lowest validation MSE from 0.0001, 0.0005 and 0.001 before full training.
- PPO, the RevIN forecast protocol, train/test inputs, corruption seeds, and CIFAR's 200-epoch recipe come from the public suite. Reset-aware single-step CUDA graph replay applies to public RL policies. LunarLander reuses the archived 513-update multi-pressure PPO and 32 test episodes per regime with Guard disabled.
- MQAR and Speech use 0.001, WikiText uses 0.003, and the public recipe supplies the RL and vision learning rates. The winner reuses all nine full Phase 1 seed-0 cells. The eleven benchmark groups cover thirteen task names because POPGym and CIFAR each contain two tasks. Selection used seed 0, so the three-seed aggregate includes the selection seed.
- Small budgets use widths divisible by the published head count when an eight-aligned width misses the preferred 5% band. Exact budgets and deviations are recorded in the audit.

Run in the WSL checkout with the existing verified public suite cache and environment.

```bash
suite="算法/脑区网络研究/runs/axiomnet_v3"
bash "$suite/local.sh" run_v3 drive --workers 3
bash "$suite/local.sh" report_v3 --validate-only
```

**RK3588 C++20 target-compiled runtime and real-board validation remain pending.** This experiment runs offline PyTorch on local N1X. RK3588 control deadlines, worst-case latency, thermal behavior, power and resource limits require target measurements.

[Benchmark records](benchmark_summary.json) · [Cost and parity audit](cost_audit.json) · [Comparison figure](axiomnet_v3_results.png)
