# EdgeSelfGen v1

Synthetic vehicle research. Stage 0 ran on an RTX 5070 Ti Laptop GPU. The live C++20 learner ran on the x86_64 desktop host and WSL2 ARM64. **RK3588 real-board validation is pending.**

EdgeSelfGen reached 100.00 ± 0.00% 512-tick recall on unseen vehicles, 3.704 ± 0.097 cm lateral RMSE and 0.0156 ± 0.0010 slip RMSE. Nonvisual recall with mid-fault writes averaged 100.0% in glare, 97.5% in mud, and 100.0% during frozen camera frames.

Matched nominal return changed recall, offset and slip by 0.00 ± 0.00 pp, 0.000 ± 0.000 cm and 0.0000 ± 0.0000. Earlier-rule return changed them by 0.00 ± 0.00 pp, 1.486 ± 0.683 cm and 0.0067 ± 0.0234. The strict double dissociation held in 0 of 3 seeds.

![Timescales, learning curves, lesions and CPU timing](edge_online_selfgen_v1_results.png)

## Gate

Single-frame raw LiDAR RMSE was 12.75 cm. Causal confidence-weighted history plus odometry reached 2.86 cm, a 77.6% reduction. Charge-only, heat-only and compound rules scored 66.6%, 80.0%, and 99.8% safety F1. The anti-shortcut stress probe found the specified heavy-drag, low-SoC, failed-camera combination in all 32 holdout episodes and zero Stage-0 training episodes.

| Camera failure | Query-frame accuracy | Camera-only accuracy | Verified in-fault events |
| --- | --- | --- | --- |
| Glare | 8.59% | 5.47% | 768 |
| Mud | 5.08% | 6.25% | 768 |
| Frozen frame | 4.30% | 8.59% | 768 |

Chance is 6.25%. Each classifier used 256 fitting and 128 held-out episodes per fault. Camera inputs remained nonzero and frozen spans lasted 60–180 ticks. Recall labels and fault flags were available to the audit. The model received raw sensor values and the query address, with camera reliability inferred through the learned full-input write gate.

All 12 actual growth snapshots had exactly 0.0 maximum output jump in CPU PyTorch and C++20. Growth adds zero-weight edges and subsequent gradients can update them. CPU fixtures compare PyTorch step and an independent NumPy mirror of online feedback against compiled C++20 on 1,152 ticks, including local head and projection weight snapshots. Cross-platform fixture differences were at most 4.77e-07.

| Model | Budgeted active forward MAC | Step max |err| | Online output max |err| | Online weights max |err| |
| --- | --- | --- | --- | --- |
| EdgeSelfGen | 9816 | 2.24e-07 | 5.96e-07 | 3.58e-07 |
| StaticSparse | 9816 | 2.98e-07 | 9.54e-07 | 9.54e-07 |
| Blind-Gated MambaSSM | 9792 | 5.96e-08 | 7.15e-07 | 4.77e-07 |
| CausalTransformer | 9840 | 4.17e-07 | 9.54e-07 | 1.04e-07 |

The tabulated kernel MAC counts cover the maximum populated context, sparse-drive edges and selected-query heads. Actual work depends on residency, routed neighbors and KV history. Scalar control, transcendental functions and plastic updates are timed separately from the kernel MAC calculation.

## Training and holdout protocol

Seeds 0, 1 and 2 ran serially with PyTorch 2.14.1+cu130 and CUDA 13.0. Each architecture used 4,000 AdamW steps, 1,536 training episodes per seed and batch 9. Peak allocator reservation was 1.70 GiB. The memory loss covers both post-event auxiliary samples and explicit 512-tick queries. A quarter of full-length updates concatenate two windows for overwrite training. EdgeSelfGen grows from 25% to 100% through the first half and uses fixed topology during the second half. StaticSparse starts with the full fixed random topology.

The simulated control loop runs at 20 Hz. LiDAR values are held between 5 Hz sweeps and foliage patches occlude wall sectors for 10–24 ticks. Each 576-tick episode contains two independently drawn 16-class addresses. A five-tick write waveform precedes query by 256 or 512 ticks. External queries carry the stream address. The safety target combines low SoC with a thermal or large-slip condition. Four held-out vehicle IDs shift LiDAR calibration and lateral dynamics. Severe drag represents extrapolation. The glare + slope + low-SoC holdout combines individually observed conditions whose joint pairing was excluded from Stage 0.

EdgeSelfGen uses one pool of 48-dimensional columns, with full-frame sigmoid write gates and end-to-end sigmoid(α) retention. An entropy difference H(m|x) − H(m) encourages routing specialization and an EMA counterbalances concentration. Intra- and inter-column edges couple projected drives before the diagonal state update. All four tasks read from the same evolving states. The C++ implementation caches their sum. The compact Mamba baseline uses input-dependent diagonal discretization and gating. The Transformer uses two-head causal attention over a 520-tick KV ring and learned age slopes.

## Stage 0 held-out performance

Each cohort contains 192 episodes per seed. Tables report 3-seed mean ± sample SD.

| Cohort | Delay (ticks) | Model | Recall % | Offset RMSE cm | Slip RMSE | Safety acc % | Safety F1 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Seen vehicles | 512 | EdgeSelfGen | 99.91 ± 0.15 | 3.341 ± 0.114 | 0.0160 ± 0.0009 | 99.97 ± 0.03 | 99.95 ± 0.05 |
| Seen vehicles | 512 | StaticSparse | 99.83 ± 0.15 | 3.359 ± 0.168 | 0.0151 ± 0.0003 | 99.92 ± 0.13 | 99.89 ± 0.20 |
| Seen vehicles | 512 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.408 ± 0.030 | 0.0114 ± 0.0002 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Seen vehicles | 512 | CausalTransformer | 44.01 ± 15.34 | 3.806 ± 0.221 | 0.0275 ± 0.0002 | 99.99 ± 0.00 | 99.98 ± 0.01 |
| Unseen vehicles | 512 | EdgeSelfGen | 100.00 ± 0.00 | 3.704 ± 0.097 | 0.0156 ± 0.0010 | 99.96 ± 0.04 | 99.93 ± 0.06 |
| Unseen vehicles | 512 | StaticSparse | 100.00 ± 0.00 | 3.767 ± 0.112 | 0.0153 ± 0.0002 | 99.96 ± 0.07 | 99.94 ± 0.10 |
| Unseen vehicles | 512 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.820 ± 0.068 | 0.0115 ± 0.0002 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Unseen vehicles | 512 | CausalTransformer | 43.75 ± 15.16 | 4.025 ± 0.096 | 0.0276 ± 0.0005 | 99.99 ± 0.01 | 99.98 ± 0.02 |
| Glare + nonvisual | 512 | EdgeSelfGen | 100.00 ± 0.00 | 3.598 ± 0.077 | 0.0142 ± 0.0007 | 99.97 ± 0.02 | 99.95 ± 0.03 |
| Glare + nonvisual | 512 | StaticSparse | 100.00 ± 0.00 | 3.706 ± 0.138 | 0.0141 ± 0.0003 | 99.99 ± 0.02 | 99.98 ± 0.03 |
| Glare + nonvisual | 512 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.896 ± 0.145 | 0.0116 ± 0.0003 | 100.00 ± 0.00 | 100.00 ± 0.01 |
| Glare + nonvisual | 512 | CausalTransformer | 47.74 ± 9.35 | 4.049 ± 0.379 | 0.0281 ± 0.0003 | 99.98 ± 0.02 | 99.97 ± 0.03 |
| Mud + nonvisual | 512 | EdgeSelfGen | 97.48 ± 1.67 | 3.767 ± 0.142 | 0.0160 ± 0.0003 | 100.00 ± 0.01 | 99.99 ± 0.01 |
| Mud + nonvisual | 512 | StaticSparse | 98.35 ± 0.66 | 3.832 ± 0.044 | 0.0156 ± 0.0009 | 99.97 ± 0.05 | 99.95 ± 0.08 |
| Mud + nonvisual | 512 | Blind-Gated MambaSSM | 98.35 ± 0.54 | 2.842 ± 0.105 | 0.0120 ± 0.0002 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Mud + nonvisual | 512 | CausalTransformer | 43.75 ± 5.51 | 4.354 ± 0.271 | 0.0278 ± 0.0009 | 99.98 ± 0.02 | 99.97 ± 0.03 |
| Freeze + nonvisual | 512 | EdgeSelfGen | 100.00 ± 0.00 | 3.576 ± 0.031 | 0.0138 ± 0.0011 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 512 | StaticSparse | 100.00 ± 0.00 | 3.648 ± 0.133 | 0.0132 ± 0.0004 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 512 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.768 ± 0.106 | 0.0116 ± 0.0003 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 512 | CausalTransformer | 48.09 ± 8.27 | 4.155 ± 0.287 | 0.0281 ± 0.0003 | 99.98 ± 0.01 | 99.98 ± 0.01 |
| Severe drag + low SoC | 512 | EdgeSelfGen | 99.65 ± 0.15 | 5.354 ± 1.272 | 0.0781 ± 0.0116 | 45.01 ± 6.18 | 61.90 ± 6.00 |
| Severe drag + low SoC | 512 | StaticSparse | 98.35 ± 2.42 | 4.858 ± 0.740 | 0.0727 ± 0.0031 | 44.27 ± 8.06 | 61.08 ± 8.02 |
| Severe drag + low SoC | 512 | Blind-Gated MambaSSM | 99.65 ± 0.40 | 2.871 ± 0.140 | 0.0837 ± 0.0070 | 50.03 ± 0.10 | 66.70 ± 0.09 |
| Severe drag + low SoC | 512 | CausalTransformer | 42.62 ± 17.97 | 4.008 ± 0.305 | 0.2150 ± 0.0025 | 50.35 ± 0.22 | 66.98 ± 0.19 |
| Glare + severe drag + low SoC | 512 | EdgeSelfGen | 99.83 ± 0.15 | 5.015 ± 1.024 | 0.0874 ± 0.0067 | 42.76 ± 8.37 | 59.58 ± 8.40 |
| Glare + severe drag + low SoC | 512 | StaticSparse | 98.87 ± 1.73 | 4.947 ± 0.753 | 0.0811 ± 0.0097 | 42.03 ± 11.01 | 58.59 ± 11.45 |
| Glare + severe drag + low SoC | 512 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.840 ± 0.204 | 0.0848 ± 0.0055 | 50.00 ± 0.07 | 66.67 ± 0.06 |
| Glare + severe drag + low SoC | 512 | CausalTransformer | 45.57 ± 13.10 | 3.951 ± 0.268 | 0.2153 ± 0.0025 | 50.31 ± 0.24 | 66.94 ± 0.21 |
| Freeze + severe drag | 512 | EdgeSelfGen | 99.91 ± 0.15 | 5.271 ± 1.378 | 0.0855 ± 0.0095 | 71.29 ± 4.83 | 59.28 ± 9.88 |
| Freeze + severe drag | 512 | StaticSparse | 100.00 ± 0.00 | 4.684 ± 0.666 | 0.0765 ± 0.0034 | 71.61 ± 5.18 | 59.84 ± 10.57 |
| Freeze + severe drag | 512 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.824 ± 0.148 | 0.0833 ± 0.0075 | 75.02 ± 0.07 | 66.70 ± 0.12 |
| Freeze + severe drag | 512 | CausalTransformer | 46.53 ± 13.69 | 4.068 ± 0.307 | 0.2129 ± 0.0020 | 75.20 ± 0.19 | 67.05 ± 0.36 |
| Glare + nonvisual | 256 | EdgeSelfGen | 100.00 ± 0.00 | 3.598 ± 0.077 | 0.0142 ± 0.0007 | 99.97 ± 0.02 | 99.95 ± 0.03 |
| Glare + nonvisual | 256 | StaticSparse | 100.00 ± 0.00 | 3.706 ± 0.138 | 0.0141 ± 0.0003 | 99.99 ± 0.02 | 99.98 ± 0.03 |
| Glare + nonvisual | 256 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.896 ± 0.145 | 0.0116 ± 0.0003 | 100.00 ± 0.00 | 100.00 ± 0.01 |
| Glare + nonvisual | 256 | CausalTransformer | 48.78 ± 8.01 | 4.049 ± 0.379 | 0.0281 ± 0.0003 | 99.98 ± 0.02 | 99.97 ± 0.03 |
| Mud + nonvisual | 256 | EdgeSelfGen | 97.40 ± 1.71 | 3.767 ± 0.142 | 0.0160 ± 0.0003 | 100.00 ± 0.01 | 99.99 ± 0.01 |
| Mud + nonvisual | 256 | StaticSparse | 98.70 ± 0.69 | 3.832 ± 0.044 | 0.0156 ± 0.0009 | 99.97 ± 0.05 | 99.95 ± 0.08 |
| Mud + nonvisual | 256 | Blind-Gated MambaSSM | 98.35 ± 0.54 | 2.842 ± 0.105 | 0.0120 ± 0.0002 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Mud + nonvisual | 256 | CausalTransformer | 43.92 ± 5.91 | 4.354 ± 0.271 | 0.0278 ± 0.0009 | 99.98 ± 0.02 | 99.97 ± 0.03 |
| Freeze + nonvisual | 256 | EdgeSelfGen | 100.00 ± 0.00 | 3.576 ± 0.031 | 0.0138 ± 0.0011 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 256 | StaticSparse | 100.00 ± 0.00 | 3.648 ± 0.133 | 0.0132 ± 0.0004 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 256 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.768 ± 0.106 | 0.0116 ± 0.0003 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 256 | CausalTransformer | 49.91 ± 7.59 | 4.155 ± 0.287 | 0.0281 ± 0.0003 | 99.98 ± 0.01 | 99.98 ± 0.01 |
| Glare + slope + low SoC | 512 | EdgeSelfGen | 99.91 ± 0.15 | 3.880 ± 0.261 | 0.0202 ± 0.0018 | 99.56 ± 0.17 | 99.56 ± 0.17 |
| Glare + slope + low SoC | 512 | StaticSparse | 100.00 ± 0.00 | 3.975 ± 0.405 | 0.0195 ± 0.0006 | 99.51 ± 0.14 | 99.51 ± 0.14 |
| Glare + slope + low SoC | 512 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.845 ± 0.087 | 0.0156 ± 0.0008 | 99.56 ± 0.17 | 99.56 ± 0.17 |
| Glare + slope + low SoC | 512 | CausalTransformer | 47.05 ± 11.88 | 4.161 ± 0.264 | 0.0348 ± 0.0013 | 99.54 ± 0.15 | 99.54 ± 0.15 |

## Continuous C++20 deployment

The run contains 200 synthetic episodes in each block and two blocks in Segment 5. The final stream uses world salt 98531, distinct from the seed-0 learning-rate pilot. One native model advances continuously. The simulator generates physical and safety feedback each tick and memory feedback at query time. The control loop uses preallocated arrays, fixed-length state and forward-only local eligibility SGD with per-weight clipping. All baselines use the same readout update. EdgeSelfGen limits updates to the newest recognized population and applies bounded presynaptic updates to those projections. Original and earlier recruited groups are protected.

The detector tracks an EMA of vibration, current and pitch and uses physical prediction residuals as another novelty signal. A sustained novel signature expands the resident pool 16→20→24. New columns start from the four lowest learned τ values. The active budget stays at three. The two novel rules use independent orthogonal code components, 0.40 projection-norm overlap with the old subspace and changed wire-class mappings. Shape and weight exports are fixed before a live run. The bench executable implements the sensor stream and learner entirely in C++20.

| Block | Mode | Model | Recall % | Offset RMSE cm | Slip RMSE | Safety acc % | Safety F1 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 Nominal | Frozen | EdgeSelfGen | 95.42 ± 3.61 | 3.747 ± 0.327 | 0.0189 ± 0.0029 | 98.07 ± 0.18 | 97.10 ± 0.27 |
| 1 Nominal | Online | EdgeSelfGen | 95.42 ± 3.61 | 3.747 ± 0.327 | 0.0189 ± 0.0029 | 98.07 ± 0.18 | 97.10 ± 0.27 |
| 1 Nominal | Frozen | StaticSparse | 92.75 ± 1.32 | 6.337 ± 2.889 | 0.0309 ± 0.0206 | 97.78 ± 0.04 | 96.69 ± 0.09 |
| 1 Nominal | Online | StaticSparse | 68.25 ± 2.88 | 1.884 ± 0.111 | 0.0059 ± 0.0001 | 98.22 ± 0.14 | 97.33 ± 0.22 |
| 1 Nominal | Frozen | Blind-Gated MambaSSM | 98.50 ± 0.43 | 2.739 ± 0.156 | 0.0124 ± 0.0001 | 99.53 ± 0.02 | 99.30 ± 0.03 |
| 1 Nominal | Online | Blind-Gated MambaSSM | 83.67 ± 1.77 | 1.373 ± 0.008 | 0.0066 ± 0.0001 | 99.56 ± 0.03 | 99.34 ± 0.04 |
| 1 Nominal | Frozen | CausalTransformer | 42.58 ± 17.40 | 4.620 ± 0.383 | 0.0274 ± 0.0006 | 99.76 ± 0.02 | 99.64 ± 0.03 |
| 1 Nominal | Online | CausalTransformer | 33.67 ± 18.55 | 3.858 ± 0.451 | 0.0145 ± 0.0004 | 99.76 ± 0.02 | 99.64 ± 0.03 |
| 2 Camera failure | Frozen | EdgeSelfGen | 94.42 ± 4.58 | 5.435 ± 2.512 | 0.0227 ± 0.0015 | 97.98 ± 0.44 | 96.97 ± 0.65 |
| 2 Camera failure | Online | EdgeSelfGen | 94.42 ± 4.58 | 5.435 ± 2.512 | 0.0227 ± 0.0015 | 97.98 ± 0.44 | 96.97 ± 0.65 |
| 2 Camera failure | Frozen | StaticSparse | 96.42 ± 2.36 | 7.866 ± 4.117 | 0.0396 ± 0.0363 | 97.79 ± 0.36 | 96.66 ± 0.57 |
| 2 Camera failure | Online | StaticSparse | 86.67 ± 1.89 | 2.043 ± 0.221 | 0.0062 ± 0.0004 | 98.23 ± 0.29 | 97.36 ± 0.43 |
| 2 Camera failure | Frozen | Blind-Gated MambaSSM | 99.00 ± 0.50 | 2.839 ± 0.186 | 0.0130 ± 0.0001 | 99.48 ± 0.10 | 99.23 ± 0.15 |
| 2 Camera failure | Online | Blind-Gated MambaSSM | 95.50 ± 0.75 | 1.480 ± 0.023 | 0.0063 ± 0.0003 | 99.52 ± 0.10 | 99.29 ± 0.15 |
| 2 Camera failure | Frozen | CausalTransformer | 47.83 ± 5.39 | 4.839 ± 0.303 | 0.0278 ± 0.0002 | 99.74 ± 0.03 | 99.61 ± 0.04 |
| 2 Camera failure | Online | CausalTransformer | 42.25 ± 11.96 | 4.287 ± 0.919 | 0.0145 ± 0.0024 | 99.74 ± 0.03 | 99.62 ± 0.04 |
| 3 Rule 1 / slope | Frozen | EdgeSelfGen | 3.17 ± 0.52 | 9.976 ± 4.128 | 0.0423 ± 0.0072 | 93.92 ± 4.50 | 91.54 ± 5.71 |
| 3 Rule 1 / slope | Online | EdgeSelfGen | 16.83 ± 2.52 | 2.753 ± 0.342 | 0.0098 ± 0.0005 | 96.52 ± 0.83 | 94.80 ± 1.25 |
| 3 Rule 1 / slope | Frozen | StaticSparse | 4.83 ± 1.51 | 11.795 ± 4.421 | 0.0651 ± 0.0181 | 90.52 ± 5.57 | 87.05 ± 6.16 |
| 3 Rule 1 / slope | Online | StaticSparse | 21.17 ± 4.30 | 2.269 ± 0.337 | 0.0074 ± 0.0005 | 97.57 ± 0.53 | 96.38 ± 0.80 |
| 3 Rule 1 / slope | Frozen | Blind-Gated MambaSSM | 3.25 ± 1.89 | 2.906 ± 0.109 | 0.0174 ± 0.0008 | 99.04 ± 0.22 | 98.58 ± 0.32 |
| 3 Rule 1 / slope | Online | Blind-Gated MambaSSM | 18.50 ± 4.51 | 1.510 ± 0.051 | 0.0080 ± 0.0008 | 99.10 ± 0.18 | 98.66 ± 0.26 |
| 3 Rule 1 / slope | Frozen | CausalTransformer | 5.75 ± 2.88 | 5.367 ± 0.656 | 0.0330 ± 0.0003 | 99.40 ± 0.08 | 99.11 ± 0.11 |
| 3 Rule 1 / slope | Online | CausalTransformer | 19.58 ± 1.88 | 3.950 ± 0.283 | 0.0152 ± 0.0007 | 99.40 ± 0.09 | 99.11 ± 0.14 |
| 4 Rule 2 / severe drag | Frozen | EdgeSelfGen | 2.67 ± 0.38 | 12.756 ± 7.226 | 0.0684 ± 0.0279 | 57.20 ± 3.82 | 53.74 ± 7.55 |
| 4 Rule 2 / severe drag | Online | EdgeSelfGen | 15.92 ± 5.76 | 3.024 ± 0.639 | 0.0101 ± 0.0022 | 91.25 ± 2.33 | 93.42 ± 1.75 |
| 4 Rule 2 / severe drag | Frozen | StaticSparse | 0.33 ± 0.38 | 13.558 ± 6.514 | 0.0643 ± 0.0385 | 59.38 ± 12.88 | 54.71 ± 19.38 |
| 4 Rule 2 / severe drag | Online | StaticSparse | 9.58 ± 5.25 | 2.605 ± 0.469 | 0.0072 ± 0.0003 | 94.89 ± 0.43 | 96.18 ± 0.33 |
| 4 Rule 2 / severe drag | Frozen | Blind-Gated MambaSSM | 1.25 ± 0.66 | 3.056 ± 0.294 | 0.0734 ± 0.0086 | 67.38 ± 0.66 | 67.53 ± 0.88 |
| 4 Rule 2 / severe drag | Online | Blind-Gated MambaSSM | 17.25 ± 2.78 | 1.590 ± 0.080 | 0.0091 ± 0.0004 | 96.20 ± 0.74 | 97.14 ± 0.55 |
| 4 Rule 2 / severe drag | Frozen | CausalTransformer | 5.92 ± 4.68 | 5.856 ± 1.646 | 0.2134 ± 0.0034 | 67.58 ± 0.42 | 67.78 ± 0.56 |
| 4 Rule 2 / severe drag | Online | CausalTransformer | 21.08 ± 8.00 | 3.711 ± 0.319 | 0.0129 ± 0.0015 | 94.96 ± 0.29 | 96.19 ± 0.22 |
| 5a Return nominal | Frozen | EdgeSelfGen | 88.33 ± 7.23 | 8.072 ± 5.014 | 0.0389 ± 0.0098 | 97.73 ± 0.55 | 96.63 ± 0.78 |
| 5a Return nominal | Online | EdgeSelfGen | 91.25 ± 7.81 | 7.713 ± 4.826 | 0.0319 ± 0.0039 | 97.85 ± 0.24 | 96.77 ± 0.35 |
| 5a Return nominal | Frozen | StaticSparse | 90.25 ± 3.63 | 9.498 ± 5.536 | 0.0459 ± 0.0403 | 95.80 ± 3.70 | 93.14 ± 6.53 |
| 5a Return nominal | Online | StaticSparse | 66.83 ± 4.73 | 2.116 ± 0.233 | 0.0073 ± 0.0004 | 98.22 ± 0.27 | 97.33 ± 0.42 |
| 5a Return nominal | Frozen | Blind-Gated MambaSSM | 99.17 ± 0.14 | 2.766 ± 0.145 | 0.0127 ± 0.0002 | 99.55 ± 0.03 | 99.32 ± 0.05 |
| 5a Return nominal | Online | Blind-Gated MambaSSM | 54.33 ± 1.18 | 1.531 ± 0.007 | 0.0094 ± 0.0006 | 99.46 ± 0.09 | 99.19 ± 0.13 |
| 5a Return nominal | Frozen | CausalTransformer | 42.42 ± 16.17 | 4.608 ± 0.369 | 0.0274 ± 0.0004 | 99.75 ± 0.02 | 99.63 ± 0.02 |
| 5a Return nominal | Online | CausalTransformer | 27.00 ± 14.51 | 4.013 ± 0.769 | 0.0184 ± 0.0019 | 99.56 ± 0.05 | 99.34 ± 0.08 |
| 5b Return rule 1 / slope | Frozen | EdgeSelfGen | 3.08 ± 1.15 | 10.776 ± 3.927 | 0.0435 ± 0.0126 | 93.07 ± 6.17 | 90.72 ± 7.42 |
| 5b Return rule 1 / slope | Online | EdgeSelfGen | 31.50 ± 9.35 | 14.146 ± 2.483 | 0.0892 ± 0.0137 | 94.65 ± 2.08 | 92.30 ± 2.78 |
| 5b Return rule 1 / slope | Frozen | StaticSparse | 4.08 ± 1.13 | 13.818 ± 5.221 | 0.0692 ± 0.0199 | 88.83 ± 9.33 | 85.82 ± 9.47 |
| 5b Return rule 1 / slope | Online | StaticSparse | 33.58 ± 4.73 | 2.258 ± 0.292 | 0.0076 ± 0.0004 | 97.62 ± 0.61 | 96.46 ± 0.90 |
| 5b Return rule 1 / slope | Frozen | Blind-Gated MambaSSM | 3.92 ± 1.53 | 2.925 ± 0.087 | 0.0179 ± 0.0008 | 98.96 ± 0.24 | 98.46 ± 0.35 |
| 5b Return rule 1 / slope | Online | Blind-Gated MambaSSM | 23.92 ± 4.16 | 1.577 ± 0.022 | 0.0080 ± 0.0004 | 99.08 ± 0.19 | 98.63 ± 0.28 |
| 5b Return rule 1 / slope | Frozen | CausalTransformer | 6.17 ± 4.06 | 5.504 ± 0.699 | 0.0333 ± 0.0007 | 99.38 ± 0.09 | 99.08 ± 0.13 |
| 5b Return rule 1 / slope | Online | CausalTransformer | 21.50 ± 3.38 | 3.950 ± 0.301 | 0.0143 ± 0.0006 | 99.29 ± 0.12 | 98.95 ± 0.17 |

### First and last 20% of each new regime

A negative change in RMSE indicates improvement.

| Block | Model | Mode | Recall % | Offset RMSE cm | Slip RMSE |
| --- | --- | --- | --- | --- | --- |
| 3 Rule 1 / slope | EdgeSelfGen | Frozen | 3.33 ± 2.89 → 2.50 ± 0.00 (Δ -0.83 ± 2.89) | 9.871 ± 3.877 → 10.029 ± 4.058 (Δ 0.158 ± 0.573) | 0.0389 ± 0.0054 → 0.0437 ± 0.0102 (Δ 0.0048 ± 0.0086) |
| 3 Rule 1 / slope | EdgeSelfGen | Online | 2.92 ± 1.44 → 27.08 ± 8.87 (Δ 24.17 ± 9.21) | 2.762 ± 0.437 → 2.797 ± 0.393 (Δ 0.035 ± 0.062) | 0.0113 ± 0.0018 → 0.0091 ± 0.0007 (Δ -0.0022 ± 0.0020) |
| 3 Rule 1 / slope | StaticSparse | Frozen | 4.58 ± 3.61 → 2.92 ± 0.72 (Δ -1.67 ± 2.89) | 11.592 ± 3.723 → 12.196 ± 4.609 (Δ 0.604 ± 0.893) | 0.0683 ± 0.0149 → 0.0619 ± 0.0220 (Δ -0.0064 ± 0.0143) |
| 3 Rule 1 / slope | StaticSparse | Online | 12.92 ± 3.61 → 33.75 ± 8.75 (Δ 20.83 ± 5.20) | 2.269 ± 0.452 → 2.294 ± 0.465 (Δ 0.026 ± 0.109) | 0.0082 ± 0.0011 → 0.0072 ± 0.0005 (Δ -0.0010 ± 0.0011) |
| 3 Rule 1 / slope | Blind-Gated MambaSSM | Frozen | 1.25 ± 2.17 → 2.92 ± 3.15 (Δ 1.67 ± 5.05) | 2.836 ± 0.027 → 2.962 ± 0.043 (Δ 0.126 ± 0.058) | 0.0177 ± 0.0008 → 0.0174 ± 0.0012 (Δ -0.0003 ± 0.0014) |
| 3 Rule 1 / slope | Blind-Gated MambaSSM | Online | 4.17 ± 1.91 → 29.17 ± 8.87 (Δ 25.00 ± 6.96) | 1.498 ± 0.044 → 1.497 ± 0.071 (Δ -0.001 ± 0.065) | 0.0087 ± 0.0012 → 0.0074 ± 0.0004 (Δ -0.0013 ± 0.0009) |
| 3 Rule 1 / slope | CausalTransformer | Frozen | 7.08 ± 3.82 → 4.17 ± 2.60 (Δ -2.92 ± 1.91) | 5.223 ± 0.676 → 5.068 ± 0.458 (Δ -0.155 ± 0.259) | 0.0350 ± 0.0016 → 0.0324 ± 0.0012 (Δ -0.0026 ± 0.0023) |
| 3 Rule 1 / slope | CausalTransformer | Online | 9.17 ± 6.88 → 28.75 ± 4.33 (Δ 19.58 ± 10.92) | 3.940 ± 0.292 → 3.768 ± 0.175 (Δ -0.172 ± 0.299) | 0.0185 ± 0.0029 → 0.0140 ± 0.0013 (Δ -0.0045 ± 0.0039) |
| 4 Rule 2 / severe drag | EdgeSelfGen | Frozen | 3.75 ± 2.17 → 2.08 ± 1.91 (Δ -1.67 ± 0.72) | 11.804 ± 6.242 → 13.746 ± 7.957 (Δ 1.943 ± 1.785) | 0.0699 ± 0.0267 → 0.0742 ± 0.0348 (Δ 0.0043 ± 0.0086) |
| 4 Rule 2 / severe drag | EdgeSelfGen | Online | 2.08 ± 0.72 → 26.25 ± 11.92 (Δ 24.17 ± 11.55) | 3.154 ± 0.768 → 3.027 ± 0.575 (Δ -0.128 ± 0.570) | 0.0130 ± 0.0051 → 0.0091 ± 0.0013 (Δ -0.0039 ± 0.0038) |
| 4 Rule 2 / severe drag | StaticSparse | Frozen | 0.42 ± 0.72 → 0.42 ± 0.72 (Δ 0.00 ± 1.25) | 14.259 ± 5.629 → 13.134 ± 6.536 (Δ -1.125 ± 1.326) | 0.0638 ± 0.0295 → 0.0668 ± 0.0445 (Δ 0.0030 ± 0.0151) |
| 4 Rule 2 / severe drag | StaticSparse | Online | 2.50 ± 1.25 → 17.50 ± 9.44 (Δ 15.00 ± 9.01) | 2.593 ± 0.518 → 2.728 ± 0.586 (Δ 0.135 ± 0.069) | 0.0080 ± 0.0008 → 0.0068 ± 0.0004 (Δ -0.0011 ± 0.0006) |
| 4 Rule 2 / severe drag | Blind-Gated MambaSSM | Frozen | 0.42 ± 0.72 → 0.83 ± 1.44 (Δ 0.42 ± 1.91) | 3.040 ± 0.228 → 3.052 ± 0.302 (Δ 0.012 ± 0.105) | 0.0732 ± 0.0089 → 0.0735 ± 0.0086 (Δ 0.0004 ± 0.0003) |
| 4 Rule 2 / severe drag | Blind-Gated MambaSSM | Online | 8.33 ± 1.44 → 30.42 ± 11.20 (Δ 22.08 ± 12.64) | 1.647 ± 0.115 → 1.589 ± 0.075 (Δ -0.058 ± 0.060) | 0.0109 ± 0.0006 → 0.0081 ± 0.0003 (Δ -0.0027 ± 0.0006) |
| 4 Rule 2 / severe drag | CausalTransformer | Frozen | 7.08 ± 7.94 → 6.67 ± 4.02 (Δ -0.42 ± 4.02) | 5.726 ± 1.412 → 5.697 ± 1.472 (Δ -0.029 ± 0.131) | 0.2130 ± 0.0033 → 0.2139 ± 0.0039 (Δ 0.0009 ± 0.0009) |
| 4 Rule 2 / severe drag | CausalTransformer | Online | 8.75 ± 4.51 → 29.58 ± 8.51 (Δ 20.83 ± 4.02) | 3.579 ± 0.427 → 3.714 ± 0.313 (Δ 0.135 ± 0.185) | 0.0198 ± 0.0028 → 0.0097 ± 0.0006 (Δ -0.0101 ± 0.0025) |

### Matched return-to-old probes

Frozen checkpoint copies at acquisition and after the final segment replay matched evaluation inputs without learning. Each probe starts with clean recurrent state. Earlier-rule probes include 160 ticks of context warmup that are excluded from scoring. Zero forgetting requires nondecreasing recall and nonincreasing offset and slip RMSE within each paired seed. The native run above also reports the unsplit continuous return segments, including transitions.

| Model | Probe | Mode | Acq. recall % | Acq. offset cm | Acq. slip | Δ recall pp | Δ offset cm | Δ slip | Zero-forgetting seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EdgeSelfGen | Nominal | Frozen | 100.00 ± 0.00 | 3.595 ± 0.172 | 0.0154 ± 0.0016 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| EdgeSelfGen | Earlier rule + slope | Frozen | 3.12 ± 2.07 | 7.746 ± 2.551 | 0.0445 ± 0.0062 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| EdgeSelfGen | Nominal | Online | 100.00 ± 0.00 | 3.595 ± 0.172 | 0.0154 ± 0.0016 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| EdgeSelfGen | Earlier rule + slope | Online | 36.20 ± 4.44 | 15.708 ± 7.388 | 0.0567 ± 0.0133 | 0.00 ± 0.00 | 1.486 ± 0.683 | 0.0067 ± 0.0234 | 0/3 |
| StaticSparse | Nominal | Frozen | 100.00 ± 0.00 | 3.737 ± 0.186 | 0.0145 ± 0.0003 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| StaticSparse | Earlier rule + slope | Frozen | 4.69 ± 2.82 | 8.287 ± 2.325 | 0.0507 ± 0.0106 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| StaticSparse | Nominal | Online | 90.62 ± 1.35 | 7.707 ± 1.116 | 0.0433 ± 0.0071 | -28.91 ± 2.07 | 3.762 ± 5.164 | 0.0263 ± 0.0196 | 0/3 |
| StaticSparse | Earlier rule + slope | Online | 36.46 ± 8.57 | 12.148 ± 3.603 | 0.1206 ± 0.0260 | 9.38 ± 6.68 | 3.157 ± 3.461 | -0.0008 ± 0.0097 | 1/3 |
| Blind-Gated MambaSSM | Nominal | Frozen | 100.00 ± 0.00 | 2.794 ± 0.084 | 0.0115 ± 0.0002 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| Blind-Gated MambaSSM | Earlier rule + slope | Frozen | 2.86 ± 1.63 | 2.834 ± 0.089 | 0.0160 ± 0.0007 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| Blind-Gated MambaSSM | Nominal | Online | 95.83 ± 1.63 | 4.302 ± 0.461 | 0.0259 ± 0.0045 | -67.71 ± 5.97 | 2.029 ± 0.928 | 0.0559 ± 0.0192 | 0/3 |
| Blind-Gated MambaSSM | Earlier rule + slope | Online | 32.55 ± 7.26 | 4.958 ± 0.765 | 0.0457 ± 0.0087 | 2.86 ± 3.16 | 0.619 ± 0.796 | 0.0281 ± 0.0255 | 0/3 |
| CausalTransformer | Nominal | Frozen | 44.27 ± 16.06 | 3.989 ± 0.034 | 0.0273 ± 0.0005 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| CausalTransformer | Earlier rule + slope | Frozen | 6.51 ± 1.19 | 4.921 ± 0.550 | 0.0332 ± 0.0008 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| CausalTransformer | Nominal | Online | 39.06 ± 19.72 | 10.005 ± 2.641 | 0.0434 ± 0.0050 | -33.59 ± 25.11 | -0.220 ± 0.613 | 0.0717 ± 0.0116 | 0/3 |
| CausalTransformer | Earlier rule + slope | Online | 25.78 ± 2.07 | 7.044 ± 0.300 | 0.0502 ± 0.0105 | -0.26 ± 8.35 | 1.997 ± 2.543 | -0.0004 ± 0.0210 | 0/3 |

| Seed | Tick at 20 resident | Tick at 24 resident | Final resident | Learning ticks |
| --- | --- | --- | --- | --- |
| 0 | 230537 | 345747 | 24 | 230214 |
| 1 | 230533 | 345734 | 24 | 230206 |
| 2 | 230538 | 345733 | 24 | 230205 |

## Topology and timescale audit

Each null draw adds uniformly sampled unoccupied edges conditional on the initial edges and final count per destination column. Inter-column self-edges are excluded. Hub is the mean maximum receiver-feature indegree. The conditional null uses 4,096 draws and Holm correction across 12 comparisons.

| Seed | Graph | Statistic | Observed | Null mean ± SD | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | inside | Gini | 0.5952 | 0.2627 ± 0.0065 | 0.00024408 | 0.002929 |
| 0 | inside | Hub | 24.4375 | 8.8824 ± 0.2862 | 0.00024408 | 0.002929 |
| 0 | between | Gini | 0.8102 | 0.5101 ± 0.0115 | 0.00024408 | 0.002929 |
| 0 | between | Hub | 14.4375 | 3.7236 ± 0.1845 | 0.00024408 | 0.002929 |
| 1 | inside | Gini | 0.5745 | 0.2599 ± 0.0065 | 0.00024408 | 0.002929 |
| 1 | inside | Hub | 27.1875 | 8.7231 ± 0.2735 | 0.00024408 | 0.002929 |
| 1 | between | Gini | 0.8050 | 0.5118 ± 0.0115 | 0.00024408 | 0.002929 |
| 1 | between | Hub | 13.1250 | 3.7339 ± 0.1839 | 0.00024408 | 0.002929 |
| 2 | inside | Gini | 0.5777 | 0.2607 ± 0.0065 | 0.00024408 | 0.002929 |
| 2 | inside | Hub | 26.6875 | 8.7307 ± 0.2772 | 0.00024408 | 0.002929 |
| 2 | between | Gini | 0.7109 | 0.5128 ± 0.0115 | 0.00024408 | 0.002929 |
| 2 | between | Hub | 11.6250 | 3.7742 ± 0.1889 | 0.00024408 | 0.002929 |

| Seed | Initial τ min / median / max | Learned τ min / median / max | Sorted learned τ |
| --- | --- | --- | --- |
| 0 | 0.4137 / 0.5152 / 0.5856 | 0.2385 / 0.5171 / 0.6826 | 0.2385, 0.2969, 0.3626, 0.3976, 0.4431, 0.4759, 0.5060, 0.5114, 0.5228, 0.5243, 0.5446, 0.5728, 0.5849, 0.5956, 0.6173, 0.6826 |
| 1 | 0.4034 / 0.5344 / 0.5950 | 0.3753 / 0.5418 / 0.7582 | 0.3753, 0.3948, 0.4150, 0.4211, 0.5030, 0.5181, 0.5280, 0.5321, 0.5515, 0.5558, 0.5868, 0.5895, 0.6268, 0.6415, 0.6519, 0.7582 |
| 2 | 0.4039 / 0.4730 / 0.5883 | 0.1396 / 0.5152 / 0.7067 | 0.1396, 0.3497, 0.4067, 0.4081, 0.4411, 0.4762, 0.4798, 0.5041, 0.5264, 0.5424, 0.5480, 0.5743, 0.5765, 0.5790, 0.5977, 0.7067 |

The response-weighted growth rule directly favors concentration. Uniform edge significance characterizes this structural bias. Inactive columns hold state until selected, and sigmoid(α) interacts with the learned input gate and routing frequency to determine retention in wall-clock ticks.

Lesions suppress updates and sparse outputs of four selected columns for a full held-out episode. Original top-three selection stays in place. The audit requires slow-group lesion recall loss ≥10 pp with physical changes within 0.5 cm and 0.015 slip, and fast-group lesion recall within 5 pp with offset and slip worsening by at least those physical thresholds in the same seed. The middle-τ lesion is a control.

| Lesion | Δ recall pp | Δ offset cm | Δ slip | Δ safety acc pp | Δ safety F1 pp |
| --- | --- | --- | --- | --- | --- |
| 4 fastest τ | -2.34 ± 0.94 | 0.330 ± 0.497 | 0.0029 ± 0.0029 | -1.11 ± 1.22 | -1.61 ± 1.76 |
| 4 slowest τ | -29.17 ± 8.63 | 14.651 ± 1.249 | 0.0225 ± 0.0106 | -20.08 ± 16.70 | -46.06 ± 38.86 |
| 4 middle τ | -24.13 ± 11.33 | 0.042 ± 0.103 | 0.0008 ± 0.0017 | 0.02 ± 0.03 | 0.02 ± 0.05 |

## Native CPU latency

Each timing row summarizes 691,200 calls per seed under the same dataset and build settings on that host. Nearest-rank percentiles were verified from unsorted little-endian uint64 nanosecond arrays. The max column includes the worst single sample in parentheses. Timing encloses model calls including structural recruitment and clock overhead. Sensor generation, metric aggregation and I/O occur outside the timed region.

| CPU | Model | Entry point | N / seed | p50 µs | p95 µs | p99 µs | Max µs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| x86_64 | EdgeSelfGen | step() | 691200 | 2.867 ± 0.058 | 3.067 ± 0.058 | 3.300 ± 0.100 | 288.167 ± 10.416 (295.200) |
| x86_64 | EdgeSelfGen | step_and_learn() | 691200 | 2.933 ± 0.058 | 3.333 ± 0.058 | 3.567 ± 0.115 | 255.933 ± 82.223 (349.500) |
| x86_64 | StaticSparse | step() | 691200 | 2.933 ± 0.115 | 3.267 ± 0.058 | 3.467 ± 0.058 | 308.600 ± 131.254 (455.200) |
| x86_64 | StaticSparse | step_and_learn() | 691200 | 3.000 ± 0.100 | 3.300 ± 0.100 | 3.500 ± 0.100 | 290.700 ± 77.027 (373.400) |
| x86_64 | Blind-Gated MambaSSM | step() | 691200 | 2.467 ± 0.058 | 2.600 ± 0.000 | 2.700 ± 0.000 | 286.467 ± 26.719 (315.100) |
| x86_64 | Blind-Gated MambaSSM | step_and_learn() | 691200 | 2.500 ± 0.000 | 2.667 ± 0.058 | 2.833 ± 0.058 | 306.567 ± 40.425 (337.400) |
| x86_64 | CausalTransformer | step() | 691200 | 4.200 ± 0.000 | 4.600 ± 0.000 | 7.167 ± 2.401 | 296.333 ± 88.970 (359.000) |
| x86_64 | CausalTransformer | step_and_learn() | 691200 | 4.267 ± 0.058 | 4.667 ± 0.058 | 6.800 ± 0.954 | 314.600 ± 76.956 (403.200) |
| WSL2 ARM64 | EdgeSelfGen | step() | 691200 | 5.233 ± 1.137 | 6.200 ± 0.557 | 9.267 ± 0.666 | 7888.002 ± 2560.744 (10822.516) |
| WSL2 ARM64 | EdgeSelfGen | step_and_learn() | 691200 | 5.800 ± 0.608 | 6.800 ± 0.854 | 10.667 ± 2.203 | 4799.338 ± 3140.830 (8406.713) |
| WSL2 ARM64 | StaticSparse | step() | 691200 | 5.633 ± 0.252 | 7.267 ± 1.380 | 10.667 ± 1.801 | 9825.902 ± 6049.928 (16283.408) |
| WSL2 ARM64 | StaticSparse | step_and_learn() | 691200 | 6.033 ± 0.404 | 7.500 ± 1.114 | 11.667 ± 0.513 | 8099.467 ± 3147.130 (10989.000) |
| WSL2 ARM64 | Blind-Gated MambaSSM | step() | 691200 | 6.100 ± 0.529 | 7.433 ± 0.666 | 11.267 ± 0.153 | 9111.266 ± 2014.361 (11020.100) |
| WSL2 ARM64 | Blind-Gated MambaSSM | step_and_learn() | 691200 | 6.267 ± 0.306 | 7.600 ± 0.361 | 12.033 ± 0.115 | 10032.999 ± 451.744 (10360.299) |
| WSL2 ARM64 | CausalTransformer | step() | 691200 | 9.167 ± 0.351 | 12.100 ± 0.361 | 19.667 ± 1.002 | 7264.898 ± 3516.478 (9730.896) |
| WSL2 ARM64 | CausalTransformer | step_and_learn() | 691200 | 9.933 ± 0.153 | 13.000 ± 0.265 | 20.133 ± 1.102 | 9658.051 ± 632.477 (10377.198) |

Cross-CPU segment metrics differed by at most 0 pp recall, 0.0001117 cm offset and 1.155e-06 slip. Fixed model object sizes were 548,080 bytes on x86_64 and 548,080 bytes on ARM64. Hardware and compiler details are in the platform records.

## Limitations and AGENTS.md scope

- The simulator uses sparse, clean discrete packets and simplified sensors. Its per-tick teacher feedback is stronger than typical labels available on a vehicle, especially for ground-truth slip and safety decisions.
- The recruitment detector uses selected kinematic features and has two fixed groups of spare capacity. Local projections inherit a cloned sparse graph. General recurrent inter-column state coupling and deployment graph rewiring remain untested.
- The compact selective SSM and limited-window Transformer are custom budget controls. The sparse MAC limit is an operational bound for the reported kernel calculation. Connection sparsity, history warmup and branching alter actual work.
- C++20 provides the entire deployment path. Python and PyTorch are offline training, verification and analysis tools. CPU scheduling and thermal state affect measured tails. Board deadlines, worst-case bounds, process RSS, power, temperature, sensor feedback integration and RK3588 acceptance remain pending.

Supporting files include the 12 weights, training curves, complete cohort and per-episode records, timing arrays, parity fixtures and random-growth audit.
