# EdgeSelfGen v2

Synthetic vehicle research. Stage 0 ran on an RTX 5070 Ti Laptop GPU. The live C++20 learner ran on the x86_64 desktop host and WSL2 ARM64. **RK3588 real-board validation is pending.**

EdgeSelfGen reached 100.00 ± 0.00% 512-tick recall on unseen vehicles, 2.855 ± 0.145 cm lateral RMSE and 0.0114 ± 0.0003 slip RMSE. Nonvisual recall with mid-fault writes averaged 99.9% in glare, 99.0% in mud, and 100.0% during frozen camera frames.

Matched nominal return changed recall, offset and slip by 0.00 ± 0.00 pp, 0.000 ± 0.000 cm and 0.0000 ± 0.0000. Earlier-rule return changed them by 0.00 ± 0.00 pp, 0.000 ± 0.000 cm and 0.0000 ± 0.0000. The strict double dissociation held in 0 of 3 seeds.

![Timescales, learning curves, lesions and CPU timing](edge_online_selfgen_v2_results.png)

## v1 → v2

The v1 column comes from its published three-seed report. V2 used fresh formal stream and holdout draws from the same simulator and fault distributions, so these are historical deltas.

| EdgeSelfGen outcome | v1 | v2 | Δ | Target or interpretation |
| --- | --- | --- | --- | --- |
| Rule 1 live recall, last 20% | 27.08% | 97.92 ± 3.61% | +70.84 pp | ≥75% and outperform both online controls |
| Rule 2 live recall, last 20% | 26.25% | 100.00 ± 0.00% | +73.75 pp | ≥75% and outperform both online controls |
| Continuous 5b lateral RMSE | 14.146 cm | 2.668 ± 0.339 cm | -11.478 cm | ≤3.5 cm |
| Stage-0 unseen lateral RMSE | 3.704 cm | 2.855 ± 0.145 cm | -0.849 cm | 2.7–3.0 cm target |
| Glare nonvisual recall | 100.00% | 99.91 ± 0.15% | -0.09 pp | 512-tick holdout |
| Mud nonvisual recall | 97.48% | 98.96 ± 0.69% | +1.48 pp | 512-tick holdout |
| Frozen-camera nonvisual recall | 100.00% | 100.00 ± 0.00% | +0.00 pp | 512-tick holdout |
| Stage-0 triple-fault safety F1 | 59.58% | 65.28 ± 2.28% | +5.70 pp | Extrapolation |
| Segment 4 full-block safety F1 | 93.42% | 97.54 ± 0.08% | +4.12 pp | ≥95% per seed |
| Segment 4 full-block slip RMSE | 0.0101 | 0.0117 ± 0.0002 | +0.0016 | ≤0.015 per seed |
| Online p99 x86_64 | 3.500 µs | 3.633 ± 0.058 µs | +0.133 µs | Offline |
| Online p99 WSL2 ARM64 | 10.167 µs | 10.600 ± 1.400 µs | +0.433 µs | <12 µs per seed |
| Nominal matched zero forgetting | 3/3 | 3/3 | +0 seeds | 3/3 |
| Earlier-rule matched zero forgetting | 0/3 | 3/3 | +3 seeds | 3/3 |
| Strict timescale dissociation | 0/3 | 0/3 | +0 seeds | 3/3 |
| Fixed model object | 552,272 B | 297,096 B | -255,176 B | Both CPU objects measured |

The late Rule 1 recall of Mamba and Transformer was 100.00% and 100.00%. The late Rule 2 recall of the same controls was 100.00% and 100.00%. The full Segment 4 met both safety and slip limits in 3/3 EdgeSelfGen seeds.

## Seed-0 smoke

The selected seed-0 checkpoint reached 100.00% recall, 2.955 cm offset RMSE and 0.0114 slip RMSE. The smoke gate used separate recall and lateral-offset selectivity checks. The fast and slow lesions changed recall by -4.69 and -59.90 pp, and offset by +6.765 and +0.172 cm. The slow lesion changed slip by +0.0193. An independently salted holdout supplies the formal three-seed strict audit. The selected EdgeSelfGen seed-0 checkpoint was reused for the formal holdouts.

## Gate

Single-frame raw LiDAR RMSE was 12.75 cm. Causal confidence-weighted history plus odometry reached 2.86 cm, a 77.6% reduction. Charge-only, heat-only and compound rules scored 66.6%, 80.0%, and 99.8% safety F1. The anti-shortcut stress probe found the specified heavy-drag, low-SoC, failed-camera combination in all 32 holdout episodes. The complete training distribution audit found zero in 4,608 Stage-0 training episodes across the three seeds.

| Camera failure | Query-frame accuracy | Camera-only accuracy | Verified in-fault events |
| --- | --- | --- | --- |
| Glare | 8.59% | 5.47% | 768 |
| Mud | 5.08% | 6.25% | 768 |
| Frozen frame | 4.30% | 8.59% | 768 |

Chance is 6.25%. Each classifier used 256 fitting and 128 held-out episodes per fault. Camera inputs remained nonzero and frozen spans lasted 60–180 ticks. Recall labels and fault flags were available to the audit. The model received raw sensor values and the query address, with camera reliability inferred through the learned full-input write gate.

All 12 pretraining gate trials and 12 actual growth snapshots had exactly 0.0 maximum output jump in CPU PyTorch and C++20. Growth adds zero-weight edges and subsequent gradients can update them. CPU fixtures compare PyTorch step and an independent NumPy mirror of online feedback against compiled C++20 on 6,912 ticks. The online trace includes prototype centers, physical weights and biases, diagonal second moments and sample counts. Cross-platform fixture differences were at most 2.38e-06. The ARM64 error bound against Python was 5.72e-06.

| Model | Budgeted active forward MAC | Step max abs err | Online output max abs err | Online weights max abs err |
| --- | --- | --- | --- | --- |
| EdgeSelfGen-v2 | 9848 | 8.34e-07 | 3.34e-06 | 7.15e-07 |
| StaticSparse | 9591 | 8.34e-07 | 3.34e-06 | 9.54e-07 |
| Blind-Gated MambaSSM | 9547 | 1.04e-07 | 1.91e-06 | 2.73e-06 |
| CausalTransformer | 9529 | 3.58e-07 | 2.86e-06 | 5.96e-07 |

The forward kernel budget includes routed projections, maximum sparse-drive edge work, state updates, RMS normalization, context distance, online scoring and the longest KV context. It excludes scalar control and transcendental functions. The measured native timings include those operations and local learning updates.

## Training and holdout protocol

Seeds 0, 1 and 2 ran serially with PyTorch 2.14.1+cu130 and CUDA 13.0. Each architecture used 5,200 AdamW steps, 1,536 training episodes per seed and batch 9. Peak allocator reservation was 1.79 GiB. The memory loss covers both post-event auxiliary samples and explicit 512-tick queries. Half of full-length updates concatenate two windows for overwrite training. EdgeSelfGen grows from 25% to 100% through the first half and uses fixed topology during the second half. StaticSparse starts with the full fixed random topology.

The simulated control loop runs at 20 Hz. LiDAR values are held between 5 Hz sweeps and foliage patches occlude wall sectors for 10–24 ticks. Each 576-tick episode contains two independently drawn 16-class addresses. A five-tick write waveform precedes query by 256 or 512 ticks. External queries carry the stream address. The safety target combines low SoC with a thermal or large-slip condition. Four held-out vehicle IDs shift LiDAR calibration and lateral dynamics. Severe drag represents extrapolation. The glare + slope + low-SoC holdout combines individually observed conditions whose joint pairing was excluded from Stage 0.

All architectures receive the raw frame plus shared causal LiDAR-odometry and smoothed current estimates. The sparse models use one pool of 48-dimensional columns with a shuffled logit-spaced [0.08, 0.96] prior over sigmoid(α), magnitude-gated writes and per-column RMS-normalized readout. A retention-dependent leak and an input-dependent write gate control recurrent forgetting. Mutual information, a homeostatic usage EMA, short-term routing smoothness and write sparsity regularize training. One rotating wake slot is reserved each tick and a second reserve runs at half duty. Either slot can wake any column. Intra- and inter-column edges couple projected drives before state updates. All task heads share the same pooled representation. The compact Mamba baseline uses input-dependent diagonal discretization and gating. The Transformer uses two-head causal attention over a 520-tick KV ring, learned age slopes and query offsets conditioned on the same external stream address. The query address also selects the class heads for the other architectures.

## Stage 0 held-out performance

Each cohort contains 192 episodes per seed with holdout salt 77309. Tables report 3-seed mean ± sample SD.

| Cohort | Delay (ticks) | Model | Recall % | Offset RMSE cm | Slip RMSE | Safety acc % | Safety F1 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Seen vehicles | 512 | EdgeSelfGen-v2 | 99.91 ± 0.15 | 2.396 ± 0.084 | 0.0112 ± 0.0004 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Seen vehicles | 512 | StaticSparse | 99.91 ± 0.15 | 2.381 ± 0.039 | 0.0117 ± 0.0001 | 99.98 ± 0.01 | 99.97 ± 0.01 |
| Seen vehicles | 512 | Blind-Gated MambaSSM | 99.74 ± 0.45 | 2.141 ± 0.022 | 0.0111 ± 0.0003 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Seen vehicles | 512 | CausalTransformer | 99.91 ± 0.15 | 2.421 ± 0.032 | 0.0123 ± 0.0002 | 99.99 ± 0.00 | 99.99 ± 0.00 |
| Unseen vehicles | 512 | EdgeSelfGen-v2 | 100.00 ± 0.00 | 2.855 ± 0.145 | 0.0114 ± 0.0003 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Unseen vehicles | 512 | StaticSparse | 100.00 ± 0.00 | 2.864 ± 0.068 | 0.0119 ± 0.0003 | 99.99 ± 0.02 | 99.98 ± 0.03 |
| Unseen vehicles | 512 | Blind-Gated MambaSSM | 99.74 ± 0.26 | 2.684 ± 0.030 | 0.0112 ± 0.0003 | 99.99 ± 0.01 | 99.99 ± 0.02 |
| Unseen vehicles | 512 | CausalTransformer | 99.83 ± 0.15 | 2.967 ± 0.141 | 0.0122 ± 0.0000 | 99.99 ± 0.01 | 99.98 ± 0.02 |
| Glare + nonvisual | 512 | EdgeSelfGen-v2 | 99.91 ± 0.15 | 2.869 ± 0.085 | 0.0114 ± 0.0002 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Glare + nonvisual | 512 | StaticSparse | 100.00 ± 0.00 | 2.823 ± 0.111 | 0.0118 ± 0.0002 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Glare + nonvisual | 512 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.759 ± 0.091 | 0.0114 ± 0.0001 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Glare + nonvisual | 512 | CausalTransformer | 100.00 ± 0.00 | 2.959 ± 0.136 | 0.0124 ± 0.0001 | 100.00 ± 0.00 | 99.99 ± 0.01 |
| Mud + nonvisual | 512 | EdgeSelfGen-v2 | 98.96 ± 0.69 | 2.885 ± 0.066 | 0.0120 ± 0.0004 | 100.00 ± 0.00 | 99.99 ± 0.01 |
| Mud + nonvisual | 512 | StaticSparse | 99.39 ± 0.30 | 2.901 ± 0.003 | 0.0123 ± 0.0000 | 99.99 ± 0.01 | 99.99 ± 0.02 |
| Mud + nonvisual | 512 | Blind-Gated MambaSSM | 96.88 ± 1.38 | 2.695 ± 0.100 | 0.0114 ± 0.0002 | 100.00 ± 0.00 | 99.99 ± 0.01 |
| Mud + nonvisual | 512 | CausalTransformer | 92.62 ± 6.43 | 2.985 ± 0.172 | 0.0121 ± 0.0001 | 99.98 ± 0.01 | 99.98 ± 0.02 |
| Freeze + nonvisual | 512 | EdgeSelfGen-v2 | 100.00 ± 0.00 | 2.863 ± 0.027 | 0.0110 ± 0.0003 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 512 | StaticSparse | 99.91 ± 0.15 | 2.815 ± 0.058 | 0.0114 ± 0.0002 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 512 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.703 ± 0.129 | 0.0111 ± 0.0003 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 512 | CausalTransformer | 100.00 ± 0.00 | 2.935 ± 0.187 | 0.0122 ± 0.0001 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Severe drag + low SoC | 512 | EdgeSelfGen-v2 | 99.39 ± 0.30 | 3.236 ± 0.137 | 0.0568 ± 0.0011 | 49.75 ± 0.41 | 66.45 ± 0.37 |
| Severe drag + low SoC | 512 | StaticSparse | 99.05 ± 0.15 | 3.196 ± 0.185 | 0.0638 ± 0.0088 | 49.56 ± 0.34 | 66.28 ± 0.30 |
| Severe drag + low SoC | 512 | Blind-Gated MambaSSM | 99.05 ± 0.40 | 2.893 ± 0.335 | 0.0879 ± 0.0129 | 49.75 ± 0.25 | 66.44 ± 0.23 |
| Severe drag + low SoC | 512 | CausalTransformer | 92.62 ± 6.55 | 2.893 ± 0.237 | 0.0493 ± 0.0007 | 50.10 ± 0.09 | 66.75 ± 0.08 |
| Glare + severe drag + low SoC | 512 | EdgeSelfGen-v2 | 99.74 ± 0.00 | 3.273 ± 0.132 | 0.0661 ± 0.0020 | 48.48 ± 2.49 | 65.28 ± 2.28 |
| Glare + severe drag + low SoC | 512 | StaticSparse | 99.57 ± 0.54 | 3.244 ± 0.241 | 0.0729 ± 0.0090 | 48.46 ± 2.41 | 65.26 ± 2.21 |
| Glare + severe drag + low SoC | 512 | Blind-Gated MambaSSM | 99.91 ± 0.15 | 2.911 ± 0.265 | 0.0884 ± 0.0126 | 49.42 ± 0.46 | 66.14 ± 0.41 |
| Glare + severe drag + low SoC | 512 | CausalTransformer | 100.00 ± 0.00 | 2.934 ± 0.249 | 0.0488 ± 0.0008 | 50.11 ± 0.10 | 66.76 ± 0.09 |
| Freeze + severe drag | 512 | EdgeSelfGen-v2 | 99.91 ± 0.15 | 3.253 ± 0.104 | 0.0648 ± 0.0032 | 74.82 ± 0.27 | 66.34 ± 0.49 |
| Freeze + severe drag | 512 | StaticSparse | 99.83 ± 0.30 | 3.121 ± 0.196 | 0.0733 ± 0.0079 | 74.82 ± 0.09 | 66.34 ± 0.16 |
| Freeze + severe drag | 512 | Blind-Gated MambaSSM | 99.91 ± 0.15 | 2.878 ± 0.206 | 0.0872 ± 0.0116 | 74.87 ± 0.18 | 66.44 ± 0.32 |
| Freeze + severe drag | 512 | CausalTransformer | 100.00 ± 0.00 | 2.833 ± 0.258 | 0.0490 ± 0.0004 | 75.06 ± 0.05 | 66.77 ± 0.08 |
| Glare + nonvisual | 256 | EdgeSelfGen-v2 | 100.00 ± 0.00 | 2.869 ± 0.085 | 0.0114 ± 0.0002 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Glare + nonvisual | 256 | StaticSparse | 100.00 ± 0.00 | 2.823 ± 0.111 | 0.0118 ± 0.0002 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Glare + nonvisual | 256 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.759 ± 0.091 | 0.0114 ± 0.0001 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Glare + nonvisual | 256 | CausalTransformer | 100.00 ± 0.00 | 2.959 ± 0.136 | 0.0124 ± 0.0001 | 100.00 ± 0.00 | 99.99 ± 0.01 |
| Mud + nonvisual | 256 | EdgeSelfGen-v2 | 99.48 ± 0.45 | 2.885 ± 0.066 | 0.0120 ± 0.0004 | 100.00 ± 0.00 | 99.99 ± 0.01 |
| Mud + nonvisual | 256 | StaticSparse | 99.48 ± 0.26 | 2.901 ± 0.003 | 0.0123 ± 0.0000 | 99.99 ± 0.01 | 99.99 ± 0.02 |
| Mud + nonvisual | 256 | Blind-Gated MambaSSM | 97.05 ± 1.23 | 2.695 ± 0.100 | 0.0114 ± 0.0002 | 100.00 ± 0.00 | 99.99 ± 0.01 |
| Mud + nonvisual | 256 | CausalTransformer | 94.18 ± 4.81 | 2.985 ± 0.172 | 0.0121 ± 0.0001 | 99.98 ± 0.01 | 99.98 ± 0.02 |
| Freeze + nonvisual | 256 | EdgeSelfGen-v2 | 100.00 ± 0.00 | 2.863 ± 0.027 | 0.0110 ± 0.0003 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 256 | StaticSparse | 99.91 ± 0.15 | 2.815 ± 0.058 | 0.0114 ± 0.0002 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 256 | Blind-Gated MambaSSM | 100.00 ± 0.00 | 2.703 ± 0.129 | 0.0111 ± 0.0003 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Freeze + nonvisual | 256 | CausalTransformer | 100.00 ± 0.00 | 2.935 ± 0.187 | 0.0122 ± 0.0001 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Glare + slope + low SoC | 512 | EdgeSelfGen-v2 | 100.00 ± 0.00 | 2.934 ± 0.056 | 0.0135 ± 0.0003 | 99.47 ± 0.22 | 99.47 ± 0.22 |
| Glare + slope + low SoC | 512 | StaticSparse | 100.00 ± 0.00 | 2.951 ± 0.165 | 0.0143 ± 0.0006 | 99.44 ± 0.22 | 99.44 ± 0.22 |
| Glare + slope + low SoC | 512 | Blind-Gated MambaSSM | 99.91 ± 0.15 | 2.663 ± 0.177 | 0.0137 ± 0.0002 | 99.50 ± 0.06 | 99.50 ± 0.06 |
| Glare + slope + low SoC | 512 | CausalTransformer | 100.00 ± 0.00 | 2.965 ± 0.188 | 0.0129 ± 0.0001 | 99.54 ± 0.15 | 99.54 ± 0.15 |

EdgeSelfGen's compound alert F1 in the severe-drag, glare and low-SoC cohort was 65.28 ± 2.28%. This cohort combines severe physical extrapolation with nominally familiar sensor failures.

## Continuous C++20 deployment

The run contains 200 synthetic episodes in each block and two blocks in Segment 5. The final stream uses world salt 64283, distinct from the seed-0 learning-rate pilot. One native model advances continuously. The simulator generates physical and safety feedback each tick and memory feedback at query time. The control loop uses fixed-length state and preallocated arrays. Four online variants share the same eligibility and update code. A two-frame confirmation uses raw stream-marker contrast and packet cosine similarity. A normalized waveform survives until the next confirmed packet at that address. Memory feedback updates normalized class centers once per query. Physical feedback updates a three-output residual head with diagonal second-moment preconditioning and a bounded decay of the learning rate. These updates use the predicted output at the current tick and the feedback that arrives after it.

EdgeSelfGen has two independently recruited groups. Their context prototypes compete over vibration, current, slip proxy, pitch, slip prediction innovation and the event envelope. Persistent novelty grows the resident pool from 16 to 20 to 24. The backbone retains its three active columns. The newest group's four narrow columns inherit projection rows at four retention ranks. One narrow column supplies a two-channel residual feature to its group head on each tick. Group 0's backbone and readout weights stay fixed. Group 1 consolidates after 90,000 physical updates and caps each address-class center at five updates. The newest recognized group is the only writable group. Each online control continually updates one unrestricted bank with the same optimizer and feedback.

The event representation uses the simulator's observable address-marker convention. It never reads the rule mapping or a stage ID. The novel rules have orthogonal code components with 0.40 projection-norm overlap with the old subspace. The continuous runner calls the same model through all six blocks. C++20 generates the examples and runs inference, adaptation, probing and timing.

| Block | Mode | Model | Recall % | Offset RMSE cm | Slip RMSE | Safety acc % | Safety F1 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 Nominal | Frozen | EdgeSelfGen-v2 | 100.00 ± 0.00 | 2.841 ± 0.080 | 0.0122 ± 0.0003 | 99.22 ± 0.09 | 98.84 ± 0.14 |
| 1 Nominal | Online | EdgeSelfGen-v2 | 100.00 ± 0.00 | 2.841 ± 0.080 | 0.0122 ± 0.0003 | 99.22 ± 0.09 | 98.84 ± 0.14 |
| 1 Nominal | Frozen | StaticSparse | 99.75 ± 0.25 | 2.861 ± 0.057 | 0.0132 ± 0.0004 | 99.20 ± 0.09 | 98.80 ± 0.13 |
| 1 Nominal | Online | StaticSparse | 100.00 ± 0.00 | 2.038 ± 0.041 | 0.0103 ± 0.0002 | 99.26 ± 0.07 | 98.90 ± 0.11 |
| 1 Nominal | Frozen | Blind-Gated MambaSSM | 98.17 ± 0.72 | 2.657 ± 0.016 | 0.0120 ± 0.0005 | 99.47 ± 0.07 | 99.21 ± 0.11 |
| 1 Nominal | Online | Blind-Gated MambaSSM | 99.75 ± 0.25 | 1.881 ± 0.049 | 0.0101 ± 0.0003 | 99.50 ± 0.04 | 99.25 ± 0.06 |
| 1 Nominal | Frozen | CausalTransformer | 99.83 ± 0.14 | 2.951 ± 0.193 | 0.0125 ± 0.0000 | 99.73 ± 0.01 | 99.59 ± 0.01 |
| 1 Nominal | Online | CausalTransformer | 100.00 ± 0.00 | 2.162 ± 0.059 | 0.0110 ± 0.0001 | 99.73 ± 0.01 | 99.60 ± 0.02 |
| 2 Camera failure | Frozen | EdgeSelfGen-v2 | 99.75 ± 0.25 | 2.916 ± 0.091 | 0.0122 ± 0.0003 | 99.26 ± 0.13 | 98.89 ± 0.19 |
| 2 Camera failure | Online | EdgeSelfGen-v2 | 99.75 ± 0.25 | 2.916 ± 0.091 | 0.0122 ± 0.0003 | 99.26 ± 0.13 | 98.89 ± 0.19 |
| 2 Camera failure | Frozen | StaticSparse | 99.83 ± 0.29 | 2.900 ± 0.126 | 0.0132 ± 0.0004 | 99.13 ± 0.07 | 98.71 ± 0.11 |
| 2 Camera failure | Online | StaticSparse | 100.00 ± 0.00 | 2.100 ± 0.015 | 0.0105 ± 0.0002 | 99.27 ± 0.04 | 98.90 ± 0.05 |
| 2 Camera failure | Frozen | Blind-Gated MambaSSM | 98.33 ± 0.38 | 2.713 ± 0.036 | 0.0122 ± 0.0004 | 99.50 ± 0.03 | 99.25 ± 0.04 |
| 2 Camera failure | Online | Blind-Gated MambaSSM | 100.00 ± 0.00 | 1.936 ± 0.031 | 0.0102 ± 0.0003 | 99.51 ± 0.04 | 99.27 ± 0.05 |
| 2 Camera failure | Frozen | CausalTransformer | 97.67 ± 2.16 | 3.018 ± 0.216 | 0.0124 ± 0.0002 | 99.74 ± 0.03 | 99.62 ± 0.04 |
| 2 Camera failure | Online | CausalTransformer | 100.00 ± 0.00 | 2.238 ± 0.086 | 0.0110 ± 0.0002 | 99.75 ± 0.02 | 99.62 ± 0.03 |
| 3 Rule 1 / slope | Frozen | EdgeSelfGen-v2 | 6.50 ± 0.87 | 3.051 ± 0.119 | 0.0250 ± 0.0054 | 97.64 ± 1.54 | 96.62 ± 2.12 |
| 3 Rule 1 / slope | Online | EdgeSelfGen-v2 | 91.58 ± 1.38 | 2.252 ± 0.131 | 0.0128 ± 0.0002 | 98.93 ± 0.21 | 98.42 ± 0.32 |
| 3 Rule 1 / slope | Frozen | StaticSparse | 5.83 ± 2.13 | 2.810 ± 0.211 | 0.0264 ± 0.0063 | 97.09 ± 1.75 | 95.87 ± 2.38 |
| 3 Rule 1 / slope | Online | StaticSparse | 92.00 ± 0.43 | 2.156 ± 0.048 | 0.0126 ± 0.0002 | 98.82 ± 0.02 | 98.25 ± 0.03 |
| 3 Rule 1 / slope | Frozen | Blind-Gated MambaSSM | 2.83 ± 0.58 | 2.654 ± 0.108 | 0.0157 ± 0.0007 | 98.86 ± 0.13 | 98.31 ± 0.19 |
| 3 Rule 1 / slope | Online | Blind-Gated MambaSSM | 92.00 ± 0.25 | 1.926 ± 0.050 | 0.0132 ± 0.0006 | 98.89 ± 0.10 | 98.36 ± 0.15 |
| 3 Rule 1 / slope | Frozen | CausalTransformer | 7.58 ± 8.04 | 3.603 ± 1.221 | 0.0132 ± 0.0000 | 99.35 ± 0.16 | 99.03 ± 0.24 |
| 3 Rule 1 / slope | Online | CausalTransformer | 92.33 ± 1.13 | 2.284 ± 0.086 | 0.0121 ± 0.0002 | 99.39 ± 0.15 | 99.09 ± 0.23 |
| 4 Rule 2 / severe drag | Frozen | EdgeSelfGen-v2 | 4.00 ± 1.30 | 3.390 ± 0.278 | 0.0277 ± 0.0091 | 67.55 ± 0.43 | 67.88 ± 0.68 |
| 4 Rule 2 / severe drag | Online | EdgeSelfGen-v2 | 92.67 ± 0.38 | 2.348 ± 0.067 | 0.0117 ± 0.0002 | 96.70 ± 0.11 | 97.54 ± 0.08 |
| 4 Rule 2 / severe drag | Frozen | StaticSparse | 3.83 ± 2.27 | 3.171 ± 0.303 | 0.0344 ± 0.0128 | 68.74 ± 1.12 | 69.43 ± 1.49 |
| 4 Rule 2 / severe drag | Online | StaticSparse | 92.17 ± 0.29 | 2.326 ± 0.072 | 0.0123 ± 0.0004 | 96.26 ± 0.37 | 97.20 ± 0.28 |
| 4 Rule 2 / severe drag | Frozen | Blind-Gated MambaSSM | 1.75 ± 1.52 | 2.780 ± 0.129 | 0.0823 ± 0.0123 | 66.69 ± 0.47 | 66.64 ± 0.65 |
| 4 Rule 2 / severe drag | Online | Blind-Gated MambaSSM | 92.00 ± 0.00 | 2.022 ± 0.033 | 0.0144 ± 0.0018 | 94.79 ± 1.22 | 96.08 ± 0.92 |
| 4 Rule 2 / severe drag | Frozen | CausalTransformer | 0.75 ± 0.00 | 3.832 ± 1.645 | 0.0476 ± 0.0003 | 67.33 ± 0.17 | 67.44 ± 0.23 |
| 4 Rule 2 / severe drag | Online | CausalTransformer | 92.00 ± 0.00 | 2.256 ± 0.106 | 0.0115 ± 0.0002 | 97.62 ± 0.80 | 98.21 ± 0.61 |
| 5a Return nominal | Frozen | EdgeSelfGen-v2 | 99.83 ± 0.14 | 2.827 ± 0.118 | 0.0130 ± 0.0005 | 99.25 ± 0.15 | 98.88 ± 0.22 |
| 5a Return nominal | Online | EdgeSelfGen-v2 | 99.83 ± 0.14 | 2.826 ± 0.116 | 0.0130 ± 0.0005 | 99.24 ± 0.15 | 98.87 ± 0.22 |
| 5a Return nominal | Frozen | StaticSparse | 99.83 ± 0.29 | 2.864 ± 0.034 | 0.0142 ± 0.0009 | 99.17 ± 0.10 | 98.76 ± 0.15 |
| 5a Return nominal | Online | StaticSparse | 99.83 ± 0.29 | 2.110 ± 0.026 | 0.0112 ± 0.0002 | 99.10 ± 0.16 | 98.66 ± 0.23 |
| 5a Return nominal | Frozen | Blind-Gated MambaSSM | 98.08 ± 1.63 | 2.630 ± 0.048 | 0.0118 ± 0.0005 | 99.51 ± 0.03 | 99.27 ± 0.04 |
| 5a Return nominal | Online | Blind-Gated MambaSSM | 99.92 ± 0.14 | 1.922 ± 0.036 | 0.0126 ± 0.0006 | 99.31 ± 0.26 | 98.97 ± 0.39 |
| 5a Return nominal | Frozen | CausalTransformer | 99.67 ± 0.14 | 2.946 ± 0.189 | 0.0125 ± 0.0001 | 99.74 ± 0.03 | 99.61 ± 0.04 |
| 5a Return nominal | Online | CausalTransformer | 100.00 ± 0.00 | 2.241 ± 0.082 | 0.0124 ± 0.0000 | 99.61 ± 0.03 | 99.42 ± 0.04 |
| 5b Return rule 1 / slope | Frozen | EdgeSelfGen-v2 | 5.33 ± 0.80 | 3.074 ± 0.197 | 0.0249 ± 0.0041 | 96.50 ± 3.48 | 95.19 ± 4.55 |
| 5b Return rule 1 / slope | Online | EdgeSelfGen-v2 | 99.08 ± 1.59 | 2.668 ± 0.339 | 0.0170 ± 0.0011 | 98.90 ± 0.10 | 98.37 ± 0.14 |
| 5b Return rule 1 / slope | Frozen | StaticSparse | 5.83 ± 1.63 | 2.787 ± 0.228 | 0.0262 ± 0.0055 | 96.23 ± 3.51 | 94.82 ± 4.58 |
| 5b Return rule 1 / slope | Online | StaticSparse | 92.67 ± 0.14 | 2.174 ± 0.006 | 0.0123 ± 0.0006 | 98.80 ± 0.08 | 98.22 ± 0.12 |
| 5b Return rule 1 / slope | Frozen | Blind-Gated MambaSSM | 2.00 ± 1.15 | 2.648 ± 0.080 | 0.0158 ± 0.0005 | 98.83 ± 0.03 | 98.27 ± 0.05 |
| 5b Return rule 1 / slope | Online | Blind-Gated MambaSSM | 92.17 ± 0.29 | 1.944 ± 0.037 | 0.0130 ± 0.0002 | 98.86 ± 0.07 | 98.31 ± 0.11 |
| 5b Return rule 1 / slope | Frozen | CausalTransformer | 7.42 ± 7.26 | 3.749 ± 1.443 | 0.0130 ± 0.0001 | 99.40 ± 0.03 | 99.11 ± 0.05 |
| 5b Return rule 1 / slope | Online | CausalTransformer | 92.67 ± 0.76 | 2.284 ± 0.115 | 0.0118 ± 0.0001 | 99.27 ± 0.01 | 98.92 ± 0.01 |

### First and last 20% of each block

A negative change in RMSE indicates improvement.

| Block | Model | Mode | Recall % | Offset RMSE cm | Slip RMSE | Safety acc % | Safety F1 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 Nominal | EdgeSelfGen-v2 | Frozen | 100.00 ± 0.00 → 100.00 ± 0.00 (Δ 0.00 ± 0.00) | 2.730 ± 0.140 → 2.873 ± 0.191 (Δ 0.143 ± 0.266) | 0.0121 ± 0.0005 → 0.0120 ± 0.0007 (Δ -0.0002 ± 0.0002) | 99.23 ± 0.10 → 99.31 ± 0.22 (Δ 0.07 ± 0.13) | 98.82 ± 0.16 → 99.01 ± 0.30 (Δ 0.19 ± 0.18) |
| 1 Nominal | EdgeSelfGen-v2 | Online | 100.00 ± 0.00 → 100.00 ± 0.00 (Δ 0.00 ± 0.00) | 2.730 ± 0.140 → 2.873 ± 0.191 (Δ 0.143 ± 0.266) | 0.0121 ± 0.0005 → 0.0120 ± 0.0007 (Δ -0.0002 ± 0.0002) | 99.23 ± 0.10 → 99.31 ± 0.22 (Δ 0.07 ± 0.13) | 98.82 ± 0.16 → 99.01 ± 0.30 (Δ 0.19 ± 0.18) |
| 1 Nominal | StaticSparse | Frozen | 99.58 ± 0.72 → 100.00 ± 0.00 (Δ 0.42 ± 0.72) | 2.843 ± 0.159 → 2.910 ± 0.111 (Δ 0.067 ± 0.197) | 0.0134 ± 0.0006 → 0.0128 ± 0.0007 (Δ -0.0007 ± 0.0006) | 99.19 ± 0.22 → 99.20 ± 0.20 (Δ 0.01 ± 0.13) | 98.75 ± 0.34 → 98.86 ± 0.28 (Δ 0.11 ± 0.20) |
| 1 Nominal | StaticSparse | Online | 100.00 ± 0.00 → 100.00 ± 0.00 (Δ 0.00 ± 0.00) | 1.905 ± 0.080 → 2.086 ± 0.063 (Δ 0.182 ± 0.032) | 0.0093 ± 0.0003 → 0.0102 ± 0.0005 (Δ 0.0009 ± 0.0004) | 99.30 ± 0.13 → 99.27 ± 0.19 (Δ -0.03 ± 0.08) | 98.92 ± 0.21 → 98.95 ± 0.27 (Δ 0.03 ± 0.11) |
| 1 Nominal | Blind-Gated MambaSSM | Frozen | 97.08 ± 2.60 → 97.92 ± 0.72 (Δ 0.83 ± 1.91) | 2.611 ± 0.111 → 2.732 ± 0.099 (Δ 0.121 ± 0.205) | 0.0121 ± 0.0006 → 0.0116 ± 0.0005 (Δ -0.0005 ± 0.0002) | 99.51 ± 0.04 → 99.52 ± 0.12 (Δ 0.00 ± 0.16) | 99.25 ± 0.07 → 99.31 ± 0.17 (Δ 0.06 ± 0.23) |
| 1 Nominal | Blind-Gated MambaSSM | Online | 98.75 ± 1.25 → 100.00 ± 0.00 (Δ 1.25 ± 1.25) | 1.773 ± 0.072 → 1.897 ± 0.083 (Δ 0.124 ± 0.048) | 0.0098 ± 0.0003 → 0.0099 ± 0.0002 (Δ 0.0000 ± 0.0004) | 99.53 ± 0.07 → 99.54 ± 0.09 (Δ 0.01 ± 0.15) | 99.28 ± 0.10 → 99.34 ± 0.13 (Δ 0.06 ± 0.22) |
| 1 Nominal | CausalTransformer | Frozen | 100.00 ± 0.00 → 99.58 ± 0.72 (Δ -0.42 ± 0.72) | 2.893 ± 0.244 → 2.990 ± 0.179 (Δ 0.097 ± 0.209) | 0.0126 ± 0.0002 → 0.0123 ± 0.0002 (Δ -0.0003 ± 0.0003) | 99.75 ± 0.01 → 99.74 ± 0.06 (Δ -0.00 ± 0.07) | 99.61 ± 0.01 → 99.63 ± 0.08 (Δ 0.02 ± 0.10) |
| 1 Nominal | CausalTransformer | Online | 100.00 ± 0.00 → 100.00 ± 0.00 (Δ 0.00 ± 0.00) | 2.034 ± 0.062 → 2.157 ± 0.047 (Δ 0.123 ± 0.096) | 0.0110 ± 0.0003 → 0.0109 ± 0.0004 (Δ -0.0000 ± 0.0004) | 99.77 ± 0.02 → 99.74 ± 0.08 (Δ -0.03 ± 0.06) | 99.64 ± 0.03 → 99.62 ± 0.11 (Δ -0.02 ± 0.09) |
| 2 Camera failure | EdgeSelfGen-v2 | Frozen | 100.00 ± 0.00 → 99.58 ± 0.72 (Δ -0.42 ± 0.72) | 2.812 ± 0.118 → 2.888 ± 0.193 (Δ 0.076 ± 0.259) | 0.0121 ± 0.0002 → 0.0118 ± 0.0004 (Δ -0.0003 ± 0.0005) | 99.19 ± 0.04 → 99.38 ± 0.10 (Δ 0.19 ± 0.06) | 98.76 ± 0.06 → 99.11 ± 0.14 (Δ 0.35 ± 0.09) |
| 2 Camera failure | EdgeSelfGen-v2 | Online | 100.00 ± 0.00 → 99.58 ± 0.72 (Δ -0.42 ± 0.72) | 2.812 ± 0.118 → 2.888 ± 0.193 (Δ 0.076 ± 0.259) | 0.0121 ± 0.0002 → 0.0118 ± 0.0004 (Δ -0.0003 ± 0.0005) | 99.19 ± 0.04 → 99.38 ± 0.10 (Δ 0.19 ± 0.06) | 98.76 ± 0.06 → 99.11 ± 0.14 (Δ 0.35 ± 0.09) |
| 2 Camera failure | StaticSparse | Frozen | 99.58 ± 0.72 → 100.00 ± 0.00 (Δ 0.42 ± 0.72) | 2.797 ± 0.103 → 2.940 ± 0.234 (Δ 0.144 ± 0.173) | 0.0133 ± 0.0003 → 0.0129 ± 0.0004 (Δ -0.0004 ± 0.0005) | 99.02 ± 0.39 → 99.36 ± 0.16 (Δ 0.35 ± 0.52) | 98.50 ± 0.58 → 99.09 ± 0.23 (Δ 0.59 ± 0.77) |
| 2 Camera failure | StaticSparse | Online | 100.00 ± 0.00 → 100.00 ± 0.00 (Δ 0.00 ± 0.00) | 2.077 ± 0.016 → 2.088 ± 0.125 (Δ 0.010 ± 0.135) | 0.0103 ± 0.0002 → 0.0105 ± 0.0006 (Δ 0.0002 ± 0.0006) | 99.19 ± 0.20 → 99.42 ± 0.09 (Δ 0.23 ± 0.27) | 98.76 ± 0.30 → 99.17 ± 0.13 (Δ 0.41 ± 0.40) |
| 2 Camera failure | Blind-Gated MambaSSM | Frozen | 98.75 ± 0.00 → 96.67 ± 2.60 (Δ -2.08 ± 2.60) | 2.687 ± 0.037 → 2.734 ± 0.088 (Δ 0.047 ± 0.088) | 0.0121 ± 0.0004 → 0.0121 ± 0.0007 (Δ -0.0000 ± 0.0004) | 99.49 ± 0.03 → 99.55 ± 0.05 (Δ 0.06 ± 0.08) | 99.22 ± 0.04 → 99.36 ± 0.08 (Δ 0.14 ± 0.12) |
| 2 Camera failure | Blind-Gated MambaSSM | Online | 100.00 ± 0.00 → 100.00 ± 0.00 (Δ 0.00 ± 0.00) | 1.937 ± 0.026 → 1.917 ± 0.073 (Δ -0.020 ± 0.089) | 0.0100 ± 0.0003 → 0.0102 ± 0.0005 (Δ 0.0002 ± 0.0004) | 99.52 ± 0.06 → 99.56 ± 0.04 (Δ 0.04 ± 0.07) | 99.26 ± 0.09 → 99.37 ± 0.06 (Δ 0.10 ± 0.10) |
| 2 Camera failure | CausalTransformer | Frozen | 97.92 ± 3.61 → 98.33 ± 1.44 (Δ 0.42 ± 3.15) | 2.986 ± 0.242 → 2.955 ± 0.268 (Δ -0.031 ± 0.061) | 0.0125 ± 0.0001 → 0.0123 ± 0.0002 (Δ -0.0002 ± 0.0002) | 99.76 ± 0.05 → 99.78 ± 0.04 (Δ 0.02 ± 0.07) | 99.62 ± 0.08 → 99.68 ± 0.06 (Δ 0.06 ± 0.10) |
| 2 Camera failure | CausalTransformer | Online | 100.00 ± 0.00 → 100.00 ± 0.00 (Δ 0.00 ± 0.00) | 2.256 ± 0.093 → 2.197 ± 0.174 (Δ -0.059 ± 0.159) | 0.0110 ± 0.0001 → 0.0108 ± 0.0003 (Δ -0.0001 ± 0.0002) | 99.76 ± 0.04 → 99.78 ± 0.02 (Δ 0.02 ± 0.05) | 99.63 ± 0.06 → 99.68 ± 0.03 (Δ 0.05 ± 0.08) |
| 3 Rule 1 / slope | EdgeSelfGen-v2 | Frozen | 6.67 ± 1.91 → 6.67 ± 2.60 (Δ 0.00 ± 4.51) | 3.068 ± 0.085 → 3.183 ± 0.232 (Δ 0.115 ± 0.299) | 0.0259 ± 0.0054 → 0.0247 ± 0.0058 (Δ -0.0012 ± 0.0010) | 97.43 ± 1.66 → 97.55 ± 0.90 (Δ 0.12 ± 1.01) | 96.22 ± 2.35 → 96.61 ± 1.19 (Δ 0.39 ± 1.50) |
| 3 Rule 1 / slope | EdgeSelfGen-v2 | Online | 63.33 ± 1.91 → 97.92 ± 3.61 (Δ 34.58 ± 5.20) | 1.984 ± 0.062 → 2.671 ± 0.363 (Δ 0.687 ± 0.302) | 0.0109 ± 0.0004 → 0.0162 ± 0.0009 (Δ 0.0054 ± 0.0009) | 98.77 ± 0.58 → 98.63 ± 0.38 (Δ -0.14 ± 0.79) | 98.14 ± 0.86 → 98.07 ± 0.53 (Δ -0.08 ± 1.14) |
| 3 Rule 1 / slope | StaticSparse | Frozen | 6.67 ± 0.72 → 6.25 ± 4.51 (Δ -0.42 ± 3.82) | 2.826 ± 0.164 → 2.964 ± 0.306 (Δ 0.137 ± 0.342) | 0.0268 ± 0.0063 → 0.0265 ± 0.0063 (Δ -0.0003 ± 0.0015) | 96.42 ± 2.65 → 96.97 ± 1.44 (Δ 0.54 ± 2.67) | 94.87 ± 3.59 → 95.86 ± 1.90 (Δ 0.99 ± 3.59) |
| 3 Rule 1 / slope | StaticSparse | Online | 62.50 ± 1.25 → 100.00 ± 0.00 (Δ 37.50 ± 1.25) | 2.165 ± 0.051 → 2.173 ± 0.080 (Δ 0.008 ± 0.046) | 0.0130 ± 0.0003 → 0.0121 ± 0.0002 (Δ -0.0008 ± 0.0004) | 98.57 ± 0.38 → 98.39 ± 0.79 (Δ -0.18 ± 1.10) | 97.84 ± 0.56 → 97.74 ± 1.07 (Δ -0.10 ± 1.53) |
| 3 Rule 1 / slope | Blind-Gated MambaSSM | Frozen | 2.92 ± 2.89 → 2.92 ± 3.15 (Δ 0.00 ± 5.73) | 2.724 ± 0.155 → 2.683 ± 0.091 (Δ -0.041 ± 0.079) | 0.0158 ± 0.0008 → 0.0156 ± 0.0004 (Δ -0.0003 ± 0.0004) | 98.71 ± 0.58 → 98.62 ± 0.58 (Δ -0.09 ± 0.84) | 98.04 ± 0.86 → 98.05 ± 0.81 (Δ 0.01 ± 1.21) |
| 3 Rule 1 / slope | Blind-Gated MambaSSM | Online | 62.50 ± 2.17 → 100.00 ± 0.00 (Δ 37.50 ± 2.17) | 1.954 ± 0.074 → 1.933 ± 0.071 (Δ -0.021 ± 0.082) | 0.0144 ± 0.0009 → 0.0123 ± 0.0005 (Δ -0.0022 ± 0.0004) | 98.72 ± 0.50 → 98.56 ± 0.61 (Δ -0.16 ± 0.87) | 98.06 ± 0.73 → 97.98 ± 0.84 (Δ -0.09 ± 1.23) |
| 3 Rule 1 / slope | CausalTransformer | Frozen | 6.67 ± 8.32 → 7.92 ± 6.41 (Δ 1.25 ± 2.50) | 3.631 ± 1.172 → 3.494 ± 0.890 (Δ -0.137 ± 0.291) | 0.0132 ± 0.0004 → 0.0130 ± 0.0002 (Δ -0.0003 ± 0.0005) | 99.25 ± 0.46 → 99.05 ± 0.42 (Δ -0.20 ± 0.67) | 98.86 ± 0.69 → 98.65 ± 0.58 (Δ -0.20 ± 0.97) |
| 3 Rule 1 / slope | CausalTransformer | Online | 64.17 ± 2.89 → 100.00 ± 0.00 (Δ 35.83 ± 2.89) | 2.340 ± 0.148 → 2.284 ± 0.036 (Δ -0.056 ± 0.112) | 0.0130 ± 0.0005 → 0.0116 ± 0.0002 (Δ -0.0014 ± 0.0003) | 99.24 ± 0.47 → 99.07 ± 0.47 (Δ -0.17 ± 0.72) | 98.84 ± 0.71 → 98.69 ± 0.65 (Δ -0.16 ± 1.04) |
| 4 Rule 2 / severe drag | EdgeSelfGen-v2 | Frozen | 5.00 ± 2.50 → 1.67 ± 0.72 (Δ -3.33 ± 3.15) | 3.424 ± 0.339 → 3.483 ± 0.337 (Δ 0.059 ± 0.094) | 0.0349 ± 0.0091 → 0.0243 ± 0.0086 (Δ -0.0106 ± 0.0032) | 67.90 ± 0.17 → 68.16 ± 0.45 (Δ 0.26 ± 0.57) | 67.43 ± 0.26 → 69.26 ± 0.64 (Δ 1.83 ± 0.62) |
| 4 Rule 2 / severe drag | EdgeSelfGen-v2 | Online | 67.08 ± 2.60 → 100.00 ± 0.00 (Δ 32.92 ± 2.60) | 2.241 ± 0.019 → 2.382 ± 0.064 (Δ 0.141 ± 0.045) | 0.0129 ± 0.0004 → 0.0111 ± 0.0003 (Δ -0.0018 ± 0.0004) | 97.85 ± 0.42 → 95.83 ± 0.86 (Δ -2.01 ± 1.13) | 98.35 ± 0.32 → 96.93 ± 0.63 (Δ -1.42 ± 0.84) |
| 4 Rule 2 / severe drag | StaticSparse | Frozen | 4.17 ± 3.61 → 4.58 ± 3.15 (Δ 0.42 ± 5.05) | 3.051 ± 0.219 → 3.161 ± 0.358 (Δ 0.110 ± 0.141) | 0.0413 ± 0.0127 → 0.0314 ± 0.0121 (Δ -0.0099 ± 0.0012) | 69.42 ± 3.02 → 69.15 ± 1.19 (Δ -0.27 ± 2.95) | 69.43 ± 3.81 → 70.50 ± 1.55 (Δ 1.07 ± 3.79) |
| 4 Rule 2 / severe drag | StaticSparse | Online | 64.58 ± 0.72 → 100.00 ± 0.00 (Δ 35.42 ± 0.72) | 2.371 ± 0.031 → 2.289 ± 0.060 (Δ -0.082 ± 0.056) | 0.0141 ± 0.0007 → 0.0116 ± 0.0006 (Δ -0.0025 ± 0.0004) | 95.89 ± 0.73 → 96.21 ± 0.56 (Δ 0.31 ± 1.15) | 96.83 ± 0.56 → 97.20 ± 0.41 (Δ 0.37 ± 0.87) |
| 4 Rule 2 / severe drag | Blind-Gated MambaSSM | Frozen | 0.83 ± 0.72 → 2.08 ± 2.60 (Δ 1.25 ± 2.17) | 2.733 ± 0.145 → 2.851 ± 0.142 (Δ 0.118 ± 0.033) | 0.0825 ± 0.0131 → 0.0817 ± 0.0122 (Δ -0.0008 ± 0.0017) | 67.35 ± 0.39 → 67.17 ± 0.46 (Δ -0.18 ± 0.18) | 66.51 ± 0.55 → 67.92 ± 0.61 (Δ 1.41 ± 0.22) |
| 4 Rule 2 / severe drag | Blind-Gated MambaSSM | Online | 63.75 ± 1.25 → 100.00 ± 0.00 (Δ 36.25 ± 1.25) | 2.023 ± 0.081 → 2.048 ± 0.085 (Δ 0.024 ± 0.033) | 0.0177 ± 0.0031 → 0.0131 ± 0.0013 (Δ -0.0046 ± 0.0020) | 94.12 ± 2.94 → 94.51 ± 1.01 (Δ 0.39 ± 2.57) | 95.41 ± 2.33 → 95.92 ± 0.74 (Δ 0.52 ± 2.07) |
| 4 Rule 2 / severe drag | CausalTransformer | Frozen | 0.00 ± 0.00 → 0.42 ± 0.72 (Δ 0.42 ± 0.72) | 3.646 ± 1.410 → 4.040 ± 1.858 (Δ 0.394 ± 0.449) | 0.0475 ± 0.0005 → 0.0476 ± 0.0007 (Δ 0.0001 ± 0.0003) | 67.78 ± 0.04 → 67.79 ± 0.21 (Δ 0.01 ± 0.24) | 67.06 ± 0.06 → 68.66 ± 0.27 (Δ 1.60 ± 0.30) |
| 4 Rule 2 / severe drag | CausalTransformer | Online | 63.75 ± 1.25 → 100.00 ± 0.00 (Δ 36.25 ± 1.25) | 2.293 ± 0.172 → 2.280 ± 0.132 (Δ -0.013 ± 0.045) | 0.0129 ± 0.0005 → 0.0110 ± 0.0002 (Δ -0.0019 ± 0.0003) | 95.89 ± 2.39 → 98.41 ± 0.68 (Δ 2.52 ± 2.11) | 96.80 ± 1.87 → 98.82 ± 0.50 (Δ 2.02 ± 1.65) |
| 5a Return nominal | EdgeSelfGen-v2 | Frozen | 99.58 ± 0.72 → 100.00 ± 0.00 (Δ 0.42 ± 0.72) | 2.900 ± 0.040 → 2.822 ± 0.209 (Δ -0.078 ± 0.169) | 0.0160 ± 0.0016 → 0.0118 ± 0.0001 (Δ -0.0042 ± 0.0016) | 99.27 ± 0.21 → 99.26 ± 0.11 (Δ -0.01 ± 0.12) | 98.87 ± 0.32 → 98.94 ± 0.15 (Δ 0.06 ± 0.20) |
| 5a Return nominal | EdgeSelfGen-v2 | Online | 99.58 ± 0.72 → 100.00 ± 0.00 (Δ 0.42 ± 0.72) | 2.896 ± 0.031 → 2.822 ± 0.209 (Δ -0.074 ± 0.178) | 0.0161 ± 0.0018 → 0.0118 ± 0.0001 (Δ -0.0043 ± 0.0017) | 99.25 ± 0.21 → 99.26 ± 0.11 (Δ 0.01 ± 0.12) | 98.84 ± 0.31 → 98.94 ± 0.15 (Δ 0.09 ± 0.18) |
| 5a Return nominal | StaticSparse | Frozen | 99.17 ± 1.44 → 100.00 ± 0.00 (Δ 0.83 ± 1.44) | 2.955 ± 0.054 → 2.963 ± 0.158 (Δ 0.008 ± 0.201) | 0.0178 ± 0.0014 → 0.0132 ± 0.0008 (Δ -0.0046 ± 0.0010) | 99.17 ± 0.17 → 99.24 ± 0.03 (Δ 0.08 ± 0.15) | 98.72 ± 0.27 → 98.91 ± 0.04 (Δ 0.20 ± 0.23) |
| 5a Return nominal | StaticSparse | Online | 99.17 ± 1.44 → 100.00 ± 0.00 (Δ 0.83 ± 1.44) | 2.260 ± 0.035 → 2.130 ± 0.051 (Δ -0.131 ± 0.068) | 0.0134 ± 0.0007 → 0.0104 ± 0.0003 (Δ -0.0030 ± 0.0007) | 98.85 ± 0.29 → 99.25 ± 0.09 (Δ 0.41 ± 0.21) | 98.23 ± 0.45 → 98.93 ± 0.13 (Δ 0.70 ± 0.34) |
| 5a Return nominal | Blind-Gated MambaSSM | Frozen | 99.17 ± 0.72 → 98.75 ± 0.00 (Δ -0.42 ± 0.72) | 2.642 ± 0.041 → 2.604 ± 0.062 (Δ -0.038 ± 0.043) | 0.0124 ± 0.0008 → 0.0115 ± 0.0005 (Δ -0.0009 ± 0.0003) | 99.49 ± 0.01 → 99.45 ± 0.06 (Δ -0.04 ± 0.05) | 99.22 ± 0.01 → 99.21 ± 0.08 (Δ -0.01 ± 0.07) |
| 5a Return nominal | Blind-Gated MambaSSM | Online | 99.58 ± 0.72 → 100.00 ± 0.00 (Δ 0.42 ± 0.72) | 1.980 ± 0.056 → 1.913 ± 0.064 (Δ -0.067 ± 0.084) | 0.0178 ± 0.0023 → 0.0102 ± 0.0005 (Δ -0.0076 ± 0.0018) | 98.73 ± 1.04 → 99.48 ± 0.03 (Δ 0.75 ± 1.01) | 98.05 ± 1.61 → 99.26 ± 0.05 (Δ 1.21 ± 1.57) |
| 5a Return nominal | CausalTransformer | Frozen | 100.00 ± 0.00 → 99.58 ± 0.72 (Δ -0.42 ± 0.72) | 3.029 ± 0.226 → 2.941 ± 0.154 (Δ -0.088 ± 0.077) | 0.0127 ± 0.0001 → 0.0123 ± 0.0002 (Δ -0.0004 ± 0.0002) | 99.74 ± 0.03 → 99.75 ± 0.06 (Δ 0.02 ± 0.03) | 99.59 ± 0.04 → 99.65 ± 0.09 (Δ 0.05 ± 0.05) |
| 5a Return nominal | CausalTransformer | Online | 100.00 ± 0.00 → 100.00 ± 0.00 (Δ 0.00 ± 0.00) | 2.346 ± 0.109 → 2.276 ± 0.151 (Δ -0.070 ± 0.047) | 0.0168 ± 0.0003 → 0.0109 ± 0.0002 (Δ -0.0060 ± 0.0005) | 99.38 ± 0.06 → 99.68 ± 0.09 (Δ 0.30 ± 0.13) | 99.05 ± 0.09 → 99.54 ± 0.12 (Δ 0.49 ± 0.19) |
| 5b Return rule 1 / slope | EdgeSelfGen-v2 | Frozen | 5.00 ± 1.25 → 5.00 ± 2.50 (Δ 0.00 ± 2.17) | 3.002 ± 0.313 → 3.122 ± 0.277 (Δ 0.120 ± 0.230) | 0.0257 ± 0.0047 → 0.0244 ± 0.0029 (Δ -0.0013 ± 0.0020) | 96.17 ± 3.74 → 96.76 ± 3.12 (Δ 0.59 ± 0.91) | 94.62 ± 4.98 → 95.70 ± 3.94 (Δ 1.08 ± 1.40) |
| 5b Return rule 1 / slope | EdgeSelfGen-v2 | Online | 99.58 ± 0.72 → 98.75 ± 2.17 (Δ -0.83 ± 1.44) | 2.582 ± 0.220 → 2.692 ± 0.325 (Δ 0.110 ± 0.186) | 0.0174 ± 0.0006 → 0.0174 ± 0.0015 (Δ 0.0000 ± 0.0010) | 98.95 ± 0.19 → 98.90 ± 0.57 (Δ -0.04 ± 0.76) | 98.39 ± 0.29 → 98.45 ± 0.80 (Δ 0.06 ± 1.08) |
| 5b Return rule 1 / slope | StaticSparse | Frozen | 7.92 ± 3.61 → 4.58 ± 1.91 (Δ -3.33 ± 5.20) | 2.749 ± 0.210 → 2.931 ± 0.551 (Δ 0.182 ± 0.345) | 0.0269 ± 0.0057 → 0.0261 ± 0.0056 (Δ -0.0007 ± 0.0021) | 96.07 ± 2.63 → 96.64 ± 3.02 (Δ 0.57 ± 0.55) | 94.38 ± 3.55 → 95.52 ± 3.84 (Δ 1.14 ± 0.62) |
| 5b Return rule 1 / slope | StaticSparse | Online | 65.00 ± 2.17 → 100.00 ± 0.00 (Δ 35.00 ± 2.17) | 2.141 ± 0.044 → 2.228 ± 0.097 (Δ 0.086 ± 0.082) | 0.0128 ± 0.0005 → 0.0125 ± 0.0008 (Δ -0.0003 ± 0.0005) | 98.49 ± 0.44 → 98.86 ± 0.59 (Δ 0.37 ± 0.97) | 97.72 ± 0.65 → 98.38 ± 0.82 (Δ 0.67 ± 1.39) |
| 5b Return rule 1 / slope | Blind-Gated MambaSSM | Frozen | 3.33 ± 1.91 → 1.67 ± 0.72 (Δ -1.67 ± 1.44) | 2.685 ± 0.094 → 2.620 ± 0.109 (Δ -0.064 ± 0.096) | 0.0158 ± 0.0010 → 0.0158 ± 0.0003 (Δ 0.0000 ± 0.0012) | 98.86 ± 0.24 → 98.86 ± 0.47 (Δ -0.00 ± 0.63) | 98.25 ± 0.37 → 98.37 ± 0.65 (Δ 0.12 ± 0.91) |
| 5b Return rule 1 / slope | Blind-Gated MambaSSM | Online | 62.50 ± 1.25 → 100.00 ± 0.00 (Δ 37.50 ± 1.25) | 1.925 ± 0.036 → 1.958 ± 0.067 (Δ 0.033 ± 0.037) | 0.0133 ± 0.0002 → 0.0132 ± 0.0002 (Δ -0.0001 ± 0.0004) | 98.88 ± 0.06 → 98.98 ± 0.50 (Δ 0.10 ± 0.51) | 98.29 ± 0.09 → 98.55 ± 0.69 (Δ 0.26 ± 0.72) |
| 5b Return rule 1 / slope | CausalTransformer | Frozen | 6.67 ± 7.32 → 7.50 ± 8.66 (Δ 0.83 ± 1.91) | 3.744 ± 1.489 → 3.506 ± 0.944 (Δ -0.238 ± 0.560) | 0.0128 ± 0.0002 → 0.0132 ± 0.0002 (Δ 0.0004 ± 0.0003) | 99.50 ± 0.21 → 99.40 ± 0.47 (Δ -0.10 ± 0.68) | 99.24 ± 0.33 → 99.15 ± 0.66 (Δ -0.09 ± 0.98) |
| 5b Return rule 1 / slope | CausalTransformer | Online | 65.00 ± 5.45 → 100.00 ± 0.00 (Δ 35.00 ± 5.45) | 2.230 ± 0.199 → 2.365 ± 0.120 (Δ 0.135 ± 0.081) | 0.0128 ± 0.0005 → 0.0118 ± 0.0001 (Δ -0.0011 ± 0.0006) | 99.16 ± 0.17 → 99.30 ± 0.48 (Δ 0.13 ± 0.64) | 98.73 ± 0.25 → 99.01 ± 0.68 (Δ 0.28 ± 0.91) |

### Matched return-to-old probes

Frozen checkpoint copies at acquisition and after the final segment replay matched evaluation inputs without learning. Each probe starts with clean recurrent state. Earlier-rule probes include 160 ticks of context warmup that are excluded from scoring. Zero forgetting requires nondecreasing recall and nonincreasing offset and slip RMSE within each paired seed. The native run above also reports the unsplit continuous return segments, including transitions.

| Model | Probe | Mode | Acq. recall % | Acq. offset cm | Acq. slip | Δ recall pp | Δ offset cm | Δ slip | Zero-forgetting seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EdgeSelfGen-v2 | Nominal | Frozen | 100.00 ± 0.00 | 2.810 ± 0.089 | 0.0117 ± 0.0006 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| EdgeSelfGen-v2 | Earlier rule + slope | Frozen | 5.47 ± 2.82 | 3.395 ± 0.169 | 0.0253 ± 0.0042 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| EdgeSelfGen-v2 | Nominal | Online | 100.00 ± 0.00 | 2.810 ± 0.089 | 0.0117 ± 0.0006 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| EdgeSelfGen-v2 | Earlier rule + slope | Online | 98.44 ± 2.71 | 2.913 ± 0.281 | 0.0180 ± 0.0023 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| StaticSparse | Nominal | Frozen | 100.00 ± 0.00 | 2.817 ± 0.016 | 0.0118 ± 0.0006 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| StaticSparse | Earlier rule + slope | Frozen | 4.17 ± 2.26 | 3.087 ± 0.353 | 0.0255 ± 0.0034 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| StaticSparse | Nominal | Online | 100.00 ± 0.00 | 2.677 ± 0.250 | 0.0154 ± 0.0004 | 0.00 ± 0.00 | 0.359 ± 0.513 | 0.0103 ± 0.0063 | 0/3 |
| StaticSparse | Earlier rule + slope | Online | 99.74 ± 0.45 | 2.767 ± 0.117 | 0.0195 ± 0.0016 | 0.00 ± 0.00 | 0.028 ± 0.143 | 0.0031 ± 0.0027 | 0/3 |
| Blind-Gated MambaSSM | Nominal | Frozen | 100.00 ± 0.00 | 2.657 ± 0.145 | 0.0112 ± 0.0003 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| Blind-Gated MambaSSM | Earlier rule + slope | Frozen | 2.60 ± 0.90 | 2.626 ± 0.133 | 0.0141 ± 0.0005 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| Blind-Gated MambaSSM | Nominal | Online | 100.00 ± 0.00 | 2.317 ± 0.102 | 0.0135 ± 0.0006 | 0.00 ± 0.00 | 0.229 ± 0.110 | 0.0164 ± 0.0028 | 0/3 |
| Blind-Gated MambaSSM | Earlier rule + slope | Online | 99.74 ± 0.45 | 2.427 ± 0.157 | 0.0205 ± 0.0027 | 0.00 ± 0.00 | -0.067 ± 0.317 | 0.0017 ± 0.0019 | 1/3 |
| CausalTransformer | Nominal | Frozen | 100.00 ± 0.00 | 2.950 ± 0.176 | 0.0124 ± 0.0003 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| CausalTransformer | Earlier rule + slope | Frozen | 8.59 ± 7.53 | 3.851 ± 1.657 | 0.0129 ± 0.0002 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 3/3 |
| CausalTransformer | Nominal | Online | 100.00 ± 0.00 | 2.674 ± 0.168 | 0.0141 ± 0.0005 | 0.00 ± 0.00 | -0.022 ± 0.062 | 0.0178 ± 0.0025 | 0/3 |
| CausalTransformer | Earlier rule + slope | Online | 99.74 ± 0.45 | 2.698 ± 0.284 | 0.0154 ± 0.0009 | 0.00 ± 0.00 | -0.072 ± 0.180 | 0.0004 ± 0.0016 | 1/3 |

Earlier-rule acquisition offset RMSE was 2.913 ± 0.281 cm in frozen matched probes. The online slope block reached 2.252 ± 0.131 cm while receiving per-tick feedback. These values measure the learned checkpoint and feedback-assisted tracking under different operating conditions.

| CPU | Seed | Tick at 20 resident | Tick at 24 resident | 5a in Group 0 | 5b in Group 1 | Group 1 fingerprint stable | Exact nominal return | Exact earlier-rule return |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| x86_64 | 0 | 230511 | 345703 | 99.91% | 99.90% | True | True | True |
| x86_64 | 1 | 230507 | 345706 | 99.91% | 99.91% | True | True | True |
| x86_64 | 2 | 230513 | 345700 | 99.91% | 99.91% | True | True | True |
| WSL2 ARM64 | 0 | 230511 | 345703 | 99.91% | 99.90% | True | True | True |
| WSL2 ARM64 | 1 | 230507 | 345706 | 99.91% | 99.91% | True | True | True |
| WSL2 ARM64 | 2 | 230513 | 345700 | 99.91% | 99.91% | True | True | True |

## Topology and timescale audit

Each null draw adds uniformly sampled unoccupied edges conditional on the initial edges and final count per destination column. Inter-column self-edges are excluded. Hub is the mean maximum receiver-feature indegree. The conditional null uses 4,096 draws and Holm correction across 12 comparisons.

| Seed | Graph | Statistic | Observed | Null mean ± SD | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | inside | Gini | 0.5838 | 0.2627 ± 0.0065 | 0.00024408 | 0.002929 |
| 0 | inside | Hub | 24.4375 | 8.8824 ± 0.2862 | 0.00024408 | 0.002929 |
| 0 | between | Gini | 0.8238 | 0.5101 ± 0.0115 | 0.00024408 | 0.002929 |
| 0 | between | Hub | 14.9375 | 3.7236 ± 0.1845 | 0.00024408 | 0.002929 |
| 1 | inside | Gini | 0.5937 | 0.2599 ± 0.0065 | 0.00024408 | 0.002929 |
| 1 | inside | Hub | 22.8125 | 8.7231 ± 0.2735 | 0.00024408 | 0.002929 |
| 1 | between | Gini | 0.7915 | 0.5118 ± 0.0115 | 0.00024408 | 0.002929 |
| 1 | between | Hub | 12.6875 | 3.7339 ± 0.1839 | 0.00024408 | 0.002929 |
| 2 | inside | Gini | 0.5865 | 0.2607 ± 0.0065 | 0.00024408 | 0.002929 |
| 2 | inside | Hub | 26.1875 | 8.7307 ± 0.2772 | 0.00024408 | 0.002929 |
| 2 | between | Gini | 0.7893 | 0.5128 ± 0.0115 | 0.00024408 | 0.002929 |
| 2 | between | Hub | 14.7500 | 3.7742 ± 0.1889 | 0.00024408 | 0.002929 |

| Seed | Initial τ min / median / max | Learned τ min / median / max | Sorted learned τ |
| --- | --- | --- | --- |
| 0 | 0.0800 / 0.5902 / 0.9600 | 0.1015 / 0.5736 / 0.9675 | 0.1015, 0.1283, 0.1536, 0.2415, 0.3374, 0.3475, 0.4393, 0.5613, 0.5858, 0.6388, 0.8525, 0.8892, 0.9139, 0.9246, 0.9456, 0.9675 |
| 1 | 0.0800 / 0.5902 / 0.9600 | 0.0910 / 0.5883 / 0.9653 | 0.0910, 0.1220, 0.1707, 0.2325, 0.2832, 0.4434, 0.4623, 0.4653, 0.7112, 0.7591, 0.8082, 0.8931, 0.9120, 0.9254, 0.9509, 0.9653 |
| 2 | 0.0800 / 0.5902 / 0.9600 | 0.0862 / 0.5911 / 0.9695 | 0.0862, 0.1179, 0.1614, 0.2437, 0.2699, 0.4031, 0.5102, 0.5598, 0.6224, 0.6772, 0.8479, 0.8922, 0.9069, 0.9267, 0.9609, 0.9695 |

The response-weighted growth rule directly favors concentration. Uniform edge significance characterizes this structural bias. Inactive columns hold state until selected. The leak, learned input gate and wake frequency jointly determine retention over wall-clock ticks. The lowest-τ four columns received 35.31 ± 3.04% of assignment mass by the final training EMA, and the highest-τ four received 15.00 ± 0.17%. Selection frequency therefore matters when interpreting lesions.

Lesions suppress updates and sparse outputs of four selected columns for a full held-out episode. Original top-three selection stays in place. The audit requires slow-group lesion recall loss ≥20 pp with physical changes within 0.5 cm and 0.015 slip, and fast-group lesion recall within 5 pp with offset and slip worsening by at least those physical thresholds in the same seed. The middle-τ lesion is a control.

| Seed | Fastest wake mass % | Lower middle % | Upper middle % | Slowest % | Strict dissociation |
| --- | --- | --- | --- | --- | --- |
| 0 | 38.83 | 28.16 | 18.22 | 14.79 | False |
| 1 | 31.84 | 34.58 | 18.75 | 14.83 | False |
| 2 | 36.02 | 30.76 | 18.04 | 15.17 | False |

| Lesion | Seed | Δ recall pp | Δ offset cm | Δ slip | Δ safety acc pp | Δ safety F1 pp |
| --- | --- | --- | --- | --- | --- | --- |
| 4 fastest τ | 0 | -4.69 | +6.632 | +0.0175 | -15.84 | -31.15 |
| 4 fastest τ | 1 | -0.52 | +5.826 | +0.0056 | -11.18 | -19.88 |
| 4 fastest τ | 2 | -2.60 | +7.014 | +0.0050 | -15.27 | -29.32 |
| 4 slowest τ | 0 | -59.90 | +0.086 | +0.0190 | -4.08 | -5.77 |
| 4 slowest τ | 1 | -47.40 | -0.510 | +0.0089 | +0.00 | +0.00 |
| 4 slowest τ | 2 | -48.44 | -0.264 | +0.0032 | -0.01 | -0.01 |
| 4 middle τ | 0 | -6.25 | +1.540 | +0.0038 | -5.85 | -9.62 |
| 4 middle τ | 1 | -5.21 | +0.483 | +0.0126 | +0.00 | +0.00 |
| 4 middle τ | 2 | -8.85 | +2.006 | +0.0208 | -0.81 | -1.22 |

| Lesion | Δ recall pp | Δ offset cm | Δ slip | Δ safety acc pp | Δ safety F1 pp |
| --- | --- | --- | --- | --- | --- |
| 4 fastest τ | -2.60 ± 2.08 | 6.491 ± 0.606 | 0.0094 ± 0.0071 | -14.10 ± 2.54 | -26.78 ± 6.05 |
| 4 slowest τ | -51.91 ± 6.94 | -0.229 ± 0.300 | 0.0104 ± 0.0080 | -1.36 ± 2.35 | -1.93 ± 3.32 |
| 4 middle τ | -6.77 ± 1.88 | 1.343 ± 0.781 | 0.0124 ± 0.0085 | -2.22 ± 3.17 | -3.62 ± 5.24 |

## Native CPU latency

Each timing row summarizes 691,200 calls per seed under the same dataset and build settings on that host. Nearest-rank percentiles were verified from unsorted little-endian uint64 nanosecond arrays. The max column includes the worst single sample in parentheses. Timing encloses model calls including structural recruitment and clock overhead. Sensor generation, metric aggregation and I/O occur outside the timed region.

| CPU | Model | Entry point | N / seed | p50 µs | p95 µs | p99 µs | Max µs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| x86_64 | EdgeSelfGen-v2 | step() | 691200 | 2.867 ± 0.115 | 3.233 ± 0.153 | 3.433 ± 0.153 | 378.933 ± 115.075 (492.600) |
| x86_64 | EdgeSelfGen-v2 | step_and_learn() | 691200 | 2.967 ± 0.115 | 3.333 ± 0.058 | 3.633 ± 0.058 | 329.400 ± 55.164 (391.900) |
| x86_64 | StaticSparse | step() | 691200 | 2.967 ± 0.058 | 3.233 ± 0.058 | 3.467 ± 0.115 | 249.667 ± 50.341 (305.900) |
| x86_64 | StaticSparse | step_and_learn() | 691200 | 3.067 ± 0.058 | 3.333 ± 0.058 | 3.633 ± 0.115 | 293.433 ± 7.671 (300.200) |
| x86_64 | Blind-Gated MambaSSM | step() | 691200 | 2.300 ± 0.000 | 2.467 ± 0.058 | 2.600 ± 0.000 | 324.767 ± 111.217 (450.800) |
| x86_64 | Blind-Gated MambaSSM | step_and_learn() | 691200 | 2.400 ± 0.000 | 2.500 ± 0.000 | 2.700 ± 0.000 | 487.433 ± 177.048 (655.900) |
| x86_64 | CausalTransformer | step() | 691200 | 4.100 ± 0.000 | 4.400 ± 0.000 | 7.000 ± 1.411 | 304.100 ± 44.716 (355.700) |
| x86_64 | CausalTransformer | step_and_learn() | 691200 | 4.200 ± 0.000 | 4.533 ± 0.115 | 6.333 ± 1.804 | 300.633 ± 33.393 (338.500) |
| WSL2 ARM64 | EdgeSelfGen-v2 | step() | 691200 | 4.333 ± 0.577 | 5.567 ± 0.153 | 10.933 ± 2.108 | 5280.071 ± 2997.082 (8732.200) |
| WSL2 ARM64 | EdgeSelfGen-v2 | step_and_learn() | 691200 | 4.200 ± 0.000 | 5.733 ± 0.115 | 10.600 ± 1.400 | 3359.438 ± 1163.523 (4398.300) |
| WSL2 ARM64 | StaticSparse | step() | 691200 | 4.433 ± 0.666 | 5.067 ± 0.473 | 8.367 ± 0.208 | 3824.001 ± 889.527 (4833.400) |
| WSL2 ARM64 | StaticSparse | step_and_learn() | 691200 | 4.167 ± 0.115 | 5.633 ± 0.462 | 8.433 ± 0.058 | 3249.800 ± 2951.416 (6556.300) |
| WSL2 ARM64 | Blind-Gated MambaSSM | step() | 691200 | 4.267 ± 0.115 | 5.333 ± 0.115 | 8.433 ± 0.058 | 8206.334 ± 4830.178 (13393.702) |
| WSL2 ARM64 | Blind-Gated MambaSSM | step_and_learn() | 691200 | 4.367 ± 0.115 | 5.033 ± 0.577 | 8.733 ± 0.153 | 4849.500 ± 2655.322 (6404.099) |
| WSL2 ARM64 | CausalTransformer | step() | 691200 | 6.367 ± 0.907 | 7.300 ± 0.700 | 12.267 ± 1.155 | 6547.802 ± 1597.664 (8372.102) |
| WSL2 ARM64 | CausalTransformer | step_and_learn() | 691200 | 6.433 ± 0.924 | 7.767 ± 1.250 | 13.533 ± 1.328 | 5842.635 ± 3007.392 (9249.202) |

| CPU | EdgeSelfGen online p99 by seed (µs) | Process peak RSS range (MiB) | Process CPU time (s) |
| --- | --- | --- | --- |
| x86_64 | 3.700, 3.600, 3.600 | 11.84–11.84 | 2.74 ± 0.04 |
| WSL2 ARM64 | 11.600, 9.000, 11.200 | 10.96–11.89 | 4.23 ± 0.08 |

Cross-CPU segment metrics differed by at most 0 pp recall, 4.544e-07 cm offset and 3.047e-09 slip. Fixed model object sizes were 297,096 bytes on x86_64 and 297,096 bytes on ARM64. Hardware and compiler details are in the platform records.

## Limitations and AGENTS.md compliance

- These are offline research benchmarks on x86_64, WSL2 ARM64 and RTX 5070 Ti. The runtime, simulator and benchmark are C++20. Python and PyTorch run only for offline training, orchestration and analysis. No vehicle service was deployed. RK3588 real-board performance and acceptance are pending. The 20 Hz simulation and <12 µs ARM64 p99 budget are research settings. Board end-to-end deadlines, worst-case time, process memory, power and temperature budgets are pending.
- The simulator uses expressive stream markers, discrete waveforms and synthetic feedback. This makes the adaptive memory comparison a test of protocol-aware local acquisition and context isolation. Road data with natural events, latency and missing labels is beyond this experiment. The safety score measures a simulated binary target.
- The recruitment detector has two fixed spare groups and calibrates nominal context during startup. Confirmed packet evidence combines with kinematics to route groups. A static rotating sparse allocation and a retention prior are part of the architecture. The lesion test measures dependence on trained columns ordered by learned retention.
- The compact selective SSM and limited-window Transformer are custom budget controls. The sparse MAC limit is an operational bound for the reported kernel calculation. Connection sparsity, history warmup and branching alter actual work.
- CPU scheduling and thermal state affect measured tails. The reported maxima are samples, and cannot establish a worst-case deadline bound. Platform records contain compiler and weight hashes, CPU details and available host telemetry.

Supporting files include the 12 weights, training curves, complete cohort and per-episode records, timing arrays, parity fixtures and random-growth audit.

## Reproduction

Build the native bench from the project directory with the platform compiler. Run the test script with the compiled benchmark path before starting training on the RTX host. The remote venv supplies PyTorch, NumPy and Matplotlib. The ARM64 host needs only g++ for the simulator and model.

    g++ -std=c++20 -O3 -march=native -ffp-contract=off edge_online_selfgen_v2_bench.cpp -o edge_online_selfgen_v2_bench

    python -B edge_online_selfgen_v2_tests.py --bench edge_online_selfgen_v2_bench.exe --work gate

    python -B edge_online_selfgen_v2_train.py --bench edge_online_selfgen_v2_bench.exe --work smoke --gate gate/gate_pass.json --seeds 0 --kinds 0 --steps 5200 --episodes 1536 --progress 1000 --batch 9 --offset-weight 48.0 --slip-weight 16.0 --carry-every 2

    edge_online_selfgen_v2_bench.exe eval smoke/stage0_seed0_model0.ftbin smoke/stage0_eval_s0_m0.json 0 96

    python -B edge_online_selfgen_v2_audit.py smoke smoke

    python -B edge_online_selfgen_v2_formal.py --work formal --pilot smoke --gate gate/gate_pass.json --bench edge_online_selfgen_v2_bench.exe

    python -B edge_online_selfgen_v2_run.py --root formal --platform x86 --bench edge_online_selfgen_v2_bench.exe

The continuous runner launches separate native processes for frozen and adaptive checkpoints. A single adaptive EdgeSelfGen evaluation is reproducible directly without Python in the loop.

    ./edge_online_selfgen_v2_bench bench stage0_seed0_model0.ftbin edge_online_selfgen_v2_example.json 0 200 1 0.1 64283

The local PowerShell watcher collects the formal checkpoints and runs the ARM64 benchmarks. The synchronization script verifies the complete benchmark arrays through the report renderer and brings back the figure.
