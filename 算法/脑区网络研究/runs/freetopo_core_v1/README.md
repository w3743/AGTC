# FreeTopo Core v1

Offline synthetic crop-row experiments and CPU inference benchmarks. Training seeds 0, 1 and 2 ran serially on an RTX 5070 Ti Laptop GPU. Inference used native C++20 on the host x86-64 CPU and the local WSL2 ARM64 CPU.

Dynamic reached 29.8% per-query recall at 512 ticks and 13.2% on the 1/8 stress cohort. StaticSparse was the strongest stress control at 12.3%. Dynamic Stage 0 memory went from 32.4% at acquisition to 35.5% after Stage 2 on the same evaluation episodes.

![Six-panel experiment summary](freetopo_core_v1_final_results.png)

## Gate and experimental protocol

The CPU gate passed. The causal history baseline achieved 3.816 cm lateral RMSE against 7.500 cm for the strongest single-frame baseline (49.1% lower). Slip RMSE was 0.0778 versus 0.1303 (40.3% lower). The strongest single-frame memory baseline reached 6.2% over 242 queries with at least 256 ticks of delay. Chance was 6.25%.

Exact growth jump was `0.0`. Six FP32 fixtures passed on both CPU architectures, with a maximum absolute error of `1.19e-07` in the x86-64 unit record. Top-2 remained constant at 12, 16 and 20 columns. The unit suite also tested compact-vs-dense inference, byte-stable exports, rejection of truncated binaries and 0.45 support overlap.

The 20 Hz generator holds 5 Hz LiDAR sector readings and 1 Hz telemetry between updates. Crop canopy and dust occlude one or both wall sectors for 10–24 ticks (0.50–1.20 s), alternating with open-row intervals. Returns during patches are absent or reflect near clutter. The gate uses plausible wall-pair history plus integrated wheel and IMU features, with 15% minimum improvement on offset and 8% on slip. Wall-pair checks derive from observed ranges. These are simulated sensor conditions.

Training used PyTorch 2.14.1+cu130, CUDA 13.0, batch 32, and 512/384/384 updates in Stages 0/1/2. Peak CUDA allocator reservation was 6.30 GiB. The seed-0 smoke ran 24/12/12 updates per applicable model. Each formal stage used 2,048 synthetic training episodes of 512 ticks with current-stage packets only. Evaluation used 256 episodes per case and seed, with vehicle identities 6–9 for holdout and 10–13 for stress. Training vehicles were 0–5. Each control call used three stream queries. Physical statistics use all ticks after the first 64, and saved JSON includes startup and control-frame results. Entries below are seed mean ± sample SD.

Training used event compaction for Core and Mamba. Inference retains every observed wake. Training also retains near-threshold non-wakes within a gate-gradient band, so its straight-through gradient is approximate. The core uses stage-group forcing during training and blind competition on every reported evaluation. Protected prototype and memory weights are frozen for earlier groups, while the fast physical estimator continues to train. Seeds use different codebooks and held-out trajectory realizations.

## Active MAC budget

One 20 Hz active frame with both heads and three queries. Counts include the fixed padded query work and exclude nonlinearities, normalization scaling, comparisons and data movement. The native timings include those costs.

| Model | Active MACs | Resident column schedule | Routed K |
| --- | --- | --- | --- |
| FreeTopo Dynamic | 11104 | 12 → 16 → 20 | 2 |
| StaticSparse | 11104 | 12 | 2 |
| FreeTopo Fixed16 | 11104 | 16 → 16 → 16 | 2 |
| Blind-Gated MambaSSM | 11088 | — | — |
| CausalTransformer | 11304 | — | — |

The largest-to-smallest spread is 1.95%. All modeled paths are below 12,000 active MACs.

## 1. Long-horizon fusion

Accuracy is per query. All-three requires three correct predictions in the same episode. The stress cohort combines 1/8 dispersed reception with stronger sensor noise, patch frequency and a separate vehicle split. Seven of every eight dispersed attempts leave weak corruption without a decodable payload. This cohort measures the combined stress condition. The holdout burst and dispersed cohorts retain the same packet count.

Each physical entry shows **RMSE / P99 absolute error**.

| Cohort | Model | Accuracy % | All-three % | ≥512 ticks % | offset cm | slip ratio | heading bias deg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 512 burst | FreeTopo Dynamic | 29.82 ± 4.32 | 4.17 ± 1.93 | — | 4.33 ± 0.13 / 11.34 ± 0.25 | 0.066 ± 0.002 / 0.169 ± 0.014 | 2.99 ± 0.33 / 7.54 ± 0.73 |
| 512 burst | StaticSparse | 28.26 ± 4.18 | 2.73 ± 2.56 | — | 4.33 ± 0.13 / 11.34 ± 0.25 | 0.066 ± 0.002 / 0.169 ± 0.014 | 2.99 ± 0.33 / 7.54 ± 0.73 |
| 512 burst | Blind-Gated MambaSSM | 6.55 ± 1.39 | 0.13 ± 0.23 | — | 4.33 ± 0.13 / 11.34 ± 0.25 | 0.066 ± 0.002 / 0.169 ± 0.014 | 2.99 ± 0.33 / 7.54 ± 0.73 |
| 512 burst | CausalTransformer | 18.23 ± 11.63 | 0.91 ± 1.58 | — | 4.33 ± 0.13 / 11.34 ± 0.25 | 0.066 ± 0.002 / 0.169 ± 0.014 | 2.99 ± 0.33 / 7.54 ± 0.73 |
| 1024 burst | FreeTopo Dynamic | 21.61 ± 3.50 | 1.56 ± 0.39 | 9.24 ± 0.73 (n=912) | 4.41 ± 0.13 / 11.59 ± 0.22 | 0.068 ± 0.002 / 0.177 ± 0.010 | 2.90 ± 0.34 / 7.41 ± 0.85 |
| 1024 burst | StaticSparse | 20.14 ± 2.22 | 0.65 ± 0.60 | 10.20 ± 1.84 (n=912) | 4.41 ± 0.13 / 11.59 ± 0.22 | 0.068 ± 0.002 / 0.177 ± 0.010 | 2.90 ± 0.34 / 7.41 ± 0.85 |
| 1024 burst | Blind-Gated MambaSSM | 7.38 ± 0.62 | 0.00 ± 0.00 | 6.92 ± 1.97 (n=912) | 4.41 ± 0.13 / 11.59 ± 0.22 | 0.068 ± 0.002 / 0.177 ± 0.010 | 2.90 ± 0.34 / 7.41 ± 0.85 |
| 1024 burst | CausalTransformer | 15.54 ± 10.57 | 0.52 ± 0.60 | 10.60 ± 4.56 (n=912) | 4.41 ± 0.13 / 11.59 ± 0.22 | 0.068 ± 0.002 / 0.177 ± 0.010 | 2.90 ± 0.34 / 7.41 ± 0.85 |
| 1024 dispersed | FreeTopo Dynamic | 23.70 ± 1.69 | 1.04 ± 0.45 | 8.43 ± 1.36 (n=829) | 4.37 ± 0.12 / 11.44 ± 0.26 | 0.066 ± 0.002 / 0.168 ± 0.012 | 2.91 ± 0.31 / 7.34 ± 0.74 |
| 1024 dispersed | StaticSparse | 21.79 ± 0.92 | 0.52 ± 0.45 | 7.72 ± 0.48 (n=829) | 4.37 ± 0.12 / 11.44 ± 0.26 | 0.066 ± 0.002 / 0.168 ± 0.012 | 2.91 ± 0.31 / 7.34 ± 0.74 |
| 1024 dispersed | Blind-Gated MambaSSM | 7.68 ± 0.13 | 0.00 ± 0.00 | 6.51 ± 0.28 (n=829) | 4.37 ± 0.12 / 11.44 ± 0.26 | 0.066 ± 0.002 / 0.168 ± 0.012 | 2.91 ± 0.31 / 7.34 ± 0.74 |
| 1024 dispersed | CausalTransformer | 15.71 ± 12.11 | 1.43 ± 2.15 | 10.91 ± 7.37 (n=829) | 4.37 ± 0.12 / 11.44 ± 0.26 | 0.066 ± 0.002 / 0.168 ± 0.012 | 2.91 ± 0.31 / 7.34 ± 0.74 |
| 1024 dispersed 1/8 | FreeTopo Dynamic | 13.19 ± 1.78 | 0.26 ± 0.23 | 8.56 ± 0.56 (n=853) | 4.71 ± 0.12 / 12.35 ± 0.37 | 0.067 ± 0.002 / 0.170 ± 0.010 | 3.62 ± 0.27 / 9.02 ± 0.59 |
| 1024 dispersed 1/8 | StaticSparse | 12.33 ± 1.37 | 0.39 ± 0.68 | 6.80 ± 1.77 (n=853) | 4.71 ± 0.12 / 12.35 ± 0.37 | 0.067 ± 0.002 / 0.170 ± 0.010 | 3.62 ± 0.27 / 9.02 ± 0.59 |
| 1024 dispersed 1/8 | Blind-Gated MambaSSM | 6.16 ± 0.96 | 0.00 ± 0.00 | 5.05 ± 1.27 (n=853) | 4.71 ± 0.12 / 12.35 ± 0.37 | 0.067 ± 0.002 / 0.170 ± 0.010 | 3.62 ± 0.27 / 9.02 ± 0.59 |
| 1024 dispersed 1/8 | CausalTransformer | 9.29 ± 3.27 | 0.26 ± 0.45 | 5.98 ± 0.39 (n=853) | 4.71 ± 0.12 / 12.35 ± 0.37 | 0.067 ± 0.002 / 0.170 ± 0.010 | 3.62 ± 0.27 / 9.02 ± 0.59 |

Frame counts describe sequence lengths. Packet-to-query delays vary within each sequence. The seed JSON records the actual lag distribution and metrics for ≥256, ≥512 and ≥896 ticks. All architectures share the same physical estimator and its training stream, which explains coincident physical metrics.

## 2. Replay-free continual learning

Stage 0 used six event streams and nominal terrain. Stage 1 trained on two new streams in the higher-slip regime. Stage 2 trained on two further streams in the severe-drag regime. New address support has 0.45 projection norm on the old subspace. The fixed-pool control reserves 12/2/2 routing slots, while Dynamic uses 12/4/4. Both protect old groups. The baselines continue updating shared memory weights.

The cells below score the streams introduced in a given stage, using the same held-out episodes at acquisition and every later retention check. Stage 1 and 2 episodes also contain previously introduced streams. Retention changes are paired by seed.

| Model | Trained through | S0 accuracy % | S1 accuracy % | S2 accuracy % | Retained vs acquired pp |
| --- | --- | --- | --- | --- | --- |
| FreeTopo Dynamic | 0 | 32.38 ± 1.99 | — | — | — |
| FreeTopo Dynamic | 1 | 34.64 ± 2.87 | 29.81 ± 8.35 | — | S0 2.26 ± 1.09 |
| FreeTopo Dynamic | 2 | 35.55 ± 3.06 | 30.50 ± 8.71 | 33.65 ± 9.45 | S0 3.17 ± 1.14, S1 0.69 ± 1.28 |
| FreeTopo Fixed16 | 0 | 32.38 ± 1.99 | — | — | — |
| FreeTopo Fixed16 | 1 | 33.29 ± 2.50 | 7.89 ± 2.52 | — | S0 0.91 ± 0.52 |
| FreeTopo Fixed16 | 2 | 33.98 ± 2.26 | 7.89 ± 2.62 | 14.36 ± 1.82 | S0 1.61 ± 0.27, S1 -0.00 ± 0.52 |
| Blind-Gated MambaSSM | 0 | 7.38 ± 1.63 | — | — | — |
| Blind-Gated MambaSSM | 1 | 8.03 ± 0.64 | 10.07 ± 3.68 | — | S0 0.65 ± 1.07 |
| Blind-Gated MambaSSM | 2 | 7.94 ± 1.07 | 12.46 ± 2.18 | 11.19 ± 2.13 | S0 0.56 ± 1.63, S1 2.39 ± 2.43 |
| CausalTransformer | 0 | 16.84 ± 13.98 | — | — | — |
| CausalTransformer | 1 | 15.10 ± 10.04 | 14.36 ± 8.37 | — | S0 -1.74 ± 4.01 |
| CausalTransformer | 2 | 13.80 ± 8.48 | 15.24 ± 6.83 | 12.78 ± 4.72 | S0 -3.04 ± 5.50, S1 0.87 ± 2.05 |

The next table applies each model’s single final checkpoint to all three physical regimes with the full ten-stream mixture and 1/8 reception. The model receives sensor frames and three query IDs, with blind routing and no regime ID. The combined column pools frame-level squared errors over the three cohorts before taking the square root.


| Model | RMSE | Nominal | Mud | Severe drag | Combined |
| --- | --- | --- | --- | --- | --- |
| FreeTopo Dynamic | offset cm | 4.98 ± 0.09 | 4.96 ± 0.13 | 5.04 ± 0.32 | 5.00 ± 0.14 |
| FreeTopo Dynamic | slip ratio | 0.373 ± 0.006 | 0.190 ± 0.005 | 0.077 ± 0.002 | 0.246 ± 0.004 |
| FreeTopo Dynamic | heading bias deg | 3.81 ± 0.52 | 4.03 ± 0.75 | 4.27 ± 0.74 | 4.04 ± 0.67 |
| FreeTopo Fixed16 | offset cm | 4.98 ± 0.09 | 4.96 ± 0.13 | 5.04 ± 0.32 | 5.00 ± 0.14 |
| FreeTopo Fixed16 | slip ratio | 0.373 ± 0.006 | 0.190 ± 0.005 | 0.077 ± 0.002 | 0.246 ± 0.004 |
| FreeTopo Fixed16 | heading bias deg | 3.81 ± 0.52 | 4.03 ± 0.75 | 4.27 ± 0.74 | 4.04 ± 0.67 |
| Blind-Gated MambaSSM | offset cm | 4.98 ± 0.09 | 4.96 ± 0.13 | 5.04 ± 0.32 | 5.00 ± 0.14 |
| Blind-Gated MambaSSM | slip ratio | 0.373 ± 0.006 | 0.190 ± 0.005 | 0.077 ± 0.002 | 0.246 ± 0.004 |
| Blind-Gated MambaSSM | heading bias deg | 3.81 ± 0.52 | 4.03 ± 0.75 | 4.27 ± 0.74 | 4.04 ± 0.67 |
| CausalTransformer | offset cm | 4.98 ± 0.09 | 4.96 ± 0.13 | 5.04 ± 0.32 | 5.00 ± 0.14 |
| CausalTransformer | slip ratio | 0.373 ± 0.006 | 0.190 ± 0.005 | 0.077 ± 0.002 | 0.246 ± 0.004 |
| CausalTransformer | heading bias deg | 3.81 ± 0.52 | 4.03 ± 0.75 | 4.27 ± 0.74 | 4.04 ± 0.67 |

### Final-checkpoint memory with all ten streams present


| Model | Regime | All queries % | S0 streams % | S1 streams % | S2 streams % |
| --- | --- | --- | --- | --- | --- |
| FreeTopo Dynamic | 0 | 12.80 ± 0.89 | 11.84 ± 0.80 | 12.10 ± 3.90 | 16.50 ± 2.14 |
| FreeTopo Dynamic | 1 | 13.06 ± 1.77 | 12.33 ± 3.34 | 13.55 ± 0.16 | 14.86 ± 2.42 |
| FreeTopo Dynamic | 2 | 13.11 ± 1.17 | 12.50 ± 1.93 | 10.09 ± 2.95 | 18.02 ± 3.04 |
| FreeTopo Fixed16 | 0 | 9.90 ± 1.38 | 10.90 ± 0.77 | 7.64 ± 2.87 | 9.13 ± 2.38 |
| FreeTopo Fixed16 | 1 | 10.29 ± 1.50 | 11.62 ± 2.42 | 9.30 ± 3.41 | 7.08 ± 3.90 |
| FreeTopo Fixed16 | 2 | 10.42 ± 1.13 | 11.48 ± 1.15 | 7.17 ± 5.37 | 10.45 ± 1.41 |
| Blind-Gated MambaSSM | 0 | 7.25 ± 0.99 | 6.44 ± 1.61 | 8.25 ± 1.99 | 8.71 ± 1.36 |
| Blind-Gated MambaSSM | 1 | 7.73 ± 0.87 | 7.62 ± 0.85 | 7.57 ± 2.84 | 8.20 ± 3.55 |
| Blind-Gated MambaSSM | 2 | 6.99 ± 0.49 | 7.12 ± 0.45 | 5.77 ± 0.97 | 7.83 ± 0.21 |
| CausalTransformer | 0 | 7.73 ± 2.02 | 7.60 ± 2.28 | 5.68 ± 1.91 | 10.30 ± 4.03 |
| CausalTransformer | 1 | 8.25 ± 1.58 | 8.39 ± 2.27 | 7.34 ± 0.76 | 8.66 ± 1.74 |
| CausalTransformer | 2 | 7.03 ± 1.47 | 6.89 ± 1.88 | 5.56 ± 1.86 | 8.87 ± 2.41 |

## 3. Structural and causal audit

The structural null samples 4,096 uniform edge additions without replacement, conditional on each column’s initial graph and exact final edge count. Gini summarizes receiver indegree inequality. The hub statistic is the mean per-column maximum indegree. The table shows observed values, expected null values and Holm-adjusted one-sided p-values across 18 seed/stage/statistic tests.

| Seed | Stage | Columns | Gini observed / null | Holm p | Hub observed / null | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 12 | 0.1063 / 0.0784 | 0.004393 | 31.08 / 28.65 | 0.004393 |
| 0 | 1 | 16 | 0.1106 / 0.0781 | 0.004393 | 31.19 / 28.63 | 0.004393 |
| 0 | 2 | 20 | 0.1125 / 0.0782 | 0.004393 | 31.55 / 28.63 | 0.004393 |
| 1 | 0 | 12 | 0.1037 / 0.0787 | 0.004393 | 31.00 / 28.71 | 0.004393 |
| 1 | 1 | 16 | 0.1054 / 0.0785 | 0.004393 | 31.06 / 28.68 | 0.004393 |
| 1 | 2 | 20 | 0.1065 / 0.0784 | 0.004393 | 31.00 / 28.67 | 0.004393 |
| 2 | 0 | 12 | 0.1151 / 0.0785 | 0.004393 | 31.67 / 28.67 | 0.004393 |
| 2 | 1 | 16 | 0.1168 / 0.0786 | 0.004393 | 31.56 / 28.67 | 0.004393 |
| 2 | 2 | 20 | 0.1158 / 0.0785 | 0.004393 | 31.45 / 28.66 | 0.004393 |

Routing MI counts both selected columns on each awakened real packet. Conditional MI controls for the training-stage group of the stream. The permutation shuffles stream labels within each stage, keeps the two choices together and applies Holm correction across the three seed tests.

| Seed | Awake real packets | MI bits | Within-stage MI bits | Permutation mean bits | Holm p |
| --- | --- | --- | --- | --- | --- |
| 0 | 5332/5376 | 1.607 | 0.729 | 0.007 | 0.0007322 |
| 1 | 5201/5376 | 1.768 | 0.845 | 0.008 | 0.0007322 |
| 2 | 5280/5376 | 1.507 | 0.554 | 0.006 | 0.0007322 |

Lesions remove a column update while preserving routing and the reference checkpoint. Graph degree determines the hub. An independent calibration cohort provides routing loads for the same-group ordinary control and selects a pair of Stage 0 stream-selective columns. Effects use the same 384 untouched stress episodes per seed and paired 95% bootstrap intervals (4,096 resamples). Positive accuracy drops mean the lesion hurt recall. The fast lesion removes eight channels with the 0.92 pole.

The strict memory-versus-fast criterion requires a hub memory drop with lower CI above 2 pp, identical physical RMSE under the hub lesion, fast-lesion memory equivalence within ±2 pp and a fast-lesion offset RMSE increase with lower CI above 0.10 cm. Physical cross-task isolation in this test follows the two-branch design.

| Seed | Hub / ordinary col | Hub drop pp | Ordinary drop pp | Hub excess pp [CI] | Fast drop pp | Fast offset Δ cm | Strict task test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 16 / 18 | 0.35 | -0.09 | 0.43 [-0.17, 1.04] | 0.00 | 8.98 | Fail |
| 1 | 11 / 2 | 0.78 | 0.00 | 0.78 [-0.26, 1.82] | 0.00 | 11.77 | Fail |
| 2 | 8 / 10 | 1.22 | 0.35 | 0.87 [-0.26, 2.00] | 0.00 | 6.52 | Fail |

Strict stream double dissociation needs positive target-minus-other interaction CIs in both directions, target drop lower CI above 2 pp and off-target CIs contained within ±2 pp.

| Seed | Lesioned col | Target / other stream | Target drop pp [CI] | Other drop pp [CI] | Interaction CI pp | Strict stream test |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 2 | 1 / 2 | 18.05 [11.37, 25.37] | 0.00 [-2.65, 2.63] | [10.82, 25.79] | Fail |
| 0 | 5 | 2 / 1 | 10.00 [3.54, 16.83] | 0.75 [0.00, 2.44] | [2.69, 16.24] | Fail |
| 1 | 9 | 0 / 2 | 0.97 [-6.12, 8.43] | 0.00 [0.00, 0.00] | [-6.12, 8.43] | Fail |
| 1 | 1 | 2 / 0 | 0.00 [-7.36, 7.53] | -1.94 [-4.95, 0.00] | [-5.81, 9.79] | Fail |
| 2 | 0 | 4 / 1 | 18.49 [11.11, 26.14] | -0.88 [-2.94, 0.00] | [11.67, 27.52] | Fail |
| 2 | 6 | 1 / 4 | 3.54 [-3.76, 10.91] | -0.84 [-2.70, 0.00] | [-3.57, 12.28] | Fail |

## Native FP32 parity and latency

The C++20 API loads weights once with `freetopo::Model(path)`. Construct a `freetopo::Runtime` per independent stream, `reset()` for a new episode, and call `step(Frame, Physical&)` every tick. The wake return reflects the observation gate. `read(query_span, logits_span)` produces 16 class logits for each requested stream ID. The input holds 32 event and 18 physical FP32 features. Physical outputs scale by 40 cm, 0.6 slip ratio and 8 degrees. Valid step/read calls allocate no dynamic memory and use the C++ standard library.

Each platform validated the same 39 trained model/seed/stage exports against CPU PyTorch, including 12-, 16- and 20-column Dynamic checkpoints from every seed. All timing passes used 12 × 1,024 ticks per fixture, one warmup traversal and six measured traversals, calling `step` and three-query `read` each frame. Stratification used model-inferred wakes and independently labeled true packet-arrival frames. The benchmark measures CPU inference and excludes sensor I/O, weight loading and timing the initialization.

| Platform | CPU | Compiler | Parity cases | Largest logit error | Largest physical error | Wake mismatches |
| --- | --- | --- | --- | --- | --- | --- |
| x86_64 | Intel(R) Core(TM) Ultra 9 275HX | g++.EXE (Rev3, Built by MSYS2 project) 16.2.0 | 39 | 1.43e-06 | 1.07e-06 | 0 |
| arm64 | Cortex-X925-class WSL2 CPU (NVIDIA RTX Spark N1X host) | g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0 | 39 | 1.43e-06 | 9.54e-07 | 0 |

Both compilers used `-std=c++20 -O3 -march=native`. Final-checkpoint timings below show seed mean ± sample SD for each percentile, the worst observed `max` across seeds, and total calls across seeds. Full benchmark JSON includes all models and stages. Compressed raw timings preserve individual samples.

| CPU | Final model | Frames | P50 µs | P95 µs | P99 µs | Max µs | N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| x86_64 | FreeTopo Dynamic | all | 0.833 ± 0.058 | 3.033 ± 0.058 | 3.200 ± 0.100 | 218.600 | 221,184 |
| x86_64 | FreeTopo Dynamic | woken | 2.933 ± 0.058 | 3.133 ± 0.058 | 4.500 ± 1.992 | 218.600 | 61,266 |
| x86_64 | FreeTopo Dynamic | arrival | 3.000 ± 0.000 | 3.200 ± 0.000 | 3.533 ± 0.208 | 10.100 | 3,024 |
| x86_64 | Blind-Gated MambaSSM | all | 1.400 ± 0.000 | 3.333 ± 0.058 | 3.433 ± 0.058 | 261.600 | 221,184 |
| x86_64 | Blind-Gated MambaSSM | woken | 3.233 ± 0.058 | 3.400 ± 0.000 | 3.567 ± 0.058 | 199.600 | 59,502 |
| x86_64 | Blind-Gated MambaSSM | arrival | 3.300 ± 0.000 | 3.433 ± 0.058 | 3.600 ± 0.100 | 199.600 | 3,024 |
| x86_64 | CausalTransformer | all | 2.933 ± 0.058 | 3.333 ± 0.231 | 3.500 ± 0.265 | 288.100 | 221,184 |
| x86_64 | CausalTransformer | woken | 3.300 ± 0.173 | 3.467 ± 0.208 | 3.633 ± 0.231 | 267.200 | 38,694 |
| x86_64 | CausalTransformer | arrival | 3.333 ± 0.231 | 3.533 ± 0.321 | 3.700 ± 0.265 | 8.900 | 3,024 |
| arm64 | FreeTopo Dynamic | all | 1.700 ± 0.000 | 3.800 ± 0.000 | 4.567 ± 0.666 | 2067.700 | 221,184 |
| arm64 | FreeTopo Dynamic | woken | 3.800 ± 0.000 | 4.000 ± 0.000 | 7.667 ± 0.208 | 230.900 | 61,266 |
| arm64 | FreeTopo Dynamic | arrival | 3.800 ± 0.000 | 3.967 ± 0.058 | 7.867 ± 0.153 | 78.800 | 3,024 |
| arm64 | Blind-Gated MambaSSM | all | 2.700 ± 0.000 | 5.300 ± 0.000 | 7.767 ± 0.924 | 1940.700 | 221,184 |
| arm64 | Blind-Gated MambaSSM | woken | 5.300 ± 0.000 | 6.167 ± 1.069 | 10.900 ± 0.100 | 1940.700 | 59,502 |
| arm64 | Blind-Gated MambaSSM | arrival | 5.300 ± 0.000 | 5.500 ± 0.000 | 10.733 ± 0.153 | 435.400 | 3,024 |
| arm64 | CausalTransformer | all | 4.300 ± 0.000 | 5.900 ± 1.229 | 9.600 ± 0.400 | 3734.900 | 221,184 |
| arm64 | CausalTransformer | woken | 4.867 ± 0.058 | 6.467 ± 1.250 | 10.767 ± 1.677 | 253.500 | 38,694 |
| arm64 | CausalTransformer | arrival | 4.800 ± 0.000 | 6.167 ± 1.422 | 10.133 ± 0.513 | 63.900 | 3,024 |

## Interpretation and deployment status

- Within-stage routing MI was 0.709 ± 0.146 bits. The Stage 2 hub statistic cleared Holm at 0.05 in 3/3 seeds. Dynamic passed the strict task lesion criterion in 0/3 seeds and strict stream double dissociation in 0/3.
- The continual comparison changes the allocation of protected slots together with resident count. The fast branch continues to adapt on current-stage data. On identical nominal holdout episodes, Dynamic slip RMSE rose from 0.066 ± 0.002 after Stage 0 to 0.375 ± 0.008 after Stage 2.
- Three seeds quantify observed variability. Scores apply to one synthetic generator and bounded training budget. The 1/8 stress condition changes vehicle identities, sensor severity and interference at once. Per-architecture GPU training speed is outside the CPU deployment comparison.
- Both CPU runs are offline research benchmarks. The inference API needs the C++ standard library, and the training and export tools run offline in Python. The latency tests recorded wall-clock samples under the host schedulers. WSL2 was shared, and continuous CPU thermal/frequency telemetry was unavailable there. Host snapshot details and compiler fingerprints are in the JSON. Measured maxima are observed samples.
- AGTC vehicle target remains the RK3588. The synthetic workload arrives at 20 Hz. Onboard deadlines, resource, temperature and power limits are TBD. RK3588 build, performance, long-running and fault-path qualification, and complete vehicle acceptance remain pending.

## Reproduction and evidence

- `freetopo_core_v1_tests.py` runs the gate. `freetopo_core_v1_train.py --mode smoke --seeds 0` and `--mode formal --seeds 0 1 2` train and save per-stage metrics. Logs and PyTorch checkpoints are under this run directory.
- `freetopo_core_v1_audit.py` produces `freetopo_core_v1_audit.json`. `freetopo_core_v1_native.py export` creates the `.ftbin` and `.ftcase` files with SHA-256 manifest. `freetopo_core_v1_native.py bench --target x86_64 --compiler <MSYS2 g++.EXE>` and `bench --target arm64` compile and run the same cases.
- `freetopo_core_v1_native_x86_64.json` and `freetopo_core_v1_native_arm64.json` record parity, host snapshots and latency. `freetopo_core_v1_report.py` regenerates the Markdown and PNG with NumPy and Matplotlib.
