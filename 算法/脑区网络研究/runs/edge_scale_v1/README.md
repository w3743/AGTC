# EdgeSelfGen-Scale | Five-regime lifetime and strict OOD

Scale expanded through **16 → 20 → 24 → 28 → 32** on **3/3** seeds. All five learned groups stayed byte-identical from freeze to the end of the tour in **3/3** seeds.
Strict OOD tracking RMSE changed **-80.2%** versus NoPredCode and **-71.4%** versus Mamba. Strict OOD memory changed **+47.15 pp** and **+74.02 pp**, respectively.
The original freeze policy left a missing class in Regime 4 on two seeds. Timing repeated with the same executable showed variable host tails.

![Early lifetime recall, OOD tracking and memory, and CPU latency](edge_scale_v1_results.png)

## Five-regime lifetime return tour

Each cell reports recall in percent / two-coordinate tracking RMSE (simulation units), mean ± sample SD over seeds 0–2. The first 20% is counted from each actual boundary, including inherited state, routing delay and any already scheduled query. The visit order is independently shuffled per seed and paired across models.

### First 20% of each feedback-free return

| Model | Nominal | Regime 1 | Regime 2 | Regime 3 | Regime 4 | Macro mean |
| --- | --- | --- | --- | --- | --- | --- |
| EdgeSelfGen-Scale | 91.67 ± 0.00 / 0.0425 ± 0.0114 | 97.44 ± 4.44 / 0.0765 ± 0.0184 | 93.89 ± 5.36 / 0.0631 ± 0.0042 | 88.89 ± 4.81 / 0.0887 ± 0.0108 | 36.36 ± 55.30 / 0.0934 ± 0.0279 | 81.65 ± 11.57 / 0.0729 ± 0.0122 |
| EdgeSelfGen-NoPredCode | 91.67 ± 0.00 / 0.0700 ± 0.0111 | 97.44 ± 4.44 / 0.1188 ± 0.0058 | 93.89 ± 5.36 / 0.1210 ± 0.0062 | 88.89 ± 4.81 / 0.1350 ± 0.0154 | 36.36 ± 55.30 / 0.1846 ± 0.0304 | 81.65 ± 11.57 / 0.1259 ± 0.0112 |
| StaticSparse-Fixed16 | 0.00 ± 0.00 / 0.1159 ± 0.0148 | 5.59 ± 4.90 / 0.1699 ± 0.0327 | 24.14 ± 13.14 / 0.1492 ± 0.0252 | 16.67 ± 8.33 / 0.1668 ± 0.0096 | 90.91 ± 15.75 / 0.1182 ± 0.0024 | 27.46 ± 3.53 / 0.1440 ± 0.0065 |
| Blind-Gated MambaSSM | 11.11 ± 4.81 / 0.9226 ± 0.2167 | 2.56 ± 4.44 / 1.0593 ± 0.2828 | 26.92 ± 16.50 / 1.1365 ± 0.2016 | 11.11 ± 4.81 / 0.9849 ± 0.3016 | 18.18 ± 9.09 / 0.3619 ± 0.2097 | 13.98 ± 4.75 / 0.8930 ± 0.1910 |
| CausalTransformer | 19.44 ± 17.35 / 0.6803 ± 0.1057 | 8.93 ± 1.16 / 0.7879 ± 0.0413 | 12.78 ± 15.49 / 1.0003 ± 0.2558 | 22.22 ± 4.81 / 0.5420 ± 0.1762 | 93.94 ± 10.50 / 0.2639 ± 0.0397 | 31.46 ± 2.98 / 0.6549 ± 0.0959 |

### Last 20% of acquisition, before returning

| Model | Nominal | Regime 1 | Regime 2 | Regime 3 | Regime 4 | Macro mean |
| --- | --- | --- | --- | --- | --- | --- |
| EdgeSelfGen-Scale | 100.00 ± 0.00 / 0.0224 ± 0.0008 | 100.00 ± 0.00 / 0.0612 ± 0.0114 | 100.00 ± 0.00 / 0.0446 ± 0.0067 | 100.00 ± 0.00 / 0.0584 ± 0.0020 | 33.33 ± 57.74 / 0.0962 ± 0.0359 | 86.67 ± 11.55 / 0.0566 ± 0.0047 |
| EdgeSelfGen-NoPredCode | 100.00 ± 0.00 / 0.0278 ± 0.0005 | 100.00 ± 0.00 / 0.1238 ± 0.0055 | 100.00 ± 0.00 / 0.1121 ± 0.0149 | 100.00 ± 0.00 / 0.1264 ± 0.0174 | 33.33 ± 57.74 / 0.1652 ± 0.0512 | 86.67 ± 11.55 / 0.1111 ± 0.0121 |
| StaticSparse-Fixed16 | 100.00 ± 0.00 / 0.0247 ± 0.0005 | 94.44 ± 9.62 / 0.0854 ± 0.0064 | 88.89 ± 4.81 / 0.0820 ± 0.0053 | 88.64 ± 12.65 / 0.0892 ± 0.0046 | 85.35 ± 4.87 / 0.0968 ± 0.0162 | 91.46 ± 1.74 / 0.0756 ± 0.0041 |
| Blind-Gated MambaSSM | 91.67 ± 8.33 / 0.0188 ± 0.0006 | 37.88 ± 11.44 / 0.0872 ± 0.0146 | 50.00 ± 22.05 / 0.0581 ± 0.0059 | 19.70 ± 12.40 / 0.0675 ± 0.0048 | 29.55 ± 6.01 / 0.0747 ± 0.0079 | 45.76 ± 3.28 / 0.0613 ± 0.0062 |
| CausalTransformer | 100.00 ± 0.00 / 0.0271 ± 0.0006 | 76.77 ± 8.75 / 0.1017 ± 0.0139 | 72.22 ± 20.97 / 0.0904 ± 0.0156 | 69.19 ± 18.81 / 0.0932 ± 0.0116 | 82.32 ± 0.87 / 0.1054 ± 0.0140 | 80.10 ± 9.11 / 0.0836 ± 0.0048 |

### Growth, freeze and revisit routing

Growth ticks are global, with 0 denoting the initial group. The delay array is the first correct prototype selection on each visit in tour order. Contended or boundary queries can still miss even when every frozen byte matches. The byte comparison includes checkpoint weights, sparse topology, learned class centers, RLS covariance and coefficients, sample counts and routing prototypes. Transient recurrent state continues to evolve online.

| Model | Seed | Return order | Group starts | Freeze ticks | Groups byte-equal | Ticks to select |
| --- | --- | --- | --- | --- | --- | --- |
| Scale | 0 | 0, 4, 2, 1, 3 | 0, 7127, 13722, 20458, 27050 | 4100, 11227, 17822, 24558, 31150 | 5 | 47, 35, 65, 41, 50 |
| Scale | 1 | 1, 3, 4, 0, 2 | 0, 6550, 13197, 19854, 26665 | 4100, 10650, 17297, 23954, 30765 | 5 | 38, 59, 39, 39, 30 |
| Scale | 2 | 1, 3, 4, 2, 0 | 0, 7149, 13905, 20508, 26995 | 4100, 11249, 18005, 24608, 31095 | 5 | 37, 54, 55, 64, 31 |
| NoPredCode | 0 | 0, 4, 2, 1, 3 | 0, 7127, 13722, 20458, 27050 | 4100, 11227, 17822, 24558, 31150 | 5 | 47, 35, 65, 41, 50 |
| NoPredCode | 1 | 1, 3, 4, 0, 2 | 0, 6550, 13197, 19854, 26665 | 4100, 10650, 17297, 23954, 30765 | 5 | 38, 59, 39, 39, 30 |
| NoPredCode | 2 | 1, 3, 4, 2, 0 | 0, 7149, 13905, 20508, 26995 | 4100, 11249, 18005, 24608, 31095 | 5 | 37, 54, 55, 64, 31 |

One C++20 world and runtime run continuously through acquisition and the tour. The world changes gain, equilibrium bias, coupling and drag along with the eight-class rule. The cue codebooks have pairwise cosine 0.45 for the same latent pattern across regimes, followed by remapping by 3r modulo 8. Common orthogonal transforms mix cues across nonvisual and visual channels. There is no explicit regime field or runtime phase input. The write marker is an observable common to all models. Feedback carries continuous truth and a memory label only when queried, and is consumed after that tick's output. There is no online BPTT, old-data replay, or reset between regimes. The evaluator withholds all feedback throughout the return tour.

Both expandable models admit groups from a 96-tick sustained novelty test on causal prototype distances. Each frozen group has a separate readout. The context vector uses the current physical sensor position and drive modalities with an EWMA, and five fixed slots compete by squared distance. After 4,100 accepted feedback ticks each group freezes. New groups allocate three fast candidates and one slow anchor copied from the nominal trained pool. Two fast columns and the anchor are evaluated each tick. All five architectures reuse the same normalized class-center update and diagonal RLS. The fixed baselines keep adapting a single bank during acquisition.

### Follow-up on missing class coverage

On streams 0 and 2, the Regime 4 group froze with zero examples for class 4. Each stream supplied two class-4 labels after freeze. The all-centers-ready gate disabled the complete class-center readout and the nominal classifier remained active. This preserved the learned bytes and left the rule undertrained when frozen.

In a native post-hoc sensitivity test, the same frozen backbone, online learner and task ran with a freeze condition requiring at least 4,100 accepted ticks and one labeled example of each class. This condition uses only feedback already received. The comparison includes a second set of independently seeded lifetime streams. The original trial above uses the fixed-credit policy.

| Checkpoint / stream | Regime 4 recall at fixed freeze | Regime 4 recall with coverage | Macro recall fixed → coverage | Frozen groups fixed → coverage |
| --- | --- | --- | --- | --- |
| 0 / 0 | 0.00% | 90.91% | 74.67% → 92.85% | 5 → 5 |
| 1 / 1 | 100.00% | 100.00% | 95.00% → 95.00% | 5 → 5 |
| 2 / 2 | 9.09% | 100.00% | 75.28% → 96.67% | 5 → 5 |
| 0 / 10 | 90.91% | 90.91% | 96.52% → 96.52% | 5 → 5 |
| 1 / 11 | 91.67% | 91.67% | 93.03% → 93.03% | 5 → 5 |
| 2 / 12 | 91.67% | 91.67% | 91.21% → 91.21% | 5 → 5 |

The three fresh streams already covered all classes by the fixed-credit freeze. A rarer or absent class can keep the coverage-aware group open and delay further growth.

## Strict nominal-only OOD

All five models saw nominal dynamics, 10% sensor dropout and Gaussian noise (σ = 0.038) during training and native nominal calibration. There was no elevated-dropout training or OOD checkpoint selection. Calibration uses an independent 4,100-tick nominal stream and precedes each frozen evaluation. Three OOD cohorts combine 35% dropout, additive ±7 impulses on 5% of unfrozen sensor slots, and 120-tick holds on four physical sensor channels. They differ in the visual fault. Visual freeze holds 13 additional channels. The clean latent state and query schedule are paired across cohorts.

| Model | Nominal recall % | Nominal RMSE | OOD recall % | OOD RMSE | Glare RMSE | Mud RMSE | Freeze RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EdgeSelfGen-Scale | 100.00 ± 0.00 | 0.0217 ± 0.0008 | 88.53 ± 2.83 | 0.0511 ± 0.0020 | 0.0520 ± 0.0049 | 0.0602 ± 0.0023 | 0.0411 ± 0.0031 |
| EdgeSelfGen-NoPredCode | 100.00 ± 0.00 | 0.0274 ± 0.0009 | 41.38 ± 1.69 | 0.2577 ± 0.0065 | 0.2480 ± 0.0053 | 0.2592 ± 0.0080 | 0.2658 ± 0.0064 |
| StaticSparse-Fixed16 | 100.00 ± 0.00 | 0.0272 ± 0.0009 | 41.45 ± 0.78 | 0.2577 ± 0.0071 | 0.2484 ± 0.0056 | 0.2590 ± 0.0084 | 0.2656 ± 0.0074 |
| Blind-Gated MambaSSM | 82.91 ± 4.04 | 0.0485 ± 0.0075 | 14.51 ± 2.78 | 0.1785 ± 0.0024 | 0.1794 ± 0.0067 | 0.1780 ± 0.0041 | 0.1780 ± 0.0052 |
| CausalTransformer | 100.00 ± 0.00 | 0.0632 ± 0.0394 | 13.04 ± 0.64 | 0.6755 ± 0.0481 | 0.6935 ± 0.0545 | 0.6715 ± 0.0523 | 0.6615 ± 0.0390 |

| Cohort | Realized dropout | Realized impulses | Frozen sensor ticks | Strict in-fault queries |
| --- | --- | --- | --- | --- |
| Glare | 34.99% | 5.00% | 98,688 | 427 |
| Mud | 34.99% | 5.00% | 98,688 | 427 |
| Freeze | 34.98% | 4.99% | 419,424 | 64 |

| PredCode paired comparison | Tracking change | Seed tracking wins | Recall change | Seed recall wins | Nominal recall change |
| --- | --- | --- | --- | --- | --- |
| EdgeSelfGen-NoPredCode | -80.2% | 3/3 | +47.15 pp | 3/3 | +0.00 pp |
| Blind-Gated MambaSSM | -71.4% | 3/3 | +74.02 pp | 3/3 | +17.09 pp |

The following recall cohorts keep both the write and the query inside the visual impairment. Under glare and mud the camera stream remains nonzero but independent of class. In the freeze cohort, the camera is held before the write and remains held at the query. The memory payload is available through the noisy nonvisual channels.

| Model | Glare recall % | Mud recall % | Camera frozen across write and query % |
| --- | --- | --- | --- |
| EdgeSelfGen-Scale | 100.00 ± 0.00 | 67.94 ± 7.56 | 100.00 ± 0.00 |
| EdgeSelfGen-NoPredCode | 16.16 ± 2.11 | 40.53 ± 4.21 | 68.75 ± 4.56 |
| StaticSparse-Fixed16 | 16.39 ± 1.09 | 41.23 ± 4.27 | 70.50 ± 7.48 |
| Blind-Gated MambaSSM | 14.28 ± 3.99 | 13.11 ± 3.12 | 20.61 ± 4.95 |
| CausalTransformer | 12.88 ± 0.43 | 12.65 ± 2.15 | 13.74 ± 7.60 |

## Constant active compute and two-platform CPU latency

Both binaries use C++20 and `-O3 -march=native -ffp-contract=off`. x86-64 is the Intel Core Ultra 9 275HX 5070 Ti host with MSYS2 g++ 16.2. ARM64 is WSL2 on NVIDIA N1X, g++ 15.2, single benchmark process pinned to vCPU 0 (Cortex-X925), CPU only. The matched workload exercises the same nominal route at each pool size with all allocated prototype slots eligible. Input generation and file I/O are outside each timed call. Warmup is 4,096 calls, then 16,384 calls × three repetitions × three seeds per cell. For the learning timing the selected bank remains open and applies RLS each tick and class-center updates at queries. Percentiles are nearest rank over pooled per-call nanoseconds. Model footprint is `sizeof` plus the actual owned dynamic object bytes. It includes five reserved group readouts and the separately allocated resident column blocks. Allocator, executable, process and temporary measurement storage are excluded from that footprint.

### EdgeSelfGen-Scale

| Platform | Columns | Bytes | step in µs (p50 / p95 / p99 / max) | step_and_learn in µs (p50 / p95 / p99 / max) |
| --- | --- | --- | --- | --- |
| x86 | 16 | 201,448 | 2.300 / 2.500 / 2.600 / 272.100 | 2.300 / 2.500 / 2.700 / 201.600 |
| x86 | 20 | 247,896 | 2.300 / 2.500 / 2.600 / 277.900 | 2.300 / 2.500 / 2.600 / 195.600 |
| x86 | 24 | 294,344 | 2.300 / 2.500 / 2.600 / 209.300 | 2.300 / 2.500 / 2.600 / 192.500 |
| x86 | 28 | 340,792 | 2.300 / 2.500 / 4.900 / 191.900 | 2.300 / 2.500 / 2.600 / 200.100 |
| x86 | 32 | 387,240 | 2.300 / 2.500 / 2.600 / 200.000 | 2.300 / 2.500 / 2.700 / 442.900 |
| arm | 16 | 201,448 | 4.400 / 5.100 / 8.600 / 4297.398 | 4.300 / 5.700 / 8.800 / 6981.801 |
| arm | 20 | 247,896 | 4.300 / 5.400 / 8.500 / 1151.099 | 4.400 / 5.500 / 8.600 / 655.700 |
| arm | 24 | 294,344 | 4.400 / 5.600 / 9.100 / 1531.600 | 4.400 / 5.500 / 8.600 / 2131.800 |
| arm | 28 | 340,792 | 5.200 / 5.500 / 9.000 / 4856.000 | 4.500 / 5.600 / 9.900 / 1406.300 |
| arm | 32 | 387,240 | 4.400 / 5.400 / 9.000 / 2882.200 | 4.500 / 5.600 / 12.900 / 1594.900 |

### EdgeSelfGen-NoPredCode

| Platform | Columns | Bytes | step in µs (p50 / p95 / p99 / max) | step_and_learn in µs (p50 / p95 / p99 / max) |
| --- | --- | --- | --- | --- |
| x86 | 16 | 201,448 | 2.300 / 2.500 / 2.600 / 279.300 | 2.300 / 2.500 / 2.800 / 198.700 |
| x86 | 20 | 247,896 | 2.300 / 2.500 / 2.700 / 207.800 | 2.300 / 2.500 / 2.600 / 218.200 |
| x86 | 24 | 294,344 | 2.300 / 2.500 / 2.600 / 282.700 | 2.300 / 2.500 / 2.600 / 208.700 |
| x86 | 28 | 340,792 | 2.300 / 2.500 / 2.600 / 211.800 | 2.300 / 2.500 / 2.600 / 208.100 |
| x86 | 32 | 387,240 | 2.300 / 2.500 / 2.600 / 192.800 | 2.300 / 2.500 / 2.600 / 197.700 |
| arm | 16 | 201,448 | 4.300 / 5.500 / 12.400 / 653.900 | 4.400 / 5.500 / 12.100 / 1876.700 |
| arm | 20 | 247,896 | 4.300 / 5.400 / 15.200 / 1131.700 | 4.400 / 5.400 / 11.600 / 3973.298 |
| arm | 24 | 294,344 | 4.300 / 5.300 / 13.500 / 1638.800 | 4.400 / 5.400 / 9.100 / 3107.599 |
| arm | 28 | 340,792 | 4.200 / 5.500 / 10.500 / 8028.301 | 5.300 / 5.800 / 9.100 / 4721.500 |
| arm | 32 | 387,240 | 5.300 / 5.600 / 8.400 / 1217.800 | 5.300 / 5.700 / 9.200 / 1113.500 |

Constant-scale criterion for the tested range is a maximum deviation from 16 columns of 10% in p50 and 20% in p99. These are margin checks on observations. Scheduled interruptions, growth allocations and arbitrary model sizes are outside the latency claim.

| Platform | Operation | Max p50 deviation | Max p99 deviation | Within both margins |
| --- | --- | --- | --- | --- |
| x86 | step | 0.0% | 88.5% | No |
| x86 | step_and_learn | 0.0% | 3.7% | Yes |
| arm | step | 18.2% | 5.8% | No |
| arm | step_and_learn | 4.7% | 46.6% | No |

A second measurement uses the same binaries, checkpoints and timed frames in reverse seed/model order. The original series remains the plotted result. The repeated p99 series and maximum deviations quantify tail repeatability.

| Platform | Operation | p99 µs at 16 / 20 / 24 / 28 / 32 | Repeat max p50 deviation | Repeat max p99 deviation | Within both margins |
| --- | --- | --- | --- | --- | --- |
| x86 | step | 2.600 / 2.600 / 2.600 / 2.600 / 2.600 | 0.0% | 0.0% | Yes |
| x86 | step_and_learn | 2.600 / 2.600 / 2.600 / 2.600 / 2.600 | 0.0% | 0.0% | Yes |
| arm | step | 8.500 / 8.400 / 8.900 / 8.400 / 8.500 | 2.3% | 4.7% | Yes |
| arm | step_and_learn | 8.500 / 8.800 / 8.600 / 8.600 / 8.600 | 0.0% | 3.5% | Yes |

| Model | Forward MAC budget | x86 step / learn p99 µs | ARM step / learn p99 µs | x86 / ARM bytes |
| --- | --- | --- | --- | --- |
| EdgeSelfGen-Scale | 9812 | 2.600 / 2.700 | 8.600 / 8.800 | 201,448 / 201,448 |
| EdgeSelfGen-NoPredCode | 9756 | 2.600 / 2.800 | 12.400 / 12.100 | 201,448 / 201,448 |
| StaticSparse-Fixed16 | 9736 | 2.600 / 2.600 | 10.900 / 8.500 | 201,448 / 201,448 |
| Blind-Gated MambaSSM | 10588 | 2.900 / 2.900 | 9.400 / 9.400 | 54,632 / 54,632 |
| CausalTransformer | 10396 | 2.600 / 2.700 | 12.600 / 10.900 | 53,392 / 53,392 |

The MAC budget counts weighted accumulations and the full warmed-up readout, maximum sparse edge work and the longest attention cache. Scalar comparisons, transcendentals and local feedback updates are timed and excluded from this forward MAC accounting. Five group comparisons and at most 15 candidate scores bound steady-state routing work. Measured max values are subject to host scheduling.

## Topology and timescale interventions

Structural statistics compare weight-magnitude-weighted projection alignment and input-modality preference at edge endpoints. Each 4,096-draw conditional null permutes source labels independently within each column, preserving the graph under that source relabeling, the source degree distribution and target degrees. Holm correction covers both statistics across all three seeds. Developmental edge selection uses projection amplitudes. The structural test measures learned organization relative to this null. The rewiring intervention directly measures how the task depends on those edges.

| Seed | Statistic | Observed | Null mean ± SD | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- |
| 0 | Projection alignment | 0.29120 | 0.16823 ± 0.01243 | 0.00024 | 0.00146 |
| 0 | Modality preference alignment | 0.96175 | 0.94822 ± 0.00372 | 0.00024 | 0.00146 |
| 1 | Projection alignment | 0.30572 | 0.16735 ± 0.01375 | 0.00024 | 0.00146 |
| 1 | Modality preference alignment | 0.95986 | 0.94573 ± 0.00450 | 0.00024 | 0.00146 |
| 2 | Projection alignment | 0.29450 | 0.16735 ± 0.01302 | 0.00024 | 0.00146 |
| 2 | Modality preference alignment | 0.96173 | 0.94983 ± 0.00336 | 0.00024 | 0.00146 |

Causal rewiring uses 12 interventions per seed and condition. It recombines source endpoints without duplicate edges, preserves directed degrees and weights on target stubs, and leaves the native learner frozen after identical calibration.

| Causal rewiring condition | Recall Δ (pp) | RMSE Δ |
| --- | --- | --- |
| Nominal | 0.00 ± 0.00 | 0.01846 ± 0.00922 |
| Glare | 0.00 ± 0.00 | 0.00254 ± 0.00205 |

The lesion removes either all fast contributions or the single slow contribution at readout after the same native calibration. A seed passes the directional double dissociation when slow removal harms recall more and fast removal harms tracking more, with both focal losses positive.

| Condition | Fast recall Δ pp | Slow recall Δ pp | Fast RMSE Δ | Slow RMSE Δ | Directional dissociation |
| --- | --- | --- | --- | --- | --- |
| Nominal | 0.00 ± 0.00 | -86.66 ± 2.37 | 0.11626 ± 0.00584 | -0.00117 ± 0.00032 | 3/3 |
| Glare | 0.00 ± 0.00 | -88.77 ± 3.67 | 0.09433 ± 0.00817 | -0.02649 ± 0.00530 | 3/3 |

| Seed | Fast median retention initial → final | Slow hold initial → final | Slow write final |
| --- | --- | --- | --- |
| 0 | 0.44052 → 0.36032 | 0.9993680 → 0.9994989 | 0.52683 |
| 1 | 0.52913 → 0.38938 | 0.9993680 → 0.9994977 | 0.52914 |
| 2 | 0.43696 → 0.30091 | 0.9993680 → 0.9994978 | 0.52694 |

Fast and slow roles and the long-hold range are priors in this architecture. Learned timescale movement and ablation selectivity are measured within that prior. Independent emergence of the two roles would require a model initialized without this asymmetry.

## Verification and scope

- All 75 model × seed × capacity cases passed both native APIs before training. Maximum NumPy-reference absolute FP32 error was 5.25e-06 for predictions, 8.34e-07 for features, 5.51e-07 for RLS weights, 1.67e-06 for covariance and 1.49e-07 for class centers. CPU PyTorch versus native frozen-backbone error was at most 2.38e-07. Fixed baselines keep their original architecture as comparison capacity changes. ARM64 follows the requested CPU compile-and-benchmark scope.
- All 24 resident-pool expansion trials preserved protected-route predictions at exactly 0.0 maximum difference. All 18 checkpoint edge-growth transitions also had maximum jump 0.0. The zero-jump guarantee applies to incumbent routing and zero-weight added edges. Actual reassignment to a novel group can change predictions on later ticks.
- A history-free query-frame probe scored 14.84% on 512 held-out nominal examples (chance 12.5%). The world check confirmed aligned latent trajectories and queries, exact visual/physical holds on 11,560 nonzero sensor ticks and maximum cue-overlap error 8.94e-08.
- Stage 0 ran with 2.14.1+cu130 and CUDA 13.0 on NVIDIA GeForce RTX 5070 Ti Laptop GPU, seeds 0–2 serial. Each model used 640 AdamW steps, batch 24, and 3,072 shared nominal episodes per seed. The native pretraining fixture hashes bind the training launch to the gated source and executable.
- The dynamics are low-dimensional and deliberately separated in equilibrium bias. The router can exploit that separation. Retention for regimes with indistinguishable sensor statistics, larger group counts and longer delays remains untested. The fixed robust front-end, redundant sensors and timed write gating encode synthetic-task priors. The compact Mamba uses a selective diagonal SSM in the matched MAC budget.
- The RLS result includes the requested synthetic feedback signal at every acquisition tick. Performance without this supervision, with arbitrary corrupted feedback, or outside the tested hardware and workloads remains open. Three seeds provide descriptive variation for task metrics.
- Per-call CPU instrumentation records host and benchmark features. Core temperature and dynamic CPU frequency were not available as synchronized data. WSL shared the host with a separate workload. Raw timing tails can contain OS scheduling and virtualization effects.
- **AGENTS.md** applies. This is offline research with a native C++20 inference and online update path and a separate Python/CUDA offline training path. There is no vehicle servo workload. **RK3588 real-board validation, resource and thermal measurements, and target deadlines remain pending.**

## Evidence and reproduction

The [raw evidence directory](edge_scale_v1_raw/) contains the gating manifest, training provenance, checkpoints, per-seed lifetime and OOD results, nonvisual scores, lesion and rewire measurements, topology null, raw nanosecond buffers, host context and fit logs. Build `edge_scale_v1_bench.cpp` with the flags above, run the gate and training scripts in order on the RTX host, then use `edge_scale_v1_evaluate.py` and the supplemental `edge_scale_v1_nonvisual.cpp` scorer. Use `edge_scale_v1_arm.ps1` for ARM timing, `edge_scale_v1_retest.ps1` for the repeated measurements and `edge_scale_v1_coverage.ps1` for the class-coverage sensitivity test. Regenerate this report with `edge_scale_v1_report.py`.
