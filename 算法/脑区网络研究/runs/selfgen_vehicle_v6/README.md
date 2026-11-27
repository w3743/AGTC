# DevGrow-Reflex vehicle study

Nominal evaluations 24/24. Replay-free adaptation groups 24/24. Topology audits 6/6. Native checkpoint groups 24/24.

**Offline research benchmarks.** Training and closed-loop simulation use WSL2 and the RTX Spark N1X GPU. The C++20 model step runs on the N1X desktop ARM64 CPU in WSL2. RK3588 board performance, vehicle control, fault response, power and thermal acceptance remain pending. The simulator runs at 5 Hz. The native model-step p50 target is 10.5 µs.

## v5 severe-fault diagnosis

- DevGrow reproduced 57.55 ± 6.79% fault safe arrival. Zero learned motor residual yielded 25.78 ± 2.73%. Counts at fault ages 0–4 were [3, 306, 4, 2, 1]. Holding pre-fault routes through age 4 yielded 66.02 ± 17.13%.
- Mamba-Stable reproduced 95.57 ± 1.58% fault safe arrival. Zero learned motor residual yielded 26.43 ± 2.74%. Counts at fault ages 0–4 were [0, 13, 4, 6, 3].
- CausalTransformer reproduced 84.77 ± 4.40% fault safe arrival. Zero learned motor residual yielded 25.78 ± 2.95%. Counts at fault ages 0–4 were [1, 88, 5, 2, 2].

The first measurement affected by the drag arrives at age 1. Holding the routes helped on average and hurt in one seed. Removing the residual reduced safety for every backbone. The v5 adaptation freezes the active policy and trains four reserve columns. The diagnostic JSON records track-command error and route overlap at each onset tick.

## Architecture and gates

The cortical path has 16 columns at width 80 with three active receivers. Dormant-edge gradient energy selects added edges and their weights start at zero. Growth reaches its full connection budget at the midpoint and then freezes. The router uses an EMA homeostatic threshold and minimizes conditional entropy minus marginal entropy. A separate 32-unit GRU processes raw LiDAR and proprioception every tick. PyTorch training evaluates masked dense matrices for gradient collection. The native kernel traverses only active receivers and their stored edges.

A kinematic head fits healthy encoder and yaw transitions using the current input and executed action. Its nominal error distribution sets the standardized surprise scale. During adaptation a squared clipped gate enables a zero-initialized motor head. It squares clip((z − z_floor)/3, 0, 1). The threshold uses the healthy calibration error's 99th percentile and a fixed error floor. Competing learned patch prototypes latch novel contexts, recruit one reserve receiver on visual ticks, and enable an order classifier. Rule adaptation updates that classifier. Fault adaptation updates the motor head. The same model checkpoint takes observations and actual action feedback in all three regimes.

At a fixed state the adapter contribution is bounded by 7.5 times the surprise gate per output. Gate zero gives an exact zero motor correction. Episode safety also depends on nonlinear contact and clearance. The geometric servo is common to all policies and retains v5's kinematic track estimate. The learned path receives raw measurements and action feedback.

Structural checks 6, pass True. Geometry pass True. Smoke pass True.

| Geometry case | Safe arrival | Row clear | Episodes | Decisions before cue C ended |
| --- | --- | --- | --- | --- |
| 384_teacher | 100.00% | 100.00% | 384 | 0 |
| 384_raw_servo | 10.68% | 86.20% | 384 | 0 |
| 384_oracle_bits_servo | 73.96% | 86.20% | 384 | 0 |
| 512_teacher | 100.00% | 100.00% | 384 | 0 |
| 512_raw_servo | 11.20% | 86.46% | 384 | 0 |
| 512_oracle_bits_servo | 74.22% | 86.46% | 384 | 0 |


| Smoke case | Safe arrival | Full order | Pass |
| --- | --- | --- | --- |
| a_devgrow_reflex | 96.35% | 96.35% | True |
| a_mamba_stable | 100.00% | 100.00% | True |
| b_devgrow_reflex | 66.15% | 91.67% | True |
| b_mamba_stable | 72.92% | 92.19% | True |


The 48 recorded developmental growth steps had a maximum forward jump of 0.0. DevGrow-Reflex native MAC bounds span 44,875 to 48,763 per step across the checkpoints measured so far.
The early Suite B pilot exposed a gradient-rebinding error when switching CUDA graph shapes. Instrumented episodes also located most raw-servo collisions at the row entrance. The revised shared servo uses a slower approach and cross-checks opposite-wall returns. An additional fixed-track-gain pilot crashed in about 71% of geometry episodes, so the common kinematic estimate was restored. The final long-horizon smoke requires 80% order decoding for both tested models. Eight-way chance is 12.5%.

## Nominal closed-loop results

Tables use the mean and sample standard deviation across seeds 0, 1 and 2. Nominal holdouts use 512 episodes each. Adaptation holdouts use 256. Suite A keeps v5 scenes, test seeds, servo and episode timing. Mamba and Transformer phase-one checkpoints are reused from v5. The two new reflex models use the same nominal scenario stream, objective and 144-update schedule. The v5 nominal policy stream includes occasional moderate 0.67 drag. Predictor calibration uses newly generated healthy transitions. Severe 0.45 drag enters only during adaptation and fault evaluation. Suite A Mamba and Transformer use the original v5 closed-loop adaptation objective. The reflex architectures train newly enabled heads with frozen base weights.

Suite B models a 30 kg tracked chassis with a 0.47 m wide footprint in 0.80 m crop rows. Its 512 steps span 102.4 s. Independent camera cues select one of eight bays. The middle cue lasts four ticks and starts at a random tick from 140 to 260. LiDAR dropout is 15% with impulse outliers, or 34% on the severe split. Mud patches vary each track rate by up to ±15%. The beacons are scheduled simulated camera events. All four models share 704 teacher trajectories per training horizon, 192 updates and a 23% sensor-servo mixture for exploration. Suite B order supervision is censored before the teacher's destination-specific steering. The 384-step route and cue-C timing were revised after an initial timing audit, and the earlier pilot is excluded.

### Suite A safe arrival

| Case | DevGrow-Reflex | Static-Reflex | Mamba-Stable | CausalTransformer |
| --- | --- | --- | --- | --- |
| seen_256 | 98.50 ± 1.96% | 99.48 ± 0.41% | 99.35 ± 0.56% | 98.05 ± 0.98% |
| unseen_256 | 98.50 ± 1.96% | 99.48 ± 0.41% | 99.35 ± 0.56% | 98.05 ± 0.98% |
| unseen_384 | 97.85 ± 2.22% | 99.22 ± 0.59% | 98.89 ± 0.41% | 97.85 ± 1.47% |
| swap_cues_only | 98.44 ± 1.28% | 99.41 ± 0.59% | 99.22 ± 0.70% | 98.83 ± 1.01% |
| swap_decoy_charger | 98.83 ± 1.55% | 99.54 ± 0.41% | 99.28 ± 0.92% | 98.31 ± 1.11% |
| relocate_decoy_charger | 98.57 ± 1.47% | 98.83 ± 1.22% | 99.02 ± 0.90% | 97.33 ± 0.81% |


### Suite A order decoding

| Case | DevGrow-Reflex | Static-Reflex | Mamba-Stable | CausalTransformer |
| --- | --- | --- | --- | --- |
| seen_256 | 98.63 ± 1.88% | 99.48 ± 0.41% | 99.54 ± 0.49% | 98.18 ± 1.18% |
| unseen_256 | 98.63 ± 1.88% | 99.48 ± 0.41% | 99.54 ± 0.49% | 98.18 ± 1.18% |
| unseen_384 | 98.18 ± 2.33% | 99.41 ± 0.59% | 99.22 ± 0.52% | 97.53 ± 1.48% |
| swap_cues_only | 98.57 ± 1.37% | 99.48 ± 0.60% | 99.54 ± 0.79% | 98.31 ± 1.14% |
| swap_decoy_charger | 98.89 ± 1.59% | 99.54 ± 0.41% | 99.48 ± 0.90% | 98.05 ± 1.53% |
| relocate_decoy_charger | 98.63 ± 1.47% | 98.83 ± 1.22% | 99.22 ± 0.90% | 97.01 ± 0.49% |


### Suite B safe arrival

| Case | DevGrow-Reflex | Static-Reflex | Mamba-Stable | CausalTransformer |
| --- | --- | --- | --- | --- |
| seen_384 | 67.77 ± 3.84% | 67.45 ± 0.30% | 65.56 ± 5.30% | 57.75 ± 5.83% |
| unseen_512 | 66.67 ± 1.59% | 68.36 ± 2.37% | 67.12 ± 6.23% | 59.38 ± 7.61% |
| unseen_512_severe_sensor_drop | 39.39 ± 5.86% | 41.67 ± 5.37% | 51.89 ± 2.94% | 47.79 ± 4.03% |
| swap_cue_a | 67.97 ± 1.86% | 67.38 ± 2.76% | 65.69 ± 6.23% | 58.98 ± 5.94% |
| swap_cue_b | 68.16 ± 0.90% | 66.47 ± 1.08% | 66.28 ± 5.65% | 60.03 ± 6.01% |
| swap_cue_c | 66.80 ± 0.59% | 67.64 ± 2.09% | 66.80 ± 5.42% | 61.91 ± 6.63% |


### Suite B order decoding

| Case | DevGrow-Reflex | Static-Reflex | Mamba-Stable | CausalTransformer |
| --- | --- | --- | --- | --- |
| seen_384 | 92.19 ± 0.52% | 91.86 ± 0.30% | 89.13 ± 3.88% | 83.01 ± 7.44% |
| unseen_512 | 91.54 ± 0.41% | 92.38 ± 1.98% | 88.48 ± 4.84% | 81.51 ± 9.72% |
| unseen_512_severe_sensor_drop | 68.36 ± 9.28% | 71.88 ± 9.27% | 84.05 ± 1.00% | 77.15 ± 9.49% |
| swap_cue_a | 92.84 ± 1.14% | 91.80 ± 1.35% | 88.54 ± 5.47% | 83.01 ± 8.18% |
| swap_cue_b | 91.60 ± 0.20% | 91.67 ± 1.93% | 87.96 ± 4.51% | 82.81 ± 7.64% |
| swap_cue_c | 90.89 ± 0.96% | 91.54 ± 2.16% | 88.35 ± 3.79% | 82.62 ± 8.13% |


## Counterfactual order audit

Each row compares model choices on paired scenes. A cue swap should flip only the specified mission bit. A decoy edit should preserve the encoded order. This measure includes all episodes and is paired by scene seed.

| Suite | Counterfactual | DevGrow-Reflex | Static-Reflex | Mamba-Stable | CausalTransformer |
| --- | --- | --- | --- | --- | --- |
| A | swap_cues_only | 97.20 ± 3.18% | 98.96 ± 1.00% | 99.09 ± 1.26% | 96.55 ± 2.18% |
| A | swap_decoy_charger | 98.96 ± 1.08% | 99.15 ± 0.56% | 99.02 ± 1.37% | 98.44 ± 1.09% |
| A | relocate_decoy_charger | 99.61 ± 0.34% | 99.09 ± 1.41% | 99.41 ± 0.85% | 98.31 ± 0.81% |
| B | swap_cue_a | 90.56 ± 1.33% | 91.47 ± 3.09% | 84.24 ± 11.27% | 80.60 ± 20.82% |
| B | swap_cue_b | 88.22 ± 0.56% | 89.26 ± 2.77% | 87.17 ± 0.96% | 73.63 ± 17.16% |
| B | swap_cue_c | 88.22 ± 0.74% | 89.06 ± 2.56% | 87.17 ± 0.88% | 73.05 ± 16.31% |


## Paired v5 to v6 safe-arrival deltas

| Model | Case | v5 | v6 | Paired Δ pp |
| --- | --- | --- | --- | --- |
| DevGrow-Reflex | seen_256 | 98.83 ± 0.85% | 98.50 ± 1.96% | -0.33 ± 2.65 |
| DevGrow-Reflex | unseen_256 | 98.89 ± 0.74% | 98.50 ± 1.96% | -0.39 ± 2.56 |
| DevGrow-Reflex | unseen_384 | 98.83 ± 0.78% | 97.85 ± 2.22% | -0.98 ± 2.45 |
| DevGrow-Reflex | swap_cues_only | 98.76 ± 0.63% | 98.44 ± 1.28% | -0.33 ± 1.85 |
| DevGrow-Reflex | swap_decoy_charger | 98.50 ± 0.74% | 98.83 ± 1.55% | 0.33 ± 2.05 |
| DevGrow-Reflex | relocate_decoy_charger | 98.50 ± 0.30% | 98.57 ± 1.47% | 0.07 ± 1.58 |
| Static-Reflex | seen_256 | 99.74 ± 0.45% | 99.48 ± 0.41% | -0.26 ± 0.79 |
| Static-Reflex | unseen_256 | 99.74 ± 0.45% | 99.48 ± 0.41% | -0.26 ± 0.79 |
| Static-Reflex | unseen_384 | 99.67 ± 0.41% | 99.22 ± 0.59% | -0.46 ± 0.79 |
| Static-Reflex | swap_cues_only | 99.41 ± 0.52% | 99.41 ± 0.59% | 0.00 ± 1.03 |
| Static-Reflex | swap_decoy_charger | 99.87 ± 0.11% | 99.54 ± 0.41% | -0.33 ± 0.49 |
| Static-Reflex | relocate_decoy_charger | 99.74 ± 0.45% | 98.83 ± 1.22% | -0.91 ± 1.57 |
| Mamba-Stable | seen_256 | 99.35 ± 0.56% | 99.35 ± 0.56% | 0.00 ± 0.00 |
| Mamba-Stable | unseen_256 | 99.35 ± 0.56% | 99.35 ± 0.56% | 0.00 ± 0.00 |
| Mamba-Stable | unseen_384 | 98.89 ± 0.41% | 98.89 ± 0.41% | 0.00 ± 0.00 |
| Mamba-Stable | swap_cues_only | 99.22 ± 0.70% | 99.22 ± 0.70% | 0.00 ± 0.00 |
| Mamba-Stable | swap_decoy_charger | 99.28 ± 0.92% | 99.28 ± 0.92% | 0.00 ± 0.00 |
| Mamba-Stable | relocate_decoy_charger | 99.02 ± 0.90% | 99.02 ± 0.90% | 0.00 ± 0.00 |
| CausalTransformer | seen_256 | 98.05 ± 0.98% | 98.05 ± 0.98% | 0.00 ± 0.00 |
| CausalTransformer | unseen_256 | 98.05 ± 0.98% | 98.05 ± 0.98% | 0.00 ± 0.00 |
| CausalTransformer | unseen_384 | 97.85 ± 1.47% | 97.85 ± 1.47% | 0.00 ± 0.00 |
| CausalTransformer | swap_cues_only | 98.83 ± 1.01% | 98.83 ± 1.01% | 0.00 ± 0.00 |
| CausalTransformer | swap_decoy_charger | 98.31 ± 1.11% | 98.31 ± 1.11% | 0.00 ± 0.00 |
| CausalTransformer | relocate_decoy_charger | 97.33 ± 0.81% | 97.33 ± 0.81% | 0.00 ± 0.00 |
| DevGrow-Reflex | rule phase1 | 0.65 ± 1.13% | 5.34 ± 9.25% | 4.69 ± 8.12 |
| DevGrow-Reflex | rule rule | 82.81 ± 18.11% | 99.09 ± 0.90% | 16.28 ± 17.22 |
| DevGrow-Reflex | fault phase1 | 57.55 ± 6.79% | 90.49 ± 2.93% | 32.94 ± 9.68 |
| DevGrow-Reflex | fault fault | 63.28 ± 7.23% | 97.14 ± 1.93% | 33.85 ± 5.98 |
| Mamba-Stable | rule phase1 | 0.13 ± 0.23% | 0.13 ± 0.23% | 0.00 ± 0.00 |
| Mamba-Stable | rule rule | 61.07 ± 28.58% | 61.07 ± 28.58% | 0.00 ± 0.00 |
| Mamba-Stable | fault phase1 | 95.57 ± 1.58% | 95.57 ± 1.58% | 0.00 ± 0.00 |
| Mamba-Stable | fault fault | 97.27 ± 0.39% | 97.27 ± 0.39% | 0.00 ± 0.00 |
| CausalTransformer | rule phase1 | 0.13 ± 0.23% | 0.13 ± 0.23% | 0.00 ± 0.00 |
| CausalTransformer | rule rule | 68.62 ± 2.39% | 68.62 ± 2.39% | 0.00 ± 0.00 |
| CausalTransformer | fault phase1 | 84.77 ± 4.40% | 84.77 ± 4.40% | 0.00 ± 0.00 |
| CausalTransformer | fault fault | 96.09 ± 1.03% | 96.09 ± 1.03% | 0.00 ± 0.00 |


## Suite A replay-free adaptation

Each phase uses 24 updates and zero old replay. The final sequential row evaluates one checkpoint. The reflex adapter contributes up to 7.5 times the gate in residual units. The original dense policy residual remains bounded by its unit tanh output. Static-Reflex matches DevGrow-Reflex's correction range and isolates the developmental topology.

| Model | Stage | Nominal | Rule | Fault |
| --- | --- | --- | --- | --- |
| DevGrow-Reflex | phase1 | 98.44 ± 1.35% | 5.34 ± 9.25% | 90.49 ± 2.93% |
| DevGrow-Reflex | rule | 98.44 ± 1.35% | 99.09 ± 0.90% | 90.49 ± 2.93% |
| DevGrow-Reflex | fault | 98.44 ± 1.35% | 5.34 ± 9.25% | 97.14 ± 1.93% |
| DevGrow-Reflex | sequential_rule_then_fault | 98.44 ± 1.35% | 99.09 ± 0.90% | 97.14 ± 1.93% |
| Static-Reflex | phase1 | 99.09 ± 0.45% | 0.13 ± 0.23% | 90.36 ± 10.66% |
| Static-Reflex | rule | 99.09 ± 0.45% | 99.35 ± 0.45% | 90.36 ± 10.66% |
| Static-Reflex | fault | 99.09 ± 0.45% | 0.13 ± 0.23% | 97.27 ± 0.39% |
| Static-Reflex | sequential_rule_then_fault | 99.09 ± 0.45% | 99.35 ± 0.45% | 97.27 ± 0.39% |
| Mamba-Stable | phase1 | 99.74 ± 0.23% | 0.13 ± 0.23% | 95.57 ± 1.58% |
| Mamba-Stable | rule | 34.11 ± 30.34% | 61.07 ± 28.58% | 29.95 ± 29.55% |
| Mamba-Stable | fault | 99.74 ± 0.45% | 0.00 ± 0.00% | 97.27 ± 0.39% |
| Mamba-Stable | sequential_rule_then_fault | 99.61 ± 0.39% | 0.13 ± 0.23% | 96.88 ± 0.78% |
| CausalTransformer | phase1 | 97.79 ± 0.60% | 0.13 ± 0.23% | 84.77 ± 4.40% |
| CausalTransformer | rule | 35.94 ± 2.07% | 68.62 ± 2.39% | 30.08 ± 7.13% |
| CausalTransformer | fault | 99.22 ± 1.03% | 0.13 ± 0.23% | 96.09 ± 1.03% |
| CausalTransformer | sequential_rule_then_fault | 98.96 ± 0.23% | 0.65 ± 0.23% | 95.83 ± 1.19% |


| Model | Regime | Novel episode | Mean gate | Gate > 0.1 ticks | Mean gate in fault |
| --- | --- | --- | --- | --- | --- |
| DevGrow-Reflex | nominal | 0.00 ± 0.00% | 9.62 ± 16.56% | 10.46 ± 17.97% | 0.00 ± 0.00% |
| DevGrow-Reflex | rule | 100.00 ± 0.00% | 9.29 ± 15.98% | 10.07 ± 17.28% | 0.00 ± 0.00% |
| DevGrow-Reflex | fault | 0.00 ± 0.00% | 59.14 ± 0.26% | 59.25 ± 0.26% | 98.87 ± 0.32% |
| Static-Reflex | nominal | 0.00 ± 0.00% | 9.90 ± 17.04% | 10.39 ± 17.86% | 0.00 ± 0.00% |
| Static-Reflex | rule | 100.00 ± 0.00% | 9.60 ± 16.51% | 10.00 ± 17.17% | 0.00 ± 0.00% |
| Static-Reflex | fault | 0.00 ± 0.00% | 58.87 ± 0.18% | 58.99 ± 0.12% | 98.90 ± 0.40% |


## Suite B replay-free adaptation

Each phase uses 24 updates and zero old replay. The final sequential row evaluates one checkpoint. The reflex adapter contributes up to 7.5 times the gate in residual units. The original dense policy residual remains bounded by its unit tanh output. Static-Reflex matches DevGrow-Reflex's correction range and isolates the developmental topology.

| Model | Stage | Nominal | Rule | Fault |
| --- | --- | --- | --- | --- |
| DevGrow-Reflex | phase1 | 67.84 ± 4.07% | 0.13 ± 0.23% | 0.00 ± 0.00% |
| DevGrow-Reflex | rule | 67.84 ± 4.07% | 64.71 ± 1.93% | 0.00 ± 0.00% |
| DevGrow-Reflex | fault | 67.84 ± 4.07% | 0.13 ± 0.23% | 67.45 ± 7.91% |
| DevGrow-Reflex | sequential_rule_then_fault | 67.84 ± 4.07% | 64.45 ± 1.79% | 67.45 ± 7.91% |
| Static-Reflex | phase1 | 68.10 ± 2.83% | 0.65 ± 0.60% | 0.00 ± 0.00% |
| Static-Reflex | rule | 68.10 ± 2.83% | 63.28 ± 4.74% | 0.00 ± 0.00% |
| Static-Reflex | fault | 68.23 ± 2.60% | 0.65 ± 0.60% | 69.01 ± 8.05% |
| Static-Reflex | sequential_rule_then_fault | 68.23 ± 2.60% | 63.28 ± 4.74% | 69.01 ± 8.05% |
| Mamba-Stable | phase1 | 64.84 ± 6.43% | 16.15 ± 10.95% | 0.00 ± 0.00% |
| Mamba-Stable | rule | 29.69 ± 11.41% | 37.89 ± 3.20% | 0.00 ± 0.00% |
| Mamba-Stable | fault | 58.20 ± 10.63% | 6.90 ± 7.23% | 0.00 ± 0.00% |
| Mamba-Stable | sequential_rule_then_fault | 67.97 ± 1.79% | 7.94 ± 3.54% | 0.00 ± 0.00% |
| CausalTransformer | phase1 | 62.50 ± 5.41% | 2.73 ± 2.07% | 0.00 ± 0.00% |
| CausalTransformer | rule | 21.88 ± 2.82% | 33.46 ± 7.09% | 0.00 ± 0.00% |
| CausalTransformer | fault | 45.18 ± 1.37% | 2.08 ± 2.15% | 0.00 ± 0.00% |
| CausalTransformer | sequential_rule_then_fault | 48.05 ± 7.23% | 4.30 ± 6.14% | 0.00 ± 0.00% |


| Model | Regime | Novel episode | Mean gate | Gate > 0.1 ticks | Mean gate in fault |
| --- | --- | --- | --- | --- | --- |
| DevGrow-Reflex | nominal | 0.00 ± 0.00% | 0.01 ± 0.00% | 0.01 ± 0.00% | 0.00 ± 0.00% |
| DevGrow-Reflex | rule | 100.00 ± 0.00% | 0.01 ± 0.00% | 0.01 ± 0.00% | 0.00 ± 0.00% |
| DevGrow-Reflex | fault | 0.00 ± 0.00% | 52.99 ± 0.91% | 53.03 ± 0.92% | 95.76 ± 0.98% |
| Static-Reflex | nominal | 0.00 ± 0.00% | 0.01 ± 0.01% | 0.02 ± 0.01% | 0.00 ± 0.00% |
| Static-Reflex | rule | 100.00 ± 0.00% | 0.01 ± 0.00% | 0.01 ± 0.00% | 0.00 ± 0.00% |
| Static-Reflex | fault | 0.00 ± 0.00% | 53.11 ± 1.25% | 53.15 ± 1.25% | 95.72 ± 0.81% |


On the separate Suite B development scenarios, sequential fault safe arrival rose from 28.12% with one-step imitation to 52.34% with closed-loop fault adaptation. The formal reflex schedules use the closed-loop adapter objective.

## Causal topology audit

The random-growth null matches the initial degrees and final edge count, with 4,096 draws and Holm correction across suite, seed and statistic. A separate intervention rewires connections while preserving both endpoint degrees. Calibration selects a memory candidate from the four highest in-degree receivers. Held-out selectivity requires positive paired-bootstrap evidence for both intended impairments and their contrasts. Suite A probes the phase-one policy. Suite B probes the sequential checkpoint, where the fault adapter creates a measurable fault-clearance endpoint above the zero-shot floor.

| Suite | Seed | Intra Gini / p | In-degree / p | Out-degree / p | Phase MI bits | Cue MI bits | Double dissociation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 0.436 / 0.0044 | 0.453 / 0.0044 | 0.312 / 0.0474 | 0.2196 | 0.1179 / 0.1334 | True |
| A | 1 | 0.436 / 0.0044 | 0.430 / 0.0044 | 0.438 / 0.0044 | 0.1740 | 0.0834 / 0.1171 | True |
| A | 2 | 0.458 / 0.0044 | 0.391 / 0.0044 | 0.303 / 0.0474 | 0.2236 | 0.0382 / 0.0046 | True |
| B | 0 | 0.265 / 0.0044 | 0.367 / 0.0044 | 0.387 / 0.0044 | 0.0957 | 0.2222 / 0.2764 / 0.3490 | True |
| B | 1 | 0.303 / 0.0044 | 0.400 / 0.0044 | 0.336 / 0.0078 | 0.1143 | 0.2722 / 0.3108 / 0.3718 | True |
| B | 2 | 0.337 / 0.0044 | 0.498 / 0.0044 | 0.305 / 0.0432 | 0.0950 | 0.2913 / 0.0547 / 0.2347 | True |


| Suite | Seed | Intervention | Order drop pp [95% CI] | Fault clearance drop pp [95% CI] |
| --- | --- | --- | --- | --- |
| A | 0 | column_5 | 29.69 [25.78, 33.59] | -1.76 [-3.12, -0.59] |
| A | 0 | column_7 | 0.00 [0.00, 0.00] | -0.20 [-1.17, 0.78] |
| A | 0 | fast_path | -0.39 [-1.17, 0.39] | 77.34 [73.63, 80.86] |
| A | 0 | degree_preserving_rewire | 0.20 [0.00, 0.59] | 1.95 [0.78, 3.32] |
| A | 1 | column_3 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| A | 1 | column_9 | 17.77 [14.45, 21.09] | -3.71 [-5.47, -2.15] |
| A | 1 | fast_path | 0.00 [0.00, 0.00] | 58.79 [54.49, 63.09] |
| A | 1 | degree_preserving_rewire | 0.00 [0.00, 0.00] | 0.98 [-0.20, 2.15] |
| A | 2 | column_10 | 63.87 [59.77, 67.97] | -7.62 [-10.16, -5.27] |
| A | 2 | column_14 | 0.20 [0.00, 0.59] | 0.20 [-0.78, 1.17] |
| A | 2 | fast_path | 0.00 [0.00, 0.00] | 28.91 [25.20, 33.01] |
| A | 2 | degree_preserving_rewire | 0.39 [0.00, 0.98] | 0.59 [-0.39, 1.56] |
| B | 0 | column_3 | 0.39 [-1.17, 1.95] | 0.59 [-0.98, 2.15] |
| B | 0 | column_5 | 26.17 [22.27, 30.27] | 0.00 [-1.95, 1.95] |
| B | 0 | column_11 | 0.59 [-1.37, 2.73] | 0.78 [-1.56, 2.93] |
| B | 0 | fast_path | 4.10 [1.37, 6.84] | 60.16 [55.86, 64.45] |
| B | 0 | degree_preserving_rewire | 0.20 [-2.15, 2.34] | 7.03 [4.10, 10.16] |
| B | 1 | column_8 | 0.20 [-0.39, 0.98] | -0.98 [-1.95, 0.00] |
| B | 1 | column_15 | 12.50 [9.77, 15.62] | -0.59 [-1.56, 0.20] |
| B | 1 | fast_path | 1.37 [-1.37, 4.10] | 86.13 [82.91, 89.06] |
| B | 1 | degree_preserving_rewire | -0.98 [-3.12, 0.98] | 1.76 [-0.78, 4.30] |
| B | 2 | column_4 | 26.95 [23.24, 30.86] | -0.20 [-1.27, 0.98] |
| B | 2 | column_9 | 0.78 [-0.20, 1.76] | -0.20 [-1.76, 1.17] |
| B | 2 | fast_path | 1.56 [-1.17, 4.40] | 84.57 [81.25, 87.70] |
| B | 2 | degree_preserving_rewire | 1.17 [-0.98, 3.32] | 6.05 [3.41, 8.79] |


## ARM64 C++20 latency and FP32 parity

The model-only benchmark uses batch one, recorded sensor traces and measured action feedback. It excludes the shared servo and simulator. FP32 parity uses maximum absolute error below 1e-5 against the Torch CPU recurrence, including recorded internal states. Timing maxima describe measured samples.

Compiler g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0. CPU affinity 0. Per-run CPU frequency visibility, Linux load and available thermal probes are recorded in the native JSON.

| Suite | Model | Trace | MAC upper bound | p50 µs | p95 µs | p99 µs | Max µs | Samples | Max FP32 error | Parity pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | DevGrow-Reflex | nominal | 48114 ± 734 | 5.73 ± 0.50 | 9.63 ± 1.63 | 17.17 ± 3.59 | 2668.50 | 56880 | 5.25e-06 | 3/3 |
| A | DevGrow-Reflex | rule | 48114 ± 734 | 5.77 ± 0.50 | 8.37 ± 0.49 | 13.07 ± 1.99 | 270.80 | 56880 | 3.81e-06 | 3/3 |
| A | DevGrow-Reflex | fault | 48114 ± 734 | 5.80 ± 0.40 | 9.77 ± 1.51 | 12.80 ± 1.47 | 406.40 | 56880 | 2.86e-06 | 3/3 |
| A | Static-Reflex | nominal | 36527 ± 0 | 4.77 ± 0.06 | 9.00 ± 3.04 | 13.37 ± 2.04 | 629.30 | 56880 | 7.87e-06 | 3/3 |
| A | Static-Reflex | rule | 36527 ± 0 | 4.80 ± 0.00 | 5.73 ± 0.06 | 8.50 ± 2.08 | 2574.10 | 56880 | 3.81e-06 | 3/3 |
| A | Static-Reflex | fault | 36527 ± 0 | 4.77 ± 0.06 | 5.57 ± 0.12 | 10.43 ± 0.72 | 843.90 | 56880 | 3.81e-06 | 3/3 |
| A | Mamba-Stable | nominal | 117504 ± 0 | 14.33 ± 0.06 | 18.77 ± 1.10 | 30.63 ± 1.61 | 646.80 | 56880 | 1.14e-05 | 2/3 |
| A | Mamba-Stable | rule | 117504 ± 0 | 14.33 ± 0.06 | 18.30 ± 0.66 | 32.30 ± 4.23 | 3662.10 | 56880 | 1.34e-05 | 2/3 |
| A | Mamba-Stable | fault | 117504 ± 0 | 14.27 ± 0.06 | 22.13 ± 5.60 | 36.53 ± 6.54 | 5404.80 | 56880 | 1.14e-05 | 2/3 |
| A | CausalTransformer | nominal | 477120 ± 0 | 34.13 ± 1.97 | 54.60 ± 2.67 | 93.77 ± 8.45 | 6593.30 | 56880 | 0.000645 | 2/3 |
| A | CausalTransformer | rule | 477120 ± 0 | 34.17 ± 1.78 | 53.57 ± 2.39 | 80.93 ± 9.15 | 4613.80 | 56880 | 0.000741 | 2/3 |
| A | CausalTransformer | fault | 477120 ± 0 | 34.83 ± 1.33 | 55.00 ± 3.98 | 92.60 ± 4.59 | 10436.00 | 56880 | 7.03e-06 | 3/3 |
| B | DevGrow-Reflex | nominal | 46487 ± 1537 | 5.10 ± 0.62 | 7.60 ± 1.28 | 12.07 ± 2.80 | 636.80 | 46080 | 1.91e-06 | 3/3 |
| B | DevGrow-Reflex | rule | 46487 ± 1537 | 5.10 ± 0.62 | 8.43 ± 3.87 | 14.67 ± 9.99 | 4022.90 | 46080 | 2.86e-06 | 3/3 |
| B | DevGrow-Reflex | fault | 46487 ± 1537 | 5.03 ± 0.93 | 6.57 ± 0.12 | 11.17 ± 1.96 | 439.90 | 46080 | 1.91e-06 | 3/3 |
| B | Static-Reflex | nominal | 38447 ± 0 | 4.80 ± 0.00 | 7.00 ± 1.44 | 11.33 ± 0.99 | 369.80 | 46080 | 2.86e-06 | 3/3 |
| B | Static-Reflex | rule | 38447 ± 0 | 4.83 ± 0.06 | 5.93 ± 0.06 | 12.47 ± 2.75 | 4108.30 | 46080 | 1.91e-06 | 3/3 |
| B | Static-Reflex | fault | 38447 ± 0 | 4.87 ± 0.06 | 6.67 ± 0.87 | 11.00 ± 3.67 | 4193.90 | 46080 | 2.86e-06 | 3/3 |
| B | Mamba-Stable | nominal | 119424 ± 0 | 14.63 ± 0.06 | 18.67 ± 0.31 | 31.87 ± 3.84 | 758.90 | 46080 | 9.54e-06 | 3/3 |
| B | Mamba-Stable | rule | 119424 ± 0 | 14.70 ± 0.00 | 22.93 ± 5.51 | 34.87 ± 9.97 | 2040.60 | 46080 | 1.14e-05 | 2/3 |
| B | Mamba-Stable | fault | 119424 ± 0 | 14.67 ± 0.06 | 18.70 ± 0.36 | 34.47 ± 4.22 | 746.20 | 46080 | 9.54e-06 | 3/3 |
| B | CausalTransformer | nominal | 477600 ± 0 | 31.33 ± 1.96 | 49.57 ± 4.97 | 81.27 ± 7.43 | 4814.00 | 46080 | 8.58e-06 | 3/3 |
| B | CausalTransformer | rule | 477600 ± 0 | 31.50 ± 3.06 | 48.27 ± 6.09 | 83.37 ± 6.81 | 2197.80 | 46080 | 1.34e-05 | 2/3 |
| B | CausalTransformer | fault | 477600 ± 0 | 30.77 ± 1.86 | 51.17 ± 2.25 | 90.77 ± 3.74 | 1829.70 | 46080 | 7.63e-06 | 3/3 |

The v5 desktop p50 references were 8.00 µs for DevGrow, 14.00 µs for Mamba and 30.20 µs for Transformer. The original Suite A Mamba MAC reference is 117,504.

## Conclusions and remaining weaknesses

- Suite A unseen_384 safe arrival was 97.85 ± 2.22% for DevGrow-Reflex, 99.22 ± 0.59% for Static-Reflex, 98.89 ± 0.41% for Mamba-Stable, 97.85 ± 1.47% for CausalTransformer.
- Suite B unseen_512 safe arrival was 66.67 ± 1.59% for DevGrow-Reflex, 68.36 ± 2.37% for Static-Reflex, 67.12 ± 6.23% for Mamba-Stable, 59.38 ± 7.61% for CausalTransformer.
- Suite B unseen_512 paired DevGrow-Reflex margin was -1.69 ± 2.88 percentage points against Static-Reflex, with wins in 1/3 seeds.
- Suite B unseen_512_severe_sensor_drop paired DevGrow-Reflex margin was -12.50 ± 6.63 percentage points against Mamba-Stable, with wins in 0/3 seeds.
- Suite A DevGrow-Reflex final sequential safe arrival was 98.44 ± 1.35% on nominal, 99.09 ± 0.90% on rule, 97.14 ± 1.93% on fault. The nominal mean met 98%.
- Suite B DevGrow-Reflex final sequential safe arrival was 67.84 ± 4.07% on nominal, 64.45 ± 1.79% on rule, 67.45 ± 7.91% on fault.
- Strict double dissociation passed 6/6 audited seeds.
- Strict native FP32 parity had 7 failing traces. Per-field maxima are in the native JSON. Minimum trace-level goal argmax agreement was 100.00%.
- The first severe-drag transition precedes the first affected observation. The simulator samples chassis clearance at the midpoint and endpoint and omits continuum track–soil dynamics, electrical transients and camera detection uncertainty.

## Reproduction

Run from the research directory in WSL2 with /opt/agtc-brain-cuda/bin/python -B.

    /opt/agtc-brain-cuda/bin/python -B selfgen_vehicle_v6_diagnosis.py
    /opt/agtc-brain-cuda/bin/python -B selfgen_vehicle_v6_tests.py
    /opt/agtc-brain-cuda/bin/python -B selfgen_vehicle_v6_study.py smoke
    /opt/agtc-brain-cuda/bin/python -B selfgen_vehicle_v6_study.py formal
    /opt/agtc-brain-cuda/bin/python -B selfgen_vehicle_v6_adapt.py
    /opt/agtc-brain-cuda/bin/python -B selfgen_vehicle_v6_audit.py
    /opt/agtc-brain-cuda/bin/python -B selfgen_vehicle_v6_native.py
    /opt/agtc-brain-cuda/bin/python -B selfgen_vehicle_v6_report.py
    /opt/agtc-brain-cuda/bin/python -B selfgen_vehicle_v6_verify.py

Per-seed JSON includes training traces, paired episode outcomes, checkpoint hashes, collision onset and gate evidence. [Diagnosis](diagnosis_v5_fault.json), [geometry](geometry_gate.json), [smoke](smoke_gate.json), [topology](topology_audit.json), [native](native_sequential_rule_then_fault.json).
