# AxiomNet public benchmark suite

The flagship suite evaluates 10 task configurations across five public domains on the NVIDIA RTX Spark N1X 80 GB GPU in WSL2 Ubuntu 26.04. The plan covers **120 final cells** with training seeds 0, 1 and 2. The LR record includes 36 preserved pilot trials and 30 new trials. Each reported mean uses three seed-level values, and SD is the sample standard deviation.

The benchmark imports the original [AxiomBlock and AxiomBackbone](../axiomnet_v1/models.py). The [cost audit](cost_audit.json) records source digests, whole-model parameter counts, host latency and FP32 streaming parity. The [data provenance](data_provenance.json) records archive digests, public splits and pinned source revisions. A few datasets from the original matrix remain in the provenance record for reproducibility.

**Deployment status.** The RK3588 C++20 target-compiled runtime and real-board validation remain pending. The target control period, deadline, p99 jitter, worst-case execution bound, peak memory, power and thermal budgets require board-side evidence. This suite measures offline PyTorch workloads on N1X and its WSL host CPU.

## Training and evaluation

| Domain | Task | Protocol |
|---|---|---|
| Language | WikiText-2-raw | Official UTF-8 byte stream. Train at context length 256. Compute test BPB at 256, 512 and 1,024. Disjoint context segments count each predictable byte once. |
| Associative recall | MQAR-256 | 32 key–value pairs with the Zoology power-law query layout and a 128-token alphabet, including 64 possible answers. Train at length 256. Test at 256 and 512 with the same pair count. |
| Physical forecasting | ETTm1, H=96 | 69,680 available rows and seven sensor channels. Use the canonical first 12/4/4 months for train/validation/test, with train-only Z-score statistics. Forecast 96 steps from 96. Report standardized-space MSE and MAE. Sensor stress adds Gaussian jitter σ=0.25 and masks each input channel for the window independently with probability 0.10. |
| Memory RL | POPGym RepeatPrevious and RepeatFirst | Stock Easy v0 tasks. RepeatPrevious tests one-step memory. RepeatFirst requires retaining the initial observation for the episode. Train for 1,048,576 transitions. Evaluate undiscounted return across 32 held-out episodes with sampled actions. |
| 3D locomotion | MuJoCo Hopper-v5 and Walker2d-v5 | Stock Gymnasium dynamics, 1.5M training transitions and 32 held-out episodes scored with mean actions. Paired dropout episodes mask actuated joint velocities to their training means on 25% of steps. Root velocities stay visible. |
| Vision | CIFAR-10 and CIFAR-100 | Official train/test archives. Report top-1 and CIFAR-100 top-5 on clean images, Gaussian noise σ=0.15, 16×16 cutout, horizontal seven-pixel motion blur and 5×5 box blur. |
| Speech | Google Speech Commands v2 | Official 35-class splits from the archive's validation and testing lists. Reuse the packed 101×64 log-Mel features. Test official classification accuracy, 5 dB additive waveform noise and a 25-frame contiguous temporal drop. |

Source protocols and references [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/blob/c8a1c90b2b6554c017d92ca208fc0c03460685be/dataset_infos.json) · [Zoology MQAR](https://arxiv.org/abs/2312.04927) · [ETT and Time-Series-Library](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e) · [POPGym](https://github.com/proroklab/popgym) · [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html) · [Speech Commands](https://arxiv.org/abs/1804.03209).

- The sequence families share depth, task heads, pre-normalization and a residual SwiGLU sublayer. MambaSSM uses Mamba-1 with expansion 2, convolution width 4 and 16 states per channel. CausalTransformer uses RoPE and causal SDPA. GRU uses a residual recurrent layer. Width selection matches full trainable parameter counts within 10% of the task target, with a maximum pairwise ratio of 1.10. [Mamba](https://arxiv.org/abs/2312.00752) · [RoFormer](https://arxiv.org/abs/2104.09864)
- All four matched forecast models use the same affine RevIN adapter. DLinear and PatchTST are independently sized reference anchors. DLinear uses its 25-step moving-average decomposition. PatchTST uses its upstream normalization, 16/8 patches, three 128-wide encoder layers and 16 heads. Both anchors share the 96-step windows and validation selection. [DLinear](https://arxiv.org/abs/2205.13504) · [PatchTST](https://openreview.net/forum?id=Jbdc0vTOcol) · [RevIN](https://openreview.net/forum?id=cGDAkQo1C0p)
- Supervised sequence and speech sweeps use 3e−4, 1e−3 and 3e−3. ETTm1 uses 1e−4, 5e−4 and 1e−3. LR selection uses seed-0 validation only, with the chosen LR then fixed for all three final seeds. Speech trials use four epochs of 256 shuffled minibatches and score the full validation split. Final speech training uses all training utterances for 25 epochs. WikiText-2 and MQAR reuse the archived sweeps. S5 reuses archived validation measurements as a pilot. ListOps is outside this matrix.
- POPGym PPO uses Adam at 5e−4, six update epochs, GAE λ=0.99 and entropy coefficient 0.001. MuJoCo uses Adam at 3e−4, ten update epochs, λ=0.95 and clipped running observation and reward normalization. Both use per-minibatch advantage normalization, clipped policy and value losses, and recurrent replay with true preceding observations. MuJoCo time-limit bootstrapping uses the terminal observation. Five trained MQAR, POPGym and MuJoCo seed-0 checkpoints are reused and evaluated on the final held-out stream. HalfCheetah supplies a cached gate measurement only. [CleanRL PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py)
- MuJoCo Mamba replay rounds the physical tensor shape up to four rows and 32 steps to limit Triton variants. Padding is placed after the true causal observation prefix and outside the indexed PPO loss. A CUDA check compared selected logits, values, loss and parameter gradients against an unpadded batch with `rtol=2e-4` and `atol=2e-5`. The two partial seed-0 jobs were restarted from initialization with this layout.
- Vision uses the same optimizer, schedule and augmentation for AxiomNet, ViT and ResNet. All use 200 epochs, batch 256 and AdamW at 2e−3 with 0.05 weight decay on multidimensional parameters, ten epochs of linear warmup and cosine decay. Images and labels stay on CUDA. Batched transforms implement 4-pixel reflection padding with a random crop, horizontal flip, 0.25-probability erasing and batchwise Mixup or CutMix with combined probability 0.50 and Beta(0.2, 0.2) coefficients. Label smoothing is 0.05. Stochastic depth ramps to 0.10 with depth. AxiomNet applies stochastic depth to the imported blocks' residual increments. The ViT gate uses the fixed 45k/5k training/validation split. Final vision training starts from scratch on all 50,000 training images after the gate passes 87% validation top-1.

## Reproduction on N1X

From the worktree root inside WSL, using the preserved local datasets, reference code, packed audio and audit:

```bash
suite=算法/脑区网络研究/runs/axiomnet_public_suite_v1
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 MPLBACKEND=Agg MUJOCO_GL=disable
py=.cache/public_bench_venv/bin/python
"$py" "$suite/run.py" --stage all --workers 3
"$py" "$suite/report.py" --require-complete
```

The foreground scheduler checks the branch, GPU identity and free memory before scheduling workers. Completed cells are skipped and interrupted cells resume from their latest checkpoint. Checkpoints, logs, datasets and raw features live in the ignored worktree cache. The `nonvision` and `vision` stages can run in separate foreground sessions within the same three-worker total. The vision stage requires the passed CIFAR-10 ViT gate. The [benchmark summary](benchmark_summary.json) records test denominators and per-seed metrics, with selected validation trials in [lr_sweep.json](lr_sweep.json).

<!-- results: generated by report.py -->

## Measured results

**120 / 120 final cells complete.**
66 / 66 LR trials complete.

### Seed-0 sanity gates

| Task | Family | Gate | Measured | Status |
|---|---|---:|---:|---|
| MQAR-256 | CausalTransformer | ≥ 90.00% | 100.00% | passed |
| RepeatPrevious | GRU | ≥ 0.850 | 0.939 | passed |
| RepeatPrevious | CausalTransformer | ≥ 0.850 | 0.980 | passed |
| HalfCheetah-v5 | GRU | > 1,500.0 | 1,583.4 | passed |
| Hopper-v5 | GRU | > 1,000.0 | 3,228.6 | passed |
| Walker2d-v5 | GRU | > 1,000.0 | 1,091.3 | passed |
| CIFAR-10 | ViT | ≥ 87.00% | 88.48% | passed |

### Earlier sanity attempts

- **HalfCheetah-v5 GRU s0** scored 1,486.94 after 1,500,000 transitions.
- **CIFAR-10 ViT s0** reached 80.20% validation top-1 in 1,990.4 s with the earlier 120-epoch recipe.

The CUDA-resident ViT gate reached **88.48%** validation top-1 in **1,954.6 s** across 200 epochs and 35,200 updates. Runtime includes CUDA setup, training, validation and checkpoint writes, giving 4,605 training images/s on average. Concurrent jobs share the same GPU. The 45–90 s target remains unmet at the measured gate configuration.

### Before vs. after baseline tuning

| Task | Baseline | Archived mean ± sample SD [s0, s1, s2] | Fair test mean ± sample SD [s0, s1, s2] |
|---|---|---:|---:|
| MQAR-256 | CausalTransformer | 3.44% ± 0.30% [3.21%, 3.31%, 3.78%] | 100.00% ± 0.00% [100.00%, 100.00%, 100.00%] |
| RepeatPrevious | GRU | 0.083 ± 0.098 [0.111, -0.026, 0.164] | 0.960 ± 0.015 [0.966, 0.971, 0.943] |
| RepeatPrevious | CausalTransformer | -0.378 ± 0.153 [-0.207, -0.504, -0.422] | 0.981 ± 0.008 [0.974, 0.990, 0.980] |
| CIFAR-10 | ViT | 82.43% ± 0.47% [82.94%, 82.02%, 82.34%] | 89.30% ± 0.22% [89.35%, 89.06%, 89.50%] |

Archived results use the earlier task recipes. The differences reflect the joint effect of recipe, architecture or evaluation changes documented above.

### Language modeling

| Task | Family | Condition / metric | Mean ± sample SD [s0, s1, s2] |
|---|---|---|---|
| WikiText-2 | AxiomNet | L256/bpb | 1.7928 ± 0.0061 [1.7878, 1.7910, 1.7996] |
| WikiText-2 | AxiomNet | L512/bpb | 1.7757 ± 0.0066 [1.7704, 1.7736, 1.7831] |
| WikiText-2 | AxiomNet | L1024/bpb | 1.7669 ± 0.0065 [1.7617, 1.7647, 1.7742] |
| WikiText-2 | MambaSSM | L256/bpb | 1.7862 ± 0.0048 [1.7866, 1.7811, 1.7908] |
| WikiText-2 | MambaSSM | L512/bpb | 1.7695 ± 0.0052 [1.7701, 1.7640, 1.7743] |
| WikiText-2 | MambaSSM | L1024/bpb | 1.7612 ± 0.0056 [1.7620, 1.7553, 1.7663] |
| WikiText-2 | CausalTransformer | L256/bpb | 1.8066 ± 0.0040 [1.8064, 1.8106, 1.8027] |
| WikiText-2 | CausalTransformer | L512/bpb | 3.3105 ± 0.2524 [3.0191, 3.4611, 3.4513] |
| WikiText-2 | CausalTransformer | L1024/bpb | 4.8515 ± 0.3528 [4.4577, 4.9577, 5.1390] |
| WikiText-2 | GRU | L256/bpb | 1.7947 ± 0.0034 [1.7929, 1.7926, 1.7986] |
| WikiText-2 | GRU | L512/bpb | 1.7792 ± 0.0034 [1.7772, 1.7772, 1.7831] |
| WikiText-2 | GRU | L1024/bpb | 1.7710 ± 0.0034 [1.7689, 1.7692, 1.7749] |

### Associative recall

| Task | Family | Condition / metric | Mean ± sample SD [s0, s1, s2] |
|---|---|---|---|
| MQAR-256 | AxiomNet | L256/accuracy | 99.99% ± 0.01% [99.99%, 99.97%, 100.00%] |
| MQAR-256 | AxiomNet | L512/accuracy | 99.99% ± 0.01% [99.99%, 99.98%, 99.99%] |
| MQAR-256 | MambaSSM | L256/accuracy | 13.01% ± 19.08% [2.37%, 35.04%, 1.63%] |
| MQAR-256 | MambaSSM | L512/accuracy | 13.01% ± 19.12% [2.28%, 35.08%, 1.67%] |
| MQAR-256 | CausalTransformer | L256/accuracy | 100.00% ± 0.00% [100.00%, 100.00%, 100.00%] |
| MQAR-256 | CausalTransformer | L512/accuracy | 97.81% ± 0.79% [97.77%, 97.05%, 98.63%] |
| MQAR-256 | GRU | L256/accuracy | 1.51% ± 0.04% [1.48%, 1.51%, 1.55%] |
| MQAR-256 | GRU | L512/accuracy | 1.50% ± 0.02% [1.48%, 1.49%, 1.52%] |

### Physical forecasting

| Task | Family | Condition / metric | Mean ± sample SD [s0, s1, s2] |
|---|---|---|---|
| ETTm1-H96 | AxiomNet | clean/mse | 0.4224 ± 0.0051 [0.4165, 0.4255, 0.4252] |
| ETTm1-H96 | AxiomNet | clean/mae | 0.4310 ± 0.0020 [0.4297, 0.4299, 0.4333] |
| ETTm1-H96 | AxiomNet | sensor_stress/mse | 0.5416 ± 0.0110 [0.5291, 0.5462, 0.5497] |
| ETTm1-H96 | AxiomNet | sensor_stress/mae | 0.4986 ± 0.0036 [0.4945, 0.5011, 0.5002] |
| ETTm1-H96 | MambaSSM | clean/mse | 0.3875 ± 0.0063 [0.3806, 0.3930, 0.3890] |
| ETTm1-H96 | MambaSSM | clean/mae | 0.4108 ± 0.0031 [0.4075, 0.4136, 0.4113] |
| ETTm1-H96 | MambaSSM | sensor_stress/mse | 0.4907 ± 0.0163 [0.5095, 0.4823, 0.4803] |
| ETTm1-H96 | MambaSSM | sensor_stress/mae | 0.4691 ± 0.0087 [0.4792, 0.4639, 0.4643] |
| ETTm1-H96 | CausalTransformer | clean/mse | 0.4069 ± 0.0263 [0.3986, 0.4363, 0.3858] |
| ETTm1-H96 | CausalTransformer | clean/mae | 0.4150 ± 0.0151 [0.4129, 0.4311, 0.4010] |
| ETTm1-H96 | CausalTransformer | sensor_stress/mse | 0.5297 ± 0.0396 [0.5227, 0.5723, 0.4940] |
| ETTm1-H96 | CausalTransformer | sensor_stress/mae | 0.4917 ± 0.0205 [0.4920, 0.5120, 0.4710] |
| ETTm1-H96 | GRU | clean/mse | 0.3797 ± 0.0043 [0.3809, 0.3833, 0.3750] |
| ETTm1-H96 | GRU | clean/mae | 0.4044 ± 0.0033 [0.4072, 0.4054, 0.4007] |
| ETTm1-H96 | GRU | sensor_stress/mse | 0.5146 ± 0.0165 [0.4983, 0.5312, 0.5143] |
| ETTm1-H96 | GRU | sensor_stress/mae | 0.4815 ± 0.0053 [0.4754, 0.4856, 0.4834] |
| ETTm1-H96 | DLinear | clean/mse | 0.3451 ± 0.0011 [0.3463, 0.3449, 0.3442] |
| ETTm1-H96 | DLinear | clean/mae | 0.3720 ± 0.0018 [0.3703, 0.3718, 0.3738] |
| ETTm1-H96 | DLinear | sensor_stress/mse | 0.4308 ± 0.0008 [0.4312, 0.4299, 0.4314] |
| ETTm1-H96 | DLinear | sensor_stress/mae | 0.4253 ± 0.0026 [0.4234, 0.4243, 0.4283] |
| ETTm1-H96 | PatchTST | clean/mse | 0.3340 ± 0.0042 [0.3380, 0.3296, 0.3346] |
| ETTm1-H96 | PatchTST | clean/mae | 0.3723 ± 0.0045 [0.3752, 0.3672, 0.3746] |
| ETTm1-H96 | PatchTST | sensor_stress/mse | 0.4229 ± 0.0032 [0.4259, 0.4196, 0.4233] |
| ETTm1-H96 | PatchTST | sensor_stress/mae | 0.4270 ± 0.0032 [0.4291, 0.4232, 0.4286] |

### Memory RL and locomotion

| Task | Family | Condition / metric | Mean ± sample SD [s0, s1, s2] |
|---|---|---|---|
| RepeatPrevious | AxiomNet | clean/return | 0.987 ± 0.010 [0.986, 0.997, 0.977] |
| RepeatPrevious | MambaSSM | clean/return | 0.980 ± 0.004 [0.984, 0.980, 0.977] |
| RepeatPrevious | CausalTransformer | clean/return | 0.981 ± 0.008 [0.974, 0.990, 0.980] |
| RepeatPrevious | GRU | clean/return | 0.960 ± 0.015 [0.966, 0.971, 0.943] |
| RepeatFirst | AxiomNet | clean/return | 0.958 ± 0.014 [0.944, 0.960, 0.971] |
| RepeatFirst | MambaSSM | clean/return | -0.136 ± 0.298 [-0.230, 0.199, -0.375] |
| RepeatFirst | CausalTransformer | clean/return | 0.968 ± 0.014 [0.979, 0.952, 0.973] |
| RepeatFirst | GRU | clean/return | 0.989 ± 0.006 [0.982, 0.994, 0.991] |
| Hopper-v5 | AxiomNet | clean/return | 653.5 ± 312.0 [553.6, 403.7, 1,003.2] |
| Hopper-v5 | AxiomNet | velocity_dropout/return | 563.8 ± 218.9 [479.2, 399.9, 812.4] |
| Hopper-v5 | MambaSSM | clean/return | 661.5 ± 105.4 [713.5, 730.8, 540.3] |
| Hopper-v5 | MambaSSM | velocity_dropout/return | 563.4 ± 108.6 [475.3, 684.7, 530.0] |
| Hopper-v5 | CausalTransformer | clean/return | 954.5 ± 439.5 [1,457.4, 762.3, 643.8] |
| Hopper-v5 | CausalTransformer | velocity_dropout/return | 1,125.5 ± 854.8 [2,104.8, 742.2, 529.4] |
| Hopper-v5 | GRU | clean/return | 2,327.3 ± 1,423.1 [3,234.2, 3,060.4, 687.1] |
| Hopper-v5 | GRU | velocity_dropout/return | 2,204.8 ± 1,313.8 [3,030.9, 2,893.7, 689.8] |
| Walker2d-v5 | AxiomNet | clean/return | 603.3 ± 75.5 [617.2, 670.9, 521.9] |
| Walker2d-v5 | AxiomNet | velocity_dropout/return | 577.9 ± 99.4 [605.8, 660.3, 467.5] |
| Walker2d-v5 | MambaSSM | clean/return | 699.1 ± 149.7 [533.0, 823.6, 740.7] |
| Walker2d-v5 | MambaSSM | velocity_dropout/return | 611.5 ± 51.3 [573.3, 669.9, 591.4] |
| Walker2d-v5 | CausalTransformer | clean/return | 823.8 ± 236.0 [1,085.7, 758.0, 627.8] |
| Walker2d-v5 | CausalTransformer | velocity_dropout/return | 740.7 ± 120.1 [860.3, 741.9, 620.1] |
| Walker2d-v5 | GRU | clean/return | 1,019.8 ± 266.4 [1,070.2, 1,257.4, 731.8] |
| Walker2d-v5 | GRU | velocity_dropout/return | 813.7 ± 72.4 [869.3, 731.8, 840.0] |

### Vision and speech

| Task | Family | Condition / metric | Mean ± sample SD [s0, s1, s2] |
|---|---|---|---|
| CIFAR-10 | AxiomNet | clean/accuracy | 91.29% ± 0.03% [91.26%, 91.29%, 91.32%] |
| CIFAR-10 | AxiomNet | gaussian/accuracy | 18.39% ± 1.23% [19.80%, 17.56%, 17.80%] |
| CIFAR-10 | AxiomNet | cutout/accuracy | 76.44% ± 0.45% [76.33%, 76.93%, 76.05%] |
| CIFAR-10 | AxiomNet | motion/accuracy | 46.57% ± 3.09% [43.08%, 47.69%, 48.95%] |
| CIFAR-10 | AxiomNet | box/accuracy | 28.16% ± 2.00% [25.88%, 29.62%, 28.99%] |
| CIFAR-10 | ViT | clean/accuracy | 89.30% ± 0.22% [89.35%, 89.06%, 89.50%] |
| CIFAR-10 | ViT | gaussian/accuracy | 24.31% ± 4.07% [21.62%, 29.00%, 22.32%] |
| CIFAR-10 | ViT | cutout/accuracy | 72.68% ± 0.60% [73.04%, 73.01%, 71.98%] |
| CIFAR-10 | ViT | motion/accuracy | 47.03% ± 1.07% [46.17%, 46.69%, 48.23%] |
| CIFAR-10 | ViT | box/accuracy | 32.58% ± 0.43% [32.10%, 32.74%, 32.91%] |
| CIFAR-10 | ResNet | clean/accuracy | 94.86% ± 0.19% [94.82%, 94.69%, 95.07%] |
| CIFAR-10 | ResNet | gaussian/accuracy | 12.91% ± 1.06% [13.82%, 13.15%, 11.75%] |
| CIFAR-10 | ResNet | cutout/accuracy | 83.14% ± 0.67% [83.82%, 83.11%, 82.49%] |
| CIFAR-10 | ResNet | motion/accuracy | 40.38% ± 1.34% [40.40%, 39.04%, 41.71%] |
| CIFAR-10 | ResNet | box/accuracy | 15.68% ± 0.29% [15.74%, 15.36%, 15.93%] |
| CIFAR-100 | AxiomNet | clean/accuracy | 68.48% ± 0.46% [68.26%, 69.01%, 68.18%] |
| CIFAR-100 | AxiomNet | clean/top5 | 87.64% ± 0.19% [87.67%, 87.81%, 87.44%] |
| CIFAR-100 | AxiomNet | gaussian/accuracy | 5.48% ± 0.06% [5.49%, 5.42%, 5.54%] |
| CIFAR-100 | AxiomNet | gaussian/top5 | 15.31% ± 0.61% [15.31%, 15.92%, 14.71%] |
| CIFAR-100 | AxiomNet | cutout/accuracy | 48.18% ± 0.47% [47.64%, 48.51%, 48.38%] |
| CIFAR-100 | AxiomNet | cutout/top5 | 74.59% ± 0.61% [73.98%, 75.20%, 74.59%] |
| CIFAR-100 | AxiomNet | motion/accuracy | 24.26% ± 0.45% [24.68%, 24.30%, 23.79%] |
| CIFAR-100 | AxiomNet | motion/top5 | 47.19% ± 0.77% [48.04%, 46.98%, 46.55%] |
| CIFAR-100 | AxiomNet | box/accuracy | 16.44% ± 0.74% [16.95%, 15.59%, 16.78%] |
| CIFAR-100 | AxiomNet | box/top5 | 35.36% ± 0.62% [35.96%, 34.73%, 35.39%] |
| CIFAR-100 | ViT | clean/accuracy | 64.87% ± 0.44% [64.38%, 64.99%, 65.23%] |
| CIFAR-100 | ViT | clean/top5 | 85.47% ± 0.14% [85.44%, 85.35%, 85.62%] |
| CIFAR-100 | ViT | gaussian/accuracy | 5.57% ± 0.66% [6.28%, 5.43%, 4.99%] |
| CIFAR-100 | ViT | gaussian/top5 | 16.92% ± 0.03% [16.92%, 16.94%, 16.89%] |
| CIFAR-100 | ViT | cutout/accuracy | 46.85% ± 0.22% [46.65%, 47.09%, 46.80%] |
| CIFAR-100 | ViT | cutout/top5 | 72.79% ± 0.68% [72.33%, 73.57%, 72.48%] |
| CIFAR-100 | ViT | motion/accuracy | 23.35% ± 0.73% [23.13%, 24.16%, 22.75%] |
| CIFAR-100 | ViT | motion/top5 | 47.49% ± 1.20% [46.62%, 48.86%, 46.99%] |
| CIFAR-100 | ViT | box/accuracy | 16.10% ± 0.78% [16.02%, 16.91%, 15.36%] |
| CIFAR-100 | ViT | box/top5 | 34.68% ± 1.22% [34.71%, 35.88%, 33.45%] |
| CIFAR-100 | ResNet | clean/accuracy | 74.71% ± 0.46% [74.93%, 75.02%, 74.18%] |
| CIFAR-100 | ResNet | clean/top5 | 92.23% ± 0.06% [92.27%, 92.26%, 92.17%] |
| CIFAR-100 | ResNet | gaussian/accuracy | 3.19% ± 0.47% [3.17%, 3.67%, 2.74%] |
| CIFAR-100 | ResNet | gaussian/top5 | 10.43% ± 0.50% [10.22%, 11.00%, 10.07%] |
| CIFAR-100 | ResNet | cutout/accuracy | 54.47% ± 1.49% [53.62%, 56.19%, 53.59%] |
| CIFAR-100 | ResNet | cutout/top5 | 80.02% ± 1.26% [79.46%, 81.46%, 79.14%] |
| CIFAR-100 | ResNet | motion/accuracy | 14.99% ± 1.24% [14.41%, 16.41%, 14.14%] |
| CIFAR-100 | ResNet | motion/top5 | 37.89% ± 1.94% [37.15%, 40.09%, 36.42%] |
| CIFAR-100 | ResNet | box/accuracy | 7.67% ± 0.15% [7.85%, 7.58%, 7.59%] |
| CIFAR-100 | ResNet | box/top5 | 22.37% ± 0.48% [22.01%, 22.18%, 22.92%] |
| SpeechCommands-v2 | AxiomNet | clean/accuracy | 95.16% ± 0.10% [95.27%, 95.15%, 95.06%] |
| SpeechCommands-v2 | AxiomNet | noise_5db/accuracy | 56.94% ± 2.60% [54.40%, 59.60%, 56.82%] |
| SpeechCommands-v2 | AxiomNet | time_dropout/accuracy | 63.87% ± 1.10% [63.73%, 65.03%, 62.85%] |
| SpeechCommands-v2 | MambaSSM | clean/accuracy | 94.54% ± 0.83% [95.33%, 93.67%, 94.62%] |
| SpeechCommands-v2 | MambaSSM | noise_5db/accuracy | 52.01% ± 13.50% [62.77%, 36.86%, 56.39%] |
| SpeechCommands-v2 | MambaSSM | time_dropout/accuracy | 61.29% ± 1.22% [62.53%, 60.09%, 61.26%] |
| SpeechCommands-v2 | CausalTransformer | clean/accuracy | 94.76% ± 0.24% [94.51%, 94.78%, 94.98%] |
| SpeechCommands-v2 | CausalTransformer | noise_5db/accuracy | 56.12% ± 1.40% [57.60%, 55.95%, 54.82%] |
| SpeechCommands-v2 | CausalTransformer | time_dropout/accuracy | 61.70% ± 1.22% [60.49%, 62.93%, 61.68%] |
| SpeechCommands-v2 | GRU | clean/accuracy | 94.14% ± 0.11% [94.12%, 94.05%, 94.26%] |
| SpeechCommands-v2 | GRU | noise_5db/accuracy | 37.57% ± 6.63% [30.59%, 43.78%, 38.34%] |
| SpeechCommands-v2 | GRU | time_dropout/accuracy | 60.71% ± 1.35% [59.29%, 60.85%, 61.99%] |

### Comparative results

Rankings use observed means across three seeds. Displayed ties use the table precision. The estimates describe this study’s seed variability.

- **WikiText-2** · bpb. L256 trails (1.7928 vs. 1.7862, MambaSSM), L512 trails (1.7757 vs. 1.7695, MambaSSM), L1024 trails (1.7669 vs. 1.7612, MambaSSM).
- **MQAR-256** · accuracy. L256 trails (99.99% vs. 100.00%, CausalTransformer), L512 leads (99.99% vs. 97.81%, CausalTransformer).
- **ETTm1-H96** · mse. clean trails (0.4224 vs. 0.3340, PatchTST), sensor stress trails (0.5416 vs. 0.4229, PatchTST).
- **RepeatPrevious** · return. clean leads (0.987 vs. 0.981, CausalTransformer).
- **RepeatFirst** · return. clean trails (0.958 vs. 0.989, GRU).
- **Hopper-v5** · return. clean trails (653.5 vs. 2,327.3, GRU), velocity dropout trails (563.8 vs. 2,204.8, GRU).
- **Walker2d-v5** · return. clean trails (603.3 vs. 1,019.8, GRU), velocity dropout trails (577.9 vs. 813.7, GRU).
- **CIFAR-10** · accuracy. clean trails (91.29% vs. 94.86%, ResNet), gaussian trails (18.39% vs. 24.31%, ViT), cutout trails (76.44% vs. 83.14%, ResNet), motion trails (46.57% vs. 47.03%, ViT), box trails (28.16% vs. 32.58%, ViT).
- **CIFAR-100** · accuracy. clean trails (68.48% vs. 74.71%, ResNet), gaussian trails (5.48% vs. 5.57%, ViT), cutout trails (48.18% vs. 54.47%, ResNet), motion leads (24.26% vs. 23.35%, ViT), box leads (16.44% vs. 16.10%, ViT).
- **SpeechCommands-v2** · accuracy. clean leads (95.16% vs. 94.76%, CausalTransformer), noise 5db leads (56.94% vs. 56.12%, CausalTransformer), time dropout leads (63.87% vs. 61.70%, CausalTransformer).

### Pilot Observation: S5 Permutation Group

Validation uses final-position accuracy at length 32. Uniform guessing scores 1/120 (0.83%).

| Family | LR 3e−4 | LR 1e−3 | LR 3e−3 |
|---|---:|---:|---:|
| AxiomNet | 1.03% | 1.12% | 0.98% |
| MambaSSM | 1.10% | 1.03% | 0.85% |
| CausalTransformer | 0.98% | 1.00% | 1.07% |
| GRU | 1.05% | 1.03% | 0.98% |

All four families stayed near 1%. Grazzi et al. characterize a state-tracking boundary for linear recurrences with nonnegative transition eigenvalues, and show what products of generalized Householder transitions can express when negative eigenvalues are allowed. AxiomNet’s frozen-gate delta transition has a nonnegative spectrum, while its full network has input-dependent gates and nonlinear layers. These training results are empirical pilot measurements. [Grazzi et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5a0ce3abb720b740419e193c87afd080-Abstract-Conference.html)

### Parameter counts and host latency

Batch-one FP32 PyTorch on one WSL host CPU thread. Each task uses its native input shape.

| Task | Family | Trainable parameters | p50 / p95 (µs) | Samples |
|---|---|---:|---:|---:|
| WikiText-2 | AxiomNet | 1,484,728 | 83,995.9 / 94,257.7 | 30 |
| WikiText-2 | MambaSSM | 1,522,504 | 67,914.5 / 77,632.2 | 30 |
| WikiText-2 | CausalTransformer | 1,466,296 | 26,483.1 / 37,822.3 | 30 |
| WikiText-2 | GRU | 1,574,032 | 85,918.1 / 91,835.3 | 30 |
| MQAR-256 | AxiomNet | 303,284 | 50,112.2 / 57,670.9 | 30 |
| MQAR-256 | MambaSSM | 300,808 | 36,836.8 / 40,740.3 | 30 |
| MQAR-256 | CausalTransformer | 299,188 | 13,085.4 / 17,546.9 | 30 |
| MQAR-256 | GRU | 294,412 | 38,032.4 / 44,712.7 | 30 |
| ETTm1-H96 | AxiomNet | 199,253 | 28,400.9 / 34,989.9 | 30 |
| ETTm1-H96 | MambaSSM | 213,813 | 20,695.7 / 25,503.4 | 30 |
| ETTm1-H96 | CausalTransformer | 195,925 | 9,917.8 / 11,453.8 | 30 |
| ETTm1-H96 | GRU | 209,013 | 17,523.9 / 25,327.8 | 30 |
| ETTm1-H96 | DLinear | 18,624 | 40.4 / 131.2 | 30 |
| ETTm1-H96 | PatchTST | 547,296 | 11,851.6 / 15,533.9 | 30 |
| RepeatPrevious | AxiomNet | 64,941 | 395.4 / 991.7 | 30 |
| RepeatPrevious | MambaSSM | 67,733 | 433.4 / 850.2 | 30 |
| RepeatPrevious | CausalTransformer | 63,565 | 282.9 / 665.7 | 30 |
| RepeatPrevious | GRU | 66,305 | 248.3 / 551.7 | 30 |
| RepeatFirst | AxiomNet | 64,941 | 391.8 / 523.1 | 30 |
| RepeatFirst | MambaSSM | 67,733 | 434.6 / 952.5 | 30 |
| RepeatFirst | CausalTransformer | 63,565 | 276.3 / 299.3 | 30 |
| RepeatFirst | GRU | 66,305 | 237.1 / 1,120.5 | 30 |
| Hopper-v5 | AxiomNet | 74,739 | 407.4 / 711.8 | 30 |
| Hopper-v5 | MambaSSM | 79,099 | 459.5 / 933.7 | 30 |
| Hopper-v5 | CausalTransformer | 73,267 | 300.2 / 555.4 | 30 |
| Hopper-v5 | GRU | 77,119 | 253.4 / 413.3 | 30 |
| Walker2d-v5 | AxiomNet | 75,285 | 418.1 / 883.9 | 30 |
| Walker2d-v5 | MambaSSM | 79,573 | 437.9 / 749.1 | 30 |
| Walker2d-v5 | CausalTransformer | 73,813 | 317.7 / 2,063.1 | 30 |
| Walker2d-v5 | GRU | 77,629 | 243.3 / 300.2 | 30 |
| CIFAR-10 | AxiomNet | 1,577,162 | 38,182.4 / 44,264.3 | 30 |
| CIFAR-10 | ViT | 1,522,234 | 20,716.3 / 24,366.8 | 30 |
| CIFAR-10 | ResNet | 1,629,799 | 11,235.9 / 16,487.8 | 30 |
| CIFAR-100 | AxiomNet | 1,591,652 | 37,683.4 / 45,015.5 | 30 |
| CIFAR-100 | ViT | 1,535,284 | 20,637.4 / 26,312.9 | 30 |
| CIFAR-100 | ResNet | 1,581,460 | 8,968.5 / 10,637.5 | 30 |
| SpeechCommands-v2 | AxiomNet | 449,067 | 29,133.0 / 34,983.4 | 30 |
| SpeechCommands-v2 | MambaSSM | 465,647 | 22,197.9 / 25,313.1 | 30 |
| SpeechCommands-v2 | CausalTransformer | 444,011 | 13,567.0 / 22,735.1 | 30 |
| SpeechCommands-v2 | GRU | 455,171 | 21,424.9 / 24,392.5 | 30 |
