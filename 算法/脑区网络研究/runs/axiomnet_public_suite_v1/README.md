# AxiomNet public benchmark suite

This suite evaluates the unmodified AxiomNet update on the local NVIDIA RTX Spark N1X 80 GB GPU in WSL2 Ubuntu 26.04. The implementation imports `AxiomBackbone` and `AxiomBlock` from [AxiomNet v1](../axiomnet_v1/models.py). The original Triton delta and Mamba scan files remain in that directory. The audit records their SHA-256 digests.

The explicit matrix expands to **17 benchmarks, 20 task and horizon configurations, 270 final cells, 168 validation LR trials and seven seed-0 sanity checks**. The final matrix uses seeds 0, 1 and 2. A complete cell contains its test metrics and a resumable run directory in the ignored cache. The reported SD is the sample SD across the three training seeds.

**Deployment status.** These are offline PyTorch research benchmarks. The RK3588 C++20 target-compiled runtime and real-board validation remain pending. Open acceptance items include the control period and deadline, a worst-case execution bound, p99 tail jitter, peak memory, thermal and power behavior, and independent safe-stop. The WSL host CPU timings characterize batch-one PyTorch execution on this machine.

## Fairness and evaluation

- The four sequence families use equal depth, pre-RMSNorm, residual mixers, a second pre-normalized SwiGLU residual sublayer and the same task-head design. Mamba-1 uses expansion 2, convolution width 4 and 16 SSM states per channel. The RoPE Transformer uses causal SDPA. GRU uses a residual recurrent layer and SwiGLU. AxiomNet uses its original four-tap convolution, gated delta update and SwiGLU. Width selection checks ±10% against the target and a maximum pairwise ratio of 1.10 on complete trainable parameter counts. DLinear and PatchTST are independently sized forecasting anchors. [Mamba](https://arxiv.org/abs/2312.00752) · [RoFormer](https://arxiv.org/abs/2104.09864)
- The FP32 audit disables CUDA TF32 and compares full sequence, cached chunk, token stepping and isolated segments after asynchronous lane resets. It also compares fused Mamba gradients with its differentiable recurrence. CPU timings use a fixed single thread and task-native shapes, including one observation per RL request and an entire image for vision. For each family the fused CUDA path and host implementation are separately identifiable from the workload.
- Each supervised sequence or forecasting family selects its own learning rate on validation data with seed 0. Sequence and speech trials use 3e−4, 1e−3 and 3e−3. Forecasting trials use 1e−4, 5e−4 and 1e−3. All three final seeds use the selected LR. The MQAR Transformer, POPGym GRU and Transformer, and three MuJoCo GRU checkpoints can carry forward from a passed seed-0 sanity check with the same schedule and learning rate. The gate episodes and synthetic samples use validation streams. CIFAR-10 ViT uses a fixed 5,000-image holdout from training for its gate, then final models train from scratch on all 50,000 images. CIFAR augments each image with a seed derived from its index, epoch and training seed. Spawned data workers preserve augmentation draws on resume.
- The scheduler holds all final 3-seed training until preflight, every independent LR sweep and all sanity gates pass. Gate criteria are 90% MQAR validation recall, 0.85 RepeatPrevious return for both GRU and Transformer, MuJoCo GRU returns above 1,500/1,000/1,000 for HalfCheetah/Hopper/Walker2d, and 87% CIFAR-10 ViT validation top-1. A gate failure leaves its metrics visible and holds the final matrix. The CIFAR pilot threshold is the low end of the requested target range.

## Dataset and task protocols

| Domain | Task | Training and scoring |
|---|---|---|
| Language | WikiText-2-raw-v1 | Official splits as raw UTF-8 bytes with no vocabulary remapping. Train at 256 bytes with sampled windows. Test BPB at 256, 512 and 1,024 using non-overlapping contexts and all predictable bytes of the official test stream. A context boundary drops previous-context information but each target byte is counted once. |
| Reasoning | MQAR-256 | 32 pairs, `power_a=0.01`, unique keys and values per sequence, random nonquery fillers. Targets are scored at the corresponding query position over the historical 64-value output alphabet. The suite keeps the previous 128-token alphabet for the fair re-test and uses fresh draws for training. Upstream example configs also use larger alphabets and different training sets. Test at 256 and 512 with 32 pairs at both lengths, so the OOD condition changes length while holding memory load fixed. Train 5,000 updates with a fixed 2,000-update budget for each LR trial. |
| Reasoning | S5 | Uniform tokens from 120 permutations in lexicographic order. Composition `(a ∘ b)[i] = a[b[i]]` applies each new symbol on the right. Train at lengths uniformly sampled from 4–32 per batch and supervise the entire prefix product. Final-position accuracy at 32, 64, 128 and 256. Chance is 1/120. |
| Reasoning | LRA ListOps | Official release endpoint returned HTTP 403 in preflight. Regenerate using Google's pinned tree, serialization and label functions with 96,000/2,000/2,000 disjoint examples, strict upstream bounds 500 < length < 2,000, max depth argument 10 and max arity 10. Standard-library median and sum produce the same integer labels for the upstream integer inputs. The recorded random seed and Python hash seed fix the new splits. Strip serialization parentheses, retain operator and closing tokens, and classify from the last real token. |
| Forecasting | ETTh1, ETTm1, Weather | Canonical chronological ETT 12/4/4-month splits or Weather 70/10/20. Validation and test windows can use previous-split context. Fit Z-score statistics on training rows only. Forecast 96 or 192 steps from 96 steps and report standardized-space MSE and MAE. For H=96, replay the same test windows with independently drawn 10% per-window channel dropout and Gaussian jitter σ=0.25 in standardized units. |
| Memory RL | RepeatPrevious, RepeatFirst, Autoencode, PositionOnlyCartPole | Upstream POPGym Easy v0 with original dynamics, observations and rewards. Gymnasium space flattening provides one-hot encodings for discrete observations. Train two-layer policies for 1,048,576 transitions. Score undiscounted return with 32 held-out, paired seeds and sampled categorical actions. |
| Locomotion | HalfCheetah-v5, Hopper-v5, Walker2d-v5 | Stock Gymnasium MuJoCo v5. HalfCheetah uses 2.0M transitions after the initial 1.5M pilot missed its gate. Hopper and Walker2d use 1.5M transitions. Score 32 episodes using Gaussian mean actions, the frozen observation normalizer and raw rewards. At each step in the POMDP replay, a 25% Bernoulli draw masks the actuated joint velocities to training means. Root velocities stay visible. |
| Vision | CIFAR-10, CIFAR-100 | Official Toronto train/test archives. Symmetric 120-epoch DeiT-style schedule, batch 128, AdamW wd 0.05, warmup 10 epochs and cosine decay, crop/flip and RandAugment N=2/M=9, batchwise Mixup α=0.8 or CutMix α=1.0, smoothing 0.1 and stochastic depth up to 0.1. ViT uses 4×4 patches and a 4× MLP. AxiomNet uses six raster-scan blocks with stochastic depth applied externally to their residual increments. ResNet uses six basic residual blocks. Test top-1, CIFAR-100 top-5, and the same metrics under Gaussian σ=0.15, square 25% cutout, horizontal 7-pixel motion blur and 5×5 box blur. |
| Speech | Speech Commands v2 | Official Google tarball, canonical validation/testing lists, all 35 word classes and no background-noise class. Mono PCM at 16 kHz, pad/truncate at one second, 25 ms Hann windows, 10 ms hop, 512-point STFT and 64 log-Mel filters with 101 frames. Final runs use 25 epochs and cosine LR. Report official test accuracy, 5 dB waveform noise accuracy, and accuracy when masking 25 contiguous log-Mel frames. |

Protocols use the [WikiText-2 publication and split metadata](https://huggingface.co/datasets/Salesforce/wikitext/blob/c8a1c90b2b6554c017d92ca208fc0c03460685be/dataset_infos.json), [Zoology MQAR](https://arxiv.org/abs/2312.04927), [upstream MQAR generator](https://github.com/HazyResearch/zoology/blob/main/zoology/data/multiquery_ar.py), [LRA ListOps](https://github.com/google-research/long-range-arena/tree/cd31e5c6b8e5bceabd28de2d2afb23f7ae5d36d8), [CIFAR publisher](https://www.cs.toronto.edu/~kriz/cifar.html), [DeiT training recipe](https://proceedings.mlr.press/v139/touvron21a.html) and [Speech Commands](https://arxiv.org/abs/1804.03209).

The four matched forecast models share an affine RevIN adapter. The DLinear and PatchTST cells import the pinned Time-Series-Library implementations. DLinear uses the shared-channel decomposition with a 25-step moving average. PatchTST uses 16/8 patches, 3 encoder layers, width 128, 16 heads and its upstream normalization. Both anchors use the same window splits and validation selection as the matched families. Their 96-step lookback and local settings should be compared directly with results using that same setup. Published PatchTST tables also include substantially longer lookbacks, which affect the published scores. [Time-Series-Library](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e) · [DLinear](https://arxiv.org/abs/2205.13504) · [PatchTST](https://openreview.net/forum?id=Jbdc0vTOcol) · [RevIN](https://openreview.net/forum?id=cGDAkQo1C0p)

All PPO cells normalize advantage per minibatch, clip both policy and value losses, anneal the LR and bootstrap MuJoCo time limits with the terminal observation. PPO updates replay each episode fragment with its real preceding observations and apply loss only on sampled transitions. At collection time, the policy refreshes active caches using the current parameters. MuJoCo uses Adam at 3e−4, γ=0.99, λ=0.95, 10 update epochs, orthogonal input/actor/critic projections with actor gain 0.01 and value gain 1.0, and clipped observation and reward normalization. POPGym uses 5e−4, λ=0.99, 6 update epochs and entropy coefficient 0.001. [CleanRL PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) · [POPGym](https://github.com/proroklab/popgym)

### Interpretation

WikiText BPB and longer-context differences measure behavior under the byte encoding and blocking protocol above. MQAR measures associative recall on a finite alphabet, while ListOps combines parse structure and arithmetic under a different supervision signal. The archived MQAR re-test changes both optimization and baseline architecture, so the difference aggregates these effects. The S5 setting probes the empirical behavior associated with the negative-eigenvalue result for generalized Householder state transitions. With the gate values held fixed, AxiomNet's sigmoid β and learned retention give the delta transition nonnegative eigenvalues. Its surprise-dependent gates and nonlinear interlayer computation affect the full system, so measured S5 accuracy alone does not prove or refute that theorem. [Grazzi et al., ICLR 2025](https://discovery.ucl.ac.uk/id/eprint/10211968/) · [Merrill et al., ICML 2024](https://proceedings.mlr.press/v235/merrill24a.html)

Forecasting compares supervised error at matched windows and contrasts clean versus held-out sensory corruption. The RL comparison uses raw episode returns and identical simulation APIs. Vision and audio corruptions have explicitly defined severity and are introduced at evaluation. Training-time CutMix remains part of the required vision recipe and overlaps conceptually with the held-out cutout stress. Historical RepeatPrevious and CIFAR-10 results reflect different optimization and evaluation settings. A numerical before/after gap therefore describes the change between recipes, without attributing it to any individual intervention. Scientific rankings and robustness conclusions require completed repeated runs.

## Reproduction on the local N1X

Run from the root of this worktree inside WSL. The exact archive digests, row counts and source revisions are in `data_provenance.json`. Runtime packages used for the run are recorded in the cost audit. The suite uses the existing venv at `.cache/public_bench_venv/bin/python`.

```bash
suite=算法/脑区网络研究/runs/axiomnet_public_suite_v1
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 MPLBACKEND=Agg MUJOCO_GL=disable
export TRITON_CACHE_DIR="$PWD/.cache/axiomnet_public_suite_v1/triton"
export CUDA_CACHE_PATH="$PWD/.cache/axiomnet_public_suite_v1/cuda"
export MPLCONFIGDIR="$PWD/.cache/axiomnet_public_suite_v1/mpl"
py=.cache/public_bench_venv/bin/python
"$py" "$suite/data.py" --prepare
"$py" "$suite/anchors.py"
"$py" "$suite/verify.py"
"$py" "$suite/train.py" --prepare-audio
"$py" "$suite/train.py" --prepare-listops
"$py" "$suite/run.py" --stage all --workers 2
"$py" "$suite/report.py"
```

Resubmitting the same command skips each completed `summary.json` and resumes remaining training at the last available epoch or PPO checkpoint. Runs, audio features, raw datasets, reference source downloads, checkpoints and worker logs are under `.cache/axiomnet_public_suite_v1/`. Use `--stage pilot` for the sweeps and sanity checks or `--stage full` to re-evaluate the saved gate evidence and continue the final matrix. The scorecard is a snapshot of measured coverage and available three-seed results. The seed-level measurements and test denominators are in `benchmark_summary.json`. The fallbacks in data provenance apply to byte-identical mirrors or the authorized ListOps regeneration.

<!-- results: generated by report.py -->

## Measured results

**0 / 270 final cells complete.**
3 / 168 LR trials complete.

### Seed-0 sanity gates

| Task | Family | Gate | Measured | Status |
|---|---|---:|---:|---|
| MQAR-256 | CausalTransformer | ≥ 90.00% | 100.00% | passed |
| RepeatPrevious | GRU | ≥ 0.85 | 0.939 | passed |
| RepeatPrevious | CausalTransformer | ≥ 0.85 | 0.98 | passed |
| HalfCheetah-v5 | GRU | > 1.5e+03 | 1.58e+03 | passed |
| Hopper-v5 | GRU | > 1e+03 | 3.23e+03 | passed |
| Walker2d-v5 | GRU | > 1e+03 | 1.09e+03 | passed |
| CIFAR-10 | ViT | ≥ 87.00% | pending | pending |

### Earlier sanity attempts

- **HalfCheetah-v5 GRU s0** scored 1,486.94 after 1,500,000 transitions. The latest attempt appears in the gate table.

### Before vs. after baseline tuning

| Task | Baseline | Archived mean | Fair test mean ± sample SD [s0, s1, s2] |
|---|---|---:|---:|
| MQAR-256 | CausalTransformer | 3.44% | pending |
| RepeatPrevious | GRU | 0.083 | pending |
| RepeatPrevious | CausalTransformer | -0.378 | pending |
| CIFAR-10 | ViT | 82.43% | pending |

### Language modeling

| Task | Family | Condition / metric | Mean ± sample SD [s0, s1, s2] |
|---|---|---|---|
| WikiText-2 | AxiomNet | — | pending |
| WikiText-2 | MambaSSM | — | pending |
| WikiText-2 | CausalTransformer | — | pending |
| WikiText-2 | GRU | — | pending |

### Reasoning and state tracking

| Task | Family | Condition / metric | Mean ± sample SD [s0, s1, s2] |
|---|---|---|---|
| MQAR-256 | AxiomNet | — | pending |
| MQAR-256 | MambaSSM | — | pending |
| MQAR-256 | CausalTransformer | — | pending |
| MQAR-256 | GRU | — | pending |
| S5 | AxiomNet | — | pending |
| S5 | MambaSSM | — | pending |
| S5 | CausalTransformer | — | pending |
| S5 | GRU | — | pending |
| ListOps | AxiomNet | — | pending |
| ListOps | MambaSSM | — | pending |
| ListOps | CausalTransformer | — | pending |
| ListOps | GRU | — | pending |

### Physical forecasting

| Task | Family | Condition / metric | Mean ± sample SD [s0, s1, s2] |
|---|---|---|---|
| ETTh1-H96 | AxiomNet | — | pending |
| ETTh1-H96 | MambaSSM | — | pending |
| ETTh1-H96 | CausalTransformer | — | pending |
| ETTh1-H96 | GRU | — | pending |
| ETTh1-H96 | DLinear | — | pending |
| ETTh1-H96 | PatchTST | — | pending |
| ETTh1-H192 | AxiomNet | — | pending |
| ETTh1-H192 | MambaSSM | — | pending |
| ETTh1-H192 | CausalTransformer | — | pending |
| ETTh1-H192 | GRU | — | pending |
| ETTh1-H192 | DLinear | — | pending |
| ETTh1-H192 | PatchTST | — | pending |
| ETTm1-H96 | AxiomNet | — | pending |
| ETTm1-H96 | MambaSSM | — | pending |
| ETTm1-H96 | CausalTransformer | — | pending |
| ETTm1-H96 | GRU | — | pending |
| ETTm1-H96 | DLinear | — | pending |
| ETTm1-H96 | PatchTST | — | pending |
| ETTm1-H192 | AxiomNet | — | pending |
| ETTm1-H192 | MambaSSM | — | pending |
| ETTm1-H192 | CausalTransformer | — | pending |
| ETTm1-H192 | GRU | — | pending |
| ETTm1-H192 | DLinear | — | pending |
| ETTm1-H192 | PatchTST | — | pending |
| Weather-H96 | AxiomNet | — | pending |
| Weather-H96 | MambaSSM | — | pending |
| Weather-H96 | CausalTransformer | — | pending |
| Weather-H96 | GRU | — | pending |
| Weather-H96 | DLinear | — | pending |
| Weather-H96 | PatchTST | — | pending |
| Weather-H192 | AxiomNet | — | pending |
| Weather-H192 | MambaSSM | — | pending |
| Weather-H192 | CausalTransformer | — | pending |
| Weather-H192 | GRU | — | pending |
| Weather-H192 | DLinear | — | pending |
| Weather-H192 | PatchTST | — | pending |

### Memory RL and locomotion

| Task | Family | Condition / metric | Mean ± sample SD [s0, s1, s2] |
|---|---|---|---|
| RepeatPrevious | AxiomNet | — | pending |
| RepeatPrevious | MambaSSM | — | pending |
| RepeatPrevious | CausalTransformer | — | pending |
| RepeatPrevious | GRU | — | pending |
| RepeatFirst | AxiomNet | — | pending |
| RepeatFirst | MambaSSM | — | pending |
| RepeatFirst | CausalTransformer | — | pending |
| RepeatFirst | GRU | — | pending |
| Autoencode | AxiomNet | — | pending |
| Autoencode | MambaSSM | — | pending |
| Autoencode | CausalTransformer | — | pending |
| Autoencode | GRU | — | pending |
| PositionOnlyCartPole | AxiomNet | — | pending |
| PositionOnlyCartPole | MambaSSM | — | pending |
| PositionOnlyCartPole | CausalTransformer | — | pending |
| PositionOnlyCartPole | GRU | — | pending |
| HalfCheetah-v5 | AxiomNet | — | pending |
| HalfCheetah-v5 | MambaSSM | — | pending |
| HalfCheetah-v5 | CausalTransformer | — | pending |
| HalfCheetah-v5 | GRU | — | pending |
| Hopper-v5 | AxiomNet | — | pending |
| Hopper-v5 | MambaSSM | — | pending |
| Hopper-v5 | CausalTransformer | — | pending |
| Hopper-v5 | GRU | — | pending |
| Walker2d-v5 | AxiomNet | — | pending |
| Walker2d-v5 | MambaSSM | — | pending |
| Walker2d-v5 | CausalTransformer | — | pending |
| Walker2d-v5 | GRU | — | pending |

### Vision and speech

| Task | Family | Condition / metric | Mean ± sample SD [s0, s1, s2] |
|---|---|---|---|
| CIFAR-10 | AxiomNet | — | pending |
| CIFAR-10 | ViT | — | pending |
| CIFAR-10 | ResNet | — | pending |
| CIFAR-100 | AxiomNet | — | pending |
| CIFAR-100 | ViT | — | pending |
| CIFAR-100 | ResNet | — | pending |
| SpeechCommands-v2 | AxiomNet | — | pending |
| SpeechCommands-v2 | MambaSSM | — | pending |
| SpeechCommands-v2 | CausalTransformer | — | pending |
| SpeechCommands-v2 | GRU | — | pending |
