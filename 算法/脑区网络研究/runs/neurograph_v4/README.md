# NeuroGraph v4

Offline benchmark **complete**. Selected cells **30/30**. N1X gates **15/15**.

## Isolated hypotheses

Gate status **complete**. The arms use the full archived training budgets and N1X.
Preserved isolation rows carry the recorded N1X device name and WSL2 environment. The earlier harness predates GPU UUID logging.
H1 requires improvement on both MQAR probes and the LunarLander probe, with at most a 2-point loss on A4 at the v3 width. H2 requires a completed score on all three tasks, an A4 gain of at least 5 points with H1, and at most a 2-point MQAR loss when the matched H1 control has a score.

- `H1_a4_s0` · 26.07% → 24.39%
- `H1_mqar_nofb_s0` · 39.69% → 98.33%
- `H1_mqar_selforg_s1` · 27.19% → 32.10%
- `H1_lunar_selforg_s0` · -20.36 → 102.39
- `min_1p5/A4/cross=False` · 26.07% → 99.90%
- `min_1p5/LunarLander-v3/cross=False` · -20.36 → -50.73
- `min_1p5/A4/cross=True` · 24.39% → 97.73%
- `min_1p5/LunarLander-v3/cross=True` · 102.39 → 25.64
- `min_1p5/MQAR-256/cross=True` · Numerical failure → 75.84%
  - The control failed at optimizer step 1,751. The matched effect is unavailable.
- `min_1p25/A4/cross=True` · 24.39% → 97.73%
- `min_1p25/LunarLander-v3/cross=True` · 102.39 → -6.56
- `min_1p25/MQAR-256/cross=True` · Numerical failure → 4.20%
  - The control failed at optimizer step 1,751. The matched effect is unavailable.
- `fallback_1p1/A4/cross=True` · 24.39% → 97.73%
- `fallback_1p1/LunarLander-v3/cross=True` · 102.39 → 25.64
- `fallback_1p1/MQAR-256/cross=True` · Numerical failure → 75.84%
  - The control failed at optimizer step 1,751. The matched effect is unavailable.
- `min_1p5/MQAR-256/cross=False` · 98.29% → 50.09%

H1 met its routing adoption rule in all four comparisons.

The table gives the joint H1+H2 effects against the matched legacy Seed 0 controls. The ranking prefers improvement on all three tasks, then the largest minimum normalized gain. The normalization treats 100 LunarLander return points as one accuracy fraction.

| Allocation | A4 gain | MQAR gain | LunarLander gain | Eligible |
| --- | ---: | ---: | ---: | --- |
| `min_1p5` | +71.66 pp | -22.46 pp | +46.01 | True |
| `min_1p25` | +71.66 pp | -94.09 pp | +13.80 | True |
| `fallback_1p1` | +71.66 pp | -22.46 pp | +46.01 | True |

Locked cross-stream modulation **True**. Allocation rule **`min_1p5`**.

| Task | v3 control | Minimum 1.5× | Minimum 1.25× | Conditional 1.1× |
| --- | ---: | ---: | ---: | ---: |
| Parity | 56/56 (167,780) | 48/96 (165,732) | 48/96 (165,732) | 48/96 (165,732) |
| A4 | 56/56 (168,910) | 48/96 (166,702) | 48/96 (166,702) | 48/96 (166,702) |
| MQAR-256 | 72/80 (298,370) | 64/128 (303,650) | 72/96 (319,106) | 64/128 (303,650) |
| SpeechCommands-v2 | 96/96 (492,549) | 88/136 (491,653) | 88/136 (491,653) | 88/136 (491,653) |
| LunarLander-v3 | 40/48 (62,165) | 32/88 (59,485) | 40/56 (66,005) | 32/88 (59,485) |
| ETTm1-H96 | 56/80 (201,919) | 56/88 (209,983) | 56/88 (209,983) | 56/88 (209,983) |

Entries show width/inner and allocated parameters. The search maximizes feasible width, then chooses the closest inner-to-width ratio to 2.0 for H2. The conditional rule relaxes the minimum to 1.1 only to recover a feasible width of at least 64.

H1 holds width, inner width, seed, learning rate and recipe fixed. It changes the basal and modulatory
compartment assignment for forward cross-stream edges and uses the corresponding salience pullback.
H2 varies the width and FFN allocation together. These probes measure the joint allocation change.
Selection uses Seed 0 test scores on A4, MQAR and LunarLander and an additional MQAR routing probe
at Seed 1. The aggregate includes seeds used in architecture selection.

## Verification

Basal interference was **0.0** on CPU and **0.0** on CUDA with an admitted cross-stream bridge.
`NGV4FP32` verified 72 arrays byte for byte at 64-byte alignment.

## Held-out primary metrics

| Task | v4 SelfOrg s0 | v4 Static s0 | v4 NoFeedback s0 | v4 SelfOrg 3 seeds | v3 SelfOrg 3 seeds | AxiomV3-Unified 3 seeds | v1 s0 SelfOrg | v2 s0 SelfOrg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parity · L256 | 100.00% | 99.98% | 100.00% | 100.00% ± 0.00 pp | 100.00% ± 0.00 pp | 100.00% ± 0.00 pp | 100.00% | 100.00% |
| A4 · L128 | 98.68% | 33.69% | 97.78% | 77.06% ± 37.05 pp | 71.62% ± 43.49 pp | 35.45% ± 18.18 pp | 99.95% | 46.51% |
| MQAR-256 · L256 | 80.11% | 30.68% | 33.07% | 77.36% ± 21.37 pp | 81.42% ± 30.64 pp | 99.18% ± 0.66 pp | 10.41% | 4.35% |
| SpeechCommands-v2 · clean | 93.68% | 92.75% | 93.18% | 93.30% ± 0.35 pp | 93.08% ± 0.36 pp | 94.76% ± 0.15 pp | 92.29% | 93.45% |
| LunarLander-v3 · nominal | 25.64 | 70.50 | 1.32 | 8.16 ± 98.28 | 13.41 ± 49.11 | 208.30 ± 26.63 | 106.13 | 60.31 |
| ETTm1-H96 · clean | 0.4012 | 0.3948 | 0.4011 | 0.4069 ± 0.0311 | 0.4096 ± 0.0387 | 0.3944 ± 0.0103 | 0.3794 | 0.3819 |

Intervals are mean ± sample SD across three seeds. Completed v4 cells were recorded on one local
WSL2 RTX Spark N1X. The archived v3 scores include seeds from two hardware platforms.
Seed 0 ablations share the selected SelfOrg LR, data, initialization and training budget.
Static fixes the initial graph. NoFeedback
allows same-tick developmental edges only. The topology grid has one slot for each of the 18 SelfOrg cells.
Evaluation uses the checkpoint specified by each task recipe.

Parity LR 0.003 reproduced a CUDA scatter/gather index assertion. LR 0.001 reached the validation accuracy ceiling of 100%. The original lower-LR tie-break fixes the selection. The failed trial and retry remain linked in the selection evidence.

Parity Seed 1 resumed on the same N1X using BF16 CUDA eager replay with power-of-two loss scaling on nonfinite gradients. The run recovered 50 backward passes and retained the original architecture, learning rate and update budget. The timing includes the recovery.

## N1X elapsed time

Local GPU UUID `GPU-d6fbed3d-b3de-5c73-8b40-c2e946b28b1b`. The audit found 0 overlaps in 53 recorded windows.

| Task | Arm | Seed | Seconds |
| --- | --- | ---: | ---: |
| Parity | NeuroGraphV4-SelfOrg | 0 | 149.2 |
| Parity | NeuroGraphV4-Static | 0 | 55.5 |
| Parity | NeuroGraphV4-NoFeedback | 0 | 84.3 |
| Parity | NeuroGraphV4-SelfOrg | 1 | 259.0 |
| Parity | NeuroGraphV4-SelfOrg | 2 | 161.5 |
| A4 | NeuroGraphV4-SelfOrg | 0 | 109.7 |
| A4 | NeuroGraphV4-Static | 0 | 43.3 |
| A4 | NeuroGraphV4-NoFeedback | 0 | 58.3 |
| A4 | NeuroGraphV4-SelfOrg | 1 | 106.0 |
| A4 | NeuroGraphV4-SelfOrg | 2 | 89.3 |
| MQAR-256 | NeuroGraphV4-SelfOrg | 0 | 2075.3 |
| MQAR-256 | NeuroGraphV4-Static | 0 | 608.9 |
| MQAR-256 | NeuroGraphV4-NoFeedback | 0 | 835.1 |
| MQAR-256 | NeuroGraphV4-SelfOrg | 1 | 2410.3 |
| MQAR-256 | NeuroGraphV4-SelfOrg | 2 | 2683.1 |
| SpeechCommands-v2 | NeuroGraphV4-SelfOrg | 0 | 3199.3 |
| SpeechCommands-v2 | NeuroGraphV4-Static | 0 | 1853.3 |
| SpeechCommands-v2 | NeuroGraphV4-NoFeedback | 0 | 1967.9 |
| SpeechCommands-v2 | NeuroGraphV4-SelfOrg | 1 | 4189.4 |
| SpeechCommands-v2 | NeuroGraphV4-SelfOrg | 2 | 3633.1 |
| LunarLander-v3 | NeuroGraphV4-SelfOrg | 0 | 368.9 |
| LunarLander-v3 | NeuroGraphV4-Static | 0 | 189.9 |
| LunarLander-v3 | NeuroGraphV4-NoFeedback | 0 | 203.0 |
| LunarLander-v3 | NeuroGraphV4-SelfOrg | 1 | 276.1 |
| LunarLander-v3 | NeuroGraphV4-SelfOrg | 2 | 299.3 |
| ETTm1-H96 | NeuroGraphV4-SelfOrg | 0 | 330.9 |
| ETTm1-H96 | NeuroGraphV4-Static | 0 | 63.0 |
| ETTm1-H96 | NeuroGraphV4-NoFeedback | 0 | 118.0 |
| ETTm1-H96 | NeuroGraphV4-SelfOrg | 1 | 470.3 |
| ETTm1-H96 | NeuroGraphV4-SelfOrg | 2 | 278.9 |

Scheduler records and 20-second GPU samples are indexed in the benchmark summary.

## Reproduction and RK3588 scope

The WSL2 entry point is `bash local.sh isolated_gate`. After the gate completes,
run `bash local.sh verify_ng`, `bash local.sh run_ng seed0`, `bash local.sh run_ng confirm`
and `bash local.sh report_ng --require-complete`. Use `python orchestrate.py` on the Windows host
to run the sequence serially in the local WSL2 distribution.

The offline Python harness exercises PyTorch, Triton and CUDA. The `NGV4FP32`
core export has an 8-byte magic, a little-endian uint32 JSON manifest length, and a
64-byte-aligned payload with little-endian FP32 weights. Every array starts on a 64-byte
boundary and its manifest offset is relative to the payload. The manifest records fixed
slot and SCC schedules, delay and compartment masks, column kinds, widths and tensor shapes.
Task encoders and heads are outside the core export.

Under AGENTS.md, RK3588 C++20 inference, numerical and interface parity, latency
and tail-latency budgets, thermals, power, fault recovery and vehicle real-time acceptance
all remain unverified. Verification timings characterize the WSL2 N1X host.

[Isolated gate](v4_isolated_gate.json) · [Verification](verification.json) · 
[Benchmark summary](benchmark_summary.json) · [Scorecard](neurograph_v4_results.png)
