# NeuroGraph v3 · Milestone 1

Offline benchmark status **complete**. N1X verification passed **14/14** gates.

## Primary held-out scores

The Seed 0 ablations share initialization, data, configured training budget and the selected SelfOrg learning rate. SelfOrg can develop basal and one-tick apical edges. Static fixes the seed topology. NoFeedback allows basal plasticity.

| Task and regime | SelfOrg s0 | Static s0 | NoFeedback s0 | SelfOrg mean ± SD | AxiomV3-Unified mean ± SD | AxiomV3-CleanGate s0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parity L256 (accuracy) | 100.00% | 100.00% | 100.00% | 100.00% ± 0.00 pp | 100.00% ± 0.00 pp | 48.61% |
| A4 L128 (accuracy) | 21.46% | 23.54% | 46.61% | 71.62% ± 43.49 pp | 35.45% ± 18.18 pp | 7.76% |
| MQAR-256 L256 (accuracy) | 98.28% | 97.26% | 48.48% | 81.42% ± 30.64 pp | 99.18% ± 0.66 pp | 61.37% |
| SpeechCommands-v2 clean (accuracy) | 92.79% | 92.73% | 93.53% | 93.08% ± 0.36 pp | 94.76% ± 0.15 pp | 94.39% |
| LunarLander-v3 nominal (return) | -20.36 | 38.73 | 64.68 | 13.41 ± 49.11 | 208.30 ± 26.63 | 65.28 |
| ETTm1-H96 clean (mse) | 0.3766 | 0.3747 | 0.3772 | 0.4096 ± 0.0387 | 0.3944 ± 0.0103 | 0.4030 |

Each uncertainty is the sample standard deviation across three training seeds. The AxiomNet scores come from its archived suite. The JSON includes all held-out regimes, validation LR trials, and earlier NeuroGraph Seed 0 results. Mixed-host SelfOrg means describe those observed seeds together. They cannot disentangle training seed from host effects.

The archived writer could not serialize nonfinite lifecycle numbers. The output revision records each nonfinite value and its location in `plasticity.json`. Scores retain the strict finite-value check. Each cell retains its actual source hashes and available resume-checkpoint digest.

- Parity · NeuroGraphV3-SelfOrg · s0 · LR 0.003 · 3 nonfinite lifecycle diagnostics

## Matched allocations

The search maximizes width in multiples of eight with `inner >= width`, subject to a 1.10× pairwise parameter cap against the task target and both Axiom v3 comparators. The LunarLander macro-residual probe used width 32 and inner 96, as specified for that isolated check.

| Task | Width | Inner | Allocated parameters | Capacity | Seed slots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parity | 56 | 56 | 167,780 | 6 | 3 |
| A4 | 56 | 56 | 168,910 | 6 | 3 |
| MQAR-256 | 72 | 80 | 298,370 | 6 | 4 |
| SpeechCommands-v2 | 96 | 96 | 492,549 | 6 | 4 |
| LunarLander-v3 | 40 | 48 | 62,165 | 4 | 3 |
| ETTm1-H96 | 56 | 80 | 201,919 | 6 | 3 |

SpeechCommands v3 allocates 492,549 parameters, +10.13% versus the archived v2 SelfOrg allocation of 447,237. Its Axiom v3 pairwise comparisons satisfy the cap above.

## Macro-residual decision

Both isolated arms ran on N1X with the same Stage A initialization, Seed 0 and a 1.0 OUT gain. Enabling the residual changed LunarLander nominal mean return from 109.12 to 94.97 and MQAR L256 accuracy from 97.03% to 87.05%. The decision was **`macro_residual=False`**. Adoption required a LunarLander improvement and at least 95% MQAR L256 accuracy.

## Stage A diagnostic context

- At width 72 and FFN width 80, the isolated dual-stream change raised MQAR Static L256 from 4.91% to 97.03%. Standard dual-stream SelfOrg reached 98.36% L256 and 98.34% L512, with four apical sprouts. The isolated 0.15 apical initialization reduced L256 accuracy by 48.23 percentage points.
- The matched A4 dual-stream arms at LR 0.003 gave 99.95% L128 for SelfOrg and 32.28% for Static.
- LunarLander dual-stream SelfOrg with three initial columns returned 109.12 in the nominal regime. Matched Static returned 40.89.

## Hardware and timing

The results carry per-cell GPU name, operating system, Python, PyTorch, CUDA, cuDNN and Triton versions, plus source and relevant data hashes. N1X and 5070 Ti elapsed times are in separate JSON groups. The Seed 0 schedule uses one N1X cell at a time. The v1 archive records overlapping GPU work in three pairs, so those durations cannot support a serial timing comparison. Hardware identity alone does not establish matching GPU clocks, thermals or system load across archived runs.

The remote preflight reported the following task dependencies or data failures.

- `LunarLander-v3` · ModuleNotFoundError: No module named 'Box2D'

### N1X offline training-step latency

The verification probe uses batch 8, length 256 and BF16 autocast. The timed step includes forward, cross entropy, backward, fused AdamW and device synchronization. The SCC fixture executes its cyclic columns tick by tick within the sequence.

| Architecture | Eager p50, ms | CUDA Graph replay p50, ms |
| --- | ---: | ---: |
| AxiomV3-Unified | 22.38 | 12.27 |
| NeuroGraph v3 DAG | 27.61 | 15.52 |
| NeuroGraph v3 with feedback SCC | 864.68 | 99.08 |

### Historical N1X Seed 0 wall time

The archive durations retain their original scheduling and operating conditions. The AxiomNet v3 suite supported concurrent workers. Treat the values as recorded run durations.

| Task | NeuroGraph v3 SelfOrg | NeuroGraph v2 SelfOrg | NeuroGraph v1 SelfOrg | AxiomV3-Unified | AxiomV3-CleanGate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parity | 115.4 s | 106.7 s | 109.7 s | 13.7 s | 38.5 s |
| A4 | 136.7 s | 62.0 s | 53.5 s | 12.0 s | 10.2 s |
| MQAR-256 | 2768.0 s | 1597.5 s | 1292.3 s | 787.3 s | 493.6 s |
| SpeechCommands-v2 | 3534.7 s | 1689.0 s | 1174.3 s | 1464.5 s | 1250.1 s |
| LunarLander-v3 | 419.8 s | 263.1 s | 291.9 s | 152.9 s | 177.4 s |
| ETTm1-H96 | 445.5 s | 209.2 s | 205.7 s | 79.8 s | 63.2 s |

### N1X cell wall time

| Task | Arm | Seed | Seconds |
| --- | --- | ---: | ---: |
| Parity | NeuroGraphV3-SelfOrg | 0 | 115.4 |
| Parity | NeuroGraphV3-Static | 0 | 61.1 |
| Parity | NeuroGraphV3-NoFeedback | 0 | 74.2 |
| A4 | NeuroGraphV3-SelfOrg | 0 | 136.7 |
| A4 | NeuroGraphV3-Static | 0 | 56.2 |
| A4 | NeuroGraphV3-NoFeedback | 0 | 73.6 |
| MQAR-256 | NeuroGraphV3-SelfOrg | 0 | 2768.0 |
| MQAR-256 | NeuroGraphV3-Static | 0 | 720.7 |
| MQAR-256 | NeuroGraphV3-NoFeedback | 0 | 921.1 |
| SpeechCommands-v2 | NeuroGraphV3-SelfOrg | 0 | 3534.7 |
| SpeechCommands-v2 | NeuroGraphV3-Static | 0 | 1982.4 |
| SpeechCommands-v2 | NeuroGraphV3-NoFeedback | 0 | 1700.6 |
| LunarLander-v3 | NeuroGraphV3-SelfOrg | 0 | 419.8 |
| LunarLander-v3 | NeuroGraphV3-Static | 0 | 197.9 |
| LunarLander-v3 | NeuroGraphV3-NoFeedback | 0 | 257.6 |
| LunarLander-v3 | NeuroGraphV3-SelfOrg | 1 | 400.5 |
| LunarLander-v3 | NeuroGraphV3-SelfOrg | 2 | 396.5 |
| ETTm1-H96 | NeuroGraphV3-SelfOrg | 0 | 445.5 |
| ETTm1-H96 | NeuroGraphV3-Static | 0 | 158.0 |
| ETTm1-H96 | NeuroGraphV3-NoFeedback | 0 | 160.2 |

### RTX 5070 Ti cell wall time

| Task | Arm | Seed | Seconds |
| --- | --- | ---: | ---: |
| Parity | NeuroGraphV3-SelfOrg | 1 | 117.9 |
| Parity | NeuroGraphV3-SelfOrg | 2 | 44.0 |
| A4 | NeuroGraphV3-SelfOrg | 1 | 86.1 |
| A4 | NeuroGraphV3-SelfOrg | 2 | 84.5 |
| MQAR-256 | NeuroGraphV3-SelfOrg | 1 | 1647.2 |
| MQAR-256 | NeuroGraphV3-SelfOrg | 2 | 1135.2 |
| SpeechCommands-v2 | NeuroGraphV3-SelfOrg | 1 | 1862.1 |
| SpeechCommands-v2 | NeuroGraphV3-SelfOrg | 2 | 1825.6 |
| ETTm1-H96 | NeuroGraphV3-SelfOrg | 1 | 288.3 |
| ETTm1-H96 | NeuroGraphV3-SelfOrg | 2 | 348.3 |

## Reproduction and RK3588 scope

Run `bash benchmark_local.sh verify_ng`, `bash benchmark_local.sh run_ng seed0`, and `bash benchmark_local.sh report_ng` from this directory under WSL2. The Windows runner uses `run_ng.py confirm --allow-remote-gpu` with the verified sources and the Seed 0 LR selections. Use `protocol_ng.py --preflight` to check task inputs on the assigned device. The local runner can fill remaining confirmation seeds after Seed 0 finishes.

The benchmark executes Python and GPU kernels offline. The graph uses fixed slot and edge capacities, widths divisible by eight, independent basal and apical normalization, four-tap causal convolutions, and one scheduled evaluation per active column per tick. At initialization, Delta and GRU columns only receive input or a basal route from their own stream. The apical scale starts at 0.5. The developmental schedule stops growth at 65% of planned updates and freezes topology at 82%. `total_steps=None` keeps plasticity open.

The binary export starts with `NGV3FP32`, a little-endian uint32 manifest length, a UTF-8 JSON manifest and a 32-byte-aligned payload. The manifest describes row-major FP32 tensors, topology masks, admissions and static schedule indices, with array offsets relative to the payload. It uses column kinds 1 for Delta and 2 for GRU. Task encoders and heads are outside the core export.

RK3588 deployment, NEON implementation, target-device parity, performance budget, vehicle-loop timing, fault recovery and real-time worst-case bounds remain pending under AGENTS.md. Verification timings characterize this workstation only.

[Benchmark summary](benchmark_summary.json) · [Scorecard and topology](neurograph_v3_results.png) · [Stage A and macro-residual results](diagnostic_probe.json) · [Verification gates](verification.json)
