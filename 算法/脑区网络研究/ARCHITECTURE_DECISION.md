# Architecture decision for `brain/main`

**`brain/main` currently maintains two clearly scoped tracks at `arch/omnitopo-v1.0`:**
1. **Onboard C++20 Candidate (`FreeTopo v1.1 + MemoryCurve v2`, `freetopo_v1/`)**: Single-header, zero-dependency C++20 runtime (`220,680` bytes static, zero heap allocations, `3.9–4.1 µs` desktop ARM64 p50) combining PredCode, full-15D Entmax-1.5, floored softsign MGU, joint context routing, robust Diag-RLS, optional Delta-Slot, and opt-in MemoryCurve v2 verified spacing apoptosis (`ApoptosisPolicy::None` stays bit-exact with v1.0). [Runtime scorecard](freetopo_v1/README.md) · [MemoryCurve v2 report](runs/memory_curve_apoptosis_v2/README.md)
2. **Public-Benchmark Research Flagship (`OmniTopo v1`, `runs/omnitopo_v1/`)**: Unified hybrid backbone (selective SSM + 4-tap causal conv + 64-token relative-bias causal attention + SwiGLU FFN) + zero-distortion `BypassGuard` (`0.0000` clean RMSE) + zero-jump self-expanding residual adapters (`+16–18%` params/regime) + 343-param sensorimotor forward-model NNLS superposition (`Base + sum(alpha_b * Delta_b)`). Offline PyTorch research; C++20 port pending. [OmniTopo v1 report](runs/omnitopo_v1/README.md) · [Evolution chart](runs/omnitopo_v1/model_evolution_comparison.png)

Historical exploration branches and superseded runs were pruned from the `brain/main` working tree to keep the workspace lean; all prior states remain preserved verbatim in Git history (`brain/archive-milestones`, `arch/freetopo-v1.0`, `arch/freetopo-v1.1`, and merge commit `5a2b287a`).

| Exploration | Merged tip | Merge commit |
| --- | --- | --- |
| `brain/exp-adversarial-stress` | `50ef34ce` | `b0470ddc20be1d76e7fa2e4f20cd17e7a0f6f71a` |
| `brain/exp-diff-routing` | `3feacbd5` | `41e9efc61b1e2118247005786e7723175d1dc9b4` |
| `brain/exp-preddelta-fair` | `1fd63260` | `6adf637de6cb8573a6575b4b323a5c4649bc4022` |
| `brain/exp-memory-curve-apoptosis` | `3340b2e3` | `964bccee` |
| `brain/exp-omnitopo-hybrid-expand` | `31054465` | `5a2b287a` |

## Integrated acceptance evidence

| Gate | Local N1X result |
| --- | --- |
| C++20 and numerical gates | GCC 15.2 compiled under `-O3 -march=native -ffp-contract=off -Wall -Wextra -Werror`. All 30 main parity cases passed, with maximum FP32 error `9.54e-7`. Exact support, Entmax gradcheck, DevGrow, recruitment, bounded state, damaged files, delayed-ticket handling, and Delta retention and overwrite passed. The hot-path probe recorded zero allocations across 421,440 calls. |
| Nominal and strict OOD, seeds 0–2 | Nominal 100.00% recall and 0.01902 RMSE. OOD 88.84% and 0.04355, against Adv at 88.45% and 0.05111. Both three-seed targets pass. Seed 1 reaches 86.25% recall and seed 2 reaches 0.04826 RMSE. |
| Adversarial F3, seeds 0–2 | Early-return recall is 93.20% in Suite I and 86.64% in Suite II. Both three-seed targets pass with 20% physical and 50% query-label sampling. Suite II seed 0 reaches 81.27%. Each run recruits 16 → 20 → 24 → 28 → 32, with 90/90 frozen portfolios preserved. All 15 fast columns are reached and the smallest measured native support ≤2 share is 99.20%. |
| Sparse-label sensitivity | At 20% query-label sampling, the same delay and corruption yield 82.15% and 77.24% early-return recall. Both recall gates miss at this rate. Adv also misses, at 83.36% and 79.67%. |
| RouteAB return transfer | On the original three RouteAB streams and three independent streams, v1.0 early-return RMSE was 0.17924 and 0.15209, compared with 0.09963 and 0.09051 for v7. Five of six runs exhausted or misallocated the available groups before obtaining the intended one-to-one context mapping. |
| Native timing | Pinned, shuffled ARM64 sweeps measured 3.9 µs `step()` p50 at all five capacities and 4.0–4.1 µs `step_and_learn()` p50, within the 4.3 µs desktop budget. WSL maxima reached 2.50 ms and 14.97 ms respectively. |
| Causal evidence | Directional fast/slow double dissociation passed in 3/3 nominal and 3/3 glare seeds. The 4,096-draw Holm audit found projection alignment in 3/3 seeds and modality alignment in 1/3. |
| MemoryCurve v2 apoptosis | Opt-in via `configure_apoptosis`; `None` stays bit-exact over 1,185,037 ticks. Nine-regime F2/F3 first acquisition `82.13% / 76.02%`, early final tour `80.61% / 71.52%`, rare expert survived `6/6` (`100.0% / 93.94%`), obsolete false boosts `46 -> 0`, Strict OOD `88.84% / 0.04355` and Adv I/II F3 `93.20% / 86.64%` held with 0 deaths. `130/130` exact `0.0` death-tick jumps, `12/12` stale-generation tickets rejected, `0` allocs in `6,117,836` calls, `220,680` bytes static footprint, ARM64 p50/p99 overhead `<= +0.10 / +0.20 µs` (WSL p95 jitter `+1.60 µs` open). |
| OmniTopo v1 (public benchmarks + 10× scaling) | 1× (~58K): RepeatPrevious `0.976`, CartPole `0.872 / 0.778` (guarded), Lunar `166.61`, **4-regime tour `98.80` (NNLS) / `102.66` (argmax) #1 overall** (vs Transformer `81.28`, Mamba `59.30`, GRU `-5.83`), **unseen gravity+crosswind zero-shot superposition `122.64` #1 overall** (`+22.83` vs hard argmax `99.81`). 10× (~563K): Lunar nominal **`223.75` (`+57.14`)**, beating 10× Transformer (`198.08`) and 10× Mamba (`191.96`); tour `103.43 / 115.26`. Adapter birth jump exact `0.0`, frozen blocks `512/512` bitwise preserved, `BypassGuard` `0.0000` clean RMSE on nominal and random probes. Offline PyTorch; C++20 port & RK3588 validation pending. |

See the [full scorecard and methods](freetopo_v1/README.md), [quality and comparator evidence](freetopo_v1/evidence/quality_summary.json), [parity](freetopo_v1/evidence/parity.json), [timing](freetopo_v1/evidence/timing_summary.json), and [causal audit](freetopo_v1/evidence/causal_audit.json).

## Disposition of the four exploration questions

1. **Adversarial identifiability and feedback.** Joint routing passed the three-seed Adv lifetime targets and the bank isolation checks. The cue-only and residual-only interventions in Suite II lowered F3 recall to about 54%. The residual-only Suite I result is about chance. Label-rate sensitivity, per-seed failures, and transfer across acquisition schedules remain open. [Adv experiment](runs/edge_adversarial_v1/README.md)
2. **Timescales from a symmetric prior.** The Adv symmetry work passed nominal and glare dissociation in 3/3 seeds among reliably active columns and 2/3 at each global timescale extreme. The v1.0 lane interventions use the fitted slow-column prior. Prior-free emergence across all columns remains open. [Symmetry results](runs/edge_adversarial_v1/symmetry_summary.json)
3. **Fair supervision and exact-anchor OOD.** PredDelta v3 completed the matched- and zero-auxiliary experiments and retained all three frozen groups in both protocols. FreeTopo v1.0 integrates the isolated explicit Delta slot and verifies exact retention and overwrite. Learned event and key discovery in the integrated v1.0 runtime has no validation result. [PredDelta v3 experiment](runs/arch_select_v3/README.md)
4. **Differentiable routing and selective recurrence.** The integrated Entmax and bounded MGU pass exact support, gradient, FP32, state, OOD aggregate, and median timing gates. The v7 and v8 experiments each missed promotion gates. Integrated RouteAB return transfer remains below both. [RouteAB v7](runs/diff_routing_v7/README.md) · [RouteAB v8](runs/diff_routing_v8/README.md)

## Remaining RK3588 acceptance gates

The results were measured offline on local WSL2 desktop ARM64 and RTX Spark N1X. RK3588 hardware and vehicle acceptance are pending. The runtime is C++20 with standard library dependencies. PyTorch, CUDA, training, export, and evaluation orchestration stay on the development host.

- Record the exact target hardware, operating system, CPU placement, compiler and flags, linked dependencies, and weight and executable hashes. Define sensor, event, feedback timing, and recovery contracts for deployment.
- Establish actual control period and deadlines, end-to-end and tail latency, jitter and throughput limits, memory budget, power and thermal limits. Establish a defensible worst-case bound for each real-time path.
- Run numerical and fault-response regression on the target. Compare a recorded board baseline and the candidate under nominal, peak, sustained, sensor-fault, sparse and delayed feedback, overload, and recovery workloads. Preserve raw samples, frequencies, temperatures, power, contention, and measurement overhead.
- Validate independent safe-stop behavior, failure isolation, and restart under the deployed vehicle configuration before accepting the runtime for vehicle use. [Repository requirements](../../AGENTS.md) · [Porting checklist](freetopo_v1/README.md#rk3588-acceptance)
