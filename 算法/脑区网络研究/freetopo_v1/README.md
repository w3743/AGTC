# AGTC FreeTopo v1.0

FreeTopo combines the EdgeSelfGen-Scale PredCode front end, the EdgeSelfGen-Adv context router and robust learner, the RouteAB floored MGU with full Entmax-1.5 routing, and an optional explicit associative slot. The onboard delivery is a single C++20 header. The trainer, exporter, reference, fixture generator, and reporting tools run offline.

![Strict OOD tracking, adversarial return recall, and pinned ARM64 latency](freetopo_v1_results.png)

## Three-seed N1X scorecard

The three seed fits each ran 640 AdamW steps with batch size 24 and 3,072 nominal episodes. They used the paired RouteAB dataset and batch-order hashes, nominal regime 0 with 10% dropout, and zero impulse, freeze, glare, mud, or other OOD curriculum. Before each evaluation, the runtime received 4,100 nominal calibration ticks. Evaluation used 16,384 feedback-free ticks per fault and seed, with 35% dropout and 5% signed magnitude-7 impulses in the strict cohorts. The freeze cohort includes 120-tick frozen windows. OOD columns average glare, mud, and freeze across seeds. Scale runs the original algorithm with the same local N1X pretraining checkpoint as Adv. The Mamba comparator is the matched 59-state Blind-Gated MambaSSM from Adv.

| Runtime | Nominal recall / RMSE | Strict OOD recall / RMSE | Suite I F3 recall / RMSE | Suite II F3 recall / RMSE |
| --- | ---: | ---: | ---: | ---: |
| **FreeTopo v1.0** | **100.00% / 0.01902** | **88.84% / 0.04355** | **93.20% / 0.02319** | **86.64% / 0.03926** |
| EdgeSelfGen-Scale | 100.00% / 0.02170 | 88.53% / 0.05111 | — | — |
| EdgeSelfGen-Adv | 100.00% / 0.02170 | 88.45% / 0.05111 | 93.87% / 0.02490 | 86.64% / 0.03735 |
| Blind-Gated MambaSSM | 83.36% / 0.04083 | 12.41% / 0.17142 | 21.03% / 0.03891 | 24.57% / 0.07698 |
| RouteAB v7, published v5 fit with 45% floor at inference | 100.00% / 0.01861 | 88.92% / 0.04365 | — | — |
| RouteAB v7 runtime, FreeTopo fit with 45% floor during training | 100.00% / 0.01902 | 89.00% / 0.04355 | — | — |

The v7 OOD rows use the RouteAB readout and differ from the integrated Adv readout. The Adv F3 columns measure the first 20% of each feedback-free return, macro-averaged over regimes and seeds. FreeTopo improves strict OOD RMSE by 14.8% relative to Adv. It loses 0.67 percentage points of Suite I F3 recall and raises Suite II F3 tracking RMSE by 5.1% relative to Adv. With nonzero faulty camera input, in-fault recall was 100.00% in glare, 69.10% in mud, and 100.00% in freeze. The freeze estimate uses 64 queries with qualifying writes and observations. Published RouteAB v7 protocol (archived in Git history at commit `3feacbd5` / `brain/archive-milestones`).

| FreeTopo early-return cohort | F1 | F2 | F3 |
| --- | ---: | ---: | ---: |
| Suite I, identical physical law | 100.00% / 0.02238 | 98.06% / 0.02106 | 93.20% / 0.02319 |
| Suite II, alternating cue and dynamics changes | 93.42% / 0.04002 | 90.88% / 0.03781 | 86.64% / 0.03926 |

F1 gives clean per-tick physical and per-query class feedback. F2 delivers 20% of physical targets and 50% of query labels eight ticks after the source. F3 adds 10% corrupted feedback, with uniformly wrong labels and independent signed `±5σ` target outliers. Across the 18 paired lifetime runs, all reached 32 columns and all **90/90** frozen portfolios stayed byte-identical through the return tour. Five banks reached the bounded consolidation cap. The initial group reached **15/15** fast columns in every nominal, OOD and lifetime cohort. The smallest observed uncapped share with support of at most two was **99.20%**. The capped route honored that budget on every call.

| Seed | Strict OOD recall / RMSE | Suite I F3 recall | Suite II F3 recall |
| ---: | ---: | ---: | ---: |
| 0 | 89.67% / 0.03935 | 90.36% | 81.27% |
| 1 | 86.25% / 0.04306 | 94.55% | 89.39% |
| 2 | 90.61% / 0.04826 | 94.70% | 89.24% |

The aggregate thresholds of 88% OOD recall, 0.048 OOD RMSE, and 90% / 84% F3 recall pass. Seed 1 misses the individual OOD recall threshold. Seed 2 misses the individual OOD RMSE threshold. Seed 0 misses the individual Suite II F3 threshold. In Suite I, residual-only F3 recall was 21.16%, consistent with the published physical classifier's chance-level result. In Suite II, restricting the same runtime to cues or residuals lowered mean F3 recall to 54.41% or 54.39%, respectively. Adv physical identifiability audit (archived in Git history at commit `50ef34ce` / `brain/archive-milestones`).

An additional F3 replay reduced the query-label sampling rate from 50% to 20%, with the same 20% physical sampling, eight-tick delay, and 10% corruption. FreeTopo reached **82.15% / 0.01999** in Suite I and **77.24% / 0.03674** in Suite II. Adv reached **83.36% / 0.02191** and **79.67% / 0.03440**, respectively. FreeTopo retained all five banks in each run, with 19 of 30 banks freezing at the age cap. Both architectures miss both headline recall thresholds at this label rate. [20% label replay](evidence/f3_label20_summary.json)

### RouteAB return transfer

This second replay uses the original RouteAB world, clean feedback, shorter acquisition windows, and stream IDs 0–2 and 10–12. Each row runs its own context-routing and consolidation policies on the same streams. The historical binaries and checkpoints were read locally and checked against their published SHA-256 hashes.

| Runtime | Streams 0–2 early return | Streams 10–12 early return |
| --- | ---: | ---: |
| FreeTopo v1.0 | 69.54% / 0.17924 | 75.40% / 0.15209 |
| RouteAB v7 | 94.84% / 0.09963 | 93.59% / 0.09051 |
| RouteAB v8 | 94.84% / 0.07820 | 93.59% / 0.06923 |

Early-return recall and tracking both regressed on these streams. The candidate sometimes admitted multiple banks in one acquisition visit and ran out of banks before visiting all expected contexts. The measured Adv-protocol retention result therefore applies to its own stream and feedback distribution. [Paired replay and raw per-seed rows](evidence/quality_summary.json)

### Numerical and causal gates

- All **30/30** FP32 online trace cases passed `1e-5` across 3 seeds, 5 resident capacities and both APIs. The independent mirror's maximum absolute difference across 35 total cases and 32,656 ticks was **`9.54e-7`**. The dormant state checks were bit-identical on **947,024** comparisons. Stress included `±100` and `±1e6` inputs.
- Torch forward traces agreed within `9.54e-7` for predictions and `1.19e-7` for features. Entmax differentiates the sorted threshold solution with no straight-through estimator. Gradcheck and 4,096 numerical threshold comparisons passed. The DevGrow edge additions were bit-exact with nonzero initial edge gradients. Native recruitment was bit-exact at admission against the no-growth control.
- All 17 malformed cases were rejected. The Delta tests passed 4,096-tick bitwise retention, one-tick exact overwrite and FP32 reference parity. Lifecycle tests verified both coverage-triggered and capped freezes, plus duplicate, stale and frozen delivery rejection. [Verification evidence](evidence/parity.json)
- The allocator probe recorded zero calls during **61,440 `step()`** and **360,000 `step_and_learn()`** invocations, including explicit Delta events, 24 automatic recruitments and 30 freezes. It detects replacement C++ `new` and direct C allocator calls linked from the runtime test unit, with a positive control. [Allocation probe](evidence/allocation_audit.json)
- The 4,096-draw degree-conditioned source null with Holm correction found projection alignment in **3/3** seeds and modality preference alignment in **1/3**. The integrated post-calibration lane interventions showed the directional tracking/recall double dissociation in **3/3 nominal** and **3/3 glare** seeds. The fitted slow-column prior remains part of this experiment. [Integrated audit](evidence/causal_audit.json) · [Legacy rewires](evidence/legacy_topology_audit.json)

### ARM64 native timing

Each cell combines 98,304 calls across three weight seeds and two shuffled sweeps pinned to vCPU 5. Each sweep used the same inputs, an 8,192-tick warm-up per run, and 16,384 measured calls per seed, capacity, and API. The benchmark used the default Entmax/softsign mode with Delta disabled and held the active group at 0 while increasing the number of ready banks. All 120 candidate and reference cases matched the intended workload. Times are p50 / p95 / p99 / maximum wall time in µs.

| Resident columns | FreeTopo `step()` | FreeTopo `step_and_learn()` | Adv p50 `step()` / `step_and_learn()` |
| ---: | ---: | ---: | ---: |
| 16 | 3.9 / 4.0 / 8.1 / 828.5 | 4.0 / 4.2 / 10.2 / 12,783.8 | 4.2 / 4.3 |
| 20 | 3.9 / 4.6 / 9.5 / 445.1 | 4.1 / 5.0 / 9.6 / 593.8 | 4.2 / 4.3 |
| 24 | 3.9 / 4.1 / 8.1 / 2,501.6 | 4.0 / 5.1 / 9.1 / 672.4 | 4.2 / 4.3 |
| 28 | 3.9 / 4.2 / 8.6 / 643.8 | 4.1 / 4.2 / 8.3 / 417.1 | 4.2 / 4.3 |
| 32 | 3.9 / 4.8 / 8.2 / 698.2 | 4.0 / 4.2 / 10.1 / 14,969.1 | 4.2 / 4.3 |

Both APIs pass the 4.3 µs desktop p50 threshold. The selected bank uses at most three column updates, and the router examines at most five banks and 15 fast logits. Parameter sharing and fixed arrays reserve **220,248 bytes** per runtime across all capacities. The peak RSS for the process running both models and recording samples was 24,632 KiB. Latency maxima include WSL scheduling effects. A clock pair measured 100 ns p50, and the GPU reported no compute jobs before or after timing. Synchronous CPU temperature and frequency were unavailable in WSL. [Timing cells, platform, and raw sample digest](evidence/timing_summary.json)

## C++20 API

```cpp
#include "freetopo_v1_runtime.hpp"

using namespace freetopo::v1;

Runtime runtime;
std::ifstream weights("stage0_s0.ftbin", std::ios::binary);
if (!runtime.load(weights)) return 1;

Frame sensors{};
const auto prediction_before_feedback = runtime.step_and_learn(sensors);
Delivery feedback{0, true, {0.1f, -0.1f}, 3};
const auto next_prediction = runtime.step_and_learn(sensors, &feedback);
```

| API | Behavior |
| --- | --- |
| `Runtime::load(std::istream&)` | Loads exactly one checkpoint. A successful load clears streaming state and starts with 16 resident columns. A rejected file preserves the previous model and state. Load may allocate. |
| `step(frame, delta = nullptr)` | Advances the clock, PredCode, causal context, and the selected column states. Produces eight class scores followed by two tracking values. An explicit Delta write is applied if enabled and the bank is open. |
| `step_and_learn(frame, feedback = nullptr, delta = nullptr)` | Predicts before delivery. Stages the current feature, base scores, source tick, and bank in a nine-entry ring. Applies valid, undelivered feedback for age 0–8 to its original unfrozen bank. Tracks stale and frozen deliveries separately. |
| `Delivery` | Zero-based `source` tick, `physical` flag with two FP32 targets, and label in `[0, 7]` or `-1` for absent. A ticket can be consumed once. Call `step_and_learn` even during gaps in a stream whose source frames may later receive feedback. |
| `DeltaEvent` | Optional `write_key` and `read_key` in `[0, 7]`, using `-1` for no access, a 16-value payload, and a gate in `[0, 1]`. `delta_read` exposes the chosen bank's post-write value. Zero gate preserves every bit. Unit gate installs the value exactly in one tick. |
| Diagnostics | `tick`, `columns()`, `chosen`, `open_group`, `last_route`, `last_feature`, and the bank records expose decisions and verification state. `context_routing` and `lesion` support offline intervention. `recruit` can install a blank bank with a supplied equilibrium for controlled fixtures. |

The frame has 48 FP32 values. Channels 0–17 encode duplicated physical observations in groups of 6, 6, 3, and 3. Channels 18–30 and 31–43 are near-field and camera cue channels. Channels 44–46 are auxiliary inputs and channel 47 is the write-window marker. The runtime converts non-finite input channels to zero and limits their magnitude to `1e6`. PredCode blends recent prediction and valid sensor observations using amplitude and hold checks per channel. The camera is handled channel by channel. Allocate a `Runtime` on startup, give it one ordered stream, and serialize all access to that instance.

The initial bank scores all 15 fast columns in FP64. Entmax-1.5 sorts the logits and solves for the threshold on the exact support. The execution budget keeps at most the two largest nonzero weights and renormalizes them if the native support exceeds two. Zero receives no recurrence update. Two is an upper bound for the fast lanes, and the slow lane is always enabled. Each recruited bank has three candidate fast templates and one slow template. Its four states start at exact zero and it becomes eligible on the tick after admission. The incumbent's output is unchanged by admission on the admitting tick.

The input projection uses the full PredCode frame. Only the recruited fast gates see the frame centered by the recruited equilibrium relative to bank 0. The fast gate modulation is `0.45 + 0.55 * sigmoid(...)` for softsign or `0.55 + 0.45 * sigmoid(...)` for tanh. The route exposure and learned per-state rate multiply that modulation. The slow lane has an independent learned gate. All recurrence updates use the convex delta form and clamp FP32 roundoff to `[-1, 1]`. Offline DevGrow increases the number of edges from 8 to 32 per column. Newly introduced weights start at exact zero.

Context selection combines normalized write-window cue prototypes and causal cross-moments of physical forecast innovations. The runtime admits a new bank after two compatible novel completed writes and caps the resident pool at five banks. A bank can consolidate after 3,600 ticks, 600 physical deliveries, and coverage of all eight observed labels. The 8,400-tick cap permits consolidation with incomplete coverage and records `capped`. The frozen portfolio holds readout coefficients, class centers, context prototypes, and the Delta slot. Its recurrent working state continues to advance on selected routes. Hidden rule changes with identical observable cues and physics remain unidentifiable during feedback-free use.

The physical readout uses confidence-weighted diagonal recursive least squares with residuals clipped at ±0.18. The classification readout uses normalized class centers with conflict-discounted updates. Delayed learning uses the source features and original bank even if routing changed since the source tick.

## `.ftbin` v1

All values are little-endian. Floats use IEEE 754 binary32 or binary64. The payload is 191,408 bytes and the full file is 191,440 bytes.

| Header offset | Type | Field |
| ---: | --- | --- |
| 0 | 8 bytes | ASCII `FTOPv1\r\n` with actual CR and LF bytes |
| 8 | `uint32` | Version `1` |
| 12 | `uint32` | `0` Entmax-1.5, `1` linear Top-K |
| 16 | `uint32` | `0` floored softsign MGU, `1` floored tanh MGU |
| 20 | `uint32` | Delta slot enabled flag `0` or `1` |
| 24 | `uint32` | Payload size |
| 28 | `uint32` | FNV-1a of the payload, offset basis `2166136261`, prime `16777619`, modulo `2^32` |

The payload starts with the readout's row-major `10 × 56` FP32 matrix and 10 FP32 biases, then the FP64 routing temperature. It then stores 16 columns in order. Each column has a row-major `56 × 48` FP32 input projection and 56 biases, four FP64 route coefficients and one FP64 route bias, 32 recurrent edges (`uint32` source, `uint32` target, FP32 weight), 48 FP32 gate coefficients and one gate bias, and 56 FP32 recurrence rates. Files hold fitted parameters only. Streaming state and learned readouts are initialized at load.

The loader rejects a wrong size, magic, version, mode, checksum, malformed numbers, trailing data, and partial reads. It checks a minimum routing temperature of `1e-6`, finite weights with an absolute bound of `1e6`, valid edge indices, recurrent incoming L1 row sums at most `0.800001`, and recurrence rates in `[0, 1]`. FNV-1a detects accidental corruption. Deployment should authenticate weight provenance separately.

## Reproduce on local WSL2 N1X

From `freetopo_v1` in the research directory, use the local CUDA Python and cached reference inputs. The baseline and RouteAB arguments expect local files whose hashes match the archived manifests. On the benchmark host some N1X-trained baseline files are cached in a local worktree with a historical name.

```bash
PY=/opt/agtc-brain-cuda/bin/python
RESEARCH='算法/脑区网络研究'
ADV_WEIGHTS="/mnt/c/pinoeer/AGTC/$RESEARCH/.cache/edge_adversarial_v1/local_n1x/scale"
ROUTE_RUNS="/mnt/c/pinoeer/AGTC-wt-n1x/$RESEARCH/runs"

"$PY" freetopo_v1_model.py
for seed in 0 1 2; do
    "$PY" freetopo_v1_export.py "runs/stage0_s${seed}_m5.bin" \
        "runs/stage0_s${seed}_nodelta.ftbin" --disable-delta
done
"$PY" regression.py --baseline "$ADV_WEIGHTS" --route-runs "$ROUTE_RUNS" \
    --core 5 --repeats 2 --samples 16384
"$PY" freetopo_v1_verify.py runs/freetopo_v1_bench \
    runs/stage0_s{0,1,2}_nodelta.ftbin --lifecycle
"$PY" freetopo_v1_causal_audit.py
"$PY" f3_label20_diagnostic.py --baseline "$ADV_WEIGHTS"

g++ -std=c++20 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror \
    freetopo_v1_alloc_bench.cpp \
    -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=aligned_alloc,--wrap=posix_memalign \
    -o runs/freetopo_v1_alloc_bench
runs/freetopo_v1_alloc_bench runs/stage0_s{0,1,2}.ftbin
```

The training and export manifests record the seeds, source hashes, GPU, fitted artifact hashes, and dropout counts. The final newline in each of the trainer and exporter was normalized to LF after fitting. The preset used for the scorecard disables the Delta slot. The exporter can repack the same weights with `--routing topk` or `--recurrence tanh` for compatibility tests. These modes reuse the provided weights and can be trained or evaluated separately. [Training manifest](evidence/training_summary.json) · [Delta header audit](evidence/delta_header_audit.json)

## RK3588 acceptance

All measurements in this report are offline research benchmarks on local WSL2 desktop ARM64 and NVIDIA RTX Spark N1X. The C++20 runtime uses only the standard library. The Python, PyTorch, and CUDA components are offline dependencies. RK3588 validation is pending.

- Bind the 48 channels to a versioned vehicle sensor contract, including units, timing, missing-channel behavior, and timestamp alignment. Validate accepted feedback age and label provenance at the integration boundary.
- Record the RK3588 variant, operating system, target compiler, dependencies, CPU placement and policy, and build and `.ftbin` hashes. Run the native gates and repeat playback on that target.
- Set the vehicle control period, deadline, jitter and tail budgets, end-to-end latency and throughput limits, memory, power, and temperature limits. These board limits are pending. Keep the desktop timing threshold separate.
- Record paired baselines under nominal, peak, sustained, dropout, delayed feedback, thermal, overload and recovery workloads. Capture raw latency samples, RSS, CPU frequency and temperature, accelerator use, power, and measurement overhead. Establish a defensible worst-case bound for any real-time path. The largest sampled call time is a measurement.
- Validate functional and numerical agreement, clock and delayed-feedback recovery, input faults, resource contention, and the vehicle's independent safe-stop behavior before enabling vehicle use.
