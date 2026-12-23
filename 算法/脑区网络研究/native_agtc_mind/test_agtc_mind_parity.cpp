#include "agtc_mind_core.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <new>
#include <vector>

namespace {

thread_local bool g_forbid_alloc = false;
thread_local std::size_t g_alloc_count = 0;

}  // namespace

void* operator new(std::size_t sz) {
  if (g_forbid_alloc) {
    ++g_alloc_count;
  }
  void* p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace agtc::mind;

template <std::size_t N>
static bool read_arr(std::ifstream& f, std::array<float, N>& dst) {
  return static_cast<bool>(f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(N * sizeof(float))));
}

int main(int argc, char** argv) {
  const char* bundle_path = (argc > 1) ? argv[1] : "../runs/agtc_mind/parity_bundle.bin";
  std::ifstream f(bundle_path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "ERROR: cannot open bundle %s\n", bundle_path);
    return 1;
  }

  char magic[4] = {};
  uint32_t hdr[9] = {};
  f.read(magic, 4);
  f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (std::string(magic, 4) != "AGTC" || hdr[0] != 1) {
    std::fprintf(stderr, "ERROR: bad bundle header\n");
    return 1;
  }
  if (hdr[1] != kObsDim || hdr[2] != kActDim || hdr[3] != kWidth || hdr[4] != kHeads ||
      hdr[5] != kInner || hdr[6] != kLayers || hdr[7] != kJepaHid) {
    std::fprintf(stderr, "ERROR: dimension mismatch\n");
    return 1;
  }
  const uint32_t T = hdr[8];

  auto weights = std::make_unique<AgentWeights>();
  if (!read_arr(f, weights->enc_w) || !read_arr(f, weights->enc_b)) return 2;
  for (int l = 0; l < kLayers; ++l) {
    auto& lw = weights->layers[l];
    if (!read_arr(f, lw.norm_w) || !read_arr(f, lw.qkv_w) || !read_arr(f, lw.conv_w) ||
        !read_arr(f, lw.conv_b) || !read_arr(f, lw.gates_w) || !read_arr(f, lw.gates_b) ||
        !read_arr(f, lw.alpha_log) || !read_arr(f, lw.gamma_logit) || !read_arr(f, lw.eta_bias) ||
        !read_arr(f, lw.eta_scale) || !read_arr(f, lw.mu_logit) || !read_arr(f, lw.frame_proj_w) ||
        !read_arr(f, lw.frame_proj_b) || !read_arr(f, lw.read_norm_w) || !read_arr(f, lw.out_gate_w) ||
        !read_arr(f, lw.out_gate_b) || !read_arr(f, lw.output_w) || !read_arr(f, lw.ff_norm_w) ||
        !read_arr(f, lw.ff_w13) || !read_arr(f, lw.ff_w2)) {
      return 3;
    }
  }
  if (!read_arr(f, weights->final_norm_w) || !read_arr(f, weights->policy_w) || !read_arr(f, weights->policy_b) ||
      !read_arr(f, weights->jepa_fc1_w) || !read_arr(f, weights->jepa_fc1_b) ||
      !read_arr(f, weights->jepa_fc2_w) || !read_arr(f, weights->jepa_fc2_b)) {
    return 4;
  }

  std::vector<float> obs_trace(T * kObsDim);
  std::vector<float> ref_ucand(T * kActDim), ref_uexec(T * kActDim);
  std::vector<float> ref_cbf(T), ref_surp(T);
  f.read(reinterpret_cast<char*>(obs_trace.data()), static_cast<std::streamsize>(obs_trace.size() * sizeof(float)));
  f.read(reinterpret_cast<char*>(ref_ucand.data()), static_cast<std::streamsize>(ref_ucand.size() * sizeof(float)));
  f.read(reinterpret_cast<char*>(ref_uexec.data()), static_cast<std::streamsize>(ref_uexec.size() * sizeof(float)));
  f.read(reinterpret_cast<char*>(ref_cbf.data()), static_cast<std::streamsize>(ref_cbf.size() * sizeof(float)));
  f.read(reinterpret_cast<char*>(ref_surp.data()), static_cast<std::streamsize>(ref_surp.size() * sizeof(float)));

  std::vector<float> ref_M(kLayers * kHeads * kHeadDim * kHeadDim);
  std::vector<float> ref_S(kLayers * kHeads * kHeadDim * kHeadDim);
  for (int l = 0; l < kLayers; ++l) {
    const std::size_t sz = kHeads * kHeadDim * kHeadDim;
    f.read(reinterpret_cast<char*>(ref_M.data() + l * sz), static_cast<std::streamsize>(sz * sizeof(float)));
    f.read(reinterpret_cast<char*>(ref_S.data() + l * sz), static_cast<std::streamsize>(sz * sizeof(float)));
  }
  std::array<float, kActDim * kWidth> ref_Wadapt{};
  read_arr(f, ref_Wadapt);

  auto ws = std::make_unique<MindWorkspace>();
  reset_workspace(*ws);

  float step0_err = 0.0f;
  float max_ucand_err = 0.0f, max_uexec_err = 0.0f, max_surp_err = 0.0f;
  int cbf_mismatch = 0;
  for (uint32_t t = 0; t < T; ++t) {
    const StepResult out = step_online(*weights, *ws, obs_trace.data() + t * kObsDim);
    for (int a = 0; a < kActDim; ++a) {
      const float ec = std::fabs(out.u_cand[a] - ref_ucand[t * kActDim + a]);
      const float ee = std::fabs(out.u_exec[a] - ref_uexec[t * kActDim + a]);
      max_ucand_err = std::max(max_ucand_err, ec);
      max_uexec_err = std::max(max_uexec_err, ee);
      if (t == 0) {
        step0_err = std::max({step0_err, ec, ee});
      }
    }
    const float es = std::fabs(out.surprise - ref_surp[t]);
    max_surp_err = std::max(max_surp_err, es);
    if (t == 0) {
      step0_err = std::max(step0_err, es);
    }
    const bool ref_hit = ref_cbf[t] > 0.5f;
    if (out.cbf_intervened != ref_hit) ++cbf_mismatch;
  }

  float max_M_err = 0.0f, max_S_err = 0.0f, max_Wadapt_err = 0.0f;
  for (int l = 0; l < kLayers; ++l) {
    const std::size_t sz = kHeads * kHeadDim * kHeadDim;
    for (std::size_t i = 0; i < sz; ++i) {
      max_M_err = std::max(max_M_err, std::fabs(ws->layer_states[l].M[i] - ref_M[l * sz + i]));
      max_S_err = std::max(max_S_err, std::fabs(ws->layer_states[l].S[i] - ref_S[l * sz + i]));
    }
  }
  for (std::size_t i = 0; i < kActDim * kWidth; ++i) {
    max_Wadapt_err = std::max(max_Wadapt_err, std::fabs(ws->W_adapt[i] - ref_Wadapt[i]));
  }

  // Test NaN safety fallback
  float bad_obs[kObsDim] = {};
  bad_obs[0] = std::nanf("");
  const StepResult safe_out = step_online(*weights, *ws, bad_obs);
  const bool nan_safe_ok = safe_out.safety_fallback && safe_out.u_exec[0] == 0.0f && safe_out.u_exec[1] == 0.0f;

  // 100,000-tick zero-heap-allocation latency microbenchmark
  reset_workspace(*ws);
  for (int i = 0; i < 1000; ++i) {
    (void)step_online(*weights, *ws, obs_trace.data() + (i % T) * kObsDim);
  }
  constexpr int kBenchTicks = 100000;
  std::vector<double> lat_us(kBenchTicks);
  g_alloc_count = 0;
  g_forbid_alloc = true;
  volatile float sink = 0.0f;
  for (int i = 0; i < kBenchTicks; ++i) {
    const float* ob = obs_trace.data() + (i % T) * kObsDim;
    const auto t0 = std::chrono::steady_clock::now();
    const StepResult r = step_online(*weights, *ws, ob);
    const auto t1 = std::chrono::steady_clock::now();
    sink = sink + r.u_exec[0];
    lat_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
  }
  g_forbid_alloc = false;
  (void)sink;

  std::sort(lat_us.begin(), lat_us.end());
  const double p50 = lat_us[kBenchTicks / 2];
  const double p95 = lat_us[static_cast<std::size_t>(kBenchTicks * 0.95)];
  const double p99 = lat_us[static_cast<std::size_t>(kBenchTicks * 0.99)];
  const double pmax = lat_us.back();

  std::printf("AGTC-MIND C++20/NEON Verification Report\n");
  std::printf("  Static Workspace Bytes : %zu B (Weights Bytes: %zu B)\n", sizeof(MindWorkspace), sizeof(AgentWeights));
  std::printf("  Steps Verified         : %u\n", T);
  std::printf("  Step-0 Max Error       : %.3e\n", step0_err);
  std::printf("  Max u_cand Error       : %.3e\n", max_ucand_err);
  std::printf("  Max u_exec Error       : %.3e\n", max_uexec_err);
  std::printf("  Max Surprise Error     : %.3e\n", max_surp_err);
  std::printf("  Max M_final Error      : %.3e\n", max_M_err);
  std::printf("  Max S_final Error      : %.3e\n", max_S_err);
  std::printf("  Max W_adapt Error      : %.3e\n", max_Wadapt_err);
  std::printf("  CBF Flag Mismatches    : %d\n", cbf_mismatch);
  std::printf("  NaN Safe-Stop Check    : %s\n", nan_safe_ok ? "PASS" : "FAIL");
  std::printf("  Timed Heap Allocations : %zu (across %d ticks)\n", g_alloc_count, kBenchTicks);
  std::printf("  Host ARM64 Latency us  : p50=%.2f | p95=%.2f | p99=%.2f | max=%.2f (RK3588: TBD)\n",
              p50, p95, p99, pmax);

  const float worst_err = std::max({max_ucand_err, max_uexec_err, max_surp_err, max_M_err, max_S_err, max_Wadapt_err});
  const bool dual_gate_ok =
      (step0_err < 1e-6f) && (max_surp_err < 1e-5f) && (max_S_err < 1e-5f) &&
      (max_Wadapt_err < 1e-5f) && (worst_err < 5e-5f) &&
      (cbf_mismatch == 0) && nan_safe_ok && (g_alloc_count == 0);
  if (!dual_gate_ok) {
    std::fprintf(stderr, "FAILED verification: step0_err=%.3e worst_err=%.3e\n", step0_err, worst_err);
    return 5;
  }
  std::printf("PARITY & ZERO-ALLOCATION GATES: PASSED\n");
  return 0;
}
