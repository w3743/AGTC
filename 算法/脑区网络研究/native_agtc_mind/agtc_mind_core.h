#pragma once

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ != 0)
#error "AGTC-MIND native runtime forbids -ffast-math / -ffinite-math-only (IEEE-754 safety requirement)."
#endif

#include <array>
#include <cstddef>
#include <cstdint>

namespace agtc::mind {

inline constexpr int kObsDim = 12;
inline constexpr int kActDim = 2;
inline constexpr int kWidth = 64;
inline constexpr int kHeads = 4;
inline constexpr int kHeadDim = 16;
inline constexpr int kHRot = 1;
inline constexpr int kHMem = kHeads - kHRot;
inline constexpr int kInner = 128;
inline constexpr int kLayers = 2;
inline constexpr int kJepaHid = 64;

struct LayerWeights {
  std::array<float, kWidth> norm_w{};
  std::array<float, 3 * kWidth * kWidth> qkv_w{};
  std::array<float, 3 * kWidth * 4> conv_w{};
  std::array<float, 3 * kWidth> conv_b{};
  std::array<float, 2 * kHeads * kWidth> gates_w{};
  std::array<float, 2 * kHeads> gates_b{};
  std::array<float, kHeads> alpha_log{};
  std::array<float, kHeads> gamma_logit{};
  std::array<float, kHeads> eta_bias{};
  std::array<float, kHeads> eta_scale{};
  std::array<float, kHeads> mu_logit{};
  std::array<float, kHRot * 32 * kWidth> frame_proj_w{};
  std::array<float, kHRot * 32> frame_proj_b{};
  std::array<float, kHeadDim> read_norm_w{};
  std::array<float, kWidth * kWidth> out_gate_w{};
  std::array<float, kWidth> out_gate_b{};
  std::array<float, kWidth * kWidth> output_w{};
  std::array<float, kWidth> ff_norm_w{};
  std::array<float, 2 * kInner * kWidth> ff_w13{};
  std::array<float, kWidth * kInner> ff_w2{};
};

struct AgentWeights {
  std::array<float, kWidth * kObsDim> enc_w{};
  std::array<float, kWidth> enc_b{};
  std::array<LayerWeights, kLayers> layers{};
  std::array<float, kWidth> final_norm_w{};
  std::array<float, kActDim * kWidth> policy_w{};
  std::array<float, kActDim> policy_b{};
  std::array<float, kJepaHid * (kWidth + kActDim)> jepa_fc1_w{};
  std::array<float, kJepaHid> jepa_fc1_b{};
  std::array<float, kWidth * kJepaHid> jepa_fc2_w{};
  std::array<float, kWidth> jepa_fc2_b{};
};

struct LayerState {
  alignas(64) std::array<float, kHeads * kHeadDim * kHeadDim> M{};
  alignas(64) std::array<float, kHeads * kHeadDim * kHeadDim> S{};
  alignas(64) std::array<float, 3 * 3 * kWidth> conv_tail{};
};

struct MindWorkspace {
  std::array<LayerState, kLayers> layer_states{};
  alignas(64) std::array<float, kActDim * kWidth> W_adapt{};
  alignas(64) std::array<float, kActDim * kWidth> elig{};
  alignas(64) std::array<float, kWidth> z_hat_next{};

  // Scratch buffers (zero dynamic allocation inside step)
  alignas(64) std::array<float, kWidth> x{};
  alignas(64) std::array<float, kWidth> h{};
  alignas(64) std::array<float, 3 * kWidth> qkv_t{};
  alignas(64) std::array<float, 3 * kWidth> conv_out{};
  alignas(64) std::array<float, 2 * kHeads> gates_raw{};
  alignas(64) std::array<float, kHRot * 32> frame_raw{};
  alignas(64) std::array<float, kWidth> y_all{};
  alignas(64) std::array<float, kWidth> gate_all{};
  alignas(64) std::array<float, kWidth> out_delta{};
  alignas(64) std::array<float, 2 * kInner> ff_up{};
  alignas(64) std::array<float, kInner> ff_mid{};
  alignas(64) std::array<float, kWidth + kActDim> jepa_in{};
  alignas(64) std::array<float, kJepaHid> jepa_h{};

  bool has_prev_pred = false;
};

struct StepResult {
  std::array<float, kActDim> u_cand{};
  std::array<float, kActDim> u_exec{};
  float surprise = 0.0f;
  bool cbf_intervened = false;
  bool safety_fallback = false;
};

void reset_workspace(MindWorkspace& ws) noexcept;

void cbf_shield_filter(const float* obs, const float* u_cand, float* u_exec, bool& intervened) noexcept;

StepResult step_online(const AgentWeights& w, MindWorkspace& ws, const float* obs) noexcept;

}  // namespace agtc::mind
