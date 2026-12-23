#include "agtc_mind_core.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define AGTC_HAS_NEON 1
#else
#define AGTC_HAS_NEON 0
#endif

namespace agtc::mind {
namespace {

inline bool all_finite(const float* ptr, int n) noexcept {
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(ptr[i])) return false;
  }
  return true;
}

inline float clamp_f(float x, float lo, float hi) noexcept {
  return x < lo ? lo : (x > hi ? hi : x);
}

inline float sigmoid_f(float x) noexcept {
  return 1.0f / (1.0f + std::exp(-x));
}

inline float softplus_f(float x) noexcept {
  return x > 20.0f ? x : std::log1p(std::exp(x));
}

inline float silu_f(float x) noexcept {
  return x / (1.0f + std::exp(-x));
}

inline float dot_f32(const float* a, const float* b, int n) noexcept {
#if AGTC_HAS_NEON
  float32x4_t acc = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
  }
  float sum = vaddvq_f32(acc);
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
#else
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
#endif
}

inline void linear_f32(const float* W, const float* b, const float* x, float* y, int out_dim, int in_dim) noexcept {
  for (int r = 0; r < out_dim; ++r) {
    float v = dot_f32(W + r * in_dim, x, in_dim);
    if (b != nullptr) v += b[r];
    y[r] = v;
  }
}

inline void rms_norm_f32(const float* x, const float* w, float* y, int n, float eps = 1e-6f) noexcept {
  const float mean_sq = dot_f32(x, x, n) / static_cast<float>(n);
  const float inv = 1.0f / std::sqrt(mean_sq + eps);
  for (int i = 0; i < n; ++i) {
    y[i] = x[i] * inv * w[i];
  }
}

inline void safe_l2_inplace(float* v, int n, float eps = 1e-6f) noexcept {
  const float sq = dot_f32(v, v, n);
  const float inv = 1.0f / std::sqrt(sq > eps * eps ? sq : eps * eps);
  for (int i = 0; i < n; ++i) v[i] *= inv;
}

inline void quat_pair_to_mat4(const float* l, const float* r, float Q[4][4]) noexcept {
  const float lw = l[0], lx = l[1], ly = l[2], lz = l[3];
  const float rw = r[0], rx = r[1], ry = r[2], rz = r[3];
  const float L[4][4] = {
      {lw, -lx, -ly, -lz},
      {lx, lw, -lz, ly},
      {ly, lz, lw, -lx},
      {lz, -ly, lx, lw},
  };
  const float R[4][4] = {
      {rw, rx, ry, rz},
      {-rx, rw, -rz, ry},
      {-ry, rz, rw, -rx},
      {-rz, -ry, rx, rw},
  };
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      Q[i][j] = L[i][0] * R[0][j] + L[i][1] * R[1][j] + L[i][2] * R[2][j] + L[i][3] * R[3][j];
    }
  }
}

inline void matvec_16x16(const float* M, const float* v, float* out) noexcept {
#if AGTC_HAS_NEON
  const float32x4_t v0 = vld1q_f32(v);
  const float32x4_t v1 = vld1q_f32(v + 4);
  const float32x4_t v2 = vld1q_f32(v + 8);
  const float32x4_t v3 = vld1q_f32(v + 12);
  for (int r = 0; r < 16; ++r) {
    const float* row = M + r * 16;
    float32x4_t acc = vmulq_f32(vld1q_f32(row), v0);
    acc = vfmaq_f32(acc, vld1q_f32(row + 4), v1);
    acc = vfmaq_f32(acc, vld1q_f32(row + 8), v2);
    acc = vfmaq_f32(acc, vld1q_f32(row + 12), v3);
    out[r] = vaddvq_f32(acc);
  }
#else
  for (int r = 0; r < 16; ++r) {
    out[r] = dot_f32(M + r * 16, v, 16);
  }
#endif
}

}  // namespace

void reset_workspace(MindWorkspace& ws) noexcept {
  for (auto& ls : ws.layer_states) {
    std::memset(ls.M.data(), 0, sizeof(ls.M));
    std::memset(ls.S.data(), 0, sizeof(ls.S));
    std::memset(ls.conv_tail.data(), 0, sizeof(ls.conv_tail));
    for (int h = kHMem; h < kHeads; ++h) {
      float* Mh = ls.M.data() + h * kHeadDim * kHeadDim;
      for (int i = 0; i < kHeadDim; ++i) Mh[i * kHeadDim + i] = 1.0f;
    }
  }
  std::memset(ws.W_adapt.data(), 0, sizeof(ws.W_adapt));
  std::memset(ws.elig.data(), 0, sizeof(ws.elig));
  std::memset(ws.z_hat_next.data(), 0, sizeof(ws.z_hat_next));
  ws.has_prev_pred = false;
}

void cbf_shield_filter(const float* obs, const float* u_cand, float* u_exec, bool& intervened) noexcept {
  constexpr float kVMin = -0.6f;
  constexpr float kVMax = 1.2f;
  constexpr float kWMax = 1.8f;
  constexpr float kRSafe = 0.55f;
  constexpr float kDBrake = 1.25f;
  constexpr float kKCbf = 1.4f;

  float v = clamp_f(u_cand[0], kVMin, kVMax);
  float w = clamp_f(u_cand[1], -kWMax, kWMax);
  intervened = (std::fabs(v - u_cand[0]) > 1e-6f) || (std::fabs(w - u_cand[1]) > 1e-6f);

  const float d_obs = obs[10];
  const float ang = obs[11];
  const float cos_ang = std::cos(ang);
  if (d_obs < kDBrake && cos_ang > 0.0f) {
    const float denom = cos_ang > 0.25f ? cos_ang : 0.25f;
    float max_v_cbf = kKCbf * (d_obs - kRSafe) / denom;
    if (max_v_cbf < 0.0f) max_v_cbf = 0.0f;
    if (v > max_v_cbf) {
      v = max_v_cbf;
      intervened = true;
    }
    if (d_obs < 0.80f) {
      const float away_dir = (ang >= 0.0f) ? -1.0f : 1.0f;
      if (std::fabs(w) < 0.8f || (w * away_dir < 0.0f)) {
        w = away_dir * 1.1f;
        intervened = true;
      }
    }
  }
  u_exec[0] = v;
  u_exec[1] = w;
}

StepResult step_online(const AgentWeights& w, MindWorkspace& ws, const float* obs) noexcept {
  StepResult res{};
  if (!all_finite(obs, kObsDim)) {
    res.u_exec = {0.0f, 0.0f};
    res.cbf_intervened = true;
    res.safety_fallback = true;
    return res;
  }

  // 1. Encode observation -> normalized latent z_t
  linear_f32(w.enc_w.data(), w.enc_b.data(), obs, ws.x.data(), kWidth, kObsDim);
  safe_l2_inplace(ws.x.data(), kWidth);

  // 2. Latent JEPA prediction surprise
  float surp = 0.0f;
  if (ws.has_prev_pred) {
    float diff_sq = 0.0f;
    for (int i = 0; i < kWidth; ++i) {
      const float d = ws.x[i] - ws.z_hat_next[i];
      diff_sq += d * d;
    }
    surp = clamp_f(std::sqrt(diff_sq / static_cast<float>(kWidth) + 1e-8f), 0.0f, 5.0f);
  }
  res.surprise = surp;

  // 3. Three-factor slow adapter update
  if (ws.has_prev_pred) {
    const float v_err = clamp_f(obs[6] - obs[4], -1.5f, 1.5f);
    const float w_err = clamp_f(obs[7] - obs[5], -1.5f, 1.5f);
    const float err_vec[kActDim] = {v_err, w_err};
    const float m_mod = std::min(1.0f, surp / 0.15f);
    const float scale = 0.055f * (0.25f + 0.75f * m_mod);
    float wnorm_sq = 0.0f;
    for (int r = 0; r < kActDim; ++r) {
      for (int c = 0; c < kWidth; ++c) {
        const int idx = r * kWidth + c;
        const float delta = clamp_f(scale * err_vec[r] * ws.elig[c] - 0.008f * ws.W_adapt[idx], -0.02f, 0.02f);
        ws.W_adapt[idx] += delta;
        wnorm_sq += ws.W_adapt[idx] * ws.W_adapt[idx];
      }
    }
    const float wnorm = std::sqrt(wnorm_sq);
    if (wnorm > 0.45f) {
      const float s = 0.45f / wnorm;
      for (float& val : ws.W_adapt) val *= s;
    }
  }

  // 4. Recurrent TitansGaugeDeltaStep layers
  constexpr int k3W = 3 * kWidth;
  for (int li = 0; li < kLayers; ++li) {
    const LayerWeights& lw = w.layers[li];
    LayerState& ls = ws.layer_states[li];

    rms_norm_f32(ws.x.data(), lw.norm_w.data(), ws.h.data(), kWidth);
    linear_f32(lw.qkv_w.data(), nullptr, ws.h.data(), ws.qkv_t.data(), k3W, kWidth);

    float* t0 = ls.conv_tail.data();
    float* t1 = t0 + k3W;
    float* t2 = t1 + k3W;
    for (int c = 0; c < k3W; ++c) {
      const float* cw = lw.conv_w.data() + c * 4;
      ws.conv_out[c] = lw.conv_b[c] + t0[c] * cw[0] + t1[c] * cw[1] + t2[c] * cw[2] + ws.qkv_t[c] * cw[3];
      t0[c] = t1[c];
      t1[c] = t2[c];
      t2[c] = ws.qkv_t[c];
    }

    linear_f32(lw.gates_w.data(), lw.gates_b.data(), ws.h.data(), ws.gates_raw.data(), 2 * kHeads, kWidth);
    linear_f32(lw.frame_proj_w.data(), lw.frame_proj_b.data(), ws.h.data(), ws.frame_raw.data(), kHRot * 32, kWidth);

    for (int h = 0; h < kHeads; ++h) {
      float qh[kHeadDim], kh[kHeadDim], vh[kHeadDim];
      for (int i = 0; i < kHeadDim; ++i) {
        qh[i] = silu_f(ws.conv_out[h * kHeadDim + i]);
        kh[i] = silu_f(ws.conv_out[kWidth + h * kHeadDim + i]);
        vh[i] = ws.conv_out[2 * kWidth + h * kHeadDim + i];
      }
      safe_l2_inplace(qh, kHeadDim);
      safe_l2_inplace(kh, kHeadDim);

      const float alpha = std::exp(-std::exp(lw.alpha_log[h]) * softplus_f(ws.gates_raw[h]));
      const float beta = 2.0f * sigmoid_f(ws.gates_raw[kHeads + h]);
      const float gamma = sigmoid_f(lw.gamma_logit[h]);
      const float mu = sigmoid_f(lw.mu_logit[h]);
      const float eta = sigmoid_f(lw.eta_bias[h] + lw.eta_scale[h] * surp);

      float* Mh = ls.M.data() + h * kHeadDim * kHeadDim;
      float* Sh = ls.S.data() + h * kHeadDim * kHeadDim;

      if (h >= kHMem) {
        const int ridx = h - kHMem;
        for (int b = 0; b < 4; ++b) {
          float lv[4], rv[4], Q[4][4];
          const float* bp = ws.frame_raw.data() + (ridx * 4 + b) * 8;
          for (int k = 0; k < 4; ++k) {
            lv[k] = bp[k];
            rv[k] = bp[4 + k];
          }
          safe_l2_inplace(lv, 4);
          safe_l2_inplace(rv, 4);
          quat_pair_to_mat4(lv, rv, Q);
          for (int row = 0; row < kHeadDim; ++row) {
            float* mrow = Mh + row * kHeadDim + b * 4;
            const float r0 = mrow[0], r1 = mrow[1], r2 = mrow[2], r3 = mrow[3];
            mrow[0] = Q[0][0] * r0 + Q[0][1] * r1 + Q[0][2] * r2 + Q[0][3] * r3;
            mrow[1] = Q[1][0] * r0 + Q[1][1] * r1 + Q[1][2] * r2 + Q[1][3] * r3;
            mrow[2] = Q[2][0] * r0 + Q[2][1] * r1 + Q[2][2] * r2 + Q[2][3] * r3;
            mrow[3] = Q[3][0] * r0 + Q[3][1] * r1 + Q[3][2] * r2 + Q[3][3] * r3;
          }
        }
      }

      float proj_k[kHeadDim];
      matvec_16x16(Mh, kh, proj_k);

#if AGTC_HAS_NEON
      const float32x4_t k0 = vld1q_f32(kh);
      const float32x4_t k1 = vld1q_f32(kh + 4);
      const float32x4_t k2 = vld1q_f32(kh + 8);
      const float32x4_t k3 = vld1q_f32(kh + 12);
      const float one_m_mu = 1.0f - mu;
      for (int r = 0; r < kHeadDim; ++r) {
        const float err_r = vh[r] - proj_k[r];
        const float eb_r = eta * beta * err_r;
        const float vb_r = one_m_mu * beta * vh[r];
        const float pb_r = beta * proj_k[r];
        float* mrow = Mh + r * kHeadDim;
        float* srow = Sh + r * kHeadDim;

        const float32x4_t g_v = vdupq_n_f32(gamma);
        const float32x4_t eb_v = vdupq_n_f32(eb_r);
        const float32x4_t al_v = vdupq_n_f32(alpha);
        const float32x4_t pb_v = vdupq_n_f32(pb_r);
        const float32x4_t vb_v = vdupq_n_f32(vb_r);
        const float32x4_t mu_v = vdupq_n_f32(mu);

        const float32x4_t kv[4] = {k0, k1, k2, k3};
        for (int c = 0; c < 4; ++c) {
          float32x4_t s_cur = vmulq_f32(g_v, vld1q_f32(srow + c * 4));
          s_cur = vfmaq_f32(s_cur, eb_v, kv[c]);
          vst1q_f32(srow + c * 4, s_cur);

          float32x4_t m_er = vfmaq_f32(vld1q_f32(mrow + c * 4), vnegq_f32(pb_v), kv[c]);
          float32x4_t m_nxt = vmulq_f32(al_v, m_er);
          m_nxt = vfmaq_f32(m_nxt, vb_v, kv[c]);
          m_nxt = vfmaq_f32(m_nxt, mu_v, s_cur);
          vst1q_f32(mrow + c * 4, m_nxt);
        }
      }
#else
      const float one_m_mu = 1.0f - mu;
      for (int r = 0; r < kHeadDim; ++r) {
        const float err_r = vh[r] - proj_k[r];
        float* mrow = Mh + r * kHeadDim;
        float* srow = Sh + r * kHeadDim;
        for (int c = 0; c < kHeadDim; ++c) {
          const float s_nxt = gamma * srow[c] + eta * beta * err_r * kh[c];
          srow[c] = s_nxt;
          const float m_er = mrow[c] - beta * proj_k[r] * kh[c];
          mrow[c] = alpha * m_er + one_m_mu * beta * vh[r] * kh[c] + mu * s_nxt;
        }
      }
#endif

      float yh[kHeadDim];
      matvec_16x16(Mh, qh, yh);
      rms_norm_f32(yh, lw.read_norm_w.data(), ws.y_all.data() + h * kHeadDim, kHeadDim);
    }

    linear_f32(lw.out_gate_w.data(), lw.out_gate_b.data(), ws.h.data(), ws.gate_all.data(), kWidth, kWidth);
    for (int i = 0; i < kWidth; ++i) {
      ws.y_all[i] *= silu_f(ws.gate_all[i]);
    }
    linear_f32(lw.output_w.data(), nullptr, ws.y_all.data(), ws.out_delta.data(), kWidth, kWidth);
    for (int i = 0; i < kWidth; ++i) ws.x[i] += ws.out_delta[i];

    rms_norm_f32(ws.x.data(), lw.ff_norm_w.data(), ws.h.data(), kWidth);
    linear_f32(lw.ff_w13.data(), nullptr, ws.h.data(), ws.ff_up.data(), 2 * kInner, kWidth);
    for (int i = 0; i < kInner; ++i) {
      ws.ff_mid[i] = silu_f(ws.ff_up[i]) * ws.ff_up[kInner + i];
    }
    linear_f32(lw.ff_w2.data(), nullptr, ws.ff_mid.data(), ws.out_delta.data(), kWidth, kInner);
    for (int i = 0; i < kWidth; ++i) ws.x[i] += ws.out_delta[i];
  }

  // 5. Final norm + update eligibility trace + policy readout
  rms_norm_f32(ws.x.data(), w.final_norm_w.data(), ws.h.data(), kWidth);
  for (int r = 0; r < kActDim; ++r) {
    for (int c = 0; c < kWidth; ++c) {
      ws.elig[r * kWidth + c] = 0.75f * ws.elig[r * kWidth + c] + 0.25f * ws.h[c];
    }
  }

  float raw_act[kActDim];
  linear_f32(w.policy_w.data(), w.policy_b.data(), ws.h.data(), raw_act, kActDim, kWidth);
  for (int r = 0; r < kActDim; ++r) {
    raw_act[r] += dot_f32(ws.W_adapt.data() + r * kWidth, ws.h.data(), kWidth);
  }
  res.u_cand[0] = 1.2f * std::tanh(raw_act[0]);
  res.u_cand[1] = 2.0f * std::tanh(raw_act[1]);

  // 6. System-0 CBF Shield + JEPA prediction z_hat_next
  cbf_shield_filter(obs, res.u_cand.data(), res.u_exec.data(), res.cbf_intervened);
  std::memcpy(ws.jepa_in.data(), ws.h.data(), kWidth * sizeof(float));
  ws.jepa_in[kWidth] = res.u_exec[0];
  ws.jepa_in[kWidth + 1] = res.u_exec[1];
  linear_f32(w.jepa_fc1_w.data(), w.jepa_fc1_b.data(), ws.jepa_in.data(), ws.jepa_h.data(), kJepaHid, kWidth + kActDim);
  for (int i = 0; i < kJepaHid; ++i) ws.jepa_h[i] = silu_f(ws.jepa_h[i]);
  linear_f32(w.jepa_fc2_w.data(), w.jepa_fc2_b.data(), ws.jepa_h.data(), ws.z_hat_next.data(), kWidth, kJepaHid);
  safe_l2_inplace(ws.z_hat_next.data(), kWidth);
  ws.has_prev_pred = true;
  return res;
}

}  // namespace agtc::mind
