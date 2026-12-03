#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <type_traits>

#if !defined(__aarch64__) || !defined(__ARM_NEON)
#error "Scale-16 runtime requires native AArch64 NEON"
#endif
#include <arm_neon.h>

namespace neurograph::scale16 {

inline constexpr std::size_t width = 48, inner = 96, heads = 4, dim = width / heads;
inline constexpr std::size_t column_parameters = 40'232;
inline constexpr float chain_gain = .25f;
using Vector = std::array<float, width>;
enum class Arm : std::uint32_t { dense4, top4, dense16 };

struct Tick {
    Vector output{};
    std::uint16_t awake = 0;
    bool valid = false;
};

namespace detail {

template<std::size_t N>
float dot(const float* a, const float* b) noexcept {
    static_assert(N % 4 == 0);
    float32x4_t sum[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (std::size_t i = 0; i < N / 4; ++i)
        sum[i % 4] = vaddq_f32(sum[i % 4], vmulq_f32(vld1q_f32(a + 4 * i), vld1q_f32(b + 4 * i)));
    return vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])));
}

template<std::size_t N>
void rms(float* output, const float* x, float eps, const float* weights = nullptr) noexcept {
    const auto scale = vdupq_n_f32(1.f / std::sqrt(dot<N>(x, x) / static_cast<float>(N) + eps));
    for (std::size_t i = 0; i < N; i += 4) {
        auto value = vmulq_f32(vld1q_f32(x + i), scale);
        if (weights != nullptr) value = vmulq_f32(value, vld1q_f32(weights + i));
        vst1q_f32(output + i, value);
    }
}

inline float sigmoid(float x) noexcept { return 1.f / (1.f + std::exp(-x)); }
inline float silu(float x) noexcept { return x * sigmoid(x); }

template<std::size_t Rows, std::size_t Cols>
struct Linear {
    static_assert(Rows % 4 == 0 && Cols % 4 == 0);
    std::array<float, Rows * Cols> weights;

    void pack() noexcept {
        std::array<float, 4 * Cols> rows;
        for (std::size_t row = 0; row < Rows; row += 4) {
            float* tile = weights.data() + row * Cols;
            std::copy_n(tile, rows.size(), rows.data());
            for (std::size_t col = 0; col < Cols; ++col)
                for (std::size_t lane = 0; lane < 4; ++lane)
                    tile[col * 4 + lane] = rows[lane * Cols + col];
        }
    }

    void eval(float* output, const float* x) const noexcept {
        // Four output tiles share each input load, with separate accumulators.
        constexpr std::size_t tiles = Rows / 4;
        for (std::size_t t = 0; t < tiles; t += 4) {
            float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
            const std::size_t lanes = std::min<std::size_t>(4, tiles - t);
            const float* base = weights.data() + t * 4 * Cols;
            for (std::size_t col = 0; col < Cols; ++col) {
                const float* a = base + 4 * col;
                const float u = x[col];
                s0 = vaddq_f32(s0, vmulq_n_f32(vld1q_f32(a), u));
                if (lanes > 1) s1 = vaddq_f32(s1, vmulq_n_f32(vld1q_f32(a + 4 * Cols), u));
                if (lanes > 2) s2 = vaddq_f32(s2, vmulq_n_f32(vld1q_f32(a + 8 * Cols), u));
                if (lanes > 3) s3 = vaddq_f32(s3, vmulq_n_f32(vld1q_f32(a + 12 * Cols), u));
            }
            vst1q_f32(output + t * 4, s0);
            if (lanes > 1) vst1q_f32(output + t * 4 + 4, s1);
            if (lanes > 2) vst1q_f32(output + t * 4 + 8, s2);
            if (lanes > 3) vst1q_f32(output + t * 4 + 12, s3);
        }
    }
};

inline bool read_floats(std::FILE* file, std::span<float> dst) noexcept {
    return std::fread(dst.data(), sizeof(float), dst.size(), file) == dst.size()
        && std::all_of(dst.begin(), dst.end(), [](float v) { return std::isfinite(v); });
}

template<std::size_t R, std::size_t C>
bool load_linear(std::FILE* file, Linear<R, C>& linear) noexcept {
    if (!read_floats(file, linear.weights)) return false;
    linear.pack();
    return true;
}

struct Coefficients {
    Vector gru_norm;
    Linear<3 * width, width> gru_input, gru_hidden;
    std::array<float, 3 * width> gru_input_bias, gru_hidden_bias;
    Vector delta_norm;
    std::array<float, 4 * width> conv;
    Linear<3 * width, width> qkv;
    Linear<2 * heads, width> gates;
    std::array<float, 2 * heads> gates_bias;
    Linear<width, width> out_gate, delta_out;
    Vector memory_scale, ff_norm;
    Linear<2 * inner, width> up;
    Linear<width, inner> down;

    bool load(std::FILE* file) noexcept {
        return read_floats(file, gru_norm) && load_linear(file, gru_input) && load_linear(file, gru_hidden)
            && read_floats(file, gru_input_bias) && read_floats(file, gru_hidden_bias)
            && read_floats(file, delta_norm) && read_floats(file, conv) && load_linear(file, qkv)
            && load_linear(file, gates) && read_floats(file, gates_bias)
            && load_linear(file, out_gate) && load_linear(file, delta_out)
            && read_floats(file, memory_scale) && read_floats(file, ff_norm)
            && load_linear(file, up) && load_linear(file, down);
    }
};
static_assert(sizeof(Coefficients) == column_parameters * sizeof(float));

struct ColumnState {
    Vector hidden{};
    std::array<Vector, 3> tail{};
    std::array<float, heads * dim * dim> memory{};
};

inline void delta_step(const Coefficients& w, ColumnState& state, const Vector& z, Vector& u) noexcept {
    std::array<float, 3 * width> qkv;
    std::array<float, 2 * heads> gates;
    Vector read, gate, out;
    w.qkv.eval(qkv.data(), z.data());
    w.gates.eval(gates.data(), z.data());
    for (std::size_t head = 0; head < heads; ++head) {
        auto* q = qkv.data() + head * dim;
        auto* k = q + width;
        const auto* v = k + width;
        auto* matrix = state.memory.data() + head * dim * dim;
        auto* result = read.data() + head * dim;
        const float qs = 1.f / std::max(1e-6f, std::sqrt(dot<dim>(q, q)));
        const float ks = 1.f / std::max(1e-6f, std::sqrt(dot<dim>(k, k)));
        const float alpha = sigmoid(gates[2 * head] + w.gates_bias[2 * head]);
        const float beta = sigmoid(gates[2 * head + 1] + w.gates_bias[2 * head + 1]);
        std::array<float, dim> err;
        for (std::size_t i = 0; i < dim; ++i) {
            q[i] *= qs;
            k[i] *= ks;
        }
        for (std::size_t row = 0; row < dim; ++row)
            err[row] = v[row] - alpha * dot<dim>(matrix + row * dim, k);
        const float damping = beta * (1.f / std::sqrt(1.f + dot<dim>(err.data(), err.data()) / (4 * dim)));
        for (std::size_t row = 0; row < dim; ++row) {
            float* m = matrix + row * dim;
            const float inc = damping * err[row];
            for (std::size_t col = 0; col < dim; col += 4)
                vst1q_f32(m + col, vaddq_f32(vmulq_n_f32(vld1q_f32(m + col), alpha),
                                            vmulq_n_f32(vld1q_f32(k + col), inc)));
            result[row] = dot<dim>(m, q);
        }
        rms<dim>(result, result, 1.f);
    }
    w.out_gate.eval(gate.data(), z.data());
    for (std::size_t i = 0; i < width; ++i) read[i] *= silu(gate[i]);
    w.delta_out.eval(out.data(), read.data());
    for (std::size_t i = 0; i < width; ++i) u[i] += w.memory_scale[i] * out[i];
}

inline void column_step(const Coefficients& w, ColumnState& state, Vector& u) noexcept {
    Vector z;
    std::array<float, 3 * width> wx, wh;
    rms<width>(z.data(), u.data(), 1e-6f, w.gru_norm.data());
    w.gru_input.eval(wx.data(), z.data());
    w.gru_hidden.eval(wh.data(), state.hidden.data());
    for (std::size_t i = 0; i < wx.size(); ++i) {
        wx[i] += w.gru_input_bias[i];
        wh[i] += w.gru_hidden_bias[i];
    }
    for (std::size_t i = 0; i < width; ++i) {
        const float reset = sigmoid(wx[i] + wh[i]);
        const float update = sigmoid(wx[width + i] + wh[width + i]);
        const float next = std::tanh(wx[2 * width + i] + reset * wh[2 * width + i]);
        state.hidden[i] = next + update * (state.hidden[i] - next);
        u[i] += state.hidden[i];
    }
    rms<width>(z.data(), u.data(), 1e-6f, w.delta_norm.data());
    for (std::size_t i = 0; i < width; ++i) {
        const float* c = w.conv.data() + 4 * i;
        const float a = state.tail[0][i], b = state.tail[1][i], d = state.tail[2][i], x = z[i];
        state.tail[0][i] = b;
        state.tail[1][i] = d;
        state.tail[2][i] = x;
        z[i] = (a * c[0] + b * c[1]) + (d * c[2] + x * c[3]);
    }
    delta_step(w, state, z, u);
    std::array<float, 2 * inner> ff;
    rms<width>(z.data(), u.data(), 1e-6f, w.ff_norm.data());
    w.up.eval(ff.data(), z.data());
    for (std::size_t i = 0; i < inner; ++i) ff[i] *= silu(ff[inner + i]);
    w.down.eval(z.data(), ff.data());
    for (std::size_t i = 0; i < width; ++i) u[i] += z[i];
}

}  // namespace detail

template<Arm arm>
class Runtime {
public:
    static constexpr std::size_t areas = arm == Arm::dense4 ? 1 : 4;
    static constexpr std::size_t columns = areas * 4;
    static constexpr std::size_t active_columns = arm == Arm::dense16 ? 16 : 4;
    static constexpr std::size_t coefficient_bytes =
        (columns * column_parameters + width + areas + (arm == Arm::top4 ? 20 * width : 0)) * sizeof(float);
    static constexpr std::size_t recurrent_bytes = columns * sizeof(detail::ColumnState) + areas * sizeof(Vector);

    bool load(std::FILE* file) noexcept {
        static_assert(std::endian::native == std::endian::little && sizeof(float) == 4
                      && std::numeric_limits<float>::is_iec559);
        ready_ = false;
        std::array<char, 8> magic;
        std::array<std::uint32_t, 2> geometry;
        if (file == nullptr || std::fread(magic.data(), 1, magic.size(), file) != magic.size()
            || magic != std::array{'N','G','S','1','6','F','3','2'}
            || std::fread(geometry.data(), sizeof(std::uint32_t), geometry.size(), file) != geometry.size()
            || geometry[0] != static_cast<std::uint32_t>(arm) || geometry[1] != areas)
            return false;
        if constexpr (arm == Arm::top4)
            if (!detail::load_linear(file, router_)) return false;
        if (!detail::read_floats(file, norm_) || !detail::read_floats(file, feedback_)) return false;
        for (auto& weights : weights_)
            if (!weights.load(file)) return false;
        if (std::fgetc(file) != EOF || std::ferror(file)) return false;
        reset();
        ready_ = true;
        return true;
    }

    void reset() noexcept {
        states_ = {};
        feedback_state_ = {};
    }

    Tick step(const Vector& x, bool reset_state = false) noexcept {
        Tick tick;
        if (!ready_ || !std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }))
            return tick;
        if (reset_state) reset();
        std::array<float, columns> mix;
        const std::uint16_t mask = select(x, mix);
        tick.output = x;
        for (std::size_t a = 0; a < areas; ++a) {
            Vector prior{};
            for (std::size_t depth = 0; depth < 4; ++depth) {
                const std::size_t id = a * 4 + depth;
                if ((mask & (1u << id)) == 0) {
                    prior = {};
                    continue;
                }
                Vector input = x;
                if (depth != 0)
                    for (std::size_t i = 0; i < width; ++i) input[i] += chain_gain * prior[i];
                if (depth == 1 && feedback_[a] != 0)
                    for (std::size_t i = 0; i < width; ++i) input[i] += feedback_[a] * feedback_state_[a][i];
                detail::column_step(weights_[id], states_[id], input);
                prior = input;
                for (std::size_t i = 0; i < width; ++i) tick.output[i] += mix[id] * input[i];
            }
            feedback_state_[a] = prior;
        }
        detail::rms<width>(tick.output.data(), tick.output.data(), 1e-6f, norm_.data());
        tick.awake = mask;
        tick.valid = true;
        return tick;
    }

private:
    struct NoRouter {};
    using Router = std::conditional_t<arm == Arm::top4, detail::Linear<20, width>, NoRouter>;
    [[no_unique_address]] Router router_;
    std::array<detail::Coefficients, columns> weights_;
    std::array<detail::ColumnState, columns> states_{};
    Vector norm_;
    std::array<float, areas> feedback_;
    std::array<Vector, areas> feedback_state_{};
    bool ready_ = false;

    std::uint16_t select(const Vector& x, std::array<float, columns>& mix) const noexcept {
        if constexpr (arm != Arm::top4) {
            mix.fill(1.f / columns);
            return static_cast<std::uint16_t>((1u << columns) - 1);
        } else {
            Vector z;
            std::array<float, 20> logits;
            detail::rms<width>(z.data(), x.data(), 1e-6f);
            router_.eval(logits.data(), z.data());
            std::array<std::uint8_t, 4> ids{};
            std::array<float, 4> best;
            best.fill(-std::numeric_limits<float>::infinity());
            for (std::uint8_t id = 0; id < columns; ++id) {
                const float score = logits[id / 4] + logits[4 + id];
                for (std::size_t j = 0; j < ids.size(); ++j) {
                    if (score <= best[j]) continue;
                    for (std::size_t i = ids.size() - 1; i > j; --i) {
                        best[i] = best[i - 1];
                        ids[i] = ids[i - 1];
                    }
                    best[j] = score;
                    ids[j] = id;
                    break;
                }
            }
            const float max_score = best[0];
            float denominator = 0;
            for (float& score : best) {
                score = std::exp(score - max_score);
                denominator += score;
            }
            std::uint16_t mask = 0;
            for (std::size_t j = 0; j < ids.size(); ++j) {
                mix[ids[j]] = best[j] / denominator;
                mask |= static_cast<std::uint16_t>(1u << ids[j]);
            }
            return mask;
        }
    }
};

}  // namespace neurograph::scale16
