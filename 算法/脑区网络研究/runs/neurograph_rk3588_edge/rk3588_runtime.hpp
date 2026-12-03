#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace neurograph {

namespace detail {

inline float dot(const float* a, const float* b, std::size_t n) noexcept {
    std::size_t i = 0;
    float sum = 0.f;
#if defined(__ARM_NEON)
    float32x4_t p0 = vdupq_n_f32(0.f), p1 = p0, p2 = p0, p3 = p0;
    for (; i + 16 <= n; i += 16) {
        p0 = vaddq_f32(p0, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        p1 = vaddq_f32(p1, vmulq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
        p2 = vaddq_f32(p2, vmulq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)));
        p3 = vaddq_f32(p3, vmulq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        p0 = vaddq_f32(p0, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    const auto p = vaddq_f32(vaddq_f32(p0, p1), vaddq_f32(p2, p3));
#if defined(__aarch64__)
    sum = vaddvq_f32(p);
#else
    const auto pair = vadd_f32(vget_low_f32(p), vget_high_f32(p));
    sum = vget_lane_f32(pair, 0) + vget_lane_f32(pair, 1);
#endif
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

inline void linear(float* out, const float* m, const float* x, std::size_t rows,
                   std::size_t cols, const float* bias = nullptr) noexcept {
    // Each packed tile holds four outputs. Lanes accumulate in input order,
    // so the SIMD implementation keeps the scalar fused accumulation order.
    std::size_t row = 0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA)
    for (; row + 16 <= rows; row += 16) {
        const auto stride = 4 * cols;
        const auto* a = m + row * cols;
        const auto* b = a + stride;
        const auto* c = b + stride;
        const auto* d = c + stride;
        float32x4_t p0 = vdupq_n_f32(0.f), p1 = p0, p2 = p0, p3 = p0;
        for (std::size_t i = 0; i < cols; ++i) {
            p0 = vfmaq_n_f32(p0, vld1q_f32(a + 4 * i), x[i]);
            p1 = vfmaq_n_f32(p1, vld1q_f32(b + 4 * i), x[i]);
            p2 = vfmaq_n_f32(p2, vld1q_f32(c + 4 * i), x[i]);
            p3 = vfmaq_n_f32(p3, vld1q_f32(d + 4 * i), x[i]);
        }
        vst1q_f32(out + row, p0);
        vst1q_f32(out + row + 4, p1);
        vst1q_f32(out + row + 8, p2);
        vst1q_f32(out + row + 12, p3);
    }
    for (; row + 4 <= rows; row += 4) {
        const auto* a = m + row * cols;
        auto sum = vdupq_n_f32(0.f);
        for (std::size_t i = 0; i < cols; ++i)
            sum = vfmaq_n_f32(sum, vld1q_f32(a + 4 * i), x[i]);
        vst1q_f32(out + row, sum);
    }
#else
    for (; row + 4 <= rows; row += 4) {
        const auto* a = m + row * cols;
        std::array<float, 4> sum{};
        for (std::size_t i = 0; i < cols; ++i)
            for (std::size_t j = 0; j < 4; ++j) sum[j] = std::fma(a[4 * i + j], x[i], sum[j]);
        std::copy(sum.begin(), sum.end(), out + row);
    }
#endif
    for (; row < rows; ++row) {
        const auto* a = m + row * cols;
        float sum = 0.f;
        for (std::size_t i = 0; i < cols; ++i) sum = std::fma(a[i], x[i], sum);
        out[row] = sum;
    }
    if (bias != nullptr) for (std::size_t j = 0; j < rows; ++j) out[j] += bias[j];
}

template<std::size_t MaxInput>
void pack_linear(float* matrix, std::size_t rows, std::size_t cols) noexcept {
    std::array<float, 4 * MaxInput> row_major;
    for (std::size_t r = 0; r + 4 <= rows; r += 4) {
        auto* tile = matrix + r * cols;
        std::copy_n(tile, 4 * cols, row_major.data());
        for (std::size_t c = 0; c < cols; ++c)
            for (std::size_t j = 0; j < 4; ++j) tile[4 * c + j] = row_major[j * cols + c];
    }
}

inline float sigmoid(float x) noexcept { return 1.f / (1.f + std::exp(-x)); }
inline float silu(float x) noexcept { return x * sigmoid(x); }

inline void rms(float* out, const float* x, std::size_t n, float floor,
                const float* weight = nullptr) noexcept {
    const float scale = 1.f / std::sqrt(dot(x, x, n) / static_cast<float>(n) + floor);
    if (weight == nullptr) {
        for (std::size_t i = 0; i < n; ++i) out[i] = x[i] * scale;
    } else {
        for (std::size_t i = 0; i < n; ++i) out[i] = (x[i] * scale) * weight[i];
    }
}

// A bounded, allocation-free JSON reader for exporter objects. Paths are ASCII.
// Unknown fields (including nested provenance) are skipped as complete JSON values.
class Json {
public:
    using View = std::string_view;

    static View member(View object, View key) noexcept {
        Cursor c{object};
        if (!c.take('{')) return {};
        do {
            const auto label = c.value();
            if (label.empty() || label.front() != '"' || !c.take(':')) return {};
            const auto v = c.value();
            if (v.empty()) return {};
            if (label.substr(1, label.size() - 2) == key) return v;
        } while (c.take(','));
        return {};
    }

    static bool valid_object(View body) noexcept {
        Cursor c{body};
        const auto v = c.value();
        c.space();
        return !v.empty() && v.front() == '{' && c.pos == body.size();
    }

    static bool equals(View token, View s) noexcept {
        return token.size() == s.size() + 2 && token.front() == '"' && token.back() == '"' &&
               token.substr(1, s.size()) == s;
    }

    static bool number(View token, std::size_t& out) noexcept {
        if (token.empty()) return false;
        const auto result = std::from_chars(token.data(), token.data() + token.size(), out);
        return result.ec == std::errc{} && result.ptr == token.data() + token.size();
    }

    static bool shape(View token, std::initializer_list<std::size_t> extents) noexcept {
        Cursor c{token};
        if (!c.take('[')) return false;
        bool first = true;
        for (auto extent : extents) {
            std::size_t value = 0;
            if ((!first && !c.take(',')) || !number(c.value(), value) || value != extent) return false;
            first = false;
        }
        return c.take(']') && c.pos == token.size();
    }

private:
    struct Cursor {
        View body;
        std::size_t pos = 0;

        void space() noexcept {
            while (pos < body.size() && View{" \t\r\n"}.find(body[pos]) != View::npos) ++pos;
        }

        bool take(char c) noexcept {
            space();
            if (pos == body.size() || body[pos] != c) return false;
            ++pos;
            return true;
        }

        View value(unsigned depth = 0) noexcept {
            space();
            if (pos == body.size() || depth > 24) return {};
            const auto begin = pos;
            const char c = body[pos];
            if (c == '"') {
                ++pos;
                bool closed = false;
                while (pos < body.size()) {
                    const char ch = body[pos++];
                    if (ch == '"') {
                        closed = true;
                        break;
                    }
                    if (static_cast<unsigned char>(ch) < 32) return {};
                    if (ch == '\\') {
                        if (pos == body.size()) return {};
                        ++pos;
                    }
                }
                if (!closed) return {};
            } else if (c == '{' || c == '[') {
                ++pos;
                const char end = c == '{' ? '}' : ']';
                if (!take(end)) {
                    do {
                        if (c == '{') {
                            const auto key = value(depth + 1);
                            if (key.empty() || key.front() != '"' || !take(':')) return {};
                        }
                        if (value(depth + 1).empty()) return {};
                    } while (take(','));
                    if (!take(end)) return {};
                }
            } else {
                while (pos < body.size() && View{" \t\r\n,]}:{"}.find(body[pos]) == View::npos) ++pos;
            }
            return body.substr(begin, pos - begin);
        }
    };
};

struct Export {
    std::span<const std::byte> payload;
    Json::View metadata;
    bool v4 = false;

    bool parse(std::span<const std::byte> binary) noexcept {
        if (binary.size() < 12) return false;
        v4 = std::memcmp(binary.data(), "NGV4FP32", 8) == 0;
        if (!v4 && std::memcmp(binary.data(), "NGV3FP32", 8) != 0) return false;
        std::uint32_t bytes = 0;
        std::memcpy(&bytes, binary.data() + 8, sizeof(bytes));
        if (bytes > binary.size() - 12 || bytes > 256 * 1024) return false;
        const std::size_t alignment = v4 ? 64 : 32;
        const auto start = (std::size_t{bytes} + 12 + alignment - 1) & ~(alignment - 1);
        if (start > binary.size()) return false;
        const auto object = Json::View{reinterpret_cast<const char*>(binary.data() + 12), bytes};
        if (!Json::valid_object(object)) return false;
        metadata = Json::member(object, "arrays");
        payload = binary.subspan(start);
        header = object;
        return !metadata.empty() && metadata.front() == '{';
    }

    template<class T>
    bool array(Json::View key, Json::View dtype, std::initializer_list<std::size_t> shape, T* out) const noexcept {
        const auto info = Json::member(metadata, key);
        std::size_t size = 0, offset = 0, count = 1;
        for (const auto extent : shape) count *= extent;
        if (!Json::equals(Json::member(info, "dtype"), dtype) ||
            !Json::shape(Json::member(info, "shape"), shape) ||
            !Json::number(Json::member(info, "nbytes"), size) ||
            !Json::number(Json::member(info, "offset"), offset) ||
            size != count * sizeof(T) || offset % (v4 ? 64 : 32) != 0 ||
            offset > payload.size() || size > payload.size() - offset) return false;
        std::memcpy(out, payload.data() + offset, size);
        if constexpr (std::is_same_v<T, float>) {
            for (std::size_t i = 0; i < count; ++i) if (!std::isfinite(out[i])) return false;
        }
        return true;
    }

    Json::View header;
};

}  // namespace detail

struct OnlineConfig {
    float readout_rate = .08f;
    float synaptic_rate = .002f;
    float utility_floor = .015f;
    float novelty_error = .5f;
    std::uint32_t probation_ticks = 800;
    std::uint32_t consolidated_ticks = 12000;
    std::uint32_t maximum_stability = 128000;
    std::uint32_t spacing_ticks = 256;
    std::uint32_t confirmations = 16;
    std::uint32_t ramp_ticks = 32;
    std::uint32_t fade_ticks = 32;
    std::uint32_t novelty_ticks = 64;
    bool lifecycle = false;
    bool automatic_recruitment = false;
};

template<std::size_t MaxCols = 8, std::size_t MaxWidth = 96, std::size_t MaxInner = 224,
         std::size_t MaxHeads = 4, std::size_t MaxHeadDim = 24, bool CanonicalStorage = false>
class alignas(64) Runtime {
    static_assert(MaxCols >= 1 && MaxCols <= 8 && MaxWidth >= 8 && MaxWidth <= 96);
    static_assert(MaxInner >= MaxWidth && MaxInner <= 224);
    static_assert(MaxHeads >= 1 && MaxHeads <= 4 && MaxHeadDim >= 1 && MaxHeadDim <= 24);
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
                  std::endian::native == std::endian::little);

public:
    using Vector = std::array<float, MaxWidth>;
    enum class Phase : std::uint8_t { stable, ramp, fade, zero };
    struct Counters {
        std::uint64_t births = 0, edge_deaths = 0, column_deaths = 0, consolidations = 0;
    };
    struct TickCost {
        std::uint64_t column_macs = 0, total_macs = 0;
        std::uint32_t columns = 0, mixes = 0, apical_rows = 0;
    };
    struct Memory {
        float retention = 1.f, stability = 0.f, score = 0.f, admission = 0.f;
        std::uint32_t idle = 0;
        Phase phase = Phase::stable;
        bool present = false;
    };

    // Load is a cold-path operation. The blob may be released immediately.
    // A failed load invalidates this instance. Call load again before stepping.
    bool load(std::span<const std::byte> binary) noexcept {
        loaded_ = false;
        output_.fill(0.f);
        detail::Export file;
        using J = detail::Json;
        if (!file.parse(binary) || !J::equals(J::member(file.header, "format"), "neurograph-static") ||
            !J::equals(J::member(file.header, "byte_order"), "little")) return false;
        const auto canonical = J::member(file.header, "canonical_column");
        const auto final_norm = J::member(file.header, "final_out_norm");
        if (!canonical.empty() && (canonical != "true" || !file.v4 || !CanonicalStorage)) return false;
        canonical_ = canonical == "true";
        if (canonical_ ? (final_norm != "true" && final_norm != "false") : !final_norm.empty()) return false;
        final_out_norm_ = final_norm == "true";
        const auto integer = [&file](J::View key, std::size_t& v) {
            return J::number(J::member(file.header, key), v);
        };
        std::size_t in = 0, out = 0, taps = 0, version = 0;
        if (!integer("version", version) || version != 1 || !integer("capacity", cols_) ||
            !integer("width", width_) || !integer("inner", inner_) || !integer("heads", heads_) ||
            !integer("in_slot", in) || !integer("out_slot", out) || !integer("conv_taps", taps) ||
            cols_ == 0 || cols_ > MaxCols || width_ == 0 || width_ > MaxWidth || width_ % (canonical_ ? 4 : 8) != 0 ||
            inner_ < width_ || inner_ > MaxInner || heads_ == 0 || heads_ > MaxHeads ||
            width_ % heads_ != 0 || width_ / heads_ > MaxHeadDim || in != cols_ || out != cols_ || taps != 4)
            return false;
        dim_ = width_ / heads_;
        const auto residual = J::member(file.header, "macro_residual");
        const auto modulation = J::member(file.header, file.v4 ? "cross_stream_modulation" : "modulatory_cross_stream");
        const auto feedback = J::member(file.header, "allows_feedback");
        const auto highway = J::member(file.header, "basal_prenorm_highway");
        if ((residual != "true" && residual != "false") ||
            ((file.v4 || !modulation.empty()) && modulation != "true" && modulation != "false") ||
            (!highway.empty() && highway != "false" && (!file.v4 || highway != "true")) ||
            (feedback != "true" && feedback != "false")) return false;
        residual_ = residual == "true";
        modulatory_ = modulation == "true";
        feedback_ = feedback == "true";
        basal_prenorm_highway_ = highway == "true";
        if (canonical_ && (!basal_prenorm_highway_ || modulatory_ || residual_)) return false;

        const auto count = cols_ + 1;
        std::array<std::uint8_t, MaxCols> alive{}, kind{};
        std::array<std::uint8_t, 2 * MaxCols> branches{};
        std::array<std::uint8_t, (MaxCols + 1) * (MaxCols + 1)> mask{}, apical{};
        std::array<std::uint8_t, (MaxCols + 1) * (MaxCols + 1)> basal{}, cross{};
        std::array<std::int32_t, MaxCols + 1> carry_offsets{};
        std::array<std::int32_t, MaxCols> schedule{};
        std::array<std::int64_t, MaxCols> generation{};
        std::array<float, MaxCols> col_admission{}, scale{};
        std::array<float, (MaxCols + 1) * (MaxCols + 1)> edge_admission{};
        std::array<float, (MaxCols + 1) * (MaxCols + 1) * 4> keys{};
        std::array<float, (MaxCols + 1) * (MaxCols + 1) * MaxWidth> gains{};
        if (!file.array("alive", "|u1", {cols_}, alive.data()) ||
            !file.array("column_kind", "|u1", {cols_}, kind.data()) ||
            !file.array("generation", "<i8", {cols_}, generation.data()) ||
            !file.array("carry_offsets", "<i4", {count}, carry_offsets.data()) ||
            !file.array("schedule", "<i4", {cols_}, schedule.data()) ||
            !file.array("column_admission", "<f4", {cols_}, col_admission.data()) ||
            !file.array("apical_scale", "<f4", {cols_}, scale.data()) ||
            !file.array("edge_mask", "|u1", {count, count}, mask.data()) ||
            !file.array("edge_apical_mask", "|u1", {count, count}, apical.data()) ||
            !file.array("edge_admission", "<f4", {count, count}, edge_admission.data()) ||
            !file.array("keys", "<f4", {count, count, 4}, keys.data()) ||
            !file.array("gain", "<f4", {count, count, width_}, gains.data()) ||
            !file.array("query.weight", "<f4", {4, width_}, query_.data())) return false;
        std::size_t alignment = 0;
        if (file.v4 && (!integer("alignment", alignment) || alignment != 64 ||
            !file.array("edge_basal_mask", "|u1", {count, count}, basal.data()) ||
            !file.array("edge_cross_stream_mask", "|u1", {count, count}, cross.data()))) return false;
        if (canonical_ && !file.array("branch_active", "|u1", {cols_, 2}, branches.data())) return false;
        if constexpr (CanonicalStorage) {
            if (final_out_norm_ && !file.array("out_norm.weight", "<f4", {width_}, canonical_weights_.out_norm.data()))
                return false;
        }
        detail::pack_linear<MaxInner>(query_.data(), 4, width_);

        std::int32_t prior = -1;
        bool ended = false;
        online_ = OnlineConfig{};
        for (std::size_t d = 0; d < cols_; ++d) {
            if ((canonical_ ? kind[d] != 3 : (kind[d] != 1 && kind[d] != 2)) ||
                branches[2 * d] > 1 || branches[2 * d + 1] > 1 || alive[d] > 1 || generation[d] < 0 ||
                !fraction(col_admission[d]) || carry_offsets[d] != static_cast<std::int32_t>(d * (canonical_ ? 3 : 2)))
                return false;
            if (schedule[d] == -1) ended = true;
            else {
                if (ended || schedule[d] <= prior || schedule[d] >= static_cast<std::int32_t>(cols_) ||
                    !alive[static_cast<std::size_t>(schedule[d])]) return false;
                prior = schedule[d];
            }
            auto& col = columns_[d];
            col.kind = kind[d];
            col.alive = alive[d] != 0;
            col.generation = static_cast<std::uint64_t>(generation[d]);
            col.life = new_life(col_admission[d]);
            col.apical_scale = std::tanh(scale[d]);
            if (!load_column(file, d, branches[2 * d] != 0, branches[2 * d + 1] != 0)) return false;
            const auto gru_macs = 6 * width_ * width_;
            const auto delta_macs = 5 * width_ * width_ + 2 * heads_ * width_ + 3 * heads_ * dim_ * dim_;
            col.macs = 3 * width_ * inner_;
            if (canonical_) {
                if (branches[2 * d]) col.macs += gru_macs;
                if (branches[2 * d + 1]) col.macs += delta_macs + 4 * width_;
            } else {
                col.macs += 4 * width_ + (col.kind == 1 ? delta_macs : gru_macs);
            }
        }
        if (carry_offsets[cols_] != static_cast<std::int32_t>(cols_ * (canonical_ ? 3 : 2))) return false;

        for (std::size_t d = 0; d <= cols_; ++d) {
            for (std::size_t s = 0; s <= cols_; ++s) {
                const std::size_t i = d * count + s;
                const bool normal_delay = s < cols_ && s >= d;
                if (file.v4) {
                    const bool cross_stream = modulatory_ && mask[i] && s < d && d < cols_ && kind[s] != kind[d];
                    if (cross[i] != cross_stream || apical[i] != (mask[i] && normal_delay) ||
                        basal[i] != (mask[i] && !normal_delay && !cross_stream)) return false;
                    apical[i] |= cross[i];
                }
                if (mask[i] > 1 || apical[i] > 1 || !fraction(edge_admission[i]) ||
                    (!mask[i] && apical[i]) || (mask[i] && s == cols_ && d == cols_) ||
                    (mask[i] && normal_delay && (!feedback_ || (canonical_ && s == d))) ||
                    (apical[i] && (s == cols_ || d == cols_)) ||
                    (mask[i] && ((!modulatory_ && bool(apical[i]) != normal_delay) ||
                                 (normal_delay && !apical[i])))) return false;
                auto& edge = edges_[d][s];
                edge.present = mask[i] != 0;
                edge.apical = apical[i] != 0;
                // V3's modulatory format delayed every apical edge. V4
                // separates the compartment from the timing of its signal.
                edge.delayed = file.v4 ? normal_delay : edge.apical;
                edge.life = new_life(edge_admission[i]);
                edge.multiplier = 1.f;
                std::copy_n(keys.data() + 4 * i, 4, edge.key.data());
                std::copy_n(gains.data() + width_ * i, width_, edge.gain.data());
                edge.nonzero_gain = std::any_of(edge.gain.begin(), edge.gain.begin() + width_,
                                                [](float v) { return v != 0.f; });
            }
        }
        readout_scale_.fill(1.f);
        readout_bias_.fill(0.f);
        adapted_ = false;
        counters_ = {};
        rebuild();
        reset();
        loaded_ = true;
        return true;
    }

    bool valid() const noexcept { return loaded_; }
    std::size_t width() const noexcept { return loaded_ ? width_ : 0; }
    std::size_t capacity() const noexcept { return loaded_ ? cols_ : 0; }
    bool modulatory_cross_stream() const noexcept { return modulatory_; }
    Counters counters() const noexcept { return counters_; }
    TickCost last_cost() const noexcept { return tick_cost_; }

    Memory column_memory(std::size_t slot) const noexcept {
        if (slot >= capacity()) return {};
        return describe(columns_[slot].life, columns_[slot].alive);
    }

    Memory edge_memory(std::size_t src, std::size_t dst) const noexcept {
        if (!loaded_ || src > cols_ || dst > cols_) return {};
        return describe(edges_[dst][src].life, edges_[dst][src].present);
    }

    std::uint64_t generation(std::size_t slot) const noexcept {
        return slot < capacity() ? columns_[slot].generation : 0;
    }

    float gain_multiplier(std::size_t src, std::size_t dst) const noexcept {
        return loaded_ && src <= cols_ && dst <= cols_ ? edges_[dst][src].multiplier : 0.f;
    }

    bool configure_online(const OnlineConfig& config) noexcept {
        if (!loaded_ || !fraction(config.readout_rate) || !fraction(config.synaptic_rate) ||
            !std::isfinite(config.utility_floor) || config.utility_floor <= 0.f ||
            !std::isfinite(config.novelty_error) || config.novelty_error <= 0.f ||
            config.probation_ticks == 0 || config.consolidated_ticks <= config.probation_ticks ||
            config.maximum_stability < config.consolidated_ticks || config.confirmations == 0 ||
            config.ramp_ticks == 0 || config.fade_ticks == 0 || config.novelty_ticks == 0) return false;
        // Apply an updated lifetime scale to curves that have never seen evidence.
        for (std::size_t d = 0; d <= cols_; ++d) {
            if (d < cols_) rescale_unobserved(columns_[d].life, config);
            for (std::size_t s = 0; s <= cols_; ++s) rescale_unobserved(edges_[d][s].life, config);
        }
        online_ = config;
        return true;
    }

    // Reuse the trained initial weights in a dormant slot. This changes no
    // effective edges until a later learning tick advances the ramp.
    bool recruit(std::size_t d) noexcept {
        if (d >= capacity() || columns_[d].alive ||
            columns_[d].generation == std::numeric_limits<std::uint64_t>::max()) return false;
        auto& col = columns_[d];
        ++col.generation;
        col.alive = true;
        col.life = new_life(0.f, Phase::ramp);
        clear_column(d);
        previous_[d].fill(0.f);
        current_[d].fill(0.f);
        init_birth_edge(cols_, d);
        init_birth_edge(d, cols_);
        rebuild();
        ++counters_.births;
        return true;
    }

    // Reset recurrent state and delayed reads while keeping learned parameters,
    // admission and spacing time. Reset and step both have fixed upper bounds.
    void reset() noexcept {
        for (std::size_t d = 0; d < cols_; ++d) {
            clear_column(d);
            previous_[d].fill(0.f);
            current_[d].fill(0.f);
        }
        output_.fill(0.f);
        novelty_ = 0;
        tick_cost_ = {};
    }

    // The input has width() finite floats and must not alias this instance.
    // The returned storage is valid until the next non-const call.
    const Vector& step(const float* observation, bool episode_reset = false) noexcept {
        if (!loaded_ || observation == nullptr) return output_;
        forward(observation, episode_reset);
        save_previous();
        return output_;
    }

    // Target is the desired output vector. A null or nonfinite target advances
    // inference only. Adaptation is causal and is first visible on the next call.
    const Vector& step_and_learn(const float* observation, const float* target,
                                 bool episode_reset = false) noexcept {
        if (!loaded_ || observation == nullptr) return output_;
        forward(observation, episode_reset);
        if (target != nullptr && std::all_of(target, target + width_,
                                             [](float v) { return std::isfinite(v); }))
            learn(target);
        save_previous();
        return output_;
    }

    // Fixed structural ceiling for the currently admitted graph. last_cost()
    // counts actual products and columns. Norms, activations and sort excluded.
    TickCost structural_cost() const noexcept {
        TickCost cost{};
        if (!loaded_) return cost;
        cost.total_macs = 4 * width_;
        for (std::size_t d = 0; d <= cols_; ++d) {
            if (d < cols_) {
                if (!needed_[d]) continue;
                ++cost.columns;
                cost.column_macs += columns_[d].macs;
                cost.total_macs += columns_[d].macs;
            }
            for (unsigned p = 0; p < 2; ++p) {
                const auto& row = routes_[d][p];
                if (row.products == 0) continue;
                cost.total_macs += (row.count > 1 ? 4 * row.count : 0) + 2 * width_ * row.products;
                cost.mixes += row.products;
                cost.apical_rows += p;
            }
        }
        return cost;
    }

private:
    static constexpr std::size_t slots = MaxCols + 1;
    struct Curve {
        float admission = 0.f, stability = 0.f, utility = 0.f, start = 0.f;
        std::uint32_t idle = 0, confirmations = 0, progress = 0, age = 0;
        Phase phase = Phase::stable;
    };
    struct alignas(64) Column {
        alignas(64) std::array<float, 3 * MaxWidth * MaxWidth> x_proj{}, h_proj{};
        alignas(64) std::array<float, 3 * MaxWidth * MaxInner> ff{};
        std::array<float, 3 * MaxWidth> x_bias{}, h_bias{};
        std::array<float, 2 * MaxHeads> gates_bias{};
        std::array<Vector, 4> conv{};
        Vector norm{}, ff_norm{}, hidden{};
        std::array<Vector, 3> history{};
        std::array<float, MaxHeads * MaxHeadDim * MaxHeadDim> matrix{};
        Curve life;
        std::uint64_t macs = 0, generation = 0;
        float apical_scale = 0.f;
        std::uint8_t kind = 0, head = 0;
        bool alive = false;
    };
    struct alignas(64) CanonicalWeights {
        alignas(64) std::array<float, 3 * MaxWidth * MaxWidth> qkv{}, delta_out{};
        Vector gru_norm{}, mem_scale{};
        float gru_gate = 0.f, delta_gate = 0.f;
        bool gru_active = false, delta_active = false;
    };
    struct CanonicalBank {
        std::array<CanonicalWeights, MaxCols> columns{};
        Vector out_norm{};
    };
    struct EmptyBank {};
    struct Edge {
        Vector gain{};
        std::array<float, 4> key{};
        Curve life;
        float multiplier = 1.f;
        float effective = 0.f, log_effective = 0.f;
        bool present = false, apical = false, delayed = false, nonzero_gain = false;
    };
    struct Row {
        std::array<std::uint8_t, slots> sources{};
        unsigned count = 0, products = 0;
    };

    std::array<Column, MaxCols> columns_{};
    [[no_unique_address]] std::conditional_t<CanonicalStorage, CanonicalBank, EmptyBank> canonical_weights_{};
    std::array<std::array<Edge, slots>, slots> edges_{};
    std::array<std::array<Row, 2>, slots> routes_{};
    std::array<std::array<float, slots>, slots> used_weight_{};
    std::array<bool, MaxCols> needed_{};
    std::array<float, 4 * MaxWidth> query_{};
    std::array<Vector, MaxCols> current_{}, previous_{};
    std::array<Vector, MaxCols> modulated_current_{};
    std::array<bool, MaxCols> modulated_ready_{}, delayed_source_{};
    Vector source_{}, raw_output_{}, output_{}, readout_scale_{}, readout_bias_{};
    TickCost tick_cost_{};
    OnlineConfig online_{};
    Counters counters_{};
    std::size_t cols_ = 0, width_ = 0, inner_ = 0, heads_ = 0, dim_ = 0;
    std::uint32_t novelty_ = 0;
    bool loaded_ = false, residual_ = false, modulatory_ = false, feedback_ = false, adapted_ = false;
    bool basal_prenorm_highway_ = false, canonical_ = false, final_out_norm_ = false;

    static bool fraction(float x) noexcept { return x >= 0.f && x <= 1.f; }
    static float retention(const Curve& c) noexcept {
        return c.stability / (c.stability + static_cast<float>(c.idle));
    }
    static Memory describe(const Curve& c, bool present) noexcept {
        return {c.stability > 0.f ? retention(c) : 0.f, c.stability, c.utility,
                c.admission, c.idle, c.phase, present};
    }

    Curve new_life(float admission, Phase phase = Phase::stable) const noexcept {
        Curve c;
        c.admission = admission;
        c.stability = static_cast<float>(online_.probation_ticks);
        c.phase = phase;
        return c;
    }

    void rescale_unobserved(Curve& curve, const OnlineConfig& config) const noexcept {
        if (curve.age == 0) curve.stability = static_cast<float>(config.probation_ticks);
    }

    bool load_column(const detail::Export& file, std::size_t d, bool gru_active, bool delta_active) noexcept {
        auto& c = columns_[d];
        const auto w = width_;
        const auto f = inner_;
        const auto get = [&file, d](const char* suffix, std::initializer_list<std::size_t> shape, float* out) {
            std::array<char, 80> name{};
            const auto size = std::snprintf(name.data(), name.size(), "columns.%zu.%s", d, suffix);
            return size > 0 && static_cast<std::size_t>(size) < name.size() &&
                   file.array(std::string_view{name.data(), static_cast<std::size_t>(size)}, "<f4", shape, out);
        };
        const auto matrix = [&get](const char* suffix, std::size_t rows, std::size_t cols, float* out) {
            if (!get(suffix, {rows, cols}, out)) return false;
            detail::pack_linear<MaxInner>(out, rows, cols);
            return true;
        };
        if (!get("ff_norm.weight", {w}, c.ff_norm.data()) || !matrix("ff.up.weight", 2 * f, w, c.ff.data()) ||
            !matrix("ff.down.weight", w, f, c.ff.data() + 2 * f * w)) return false;
        const auto load_conv = [&] {
            std::array<float, 4 * MaxWidth> conv{};
            if (!get("norm.weight", {w}, c.norm.data()) || !get("conv", {w, 4}, conv.data())) return false;
            for (std::size_t t = 0; t < 4; ++t)
                for (std::size_t i = 0; i < w; ++i) c.conv[t][i] = conv[i * 4 + t];
            return true;
        };
        const auto load_delta = [&](float* qkv, float* out) {
            return matrix("qkv.weight", 3 * w, w, qkv) &&
                   matrix("out.weight", w, w, out) &&
                   matrix("out_gate.weight", w, w, out + w * w) &&
                   matrix("gates.weight", 2 * heads_, w, out + 2 * w * w) &&
                   get("gates.bias", {2 * heads_}, c.gates_bias.data());
        };
        const auto load_gru = [&] {
            return matrix("gru.weight_ih_l0", 3 * w, w, c.x_proj.data()) &&
                   matrix("gru.weight_hh_l0", 3 * w, w, c.h_proj.data()) &&
                   get("gru.bias_ih_l0", {3 * w}, c.x_bias.data()) &&
                   get("gru.bias_hh_l0", {3 * w}, c.h_bias.data());
        };
        if constexpr (CanonicalStorage) {
            if (c.kind == 3) {
                auto& weights = canonical_weights_.columns[d];
                weights.gru_active = gru_active;
                weights.delta_active = delta_active;
                if (!get("gru_gate", {1}, &weights.gru_gate) || !get("delta_gate", {1}, &weights.delta_gate) ||
                    !fraction(weights.gru_gate) || !fraction(weights.delta_gate) ||
                    (!gru_active && weights.gru_gate != 0.f) || (!delta_active && weights.delta_gate != 0.f))
                    return false;
                return (!gru_active || (get("gru_norm.weight", {w}, weights.gru_norm.data()) && load_gru())) &&
                       (!delta_active || (get("mem_scale", {w}, weights.mem_scale.data()) && load_conv() &&
                                          load_delta(weights.qkv.data(), weights.delta_out.data())));
            }
        }
        return load_conv() && (c.kind == 1 ? load_delta(c.x_proj.data(), c.h_proj.data()) : load_gru());
    }

    void clear_column(std::size_t d) noexcept {
        auto& c = columns_[d];
        if (c.kind != 2) c.matrix.fill(0.f);
        if (c.kind != 1) c.hidden.fill(0.f);
        for (auto& tail : c.history) tail.fill(0.f);
        c.head = 0;
    }

    bool product(const Edge& e, std::size_t d) const noexcept {
        return e.effective > 0.f && e.nonzero_gain && (!e.apical || columns_[d].apical_scale != 0.f);
    }

    void rebuild() noexcept {
        needed_.fill(false);
        delayed_source_.fill(false);
        for (std::size_t d = 0; d <= cols_; ++d) {
            for (std::size_t s = 0; s <= cols_; ++s) {
                auto& e = edges_[d][s];
                const bool visible = e.present && (d == cols_ || columns_[d].alive) &&
                                     (s == cols_ || columns_[s].alive);
                if (basal_prenorm_highway_ && e.present && e.delayed)
                    delayed_source_[s] = true;
                e.effective = visible ? e.life.admission * (s == cols_ ? 1.f : columns_[s].life.admission) : 0.f;
                if (e.effective > 0.f) {
                    e.log_effective = std::log(std::max(1e-30f, e.effective));
                    if (d == cols_ && s < cols_ && product(e, d)) needed_[s] = true;
                }
            }
        }
        for (std::size_t span = 0; span < cols_; ++span)
            for (std::size_t d = 0; d < cols_; ++d)
                if (needed_[d])
                    for (std::size_t s = 0; s < cols_; ++s)
                        if (product(edges_[d][s], d)) needed_[s] = true;

        for (std::size_t d = 0; d <= cols_; ++d) {
            routes_[d] = {};
            if (d < cols_ && !needed_[d]) continue;
            for (std::size_t s = 0; s <= cols_; ++s) {
                const auto& e = edges_[d][s];
                if (e.effective == 0.f) continue;
                auto& row = routes_[d][e.apical];
                row.sources[row.count++] = static_cast<std::uint8_t>(s);
                row.products += product(e, d);
            }
        }
    }

    static void entmax(std::array<float, slots>& logits, unsigned count) noexcept {
        if (count == 1) {
            logits[0] = 1.f;
            return;
        }
        const float largest = *std::max_element(logits.begin(), logits.begin() + count);
        std::array<float, slots> sorted;
        sorted.fill(-std::numeric_limits<float>::infinity());
        for (unsigned i = 0; i < count; ++i) {
            logits[i] = .5f * std::max(-4.f, logits[i] - largest);
            sorted[i] = logits[i];
        }
        std::sort(sorted.begin(), sorted.end(), [](float a, float b) { return a > b; });
        float sum = 0.f, squares = 0.f, tau = -1.f;
        for (unsigned i = 0; i < count; ++i) {
            sum += sorted[i];
            squares += sorted[i] * sorted[i];
            const auto k = static_cast<float>(i + 1);
            const float mean = sum / k;
            const float delta = (1.f - squares) / k + mean * mean;
            const float boundary = mean - std::sqrt(std::max(delta, 1e-12f));
            if (sorted[i] <= boundary) break;
            tau = boundary;
        }
        for (unsigned i = 0; i < count; ++i) {
            const auto mass = std::max(0.f, logits[i] - tau);
            logits[i] = mass * mass;
        }
    }

    const Vector& modulated_current(std::size_t s) noexcept {
        if (!modulated_ready_[s]) {
            detail::rms(modulated_current_[s].data(), current_[s].data(), width_, 1e-6f);
            modulated_ready_[s] = true;
        }
        return modulated_current_[s];
    }

    const Vector& signal(std::size_t s, const Edge& edge) noexcept {
        if (s == cols_) return source_;
        if (edge.delayed) return previous_[s];
        return basal_prenorm_highway_ && edge.apical ? modulated_current(s) : current_[s];
    }

    bool mix(std::size_t d, bool apical, const std::array<float, 4>& query,
             Vector& dest) noexcept {
        const auto& row = routes_[d][apical];
        if (row.products == 0) return false;
        std::array<float, slots> mass{};
        if (row.count == 1) {
            mass[0] = 1.f;
        } else {
            tick_cost_.total_macs += 4 * row.count;
            for (unsigned i = 0; i < row.count; ++i) {
                const auto& e = edges_[d][row.sources[i]];
                mass[i] = detail::dot(query.data(), e.key.data(), 4) + e.log_effective;
            }
            entmax(mass, row.count);
        }
        bool used = false;
        for (unsigned i = 0; i < row.count; ++i) {
            const auto s = row.sources[i];
            const auto& e = edges_[d][s];
            if (mass[i] == 0.f || !product(e, d)) continue;
            const float weight = mass[i] * e.effective;
            const float scaled = weight * e.multiplier;
            const auto& x = signal(s, e);
            used_weight_[d][s] = weight;
            for (std::size_t j = 0; j < width_; ++j) dest[j] += x[j] * (scaled * e.gain[j]);
            ++tick_cost_.mixes;
            tick_cost_.total_macs += 2 * width_;
            used = true;
        }
        return used;
    }

    void forward(const float* x, bool episode_reset) noexcept {
        if (episode_reset) reset();
        if (basal_prenorm_highway_) modulated_ready_.fill(false);
        tick_cost_ = {};
        for (std::size_t d = 0; d <= cols_; ++d) used_weight_[d].fill(0.f);
        detail::rms(source_.data(), x, width_, 1e-6f);
        std::array<float, 4> q{};
        detail::linear(q.data(), query_.data(), source_.data(), 4, width_);
        if (canonical_) std::copy_n(x, width_, source_.data());
        tick_cost_.total_macs += 4 * width_;
        for (std::size_t d = 0; d < cols_; ++d) {
            if (!needed_[d]) continue;
            Vector u{};
            mix(d, false, q, u);
            if (routes_[d][true].products != 0) {
                Vector apical{};
                if (mix(d, true, q, apical)) {
                    if (!canonical_) detail::rms(apical.data(), apical.data(), width_, 1.f);
                    const auto scale = columns_[d].apical_scale;
                    for (std::size_t j = 0; j < width_; ++j) u[j] += scale * apical[j];
                    ++tick_cost_.apical_rows;
                }
            }
            run_column(d, u);
            ++tick_cost_.columns;
            tick_cost_.column_macs += columns_[d].macs;
            tick_cost_.total_macs += columns_[d].macs;
        }
        raw_output_.fill(0.f);
        mix(cols_, false, q, raw_output_);
        if constexpr (CanonicalStorage) {
            if (final_out_norm_)
                detail::rms(raw_output_.data(), raw_output_.data(), width_, 1e-6f, canonical_weights_.out_norm.data());
        }
        for (std::size_t j = 0; j < width_; ++j) {
            if (residual_) raw_output_[j] += x[j];
            output_[j] = adapted_ ? raw_output_[j] * readout_scale_[j] + readout_bias_[j] : raw_output_[j];
        }
    }

    void convolution(Column& c, const Vector& u, Vector& z) noexcept {
        Vector normalized{};
        const auto w = width_;
        detail::rms(normalized.data(), u.data(), w, 1e-6f, c.norm.data());
        const auto& a = c.history[c.head];
        const auto& b = c.history[(c.head + 1) % 3];
        const auto& e = c.history[(c.head + 2) % 3];
        for (std::size_t j = 0; j < w; ++j) {
            z[j] = ((a[j] * c.conv[0][j] + b[j] * c.conv[1][j]) +
                    e[j] * c.conv[2][j]) + normalized[j] * c.conv[3][j];
        }
        c.history[c.head] = normalized;
        c.head = (c.head + 1) % 3;
    }

    void run_column(std::size_t d, Vector& u) noexcept {
        auto& c = columns_[d];
        Vector normalized{}, z{};
        const auto w = width_;
        if (c.kind == 3) {
            if constexpr (CanonicalStorage) {
                const auto& weights = canonical_weights_.columns[d];
                if (weights.gru_active) {
                    detail::rms(z.data(), u.data(), w, 1e-6f, weights.gru_norm.data());
                    gru(c, z, u, weights.gru_gate);
                }
                if (weights.delta_active) {
                    convolution(c, u, z);
                    delta(c, z, u, weights.qkv.data(), weights.delta_out.data(), &weights);
                }
            }
        } else {
            convolution(c, u, z);
            if (c.kind == 1) delta(c, z, u, c.x_proj.data(), c.h_proj.data());
            else gru(c, z, u);
        }
        detail::rms(normalized.data(), u.data(), w, 1e-6f, c.ff_norm.data());
        std::array<float, 2 * MaxInner> hidden{};
        detail::linear(hidden.data(), c.ff.data(), normalized.data(), 2 * inner_, w);
        for (std::size_t j = 0; j < inner_; ++j) hidden[j] *= detail::silu(hidden[inner_ + j]);
        detail::linear(z.data(), c.ff.data() + 2 * inner_ * w, hidden.data(), w, inner_);
        for (std::size_t j = 0; j < w; ++j) u[j] += z[j];
        if (basal_prenorm_highway_) current_[d] = u;
        else detail::rms(current_[d].data(), u.data(), w, 1e-6f);
    }

    void delta(Column& c, const Vector& z, Vector& u, const float* qkv_weight, const float* out_weight,
               const CanonicalWeights* weights = nullptr) noexcept {
        const auto w = width_;
        std::array<float, 3 * MaxWidth> qkv{};
        std::array<float, 2 * MaxHeads> gates{};
        Vector read{}, gate{}, out{};
        detail::linear(qkv.data(), qkv_weight, z.data(), 3 * w, w);
        detail::linear(gates.data(), out_weight + 2 * w * w, z.data(), 2 * heads_, w,
                       c.gates_bias.data());
        for (std::size_t h = 0; h < heads_; ++h) {
            auto* q = qkv.data() + h * dim_;
            auto* k = q + w;
            const auto* v = k + w;
            auto* memory = c.matrix.data() + h * dim_ * dim_;
            const float qn = 1.f / std::max(1e-6f, std::sqrt(detail::dot(q, q, dim_)));
            const float kn = 1.f / std::max(1e-6f, std::sqrt(detail::dot(k, k, dim_)));
            const float alpha = detail::sigmoid(gates[h * 2]), beta = detail::sigmoid(gates[h * 2 + 1]);
            std::array<float, MaxHeadDim> error{};
            for (std::size_t j = 0; j < dim_; ++j) {
                q[j] = q[j] * qn;
                k[j] = k[j] * kn;
            }
            for (std::size_t row = 0; row < dim_; ++row)
                error[row] = v[row] - alpha * detail::dot(memory + row * dim_, k, dim_);
            const float inverse = 1.f / std::sqrt(1.f + detail::dot(error.data(), error.data(), dim_) *
                                                       (1.f / static_cast<float>(4 * dim_)));
            const float damping = beta * inverse;
            for (std::size_t row = 0; row < dim_; ++row) {
                auto* m = memory + row * dim_;
                const float update = damping * error[row];
                for (std::size_t j = 0; j < dim_; ++j) m[j] = alpha * m[j] + update * k[j];
                read[h * dim_ + row] = detail::dot(m, q, dim_);
            }
            auto* head_read = read.data() + h * dim_;
            detail::rms(head_read, head_read, dim_, 1.f);
        }
        detail::linear(gate.data(), out_weight + w * w, z.data(), w, w);
        for (std::size_t j = 0; j < w; ++j) read[j] *= detail::silu(gate[j]);
        detail::linear(out.data(), out_weight, read.data(), w, w);
        if (weights != nullptr) {
            for (std::size_t j = 0; j < w; ++j) u[j] += weights->delta_gate * (weights->mem_scale[j] * out[j]);
        } else {
            for (std::size_t j = 0; j < w; ++j) u[j] += out[j];
        }
    }

    void gru(Column& c, const Vector& z, Vector& u, float gate = 1.f) noexcept {
        const auto w = width_;
        std::array<float, 3 * MaxWidth> x{}, h{};
        detail::linear(x.data(), c.x_proj.data(), z.data(), 3 * w, w, c.x_bias.data());
        detail::linear(h.data(), c.h_proj.data(), c.hidden.data(), 3 * w, w, c.h_bias.data());
        for (std::size_t j = 0; j < w; ++j) {
            const auto r = detail::sigmoid(x[j] + h[j]);
            const auto keep = detail::sigmoid(x[w + j] + h[w + j]);
            const auto proposal = std::tanh(x[2 * w + j] + r * h[2 * w + j]);
            c.hidden[j] = proposal + keep * (c.hidden[j] - proposal);
            u[j] += gate * c.hidden[j];
        }
    }

    void save_previous() noexcept {
        // needed_ can change only after a learning tick. Newly loaded routes
        // always start with zero previous and zero carry.
        for (std::size_t d = 0; d < cols_; ++d) {
            if (!needed_[d]) continue;
            if (!basal_prenorm_highway_) previous_[d] = current_[d];
            else if (delayed_source_[d]) previous_[d] = modulated_current(d);
        }
    }

    void init_birth_edge(std::size_t s, std::size_t d) noexcept {
        auto& e = edges_[d][s];
        e.present = true;
        e.apical = false;
        e.delayed = false;
        e.life = new_life(0.f, Phase::ramp);
        e.multiplier = 1.f;
        e.gain.fill(1.f);
        e.nonzero_gain = true;
    }

    static void increment(std::uint32_t& count) noexcept {
        if (count != std::numeric_limits<std::uint32_t>::max()) ++count;
    }

    void observe(Curve& c, float utility) noexcept {
        increment(c.age);
        c.utility = .9375f * c.utility + .0625f * utility;
        if (utility < online_.utility_floor) c.confirmations = 0;
        else increment(c.confirmations);
        if (c.confirmations < online_.confirmations) {
            increment(c.idle);
            return;
        }
        if (c.idle >= online_.spacing_ticks) {
            const float gap = 1.f - retention(c);
            const float s = std::max(static_cast<float>(online_.consolidated_ticks),
                                     c.stability * (1.f + 3.f * gap * gap));
            c.stability = std::min(s, static_cast<float>(online_.maximum_stability));
            ++counters_.consolidations;
        }
        c.idle = 0;
    }

    bool expired(const Curve& c) const noexcept {
        const float threshold = c.stability >= static_cast<float>(online_.consolidated_ticks) ? .10f : .15f;
        return c.phase == Phase::stable && c.age > online_.confirmations &&
               retention(c) < threshold && c.utility < online_.utility_floor;
    }

    static void fade(Curve& c) noexcept {
        c.start = c.admission;
        c.progress = 0;
        c.phase = Phase::fade;
    }

    bool envelope(Curve& c) noexcept {
        if (c.phase != Phase::ramp && c.phase != Phase::fade) return false;
        const auto ticks = c.phase == Phase::ramp ? online_.ramp_ticks : online_.fade_ticks;
        // Capping progress also permits reconfiguration during an envelope.
        increment(c.progress);
        const float t = static_cast<float>(std::min(c.progress, ticks)) / static_cast<float>(ticks);
        const float smooth = (t * t) * (3.f - 2.f * t);
        c.admission = c.phase == Phase::ramp ? smooth : c.start * (1.f - smooth);
        if (c.progress >= ticks) {
            c.admission = c.phase == Phase::ramp ? 1.f : 0.f;
            c.phase = c.phase == Phase::ramp ? Phase::stable : Phase::zero;
        }
        return true;
    }

    bool route_survives(std::size_t skip_column, std::size_t skip_s, std::size_t skip_d) const noexcept {
        std::array<bool, MaxCols> reached{};
        for (std::size_t i = 0; i <= cols_; ++i) {
            for (std::size_t d = 0; d <= cols_; ++d) {
                if (d == skip_column || (d < cols_ && (!columns_[d].alive ||
                    columns_[d].life.phase != Phase::stable || columns_[d].life.admission == 0.f))) continue;
                for (std::size_t s = 0; s <= cols_; ++s) {
                    if (s == skip_column || (s == skip_s && d == skip_d) ||
                        (s < cols_ && !reached[s])) continue;
                    const auto& e = edges_[d][s];
                    if (!product(e, d) || e.life.phase != Phase::stable) continue;
                    if (d == cols_) return true;
                    reached[d] = true;
                }
            }
        }
        return false;
    }

    void learn(const float* target) noexcept {
        Vector error{};
        for (std::size_t j = 0; j < width_; ++j) error[j] = std::clamp(target[j] - output_[j], -8.f, 8.f);
        std::array<float, MaxCols> utility{}, cost{};
        bool changed = false;
        for (std::size_t d = 0; d <= cols_; ++d) {
            for (std::size_t s = 0; s <= cols_; ++s) {
                auto& e = edges_[d][s];
                if (!e.present) continue;
                const float strength = used_weight_[d][s];
                float value = 0.f;
                if (strength != 0.f) {
                    const auto& x = signal(s, e);
                    const float local = d == cols_ ? 1.f : .1f;
                    const float sign = e.apical ? columns_[d].apical_scale : 1.f;
                    float power = 0.f, update = 0.f;
                    for (std::size_t j = 0; j < width_; ++j) {
                        const float feature = ((strength * e.gain[j]) * x[j]) * sign;
                        const float derivative = d == cols_ ? feature * readout_scale_[j] : feature;
                        power += derivative * derivative;
                        update += error[j] * derivative;
                    }
                    value = std::abs(e.multiplier) * std::sqrt(power / static_cast<float>(width_));
                    e.multiplier = std::clamp(e.multiplier + (online_.synaptic_rate * local) * update /
                        (1.f + power), .25f, 2.f);
                }
                if (s < cols_) utility[s] += value;
                if ((d == cols_ || needed_[d]) && product(e, d)) {
                    const float bytes = edge_bytes(e);
                    if (s < cols_) cost[s] += bytes;
                    if (d < cols_ && d != s) cost[d] += bytes;
                }
                if (online_.lifecycle && e.life.phase == Phase::stable)
                    observe(e.life, value / (edge_bytes(e) / static_cast<float>(12 * width_)));
            }
        }

        for (std::size_t j = 0; j < width_; ++j) {
            const float x = raw_output_[j];
            const float step_size = online_.readout_rate * error[j] / (1.f + x * x);
            readout_scale_[j] = std::clamp(readout_scale_[j] + step_size * x, -4.f, 4.f);
            readout_bias_[j] = std::clamp(readout_bias_[j] + step_size, -8.f, 8.f);
        }
        adapted_ = adapted_ || online_.readout_rate > 0.f;

        if (!online_.lifecycle) return;
        for (std::size_t d = 0; d < cols_; ++d) {
            auto& col = columns_[d];
            if (col.alive && col.life.phase == Phase::stable)
                observe(col.life, utility[d] * static_cast<float>(columns_[0].macs) /
                    (static_cast<float>(col.macs) + cost[d]));
        }

        // Retire at most one qualified victim per tick. Reserve an IN-OUT
        // route against the combined effect of previous pending fades.
        float worst = std::numeric_limits<float>::infinity();
        Curve* victim = nullptr;
        for (std::size_t d = 0; d < cols_; ++d) {
            auto& col = columns_[d];
            if (col.alive && expired(col.life) && col.life.utility < worst &&
                route_survives(d, slots, slots)) {
                worst = col.life.utility;
                victim = &col.life;
            }
        }
        for (std::size_t d = 0; d <= cols_; ++d) {
            for (std::size_t s = 0; s <= cols_; ++s) {
                auto& e = edges_[d][s];
                if (e.present && expired(e.life) && e.life.utility < worst && route_survives(slots, s, d)) {
                    worst = e.life.utility;
                    victim = &e.life;
                }
            }
        }
        if (victim != nullptr) fade(*victim);

        for (std::size_t d = 0; d <= cols_; ++d) {
            for (std::size_t s = 0; s <= cols_; ++s) {
                auto& e = edges_[d][s];
                if (!e.present) continue;
                if (e.life.phase == Phase::zero) remove_edge(e);
                else if (!envelope(e.life)) continue;
                changed = true;
            }
        }
        for (std::size_t d = 0; d < cols_; ++d) {
            auto& col = columns_[d];
            if (!col.alive) continue;
            if (col.life.phase == Phase::zero) {
                col.alive = false;
                previous_[d].fill(0.f);
                current_[d].fill(0.f);
                clear_column(d);
                for (std::size_t s = 0; s <= cols_; ++s) {
                    remove_edge(edges_[s][d]);
                    remove_edge(edges_[d][s]);
                }
                ++counters_.column_deaths;
            } else if (!envelope(col.life)) continue;
            changed = true;
        }
        if (changed) rebuild();
        if (online_.automatic_recruitment) {
            const float error_rms = std::sqrt(detail::dot(error.data(), error.data(), width_) /
                                               static_cast<float>(width_));
            if (error_rms < online_.novelty_error) novelty_ = 0;
            else increment(novelty_);
            if (novelty_ >= online_.novelty_ticks) {
                std::size_t child = cols_;
                for (std::size_t d = 0; d < cols_; ++d)
                    if (!columns_[d].alive && (child == cols_ || columns_[d].macs < columns_[child].macs))
                        child = d;
                if (recruit(child)) novelty_ = 0;
            }
        }
    }

    float edge_bytes(const Edge& e) const noexcept {
        return static_cast<float>((e.apical ? 16 : 12) * width_);
    }

    void remove_edge(Edge& e) noexcept {
        if (!e.present) return;
        e.present = false;
        e.life.admission = 0.f;
        e.life.phase = Phase::zero;
        ++counters_.edge_deaths;
    }
};

}  // namespace neurograph

