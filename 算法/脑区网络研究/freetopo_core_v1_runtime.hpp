#ifndef FREETOPO_CORE_V1_RUNTIME_HPP
#define FREETOPO_CORE_V1_RUNTIME_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace freetopo {

inline constexpr int event_size = 32, sensor_size = 18, input_size = event_size + sensor_size;
inline constexpr int classes = 16, streams = 10;
using Frame = std::array<float, input_size>;
using Physical = std::array<float, 3>; // Multiply by {40 cm, .6, 8 deg}.
using Logits = std::array<float, classes>;

namespace detail {

inline constexpr int capacity = 20, width = 40, filter = 24;
inline constexpr int ssm = 64, rank = 4, attention = 20, window = 33;
using Features = std::array<float, width>;
using Event = std::array<float, event_size>;

class Reader {
    std::ifstream file_;

public:
    Reader(const std::filesystem::path& path, std::string_view magic)
        : file_(path, std::ios::binary) {
        for (char value : magic) {
            if (byte() != static_cast<unsigned char>(value)) {
                throw std::runtime_error("wrong binary file type");
            }
        }
    }

    std::uint8_t byte() {
        const int ch = file_.get();
        if (ch == std::ifstream::traits_type::eof()) {
            throw std::runtime_error("missing or truncated binary file");
        }
        return static_cast<std::uint8_t>(ch);
    }

    std::uint32_t number() {
        std::uint32_t result = 0;
        for (int shift = 0; shift < 32; shift += 8) {
            result |= static_cast<std::uint32_t>(byte()) << shift;
        }
        return result;
    }

    float floating() {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        const float value = std::bit_cast<float>(number());
        if (!std::isfinite(value)) {
            throw std::runtime_error("non-finite binary value");
        }
        return value;
    }

    std::vector<float> floats(std::size_t length) {
        std::vector<float> result(length);
        for (float& value : result) value = floating();
        return result;
    }

    std::vector<std::uint32_t> indices(std::size_t length) {
        std::vector<std::uint32_t> result(length);
        for (auto& value : result) value = number();
        return result;
    }

    void finish() {
        if (file_.peek() != std::ifstream::traits_type::eof()) {
            throw std::runtime_error("unexpected trailing bytes");
        }
    }
};

inline float dot(const float* a, const float* b, int count) noexcept {
    float sum = 0;
    for (int j = 0; j < count; ++j) sum += a[j] * b[j];
    return sum;
}

inline float sigmoid(float x) noexcept {
    return 1.f / (1.f + std::exp(-x));
}

struct Layer {
    std::vector<float> weight, bias;

    void load(Reader& reader, int in, int out) {
        weight = reader.floats(in * out);
        bias = reader.floats(out);
    }

    template<std::size_t In, std::size_t Out>
    std::array<float, Out> run(const std::array<float, In>& x) const noexcept {
        std::array<float, Out> y;
        for (std::size_t i = 0; i < Out; ++i) {
            y[i] = dot(weight.data() + i * In, x.data(), In) + bias[i];
        }
        return y;
    }
};

} // namespace detail

enum class Kind : std::uint32_t { core = 0, mamba = 1, transformer = 2 };

// Owns immutable loaded weights. Construct off the real-time thread. A model
// may serve several independent Runtime instances and must outlive them.
class Model {
    friend class Runtime;
    Kind kind_{};
    std::uint32_t stage_{}, columns_{};
    bool fast_skip_{};
    float threshold_{};
    std::vector<float> gate_, poles_, classifier_, classifier_bias_;
    detail::Layer p1_, p2_, p3_;
    std::vector<float> proto_, mix_, input_, input_bias_, edges_;
    std::vector<std::uint32_t> group_, offsets_, indices_;
    detail::Layer drive_, output_, kv_, projection_;
    std::vector<float> rate_, prompt_, recency_;

    void load_core(detail::Reader& reader) {
        using namespace detail;
        if (columns_ < 2 || columns_ > capacity || stage_ > 2) {
            throw std::runtime_error("invalid column count or stage");
        }
        proto_ = reader.floats(capacity * event_size);
        group_ = reader.indices(capacity);
        std::array<int, 4> group_counts{};
        for (std::uint32_t i = 0; i < capacity; ++i) {
            const auto group = group_[i];
            if (group > 3 || (i >= columns_ && group <= stage_) || (i < columns_ && group == 3)) {
                throw std::runtime_error("invalid prototype group");
            }
            ++group_counts[group];
        }
        for (std::uint32_t g = 0; g <= stage_; ++g) {
            if (group_counts[g] < 2) throw std::runtime_error("group cannot supply Top-2");
        }
        mix_ = reader.floats(streams * capacity);
        input_ = reader.floats(columns_ * width * event_size);
        input_bias_ = reader.floats(columns_ * width);
        offsets_ = reader.indices(columns_ * width + 1);
        if (offsets_.front() != 0 || offsets_.back() > columns_ * width * width ||
            !std::is_sorted(offsets_.begin(), offsets_.end())) {
            throw std::runtime_error("invalid CSR offsets");
        }
        indices_ = reader.indices(offsets_.back());
        for (std::size_t row = 0; row + 1 < offsets_.size(); ++row) {
            for (auto p = offsets_[row]; p < offsets_[row + 1]; ++p) {
                if (indices_[p] >= width || (p > offsets_[row] && indices_[p - 1] >= indices_[p])) {
                    throw std::runtime_error("invalid CSR indices");
                }
            }
        }
        edges_ = reader.floats(indices_.size());
    }

public:
    explicit Model(const std::filesystem::path& path) {
        using namespace detail;
        Reader reader(path, std::string_view("FTCORE1\0", 8));
        const auto version = reader.number();
        const auto kind = reader.number();
        stage_ = reader.number();
        columns_ = reader.number();
        const auto skip = reader.number();
        if (version != 1 || kind > 2 || skip > 1 || (kind && (stage_ || columns_))) {
            throw std::runtime_error("unsupported model metadata");
        }
        kind_ = static_cast<Kind>(kind);
        fast_skip_ = skip == 1;
        gate_ = reader.floats(event_size);
        threshold_ = reader.floating();
        poles_ = reader.floats(filter);
        for (float pole : poles_) {
            if (pole < 0 || pole >= 1) throw std::runtime_error("invalid IIR pole");
        }
        p1_.load(reader, sensor_size, filter);
        p2_.load(reader, filter * 2, filter);
        p3_.load(reader, filter, 3);
        classifier_ = reader.floats(streams * classes * width);
        classifier_bias_ = reader.floats(streams * classes);
        switch (kind_) {
        case Kind::core: load_core(reader); break;
        case Kind::mamba:
            drive_.load(reader, event_size, 2 * ssm + 2 * rank);
            output_.load(reader, ssm, width);
            rate_ = reader.floats(ssm * rank);
            for (float rate : rate_) {
                if (rate <= 0 || rate > 3) throw std::runtime_error("invalid SSM rate");
            }
            break;
        case Kind::transformer:
            kv_.load(reader, event_size, 2 * attention);
            prompt_ = reader.floats(streams * attention);
            recency_ = reader.floats(2);
            projection_.load(reader, attention, width);
            break;
        }
        reader.finish();
    }

    Kind kind() const noexcept { return kind_; }
    std::uint32_t stage() const noexcept { return stage_; }
    std::uint32_t columns() const noexcept { return columns_; }
};

// step() and valid read() calls allocate no dynamic memory. Submit finite,
// calibrated model inputs at 20 Hz. reset() discards all history. Load a new
// Model between episodes to switch stages. The runtime owns no sensor I/O.
class Runtime {
    const Model& model_;
    std::array<float, detail::filter> filter_state_{};
    std::array<detail::Features, detail::capacity> columns_{};
    std::array<float, detail::ssm * detail::rank> ssm_state_{};
    std::array<float, detail::rank> selector_{};
    std::array<std::array<float, 2 * detail::attention>, detail::window> cache_{};
    std::array<std::uint64_t, detail::window> time_{};
    std::uint64_t tick_{};
    std::size_t cursor_{};

    void update_core(const detail::Event& x, float strength) noexcept {
        using namespace detail;
        constexpr std::array<float, 4> penalties{0.f, -.065f, -.13f, -1e9f};
        std::array<float, capacity> scores;
        int best = 0;
        for (int c = 0; c < capacity; ++c) {
            const auto g = model_.group_[c];
            const float score = dot(model_.proto_.data() + c * event_size, x.data(), event_size);
            scores[c] = g <= model_.stage_ ? score + penalties[g] : -1e9f;
            if (scores[c] > scores[best]) best = c;
        }
        int second = -1;
        for (int c = 0; c < capacity; ++c) {
            if (c != best && model_.group_[c] == model_.group_[best] &&
                (second < 0 || scores[c] > scores[second])) second = c;
        }
        for (int c : {best, second}) {
            Features z;
            for (int j = 0; j < width; ++j) {
                const int row = c * width + j;
                z[j] = dot(model_.input_.data() + row * event_size, x.data(), event_size)
                       + model_.input_bias_[row];
            }
            const float inv = 1.f / std::sqrt(dot(z.data(), z.data(), width) / width + 1e-4f);
            Features norm;
            for (int j = 0; j < width; ++j) norm[j] = z[j] * inv;
            for (int j = 0; j < width; ++j) {
                const int row = c * width + j;
                float residual = 0;
                for (auto p = model_.offsets_[row]; p < model_.offsets_[row + 1]; ++p) {
                    residual += model_.edges_[p] * norm[model_.indices_[p]];
                }
                auto& state = columns_[c][j];
                state = (1 - strength) * state + strength * std::tanh(z[j] + residual);
            }
        }
    }

    void update_mamba(const detail::Event& x, float strength) noexcept {
        using namespace detail;
        const auto z = model_.drive_.run<event_size, 2 * ssm + 2 * rank>(x);
        for (int r = 0; r < rank; ++r) selector_[r] = z[2 * ssm + rank + r];
        for (int j = 0; j < ssm; ++j) {
            const float dt = strength * (.13f + .87f * sigmoid(z[ssm + j]));
            const float u = std::tanh(z[j]);
            for (int r = 0; r < rank; ++r) {
                const int idx = j * rank + r;
                const float a = std::exp(-model_.rate_[idx] * dt);
                ssm_state_[idx] = a * ssm_state_[idx] + (1 - a) * z[2 * ssm + r] * u;
            }
        }
    }

    detail::Features attention_read(std::uint32_t query) const noexcept {
        using namespace detail;
        constexpr int head = attention / 2;
        const float* prompt = model_.prompt_.data() + query * attention;
        std::array<float, attention> context;
        for (int h = 0; h < 2; ++h) {
            const int begin = h * head;
            std::array<float, window> score, factor;
            float largest = -1e9f;
            for (int i = 0; i < window; ++i) {
                const float age = static_cast<float>(tick_ - time_[i]);
                const float raw = dot(prompt + begin, cache_[i].data() + begin, head) / std::sqrt(float(head))
                                - model_.recency_[h] * std::log1p(age);
                score[i] = time_[i] ? raw : -1e9f;
                largest = std::max(largest, score[i]);
            }
            float sum = 0;
            for (int i = 0; i < window; ++i) {
                factor[i] = time_[i] ? std::exp(score[i] - largest) : 0.f;
                sum += factor[i];
            }
            sum = sum > 0 ? sum : 1.f;
            for (int j = begin; j < begin + head; ++j) {
                float val = 0;
                for (int i = 0; i < window; ++i) val += (factor[i] / sum) * cache_[i][attention + j];
                context[j] = prompt[j] + val;
            }
        }
        auto feature = model_.projection_.run<attention, width>(context);
        for (float& x : feature) x = std::tanh(x);
        return feature;
    }

public:
    explicit Runtime(const Model& model) noexcept : model_(model) {}

    void reset() noexcept {
        filter_state_ = {};
        columns_ = {};
        ssm_state_ = {};
        selector_ = {};
        cache_ = {};
        time_ = {};
        tick_ = 0;
        cursor_ = 0;
    }

    // Returns the inferred event wake decision. Continuous state is updated
    // on every tick, including ticks whose event branch sleeps.
    bool step(const Frame& frame, Physical& physical) noexcept {
        using namespace detail;
        ++tick_;
        std::array<float, sensor_size> x;
        std::copy_n(frame.begin() + event_size, sensor_size, x.begin());
        const auto z = model_.p1_.run<sensor_size, filter>(x);
        std::array<float, 2 * filter> joined;
        for (int j = 0; j < filter; ++j) {
            const float feature = std::tanh(z[j]);
            const float pole = model_.poles_[j];
            filter_state_[j] = pole * filter_state_[j] + (1 - pole) * feature;
            joined[j] = model_.fast_skip_ ? feature : 0.f;
            joined[j + filter] = filter_state_[j];
        }
        auto hidden = model_.p2_.run<2 * filter, filter>(joined);
        for (float& item : hidden) item = std::tanh(item);
        physical = model_.p3_.run<filter, 3>(hidden);
        physical[1] = std::clamp(physical[1], 0.f, 1.f);
        const float square = dot(frame.data(), frame.data(), event_size);
        const float energy = std::sqrt(std::max(square, 1e-12f))
                             + dot(frame.data(), model_.gate_.data(), event_size);
        if (energy <= model_.threshold_) return false;
        Event e;
        const float inv = (1.f / std::sqrt(square / event_size + 1e-4f)) / std::sqrt(float(event_size));
        for (int j = 0; j < event_size; ++j) e[j] = frame[j] * inv;
        const float strength = .68f + .19f * sigmoid(8.f * (energy - model_.threshold_));
        switch (model_.kind_) {
        case Kind::core: update_core(e, strength); break;
        case Kind::mamba: update_mamba(e, strength); break;
        case Kind::transformer:
            cache_[cursor_] = model_.kv_.run<event_size, 2 * attention>(e);
            time_[cursor_] = tick_;
            cursor_ = (cursor_ + 1) % window;
            break;
        }
        return true;
    }

    // Read one or more stream IDs. The output span must match the query span.
    // No query state is written to the recurrent state or attention cache.
    void read(std::span<const std::uint32_t> query, std::span<Logits> out) const {
        using namespace detail;
        if (query.size() != out.size()) throw std::invalid_argument("mismatched query and output sizes");
        if (query.empty()) return;
        Features ssm_feature{};
        if (model_.kind_ == Kind::mamba) {
            std::array<float, ssm> reduced;
            for (int j = 0; j < ssm; ++j) reduced[j] = dot(ssm_state_.data() + j * rank, selector_.data(), rank);
            ssm_feature = model_.output_.run<ssm, width>(reduced);
            for (float& x : ssm_feature) x = std::tanh(x);
        }
        for (std::size_t i = 0; i < query.size(); ++i) {
            const auto q = query[i];
            if (q >= streams) throw std::out_of_range("invalid query ID");
            Features feature{};
            switch (model_.kind_) {
            case Kind::core:
                for (int c = 0; c < capacity; ++c) {
                    const float a = model_.mix_[q * capacity + c];
                    for (int j = 0; j < width; ++j) feature[j] += a * columns_[c][j];
                }
                break;
            case Kind::mamba: feature = ssm_feature; break;
            case Kind::transformer: feature = attention_read(q); break;
            }
            for (int j = 0; j < classes; ++j) {
                const int row = q * classes + j;
                out[i][j] = dot(model_.classifier_.data() + row * width, feature.data(), width)
                            + model_.classifier_bias_[row];
            }
        }
    }
};

} // namespace freetopo

#endif
