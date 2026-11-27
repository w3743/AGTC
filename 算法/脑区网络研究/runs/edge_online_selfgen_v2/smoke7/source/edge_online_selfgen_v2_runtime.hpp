#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace edge_online {

constexpr int inputs = 40, classes = 16, outputs = 19, heads = 35;
constexpr int basis_width = inputs + 2;
constexpr int width = 48, base = 16, capacity = 24, active = 3;
constexpr int local_width = 2;
constexpr int intra = 192, inter = 48, ssm = 64, ssm_rank = 21;
constexpr int embed = 40, attn = 4, hidden = 24, window = 520;
constexpr int event_width = 12, shared_macs = 4 * event_width + classes * event_width + 9;
constexpr int sparse_kernel = active * (width * basis_width + basis_width + intra + inter + 5 * width);
constexpr int macs[] = {
    (base + 3) * basis_width + sparse_kernel + local_width * (basis_width + 4)
        + width * (outputs + 3) + shared_macs + 3 * (8 + 5),
    base * basis_width + sparse_kernel + width * (outputs + 3) + shared_macs,
    ssm_rank * basis_width + 3 * ssm_rank * ssm + 4 * ssm + width * ssm
        + width * (outputs + 3) + shared_macs,
    embed * basis_width + 4 * attn * embed + 2 * embed * hidden + 2 * attn * window
        + embed * (outputs + 3) + shared_macs
};

template<int N> using Vec = std::array<float, N>;
using Frame = Vec<inputs>;
using Basis = Vec<basis_width>;
using Result = Vec<outputs>;
using State = Vec<width>;

enum class Kind : std::uint32_t { edge, sparse, mamba, transformer };

struct Feedback {
    int memory = -1;
    float offset = 0;
    float slip = 0;
    float risk = 0;
    bool physical = false;
};

inline float sigmoid(float x) noexcept {
    return 1.f / (1.f + std::exp(-x));
}

inline float dot(const float* a, const float* b, int count) noexcept {
    float sum = 0;
    for (int j = 0; j < count; ++j) sum += a[j] * b[j];
    return sum;
}

#include "edge_online_selfgen_v2_learner.hpp"

template<int Rows, int Cols> struct Linear {
    std::array<Vec<Cols>, Rows> w{};
    Vec<Rows> b{};

    Vec<Rows> operator()(const Vec<Cols>& x) const noexcept {
        Vec<Rows> y;
        for (int i = 0; i < Rows; ++i) y[i] = dot(w[i].data(), x.data(), Cols) + b[i];
        return y;
    }
};

class Reader {
    std::ifstream file;

public:
    explicit Reader(const std::filesystem::path& path) : file(path, std::ios::binary) {
        for (char value : std::string_view("EONSG007")) {
            if (byte() != static_cast<unsigned char>(value)) throw std::runtime_error("bad weight magic");
        }
    }

    unsigned byte() {
        const int value = file.get();
        if (value == EOF) throw std::runtime_error("truncated weights");
        return static_cast<unsigned>(value);
    }

    std::uint32_t word() {
        std::uint32_t value = 0;
        for (int shift = 0; shift < 32; shift += 8) value |= byte() << shift;
        return value;
    }

    int index(int count) {
        const auto value = word();
        if (value >= static_cast<unsigned>(count)) throw std::runtime_error("weight index out of range");
        return static_cast<int>(value);
    }

    float number() {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        const float value = std::bit_cast<float>(word());
        if (!std::isfinite(value)) throw std::runtime_error("non-finite weight");
        return value;
    }

    template<std::size_t N> void fill(std::array<float, N>& v) {
        for (float& x : v) x = number();
    }

    template<int R, int C> void fill(Linear<R, C>& layer) {
        for (auto& row : layer.w) fill(row);
        fill(layer.b);
    }

    void finish() {
        if (file.peek() != EOF) throw std::runtime_error("trailing weight bytes");
    }
};

struct Edge {
    int column = 0;
    int source = 0;
    int dest = 0;
    float weight = 0;
};

struct Column {
    Linear<width, basis_width> projection;
    Basis gate{};
    float bias = 0, alpha = 0, retention = .5f, gate_floor = 0.f;
    std::array<Edge, intra> inside{};
    std::array<Edge, inter> between{};
};

struct SparseWeights {
    Linear<capacity, basis_width> route;
    std::array<Column, base> columns{};
};

struct LocalColumn {
    Linear<local_width, basis_width> projection;
    Vec<local_width> state{};
    float retention = 0;
};

struct MambaWeights {
    Linear<ssm_rank, basis_width> stem;
    Linear<ssm, ssm_rank> input, time, gate;
    Linear<width, ssm> mix;
    Vec<ssm> alpha{};
};

struct TransformerWeights {
    Linear<embed, basis_width> stem;
    Linear<attn, embed> query, key, value;
    Linear<embed, attn> mix;
    Linear<hidden, embed> up;
    Linear<embed, hidden> down;
    Vec<2> age{};
    std::array<Vec<attn>, 2> address{};
    std::array<Vec<window>, 2> age_penalty{};
};

class Model {
    Kind kind_;
    SparseWeights sparse_;
    std::array<LocalColumn, capacity - base> recruited_{};
    MambaWeights mamba_;
    TransformerWeights transformer_;
    Linear<heads, width> head_;
    std::array<AdaptiveReadout, 3> adaptive_{};
    EventEligibility event_{};
    std::array<State, base> state_{};
    std::array<State, base> normalized_{};
    std::array<double, width> summed_{};
    State features_{}, routed_features_{};
    Vec<ssm> recurrent_{};
    std::array<Vec<attn>, window> keys_{}, values_{};
    int position_ = 0, count_ = 0;
    int resident_ = base, chosen_ = capacity, context_ = 0;
    int last_query_ = 0, proposed_ = 0, streak_ = 0, samples_ = 0, shape_samples_ = 0;
    bool learn_context_ = false, adapted_ = false;
    std::array<Signature, 3> prototype_{};
    Signature sensor_ema_{};
    float residual_ = 0;
    float sensor_offset_ = 0, sensor_traction_ = 0;
    std::uint64_t ticks_ = 0, learned_ = 0, recruit_tick_[2]{};
    std::array<std::uint64_t, capacity> routed_{};
    std::uint32_t lesion_ = 0;
    float rate_ = .12f;

    static int row(int query, int output) noexcept {
        return output < classes ? query * classes + output : classes + output;
    }

    static float distance(const Signature& x, const Signature& y, bool with_event) noexcept {
        float sum = 0;
        for (int i = 0; i < (with_event ? 8 : 5); ++i) {
            const float difference = x[i] - y[i];
            sum += difference * difference;
        }
        return sum;
    }

    void recruit(int group) noexcept {
        const int start = resident_;
        // Spread the inherited basis over the learned retention ranks.
        std::array<int, base> by_retention;
        for (int i = 0; i < base; ++i) by_retention[i] = i;
        std::sort(by_retention.begin(), by_retention.end(), [&](int a, int b) {
            const float left = sparse_.columns[a].retention;
            const float right = sparse_.columns[b].retention;
            return left == right ? a < b : left < right;
        });
        for (int i = 0; i < 4; ++i) {
            const int target = start + i;
            const int origin = by_retention[4 * i + 1];
            const auto& parent = sparse_.columns[origin];
            auto& child = recruited_[target - base];
            for (int j = 0; j < local_width; ++j) {
                child.projection.w[j] = parent.projection.w[j];
                child.projection.b[j] = parent.projection.b[j];
            }
            child.retention = parent.retention;
            sparse_.route.w[target] = sparse_.route.w[origin];
            sparse_.route.b[target] = sparse_.route.b[origin];
        }
        recruit_tick_[group - 1] = ticks_;
        resident_ += 4;
    }

    void observe(const Frame& x, bool training) noexcept {
        const Vec<5> signature{.7f * x[33], x[36], .55f * x[37], .65f * x[38], .12f * residual_};
        const float blend = ticks_ == 1 ? 1.f : .0234375f;
        for (int i = 0; i < 5; ++i) sensor_ema_[i] += blend * (signature[i] - sensor_ema_[i]);
        const bool with_event = event_.recent >= 0;
        if (with_event) {
            for (int i = 0; i < 3; ++i) sensor_ema_[i + 5] = .21f * event_.shape[event_.recent][i];
        }
        if (training && ticks_ <= 2048) {
            if (ticks_ <= 128) return;
            ++samples_;
            for (int i = 0; i < 5; ++i) {
                prototype_[0][i] += (sensor_ema_[i] - prototype_[0][i]) / static_cast<float>(samples_);
            }
            if (with_event) {
                ++shape_samples_;
                for (int i = 5; i < 8; ++i) {
                    prototype_[0][i] += (sensor_ema_[i] - prototype_[0][i]) / static_cast<float>(shape_samples_);
                }
            }
            return;
        }
        const int groups = (resident_ - base) / 4;
        if (groups == 0 && !training) return;
        int nearest = 0;
        float nearest_dist = distance(sensor_ema_, prototype_[0], with_event);
        for (int i = 1; i <= groups; ++i) {
            const float dist = distance(sensor_ema_, prototype_[i], with_event);
            if (dist < nearest_dist) {
                nearest = i;
                nearest_dist = dist;
            }
        }
        const float motion = distance(sensor_ema_, prototype_[nearest], false);
        const bool novel = motion > .16f * .16f || (motion > .12f * .12f && nearest_dist > .23f * .23f);
        const int next = novel && with_event && groups < 2 && training ? groups + 1 : nearest;
        if (next != proposed_) {
            proposed_ = next;
            streak_ = 1;
        } else {
            streak_ = std::min(64, streak_ + 1);
        }
        if (streak_ == 64 && next > groups) {
            prototype_[next] = sensor_ema_;
            recruit(next);
        }
        if (streak_ >= 64) context_ = next;
        learn_context_ = context_ > 0 && context_ == next && context_ == (resident_ - base) / 4
            && nearest_dist < .15f * .15f;
        if (learn_context_ && training && (context_ != 1 || adaptive_[1].physical_ticks < 90000)) {
            for (int i = 0; i < (with_event ? 8 : 5); ++i) {
                prototype_[context_][i] += .001f * (sensor_ema_[i] - prototype_[context_][i]);
            }
        }
    }

    void sparse_step(const Basis& x) noexcept {
        Vec<capacity> scores;
        const auto score = [&](int i) {
            return dot(sparse_.route.w[i].data(), x.data(), basis_width) + sparse_.route.b[i];
        };
        const auto tick = ticks_ - 1;
        const int service = static_cast<int>(tick % base);
        const int backup = (tick / base % 2 == 0) ? (service + 7) % base : -1;
        for (int i = 0; i < base; ++i) {
            if (i != service && i != backup) scores[i] = score(i);
        }
        std::array<int, active> selection{service, backup, -1};
        const int first = backup < 0 ? 1 : 2;
        for (int i = 0; i < base; ++i) {
            if (i == service || i == backup) continue;
            for (int p = first; p < active; ++p) {
                if (selection[p] < 0 || scores[i] > scores[selection[p]]) {
                    for (int j = active - 1; j > p; --j) selection[j] = selection[j - 1];
                    selection[p] = i;
                    break;
                }
            }
        }
        chosen_ = capacity;
        if (context_ > 0) {
            const int start = base + 4 * (context_ - 1);
            chosen_ = start;
            float best = score(start);
            for (int i = start + 1; i < start + 4; ++i) {
                const float current = score(i);
                if (current > best) {
                    chosen_ = i;
                    best = current;
                }
            }
        }
        std::array<State, active> raw{};
        std::array<int, base> slot;
        slot.fill(-1);
        for (int k = 0; k < active; ++k) {
            const int i = selection[k];
            ++routed_[i];
            if ((lesion_ & (1u << i)) != 0) continue;
            slot[i] = k;
            raw[k] = sparse_.columns[i].projection(x);
        }
        Basis magnitudes;
        for (int j = 0; j < basis_width; ++j) magnitudes[j] = std::abs(x[j]);
        for (int i : selection) {
            const int k = slot[i];
            if (k < 0) continue;
            const auto& column = sparse_.columns[i];
            auto drive = raw[k];
            for (const auto& e : column.inside) drive[e.dest] += e.weight * raw[k][e.source];
            for (const auto& e : column.between) {
                const int source = slot[e.column];
                if (source >= 0) drive[e.dest] += e.weight * raw[source][e.source];
            }
            const float write = sigmoid(dot(column.gate.data(), magnitudes.data(), basis_width) + column.bias);
            const float keep = (1.f - column.gate_floor) * (1.f - write);
            const float g = 1.f - keep;
            float square = 0.f;
            for (int j = 0; j < width; ++j) {
                state_[i][j] = keep * state_[i][j] + g * std::tanh(drive[j]);
                square += state_[i][j] * state_[i][j];
            }
            const float inverse = 1.f / std::sqrt(square / width + .001225f);
            for (int j = 0; j < width; ++j) {
                const float next = inverse * state_[i][j];
                summed_[j] += static_cast<double>(next) - normalized_[i][j];
                normalized_[i][j] = next;
            }
        }
        for (int j = 0; j < width; ++j) features_[j] = .25f * static_cast<float>(summed_[j]);
        if (chosen_ != capacity) {
            ++routed_[chosen_];
            auto& column = recruited_[chosen_ - base];
            const auto drive = column.projection(x);
            routed_features_ = features_;
            for (int j = 0; j < local_width; ++j) {
                column.state[j] += (1.f - column.retention) * (std::tanh(drive[j]) - column.state[j]);
                routed_features_[j] += column.state[j];
            }
        }
    }

    void mamba_step(const Basis& x) noexcept {
        auto stem = mamba_.stem(x);
        for (float& u : stem) u = std::tanh(u);
        const auto input = mamba_.input(stem);
        const auto time = mamba_.time(stem);
        const auto gate = mamba_.gate(stem);
        Vec<ssm> read;
        for (int i = 0; i < ssm; ++i) {
            const float g = sigmoid(time[i]);
            const float retention = sigmoid(mamba_.alpha[i]);
            recurrent_[i] = (1.f - (1.f - retention) * g) * recurrent_[i] + g * std::tanh(input[i]);
            read[i] = recurrent_[i] * sigmoid(gate[i]);
        }
        features_ = mamba_.mix(read);
    }

    void transformer_step(const Basis& x, int address) noexcept {
        static constexpr int dim = attn / 2;
        auto stem = transformer_.stem(x);
        auto q = transformer_.query(stem);
        for (int j = 0; j < attn; ++j) q[j] += transformer_.address[address][j];
        keys_[position_] = transformer_.key(stem);
        values_[position_] = transformer_.value(stem);
        count_ = std::min(count_ + 1, window);
        Vec<attn> context{};
        for (int h = 0; h < 2; ++h) {
            const int first = h * dim;
            std::array<float, window> score;
            float maximum = -std::numeric_limits<float>::infinity();
            int at = position_;
            for (int age = 0; age < count_; ++age) {
                score[age] = .70710678118f * dot(q.data() + first, keys_[at].data() + first, dim)
                    - transformer_.age_penalty[h][age];
                maximum = std::max(maximum, score[age]);
                at = at == 0 ? window - 1 : at - 1;
            }
            at = position_;
            float total = 0;
            for (int age = 0; age < count_; ++age) {
                const float w = std::exp(score[age] - maximum);
                total += w;
                for (int i = first; i < first + dim; ++i) context[i] += w * values_[at][i];
                at = at == 0 ? window - 1 : at - 1;
            }
            for (int i = first; i < first + dim; ++i) context[i] /= total;
        }
        position_ = (position_ + 1) % window;
        const auto mixed = transformer_.mix(context);
        for (int i = 0; i < embed; ++i) stem[i] += mixed[i];
        auto hidden_state = transformer_.up(stem);
        for (float& u : hidden_state) u = std::tanh(u);
        const auto residual = transformer_.down(hidden_state);
        for (int i = 0; i < embed; ++i) features_[i] = stem[i] + residual[i];
    }

    Result forward(const Frame& x, int query, bool learn) noexcept {
        ++ticks_;
        last_query_ = query;
        if (learn || adapted_) event_.observe(x);
        if (kind_ == Kind::edge && (learn || resident_ > base)) observe(x, learn);
        Basis features;
        std::copy(x.begin(), x.end(), features.begin());
        const float left = .028f * std::clamp((x[30] - .43f) * 2.8f, 0.f, 1.f);
        const float right = .028f * std::clamp((x[31] - .43f) * 2.8f, 0.f, 1.f);
        const float keep = 1.f - (left + right);
        sensor_offset_ = keep * sensor_offset_ + (keep * (x[32] / (.32f * 32.f)) + (left * x[28] + right * x[29]));
        sensor_traction_ = .925f * sensor_traction_ + .225f * x[36];
        features[inputs] = std::clamp(sensor_offset_, -1.6f, 1.6f);
        features[inputs + 1] = sensor_traction_;
        if (kind_ == Kind::edge || kind_ == Kind::sparse) sparse_step(features);
        else if (kind_ == Kind::mamba) mamba_step(features);
        else transformer_step(features, query);

        const int dim = kind_ == Kind::transformer ? embed : width;
        Result result;
        for (int i = 0; i < outputs; ++i) {
            const int r = row(query, i);
            result[i] = dot(head_.w[r].data(), features_.data(), dim) + head_.b[r];
        }
        if (kind_ == Kind::edge && context_ > 0) {
            adaptive_[context_].predict(result, routed_features_, query, event_, dim);
        } else if (kind_ != Kind::edge && adapted_) {
            adaptive_[0].predict(result, features_, query, event_, dim);
        }
        if (kind_ == Kind::edge && (learn || adapted_)) {
            const float innovation = std::abs(x[36] - .768f * result[classes + 1]);
            residual_ += .03125f * (innovation - residual_);
        }
        return result;
    }

    void learn(const Feedback& feedback, const Result& y) noexcept {
        const bool edge = kind_ == Kind::edge;
        if (edge && !learn_context_) return;
        adapted_ = true;
        ++learned_;
        constexpr unsigned unlimited = std::numeric_limits<unsigned>::max();
        const int dim = kind_ == Kind::transformer ? embed : width;
        const auto& features = edge ? routed_features_ : features_;
        auto& head = adaptive_[edge ? context_ : 0];
        const unsigned physical_budget = edge && context_ == 1 ? 90000 : unlimited;
        const unsigned class_budget = edge && context_ == 1 ? 5 : unlimited;
        head.update(feedback, y, features, last_query_, event_, dim, rate_, physical_budget, class_budget);
    }

public:
    explicit Model(const std::filesystem::path& path, float rate = .12f)
        : kind_(Kind::edge), rate_(rate) {
        Reader r(path);
        kind_ = static_cast<Kind>(r.index(4));
        r.fill(head_);
        if (kind_ == Kind::edge || kind_ == Kind::sparse) {
            r.fill(sparse_.route);
            for (int i = 0; i < base; ++i) {
                auto& c = sparse_.columns[i];
                r.fill(c.projection);
                r.fill(c.gate);
                c.bias = r.number();
                c.alpha = r.number();
                c.retention = sigmoid(c.alpha);
                const float decay = 1.f - c.retention;
                c.gate_floor = .96f * decay * decay;
                for (auto& e : c.inside) {
                    e.source = r.index(width);
                    e.dest = r.index(width);
                    e.weight = r.number();
                }
                for (auto& e : c.between) {
                    e.column = r.index(base);
                    e.source = r.index(width);
                    e.dest = r.index(width);
                    e.weight = r.number();
                }
            }
        } else if (kind_ == Kind::mamba) {
            r.fill(mamba_.stem);
            r.fill(mamba_.input);
            r.fill(mamba_.time);
            r.fill(mamba_.gate);
            r.fill(mamba_.mix);
            r.fill(mamba_.alpha);
        } else {
            r.fill(transformer_.stem);
            r.fill(transformer_.query);
            r.fill(transformer_.key);
            r.fill(transformer_.value);
            r.fill(transformer_.mix);
            r.fill(transformer_.up);
            r.fill(transformer_.down);
            r.fill(transformer_.age);
            for (auto& q : transformer_.address) r.fill(q);
            for (int h = 0; h < 2; ++h) {
                const float slope = transformer_.age[h] / static_cast<float>(window);
                for (int age = 0; age < window; ++age) {
                    transformer_.age_penalty[h][age] = slope * static_cast<float>(age);
                }
            }
        }
        r.finish();
    }

    Result step(const Frame& x, int query) noexcept { return forward(x, query, false); }

    Result step_and_learn(const Frame& x, int query, const Feedback& feedback) noexcept {
        const auto y = forward(x, query, true);
        learn(feedback, y);
        return y;
    }

    void lesion(std::uint32_t mask) noexcept { lesion_ = mask; }
    void reset_sequence() noexcept {
        state_ = {};
        normalized_ = {};
        for (auto& column : recruited_) column.state = {};
        summed_ = {};
        features_ = {};
        recurrent_ = {};
        position_ = 0;
        count_ = 0;
        chosen_ = capacity;
        context_ = 0;
        proposed_ = 0;
        streak_ = 0;
        learn_context_ = false;
        sensor_ema_ = {};
        residual_ = 0;
        event_ = {};
        sensor_offset_ = 0;
        sensor_traction_ = 0;
        ticks_ = 0;
    }
    Kind kind() const noexcept { return kind_; }
    int resident() const noexcept { return resident_; }
    int context() const noexcept { return context_; }
    std::uint64_t learned() const noexcept { return learned_; }
    const auto& recruitment() const noexcept { return recruit_tick_; }
    const auto& usage() const noexcept { return routed_; }
    const auto& plastic_weights() const noexcept { return adaptive_; }
    const auto& context_prototypes() const noexcept { return prototype_; }
    const auto& sparse_weights() const noexcept { return sparse_; }
};

} // namespace edge_online
