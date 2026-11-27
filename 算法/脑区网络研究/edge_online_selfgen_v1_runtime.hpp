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
constexpr int width = 48, base = 16, capacity = 24, active = 3;
constexpr int intra = 192, inter = 48, ssm = 64, ssm_rank = 20;
constexpr int embed = 40, attn = 4, hidden = 24, window = 520;
constexpr int macs[] = {
    capacity * inputs + active * (width * inputs + inputs + intra + inter + 3 * width)
        + width * outputs + width * outputs,
    capacity * inputs + active * (width * inputs + inputs + intra + inter + 3 * width)
        + width * outputs + width * outputs,
    ssm_rank * inputs + 3 * ssm_rank * ssm + 4 * ssm + width * ssm
        + width * outputs + width * outputs,
    embed * inputs + 4 * attn * embed + 2 * embed * hidden + 2 * attn * window
        + embed * outputs + embed * outputs
};

template<int N> using Vec = std::array<float, N>;
using Frame = Vec<inputs>;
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
        for (char value : std::string_view("EONSG001")) {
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
    Linear<width, inputs> projection;
    Frame gate{};
    float bias = 0, alpha = 0, retention = .5f;
    std::array<Edge, intra> inside{};
    std::array<Edge, inter> between{};
};

struct SparseWeights {
    Linear<capacity, inputs> route;
    std::array<Column, capacity> columns{};
};

struct MambaWeights {
    Linear<ssm_rank, inputs> stem;
    Linear<ssm, ssm_rank> input, time, gate;
    Linear<width, ssm> mix;
    Vec<ssm> alpha{};
};

struct TransformerWeights {
    Linear<embed, inputs> stem;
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
    MambaWeights mamba_;
    TransformerWeights transformer_;
    Linear<heads, width> head_;
    std::array<Linear<heads, width>, capacity + 1> local_{};
    std::array<State, capacity + 1> trace_{};
    std::array<int, capacity + 1> memory_feedback_{};
    std::array<State, capacity> state_{};
    State summed_{}, features_{}, routed_features_{};
    Vec<ssm> recurrent_{};
    std::array<Vec<attn>, window> keys_{}, values_{};
    int position_ = 0, count_ = 0;
    int resident_ = base, chosen_ = capacity, plastic_ = capacity, context_ = 0;
    int last_query_ = 0, proposed_ = 0, streak_ = 0, samples_ = 0;
    bool learn_context_ = false;
    std::array<Vec<3>, 3> prototype_{};
    Vec<3> sensor_ema_{};
    float residual_ = 0;
    std::array<Frame, capacity> pre_trace_{};
    std::uint64_t ticks_ = 0, learned_ = 0, recruit_tick_[2]{};
    std::array<std::uint64_t, capacity> routed_{};
    std::uint32_t lesion_ = 0;
    float rate_ = .12f;

    static int row(int query, int output) noexcept {
        return output < classes ? query * classes + output : classes + output;
    }

    static float distance(const Vec<3>& x, const Vec<3>& y) noexcept {
        const float traction = x[0] - y[0];
        const float current = x[1] - y[1];
        const float grade = x[2] - y[2];
        return std::sqrt(traction * traction + current * current + grade * grade);
    }

    void recruit(int group) noexcept {
        const int start = resident_;
        std::array<int, base> by_retention;
        for (int i = 0; i < base; ++i) by_retention[i] = i;
        std::sort(by_retention.begin(), by_retention.end(), [&](int a, int b) {
            const float left = sparse_.columns[a].retention;
            const float right = sparse_.columns[b].retention;
            return left == right ? a < b : left < right;
        });
        for (int i = 0; i < 4; ++i) {
            const int target = start + i;
            const int source = by_retention[i];
            sparse_.columns[target] = sparse_.columns[source];
            sparse_.route.w[target] = sparse_.route.w[source];
            sparse_.route.b[target] = sparse_.route.b[source];
        }
        recruit_tick_[group - 1] = ticks_;
        resident_ += 4;
    }

    void observe(const Frame& x, bool training) noexcept {
        const Vec<3> signature{x[36], .55f * x[37], .65f * x[38]};
        const float blend = ticks_ <= 1 ? 1.f : .035f;
        for (int i = 0; i < 3; ++i) sensor_ema_[i] += blend * (signature[i] - sensor_ema_[i]);
        if (samples_ < 320) {
            ++samples_;
            for (int i = 0; i < 3; ++i) {
                prototype_[0][i] += (sensor_ema_[i] - prototype_[0][i]) / static_cast<float>(samples_);
            }
            return;
        }
        int nearest = 0;
        float nearest_dist = distance(sensor_ema_, prototype_[0]);
        const int groups = (resident_ - base) / 4;
        for (int i = 1; i <= groups; ++i) {
            const float dist = distance(sensor_ema_, prototype_[i]);
            if (dist < nearest_dist) {
                nearest = i;
                nearest_dist = dist;
            }
        }
        const bool novel = nearest_dist > .16f || (nearest_dist > .12f && residual_ > .23f);
        int next = nearest;
        if (novel && groups < 2 && training) next = groups + 1;
        if (next != proposed_) {
            proposed_ = next;
            streak_ = 1;
        } else {
            streak_ = std::min(96, streak_ + 1);
        }
        if (streak_ >= 96 && next > groups) {
            prototype_[next] = sensor_ema_;
            recruit(next);
        }
        if (streak_ >= 96) context_ = next;
        learn_context_ = context_ > 0 && context_ == next && context_ == (resident_ - base) / 4;
        if (learn_context_ && nearest == context_ && nearest_dist < .10f && training) {
            for (int i = 0; i < 3; ++i) prototype_[context_][i] += .002f * (sensor_ema_[i] - prototype_[context_][i]);
        }
    }

    void sparse_step(const Frame& x, bool training) noexcept {
        if (kind_ == Kind::edge) observe(x, training);
        const auto scores = sparse_.route(x);
        std::array<int, active> selection{-1, -1, -1};
        const int base_slots = context_ == 0 ? active : active - 1;
        for (int i = 0; i < base; ++i) {
            for (int p = 0; p < base_slots; ++p) {
                if (selection[p] < 0 || scores[i] > scores[selection[p]]) {
                    for (int j = base_slots - 1; j > p; --j) selection[j] = selection[j - 1];
                    selection[p] = i;
                    break;
                }
            }
        }
        chosen_ = capacity;
        if (context_ > 0) {
            const int start = base + 4 * (context_ - 1);
            chosen_ = start;
            for (int i = start + 1; i < start + 4; ++i) {
                if (scores[i] > scores[chosen_]) chosen_ = i;
            }
            selection.back() = chosen_;
        }
        std::array<State, active> raw{};
        std::array<int, capacity> slot;
        slot.fill(-1);
        for (int k = 0; k < active; ++k) {
            const int i = selection[k];
            ++routed_[i];
            if ((lesion_ & (1u << i)) != 0) continue;
            slot[i] = k;
            raw[k] = sparse_.columns[i].projection(x);
        }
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
            const float g = sigmoid(dot(column.gate.data(), x.data(), inputs) + column.bias);
            const float keep = 1.f - (1.f - column.retention) * g;
            for (int j = 0; j < width; ++j) {
                const float previous = state_[i][j];
                const float next = keep * previous + g * std::tanh(drive[j]);
                state_[i][j] = next;
                if (i < base) summed_[j] += next - previous;
            }
        }
        for (int j = 0; j < width; ++j) features_[j] = .25f * summed_[j];
        plastic_ = kind_ == Kind::edge ? chosen_ : capacity;
        if (chosen_ != capacity) {
            for (int j = 0; j < width; ++j) routed_features_[j] = features_[j] + .5f * state_[chosen_][j];
        }
    }

    void mamba_step(const Frame& x) noexcept {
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

    void transformer_step(const Frame& x, int address) noexcept {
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

    const State& local_features() const noexcept {
        return kind_ == Kind::edge ? routed_features_ : features_;
    }

    Result forward(const Frame& x, int query, bool learn) noexcept {
        ++ticks_;
        last_query_ = query;
        if (kind_ == Kind::edge || kind_ == Kind::sparse) sparse_step(x, learn);
        else if (kind_ == Kind::mamba) mamba_step(x);
        else transformer_step(x, query);

        const int dim = kind_ == Kind::transformer ? embed : width;
        Result result;
        const float base_memory_gain = 1.f - .009f * static_cast<float>(memory_feedback_[plastic_]);
        for (int i = 0; i < outputs; ++i) {
            const int r = row(query, i);
            result[i] = dot(head_.w[r].data(), features_.data(), dim) + head_.b[r];
            if (kind_ == Kind::edge && chosen_ == capacity) continue;
            if (i < classes) result[i] *= base_memory_gain;
            result[i] += dot(local_[plastic_].w[r].data(), local_features().data(), dim) + local_[plastic_].b[r];
        }
        return result;
    }

    void learn(const Frame& x, const Feedback& feedback, const Result& y) noexcept {
        if (feedback.physical) {
            const float error = std::abs(feedback.offset - y[classes]) + std::abs(feedback.slip - y[classes + 1]);
            residual_ += .035f * (error - residual_);
        }
        if (kind_ == Kind::edge && (chosen_ == capacity || !learn_context_)) return;

        ++learned_;
        auto& tr = trace_[plastic_];
        const auto& f = local_features();
        const int dim = kind_ == Kind::transformer ? embed : width;
        float energy = 1.f;
        for (int j = 0; j < dim; ++j) {
            tr[j] = .75f * tr[j] + .25f * std::clamp(f[j], -4.f, 4.f);
            energy += tr[j] * tr[j];
        }
        Result error{};
        if (feedback.memory >= 0) {
            memory_feedback_[plastic_] = std::min(100, memory_feedback_[plastic_] + 1);
            const float peak = *std::max_element(y.begin(), y.begin() + classes);
            float sum = 0;
            for (int i = 0; i < classes; ++i) {
                error[i] = std::exp(y[i] - peak);
                sum += error[i];
            }
            for (int i = 0; i < classes; ++i) error[i] = (i == feedback.memory ? 1.f : 0.f) - error[i] / sum;
        }
        if (feedback.physical) {
            error[classes] = std::clamp(feedback.offset - y[classes], -1.f, 1.f);
            error[classes + 1] = std::clamp(feedback.slip - y[classes + 1], -1.f, 1.f);
            error[classes + 2] = .35f * (feedback.risk - sigmoid(y[classes + 2]));
        }
        auto& layer = local_[plastic_];
        for (int i = 0; i < outputs; ++i) {
            const int r = row(last_query_, i);
            const float delta = (i < classes ? 12.f * rate_ : rate_) * error[i] / energy;
            layer.b[r] = std::clamp(layer.b[r] + delta, -3.f, 3.f);
            for (int j = 0; j < dim; ++j) layer.w[r][j] = std::clamp(layer.w[r][j] + delta * tr[j], -1.5f, 1.5f);
        }
        if (kind_ == Kind::edge) {
            auto& pre = pre_trace_[chosen_];
            for (int j = 0; j < inputs; ++j) pre[j] = .75f * pre[j] + .25f * x[j];
            auto& projection = sparse_.columns[chosen_].projection;
            for (int j = 0; j < width; ++j) {
                float signal = 0;
                for (int i = classes; i < outputs; ++i) signal += error[i] * layer.w[row(last_query_, i)][j];
                if (feedback.memory >= 0) {
                    signal += error[feedback.memory] * layer.w[row(last_query_, feedback.memory)][j];
                }
                const int start = (j * 7) % inputs;
                for (int k = 0; k < 4; ++k) {
                    const int s = (start + k) % inputs;
                    float& w = projection.w[j][s];
                    const float update = .001f * signal * (pre[s] - .03f * state_[chosen_][j] * w);
                    w = std::clamp(w + update, -1.25f, 1.25f);
                }
            }
        }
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
        learn(x, feedback, y);
        return y;
    }

    void lesion(std::uint32_t mask) noexcept { lesion_ = mask; }
    void reset_sequence() noexcept {
        state_ = {};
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
        ticks_ = 0;
    }
    Kind kind() const noexcept { return kind_; }
    int resident() const noexcept { return resident_; }
    int context() const noexcept { return context_; }
    std::uint64_t learned() const noexcept { return learned_; }
    const auto& recruitment() const noexcept { return recruit_tick_; }
    const auto& usage() const noexcept { return routed_; }
    const auto& plastic_weights() const noexcept { return local_; }
    const auto& sparse_weights() const noexcept { return sparse_; }
};

} // namespace edge_online
