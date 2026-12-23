#pragma once

#include "edge_scale_v1_world.hpp"
#include <bit>
#include <cstring>
#include <istream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace edge_scale {

inline constexpr std::array<int, 5> forward_macs{9812, 9756, 9736, 10588, 10396};
inline constexpr std::array<const char*, 5> names{
    "EdgeSelfGen-Scale", "EdgeSelfGen-NoPredCode", "StaticSparse-Fixed16",
    "Blind-Gated MambaSSM", "CausalTransformer"
};

template <size_t N>
float dot(const std::array<float, N>& a, const std::array<float, N>& b) {
    float sum = 0.f;
    for (size_t i = 0; i < N; ++i) sum += a[i] * b[i];
    return sum;
}

float sigmoid(float x) {
    return 1.f / (1.f + std::exp(-x));
}

template <int In, int Out>
struct Linear {
    std::array<Vec<In>, Out> weight{};
    Vec<Out> bias{};

    Vec<Out> operator()(const Vec<In>& x) const {
        Vec<Out> y;
        for (int j = 0; j < Out; ++j) y[j] = dot(weight[j], x) + bias[j];
        return y;
    }

    void load(std::istream& in) {
        in.read(reinterpret_cast<char*>(weight.data()), sizeof(weight));
        in.read(reinterpret_cast<char*>(bias.data()), sizeof(bias));
    }
};

struct PredictiveCoding {
    Vec<6> level{}, velocity{};
    Vec<26> event{};
    Vec<18> previous{};
    std::array<uint8_t, 18> unchanged{};
    bool writing = false;

    Frame apply(const Frame& raw) {
        Frame x = raw;
        for (int axis = 0; axis < 4; ++axis) {
            const int start = axis < 2 ? 6 * axis : 12 + 3 * (axis - 2);
            const int n = axis < 2 ? 6 : 3;
            const float predicted = level[axis] + .72f * velocity[axis];
            float sum = 0.f, count = 0.f;
            for (int i = start; i < start + n; ++i) {
                unchanged[i] = raw[i] == previous[i] ? std::min(15, unchanged[i] + 1) : 0;
                previous[i] = raw[i];
                const float error = raw[i] - predicted;
                if (raw[i] == 0.f || unchanged[i] >= 3 || std::abs(error) > 2.6f) continue;
                sum += std::clamp(error, -.25f, .25f);
                count += 1.f;
            }
            const float change = count > 0.f ? sum / count : 0.f;
            level[axis] = predicted + .78f * change;
            velocity[axis] = .72f * velocity[axis] + .16f * change;
            for (int i = start; i < start + n; ++i)
                x[i] = level[axis] + (raw[i] != 0.f && unchanged[i] < 3
                    ? .11f * std::clamp(raw[i] - level[axis], -.2f, .2f) : 0.f);
        }
        const bool write = raw[47] > .5f;
        if (write && !writing) event.fill(0.f);
        writing = write;
        for (int i = 0; i < 26; ++i) {
            if (write && raw[i + 18] != 0.f && std::abs(raw[i + 18]) <= 2.35f)
                event[i] += .38f * std::clamp(raw[i + 18] - event[i], -1.f, 1.f);
            x[i + 18] = write ? event[i] : 0.f;
        }
        for (int i = 44; i < 47; ++i) x[i] = std::clamp(raw[i], -1.f, 1.f);
        return x;
    }
};

struct Feedback {
    Vec<2> tracking;
    int memory;
};

struct Readout {
    std::array<Feature, classes> center{};
    std::array<uint32_t, classes> hits{};
    std::array<Vec<width + 1>, 2> correction{};
    Vec<width + 1> covariance{};
    unsigned samples = 0;

    Readout() { covariance.fill(4.f); }

    Output predict(Output y, const Feature& z) const {
        for (int i = 0; i < 2; ++i) {
            float value = correction[i][width];
            for (int j = 0; j < width; ++j) value += correction[i][j] * z[j];
            y[classes + i] += value;
        }
        if (std::ranges::all_of(hits, [](unsigned n) { return n > 0; })) {
            const float inv = 1.f / std::sqrt(std::max(dot(z, z), 1.e-7f));
            for (int i = 0; i < classes; ++i)
                y[i] = 8.f * inv * dot(center[i], z) + .0175f * y[i];
        }
        return y;
    }

    void learn(const Feedback& f, const Feature& z, const Output& y) {
        ++samples;
        if (f.memory >= 0) {
            auto& n = hits.at(f.memory);
            auto& c = center[f.memory];
            const float inv = 1.f / std::sqrt(std::max(dot(z, z), 1.e-7f));
            const float rate = n == 0 ? 1.f : .24f;
            for (int j = 0; j < width; ++j) c[j] += rate * (inv * z[j] - c[j]);
            const float norm = 1.f / std::sqrt(std::max(dot(c, c), 1.e-7f));
            for (float& v : c) v *= norm;
            ++n;
        }
        constexpr float decay = .9995f;
        Vec<width + 1> augmented{}, gain{};
        std::copy(z.begin(), z.end(), augmented.begin());
        augmented[width] = 1.f;
        float innovation = decay;
        for (int j = 0; j <= width; ++j) {
            gain[j] = covariance[j] * augmented[j];
            innovation += gain[j] * augmented[j];
        }
        const float inv = 1.f / innovation;
        for (int j = 0; j <= width; ++j) {
            gain[j] *= inv;
            covariance[j] = std::clamp(covariance[j] * (1.f - gain[j] * augmented[j]) / decay, .002f, 10.f);
        }
        for (int i = 0; i < 2; ++i) {
            const float error = std::clamp(f.tracking[i] - y[classes + i], -2.f, 2.f);
            for (int j = 0; j <= width; ++j) correction[i][j] += error * gain[j];
        }
    }
};

struct Edge { uint32_t source, target; float weight; };

struct Column {
    Linear<inputs, width> drive;
    Vec<4> route{};
    float route_bias = 0.f, tau = 0.f, write = 0.f;
    std::array<Edge, edge_count> edges{};

    void load(std::istream& in) {
        drive.load(in);
        in.read(reinterpret_cast<char*>(route.data()), sizeof(route));
        in.read(reinterpret_cast<char*>(&route_bias), sizeof(route_bias));
        in.read(reinterpret_cast<char*>(&tau), sizeof(tau));
        in.read(reinterpret_cast<char*>(&write), sizeof(write));
        in.read(reinterpret_cast<char*>(edges.data()), sizeof(edges));
        for (const auto& e : edges)
            if (e.source >= width || e.target >= width) throw std::runtime_error("invalid edge");
    }
};

struct Slot {
    std::unique_ptr<Column[]> columns;
    std::unique_ptr<Feature[]> states;
    size_t size = 0;
    Context prototype{};
    Readout learner;
    bool ready = false, frozen = false;

    void allocate(size_t n) {
        columns = std::make_unique<Column[]>(n);
        states = std::make_unique<Feature[]>(n);
        size = n;
    }

    size_t dynamic_bytes() const { return size * (sizeof(Column) + sizeof(Feature)); }
};

template <int StateSize>
struct MambaCore {
    Linear<inputs, rank> stem;
    Linear<rank, StateSize> drive, time, gate;
    Linear<StateSize, width> mix;
    Vec<StateSize> decay{}, state{};

    void load(std::istream& in) {
        stem.load(in); drive.load(in); time.load(in); gate.load(in); mix.load(in);
        in.read(reinterpret_cast<char*>(decay.data()), sizeof(decay));
    }

    Feature step(const Frame& x) {
        auto u = stem(x);
        for (auto& v : u) v = std::tanh(v);
        const auto input = drive(u), delta = time(u), read = gate(u);
        Vec<StateSize> z;
        for (int j = 0; j < StateSize; ++j) {
            const float d = sigmoid(delta[j]);
            const float retention = 1.f - (1.f - sigmoid(decay[j])) * d;
            state[j] = retention * state[j] + d * std::tanh(input[j]);
            z[j] = state[j] * sigmoid(read[j]);
        }
        return mix(z);
    }
};

template <int HiddenSize>
struct TransformerCore {
    Linear<inputs, width> stem;
    Linear<width, attention> query, key, value;
    Linear<attention, width> mix;
    Linear<width, HiddenSize> up;
    Linear<HiddenSize, width> down;
    std::array<Vec<attention>, window> keys{}, values{};
    unsigned next = 0, length = 0;

    void load(std::istream& in) {
        stem.load(in); query.load(in); key.load(in); value.load(in);
        mix.load(in); up.load(in); down.load(in);
    }

    Feature step(const Frame& x) {
        auto z = stem(x);
        const auto q = query(z);
        keys[next] = key(z);
        values[next] = value(z);
        next = (next + 1) % window;
        length = std::min<unsigned>(length + 1, window);
        Vec<attention> result{};
        constexpr int dim = attention / 2;
        for (int h = 0; h < 2; ++h) {
            const int start = h * dim;
            Vec<window> scores;
            float best = -std::numeric_limits<float>::infinity();
            for (unsigned k = 0; k < length; ++k) {
                float v = 0.f;
                const unsigned index = (next + window - length + k) % window;
                for (int j = start; j < start + dim; ++j) v += q[j] * keys[index][j];
                scores[k] = v * .5f;
                best = std::max(best, scores[k]);
            }
            float total = 0.f;
            for (unsigned k = 0; k < length; ++k) {
                const float p = std::exp(scores[k] - best);
                total += p;
                const unsigned index = (next + window - length + k) % window;
                for (int j = start; j < start + dim; ++j) result[j] += p * values[index][j];
            }
            for (int j = start; j < start + dim; ++j) result[j] /= total;
        }
        const auto mixed = mix(result);
        for (int j = 0; j < width; ++j) z[j] += mixed[j];
        auto expansion = up(z);
        for (float& v : expansion) v = std::tanh(v);
        const auto residual = down(expansion);
        for (int j = 0; j < width; ++j) z[j] += residual[j];
        return z;
    }
};

using Mamba = MambaCore<ssm>;
using Transformer = TransformerCore<hidden>;
enum class Lesion { none, fast, slow, rewire };

template <int StateSize, int HiddenSize>
struct RuntimeCore {
    const int kind;
    std::array<Slot, groups> slot;
    std::unique_ptr<MambaCore<StateSize>> mamba;
    std::unique_ptr<TransformerCore<HiddenSize>> transformer;
    Linear<width, outputs> head;
    PredictiveCoding predictor;
    Context context{}, last_context{};
    uint32_t dwell = 0, ticks = 0;
    unsigned open_group = 0, chosen = 0, allocated = 1, switches = 0;
    unsigned credit_limit = 4100;
    bool growth_enabled = true;
    Lesion lesion = Lesion::none;
    std::array<int, active> last_columns{};
    Feature last_feature{};

    explicit RuntimeCore(std::istream& in) : kind(read_kind(in)) {
        head.load(in);
        if (kind < 3) {
            slot[0].allocate(16);
            for (size_t n = 0; n < 16; ++n) slot[0].columns[n].load(in);
        } else if (kind == 3) {
            mamba = std::make_unique<MambaCore<StateSize>>();
            mamba->load(in);
        } else {
            transformer = std::make_unique<TransformerCore<HiddenSize>>();
            transformer->load(in);
        }
        if (!in) throw std::runtime_error("truncated checkpoint");
        slot[0].ready = true;
    }

    static int read_kind(std::istream& in) {
        char magic[8]{};
        uint32_t kind = groups;
        in.read(magic, 8);
        in.read(reinterpret_cast<char*>(&kind), sizeof(kind));
        if (std::memcmp(magic, "EDSCL001", 8) != 0 || kind >= groups)
            throw std::runtime_error("invalid checkpoint");
        return static_cast<int>(kind);
    }

    bool dynamic() const { return kind < 2; }
    unsigned columns() const { return kind < 3 ? 16 + 4 * (allocated - 1) : 0; }
    size_t bytes() const {
        size_t result = sizeof(RuntimeCore);
        for (const auto& s : slot) result += s.dynamic_bytes();
        if (mamba) result += sizeof(*mamba);
        if (transformer) result += sizeof(*transformer);
        return result;
    }

    void reserve() {
        if (!dynamic() || allocated == groups) throw std::runtime_error("growth limit");
        auto& s = slot[allocated++];
        s.allocate(4);
        for (int i = 0; i < 3; ++i) s.columns[i] = slot[0].columns[i * 5];
        s.columns[3] = slot[0].columns[15];
    }

    void activate(unsigned index, const Context& prototype) {
        slot[index].prototype = prototype;
        slot[index].ready = true;
        open_group = index;
    }

    static Context observed_context(const Frame& x) {
        Context result{};
        for (int axis = 0; axis < 4; ++axis) {
            const int start = axis < 2 ? 6 * axis : 12 + 3 * (axis - 2);
            const int n = axis < 2 ? 6 : 3;
            float sum = 0.f, count = 0.f;
            for (int i = start; i < start + n; ++i) {
                if (x[i] == 0.f || std::abs(x[i]) > 3.f) continue;
                sum += x[i];
                count += 1.f;
            }
            result[axis] = count > 0.f ? sum / count : 0.f;
        }
        return result;
    }

    float select(const Context& sample) {
        for (int j = 0; j < 4; ++j) context[j] += .025f * (sample[j] - context[j]);
        if (!dynamic()) return 0.f;
        unsigned winner = 0;
        float best = std::numeric_limits<float>::infinity();
        for (unsigned i = 0; i < groups; ++i) {
            const auto& s = slot[i];
            float distance = 0.f;
            for (int j = 0; j < 4; ++j) {
                const float difference = context[j] - s.prototype[j];
                distance += difference * difference;
            }
            if (s.ready && distance < best) {
                best = distance;
                winner = i;
            }
        }
        switches += winner != chosen;
        chosen = winner;
        return best;
    }

    Feature sparse(const Frame& x, const Context& input_context) {
        auto& s = slot[chosen];
        int first = 0, second = 1;
        float best = -std::numeric_limits<float>::infinity(), runner_up = best;
        for (int i = 0; i < 15; ++i) {
            const auto& col = s.columns[i % (s.size - 1)];
            const float v = dot(col.route, input_context) + col.route_bias;
            if (i >= static_cast<int>(s.size) - 1) continue;
            if (v > best) {
                second = first; runner_up = best; first = i; best = v;
            } else if (v > runner_up) {
                second = i; runner_up = v;
            }
        }
        last_columns = {first, second, static_cast<int>(s.size - 1)};
        Feature z{};
        for (int lane = 0; lane < active; ++lane) {
            const int index = last_columns[lane];
            const auto& c = s.columns[index];
            const auto v = c.drive(x);
            auto drive = v;
            for (const auto& e : c.edges) {
                drive[e.target] += e.weight * v[e.source];
            }
            const bool slow = lane == 2;
            const float a = slow ? (x[47] > .5f ? sigmoid(c.write) : .998f + .0019f * sigmoid(c.tau))
                                 : std::max(.03f, sigmoid(c.tau));
            const float b = slow && x[47] <= .5f ? 0.f : 1.f - a;
            auto& state = s.states[index];
            const float weight = slow ? 1.f : .5f;
            const bool muted = slow ? lesion == Lesion::slow : lesion == Lesion::fast;
            for (int j = 0; j < width; ++j) {
                state[j] = a * state[j] + b * std::tanh(drive[j]);
                if (!muted) z[j] += weight * state[j];
            }
        }
        return z;
    }

    Output step(const Frame& raw) { return evaluate(raw, nullptr); }
    Output step_and_learn(const Frame& raw, const Feedback& feedback) { return evaluate(raw, &feedback); }

    Output evaluate(const Frame& raw, const Feedback* feedback) {
        const auto sample = observed_context(raw);
        const float distance = select(sample);
        const Frame x = kind == 0 ? predictor.apply(raw) : raw;
        if (kind < 3) last_feature = sparse(x, sample);
        else if (mamba) last_feature = mamba->step(x);
        else last_feature = transformer->step(x);
        const auto y = slot[chosen].learner.predict(head(last_feature), last_feature);
        ++ticks;
        if (feedback) adapt(*feedback, y, distance);
        return y;
    }

    void adapt(const Feedback& feedback, const Output& y, float distance) {
        auto& s = slot[chosen];
        if (!s.frozen) {
            s.learner.learn(feedback, last_feature, y);
            if (dynamic()) {
                for (int j = 0; j < 4; ++j) s.prototype[j] += .0075f * (context[j] - s.prototype[j]);
                s.frozen = s.learner.samples >= credit_limit;
            }
        }
        if (!dynamic() || !growth_enabled || !slot[open_group].frozen || allocated >= groups) return;
        const float slow_delta = std::abs(context[0] - last_context[0]) + std::abs(context[1] - last_context[1]);
        last_context = context;
        dwell = distance > .85f && slow_delta < .035f ? dwell + 1 : 0;
        if (dwell < 96) return;
        reserve();
        activate(allocated - 1, context);
        dwell = 0;
    }
};

using Runtime = RuntimeCore<ssm, hidden>;
}  // namespace edge_scale
