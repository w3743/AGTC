#pragma once

#include "edge_scale_v1_runtime.hpp"

namespace diff_routing {
using edge_scale::Context;
using edge_scale::Feedback;
using edge_scale::Feature;
using edge_scale::Frame;
using edge_scale::Lesion;
using edge_scale::Linear;
using edge_scale::Output;
using edge_scale::PredictiveCoding;
using edge_scale::Readout;
using edge_scale::Vec;
using edge_scale::dot;
using edge_scale::sigmoid;
using namespace edge_scale;

inline constexpr int dense_rank = 24, dense_state = 50;
inline constexpr float spacing = 2.04f, smooth = .01f;
inline constexpr std::array<int, 15> keys{-1, -7, -6, -5, -4, 0, -3, -2, 2, 3, 1, 4, 5, 6, 7};
inline constexpr std::array<int, 4> templates{0, 5, 10, 15};

inline constexpr int readout_mac = (outputs + 2 + classes + 1) * width;
inline constexpr int column_mac = inputs * width + edge_count + 2 * width;
inline constexpr int entmax_route_mac = 4 + 15 + 2; // axis, squared distances, two-support solve
inline constexpr int topk_route_mac = 15 * 4;
inline constexpr int predcode_context_mac = 24 + 56; // inherited Scale accounting
inline constexpr int dense_mac = inputs * dense_rank + (4 * dense_rank + width + 2) * dense_state + readout_mac + 4;
inline constexpr std::array<int, 5> max_forward_macs{
    readout_mac + predcode_context_mac + topk_route_mac + 3 * column_mac,
    readout_mac + predcode_context_mac + entmax_route_mac + 3 * column_mac,
    readout_mac + predcode_context_mac + topk_route_mac + 3 * (column_mac + 3 * inputs),
    readout_mac + predcode_context_mac + entmax_route_mac + 3 * (column_mac + 3 * inputs),
    dense_mac
};
inline constexpr unsigned default_credit = 4100, maximum_credit = 5900;

struct Column {
    edge_scale::Column base;
};

struct Modulation {
    Linear<inputs, 3> map;
    Feature rate{};

    void load(std::istream& in) {
        map.load(in);
        in.read(reinterpret_cast<char*>(rate.data()), sizeof(rate));
        for (float& x : rate) x = -std::exp(x);
    }
};

struct Slot {
    std::unique_ptr<Column[]> columns;
    std::unique_ptr<Modulation[]> modulation;
    std::unique_ptr<Feature[]> states;
    size_t size = 0;
    Context prototype{};
    Readout learner;
    bool ready = false, frozen = false, exhausted = false;

    void allocate(size_t n, bool ssm) {
        size = n;
        columns = std::make_unique<Column[]>(n);
        states = std::make_unique<Feature[]>(n);
        if (ssm) modulation = std::make_unique<Modulation[]>(n);
    }

    size_t dynamic_bytes() const {
        return size * (sizeof(Column) + sizeof(Feature) + (modulation ? sizeof(Modulation) : 0));
    }
};

inline float softplus(float x) {
    return x > 20.f ? x : std::log1p(std::exp(x));
}

struct Dense {
    Linear<inputs, dense_rank> stem;
    Linear<dense_rank, 4 * dense_state> select;
    Linear<dense_state, width> mix;
    Vec<dense_state> rate{}, state{};

    void load(std::istream& in) {
        stem.load(in);
        select.load(in);
        mix.load(in);
        in.read(reinterpret_cast<char*>(rate.data()), sizeof(rate));
        for (float& x : rate) x = -std::exp(x);
    }

    Feature step(const Frame& x) {
        auto u = stem(x);
        for (auto& v : u) v = std::tanh(v);
        const auto p = select(u);
        Vec<dense_state> z;
        for (int j = 0; j < dense_state; ++j) {
            const float d = softplus(p[dense_state + j]);
            const float gain = -std::expm1(rate[j] * d);
            const float drive = 2.f * sigmoid(p[2 * dense_state + j]) * std::tanh(p[j]);
            state[j] = (1.f - gain) * state[j] + gain * drive;
            z[j] = state[j] * (2.f * sigmoid(p[3 * dense_state + j]));
        }
        return mix(z);
    }
};

struct Route {
    std::array<int, active> ids{-1, -1, -1};
    Vec<active> weights{};
};

inline Vec<2> entmax_pair(float first, float second) {
    const float gap = std::min(1.f, .5f * (first - second));
    const float root = std::sqrt(2.f - gap * gap);
    const float left = .5f * (root + gap), right = .5f * (root - gap);
    return {left * left, right * right};
}

struct Candidate {
    const int kind;
    std::array<Slot, groups> slot;
    std::unique_ptr<Dense> dense;
    Linear<width, outputs> head;
    PredictiveCoding predictor;
    Context context{}, last_context{}, route_axis{};
    float route_offset = 0.f;
    unsigned dwell = 0, ticks = 0, open_group = 0, chosen = 0, allocated = 1, switches = 0;
    unsigned credit_limit = default_credit;
    bool growth_enabled = true, verify_isolation = false;
    Lesion lesion = Lesion::none;
    Route last_route;
    Feature last_feature{};
    std::array<uint64_t, 4> active_histogram{};
    uint64_t zero_checks = 0;

    explicit Candidate(std::istream& in) : kind(read_kind(in)) {
        head.load(in);
        if (dynamic()) {
            slot[0].allocate(16, selective());
            if (entmax()) {
                in.read(reinterpret_cast<char*>(route_axis.data()), sizeof(route_axis));
                in.read(reinterpret_cast<char*>(&route_offset), sizeof(route_offset));
            }
            for (int i = 0; i < 16; ++i) {
                slot[0].columns[i].base.load(in);
                if (selective()) slot[0].modulation[i].load(in);
            }
        } else {
            dense = std::make_unique<Dense>();
            dense->load(in);
        }
        if (!in) throw std::runtime_error("truncated checkpoint");
        slot[0].ready = true;
    }

    static int read_kind(std::istream& in) {
        char magic[8]{};
        uint32_t value = groups;
        in.read(magic, sizeof(magic));
        in.read(reinterpret_cast<char*>(&value), sizeof(value));
        if (std::memcmp(magic, "DFROUT01", 8) || value >= groups)
            throw std::runtime_error("invalid routing checkpoint");
        return static_cast<int>(value);
    }

    bool dynamic() const { return kind < 4; }
    bool entmax() const { return kind == 1 || kind == 3; }
    bool selective() const { return kind == 2 || kind == 3; }
    unsigned columns() const { return dynamic() ? 16 + 4 * (allocated - 1) : 0; }

    size_t bytes() const {
        size_t result = sizeof(Candidate) + (dense ? sizeof(Dense) : 0);
        for (const auto& s : slot) result += s.dynamic_bytes();
        return result;
    }

    void reserve() {
        if (!dynamic() || allocated >= groups) throw std::runtime_error("growth limit");
        auto& s = slot[allocated++];
        s.allocate(4, selective());
        for (int i = 0; i < 4; ++i) {
            s.columns[i] = slot[0].columns[templates[i]];
            if (selective()) s.modulation[i] = slot[0].modulation[templates[i]];
        }
    }

    void activate(unsigned index, const Context& prototype) {
        slot[index].prototype = prototype;
        slot[index].ready = true;
        open_group = index;
    }

    static Context observed_context(const Frame& raw) {
        return edge_scale::Runtime::observed_context(raw);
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
                const float d = context[j] - s.prototype[j];
                distance += d * d;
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

    Route route(const Slot& s, const Context& sample) const {
        const int n = static_cast<int>(s.size) - 1;
        const bool ent = entmax();
        float position = 0.f;
        if (ent) {
            Context local = sample;
            const bool recruited = s.size != 16;
            if (recruited) {
                for (size_t j = 0; j < local.size(); ++j) local[j] -= s.prototype[j];
            }
            // A recruited bank's three successive keys need a local origin.
            // Novel equilibrium biases otherwise push the two-support window off the bank.
            const float radius = recruited ? 1.08f : 2.f;
            position = -.5f * spacing + radius * std::tanh(dot(route_axis, local) + route_offset);
        }
        Route r;
        Vec<2> best;
        best.fill(-std::numeric_limits<float>::infinity());
        for (int i = 0; i < 15; ++i) {
            const auto& c = s.columns[i % n].base;
            const int key = keys[n == 15 ? i : templates[i % n]];
            const float d = position - spacing * key;
            const float score = ent ? -std::sqrt(d * d + smooth * smooth) : dot(c.route, sample) + c.route_bias;
            if (i >= n) continue;
            if (score > best[0]) {
                best[1] = best[0]; best[0] = score;
                r.ids[1] = r.ids[0]; r.ids[0] = i;
            } else if (score > best[1]) {
                best[1] = score; r.ids[1] = i;
            }
        }
        const auto w = ent ? entmax_pair(best[0], best[1]) : Vec<2>{.5f, .5f};
        r.weights = {w[0], w[1], 1.f};
        if (w[1] == 0.f) r.ids[1] = -1;
        r.ids[2] = n;
        return r;
    }

    Feature sparse(const Frame& x, const Context& sample) {
        auto& s = slot[chosen];
        last_route = route(s, sample);
        const bool writing = x[47] > .5f, ent = entmax();
        Feature z{};
        unsigned n_active = 0;
        for (int lane = 0; lane < active; ++lane) {
            const float w = last_route.weights[lane];
            if (w == 0.f) continue;
            ++n_active;
            const int index = last_route.ids[lane];
            const bool slow = lane == 2;
            const bool muted = slow ? lesion == Lesion::slow : lesion == Lesion::fast;
            const auto& c = s.columns[index].base;
            const auto v = c.drive(x);
            auto drive = v;
            for (const auto& e : c.edges) drive[e.target] += e.weight * v[e.source];
            auto& state = s.states[index];
            const float exposure = !ent || slow ? 1.f : w * (2.f - w);
            if (selective()) {
                const auto& m = s.modulation[index];
                const auto p = m.map(x);
                const float delta = softplus(p[0]) * exposure;
                const float gate_b = !slow || writing ? 2.f * sigmoid(p[1]) : 0.f;
                const float read = w * (2.f * sigmoid(p[2]));
                for (int j = 0; j < width; ++j) {
                    const float gain = -std::expm1(m.rate[j] * delta);
                    state[j] = (1.f - gain) * state[j] + gain * (gate_b * std::tanh(drive[j]));
                    if (!muted) z[j] += read * state[j];
                }
            } else {
                const float retain = slow ? (writing ? sigmoid(c.write) : .998f + .0019f * sigmoid(c.tau))
                                          : std::max(.03f, sigmoid(c.tau));
                const float a = exposure == 1.f ? retain : 1.f - exposure * (1.f - retain);
                const float b = slow && !writing ? 0.f : 1.f - a;
                for (int j = 0; j < width; ++j) {
                    state[j] = a * state[j] + b * std::tanh(drive[j]);
                    if (!muted) z[j] += w * state[j];
                }
            }
        }
        ++active_histogram[n_active];
        return z;
    }

    Output step(const Frame& x) { return evaluate(x, nullptr); }
    Output step_and_learn(const Frame& x, const Feedback& f) { return evaluate(x, &f); }

    Output evaluate(const Frame& raw, const Feedback* f) {
        const auto sample = observed_context(raw);
        const float distance = select(sample);
        std::array<Feature, 16> before;
        const auto& s = slot[chosen];
        if (verify_isolation && dynamic()) std::copy_n(s.states.get(), s.size, before.begin());
        last_feature = dynamic() ? sparse(predictor.apply(raw), sample) : dense->step(raw);
        if (verify_isolation && dynamic()) {
            for (size_t i = 0; i < s.size; ++i) {
                if (std::ranges::find(last_route.ids, static_cast<int>(i)) != last_route.ids.end()) continue;
                if (std::memcmp(&before[i], &s.states[i], sizeof(Feature)))
                    throw std::runtime_error("inactive state changed");
                ++zero_checks;
            }
        }
        const auto y = s.learner.predict(head(last_feature), last_feature);
        ++ticks;
        if (f) adapt(*f, y, distance);
        return y;
    }

    void adapt(const Feedback& f, const Output& y, float distance) {
        auto& s = slot[chosen];
        if (!s.frozen) {
            s.learner.learn(f, last_feature, y);
            if (dynamic()) {
                for (int j = 0; j < 4; ++j) s.prototype[j] += .0075f * (context[j] - s.prototype[j]);
                if (s.learner.samples >= credit_limit) {
                    const bool covered = std::ranges::all_of(s.learner.hits, [](unsigned n) { return n != 0; });
                    s.exhausted = !covered && s.learner.samples >= std::max(maximum_credit, credit_limit);
                    s.frozen = covered || s.exhausted;
                }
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

}  // namespace diff_routing
