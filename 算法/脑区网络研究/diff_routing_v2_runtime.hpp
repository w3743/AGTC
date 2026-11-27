#pragma once

#include "edge_scale_v1_runtime.hpp"
#include "diff_routing_v4_runtime.hpp"
#include "diff_routing_v5_runtime.hpp"

namespace diff_routing_v2 {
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

inline constexpr std::array<int, 4> templates{0, 5, 10, 15};
inline constexpr int readout_mac = (outputs + 2 + classes + 1) * width;
inline constexpr int column_mac = inputs * width + edge_count + 2 * width;
inline constexpr int predcode_context_mac = 24 + 56; // inherited Scale accounting
inline constexpr int fixed_mac = readout_mac + predcode_context_mac;
inline constexpr unsigned default_credit = 4100, maximum_credit = 5900;
inline constexpr int bounded_kind = 3;
inline constexpr float drive_limit = .5f, fast_rms_limit = .20f;

struct RouterRow {
    std::array<double, 4> weight{};
    double bias = 0.;
};

struct Column {
    Linear<inputs, width> drive;
    float tau = 0.f, write = 0.f;
    std::array<Edge, edge_count> edges{};

    void load(std::istream& in, RouterRow& router) {
        drive.load(in);
        in.read(reinterpret_cast<char*>(router.weight.data()), sizeof(router.weight));
        in.read(reinterpret_cast<char*>(&router.bias), sizeof(router.bias));
        in.read(reinterpret_cast<char*>(&tau), sizeof(tau));
        in.read(reinterpret_cast<char*>(&write), sizeof(write));
        for (auto& e : edges) {
            in.read(reinterpret_cast<char*>(&e.source), sizeof(e.source));
            in.read(reinterpret_cast<char*>(&e.target), sizeof(e.target));
            in.read(reinterpret_cast<char*>(&e.weight), sizeof(e.weight));
            if (!in || e.source >= width || e.target >= width)
                throw std::runtime_error("invalid column edge");
        }
    }
};

struct Modulation {
    Linear<inputs, 1> gate;
    Feature rate{};

    void load(std::istream& in) {
        gate.load(in);
        in.read(reinterpret_cast<char*>(rate.data()), sizeof(rate));
    }
};

struct Slot {
    std::array<RouterRow, 16> router{};
    std::unique_ptr<Column[]> columns;
    std::unique_ptr<Modulation[]> modulation;
    std::unique_ptr<Feature[]> states;
    size_t size = 0;
    Context prototype{};
    Readout learner;
    bool ready = false, frozen = false, exhausted = false;

    void allocate(size_t n, bool gated) {
        size = n;
        columns = std::make_unique<Column[]>(n);
        states = std::make_unique<Feature[]>(n);
        if (gated) modulation = std::make_unique<Modulation[]>(n);
    }

    size_t dynamic_bytes() const {
        return size * (sizeof(Column) + sizeof(Feature) + (modulation ? sizeof(Modulation) : 0));
    }
};

struct Projection {
    unsigned support;
    double top, second;
};

inline Projection entmax15(std::array<double, 15>& scores, int n, double half_inverse_temperature) {
    std::sort(scores.begin(), scores.begin() + n, std::greater<double>{});
    const double highest = scores[0];
    double sum = 0., squares = 0., threshold = -1.;
    unsigned support = 1;
    // Equation for each sorted prefix: sum((z_i/2 - tau)^2) = 1.
    // Translation to the largest logit keeps all contributing prefix terms in [-1, 0].
    for (int i = 1; i < n; ++i) {
        const double z = (scores[i] - highest) * half_inverse_temperature;
        if (z <= threshold) break;
        support = i + 1;
        sum += z;
        squares += z * z;
        const double mean = sum / support;
        threshold = mean - std::sqrt(std::max(0., (1. - squares) / support + mean * mean));
    }
    const double runner_up = support == 1 ? 0. : (scores[1] - highest) * half_inverse_temperature - threshold;
    return {support, threshold * threshold, runner_up * runner_up};
}

struct Route {
    std::array<int, active> ids{-1, -1, -1};
    Vec<active> weights{};
    unsigned native_fast = 0;
};

struct RoutingAudit {
    std::array<uint64_t, 4> active_histogram{};
    std::array<uint64_t, 16> native_histogram{};
    std::array<uint64_t, 15> initial_visits{};
    uint64_t forward_macs = 0;

    void record(const Route& route, const Slot& s, bool gated, bool ent, bool bounded = false,
                bool floored_fast_gate = false) {
        const unsigned count = 3 - (route.ids[1] == -1);
        ++active_histogram[count];
        ++native_histogram[route.native_fast];
        for (int i = 0; s.size == 16 && i < 2; ++i)
            if (route.ids[i] >= 0) ++initial_visits[route.ids[i]];
        // Prefix sum of squares and squared mean, plus the squared top-2 roots.
        const auto solver = ent ? 2 * (route.native_fast - 1) + count - 1 : 0;
        forward_macs += fixed_mac + 4 * (s.size - 1) + solver
                      + count * (column_mac + (gated ? inputs + width : 0))
                      + (floored_fast_gate ? count - 1 : 0);
        if (bounded) {
            // The softsign denominator replaces the second blend product in
            // the delta-form update. Count the fast norm and normalized merge.
            forward_macs += 2 * width;
        }
    }
};

enum class MGUCentring { gate_and_drive, gate_only, none };

template<int BoundedKind, MGUCentring Centring = MGUCentring::gate_and_drive,
         int FastGateFloorPercent = 0, bool Tanh = false>
struct CandidateImpl {
    static constexpr bool convex_mgu = BoundedKind == diff_routing_v5::kind;
    static_assert(FastGateFloorPercent >= 0 && FastGateFloorPercent < 100);
    static_assert(!FastGateFloorPercent || convex_mgu);
    static_assert(!Tanh || convex_mgu);
    static constexpr float fast_gate_floor = FastGateFloorPercent / 100.f;
    static constexpr bool centered = BoundedKind == diff_routing_v4::kind || convex_mgu;
    static constexpr bool center_gate = centered && (!convex_mgu || Centring != MGUCentring::none);
    static constexpr bool center_drive = centered && (!convex_mgu || Centring == MGUCentring::gate_and_drive);
    const int kind;
    std::array<Slot, groups> slot;
    Linear<width, outputs> head;
    PredictiveCoding predictor;
    Context context{}, last_context{};
    double half_inverse_temperature = .5;
    unsigned dwell = 0, ticks = 0, open_group = 0, chosen = 0, allocated = 1, switches = 0;
    unsigned credit_limit = default_credit;
    bool growth_enabled = true, verify_isolation = false;
    Lesion lesion = Lesion::none;
    Route last_route;
    Feature last_feature{};
    uint64_t zero_checks = 0;

    explicit CandidateImpl(std::istream& in) : kind(read_kind(in)) {
        head.load(in);
        double temperature = 0.;
        in.read(reinterpret_cast<char*>(&temperature), sizeof(temperature));
        if (!(temperature > 0. && std::isfinite(temperature)))
            throw std::runtime_error("invalid temperature");
        half_inverse_temperature = .5 / temperature;
        slot[0].allocate(16, gated());
        for (int i = 0; i < 16; ++i) {
            slot[0].columns[i].load(in, slot[0].router[i]);
            if (gated()) slot[0].modulation[i].load(in);
            if (bounded()) {
                Feature row_sums{};
                for (const auto& e : slot[0].columns[i].edges)
                    row_sums[e.target] += std::abs(e.weight);
                for (const float sum : row_sums)
                    if (!(sum <= .800001f)) throw std::runtime_error("unbounded recurrent row");
                for (const float rate : slot[0].modulation[i].rate)
                    if (!(rate >= 0.f && rate <= 1.f)) throw std::runtime_error("invalid recurrent gain");
            }
        }
        if (!in) throw std::runtime_error("truncated checkpoint");
        slot[0].ready = true;
    }

    static int read_kind(std::istream& in) {
        char magic[8]{};
        uint32_t value = 3;
        in.read(magic, sizeof(magic));
        in.read(reinterpret_cast<char*>(&value), sizeof(value));
        if constexpr (convex_mgu)
            if (!std::memcmp(magic, "DFROUT05", 8) && value == diff_routing_v5::kind) return value;
        if constexpr (BoundedKind == diff_routing_v4::kind)
            if (!std::memcmp(magic, "DFROUT04", 8) && value == diff_routing_v4::kind) return value;
        if constexpr (BoundedKind == bounded_kind)
            if (!std::memcmp(magic, "DFROUT03", 8) && value == bounded_kind) return bounded_kind;
        if (std::memcmp(magic, "DFROUT02", 8) || value >= 3)
            throw std::runtime_error("invalid routing checkpoint");
        return static_cast<int>(value);
    }

    bool entmax() const { return kind != 0; }
    bool gated() const { return kind == 2 || bounded(); }
    bool bounded() const { return BoundedKind != 0 && kind == BoundedKind; }
    bool normalized_readout() const { return BoundedKind == bounded_kind && bounded(); }
    bool floored_fast_gate() const { return FastGateFloorPercent != 0 && bounded(); }
    unsigned columns() const { return 16 + 4 * (allocated - 1); }

    size_t bytes() const {
        size_t result = sizeof(CandidateImpl);
        for (const auto& s : slot) result += s.dynamic_bytes();
        return result;
    }

    void reserve() {
        if (allocated >= groups) throw std::runtime_error("growth limit");
        auto& s = slot[allocated++];
        s.allocate(4, gated());
        for (int i = 0; i < 4; ++i) {
            s.columns[i] = slot[0].columns[templates[i]];
            s.router[i] = slot[0].router[templates[i]];
            if (gated()) s.modulation[i] = slot[0].modulation[templates[i]];
        }
        if (entmax()) {
            // Reuse paired route differences around the recruited sensor equilibrium.
            // The third template competes when a local sensor excursion is large.
            auto& pair = s.router[1];
            auto& spare = s.router[2];
            const auto& anchor = s.router[0].weight;
            double norm = 0.;
            for (int j = 0; j < 4; ++j) {
                pair.weight[j] -= anchor[j];
                spare.weight[j] -= anchor[j];
                norm += std::abs(spare.weight[j]);
            }
            for (auto& w : spare.weight) w *= 1.5 / std::max(norm, 1.e-12);
            pair.bias -= s.router[0].bias;
            spare.bias = -2.5;
            s.router[0] = {};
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
        Context local = sample;
        if (ent && n != 15)
            for (int j = 0; j < 4; ++j) local[j] -= s.prototype[j];
        Route r;
        std::array<double, 15> scores{};
        double best = -std::numeric_limits<double>::infinity(), second = best;
        for (int i = 0; i < n; ++i) {
            const auto& c = s.router[i];
            const auto& w = c.weight;
            double score;
            if (ent) {
                score = w[0] * local[0] + w[1] * local[1] + w[2] * local[2] + w[3] * local[3] + c.bias;
                scores[i] = score;
            } else {
                score = static_cast<float>(w[0]) * local[0] + static_cast<float>(w[1]) * local[1]
                      + static_cast<float>(w[2]) * local[2] + static_cast<float>(w[3]) * local[3]
                      + static_cast<float>(c.bias);
            }
            if (score > best) {
                second = best; best = score;
                r.ids[1] = r.ids[0]; r.ids[0] = i;
            } else if (score > second) {
                second = score; r.ids[1] = i;
            }
        }
        r.weights = {.5f, .5f, 1.f};
        r.native_fast = 2;
        if (ent) {
            const auto p = entmax15(scores, n, half_inverse_temperature);
            const double normalizer = p.support > 2 ? p.top + p.second : 1.;
            r.weights[0] = static_cast<float>(p.top / normalizer);
            r.weights[1] = static_cast<float>(p.second / normalizer);
            r.native_fast = p.support;
            if (r.weights[1] == 0.f) r.ids[1] = -1;
        }
        r.ids[2] = n;
        return r;
    }

    const Frame& fast_gate_input(const Frame& x, const Slot& s, Frame& local) const {
        if constexpr (center_gate) {
            if (chosen) {
                local = diff_routing_v4::centered_input(x, s.prototype, slot[0].prototype);
                return local;
            }
        }
        return x;
    }

    static float fast_gate_modulation(float gate) {
        if constexpr (FastGateFloorPercent != 0)
            return fast_gate_floor + (1.f - fast_gate_floor) * gate;
        return gate;
    }

    Feature bounded_sparse(const Frame& x, Slot& s) {
        Feature fast{};
        Frame local;
        const auto& fast_input = fast_gate_input(x, s, local);
        constexpr float limit = centered ? diff_routing_v4::drive_limit : drive_limit;
        for (int lane = 0; lane < active; ++lane) {
            const int index = last_route.ids[lane];
            if (index < 0) continue;
            const bool slow = lane == 2;
            const float w = last_route.weights[lane];
            const auto& c = s.columns[index];
            const auto& m = s.modulation[index];
            const auto& gate_input = slow ? x : fast_input;
            auto drive = c.drive(center_drive ? gate_input : x);
            auto& state = s.states[index];
            if constexpr (!convex_mgu)
                for (float& v : drive) v /= 1.f + (1.f / limit) * std::abs(v);
            for (const auto& e : c.edges) drive[e.target] += e.weight * state[e.source];
            const float remainder = 1.f - w;
            const float exposure = slow ? 1.f : w * (2.f - w) * (1.f + remainder * remainder);
            const float raw_gate = sigmoid(m.gate(gate_input)[0]);
            const float modulation = slow ? raw_gate : fast_gate_modulation(raw_gate);
            const float gate = (convex_mgu ? std::min(exposure, 1.f) : exposure) * modulation;
            for (int j = 0; j < width; ++j) {
                const float gain = m.rate[j] * gate;
                if constexpr (convex_mgu)
                    state[j] = diff_routing_v5::update<Tanh>(state[j], drive[j], gain);
                else
                    state[j] += gain * (drive[j] - state[j]);
            }
            if (!slow && lesion != Lesion::fast)
                for (int j = 0; j < width; ++j) fast[j] += w * state[j];
            if (slow && lesion != Lesion::slow && centered)
                for (int j = 0; j < width; ++j) fast[j] += state[j];
            if (slow && !centered) {
                const float inv = 1.f / std::sqrt(1.f + dot(fast, fast) / (width * fast_rms_limit * fast_rms_limit));
                for (int j = 0; j < width; ++j)
                    fast[j] = fast[j] * inv + (lesion == Lesion::slow ? 0.f : state[j]);
            }
        }
        return fast;
    }

    Feature sparse(const Frame& x, const Context& sample) {
        auto& s = slot[chosen];
        last_route = route(s, sample);
        if constexpr (BoundedKind != 0)
            if (bounded()) return bounded_sparse(x, s);
        const bool writing = x[47] > .5f, ent = entmax();
        Feature z{};
        for (int lane = 0; lane < active; ++lane) {
            const int index = last_route.ids[lane];
            if (index < 0) continue;
            const float w = last_route.weights[lane];
            const bool slow = lane == 2;
            const bool muted = slow ? lesion == Lesion::slow : lesion == Lesion::fast;
            const auto& c = s.columns[index];
            auto drive = c.drive(x);
            auto& state = s.states[index];
            const float remainder = 1.f - w;
            const float exposure = !ent || slow ? 1.f : w * (2.f - w) * (1.f + remainder * remainder);
            if (gated()) {
                const auto& m = s.modulation[index];
                for (const auto& e : c.edges) drive[e.target] += e.weight * state[e.source];
                const float gate = exposure * sigmoid(m.gate(x)[0]);
                for (int j = 0; j < width; ++j) {
                    const float gain = m.rate[j] * gate;
                    state[j] = (1.f - gain) * state[j] + gain * drive[j];
                    if (!muted) z[j] += w * state[j];
                }
            } else {
                const auto v = drive;
                for (const auto& e : c.edges) drive[e.target] += e.weight * v[e.source];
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
        return z;
    }

    Output step(const Frame& x) { return evaluate(x, nullptr); }
    Output step_and_learn(const Frame& x, const Feedback& f) { return evaluate(x, &f); }

    Output evaluate(const Frame& raw, const Feedback* f) {
        const auto sample = observed_context(raw);
        const float distance = select(sample);
        std::array<Feature, 16> before;
        const auto& s = slot[chosen];
        if (verify_isolation) std::copy_n(s.states.get(), s.size, before.begin());
        last_feature = sparse(predictor.apply(raw), sample);
        if (verify_isolation) {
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
            for (int j = 0; j < 4; ++j) s.prototype[j] += .0075f * (context[j] - s.prototype[j]);
            if (s.learner.samples >= credit_limit) {
                const bool covered = std::ranges::all_of(s.learner.hits, [](unsigned n) { return n != 0; });
                s.exhausted = !covered && s.learner.samples >= std::max(maximum_credit, credit_limit);
                s.frozen = covered || s.exhausted;
            }
        }
        if (!growth_enabled || !slot[open_group].frozen || allocated >= groups) return;
        const float slow_delta = std::abs(context[0] - last_context[0]) + std::abs(context[1] - last_context[1]);
        last_context = context;
        dwell = distance > .85f && slow_delta < .035f ? dwell + 1 : 0;
        if (dwell < 96) return;
        reserve();
        activate(allocated - 1, context);
        dwell = 0;
    }
};

using Candidate = CandidateImpl<0>;

}  // namespace diff_routing
