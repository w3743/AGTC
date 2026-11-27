#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <vector>

namespace freetopo::v1 {

inline constexpr int inputs = 48, width = 56, classes = 8, outputs = 10;
inline constexpr int active = 3, groups = 5, edge_count = 32, max_columns = 32;
inline constexpr unsigned feedback_delay = 8, max_age = 8400, min_age = 3600, min_physical = 600;
template <std::size_t N> using Vec = std::array<float, N>;
using Frame = Vec<inputs>;
using Feature = Vec<width>;
using Output = Vec<outputs>;
using Context = Vec<4>;
using Cue = Vec<13>;
using Residual = Vec<2>;

enum class RoutingMode : std::uint32_t { Entmax15, TopK };
enum class RecurrenceMode : std::uint32_t { FlooredSoftsignMGU, FlooredTanhMGU };
enum class ContextRouting { joint, cues_only, residual_only, disabled };
enum class Lesion { none, fast, slow };

enum class ApoptosisPolicy { None, NaiveTTL, MemoryCurve };

struct ApoptosisConfig {
    ApoptosisPolicy policy = ApoptosisPolicy::None;
    std::uint32_t ttl_ticks = 12000;
    float s_min = 1.f, s_prob = 800.f, s_cons = 12000.f, s_max = 128000.f;
    float r_death_prob = .15f, r_death_cons = .10f, alpha = 3.f;
    std::uint32_t min_gap = 256, confirm_ticks = 16;
    std::uint32_t fresh_feedback_ticks = 64, probation_timeout = max_age;
};

enum class ApoptosisEventKind { none, natural_death, pressure_eviction, spacing_boost };

struct ApoptosisEvent {
    ApoptosisEventKind kind = ApoptosisEventKind::none;
    std::uint64_t tick = 0;
    unsigned slot = 0;
    std::uint32_t generation = 0;
    float retrievability = 0.f, old_stability = 0.f, new_stability = 0.f;
};

template <std::size_t N>
inline float dot(const Vec<N>& a, const Vec<N>& b) {
    float sum = 0.f;
    for (std::size_t i = 0; i < N; ++i) sum += a[i] * b[i];
    return sum;
}

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

template <std::size_t N>
inline float inverse_norm(const Vec<N>& x) {
    return 1.f / std::sqrt(std::max(dot(x, x), 1.e-7f));
}

template <int In, int Out>
struct Linear {
    std::array<Vec<In>, Out> weight{};
    Vec<Out> bias{};

    Vec<Out> operator()(const Vec<In>& x) const {
        Vec<Out> y{};
        for (int j = 0; j < Out; ++j) y[j] = dot(weight[j], x) + bias[j];
        return y;
    }
};

struct Edge { std::uint32_t source{}, target{}; float weight{}; };
struct RouterRow { std::array<double, 4> weight{}; double bias{}; };

struct Column {
    Linear<inputs, width> drive;
    RouterRow router;
    std::array<Edge, edge_count> edges;
    Linear<inputs, 1> gate;
    Feature rate;
};

struct DeltaSlotConfig {
    static constexpr int keys = 8, values = 16;
    bool enabled = false;
};

struct Model {
    RoutingMode routing = RoutingMode::Entmax15;
    RecurrenceMode recurrence = RecurrenceMode::FlooredSoftsignMGU;
    DeltaSlotConfig delta;
    double half_inverse_temperature = .5;
    Linear<width, outputs> head;
    std::array<Column, 16> columns{};
};

namespace detail {

inline constexpr char magic[] = "FTOPv1\r\n";
inline constexpr std::uint32_t payload_size = (width + 1) * outputs * 4 + 8 + 16 *
    ((inputs + 1) * width * 4 + 5 * 8 + edge_count * 12 + (inputs + 1 + width) * 4);

inline std::uint64_t unpack(std::span<const unsigned char> bytes) {
    std::uint64_t bits = 0;
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bits |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
    return bits;
}

struct Reader {
    std::span<const unsigned char> bytes;
    std::size_t offset = 0;
    bool valid = true;

    std::uint64_t next(std::size_t n) {
        if (n > bytes.size() - offset) { valid = false; return 0; }
        const auto value = unpack(bytes.subspan(offset, n));
        offset += n;
        return value;
    }

    float f32() {
        static_assert(sizeof(float) == 4);
        const auto bits = static_cast<std::uint32_t>(next(4));
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        if (!std::isfinite(value) || std::abs(value) > 1.e6f) valid = false;
        return value;
    }

    double f64() {
        static_assert(sizeof(double) == 8);
        const auto bits = next(8);
        double value;
        std::memcpy(&value, &bits, sizeof(value));
        if (!std::isfinite(value) || std::abs(value) > 1.e6) valid = false;
        return value;
    }

    template <int In, int Out>
    void linear(Linear<In, Out>& layer) {
        for (auto& row : layer.weight)
            for (float& value : row) value = f32();
        for (float& value : layer.bias) value = f32();
    }
};

inline bool read_model(std::istream& in, Model& model) {
    std::array<unsigned char, 32> header{};
    if (!in.read(reinterpret_cast<char*>(header.data()), header.size()) ||
        std::memcmp(header.data(), magic, 8) != 0) return false;
    Reader fields{std::span<const unsigned char>(header).subspan(8)};
    const auto version = fields.next(4);
    const auto routing = fields.next(4);
    const auto recurrence = fields.next(4);
    const auto delta = fields.next(4);
    const auto size = fields.next(4);
    const auto checksum = fields.next(4);
    if (version != 1 || routing > 1 || recurrence > 1 || delta > 1 || size != payload_size) return false;
    std::vector<unsigned char> payload(payload_size);
    if (!in.read(reinterpret_cast<char*>(payload.data()), payload.size()) ||
        in.peek() != std::istream::traits_type::eof() || in.bad()) return false;
    std::uint32_t hash = 2166136261u;
    for (const auto byte : payload) hash = (hash ^ byte) * 16777619u;
    if (hash != checksum) return false;

    model.routing = static_cast<RoutingMode>(routing);
    model.recurrence = static_cast<RecurrenceMode>(recurrence);
    model.delta.enabled = delta != 0;
    Reader data{payload};
    data.linear(model.head);
    const auto temperature = data.f64();
    if (!(temperature >= 1.e-6)) return false;
    model.half_inverse_temperature = .5 / temperature;
    for (auto& column : model.columns) {
        data.linear(column.drive);
        for (auto& value : column.router.weight) value = data.f64();
        column.router.bias = data.f64();
        Feature row_sum{};
        for (auto& edge : column.edges) {
            edge.source = static_cast<std::uint32_t>(data.next(4));
            edge.target = static_cast<std::uint32_t>(data.next(4));
            edge.weight = data.f32();
            if (edge.source >= width || edge.target >= width) return false;
            row_sum[edge.target] += std::abs(edge.weight);
        }
        for (const auto sum : row_sum)
            if (sum > .800001f) return false;
        data.linear(column.gate);
        for (auto& value : column.rate) {
            value = data.f32();
            if (!(value >= 0.f && value <= 1.f)) return false;
        }
    }
    return data.valid && data.offset == payload.size();
}

}  // namespace detail

struct Projection {
    std::array<double, 15> weights{};
    unsigned support = 0;
};

// Exact sorted-prefix solution of sum(max(0, z_i/2 - tau)^2) = 1.
// Translation to the largest logit keeps contributing prefix terms in [-1, 0].
// The input is a descending list of finite logits, pre-scaled by positive temperature.
inline Projection entmax15(std::span<const double> sorted, double half_inverse_temperature) {
    Projection result;
    if (sorted.empty() || sorted.size() > result.weights.size()) return result;
    const double highest = sorted.front();
    double sum = 0., squares = 0., threshold = -1.;
    result.support = 1;
    for (std::size_t i = 1; i < sorted.size(); ++i) {
        const double z = (sorted[i] - highest) * half_inverse_temperature;
        if (z <= threshold) break;
        result.support = static_cast<unsigned>(i + 1);
        sum += z;
        squares += z * z;
        const double mean = sum / result.support;
        threshold = mean - std::sqrt(std::max(0., (1. - squares) / result.support + mean * mean));
    }
    for (unsigned i = 0; i < result.support; ++i) {
        const double root = (sorted[i] - highest) * half_inverse_temperature - threshold;
        result.weights[i] = root * root;
    }
    return result;
}

struct Route {
    std::array<int, active> ids{-1, -1, -1};
    Vec<active> weights{};
    unsigned native_fast = 0;
};

struct DeltaEvent {
    int write_key = -1, read_key = -1;
    Vec<DeltaSlotConfig::values> value{};
    float gate = 0.f;
};

struct DeltaSlot {
    std::array<Vec<DeltaSlotConfig::values>, DeltaSlotConfig::keys> value{};

    void write(const DeltaEvent& event) {
        if (event.write_key < 0 || event.write_key >= DeltaSlotConfig::keys ||
            !std::isfinite(event.gate) || event.gate <= 0.f) return;
        for (const float x : event.value)
            if (!std::isfinite(x)) return;
        auto& row = value[event.write_key];
        for (std::size_t i = 0; i < row.size(); ++i) {
            const float target = std::clamp(event.value[i], -1.f, 1.f);
            row[i] = event.gate >= 1.f ? target : row[i] + event.gate * (target - row[i]);
        }
    }

    Vec<DeltaSlotConfig::values> read(int key) const {
        return key >= 0 && key < DeltaSlotConfig::keys ? value[key] : Vec<DeltaSlotConfig::values>{};
    }
};

// The front end follows EdgeSelfGen-Scale; the learner and context statistics
// follow EdgeSelfGen-Adv. They have no dependencies on the experiment fixtures.
struct PredCode {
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
struct RobustReadout {
    std::array<Feature, classes> center{};
    std::array<uint32_t, classes> hits{};
    std::array<Vec<width + 1>, 2> correction{};
    Vec<width + 1> covariance{};
    unsigned physical = 0, labels = 0, clipped = 0, discounted = 0, covered = 0;

    RobustReadout() { covariance.fill(4.f); }

    Output predict(Output y, const Feature& z) const {
        for (int i = 0; i < 2; ++i) {
            float value = correction[i][width];
            for (int j = 0; j < width; ++j) value += correction[i][j] * z[j];
            y[classes + i] += value;
        }
        if (covered) {
            const float inv = inverse_norm(z);
            for (int i = 0; i < classes; ++i) {
                if (hits[i]) y[i] = 8.f * inv * dot(center[i], z) + .0175f * y[i];
                else y[i] = -.33f + .12f * std::clamp(y[i], -4.f, 4.f);
            }
        }
        return y;
    }

    void learn_label(int label, const Feature& z) {
        const float inv = inverse_norm(z);
        auto& c = center[label];
        unsigned& n = hits[label];
        const float own = inv * dot(c, z);
        float other = -1.f;
        for (int i = 0; i < classes; ++i)
            if (i != label && hits[i] >= 2) other = std::max(other, inv * dot(center[i], z));
        const float confidence = n >= 2 ? std::clamp(1.f + 3.4f * (own - other + .12f), .08f, 1.f) : 1.f;
        discounted += confidence < .999f;
        ++labels;
        covered += n == 0;
        const float rate = (n == 0 ? 1.f : n < 4 ? .38f : .16f) * confidence;
        for (int j = 0; j < width; ++j) c[j] += rate * (inv * z[j] - c[j]);
        const float normalize = inverse_norm(c);
        for (float& v : c) v *= normalize;
        ++n;
    }

    void learn_physical(const Residual& target, const Feature& z, const Output& uncorrected) {
        ++physical;
        Vec<2> error{};
        for (int i = 0; i < 2; ++i) {
            float estimate = uncorrected[classes + i] + correction[i][width];
            for (int j = 0; j < width; ++j) estimate += correction[i][j] * z[j];
            error[i] = target[i] - estimate;
        }
        constexpr float delta = .18f, decay = .9995f;
        const float magnitude = std::max(std::abs(error[0]), std::abs(error[1]));
        const float confidence = std::clamp(delta / std::max(magnitude, delta), .03f, 1.f);
        clipped += magnitude > delta;
        Vec<width + 1> gain{};
        float innovation = decay / confidence;
        for (int j = 0; j <= width; ++j) {
            const float x = j == width ? 1.f : z[j];
            gain[j] = covariance[j] * x;
            innovation += gain[j] * x;
        }
        const float inv = 1.f / innovation;
        for (int j = 0; j <= width; ++j) {
            const float x = j == width ? 1.f : z[j];
            gain[j] *= inv;
            covariance[j] = std::clamp(covariance[j] * (1.f - gain[j] * x) / decay, .002f, 10.f);
        }
        for (int i = 0; i < 2; ++i) {
            const float bounded = std::clamp(error[i], -delta, delta);
            for (int j = 0; j <= width; ++j)
                correction[i][j] = std::clamp(correction[i][j] + bounded * gain[j], -2.f, 2.f);
        }
    }
};

struct CueBank {
    std::array<Cue, 8> center{};
    unsigned size = 0;

    float similarity(const Cue& cue, unsigned first = 0, unsigned last = classes) const {
        float closest = 0.f;
        for (unsigned i = first; i < std::min(size, last); ++i)
            closest = std::max(closest, std::abs(dot(center[i], cue)));
        return closest;
    }

    void learn(const Cue& cue) {
        unsigned nearest = 0;
        float best = -2.f;
        for (unsigned i = 0; i < size; ++i) {
            const float score = dot(center[i], cue);
            if (score > best) { best = score; nearest = i; }
        }
        if (best < .84f) {
            if (size < center.size()) center[size++] = cue;
            return;
        }
        auto& c = center[nearest];
        for (unsigned j = 0; j < c.size(); ++j) c[j] += .19f * (cue[j] - c[j]);
        const float inv = inverse_norm(c);
        for (float& v : c) v *= inv;
    }
};

struct CueWindow {
    enum class Event { none, preview, complete };

    Cue near{}, camera{};
    std::array<unsigned, 26> counts{};
    unsigned age = 0;
    bool writing = false;

    Event step(const Frame& raw, Cue& cue) {
        const bool write = raw[47] > .5f;
        if (write) {
            if (!writing) { near = {}; camera = {}; counts = {}; age = 0; }
            ++age;
            for (int i = 0; i < 26; ++i) {
                const float v = raw[18 + i];
                if (v == 0.f || std::abs(v) > 2.35f) continue;
                (i < 13 ? near[i] : camera[i - 13]) += v;
                ++counts[i];
            }
        }
        const bool ended = writing && !write;
        writing = write;
        if (!ended && (!write || age != 3)) return Event::none;
        Cue x{}, visual{};
        for (int j = 0; j < 13; ++j) {
            x[j] = near[j] / std::max(1u, counts[j]);
            visual[j] = camera[j] / std::max(1u, counts[j + 13]);
        }
        if (dot(x, x) < .25f) return Event::none;
        const float agreement = dot(x, visual) * inverse_norm(x) * inverse_norm(visual);
        if (agreement > .56f)
            for (int j = 0; j < 13; ++j) x[j] += .30f * visual[j];
        const float inv = inverse_norm(x);
        for (int j = 0; j < 13; ++j) cue[j] = x[j] * inv;
        return ended ? Event::complete : Event::preview;
    }
};
struct Innovations {
    Context prev{};
    Residual moment{}, energy{.05f, .01f};

    Residual step(const Context& o) {
        // Reference one-step forecast with a zero intercept. The router receives
        // innovation cross-moments, never the mean or instantaneous position.
        const float e0 = std::clamp(o[0] - (.925f * prev[0] + .018f * prev[1] + .055f * o[2]), -.45f, .45f);
        const float e1 = std::clamp(o[1] - (.925f * prev[1] - .018f * prev[0] + .055f * o[3]), -.45f, .45f);
        constexpr float rate = .004f;
        const Residual products{e0 * o[2] + e1 * o[3], e0 * prev[1] - e1 * prev[0]};
        const Residual strengths{o[2] * o[2] + o[3] * o[3], prev[0] * prev[0] + prev[1] * prev[1]};
        Residual result;
        for (int j = 0; j < 2; ++j) {
            moment[j] += rate * (products[j] - moment[j]);
            energy[j] += rate * (strengths[j] - energy[j]);
            result[j] = moment[j] / std::max(energy[j], .008f);
        }
        prev = o;
        return result;
    }
};

struct Group {
    RobustReadout learner;
    CueBank cues;
    Residual residual{};
    Context equilibrium{};
    DeltaSlot delta;
    std::uint64_t start = 0, freeze = 0;
    bool capped = false, spacing_evidence = false;
    bool active = false, pinned = false;
    std::uint32_t generation = 0, idle_ticks = 0, confirm_streak = 0;
    float stability = 0.f, wakeup_r = 0.f, quality_sum = 0.f;
    std::uint64_t feedback_tick = 0;

    float retrievability() const {
        if (!active) return 0.f;
        if (pinned || !idle_ticks || stability == 0.f) return 1.f;
        return stability / (stability + static_cast<float>(idle_ticks));
    }
};

struct Delivery {
    std::uint64_t source = 0;
    bool physical = false;
    Residual target{};
    int label = -1;
};

struct Ticket {
    Feature z{};
    Output base{};
    std::uint64_t source = 0;
    unsigned group = 0;
    bool pending = false;
    std::uint32_t bank_generation = 0;
    Residual prediction{};
};

class Runtime {
public:
    Model model;
    std::array<Group, groups> bank{};
    std::array<Feature, max_columns> states{};
    Route last_route;
    Feature last_feature{};
    Vec<DeltaSlotConfig::values> delta_read{};
    unsigned chosen = 0, allocated = 1, open_group = 0;
    std::uint64_t tick = 0, switches = 0, stale = 0, frozen_deliveries = 0;
    std::uint64_t natural_deaths = 0, pressure_evictions = 0, spacing_boosts = 0;
    std::uint64_t dead_or_recycled_deliveries = 0;
    ApoptosisEvent last_apoptosis_event;
    bool growth = true, consolidate = true;
    ContextRouting context_routing = ContextRouting::joint;
    Lesion lesion = Lesion::none;

    Runtime() { bank[0].active = bank[0].pinned = true; }

    // Configure before streaming or after a successful load. Checkpoints never carry policy state.
    bool configure_apoptosis(const ApoptosisConfig& config) {
        if (tick || allocated != 1 || (config.policy != ApoptosisPolicy::None &&
            config.policy != ApoptosisPolicy::NaiveTTL && config.policy != ApoptosisPolicy::MemoryCurve)) return false;
        if (config.policy == ApoptosisPolicy::MemoryCurve &&
            (!(config.s_min > 0.f && config.s_min <= config.s_prob && config.s_prob <= config.s_cons &&
               config.s_cons <= config.s_max && std::isfinite(config.s_max)) ||
             !(config.r_death_prob > 0.f && config.r_death_prob < 1.f &&
               config.r_death_cons > 0.f && config.r_death_cons <= config.r_death_prob) ||
             !(config.alpha >= 0.f && std::isfinite(config.alpha)) ||
             !config.min_gap || !config.confirm_ticks || !config.probation_timeout)) return false;
        apoptosis_ = config;
        return true;
    }

    const ApoptosisConfig& apoptosis_config() const { return apoptosis_; }

    // Failed loads keep the previous model and streaming state intact.
    bool load(std::istream& in) {
        Model loaded;
        if (!detail::read_model(in, loaded)) return false;
        model = loaded;
        bank = {};
        bank[0].active = bank[0].pinned = true;
        states = {};
        last_route = {};
        last_feature = {};
        delta_read = {};
        predictor_ = {};
        tickets_ = {};
        routers_ = {};
        window_ = {};
        innovations_ = {};
        latest_ = candidate_ = {};
        pending_residual_ = {};
        match_ = partial_match_ = {};
        pending_cue_ = CueWindow::Event::none;
        novelty_ = 0;
        have_cue_ = false;
        spacing_match_ = spacing_allowed_ = spacing_evidence_ = false;
        routing_quality_ = 0.f;
        chosen = open_group = 0;
        allocated = 1;
        tick = switches = stale = frozen_deliveries = 0;
        natural_deaths = pressure_evictions = spacing_boosts = dead_or_recycled_deliveries = 0;
        last_apoptosis_event = {};
        return true;
    }

    unsigned columns() const { return 12 + 4 * allocated; }
    const Vec<groups>& context_match() const { return match_; }
    const Residual& residual_moment() const { return innovations_.moment; }
    unsigned novelty_count() const { return novelty_; }

    // Install a fresh bank without changing the current output or incumbent states.
    // All four lanes share immutable template weights and start with exact zero state.
    bool recruit(const Context& equilibrium, const Cue& cue = {}, const Residual& residual = {},
                 int donor = -1) {
        if (donor < -1 || donor >= groups || (donor >= 0 && !bank[donor].active)) return false;
        for (float x : equilibrium)
            if (!std::isfinite(x) || std::abs(x) > 3.f) return false;
        for (float x : cue)
            if (!std::isfinite(x) || std::abs(x) > 1.f) return false;
        for (float x : residual)
            if (!std::isfinite(x) || std::abs(x) > 1.e6f) return false;
        const unsigned index = recruit_slot();
        if (index == groups) return false;
        ++allocated;
        open_group = index;
        auto& group = bank[index];
        const auto generation = group.generation + 1;
        group = Group{};
        group.active = true;
        group.generation = generation;
        if (apoptosis_.policy == ApoptosisPolicy::MemoryCurve) group.stability = apoptosis_.s_prob;
        group.start = tick;
        group.equilibrium = equilibrium;
        group.residual = residual;
        if (donor >= 0 && static_cast<unsigned>(donor) != index) group.cues = bank[donor].cues;
        if (dot(cue, cue) > 0.f) group.cues.learn(cue);
        match_[index] = 1.f;
        for (unsigned i = 0; i < 4; ++i) states[12 + 4 * index + i] = {};

        auto& rows = routers_[index - 1];
        for (unsigned i = 0; i < rows.size(); ++i)
            rows[i] = model.columns[templates_[i]].router;
        if (model.routing == RoutingMode::Entmax15) {
            double norm = 0.;
            for (int j = 0; j < 4; ++j) {
                rows[1].weight[j] -= rows[0].weight[j];
                rows[2].weight[j] -= rows[0].weight[j];
                norm += std::abs(rows[2].weight[j]);
            }
            for (double& w : rows[2].weight) w *= 1.5 / std::max(norm, 1.e-12);
            rows[1].bias -= rows[0].bias;
            rows[2].bias = -2.5;
            rows[0] = {};
        }
        return true;
    }

    Output step(const Frame& frame, const DeltaEvent* delta = nullptr) {
        return apoptosis_.policy == ApoptosisPolicy::None ? evaluate<false>(frame, false, nullptr, delta)
                                                         : evaluate<true>(frame, false, nullptr, delta);
    }

    Output step_and_learn(const Frame& frame, const Delivery* feedback = nullptr,
                          const DeltaEvent* delta = nullptr) {
        return apoptosis_.policy == ApoptosisPolicy::None ? evaluate<false>(frame, true, feedback, delta)
                                                         : evaluate<true>(frame, true, feedback, delta);
    }

private:
    inline static constexpr std::array<int, 4> templates_{0, 5, 10, 15};
    ApoptosisConfig apoptosis_;
    PredCode predictor_;
    std::array<Ticket, feedback_delay + 1> tickets_{};
    std::array<std::array<RouterRow, 3>, groups - 1> routers_{};
    CueWindow window_;
    Innovations innovations_;
    Cue latest_{}, candidate_{};
    Residual pending_residual_{};
    Vec<groups> match_{}, partial_match_{};
    CueWindow::Event pending_cue_ = CueWindow::Event::none;
    unsigned novelty_ = 0;
    bool have_cue_ = false;
    bool spacing_match_ = false, spacing_allowed_ = false, spacing_evidence_ = false;
    float routing_quality_ = 0.f;

    static Context observed_context(const Frame& raw) {
        Context result{};
        for (int axis = 0, start = 0; axis < 4; ++axis) {
            const int end = start + (axis < 2 ? 6 : 3);
            float sum = 0.f, count = 0.f;
            for (; start < end; ++start) {
                const float x = raw[start];
                if (x == 0.f || std::abs(x) > 3.f) continue;
                sum += x;
                count += 1.f;
            }
            result[axis] = count > 0.f ? sum / count : 0.f;
        }
        return result;
    }

    static float residual_distance(const Residual& a, const Residual& b) {
        const float gain = (a[0] - b[0]) / .075f, coupling = (a[1] - b[1]) / .23f;
        return gain * gain + coupling * coupling;
    }

    static constexpr auto last_generation_ = std::numeric_limits<std::uint32_t>::max();

    void retire(unsigned slot, ApoptosisEventKind kind, float r) {
        auto& group = bank[slot];
        const auto generation = group.generation + 1;
        last_apoptosis_event = {kind, tick, slot, generation, r, group.stability, 0.f};
        group = Group{};
        group.learner.covariance = {};
        group.generation = generation;
        for (unsigned i = 0; i < 4; ++i) states[12 + 4 * slot + i] = {};
        routers_[slot - 1] = {};
        match_[slot] = partial_match_[slot] = 0.f;
        if (open_group == slot) open_group = groups;
        --allocated;
        if (kind == ApoptosisEventKind::natural_death) ++natural_deaths;
        else ++pressure_evictions;
    }

    unsigned recruit_slot() {
        if (apoptosis_.policy == ApoptosisPolicy::None) return allocated;
        // Reserve one generation for retirement. Exhausted slots cannot alias old tickets.
        for (unsigned slot = 1; slot < groups; ++slot)
            if (!bank[slot].active && bank[slot].generation < last_generation_ - 1) return slot;
        if (allocated != groups) return groups;
        unsigned victim = groups;
        const bool curve = apoptosis_.policy == ApoptosisPolicy::MemoryCurve;
        float lowest = 0.f, victim_r = 1.f;
        std::uint32_t oldest = 0;
        for (unsigned slot = 1; slot < groups; ++slot) {
            const auto& group = bank[slot];
            if (slot == chosen || group.pinned || group.generation >= last_generation_ - 2) continue;
            const float r = curve ? group.retrievability() : 1.f;
            const float relative_s = curve ? group.stability / apoptosis_.s_cons : 1.f;
            const float value = r * relative_s * relative_s;
            if (victim == groups || (curve ? value < lowest : group.idle_ticks > oldest)) {
                victim = slot;
                lowest = value;
                victim_r = r;
                oldest = group.idle_ticks;
            }
        }
        if (victim != groups) retire(victim, ApoptosisEventKind::pressure_eviction, victim_r);
        return victim;
    }

    template <bool Lifecycle>
    void compete(const Frame& raw, const Context& sample, bool learn) {
        const auto residual = innovations_.step(sample);
        Cue cue{};
        const auto update = window_.step(raw, cue);
        const bool completed = pending_cue_ == CueWindow::Event::complete;
        // Two ticks of bounded work per event; publish both halves together.
        if (pending_cue_ != CueWindow::Event::none) {
            have_cue_ = true;
            for (unsigned g = 0; g < groups; ++g)
                match_[g] = std::max(partial_match_[g], bank[g].cues.similarity(latest_, classes / 2));
        }
        pending_cue_ = update;
        if (update != CueWindow::Event::none) {
            latest_ = cue;
            for (unsigned g = 0; g < groups; ++g)
                partial_match_[g] = bank[g].cues.similarity(latest_, 0, classes / 2);
        }

        unsigned winner = 0;
        float best = 1.e6f, runner_up = best;
        float winner_physical = 0.f;
        bool winner_uses_cue = false;
        bool familiar = false;
        constexpr float cue_match = .70f, physical_match = 1.12f;
        for (unsigned g = 0; g < groups; ++g) {
            if (Lifecycle ? !bank[g].active : g >= allocated) continue;
            const auto& group = bank[g];
            const float physical = context_routing == ContextRouting::cues_only
                ? 0.f : residual_distance(residual, group.residual);
            const bool use_cue = have_cue_ && context_routing != ContextRouting::residual_only && group.cues.size;
            const float cue_cost = use_cue ? 15.f * std::max(0.f, cue_match - match_[g]) : 0.f;
            const float score = cue_cost + std::min(4.f, physical);
            if (score < best) {
                if constexpr (Lifecycle) {
                    runner_up = best;
                    winner_physical = physical;
                    winner_uses_cue = use_cue;
                }
                winner = g;
                best = score;
            } else if constexpr (Lifecycle) runner_up = std::min(runner_up, score);
            familiar |= (!use_cue || match_[g] >= .515f) && physical <= physical_match;
        }

        const bool has_open = !Lifecycle || open_group < groups;
        if (learn && has_open && !bank[open_group].freeze && winner == open_group) {
            auto& open = bank[open_group];
            if (completed) {
                open.cues.learn(latest_);
                match_[open_group] = open.cues.similarity(latest_);
            }
            for (int j = 0; j < 2; ++j) open.residual[j] += .0035f * (residual[j] - open.residual[j]);
            if (open_group)
                for (int j = 0; j < 4; ++j) open.equilibrium[j] += .0035f * (sample[j] - open.equilibrium[j]);
        }
        // A pressure eviction may only consider losers of this tick's competition.
        switches += winner != chosen;
        chosen = winner;
        if (learn && (!has_open || bank[open_group].freeze) && completed && growth &&
            (Lifecycle || allocated < groups)) {
            if (familiar) novelty_ = 0;
            else {
                const bool consistent = novelty_ && (context_routing == ContextRouting::residual_only ||
                    std::abs(dot(candidate_, latest_)) > .48f) && (context_routing == ContextRouting::cues_only ||
                    residual_distance(pending_residual_, residual) < .65f);
                novelty_ = consistent ? novelty_ + 1 : 1;
                candidate_ = latest_;
                pending_residual_ = residual;
                if (novelty_ >= 2) {
                    int donor = -1;
                    float similarity = .85f;
                    if (context_routing == ContextRouting::joint) {
                        for (unsigned g = 0; g < (Lifecycle ? groups : allocated); ++g) {
                            if (Lifecycle && !bank[g].active) continue;
                            if (match_[g] <= similarity) continue;
                            similarity = match_[g];
                            donor = static_cast<int>(g);
                        }
                    }
                    if (recruit(sample, candidate_, pending_residual_, donor)) novelty_ = 0;
                }
            }
        }
        if constexpr (Lifecycle) {
            if (apoptosis_.policy != ApoptosisPolicy::MemoryCurve || !chosen) return;
            const bool dynamics_only = context_routing == ContextRouting::residual_only;
            const bool cue_agrees = winner_uses_cue && match_[chosen] >= cue_match;
            spacing_match_ = (dynamics_only || cue_agrees) && winner_physical <= physical_match;
            spacing_allowed_ = spacing_match_ && open_group == groups && !novelty_;
            if (!spacing_allowed_) return;
            // A latched cue can agree during fallback until the next write. Require
            // fresh, completed evidence from inside the same uninterrupted streak.
            spacing_evidence_ = dynamics_only ? winner_physical < .65f : completed;
            if (bank[chosen].idle_ticks >= apoptosis_.min_gap)
                routing_quality_ = std::clamp(.25f * (runner_up - best), 0.f, 1.f) *
                    (1.f - .25f * winner_physical);
        }
    }

    Route route(const Context& sample) const {
        const int n = chosen ? 3 : 15;
        const bool ent = model.routing == RoutingMode::Entmax15;
        Context local = sample;
        if (ent && chosen)
            for (int j = 0; j < 4; ++j) local[j] -= bank[chosen].equilibrium[j];
        std::array<double, 15> scores{};
        double best = -1.e20, second = best;
        Route result;
        for (int i = 0; i < n; ++i) {
            const auto& row = chosen ? routers_[chosen - 1][i] : model.columns[i].router;
            const auto& w = row.weight;
            double score;
            if (ent) {
                score = w[0] * local[0] + w[1] * local[1] + w[2] * local[2] + w[3] * local[3] + row.bias;
                scores[i] = score;
            } else {
                score = static_cast<float>(w[0]) * local[0] + static_cast<float>(w[1]) * local[1]
                    + static_cast<float>(w[2]) * local[2] + static_cast<float>(w[3]) * local[3]
                    + static_cast<float>(row.bias);
            }
            if (score > best) {
                second = best;
                best = score;
                result.ids[1] = result.ids[0];
                result.ids[0] = i;
            } else if (score > second) {
                second = score;
                result.ids[1] = i;
            }
        }
        result.weights = {.5f, .5f, 1.f};
        result.native_fast = 2;
        if (ent) {
            const auto descending = [](double a, double b) { return a > b; };
            if (chosen) std::sort(scores.begin(), scores.begin() + 3, descending);
            else std::sort(scores.begin(), scores.end(), descending);
            const auto projection = entmax15(std::span<const double>(scores).first(n),
                                             model.half_inverse_temperature);
            const double sum = projection.weights[0] + projection.weights[1];
            const double normalizer = projection.support > 2 ? sum : 1.;
            result.weights[0] = static_cast<float>(projection.weights[0] / normalizer);
            result.weights[1] = static_cast<float>(projection.weights[1] / normalizer);
            result.native_fast = projection.support;
            if (result.weights[1] == 0.f) result.ids[1] = -1;
        }
        result.ids[2] = n;
        return result;
    }

    template <RecurrenceMode Mode>
    Feature sparse(const Frame& x) {
        Feature z{};
        Frame centered;
        if (chosen) {
            centered = x;
            for (int axis = 0, start = 0; axis < 4; ++axis) {
                const float offset = bank[chosen].equilibrium[axis] - bank[0].equilibrium[axis];
                const int end = start + (axis < 2 ? 6 : 3);
                for (; start < end; ++start) centered[start] -= offset;
            }
        }
        constexpr bool tanh = Mode == RecurrenceMode::FlooredTanhMGU;
        constexpr float floor = tanh ? .55f : .45f;
        for (int lane = 0; lane < active; ++lane) {
            const int id = last_route.ids[lane];
            const float weight = last_route.weights[lane];
            if (id < 0 || weight == 0.f) continue;
            const bool slow = lane == 2;
            const auto& column = model.columns[chosen ? templates_[id] : id];
            auto& state = states[chosen ? 12 + 4 * chosen + id : id];
            auto drive = column.drive(x);
            for (const auto& edge : column.edges) drive[edge.target] += edge.weight * state[edge.source];
            const auto& gate_input = chosen && !slow ? centered : x;
            const float gate = sigmoid(column.gate(gate_input)[0]);
            const float rest = 1.f - weight;
            const float exposure = std::min(1.f, weight * (2.f - weight) * (1.f + rest * rest));
            const float modulation = slow ? gate : exposure * (floor + (1.f - floor) * gate);
            for (int j = 0; j < width; ++j) {
                const float candidate = tanh ? std::tanh(drive[j]) : drive[j] / (1.f + std::abs(drive[j]));
                const float gain = column.rate[j] * modulation;
                state[j] = std::clamp(state[j] + gain * (candidate - state[j]), -1.f, 1.f);
            }
            if (lesion != (slow ? Lesion::slow : Lesion::fast))
                for (int j = 0; j < width; ++j) z[j] += weight * state[j];
        }
        return z;
    }

    template <bool Lifecycle>
    float deliver(const Delivery& delivery) {
        const bool label = delivery.label >= 0 && delivery.label < classes;
        const bool physical = delivery.physical && std::isfinite(delivery.target[0]) &&
            std::isfinite(delivery.target[1]);
        if (!label && !physical) return 0.f;
        auto& ticket = tickets_[delivery.source % tickets_.size()];
        if (!ticket.pending || ticket.source != delivery.source || delivery.source > tick ||
            tick - delivery.source > feedback_delay) { ++stale; return 0.f; }
        ticket.pending = false;
        if (ticket.group >= groups || !bank[ticket.group].active ||
            bank[ticket.group].generation != ticket.bank_generation) {
            ++dead_or_recycled_deliveries;
            return 0.f;
        }
        auto& group = bank[ticket.group];
        float corroboration = 0.f;
        if constexpr (Lifecycle) {
            const auto& selected = bank[chosen];
            const auto source_age = tick - ticket.source;
            if (spacing_allowed_ && physical && ticket.group == chosen &&
                selected.idle_ticks >= apoptosis_.min_gap && source_age <= selected.confirm_streak) {
                const float residual = std::max(std::abs(delivery.target[0] - ticket.prediction[0]),
                                                std::abs(delivery.target[1] - ticket.prediction[1]));
                corroboration = std::clamp(1.f - residual / .18f, 0.f, 1.f);
            }
        }
        if (group.freeze) { ++frozen_deliveries; return corroboration; }
        if constexpr (Lifecycle) group.feedback_tick = tick + 1;
        if (physical) {
            const Residual target{std::clamp(delivery.target[0], -1.e6f, 1.e6f),
                                  std::clamp(delivery.target[1], -1.e6f, 1.e6f)};
            group.learner.learn_physical(target, ticket.z, ticket.base);
        }
        if (label) group.learner.learn_label(delivery.label, ticket.z);
        return corroboration;
    }

    void update_lifetimes(float corroboration) {
        const bool curve = apoptosis_.policy == ApoptosisPolicy::MemoryCurve;
        for (unsigned slot = 1; slot < groups; ++slot) {
            auto& group = bank[slot];
            if (!group.active || group.pinned) continue;
            const bool selected = slot == chosen;
            if (selected && (!curve || (!group.freeze && slot == open_group) ||
                             (spacing_match_ && group.idle_ticks < apoptosis_.min_gap))) {
                group.idle_ticks = 0;
                continue;
            }
            if (selected && curve && group.freeze && spacing_allowed_) {
                if (!group.confirm_streak) group.wakeup_r = group.retrievability();
                group.spacing_evidence |= spacing_evidence_;
                if (group.confirm_streak < apoptosis_.confirm_ticks) {
                    const float quality = routing_quality_ + (1.f - routing_quality_) * corroboration;
                    group.quality_sum += quality;
                    ++group.confirm_streak;
                }
                if (group.confirm_streak < apoptosis_.confirm_ticks || !group.spacing_evidence) {
                    if (group.idle_ticks < last_generation_) ++group.idle_ticks;
                    continue;
                }
                const float gap = 1.f - group.wakeup_r;
                const float old = group.stability;
                // A quadratic spacing effect requires only multiplications.
                const float boost = apoptosis_.alpha * (gap * gap) *
                    (group.quality_sum / static_cast<float>(group.confirm_streak));
                group.stability = std::min(apoptosis_.s_max, old * (1.f + boost));
                if (group.stability > old) {
                    ++spacing_boosts;
                    last_apoptosis_event = {ApoptosisEventKind::spacing_boost, tick, slot,
                        group.generation, group.wakeup_r, old, group.stability};
                }
                group.idle_ticks = group.confirm_streak = 0;
                group.spacing_evidence = false;
                group.wakeup_r = group.quality_sum = 0.f;
                continue;
            }
            group.confirm_streak = 0;
            group.spacing_evidence = false;
            group.wakeup_r = group.quality_sum = 0.f;
            if (group.idle_ticks < last_generation_) ++group.idle_ticks;
            // Retire a bank only after the router hands off to another bank.
            if (selected) continue;
            if (!curve) {
                if (group.idle_ticks > apoptosis_.ttl_ticks)
                    retire(slot, ApoptosisEventKind::natural_death, 1.f);
                continue;
            }
            const float r = group.retrievability();
            const bool protected_open = slot == open_group && !group.freeze &&
                tick + 1 - group.start <= apoptosis_.probation_timeout && group.feedback_tick &&
                tick + 1 - group.feedback_tick <= apoptosis_.fresh_feedback_ticks;
            const float death = group.freeze ? apoptosis_.r_death_cons : apoptosis_.r_death_prob;
            if (r < death && !protected_open)
                retire(slot, ApoptosisEventKind::natural_death, r);
        }
    }

    template <bool Lifecycle>
    Output evaluate(const Frame& frame, bool learn, const Delivery* feedback, const DeltaEvent* delta) {
        Frame raw;
        for (int i = 0; i < inputs; ++i)
            raw[i] = std::isfinite(frame[i]) ? std::clamp(frame[i], -1.e6f, 1.e6f) : 0.f;
        const auto sample = observed_context(raw);
        if constexpr (Lifecycle) {
            routing_quality_ = 0.f;
            spacing_match_ = spacing_allowed_ = spacing_evidence_ = false;
        }
        if (context_routing != ContextRouting::disabled) compete<Lifecycle>(raw, sample, learn);
        const auto x = predictor_.apply(raw);
        last_route = route(sample);
        last_feature = model.recurrence == RecurrenceMode::FlooredSoftsignMGU
            ? sparse<RecurrenceMode::FlooredSoftsignMGU>(x) : sparse<RecurrenceMode::FlooredTanhMGU>(x);
        const auto base = model.head(last_feature);
        auto& group = bank[chosen];
        const auto result = group.learner.predict(base, last_feature);
        if (model.delta.enabled) {
            if (delta && !group.freeze) group.delta.write(*delta);
            delta_read = delta ? group.delta.read(delta->read_key) : Vec<DeltaSlotConfig::values>{};
        }
        float corroboration = 0.f;
        if (learn) {
            tickets_[tick % tickets_.size()] = {last_feature, base, tick, chosen, true, group.generation};
            if constexpr (Lifecycle) tickets_[tick % tickets_.size()].prediction = {result[classes], result[classes + 1]};
            if (feedback) corroboration = deliver<Lifecycle>(*feedback);
            if (consolidate && context_routing != ContextRouting::disabled &&
                (!Lifecycle || open_group < groups) && !bank[open_group].freeze) {
                auto& open = bank[open_group];
                const auto age = tick + 1 - open.start;
                const bool enough = age >= min_age && open.learner.physical >= min_physical &&
                    open.learner.covered == classes;
                if (enough || age >= max_age) {
                    open.freeze = tick + 1;
                    open.capped = !enough;
                    if constexpr (Lifecycle) {
                        if (apoptosis_.policy == ApoptosisPolicy::MemoryCurve) {
                            if (!open.pinned) open.stability = std::max(open.stability, apoptosis_.s_cons);
                            open_group = groups;
                        }
                    }
                }
            }
        }
        if constexpr (Lifecycle) {
            if (allocated > 1) update_lifetimes(corroboration);
        }
        ++tick;
        return result;
    }
};

}  // namespace freetopo::v1
