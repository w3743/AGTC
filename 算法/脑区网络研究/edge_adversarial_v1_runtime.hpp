#pragma once

#include "edge_scale_v1_runtime.hpp"
#include "edge_adversarial_v1_world.hpp"
#include <type_traits>
#include <vector>

namespace edge_adversarial {

using Cue = Vec<13>;
using Residual = Vec<2>;
constexpr int matched_ssm = 59, matched_hidden = 20;
using MatchedRuntime = RuntimeCore<matched_ssm, matched_hidden>;
constexpr unsigned feedback_delay = 8, max_age = 8400, min_age = 3600, min_physical = 600;

// Forward weighted accumulations at full readout, cache and cue bank.
// The event bound assumes the experiment's 12-tick writes, so preview and
// completion are separated. Prototype fitting and feedback are update work.
constexpr int readout_macs = width * (outputs + 2 + classes + 1) + classes;
constexpr int sparse_macs = active * (inputs * width + edge_count + 2 * width)
    + 15 * 4 + 2 * width + readout_macs;
constexpr int predcode_macs = 4 * 3 + 18 + 26;
constexpr int residual_macs = 6 + 8 + 4 + 3 * groups;
constexpr int cue_macs = 6 * 13 + groups * (classes / 2) * 13;
constexpr int mamba_macs = inputs * rank + 3 * rank * matched_ssm + matched_ssm * width
    + 3 * matched_ssm + readout_macs;
constexpr int transformer_macs = inputs * width + 4 * width * attention
    + 2 * width * matched_hidden + 2 * window * attention + readout_macs;
inline constexpr std::array<int, groups> ordinary_macs{
    sparse_macs + predcode_macs + residual_macs, sparse_macs + residual_macs,
    sparse_macs, mamba_macs, transformer_macs
};
inline constexpr std::array<int, groups> peak_macs{
    ordinary_macs[0] + cue_macs, ordinary_macs[1] + cue_macs,
    ordinary_macs[2], ordinary_macs[3], ordinary_macs[4]
};
static_assert(100 * std::ranges::max(peak_macs) <= 105 * std::ranges::min(ordinary_macs));

template <size_t N>
float inverse_norm(const std::array<float, N>& x) {
    return 1.f / std::sqrt(std::max(dot(x, x), 1.e-7f));
}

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
        auto& c = center.at(label);
        unsigned& n = hits.at(label);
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
    unsigned start = 0, freeze = 0;
    bool capped = false;
};

struct Delivery {
    unsigned source = 0;
    bool physical = false;
    Residual target{};
    int label = -1;
};

struct Ticket {
    Feature z{};
    Output base{};
    unsigned source = std::numeric_limits<unsigned>::max(), group = 0;
};

enum class Routing { joint, cues_only, residual_only, disabled };

template <typename Backbone>
struct AdversarialCore {
    Backbone backbone;
    std::array<Group, groups> bank;
    std::array<Ticket, feedback_delay + 1> tickets;
    CueWindow event;
    Innovations innovations;
    Cue latest{}, candidate{};
    Residual pending_residual{};
    Vec<groups> match{}, partial_match{};
    CueWindow::Event pending_cue = CueWindow::Event::none;
    unsigned tick = 0, novelty = 0, stale = 0, frozen_deliveries = 0;
    bool have_cue = false, growth = true, consolidate = true;
    Routing routing = Routing::joint;

    explicit AdversarialCore(std::istream& in) : backbone(in) {}

    bool competes() const { return backbone.dynamic() && routing != Routing::disabled; }

    float residual_distance(const Residual& a, const Residual& b) const {
        const float gain = (a[0] - b[0]) / .075f, coupling = (a[1] - b[1]) / .23f;
        return gain * gain + coupling * coupling;
    }

    void add_group(const Cue& cue, const Residual& residual, int donor) {
        backbone.reserve();
        const unsigned g = backbone.allocated - 1;
        backbone.activate(g, {});
        bank[g].start = tick;
        bank[g].residual = residual;
        if (donor >= 0) bank[g].cues = bank[donor].cues;
        bank[g].cues.learn(cue);
        match[g] = 1.f;
    }

    void compete(const Frame& raw, const Context& observed, bool learn) {
        const auto residual = innovations.step(observed);
        Cue cue{};
        const auto update = event.step(raw, cue);
        const bool completed = pending_cue == CueWindow::Event::complete;
        // Score four centers per bank on each of two consecutive ticks.
        // New scores become visible atomically on the second tick.
        if (pending_cue != CueWindow::Event::none) {
            have_cue = true;
            for (unsigned g = 0; g < groups; ++g)
                match[g] = std::max(partial_match[g], bank[g].cues.similarity(latest, classes / 2));
        }
        pending_cue = update;
        if (update != CueWindow::Event::none) {
            latest = cue;
            for (unsigned g = 0; g < groups; ++g)
                partial_match[g] = bank[g].cues.similarity(latest, 0, classes / 2);
        }
        unsigned winner = 0;
        float best = std::numeric_limits<float>::infinity();
        bool familiar = false;
        for (unsigned g = 0; g < groups; ++g) {
            const auto& prototype = bank[g];
            if (!backbone.slot[g].ready) continue;
            const float physical = routing == Routing::cues_only ? 0.f : residual_distance(residual, prototype.residual);
            const bool use_cue = have_cue && routing != Routing::residual_only && prototype.cues.size;
            const float cue_cost = use_cue ? 15.f * std::max(0.f, .70f - match[g]) : 0.f;
            const float score = cue_cost + std::min(4.f, physical);
            if (score < best) { winner = g; best = score; }
            familiar |= (!use_cue || match[g] >= .515f) && physical <= 1.12f;
        }
        const unsigned open = backbone.open_group;
        if (learn && !bank[open].freeze) {
            // During consolidation accept only events consistent with the admitted context.
            if (winner == open) {
                auto& p = bank[open];
                if (completed) {
                    p.cues.learn(latest);
                    match[open] = p.cues.similarity(latest);
                }
                for (int j = 0; j < 2; ++j) p.residual[j] += .0035f * (residual[j] - p.residual[j]);
            }
        } else if (learn && completed && growth && backbone.allocated < groups) {
            if (familiar) novelty = 0;
            else {
                const bool consistent = novelty && (routing == Routing::residual_only || std::abs(dot(candidate, latest)) > .48f)
                    && (routing == Routing::cues_only || residual_distance(pending_residual, residual) < .65f);
                novelty = consistent ? novelty + 1 : 1;
                candidate = latest;
                pending_residual = residual;
                if (novelty >= 2) {
                    int donor = -1;
                    float similarity = .85f;
                    if (routing == Routing::joint) {
                        for (unsigned g = 0; g < backbone.allocated; ++g) {
                            if (match[g] <= similarity) continue;
                            similarity = match[g];
                            donor = static_cast<int>(g);
                        }
                    }
                    add_group(candidate, pending_residual, donor);
                    winner = backbone.allocated - 1;
                    novelty = 0;
                }
            }
        }
        backbone.switches += winner != backbone.chosen;
        backbone.chosen = winner;
    }

    Output evaluate(const Frame& raw, bool learn, const Delivery* delivered) {
        const auto sample = Runtime::observed_context(raw);
        if (competes()) compete(raw, sample, learn);
        const Frame x = backbone.kind == 0 ? backbone.predictor.apply(raw) : raw;
        Feature z;
        if constexpr (std::is_same_v<Backbone, MatchedRuntime>) {
            if (backbone.kind < 3) z = backbone.sparse(x, sample);
            else if (backbone.mamba) z = backbone.mamba->step(x);
            else z = backbone.transformer->step(x);
        } else {
            z = backbone.sparse(x, raw, sample);
        }
        const unsigned g = backbone.chosen;
        const auto base = backbone.head(z);
        const auto y = bank[g].learner.predict(base, z);
        if (learn) {
            tickets[tick % tickets.size()] = {z, base, tick, g};
            if (delivered && (delivered->physical || delivered->label >= 0)) {
                const auto& historical = tickets[delivered->source % tickets.size()];
                if (historical.source != delivered->source || delivered->source > tick) ++stale;
                else if (bank[historical.group].freeze) ++frozen_deliveries;
                else {
                    auto& learner = bank[historical.group].learner;
                    if (delivered->physical) learner.learn_physical(delivered->target, historical.z, historical.base);
                    if (delivered->label >= 0) learner.learn_label(delivered->label, historical.z);
                }
            }
            auto& open = bank[backbone.open_group];
            if (competes() && consolidate && !open.freeze) {
                const unsigned age = tick + 1 - open.start;
                const bool enough = age >= min_age && open.learner.physical >= min_physical && open.learner.covered == classes;
                if (enough || age >= max_age) {
                    open.freeze = tick + 1;
                    open.capped = !enough;
                }
            }
        }
        ++tick;
        backbone.last_feature = z;
        return y;
    }

    Output step(const Frame& raw) { return evaluate(raw, false, nullptr); }
    Output step_and_learn(const Frame& raw, const Delivery* delivered) { return evaluate(raw, true, delivered); }
};

using Adversarial = AdversarialCore<MatchedRuntime>;
constexpr int symmetry_inputs = 6;
using SymmetryContext = Vec<symmetry_inputs>;

struct SymmetricColumn {
    Linear<inputs, width> drive;
    SymmetryContext route{}, gate{};
    float route_bias = 0.f, logit = 0.f;
    std::array<Edge, edge_count> edge{};
    Feature state{};
};

struct SymmetricSlot {
    std::vector<SymmetricColumn> columns;
    bool ready = false;
};

struct SymmetricBackbone {
    static constexpr int kind = 0;
    Linear<width, outputs> head;
    std::array<SymmetricSlot, groups> slot;
    unsigned open_group = 0, chosen = 0, allocated = 1, switches = 0;
    PredictiveCoding predictor;
    std::array<int, active> selected{};
    Feature last_feature{};
    uint32_t lesion = 0;

    explicit SymmetricBackbone(std::istream& in) {
        char magic[8]{};
        in.read(magic, sizeof(magic));
        if (std::memcmp(magic, "EDADV001", sizeof(magic)) != 0) throw std::runtime_error("invalid symmetric checkpoint");
        head.load(in);
        auto read = [&](auto& value) { in.read(reinterpret_cast<char*>(&value), sizeof(value)); };
        slot[0].columns.resize(16);
        slot[0].ready = true;
        for (auto& col : slot[0].columns) {
            col.drive.load(in);
            read(col.route); read(col.route_bias); read(col.logit); read(col.gate); read(col.edge);
            for (const auto& e : col.edge)
                if (e.source >= width || e.target >= width) throw std::runtime_error("invalid symmetric edge");
        }
        if (!in) throw std::runtime_error("truncated symmetric checkpoint");
    }

    bool dynamic() const { return true; }
    unsigned columns() const { return 12 + 4 * allocated; }

    void reserve() {
        if (allocated == groups) throw std::runtime_error("growth limit");
        auto& dst = slot[allocated].columns;
        dst.reserve(4);
        for (unsigned i = 0; i < 4; ++i) {
            auto& col = dst.emplace_back(slot[0].columns[(allocated - 1) * 4 + i]);
            col.state = {};
        }
        ++allocated;
    }

    void activate(unsigned index, const Context&) {
        slot[index].ready = true;
        open_group = index;
    }

    static SymmetryContext context(const Frame& raw, const Context& physical) {
        float cue = 0.f;
        for (int j = 18; j < 31; ++j) cue += std::min(2.35f, std::abs(raw[j]));
        return {physical[0], physical[1], physical[2], physical[3], raw[47], cue / 13.f};
    }

    Feature sparse(const Frame& x, const Frame& raw, const Context& physical) {
        const auto ctx = context(raw, physical);
        auto& columns = slot[chosen].columns;
        Vec<active> value;
        value.fill(-std::numeric_limits<float>::infinity());
        for (unsigned i = 0; i < columns.size(); ++i) {
            const auto& col = columns[i];
            const float score = dot(col.route, ctx) + col.route_bias;
            for (int lane = 0; lane < active; ++lane) {
                if (score <= value[lane]) continue;
                for (int j = active - 1; j > lane; --j) { value[j] = value[j - 1]; selected[j] = selected[j - 1]; }
                value[lane] = score;
                selected[lane] = i;
                break;
            }
        }
        Feature z{};
        for (int index : selected) {
            auto& col = columns[index];
            const auto projected = col.drive(x);
            auto drive = projected;
            for (const auto& e : col.edge) drive[e.target] += e.weight * projected[e.source];
            const float a = sigmoid(col.logit + dot(col.gate, ctx));
            for (int j = 0; j < width; ++j)
                col.state[j] = a * col.state[j] + (1.f - a) * std::tanh(drive[j]);
            if ((lesion >> index) & 1u) continue;
            const float inv = 1.f / (static_cast<float>(active) * std::sqrt(dot(col.state, col.state) / width + .0025f));
            for (int j = 0; j < width; ++j) z[j] += inv * col.state[j];
        }
        return z;
    }
};

using SymmetricRuntime = AdversarialCore<SymmetricBackbone>;
}  // namespace edge_adversarial
