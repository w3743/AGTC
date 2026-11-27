#include "edge_adversarial_v1_runtime.hpp"

// Reuse Scale's metrics, checkpoint loader, and deterministic fixtures.
#define main scale_entry
#include "edge_scale_v1_bench.cpp"
#undef main

namespace adv = edge_adversarial;
using adv::Adversarial;
using adv::Delivery;
using adv::Routing;

template <typename Range>
void array_json(const Range& values) {
    std::cout << '[';
    bool first = true;
    for (const auto& value : values) {
        if (!first) std::cout << ',';
        first = false;
        std::cout << value;
    }
    std::cout << ']';
}

template <typename T>
T load_as(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    return T(in);
}

fs::path checkpoint(const fs::path& dir, unsigned seed, unsigned model) {
    return dir / ("stage0_s" + std::to_string(seed) + "_m" + std::to_string(model) + ".bin");
}

struct Quota {
    unsigned index = 0, chosen = 0;
    bool select(unsigned block, Random& rng) {
        if (index == 0) chosen = rng.next() % block;
        const bool selected = index == chosen;
        index = (index + 1) % block;
        return selected;
    }
};

struct FeedbackStream {
    unsigned tier;
    Random physical_rng, label_rng, physical_noise, label_noise;
    Quota physical, label, bad_physical, bad_label;
    std::array<Delivery, adv::feedback_delay + 1> queue{};
    unsigned physical_sent = 0, label_sent = 0, physical_bad = 0, label_bad = 0, queries = 0;
    uint64_t signature = 14695981039346656037ull, mask = signature;
    unsigned delivered_physical = 0, delivered_labels = 0;

    FeedbackStream(unsigned level, unsigned seed) : tier(level), physical_rng{seed | 1u},
        label_rng{(seed ^ 0x51462ea7u) | 1u}, physical_noise{(seed ^ 0x76548233u) | 1u},
        label_noise{(seed ^ 0xbc28934bu) | 1u} {}

    const Delivery* step(const Observation& o, unsigned tick, const Vec<2>& sigma) {
        auto& item = queue[tick % queue.size()];
        item = {tick, tier == 1 || physical.select(5, physical_rng), o.target, -1};
        queries += o.label >= 0;
        if (o.label >= 0 && (tier == 1 || label.select(2, label_rng))) {
            ++label_sent;
            item.label = o.label;
            if (tier == 3 && bad_label.select(10, label_noise)) {
                ++label_bad;
                item.label = (item.label + 1 + label_noise.next() % (classes - 1)) % classes;
            }
        }
        if (item.physical) {
            ++physical_sent;
            if (tier == 3 && bad_physical.select(10, physical_noise)) {
                ++physical_bad;
                for (int axis = 0; axis < 2; ++axis)
                    item.target[axis] += (physical_noise.next() & 1u ? 5.f : -5.f) * sigma[axis];
            }
        }
        // Bind the supplied feedback to source ticks and actual values, independently of the model.
        signature ^= item.physical ? std::bit_cast<uint32_t>(item.target[0]) : 0;
        signature *= 1099511628211ull;
        signature ^= item.physical ? std::bit_cast<uint32_t>(item.target[1]) : 0;
        signature *= 1099511628211ull;
        signature ^= static_cast<unsigned>(item.label + 1);
        signature *= 1099511628211ull;
        mask = (mask ^ (static_cast<unsigned>(item.physical) + 2u * (item.label >= 0))) * 1099511628211ull;
        if (tier != 1 && tick < adv::feedback_delay) return nullptr;
        const auto& delivered = tier == 1 ? item : queue[(tick - adv::feedback_delay) % queue.size()];
        delivered_physical += delivered.physical;
        delivered_labels += delivered.label >= 0;
        return &delivered;
    }
};

Vec<2> target_sigma(bool mixed, int regime) {
    adv::LifetimeWorld world(5874137u, mixed);
    std::array<double, 2> sum{}, square{};
    constexpr unsigned n = 32768;
    for (unsigned t = 0; t < n + 1024; ++t) {
        const auto o = world.next(regime);
        if (t < 1024) continue;
        for (int axis = 0; axis < 2; ++axis) {
            const double v = o.target[axis];
            sum[axis] += v;
            square[axis] += v * v;
        }
    }
    Vec<2> result;
    for (int axis = 0; axis < 2; ++axis)
        result[axis] = static_cast<float>(std::sqrt(square[axis] / n - std::pow(sum[axis] / n, 2)));
    return result;
}

template <typename Model>
std::string protected_bytes(const Model& model, unsigned group) {
    std::string bytes;
    const auto& g = model.bank[group];
    auto append = [&](const auto& value) {
        bytes.append(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    if constexpr (std::is_same_v<Model, Adversarial>) {
        bytes = frozen_bytes(model.backbone.slot[group]);
    } else {
        for (const auto& c : model.backbone.slot[group].columns) {
            append(c.drive.weight); append(c.drive.bias); append(c.route); append(c.gate);
            append(c.route_bias); append(c.logit); append(c.edge);
        }
    }
    append(g.learner.center); append(g.learner.hits); append(g.learner.correction);
    append(g.learner.covariance); append(g.learner.physical); append(g.learner.labels);
    append(g.learner.clipped); append(g.learner.discounted); append(g.learner.covered);
    append(g.cues.center); append(g.cues.size); append(g.residual);
    append(g.start); append(g.freeze); append(g.capped);
    return bytes;
}

struct Visit {
    Metric early, late, full;
    std::array<unsigned, groups> routes{}, query_routes{};
    int first_correct = -1;
    void add(const Output& y, const Observation& o, unsigned t, unsigned n, unsigned route, int expected) {
        ++routes[route];
        if (o.label >= 0) ++query_routes[route];
        if (first_correct < 0 && static_cast<int>(route) == expected) first_correct = static_cast<int>(t);
        full.add(y, o);
        if (t < n / 5) early.add(y, o);
        if (t >= n - n / 5) late.add(y, o);
    }
    void print(int regime, unsigned columns) {
        std::cout << "{\"regime\":" << regime << ",\"columns\":" << columns << ",\"first_correct\":" << first_correct
                  << ",\"routes\":";
        array_json(routes);
        std::cout << ",\"query_routes\":";
        array_json(query_routes);
        std::cout << ",\"early\":"; early.print(std::cout);
        std::cout << ",\"late\":"; late.print(std::cout);
        std::cout << ",\"full\":"; full.print(std::cout);
        std::cout << '}';
    }
};

template <typename Model = Adversarial>
void lifetime(const fs::path& weights, unsigned seed, bool mixed, unsigned tier, Routing router) {
    auto model = load_as<Model>(weights);
    model.routing = router;
    adv::LifetimeWorld world(2605901u + seed * 38959u, mixed);
    Random schedule{(878983u + seed * 54347u) | 1u};
    FeedbackStream feedback(tier, 667033u + seed * 81769u);
    std::array<int, groups> order{0, 1, 2, 3, 4}, expected{};
    std::array<std::string, groups> snapshot;
    std::array<unsigned, groups> acquisition_lengths{};
    const auto get_sigma = [](bool mixed_suite) {
        std::array<Vec<2>, groups> result{};
        for (int j = 0; j < groups; ++j) result[j] = target_sigma(mixed_suite, j);
        return result;
    };
    static const auto pure_sigma = get_sigma(false);
    static const auto mixed_sigma = get_sigma(true);
    const auto& sigma = mixed ? mixed_sigma : pure_sigma;
    for (int j = groups - 1; j > 0; --j) std::swap(order[j], order[schedule.next() % (j + 1)]);
    for (int j = 0; j < groups; ++j) {
        acquisition_lengths[j] = 10900 + schedule.next() % 900;
    }
    std::cout << "{\"seed\":" << seed << ",\"model\":" << model.backbone.kind
              << ",\"suite\":" << (mixed ? 2 : 1) << ",\"tier\":" << tier
              << ",\"router\":" << static_cast<int>(router) << ",\"acquisition\":[";
    for (int regime = 0; regime < groups; ++regime) {
        Visit visit;
        const unsigned n = acquisition_lengths[regime];
        for (unsigned t = 0; t < n; ++t) {
            const auto o = world.next(regime);
            const auto y = model.step_and_learn(o.frame, feedback.step(o, model.tick, sigma[regime]));
            visit.add(y, o, t, n, model.backbone.chosen, regime);
            for (unsigned g = 0; g < model.backbone.allocated; ++g)
                if (model.bank[g].freeze && snapshot[g].empty()) snapshot[g] = protected_bytes(model, g);
        }
        expected[regime] = regime < static_cast<int>(model.backbone.allocated) && model.competes() ? regime : -1;
        if (regime) std::cout << ',';
        visit.print(regime, model.backbone.columns());
    }
    const unsigned acquisition_ticks = model.tick;
    std::cout << "],\"tour\":[";
    for (int k = 0; k < groups; ++k) {
        Visit visit;
        const int regime = order[k];
        const unsigned n = 6150 + schedule.next() % 900;
        for (unsigned t = 0; t < n; ++t) {
            const auto o = world.next(regime);
            const auto y = model.step(o.frame);
            visit.add(y, o, t, n, model.backbone.chosen, expected[regime]);
        }
        if (k) std::cout << ',';
        visit.print(regime, model.backbone.columns());
    }
    std::cout << "],\"expected\":"; array_json(expected);
    std::cout << ",\"sigma\":[";
    for (int g = 0; g < groups; ++g) { if (g) std::cout << ','; array_json(sigma[g]); }
    std::cout << "],\"groups\":[";
    for (unsigned g = 0; g < model.backbone.allocated; ++g) {
        const auto& b = model.bank[g];
        const auto& p = b.learner;
        if (g) std::cout << ',';
        std::cout << "{\"start\":" << b.start << ",\"freeze\":" << b.freeze << ",\"capped\":" << b.capped
                  << ",\"byte_equal\":" << (!snapshot[g].empty() && snapshot[g] == protected_bytes(model, g))
                  << ",\"cue_centers\":" << b.cues.size << ",\"residual\":";
        array_json(b.residual);
        std::cout << ",\"physical\":" << p.physical << ",\"labels\":" << p.labels
                  << ",\"clipped\":" << p.clipped << ",\"discounted\":" << p.discounted << ",\"hits\":";
        array_json(p.hits);
        std::cout << '}';
    }
    std::cout << "],\"feedback\":{\"ticks\":" << acquisition_ticks << ",\"queries\":" << feedback.queries
              << ",\"physical\":" << feedback.physical_sent << ",\"labels\":" << feedback.label_sent
              << ",\"outliers\":" << feedback.physical_bad << ",\"flips\":" << feedback.label_bad
              << ",\"delivered_physical\":" << feedback.delivered_physical
              << ",\"delivered_labels\":" << feedback.delivered_labels
              << ",\"mask\":\"" << feedback.mask << '"'
              << ",\"stale\":" << model.stale << ",\"frozen_deliveries\":" << model.frozen_deliveries
              << ",\"fingerprint\":\"" << feedback.signature << "\"},\"switches\":" << model.backbone.switches << '}';
}

template <typename Model>
Output dense(Model& model, const Observation& o, unsigned t) {
    if constexpr (!std::is_same_v<Model, Runtime>) {
        Delivery d{t, true, o.target, o.label};
        return model.step_and_learn(o.frame, &d);
    } else {
        return model.step_and_learn(o.frame, {o.target, o.label});
    }
}

template <typename Model>
void ood(const fs::path& weights, unsigned seed, unsigned kind, Fault fault) {
    auto model = load_as<Model>(weights);
    if constexpr (!std::is_same_v<Model, Runtime>) model.growth = model.consolidate = false;
    World calibration(8521971u + seed * 4019u);
    for (unsigned t = 0; t < 4100; ++t) dense(model, calibration.next(0), t);
    World world(1723283u + seed * 4289u, fault);
    Metric full, in_fault, physical_hold;
    unsigned nonzero_visual_writes = 0, nonzero_visual_queries = 0;
    for (unsigned t = 0; t < 16384; ++t) {
        auto o = world.next(0);
        const auto y = model.step(o.frame);
        full.add(y, o);
        if (t % 240 < 120) physical_hold.add(y, o);
        if (fault == Fault::freeze && (t % 240 >= 120 || world.last_write <= t / 240 * 240)) o.label = -1;
        if (fault != Fault::nominal) {
            in_fault.add(y, o);
            const bool nonzero = std::any_of(o.frame.begin() + 31, o.frame.begin() + 44,
                                             [](float value) { return value != 0.f; });
            nonzero_visual_writes += nonzero && o.frame[47] > .5f &&
                (fault != Fault::freeze || (t % 240 < 120 && world.last_write > t / 240 * 240 &&
                 world.last_write + write_length <= t / 240 * 240 + 120));
            nonzero_visual_queries += nonzero && o.label >= 0;
        }
    }
    std::cout << "{\"seed\":" << seed << ",\"model\":" << kind << ",\"fault\":" << static_cast<int>(fault)
              << ",\"reference\":" << std::is_same_v<Model, Runtime> << ",\"full\":";
    full.print(std::cout);
    std::cout << ",\"physical_hold\":"; physical_hold.print(std::cout);
    if (fault != Fault::nominal) {
        if (!nonzero_visual_writes || nonzero_visual_queries != in_fault.queries)
            throw std::runtime_error("missing nonzero visual fault coverage");
        std::cout << ",\"in_fault\":"; in_fault.print(std::cout);
        std::cout << ",\"nonzero_visual_writes\":" << nonzero_visual_writes
                  << ",\"nonzero_visual_queries\":" << nonzero_visual_queries;
    }
    std::cout << ",\"dropout\":" << world.dropped << ",\"impulses\":" << world.impulses
              << ",\"frozen\":" << world.frozen << ",\"slots\":" << world.observed_slots << '}';
}

void physical_probe(const fs::path& path) {
    std::ofstream out(path, std::ios::binary);
    unsigned mismatches = 0;
    float overlap_error = 0.f;
    for (int i = 0; i < groups; ++i)
        for (int j = i + 1; j < groups; ++j)
            for (int c = 0; c < classes; ++c)
                overlap_error = std::max(overlap_error, std::abs(dot(World::carrier(c, i), World::carrier(c, j)) - World::rho));
    for (unsigned trial = 0; trial < 500; ++trial) {
        std::array<std::array<Vec<18>, 128>, groups> windows;
        for (int regime = 0; regime < groups; ++regime) {
            adv::LifetimeWorld world(934721u + trial * 196613u, false);
            for (unsigned t = 0; t < 384; ++t) {
                const auto o = world.next(regime);
                if (t < 256) continue;
                auto& x = windows[regime][t - 256];
                std::copy_n(o.frame.begin(), x.size(), x.begin());
                if (regime) mismatches += std::memcmp(x.data(), windows[0][t - 256].data(), sizeof(x)) != 0;
                write(out, x);
            }
        }
    }
    constexpr unsigned independent = 4000;
    for (unsigned trial = 0; trial < independent; ++trial) {
        adv::LifetimeWorld world(47093287u + trial * 871733u, false);
        for (unsigned t = 0; t < 384; ++t) {
            const auto o = world.next(trial % groups);
            if (t < 256) continue;
            Vec<18> x;
            std::copy_n(o.frame.begin(), x.size(), x.begin());
            write(out, x);
        }
    }
    if (!out) throw std::runtime_error("physical fixture write failed");
    std::cout << "{\"paired_streams\":500,\"independent_windows\":" << independent
              << ",\"window\":128,\"channels\":18,\"mismatched_frames\":"
              << mismatches << ",\"overlap_error\":" << overlap_error << "}\n";
}

void symmetry(const fs::path& weights, unsigned seed) {
    auto scout = load_as<adv::SymmetricRuntime>(weights);
    World discovery(425143u + seed * 7723u);
    std::array<unsigned, 16> used{};
    std::array<double, 16> retention{}, per_write{}, between_writes{};
    unsigned writes = 0;
    constexpr unsigned n = 8192;
    for (unsigned t = 0; t < n; ++t) {
        const auto raw = discovery.next(0).frame;
        scout.step(raw);
        const auto ctx = adv::SymmetricBackbone::context(raw, Runtime::observed_context(raw));
        for (int i : scout.backbone.selected) ++used[i];
        const auto writing = raw[47] > .5f;
        writes += writing;
        for (unsigned i = 0; i < used.size(); ++i) {
            const auto& c = scout.backbone.slot[0].columns[i];
            const float a = sigmoid(c.logit + dot(c.gate, ctx));
            retention[i] += a / n;
            (writing ? per_write : between_writes)[i] += a;
        }
    }
    for (unsigned i = 0; i < used.size(); ++i) {
        per_write[i] /= writes;
        between_writes[i] /= n - writes;
    }
    std::vector<unsigned> eligible;
    for (unsigned i = 0; i < used.size(); ++i) if (used[i] >= n / 20) eligible.push_back(i);
    if (eligible.size() < 2) throw std::runtime_error("insufficient active symmetric columns");
    std::stable_sort(eligible.begin(), eligible.end(), [&](unsigned a, unsigned b) {
        return between_writes[a] < between_writes[b];
    });
    const unsigned fast_column = eligible.front(), slow_column = eligible.back();
    const auto [min_retention, max_retention] = std::minmax_element(between_writes.begin(), between_writes.end());
    const unsigned global_fast = min_retention - between_writes.begin();
    const unsigned global_slow = max_retention - between_writes.begin();
    std::vector<uint32_t> masks{0, 1u << fast_column, 1u << slow_column};
    for (unsigned column : {global_fast, global_slow}) {
        const auto mask = 1u << column;
        if (std::ranges::find(masks, mask) == masks.end()) masks.push_back(mask);
    }
    std::cout << "{\"seed\":" << seed << ",\"fast\":" << fast_column << ",\"slow\":" << slow_column
              << ",\"global_fast\":" << global_fast << ",\"global_slow\":" << global_slow
              << ",\"discovery_ticks\":" << n << ",\"usage\":"; array_json(used);
    std::cout << ",\"retention\":"; array_json(retention);
    std::cout << ",\"write_retention\":"; array_json(per_write);
    std::cout << ",\"between_write_retention\":"; array_json(between_writes);
    std::cout << ",\"conditions\":[";
    bool first = true;
    for (const auto fault : {Fault::nominal, Fault::glare}) {
        for (const auto mask : masks) {
            auto model = load_as<adv::SymmetricRuntime>(weights);
            World calibration(5157871u + seed * 5939u);
            model.growth = model.consolidate = false;
            for (unsigned t = 0; t < 4100; ++t) dense(model, calibration.next(0), t);
            model.backbone.lesion = mask;
            World held_out(2877283u + seed * 6257u, fault);
            Metric result;
            std::array<unsigned, 16> eval_used{};
            for (unsigned t = 0; t < 32768; ++t) {
                const auto o = held_out.next(0);
                result.add(model.step(o.frame), o);
                for (auto i : model.backbone.selected) ++eval_used[i];
            }
            if (!first) std::cout << ',';
            first = false;
            std::cout << "{\"fault\":" << static_cast<int>(fault) << ",\"mask\":" << mask << ",\"metric\":";
            result.print(std::cout);
            std::cout << ",\"usage\":"; array_json(eval_used);
            std::cout << '}';
        }
    }
    std::cout << "]}";
}

void seed_slots(Adversarial& model, unsigned capacity, bool same_cue = false) {
    for (unsigned group = 0; group < capacity; ++group) {
        if (group) { model.backbone.reserve(); model.backbone.activate(group, {}); }
        const unsigned variant = same_cue ? 0 : group;
        for (int k = 0; k < classes; ++k) {
            // Populate all cue slots so the complete-event path runs at full bank width.
            model.bank[group].cues.center[k] = World::carrier(k, variant);
        }
        model.bank[group].cues.size = classes;
        model.bank[group].residual = same_cue ? adv::Residual{static_cast<float>(group), 0.f} : adv::Residual{};
    }
}

template <typename Model>
void benchmark(const fs::path& weights, const fs::path& raw, bool reverse, unsigned kind = 0) {
    std::ofstream samples(raw, std::ios::binary);
    std::cout << '[';
    bool first = true;
    double checksum = 0.;
    const unsigned sizes = kind < 2 ? 5 : 1;
    for (unsigned cell = 0; cell < sizes; ++cell) {
        const unsigned cap = reverse ? sizes - cell : 1 + cell;
        for (unsigned learn = 0; learn < 2; ++learn) {
            std::vector<uint64_t> times;
            std::vector<uint64_t> event_times, non_event_times;
            constexpr unsigned warm = 8192, n = 16384, repetitions = 3;
            size_t bytes = 0;
            for (unsigned seed = 0; seed < 3; ++seed) {
                for (unsigned repeat = 0; repeat < repetitions; ++repeat) {
                    auto model = load_as<Model>(checkpoint(weights, seed, kind));
                    if constexpr (std::is_same_v<Model, Adversarial>) {
                        if (model.competes()) seed_slots(model, cap, true);
                        model.growth = model.consolidate = false;
                        bytes = model.backbone.bytes() + sizeof(model) - sizeof(adv::MatchedRuntime);
                    } else {
                        for (unsigned g = 1; g < cap; ++g) {
                            model.reserve();
                            model.activate(g, {10.f * g, 0.f, 0.f, 0.f});
                        }
                        model.growth_enabled = false;
                        model.credit_limit = std::numeric_limits<unsigned>::max();
                        bytes = model.bytes();
                    }
                    World world(1520093u + seed * 6173u);
                    unsigned write_age = 0;
                    bool prev_event = false;
                    for (unsigned t = 0; t < warm + n; ++t) {
                        const auto o = world.next(0);
                        const bool writing = o.frame[47] > .5f;
                        const bool cue_boundary = (write_age && !writing) || (write_age == 2 && writing);
                        const bool event = cue_boundary || prev_event;
                        prev_event = cue_boundary;
                        write_age = writing ? write_age + 1 : 0;
                        const Delivery d{t, true, o.target, o.label};
                        if (t < warm) {
                            dense(model, o, t);
                            continue;
                        }
                        const auto start = std::chrono::steady_clock::now();
                        Output y;
                        if constexpr (std::is_same_v<Model, Adversarial>)
                            y = learn ? model.step_and_learn(o.frame, &d) : model.step(o.frame);
                        else
                            y = learn ? model.step_and_learn(o.frame, {d.target, d.label}) : model.step(o.frame);
                        const auto end = std::chrono::steady_clock::now();
                        checksum += y[0];
                        const uint64_t elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
                        times.push_back(elapsed);
                        (event ? event_times : non_event_times).push_back(elapsed);
                    }
                    if constexpr (std::is_same_v<Model, Adversarial>) {
                        if (model.backbone.chosen != 0 || model.bank[0].learner.covered != classes ||
                            model.bank[0].learner.physical != warm + n * learn)
                            throw std::runtime_error("invalid Adv timing route or learner workload");
                    } else {
                        if (model.chosen != 0 || model.slot[0].learner.samples != warm + n * learn ||
                            std::ranges::any_of(model.slot[0].learner.hits, [](unsigned hit) { return hit == 0; }))
                            throw std::runtime_error("invalid Scale timing route or learner workload");
                    }
                }
            }
            samples.write(reinterpret_cast<const char*>(times.data()), times.size() * sizeof(uint64_t));
            auto stats = [](std::vector<uint64_t>& v) {
                std::sort(v.begin(), v.end());
                return std::array<uint64_t, 4>{v[(v.size() * 50 + 99) / 100 - 1],
                    v[(v.size() * 95 + 99) / 100 - 1], v[(v.size() * 99 + 99) / 100 - 1], v.back()};
            };
            if (!first) std::cout << ',';
            first = false;
            const unsigned columns = kind < 3 ? 12 + 4 * cap : 0;
            std::cout << "{\"model\":" << kind << ",\"columns\":" << columns << ",\"learn\":" << learn << ",\"bytes\":" << bytes
                      << ",\"n\":" << times.size() << ",\"event_n\":" << event_times.size() << ",\"ns\":";
            array_json(stats(times));
            std::cout << ",\"event_ns\":"; array_json(stats(event_times));
            std::cout << ",\"ordinary_ns\":"; array_json(stats(non_event_times));
            std::cout << '}';
        }
    }
    if (!samples || !std::isfinite(checksum)) throw std::runtime_error("invalid timing output");
    std::cout << "]\n";
}

struct FixtureRow {
    Frame raw;
    uint32_t learn, supplied;
    Delivery delivery;
};

void trace_adv(const fs::path& weights, const fs::path& fixture, const fs::path& trace, unsigned cap) {
    auto model = load_as<Adversarial>(weights);
    if (model.backbone.dynamic()) seed_slots(model, cap);
    model.consolidate = model.growth = false;
    std::ifstream in(fixture, std::ios::binary);
    std::ofstream out(trace, std::ios::binary);
    // Read fields individually to keep the fixture independent of ABI padding.
    FixtureRow row;
    uint32_t physical;
    while (in.read(reinterpret_cast<char*>(row.raw.data()), sizeof(row.raw))) {
        read(in, row.learn); read(in, row.supplied); read(in, row.delivery.source);
        read(in, physical); read(in, row.delivery.target); read(in, row.delivery.label);
        if (!in) throw std::runtime_error("truncated trace fixture");
        row.delivery.physical = physical;
        const auto y = row.learn ? model.step_and_learn(row.raw, row.supplied ? &row.delivery : nullptr) : model.step(row.raw);
        const unsigned g = model.backbone.chosen;
        write(out, y); write(out, model.backbone.last_feature); write(out, g); write(out, model.backbone.last_columns);
        write(out, model.match); write(out, model.innovations.moment);
        for (const auto& b : model.bank) {
            const auto& p = b.learner;
            write(out, p.hits); write(out, p.correction); write(out, p.covariance); write(out, p.center);
            write(out, p.physical); write(out, p.labels); write(out, p.clipped); write(out, p.discounted);
        }
    }
    if (!out) throw std::runtime_error("trace output failed");
}

void trace_sym(const fs::path& weights, const fs::path& fixture, const fs::path& trace) {
    auto model = load_as<adv::SymmetricRuntime>(weights);
    std::ifstream in(fixture, std::ios::binary);
    std::ofstream out(trace, std::ios::binary);
    Frame raw;
    while (in.read(reinterpret_cast<char*>(raw.data()), sizeof(raw))) {
        const auto y = model.step(raw);
        write(out, y); write(out, model.backbone.last_feature); write(out, model.backbone.selected);
    }
    if (!out) throw std::runtime_error("symmetry trace output failed");
}

int main(int argc, char** argv) try {
    if (argc < 4) throw std::runtime_error("expected mode, checkpoint directory, and output");
    const std::string mode = argv[1];
    const fs::path dir = argv[2], target = argv[3];
    if (mode == "trace" && argc == 6) { trace_adv(dir, target, argv[4], std::stoul(argv[5])); return 0; }
    if (mode == "trace-sym" && argc == 5) { trace_sym(dir, target, argv[4]); return 0; }
    std::ofstream json(target);
    if (!json) throw std::runtime_error("cannot open JSON output");
    struct Redirect {
        std::streambuf* original;
        ~Redirect() { std::cout.rdbuf(original); }
    } redirect{std::cout.rdbuf(json.rdbuf())};
    std::cout << std::setprecision(10);
    if (mode == "bench" && argc == 7) {
        const unsigned kind = std::stoul(argv[6]);
        if (kind >= groups) throw std::runtime_error("invalid benchmark model");
        benchmark<Adversarial>(dir, argv[4], std::stoi(argv[5]) != 0, kind);
    }
    else if (mode == "bench-scale" && argc == 6) benchmark<Runtime>(dir, argv[4], std::stoi(argv[5]) != 0);
    else if (mode == "probe" && argc == 5) physical_probe(argv[4]);
    else if (mode == "macs") {
        std::cout << "{\"normal_upper_bound\":";
        array_json(adv::ordinary_macs);
        std::cout << ",\"event_upper_bound\":";
        array_json(adv::peak_macs);
        std::cout << "}\n";
    }
    else {
        std::cout << "[\n";
        bool first = true;
        auto separate = [&] { if (!first) std::cout << ",\n"; first = false; };
        for (unsigned seed = 0; seed < 3; ++seed) {
            const auto sym_weights = dir / ("sym_s" + std::to_string(seed) + ".bin");
            if (mode == "symmetry") {
                separate();
                symmetry(sym_weights, seed);
            } else if (mode == "symmetry-lifetime") {
                for (unsigned suite : {1, 2})
                    for (unsigned tier : {1, 2, 3}) {
                        separate();
                        lifetime<adv::SymmetricRuntime>(sym_weights, seed, suite == 2, tier, Routing::joint);
                    }
            } else if (mode == "symmetry-ood") {
                for (unsigned impairment = 0; impairment < 4; ++impairment) {
                    separate();
                    ood<adv::SymmetricRuntime>(sym_weights, seed, 0, static_cast<Fault>(impairment));
                }
            } else if (mode == "lifetime") {
                for (unsigned suite : {1, 2}) {
                    for (unsigned tier : {1, 2, 3}) {
                        for (unsigned model = 0; model < 5; ++model) {
                            separate(); lifetime(checkpoint(dir, seed, model), seed, suite == 2, tier, Routing::joint);
                        }
                    }
                    for (const auto router : {Routing::cues_only, Routing::residual_only, Routing::disabled}) {
                        separate(); lifetime(checkpoint(dir, seed, 0), seed, suite == 2, 3, router);
                    }
                }
            } else if (mode == "ood") {
                for (unsigned model = 0; model < 5; ++model)
                    for (unsigned impairment = 0; impairment < 4; ++impairment) {
                        const auto fault = static_cast<Fault>(impairment);
                        const auto weights = checkpoint(dir, seed, model);
                        separate(); ood<Adversarial>(weights, seed, model, fault);
                        if (model == 0) {
                            separate(); ood<Runtime>(weights, seed, model, fault);
                        }
                    }
            } else throw std::runtime_error("unknown mode");
        }
        std::cout << "\n]\n";
    }
    json.flush();
    if (!json) throw std::runtime_error("JSON write failed");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
