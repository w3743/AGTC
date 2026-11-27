#ifdef FREETOPO_BASELINE_HEADER
#include FREETOPO_BASELINE_HEADER
#else
#include "freetopo_v1_runtime.hpp"
#endif

#include "../edge_adversarial_v1_runtime.hpp"
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sched.h>
#include <sstream>
#include <string_view>
#include <sys/resource.h>

// Keep the original experiment entry point out of the global namespace.
namespace fixtures {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#include "../edge_adversarial_v1_bench.cpp"
#pragma GCC diagnostic pop
}

namespace ft = freetopo::v1;
using namespace fixtures;

namespace {

ft::Runtime load_free(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    ft::Runtime model;
    if (!in || !model.load(in)) throw std::runtime_error("invalid FreeTopo checkpoint: " + path.string());
    return model;
}

fs::path free_checkpoint(const fs::path& dir, unsigned seed) {
    return dir / ("stage0_s" + std::to_string(seed) + "_nodelta.ftbin");
}

ft::Delivery delivery(const Delivery& d) {
    return {d.source, d.physical, d.target, d.label};
}

template <class Model>
void prepare(Model& model, unsigned capacity, bool timing) {
    if (capacity < 1 || capacity > groups) throw std::runtime_error("capacity outside 1..5");
    if constexpr (std::is_same_v<Model, ft::Runtime>) {
        for (unsigned g = 1; g < capacity; ++g) {
            ft::Context equilibrium{};
            ft::Cue cue{};
            if (!timing) {
                equilibrium[0] = static_cast<float>(g) / 3.f;
                cue[g - 1] = 1.f;
            }
            if (!model.recruit(equilibrium, cue)) throw std::runtime_error("fixture recruitment failed");
        }
        if (timing)
            for (unsigned g = 0; g < capacity; ++g) {
                model.bank[g].cues.size = classes;
                for (int label = 0; label < classes; ++label)
                    model.bank[g].cues.center[label] = World::carrier(label, 0);
                model.bank[g].residual = {static_cast<float>(g), 0.f};
            }
    } else {
        seed_slots(model, capacity, true);
    }
    model.growth = model.consolidate = false;
}

struct RouteAudit {
    std::array<uint64_t, 16> native_fast{};
    std::array<uint64_t, 15> fast_visits{};
    uint64_t initial_ticks = 0;

    void add(const ft::Runtime& model) {
        ++native_fast.at(model.last_route.native_fast);
        if (model.chosen != 0) return;
        ++initial_ticks;
        for (const auto id : model.last_route.ids)
            if (id >= 0 && id < static_cast<int>(fast_visits.size())) ++fast_visits[id];
    }

    void print() const {
        std::cout << ",\"native_fast_histogram\":";
        array_json(native_fast);
        std::cout << ",\"initial_fast_visits\":";
        array_json(fast_visits);
        std::cout << ",\"initial_ticks\":" << initial_ticks;
    }
};

// An optional observer lets offline experiments reuse the exact published streams.
struct Playback {
    virtual ~Playback() = default;
    virtual void start(ft::Runtime&) {}
    virtual ft::Output run(ft::Runtime& model, const Observation& o, bool learn, const ft::Delivery* d) {
        return learn ? model.step_and_learn(o.frame, d) : model.step(o.frame);
    }
    virtual void finish(const ft::Runtime&) {}
};

void quality_free(const fs::path& weights, unsigned seed, Fault fault, ft::Lesion lesion,
                  Playback* playback = nullptr) {
    auto model = load_free(weights);
    if (playback) playback->start(model);
    // Match Adv calibration and the four observation streams exactly.
    model.growth = model.consolidate = false;
    World calibration(8521971u + seed * 4019u);
    for (unsigned t = 0; t < 4100; ++t) {
        const auto o = calibration.next(0);
        const ft::Delivery update{t, true, o.target, o.label};
        if (playback) playback->run(model, o, true, &update);
        else model.step_and_learn(o.frame, &update);
    }
    model.lesion = lesion;
    World world(1723283u + seed * 4289u, fault);
    Metric full, physical_hold, in_fault, strict_nonvisual;
    unsigned nn_writes = 0, nn_queries = 0;
    RouteAudit audit;
    for (unsigned t = 0; t < 16384; ++t) {
        auto o = world.next(0);
        const auto y = playback ? playback->run(model, o, false, nullptr) : model.step(o.frame);
        audit.add(model);
        full.add(y, o);
        if (t % 240 < 120) physical_hold.add(y, o);
        if (fault == Fault::nominal) continue;
        const bool strict = fault != Fault::freeze || (t % 240 < 120 && world.last_write > t / 240 * 240);
        if (strict && o.label >= 0) strict_nonvisual.add(y, o);
        if (fault == Fault::freeze && (t % 240 >= 120 || world.last_write <= t / 240 * 240)) o.label = -1;
        in_fault.add(y, o);
        const bool nonzero = std::any_of(o.frame.begin() + 31, o.frame.begin() + 44,
                                         [](float value) { return value != 0.f; });
        nn_writes += nonzero && o.frame[47] > .5f &&
            (fault != Fault::freeze || (t % 240 < 120 && world.last_write > t / 240 * 240 &&
             world.last_write + write_length <= t / 240 * 240 + 120));
        nn_queries += nonzero && o.label >= 0;
    }
    std::cout << "{\"seed\":" << seed << ",\"model\":5,\"fault\":" << static_cast<int>(fault)
              << ",\"lesion\":" << static_cast<int>(lesion) << ",\"full\":";
    full.print(std::cout);
    std::cout << ",\"physical_hold\":";
    physical_hold.print(std::cout);
    if (fault != Fault::nominal) {
        if (!nn_writes || nn_queries != in_fault.queries || !strict_nonvisual.queries)
            throw std::runtime_error("missing visual fault coverage");
        std::cout << ",\"in_fault\":";
        in_fault.print(std::cout);
        std::cout << ",\"nonvisual\":";
        strict_nonvisual.print(std::cout);
        std::cout << ",\"nonzero_visual_writes\":" << nn_writes << ",\"nonzero_visual_queries\":" << nn_queries;
    }
    audit.print();
    std::cout << ",\"dropout\":" << world.dropped << ",\"impulses\":" << world.impulses
              << ",\"frozen\":" << world.frozen << ",\"slots\":" << world.observed_slots << '}';
    if (playback) playback->finish(model);
}

[[maybe_unused]] void trace_free(const fs::path& weights, const fs::path& fixture, const fs::path& trace, unsigned capacity,
                unsigned lifecycle) {
    static_assert(std::endian::native == std::endian::little);
    auto model = load_free(weights);
    prepare(model, capacity, false);
    if (capacity > 1) {
        model.bank[0].cues.size = 1;
        model.bank[0].cues.center[0][12] = 1.f;
    }
    model.growth = lifecycle == 1;
    model.consolidate = lifecycle != 0;
    std::ifstream in(fixture, std::ios::binary);
    std::ofstream out(trace, std::ios::binary);
    if (!in || !out) throw std::runtime_error("cannot open trace input or output");
    while (in.peek() != std::char_traits<char>::eof()) {
        ft::Frame frame;
        uint32_t flags, physical;
        ft::Delivery d;
        ft::DeltaEvent event;
        read(in, frame);
        read(in, flags);
        read(in, d.source);
        read(in, physical);
        read(in, d.target);
        read(in, d.label);
        read(in, event.write_key);
        read(in, event.read_key);
        read(in, event.value);
        read(in, event.gate);
        if (!in || flags > 3 || physical > 1) throw std::runtime_error("invalid trace fixture row");
        d.physical = physical;
        const auto y = flags & 1 ? model.step_and_learn(frame, flags & 2 ? &d : nullptr, &event)
                                 : model.step(frame, &event);
        write(out, y);
        write(out, model.last_feature);
        write(out, model.states);
        write(out, model.last_route.weights);
        write(out, model.delta_read);
        write(out, model.last_route.ids);
        write(out, static_cast<int32_t>(model.chosen));
        write(out, static_cast<int32_t>(model.allocated));
        write(out, static_cast<int32_t>(model.open_group));
        write(out, static_cast<int32_t>(model.last_route.native_fast));
        write(out, static_cast<uint64_t>(model.tick));
        write(out, static_cast<uint64_t>(model.stale));
        write(out, static_cast<uint64_t>(model.frozen_deliveries));
        write(out, model.context_match());
        write(out, model.residual_moment());
        write(out, static_cast<uint32_t>(model.novelty_count()));
        for (const auto& group : model.bank) {
            write(out, group.equilibrium);
            write(out, group.residual);
            write(out, uint64_t(group.start));
            write(out, uint64_t(group.freeze));
            write(out, uint32_t(group.capped));
            write(out, uint32_t(group.cues.size));
            write(out, group.cues.center);
            const auto& p = group.learner;
            write(out, p.center);
            write(out, p.hits);
            write(out, p.correction);
            write(out, p.covariance);
            write(out, p.physical);
            write(out, p.labels);
            write(out, p.clipped);
            write(out, p.discounted);
            write(out, p.covered);
        }
    }
    out.flush();
    if (in.bad() || !out) throw std::runtime_error("trace I/O failed");
}

std::string frozen_portfolio(const ft::Runtime& model, unsigned index) {
    std::ostringstream out(std::ios::binary);
    const auto& group = model.bank[index];
    const auto& p = group.learner;
    write(out, group.equilibrium);
    write(out, group.residual);
    write(out, group.start);
    write(out, group.freeze);
    write(out, group.capped);
    write(out, group.cues.size);
    write(out, group.cues.center);
    write(out, group.delta.value);
    write(out, p.center);
    write(out, p.hits);
    write(out, p.correction);
    write(out, p.covariance);
    write(out, p.physical);
    write(out, p.labels);
    write(out, p.clipped);
    write(out, p.discounted);
    write(out, p.covered);
    return out.str();
}

void lifetime_free(const fs::path& weights, unsigned seed, bool mixed, unsigned tier, ft::ContextRouting routing,
                   Playback* playback = nullptr) {
    auto model = load_free(weights);
    if (playback) playback->start(model);
    model.context_routing = routing;
    adv::LifetimeWorld world(2605901u + seed * 38959u, mixed);
    Random schedule{(878983u + seed * 54347u) | 1u};
    FeedbackStream feedback(tier, 667033u + seed * 81769u);
    std::array<int, groups> order{0, 1, 2, 3, 4}, expected{};
    std::array<std::string, groups> snapshot;
#ifndef FREETOPO_BASELINE_HEADER
    std::array<uint32_t, groups> generations{}, expected_generation{};
    const bool sparse = model.apoptosis_config().policy != ft::ApoptosisPolicy::None;
#endif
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
    for (auto& n : acquisition_lengths) n = 10900 + schedule.next() % 900;
    RouteAudit audit;
    std::cout << "{\"seed\":" << seed << ",\"model\":5,\"suite\":" << (mixed ? 2 : 1)
              << ",\"tier\":" << tier << ",\"router\":" << static_cast<int>(routing) << ",\"acquisition\":[";
    for (int regime = 0; regime < groups; ++regime) {
        Visit visit;
        const unsigned n = acquisition_lengths[regime];
        for (unsigned t = 0; t < n; ++t) {
            const auto o = world.next(regime);
            const auto* delivered = feedback.step(o, static_cast<unsigned>(model.tick), sigma[regime]);
            const ft::Delivery d = delivered ? delivery(*delivered) : ft::Delivery{};
            const auto* update = delivered ? &d : nullptr;
            const auto y = playback ? playback->run(model, o, true, update) : model.step_and_learn(o.frame, update);
            audit.add(model);
            visit.add(y, o, t, n, model.chosen, regime);
            for (unsigned g = 0; g < groups; ++g) {
#ifndef FREETOPO_BASELINE_HEADER
                if (playback && model.bank[g].generation != generations[g]) {
                    generations[g] = model.bank[g].generation;
                    snapshot[g].clear();
                }
#endif
                if (model.bank[g].freeze && snapshot[g].empty()) snapshot[g] = frozen_portfolio(model, g);
            }
        }
        expected[regime] = regime < static_cast<int>(model.allocated) && routing != ft::ContextRouting::disabled
                           ? regime : -1;
#ifndef FREETOPO_BASELINE_HEADER
        if (sparse) {
            const auto slot = static_cast<unsigned>(std::max_element(visit.routes.begin(), visit.routes.end()) -
                visit.routes.begin());
            expected[regime] = model.bank[slot].active ? static_cast<int>(slot) : -1;
            expected_generation[regime] = model.bank[slot].generation;
        }
#endif
        if (regime) std::cout << ',';
        visit.print(regime, model.columns());
    }
    const auto acquisition_ticks = model.tick;
    std::cout << "],\"tour\":[";
    for (int k = 0; k < groups; ++k) {
        Visit visit;
        const int regime = order[k];
        const unsigned n = 6150 + schedule.next() % 900;
        Metric early_correct, early_wrong;
        for (unsigned t = 0; t < n; ++t) {
            const auto o = world.next(regime);
            const auto y = playback ? playback->run(model, o, false, nullptr) : model.step(o.frame);
            audit.add(model);
            int target_slot = expected[regime];
#ifndef FREETOPO_BASELINE_HEADER
            if (sparse && target_slot >= 0 &&
                (!model.bank[target_slot].active || model.bank[target_slot].generation != expected_generation[regime]))
                target_slot = -1;
#endif
            visit.add(y, o, t, n, model.chosen, target_slot);
            if (t < n / 5) {
                auto& metric = static_cast<int>(model.chosen) == target_slot ? early_correct : early_wrong;
                metric.add(y, o);
            }
        }
        if (k) std::cout << ',';
        std::cout << "{\"visit\":";
        visit.print(regime, model.columns());
        std::cout << ",\"early_correct\":";
        if (early_correct.count) early_correct.print(std::cout); else std::cout << "null";
        std::cout << ",\"early_wrong\":";
        if (early_wrong.count) early_wrong.print(std::cout); else std::cout << "null";
        std::cout << '}';
    }
    std::cout << "],\"expected\":";
    array_json(expected);
    std::cout << ",\"sigma\":[";
    for (int g = 0; g < groups; ++g) { if (g) std::cout << ','; array_json(sigma[g]); }
    std::cout << "],\"groups\":[";
    bool first_group = true;
    for (unsigned g = 0; g < groups; ++g) {
#ifdef FREETOPO_BASELINE_HEADER
        if (g >= model.allocated) continue;
#else
        if (!model.bank[g].active) continue;
#endif
        const auto& b = model.bank[g];
        const auto& p = b.learner;
        if (!first_group) std::cout << ',';
        first_group = false;
        std::cout << "{\"start\":" << b.start << ",\"freeze\":" << b.freeze << ",\"capped\":" << b.capped
                  << ",\"byte_equal\":" << (!snapshot[g].empty() && snapshot[g] == frozen_portfolio(model, g))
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
              << ",\"mask\":\"" << feedback.mask << "\",\"stale\":" << model.stale
              << ",\"frozen_deliveries\":" << model.frozen_deliveries
              << ",\"fingerprint\":\"" << feedback.signature << "\"},\"switches\":" << model.switches;
    audit.print();
    std::cout << '}';
    if (playback) playback->finish(model);
}

void lifetime_diff(const fs::path& weights, unsigned stream, Playback* playback = nullptr) {
    auto model = load_free(weights);
    if (playback) playback->start(model);
    // Replay the v7/v8 order, acquisition lengths, tour lengths and clean feedback.
    World world(7654419u + stream * 92393u);
    Random schedule{(5932441u + stream * 49297u) | 1u};
    std::array<int, groups> order{0, 1, 2, 3, 4}, expected{};
#ifndef FREETOPO_BASELINE_HEADER
    std::array<uint32_t, groups> expected_generation{};
#endif
    for (int j = groups - 1; j > 0; --j) std::swap(order[j], order[schedule.next() % (j + 1)]);
    std::cout << "{\"seed\":" << stream << ",\"model\":5,\"acquisition\":[";
    for (int regime = 0; regime < groups; ++regime) {
        const unsigned n = 6300 + schedule.next() % 800;
        Visit visit;
        for (unsigned t = 0; t < n; ++t) {
            const auto o = world.next(regime);
            const ft::Delivery d{model.tick, true, o.target, o.label};
            const auto y = playback ? playback->run(model, o, true, &d) : model.step_and_learn(o.frame, &d);
            visit.add(y, o, t, n, model.chosen, regime);
        }
        expected[regime] = model.chosen;
#ifndef FREETOPO_BASELINE_HEADER
        expected_generation[regime] = model.bank[model.chosen].generation;
#endif
        if (regime) std::cout << ',';
        visit.print(regime, model.columns());
    }
    std::cout << "],\"tour\":[";
    for (int k = 0; k < groups; ++k) {
        const int regime = order[k];
        const unsigned n = 6175 + schedule.next() % 900;
        Visit visit;
        Metric early_wrong;
        for (unsigned t = 0; t < n; ++t) {
            const auto o = world.next(regime);
            const auto y = playback ? playback->run(model, o, false, nullptr) : model.step(o.frame);
            int target_slot = expected[regime];
#ifndef FREETOPO_BASELINE_HEADER
            if (!model.bank[target_slot].active || model.bank[target_slot].generation != expected_generation[regime])
                target_slot = -1;
#endif
            visit.add(y, o, t, n, model.chosen, target_slot);
            if (t < n / 5 && static_cast<int>(model.chosen) != target_slot) early_wrong.add(y, o);
        }
        if (k) std::cout << ',';
        std::cout << "{\"visit\":";
        visit.print(regime, model.columns());
        std::cout << ",\"early_wrong\":";
        if (early_wrong.count) early_wrong.print(std::cout); else std::cout << "null";
        std::cout << '}';
    }
    std::cout << "],\"expected\":";
    array_json(expected);
    std::cout << '}';
    if (playback) playback->finish(model);
}

struct TimingCell {
    unsigned seed, rep, capacity;
    bool candidate, learn;
};

std::array<uint64_t, 4> quantiles(std::vector<uint64_t>& samples) {
    if (samples.empty()) throw std::runtime_error("missing timing workload");
    std::sort(samples.begin(), samples.end());
    const auto at_percentile = [&](size_t p) { return samples[(samples.size() * p + 99) / 100 - 1]; };
    return {at_percentile(50), at_percentile(95), at_percentile(99), samples.back()};
}

template <class Model>
void time_cell(Model& model, const TimingCell& cell, unsigned n, std::ofstream& raw, uint64_t offset,
               bool prepared = false) {
    if (!prepared) prepare(model, cell.capacity, true);
    constexpr unsigned warm = 8192;
    World world(1520093u + cell.seed * 6173u);
    unsigned write_age = 0, other_route = 0;
    bool previous_event = false;
    std::vector<uint64_t> samples, ordinary, events;
    samples.reserve(n);
    ordinary.reserve(n);
    events.reserve(n);
    std::vector<uint64_t> raw_cell;
    raw_cell.reserve(n * 2ull);
    double checksum = 0.;
    for (unsigned t = 0; t < warm + n; ++t) {
        const auto o = world.next(0);
        const bool writing = o.frame[47] > .5f;
        const bool boundary = (write_age && !writing) || (write_age == 2 && writing);
        const bool event = boundary || previous_event;
        previous_event = boundary;
        write_age = writing ? write_age + 1 : 0;
        const bool learning = t < warm || cell.learn;
        auto execute = [&] {
            if constexpr (std::is_same_v<Model, ft::Runtime>) {
                const ft::Delivery d{t, true, o.target, o.label};
                return learning ? model.step_and_learn(o.frame, &d) : model.step(o.frame);
            } else {
                const Delivery d{t, true, o.target, o.label};
                return learning ? model.step_and_learn(o.frame, &d) : model.step(o.frame);
            }
        };
        if (t < warm) {
            execute();
            continue;
        }
        const auto begin = std::chrono::steady_clock::now();
        const auto y = execute();
        const auto end = std::chrono::steady_clock::now();
        checksum += y[0] + y[classes];
        const uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
        samples.push_back(ns);
        (event ? events : ordinary).push_back(ns);
        raw_cell.push_back(ns);
        raw_cell.push_back(event);
        if constexpr (std::is_same_v<Model, ft::Runtime>) other_route += model.chosen != 0;
        else other_route += model.backbone.chosen != 0;
    }
    const unsigned updates = model.bank[0].learner.physical;
    const bool matched = other_route == 0 && updates == warm + n * cell.learn &&
                         model.bank[0].learner.covered == classes;
    if (!std::isfinite(checksum)) throw std::runtime_error("nonfinite timing checksum");
    unsigned actual_columns;
    uint64_t allocated_bytes;
    if constexpr (std::is_same_v<Model, ft::Runtime>) {
        actual_columns = model.columns();
        allocated_bytes = sizeof(model);
    } else {
        actual_columns = model.backbone.columns();
        allocated_bytes = model.backbone.bytes() + sizeof(model) - sizeof(adv::MatchedRuntime);
    }
    raw.write(reinterpret_cast<const char*>(raw_cell.data()), raw_cell.size() * sizeof(uint64_t));
    std::cout << "{\"model\":" << (cell.candidate ? 5 : 0) << ",\"seed\":" << cell.seed
              << ",\"repeat\":" << cell.rep << ",\"capacity\":" << cell.capacity << ",\"columns\":" << actual_columns
              << ",\"learn\":" << cell.learn << ",\"runtime_bytes\":" << allocated_bytes
              << ",\"warm\":" << warm << ",\"n\":" << n << ",\"event_n\":" << events.size()
              << ",\"other_route_ticks\":" << other_route << ",\"physical_updates\":" << updates
              << ",\"matched_workload\":" << matched << ",\"checksum\":" << checksum
              << ",\"raw_byte_offset\":" << offset << ",\"ns\":";
    array_json(quantiles(samples));
    std::cout << ",\"event_ns\":";
    array_json(quantiles(events));
    std::cout << ",\"ordinary_ns\":";
    array_json(quantiles(ordinary));
    std::cout << '}';
}

[[maybe_unused]] void bind_cpu(unsigned core) {
    if (core >= CPU_SETSIZE) throw std::runtime_error("invalid CPU");
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    CPU_SET(core, &affinity);
    if (sched_setaffinity(0, sizeof(affinity), &affinity) || sched_getcpu() != static_cast<int>(core))
        throw std::runtime_error("setting CPU affinity failed");
}

[[maybe_unused]] void benchmark_paired(const fs::path& candidate, const fs::path& reference, const fs::path& samples,
                      unsigned core, unsigned repetitions, unsigned n) {
    if (n < 4096 || n > 1000000 || !repetitions || repetitions > 100)
        throw std::runtime_error("invalid timing repetitions or sample count");
    bind_cpu(core);
    std::ofstream raw(samples, std::ios::binary);
    if (!raw) throw std::runtime_error("cannot open raw timing output");
    std::mt19937 shuffle(14660401u);
    uint64_t offset = 0;
    std::vector<uint64_t> clock_cost;
    clock_cost.reserve(16384);
    for (int i = 0; i < 16384; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        const auto end = std::chrono::steady_clock::now();
        clock_cost.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
    }
    std::cout << "{\"core\":" << core << ",\"shuffle_seed\":14660401,\"clock\":\"steady_clock\",\"clock_pair_ns\":";
    array_json(quantiles(clock_cost));
    std::cout << ",\"runs\":[";
    for (unsigned rep = 0; rep < repetitions; ++rep) {
        std::vector<TimingCell> cells;
        for (unsigned seed = 0; seed < 3; ++seed)
            for (unsigned cap = 1; cap <= groups; ++cap)
                for (bool learn : {false, true})
                    for (bool candidate_arm : {false, true})
                        cells.push_back({seed, rep, cap, candidate_arm, learn});
        std::shuffle(cells.begin(), cells.end(), shuffle);
        for (const auto& cell : cells) {
            if (offset) std::cout << ',';
            if (cell.candidate) {
                auto model = load_free(free_checkpoint(candidate, cell.seed));
                time_cell(model, cell, n, raw, offset);
            } else {
                auto model = load_as<Adversarial>(checkpoint(reference, cell.seed, 0));
                time_cell(model, cell, n, raw, offset);
            }
            offset += 2ull * n * sizeof(uint64_t);
        }
    }
    raw.flush();
    if (!raw) throw std::runtime_error("raw timing output failed");
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("resource usage unavailable");
    auto seconds = [](const timeval& tv) { return tv.tv_sec + tv.tv_usec * 1e-6; };
    std::cout << "],\"process_peak_rss_kib\":" << usage.ru_maxrss
              << ",\"process_user_seconds\":" << seconds(usage.ru_utime)
              << ",\"process_system_seconds\":" << seconds(usage.ru_stime) << "}\n";
}

} // namespace

#ifndef FREETOPO_PLAYBACK_ONLY
int main(int argc, char** argv) try {
    if (argc < 5) throw std::runtime_error("expected mode, candidate checkpoint or directory, and output arguments");
    const std::string mode = argv[1];
    const fs::path candidate = argv[2];
    if (mode == "trace" && (argc >= 5 && argc <= 7)) {
        const unsigned capacity = argc >= 6 ? std::stoul(argv[5]) : 1;
        const unsigned lifecycle = argc == 7 ? std::stoul(argv[6]) : 0;
        if (lifecycle > 2) throw std::runtime_error("trace lifecycle must be 0, 1, or 2");
        trace_free(candidate, argv[3], argv[4], capacity, lifecycle);
        return 0;
    }
    const fs::path reference = argv[3];
    std::ofstream out(argv[4]);
    if (!out) throw std::runtime_error("cannot open JSON output");
    struct Redirect {
        std::streambuf* original;
        ~Redirect() { std::cout.rdbuf(original); }
    } redirect{std::cout.rdbuf(out.rdbuf())};
    std::cout << std::setprecision(10);
    if (mode == "bench" && argc == 9) {
        benchmark_paired(candidate, reference, argv[5], std::stoul(argv[6]), std::stoul(argv[7]), std::stoul(argv[8]));
    } else if ((mode == "quality" || mode == "lifetime" || mode == "route-protocol") && argc == 5) {
        std::cout << "[\n";
        bool first = true;
        const auto separate = [&] { if (!first) std::cout << ",\n"; first = false; };
        for (unsigned seed = 0; seed < 3; ++seed) {
            auto free_path = free_checkpoint(candidate, seed);
            auto adv_path = checkpoint(reference, seed, 0);
            if (mode == "quality") {
                for (unsigned fault = 0; fault < 4; ++fault) {
                    separate();
                    ood<Adversarial>(adv_path, seed, 0, static_cast<Fault>(fault));
                    separate();
                    ood<Runtime>(adv_path, seed, 0, static_cast<Fault>(fault));
                    separate();
                    ood<Adversarial>(checkpoint(reference, seed, 3), seed, 3, static_cast<Fault>(fault));
                    for (auto lesion : {ft::Lesion::none, ft::Lesion::fast, ft::Lesion::slow}) {
                        separate();
                        quality_free(free_path, seed, static_cast<Fault>(fault), lesion);
                    }
                }
            } else if (mode == "route-protocol") {
                for (unsigned stream : {seed, seed + 10}) {
                    separate();
                    lifetime_diff(free_path, stream);
                }
            } else {
                for (bool mixed : {false, true}) {
                    for (unsigned tier = 1; tier <= 3; ++tier) {
                        separate();
                        lifetime(adv_path, seed, mixed, tier, Routing::joint);
                        separate();
                        lifetime(checkpoint(reference, seed, 3), seed, mixed, tier, Routing::joint);
                        separate();
                        lifetime_free(free_path, seed, mixed, tier, ft::ContextRouting::joint);
                    }
                    for (const auto routing : {ft::ContextRouting::cues_only, ft::ContextRouting::residual_only,
                                               ft::ContextRouting::disabled}) {
                        separate();
                        lifetime_free(free_path, seed, mixed, 3, routing);
                    }
                }
            }
        }
        std::cout << "\n]\n";
    } else {
        throw std::runtime_error("usage: quality|lifetime FREE_DIR ADV_DIR JSON; bench FREE_DIR ADV_DIR JSON RAW CORE "
                                 "REPEATS N; trace MODEL FIXTURE OUTPUT [CAPACITY [LIFECYCLE]]");
    }
    out.flush();
    if (!out) throw std::runtime_error("JSON write failed");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
#endif
