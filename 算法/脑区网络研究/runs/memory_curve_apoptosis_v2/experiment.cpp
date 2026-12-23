#include <optional>
#define FREETOPO_PLAYBACK_ONLY
#include "../../freetopo_v1/freetopo_v1_bench.cpp"

#ifndef FREETOPO_BASELINE_HEADER
#include "counterfactual.hpp"

namespace freetopo::allocation_probe {
extern bool measure;
extern std::uint64_t allocations;
}
using freetopo::allocation_probe::allocations;
using freetopo::allocation_probe::measure;
#endif

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

constexpr std::array policies{"None", "NaiveTTL-Short", "NaiveTTL-Long", "MemoryCurve-v2"};

#ifndef FREETOPO_BASELINE_HEADER
ft::ApoptosisConfig config(unsigned policy) {
    ft::ApoptosisConfig result;
    if (policy == 3) result.policy = ft::ApoptosisPolicy::MemoryCurve;
    if (policy == 1 || policy == 2) {
        result.policy = ft::ApoptosisPolicy::NaiveTTL;
        result.ttl_ticks = policy == 1 ? 6000 : 64000;
    }
    return result;
}
#endif

struct Replay final : Playback {
    unsigned policy;
    std::ostream* exact;
    std::ostream* series;
    uint64_t signature = 14695981039346656037ull;
    uint64_t steps = 0, learning_steps = 0, used_slot_ticks = 0, allocation_calls = 0;
    unsigned peak = 0, final = 0, final_mask = 0;
    uint64_t jumps = 0, jump_mismatches = 0;
    double maximum_jump = 0.;
#ifndef FREETOPO_BASELINE_HEADER
    uint64_t deaths = 0, evictions = 0, boosts = 0, rejected = 0, recruits = 0, reuses = 0, freezes = 0;
    using Exposure = std::array<unsigned, 9>;
    std::array<Exposure, ft::groups> exposure{};
    struct Event {
        uint64_t tick;
        unsigned slot, generation;
        int regime, owner;
        const char* kind;
        float r, old_s, new_s;
    };
    std::vector<Event> events;
    int regime = -1;
#endif

    Replay(unsigned arm, std::ostream* exact_trace = nullptr, std::ostream* time_series = nullptr)
        : policy(arm), exact(exact_trace), series(time_series) {}

    void start(ft::Runtime& model) override {
#ifndef FREETOPO_BASELINE_HEADER
        require(model.configure_apoptosis(config(policy)), "policy configuration failed");
#else
        (void)model;
        require(!policy, "baseline only supports None");
#endif
    }

    void mix(uint32_t word) { signature = (signature ^ word) * 1099511628211ull; }
    void mix(float value) { mix(std::bit_cast<uint32_t>(value)); }

    ft::Output run(ft::Runtime& model, const Observation& o, bool learn, const ft::Delivery* d) override {
        for (const float x : o.frame) mix(x);
        for (const float x : o.target) mix(x);
        mix(static_cast<uint32_t>(o.label + 1));
        mix(static_cast<uint32_t>(learn) + 2u * (d != nullptr));
        if (d) {
            mix(static_cast<uint32_t>(d->source));
            mix(static_cast<uint32_t>(d->label + 1));
            mix(static_cast<uint32_t>(d->physical));
            for (const float x : d->target) mix(x);
        }

#ifndef FREETOPO_BASELINE_HEADER
        std::array<bool, ft::groups> was_active{}, was_frozen{};
        std::array<uint32_t, ft::groups> generation{};
        std::array<float, ft::groups> old_stability{}, r{}, r_after_idle{}, wakeup{};
        bool possible_death = false;
        const auto& settings = model.apoptosis_config();
        for (unsigned g = 1; g < ft::groups; ++g) {
            const auto& b = model.bank[g];
            was_active[g] = b.active;
            was_frozen[g] = b.freeze != 0;
            generation[g] = b.generation;
            old_stability[g] = b.stability;
            wakeup[g] = b.wakeup_r;
            if (!b.active || !policy) continue;
            const auto next_idle = b.idle_ticks + (b.idle_ticks < std::numeric_limits<uint32_t>::max());
            if (policy == 3) {
                r[g] = b.retrievability();
                r_after_idle[g] = b.stability / (b.stability + static_cast<float>(next_idle));
                possible_death |= r_after_idle[g] < (b.freeze ? settings.r_death_cons : settings.r_death_prob);
            } else {
                r[g] = r_after_idle[g] = 1.f;
                possible_death |= next_idle > settings.ttl_ticks;
            }
        }
        using Counterfactual = freetopo::no_natural_death::Runtime;
        std::optional<Counterfactual> control;
        if (possible_death) control.emplace(std::bit_cast<Counterfactual>(model));
        const auto before_allocations = allocations;
        measure = true;
#endif
        const auto y = Playback::run(model, o, learn, d);
#ifndef FREETOPO_BASELINE_HEADER
        measure = false;
        allocation_calls += allocations - before_allocations;
        if (model.natural_deaths != deaths) {
            require(control.has_value(), "death counterfactual was not staged");
            namespace cf = freetopo::no_natural_death;
            const auto delivery = d ? std::bit_cast<cf::Delivery>(*d) : cf::Delivery{};
            const auto alternate = learn ? control->step_and_learn(o.frame, d ? &delivery : nullptr)
                                         : control->step(o.frame);
            const auto count = model.natural_deaths - deaths;
            jumps += count;
            jump_mismatches += count * (std::memcmp(y.data(), alternate.data(), sizeof(y)) != 0);
            for (unsigned i = 0; i < y.size(); ++i)
                maximum_jump = std::max(maximum_jump, std::abs(static_cast<double>(y[i]) - alternate[i]));
        }
        if (regime >= 0) {
            for (unsigned g = 1; g < ft::groups; ++g) {
                const auto& b = model.bank[g];
                const auto& count = exposure[g];
                const auto highest = std::max_element(count.begin(), count.end());
                const int owner = *highest ? static_cast<int>(highest - count.begin()) : -1;
                if (generation[g] != b.generation) {
                    if (was_active[g]) {
                        const auto& last = model.last_apoptosis_event;
                        const float retired_r = last.tick == steps && last.slot == g &&
                            last.generation == generation[g] + 1 ? last.retrievability
                            : b.active ? r[g] : r_after_idle[g];
                        events.push_back({steps, g, generation[g] + 1, regime, owner,
                            b.active ? "pressure" : "death", retired_r, old_stability[g], 0.f});
                    }
                    if (b.active) events.push_back({steps, g, b.generation, regime, -1, "recruit", 1.f, 0.f, b.stability});
                    exposure[g] = {};
                }
                if (b.freeze != 0 && (!was_frozen[g] || generation[g] != b.generation))
                    events.push_back({steps, g, b.generation, regime, owner, "freeze", b.retrievability(),
                                      old_stability[g], b.stability});
                if (was_frozen[g] && b.generation == generation[g] && b.stability > old_stability[g]) {
                    events.push_back({steps, g, b.generation, regime, owner, "boost",
                                      wakeup[g], old_stability[g], b.stability});
                }
            }
            ++exposure[model.chosen][regime];
        }
        for (unsigned g = 1; g < ft::groups; ++g) {
            const auto& b = model.bank[g];
            recruits += b.active && generation[g] != b.generation;
            reuses += b.active && generation[g] && generation[g] != b.generation;
            freezes += b.freeze != 0 && (!was_frozen[g] || generation[g] != b.generation);
        }
        deaths = model.natural_deaths;
        evictions = model.pressure_evictions;
        boosts = model.spacing_boosts;
        rejected = model.dead_or_recycled_deliveries;
        if (series) {
            const std::array<uint32_t, 6> row{static_cast<uint32_t>(regime), model.chosen, model.allocated,
                static_cast<uint32_t>(deaths), static_cast<uint32_t>(evictions), static_cast<uint32_t>(boosts)};
            write(*series, row);
            for (const auto& b : model.bank) {
                write(*series, b.generation);
                write(*series, static_cast<uint32_t>(b.active) + 2u * (b.freeze != 0));
                write(*series, b.idle_ticks);
                write(*series, b.stability);
                write(*series, b.retrievability());
            }
        }
#endif
        ++steps;
        learning_steps += learn;
        used_slot_ticks += model.allocated;
        peak = std::max(peak, model.allocated);
        if (exact) {
            write(*exact, y);
            write(*exact, model.last_feature);
            write(*exact, model.last_route.ids);
            write(*exact, model.last_route.weights);
            write(*exact, model.last_route.native_fast);
            write(*exact, model.chosen);
            write(*exact, model.allocated);
            write(*exact, model.open_group);
            write(*exact, model.stale);
            write(*exact, model.frozen_deliveries);
        }
        return y;
    }

    void finish(const ft::Runtime& model) override {
        final = model.allocated;
        for (unsigned g = 0; g < ft::groups; ++g) {
#ifdef FREETOPO_BASELINE_HEADER
            const bool active = g < model.allocated;
#else
            const bool active = model.bank[g].active;
#endif
            final_mask |= static_cast<unsigned>(active) << g;
        }
    }

    void stats() const {
        std::cout << "{\"steps\":" << steps << ",\"learning_steps\":" << learning_steps
                  << ",\"input_fingerprint\":\"" << signature << "\",\"mean_slots\":"
                  << static_cast<double>(used_slot_ticks) / steps << ",\"peak_slots\":" << peak
                  << ",\"final_slots\":" << final << ",\"final_mask\":" << final_mask
                  << ",\"allocation_calls\":" << allocation_calls << ",\"death_jump_cases\":" << jumps
                  << ",\"death_jump_bit_mismatches\":" << jump_mismatches << ",\"maximum_death_jump\":" << maximum_jump;
#ifndef FREETOPO_BASELINE_HEADER
        std::cout << ",\"recruits\":" << recruits << ",\"reuses\":" << reuses << ",\"freezes\":" << freezes
                  << ",\"natural_deaths\":" << deaths << ",\"pressure_evictions\":" << evictions
                  << ",\"spacing_boosts\":" << boosts << ",\"dead_or_recycled_deliveries\":" << rejected;
        if (regime >= 0) {
            std::cout << ",\"events\":[";
            bool first = true;
            for (const auto& e : events) {
                if (!first) std::cout << ',';
                first = false;
                std::cout << '[' << e.tick << ',' << e.slot << ',' << e.generation << ',' << e.regime << ',' << e.owner
                          << ",\"" << e.kind << "\"," << e.r << ',' << e.old_s << ',' << e.new_s << ']';
            }
            std::cout << ']';
        }
#endif
        std::cout << '}';
    }
};

void core_replay(const fs::path& weights, const fs::path& raw, bool route) {
    std::ofstream exact(raw / (route ? "route_exact.bin" : "core_exact.bin"), std::ios::binary);
    require(exact.good(), "cannot write exact traces");
    std::cout << '[';
    bool first = true;
#ifdef FREETOPO_BASELINE_HEADER
    constexpr std::array arms{0u};
#else
    const std::vector<unsigned> arms = route ? std::vector{0u, 1u, 2u, 3u} : std::vector{0u, 3u};
#endif
    for (const unsigned p : arms)
        for (unsigned seed = 0; seed < 3; ++seed) {
            const auto path = free_checkpoint(weights, seed);
            const auto play = [&](auto replay, const char* protocol, unsigned stream) {
                if (!first) std::cout << ",\n";
                first = false;
                Replay audit(p, !p ? &exact : nullptr);
                std::cout << "{\"policy\":\"" << policies[p] << "\",\"protocol\":\"" << protocol
                          << "\",\"fit_seed\":" << seed << ",\"stream\":" << stream << ",\"result\":";
                replay(&audit);
                std::cout << ",\"lifecycle\":";
                audit.stats();
                std::cout << '}';
            };
            if (route) {
                for (const unsigned stream : {seed, seed + 10})
                    play([&](Playback* p) { lifetime_diff(path, stream, p); }, "RouteAB", stream);
            } else {
                for (unsigned fault = 0; fault < 4; ++fault)
                    play([&](Playback* p) { quality_free(path, seed, static_cast<Fault>(fault), ft::Lesion::none, p); },
                         "OOD", fault);
                for (const bool mixed : {false, true})
                    play([&](Playback* p) { lifetime_free(path, seed, mixed, 3, ft::ContextRouting::joint, p); },
                         "Adv-F3", mixed ? 2 : 1);
            }
        }
    exact.flush();
    require(exact.good(), "exact trace write failed");
    std::cout << "]\n";
}

#ifndef FREETOPO_BASELINE_HEADER
#include "../memory_curve_apoptosis_v1/lifetime_fixture.hpp"
#include "systems_fixture.hpp"
#endif

}  // namespace

int main(int argc, char** argv) try {
    require(argc >= 4, "usage: experiment a|b|c|dormancy|systems|timing WEIGHTS RAW [CORE]");
    std::cout << std::setprecision(10);
    const std::string_view mode = argv[1];
    const fs::path weights = argv[2], raw = argv[3];
    if (mode == "b" || mode == "c") core_replay(weights, raw, mode == "b");
#ifndef FREETOPO_BASELINE_HEADER
    else if (mode == "a") lifetime_nine(weights, raw);
    else if (mode == "dormancy") dormancy(weights);
    else if (mode == "systems") systems(weights, raw);
    else if (mode == "timing" && argc == 5) timing(weights, raw, std::stoul(argv[4]));
#endif
    else throw std::runtime_error("unknown mode or arguments");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
