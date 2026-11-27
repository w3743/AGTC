#pragma once

#include "edge_scale_v1_world.hpp"

namespace edge_adversarial {
using namespace edge_scale;

// Lifetime worlds keep physical innovations, event draws and sensor noise independent.
// Apart from the zero-intercept dynamics and cue schedule, nominal sensing matches Scale.
struct LifetimeWorld {
    struct Dynamics { float x, y, gain, coupling, drag; };
    static constexpr std::array<Dynamics, 3> dynamics{{
        {0.f, 0.f, .055f, .018f, .075f},
        {0.f, 0.f, .245f, .055f, .145f},
        {0.f, 0.f, -.205f, -.068f, .135f}
    }};
    static constexpr std::array<int, groups> mixed_dynamics{0, 0, 1, 1, 2};
    static constexpr std::array<int, groups> mixed_cue{0, 1, 1, 2, 2};
    bool mixed;
    Random random, event_random, sensor_random;
    Vec<2> state{}, drive{};
    uint32_t tick = 0, next_write = 0, last_write = 0, query_tick = 0;
    int current_event = -1;
    int written_pattern = 0, written_regime = 0;

    explicit LifetimeWorld(uint32_t seed, bool mixed_suite)
        : mixed(mixed_suite), random{seed | 1u}, event_random{(seed ^ 0x781bf561u) | 1u},
          sensor_random{(seed ^ 0x33c485b9u) | 1u} {
        next_write = 12 + event_random.next() % 13;
    }

    int rule(int pattern, int regime) const {
        // A shared lexicon with an overlapping, nontrivial label remapping.
        return (pattern + 3 * regime) % classes;
    }

    Observation next(int regime) {
        Observation o;
        const auto& d = dynamics[mixed ? mixed_dynamics[regime] : 0];
        drive[0] = .89f * drive[0] + .13f * random.gaussian();
        drive[1] = .88f * drive[1] + .13f * random.gaussian();
        const float x = state[0] - d.x, y = state[1] - d.y;
        state[0] = d.x + (1.f - d.drag) * x + d.coupling * y + d.gain * drive[0] + .017f * random.gaussian();
        state[1] = d.y + (1.f - d.drag) * y - d.coupling * x + d.gain * drive[1] + .017f * random.gaussian();
        o.target = state;
        for (int j = 0; j < 12; ++j) o.frame[j] = state[j / 6];
        for (int j = 12; j < 18; ++j) o.frame[j] = drive[(j - 12) / 3];
        if (tick == next_write) {
            written_pattern = static_cast<int>(event_random.next() % classes);
            written_regime = regime;
            current_event = rule(written_pattern, regime);
            last_write = tick;
            query_tick = tick + 64 + event_random.next() % 32;
            next_write = tick + 107 + event_random.next() % 17;
        }
        const bool writing = current_event >= 0 && tick - last_write < write_length;
        o.frame[47] = writing ? 1.f : 0.f;
        if (writing) {
            const auto cue = World::carrier(written_pattern, mixed ? mixed_cue[written_regime] : written_regime);
            for (int j = 0; j < 13; ++j) {
                const float s = cue[j];
                o.frame[18 + j] = 2.25f * s;
                o.frame[31 + j] = 2.25f * s;
            }
        }
        if (tick == query_tick && current_event >= 0) o.label = current_event;
        for (int j = 44; j < 47; ++j) o.frame[j] = .27f * sensor_random.gaussian();
        for (int j = 0; j < 47; ++j) {
            const float clean = o.frame[j] + .038f * sensor_random.gaussian();
            const bool drop = sensor_random.unit() < .10f;
            o.frame[j] = drop ? 0.f : clean;
        }
        ++tick;
        return o;
    }
};

}  // namespace edge_adversarial
