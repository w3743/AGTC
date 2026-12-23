#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>

namespace edge_scale {

inline constexpr int inputs = 48, width = 56, classes = 8, outputs = 10;
inline constexpr int active = 3, groups = 5, edge_count = 32;
inline constexpr int ssm = 64, rank = 24, attention = 8, hidden = 24, window = 128;
inline constexpr int sequence = 128, write_length = 12;
template <int N> using Vec = std::array<float, N>;
using Frame = Vec<inputs>;
using Feature = Vec<width>;
using Output = Vec<outputs>;
using Context = Vec<4>;

struct Observation {
    Frame frame{};
    Vec<2> target{};
    int label = -1;
};

// Portable 32-bit generator. Task draws are independent of model parameters.
struct Random {
    uint32_t state;
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    float unit() { return static_cast<float>(next() >> 8) * (1.f / 16777216.f); }
    float gaussian() {
        const float u = std::max(unit(), 1.e-7f);
        return std::sqrt(-2.f * std::log(u)) * std::cos(2.f * std::numbers::pi_v<float> * unit());
    }
};

enum class Fault { nominal, glare, mud, freeze };

struct World {
    struct Dynamics { float x, y, gain, coupling, drag; };
    static constexpr std::array<Dynamics, groups> dynamics{{
        {0.f, 0.f, .055f, .018f, .075f},
        {1.68f, .14f, .090f, -.022f, .090f},
        {-.12f, 1.68f, .074f, .037f, .115f},
        {-1.68f, -.16f, .125f, .045f, .150f},
        {.15f, -1.68f, .087f, -.035f, .065f}
    }};
    static constexpr float rho = .45f;
    Random random, event_random, sensor_random;
    Fault fault;
    Vec<2> state{}, drive{};
    Frame held{};
    uint32_t tick = 0, next_write = 0, last_write = 0, query_tick = 0;
    int current_event = -1;
    int written_pattern = 0, written_regime = 0;
    unsigned dropped = 0, impulses = 0, frozen = 0, observed_slots = 0, event_writes = 0;

    explicit World(uint32_t seed, Fault condition = Fault::nominal)
        : random{seed | 1u}, event_random{(seed ^ 0x781bf561u) | 1u},
          sensor_random{(seed ^ 0x33c485b9u) | 1u}, fault(condition) {
        next_write = 12 + event_random.next() % 13;
    }

    int rule(int pattern, int regime) const {
        // A shared lexicon with an overlapping, nontrivial label remapping.
        return (pattern + 3 * regime) % classes;
    }

    static Vec<13> carrier(int pattern, int regime) {
        Vec<13> v{};
        for (int i = 0; i < 8; ++i) {
            const float sign = std::popcount(static_cast<unsigned>(i & pattern)) % 2 ? -1.f : 1.f;
            v[i] = std::sqrt(rho / 8.f) * sign;
        }
        v[8 + regime] = (pattern % 2 ? -1.f : 1.f) * std::sqrt(1.f - rho);
        // Common orthogonal transforms distribute each cue without a
        // regime-only marker or a change to its geometry.
        for (int row = 0; row < 2; ++row) {
            Vec<13> u{};
            float inner = 0.f, energy = 0.f;
            for (int i = 0; i < 13; ++i) {
                u[i] = row ? static_cast<float>((i * 7 + 5) % 17 - 8) : static_cast<float>((i * 3 + 1) % 13 - 6);
                inner += v[i] * u[i];
                energy += u[i] * u[i];
            }
            for (int i = 0; i < 13; ++i) v[i] -= (2.f * inner / energy) * u[i];
        }
        return v;
    }

    Observation next(int regime) {
        Observation o;
        const auto& d = dynamics[regime];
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
            ++event_writes;
        }
        const bool writing = current_event >= 0 && tick - last_write < write_length;
        o.frame[47] = writing ? 1.f : 0.f;
        if (writing) {
            const auto cue = carrier(written_pattern, written_regime);
            for (int j = 0; j < 13; ++j) {
                const float s = cue[j];
                o.frame[18 + j] = 2.25f * s;
                o.frame[31 + j] = 2.25f * s;
            }
        }
        if (tick == query_tick && current_event >= 0) o.label = current_event;
        for (int j = 44; j < 47; ++j) o.frame[j] = .27f * sensor_random.gaussian();
        const bool strict = fault != Fault::nominal;
        // Every 240 ticks, hold four nonzero physical sensor values for 120
        // ticks. Fault handling is downstream of the corruption draw.
        const unsigned phase = tick % 240;
        const int first = (tick / 240 % 3) * 2;
        for (int j = 0; j < 47; ++j) {
            const bool visual = j >= 31 && j < 44;
            float clean = o.frame[j] + .038f * sensor_random.gaussian();
            if (visual && fault == Fault::glare) clean = 2.8f + .18f * sensor_random.gaussian();
            if (visual && fault == Fault::mud) clean = .72f + .58f * sensor_random.gaussian();
            const float corruption = sensor_random.unit();
            const bool drop = corruption < (strict ? .35f : .10f);
            const bool impulse = strict && corruption >= .35f && corruption < .40f;
            ++observed_slots;
            const bool frozen_channel = strict && ((j < 12 && (j % 6 == first || j % 6 == first + 1))
                || (visual && fault == Fault::freeze));
            if (phase == 0 || !frozen_channel || phase >= 120) held[j] = clean;
            if (frozen_channel && phase < 120) {
                o.frame[j] = held[j];
                ++frozen;
            } else {
                dropped += drop;
                impulses += impulse;
                o.frame[j] = drop ? 0.f : clean + (impulse ? (sensor_random.next() & 1u ? 7.f : -7.f) : 0.f);
            }
        }
        ++tick;
        return o;
    }
};

}  // namespace edge_scale
