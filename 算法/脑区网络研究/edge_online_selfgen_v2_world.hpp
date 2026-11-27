#pragma once

#include "edge_online_selfgen_v2_runtime.hpp"

namespace edge_online {

constexpr int episode_ticks = 576;
constexpr float offset_unit = 32.f, slip_unit = .6f;

class Random {
    std::uint64_t s;

public:
    explicit Random(std::uint64_t seed) : s(seed) {}
    std::uint32_t get() noexcept {
        s += 0x9e3779b97f4a7c15ULL;
        auto z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<std::uint32_t>((z ^ (z >> 31)) >> 32);
    }
    int integer(int n) noexcept { return static_cast<int>(get() % static_cast<unsigned>(n)); }
    float unit() noexcept { return static_cast<float>(get() >> 8) * (1.f / 16777216.f); }
    float noise() noexcept { return (unit() + unit() + unit() + unit() - 2.f) * 1.7320508f; }
    bool chance(float p) noexcept { return unit() < p; }
};

enum class Failure { clear, glare, mud, frozen };
enum class Terrain { nominal, slope, severe };

struct Scenario {
    Failure failure = Failure::clear;
    Terrain terrain = Terrain::nominal;
    int rule = 0;
    int vehicle = 0;
    bool low_charge = false;
    bool thermal = false;
    int delay = 512;
    bool all_nonvisual = false;
};

struct Sample {
    Frame x{};
    Feedback label{};
    int query = 0;
    bool camera_failure = false;
    bool injected_nonvisual = false;
    int recall_delay = 0;
};

class World {
    Random rng_;
    std::array<int, 4> code_sign_{};
    std::array<int, 4> code_bit_{0, 1, 2, 3};
    Scenario env_{};
    int t_ = 0, time_ = 0, freeze_begin_ = 0, freeze_end_ = 0;
    std::array<int, 2> when_{}, target_{}, sensor_{};
    Vec<14> previous_camera_{}, frozen_camera_{}, mud_pattern_{};
    Vec<4> lidar_{};
    std::array<int, 2> occlusion_{};
    std::array<int, 2> next_patch_{};
    float lateral_ = 0, velocity_ = 0, slip_ = 0, heating_ = 0, road_noise_ = 0;
    float charge_ = .8f, grade_ = 0, load_ = 0, vehicle_bias_ = 0, spring_ = 1, glare_ = 0;

    Vec<14> packet(int stream, int target) const noexcept {
        Vec<14> code{};
        const int wire = target ^ (env_.rule == 0 ? 0 : env_.rule == 1 ? 6 : 11);
        for (int j = 0; j < 4; ++j) {
            const float bit = (wire & (1 << code_bit_[j])) ? 1.f : -1.f;
            const float signal = bit * static_cast<float>(code_sign_[j]);
            if (env_.rule == 0) code[j] = signal;
            else {
                code[j] = .4f * signal;
                code[4 * env_.rule + j] = .916515139f * signal;
            }
        }
        code[12 + stream] = .9f;
        code[13 - stream] = -.9f;
        return code;
    }

public:
    World(std::uint64_t random_seed, int code_seed) : rng_(random_seed) {
        Random code(static_cast<std::uint64_t>(code_seed) + 3381);
        for (int j = 3; j > 0; --j) std::swap(code_bit_[j], code_bit_[code.integer(j + 1)]);
        for (int& sign : code_sign_) sign = code.chance(.5f) ? -1 : 1;
        lateral_ = 19.f * rng_.noise();
        lateral_ = std::clamp(lateral_, -29.f, 29.f);
    }

    Scenario training(int delay, int index) noexcept {
        Scenario s;
        s.vehicle = rng_.integer(6);
        s.failure = static_cast<Failure>(rng_.integer(4));
        s.delay = delay;
        s.thermal = rng_.chance(.50f);
        s.low_charge = rng_.chance(.58f);
        // An ordinary load is part of Stage 0; heavy track drag is held out.
        s.terrain = index % 6 == 0 ? Terrain::slope : Terrain::nominal;
        if (s.terrain == Terrain::slope && s.failure != Failure::clear) s.low_charge = false;
        return s;
    }

    void begin(Scenario s) noexcept {
        env_ = s;
        t_ = 0;
        when_[0] = 24 + rng_.integer(12);
        when_[1] = 48 + rng_.integer(12);
        freeze_begin_ = 7 + rng_.integer(7);
        freeze_end_ = freeze_begin_ + 60 + rng_.integer(121);
        for (int i = 0; i < 2; ++i) {
            target_[i] = rng_.integer(classes);
            sensor_[i] = s.all_nonvisual || s.failure != Failure::clear || rng_.chance(.5f);
            occlusion_[i] = 0;
            next_patch_[i] = time_ + rng_.integer(19) + 1;
        }
        for (auto& p : mud_pattern_) p = .38f * rng_.noise() + .15f;
        glare_ = 1.04f + .16f * rng_.unit();
        charge_ = s.low_charge ? .17f + .13f * rng_.unit() : .50f + .40f * rng_.unit();
        const float lo = s.terrain == Terrain::nominal ? .05f : s.terrain == Terrain::slope ? .20f : .39f;
        const float span = s.terrain == Terrain::nominal ? .09f : s.terrain == Terrain::slope ? .11f : .04f;
        load_ = lo + span * rng_.unit();
        if (s.terrain == Terrain::severe) load_ = .45f;
        vehicle_bias_ = .018f * static_cast<float>(s.vehicle % 5 - 2);
        spring_ = 1.f;
        if (s.vehicle >= 6) {
            vehicle_bias_ = .036f + .013f * static_cast<float>(s.vehicle - 6);
            spring_ = .91f + .065f * static_cast<float>(s.vehicle - 6);
        }
    }

    Sample tick() noexcept {
        Sample o;
        auto& x = o.x;
        const bool fault = t_ >= freeze_begin_ && t_ < freeze_end_ && env_.failure != Failure::clear;
        for (int i = 0; i < 14; ++i) {
            x[i] = .055f * rng_.noise();
            x[14 + i] = .065f * rng_.noise();
        }
        for (int stream = 0; stream < 2; ++stream) {
            if (t_ >= when_[stream] && t_ < when_[stream] + 5) {
                const auto code = packet(stream, target_[stream]);
                const int start = sensor_[stream] ? 14 : 0;
                for (int i = 0; i < 14; ++i) x[start + i] += 1.45f * code[i];
                o.injected_nonvisual = fault && sensor_[stream];
            }
            if (t_ == when_[stream] + env_.delay) {
                o.label.memory = target_[stream];
                o.query = stream;
                o.recall_delay = env_.delay;
            }
        }
        if (t_ == freeze_begin_) frozen_camera_ = previous_camera_;
        for (int i = 0; i < 14; ++i) {
            if (fault && env_.failure == Failure::glare) {
                x[i] = std::clamp(glare_ + .08f * rng_.noise() + .023f * static_cast<float>(i), .8f, 1.25f);
            } else if (fault && env_.failure == Failure::mud) {
                x[i] = mud_pattern_[i] + .35f * rng_.noise() + .12f * x[i];
            } else if (fault && env_.failure == Failure::frozen) {
                x[i] = frozen_camera_[i];
            }
            previous_camera_[i] = x[i];
        }
        o.camera_failure = fault;
        if (o.label.memory < 0) o.query = time_ % 2;

        const float slope = env_.terrain == Terrain::slope ? .51f : 0.f;
        grade_ += .024f * (slope - grade_);
        road_noise_ = .97f * road_noise_ + .03f * rng_.noise();
        velocity_ = .977f * velocity_ - (.0052f * spring_) * lateral_ + .26f * rng_.noise();
        lateral_ = std::clamp(lateral_ + velocity_, -38.f, 38.f);
        slip_ += .05f * (std::clamp(load_ + .115f * road_noise_ + .05f * rng_.noise(), .015f, .6f) - slip_);
        const float heat_target = env_.thermal ? .88f : .28f + .36f * load_;
        heating_ += .055f * (heat_target - heating_);

        if (time_ % 4 == 0) {
            for (int i = 0; i < 2; ++i) {
                if (time_ >= next_patch_[i]) {
                    occlusion_[i] = time_ + 10 + rng_.integer(15);
                    next_patch_[i] = occlusion_[i] + 11 + rng_.integer(25);
                }
                const bool occluded = time_ < occlusion_[i];
                const float sign = i == 0 ? 1.f : -1.f;
                lidar_[i] = occluded ? (.58f + .49f * rng_.noise()) * sign
                                    : lateral_ / offset_unit + .105f * rng_.noise() + vehicle_bias_;
                lidar_[i + 2] = occluded ? .28f + .22f * rng_.noise() : .83f + .13f * rng_.noise();
            }
        }
        for (int i = 0; i < 4; ++i) x[28 + i] = lidar_[i];
        x[32] = velocity_ * .32f + .095f * rng_.noise();
        x[33] = .61f * slip_ + .07f * grade_ + .071f * rng_.noise();
        x[34] = .46f * slip_ + .08f * vehicle_bias_ + .063f * rng_.noise();
        x[35] = heating_ + .035f * rng_.noise();
        x[36] = 1.28f * slip_ + .045f * road_noise_ + .077f * rng_.noise();
        x[37] = .72f * slip_ + .14f * grade_ + .10f * rng_.noise();
        x[38] = grade_ + .085f * rng_.noise();
        x[39] = charge_ + .029f * rng_.noise();
        o.label.offset = lateral_ / offset_unit;
        o.label.slip = slip_ / slip_unit;
        o.label.risk = charge_ < .35f && (heating_ > .61f || slip_ > .325f) ? 1.f : 0.f;
        o.label.physical = true;
        ++t_;
        ++time_;
        return o;
    }
};

inline Scenario cohort(int case_id, int episode, int delay = 512) noexcept {
    Scenario s;
    s.vehicle = case_id == 0 ? episode % 6 : 6 + episode % 4;
    s.low_charge = episode % 3 != 0;
    s.thermal = episode % 4 < 2;
    s.delay = delay;
    if (case_id >= 2 && case_id <= 4) {
        s.failure = static_cast<Failure>(case_id - 1);
        s.all_nonvisual = true;
    }
    if (case_id >= 5) {
        s.terrain = Terrain::severe;
        s.low_charge = case_id != 7 || episode % 2 == 0;
        s.failure = case_id == 5 ? Failure::clear : case_id == 6 ? Failure::glare : Failure::frozen;
        s.all_nonvisual = case_id != 5;
    }
    if (case_id == 11) {
        s.terrain = Terrain::slope;
        s.low_charge = true;
        s.failure = Failure::glare;
    }
    return s;
}

inline Scenario deployment(int segment, int episode) noexcept {
    auto s = cohort(1, episode);
    if (segment == 1) {
        s.failure = static_cast<Failure>(1 + episode % 3);
        s.all_nonvisual = true;
    }
    if (segment == 2 || segment == 5) {
        s.terrain = Terrain::slope;
        s.rule = 1;
        s.failure = Failure::mud;
        s.all_nonvisual = true;
    }
    if (segment == 3) {
        s.terrain = Terrain::severe;
        s.rule = 2;
        s.failure = episode % 2 == 0 ? Failure::glare : Failure::frozen;
        s.all_nonvisual = true;
    }
    return s;
}

} // namespace edge_online
