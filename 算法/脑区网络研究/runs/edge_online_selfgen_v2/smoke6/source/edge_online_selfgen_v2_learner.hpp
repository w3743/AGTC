#pragma once

// Included by the runtime after its fixed-size tensor and feedback definitions.
using Event = Vec<event_width>;
using Signature = Vec<8>;

struct EventEligibility {
    std::array<Event, 2> trace{};
    std::array<Vec<3>, 2> shape{};
    std::array<bool, 2> valid{};
    int recent = -1, candidate = -1;
    Event previous{};

    void observe(const Frame& x) noexcept {
        int start = 0;
        auto contrast = [&](int offset) {
            return std::abs(x[offset + 12] - x[offset + 13]);
        };
        if (contrast(14) > contrast(0)) start = 14;
        if (contrast(start) < 2.15f) {
            candidate = -1;
            return;
        }
        const int address = x[start + 12] > x[start + 13] ? 0 : 1;
        Event event;
        float power = 0;
        for (int i = 0; i < event_width; ++i) {
            event[i] = x[start + i];
            power += event[i] * event[i];
        }
        if (power < 3.f) {
            candidate = -1;
            return;
        }
        const float scale = 1.f / std::sqrt(power);
        Vec<3> envelope{};
        for (int i = 0; i < event_width; ++i) {
            event[i] *= scale;
            envelope[i / 4] += event[i] * event[i];
        }
        const int packet = start + address;
        if (candidate == packet && dot(previous.data(), event.data(), event_width) > .75f) {
            trace[address] = event;
            shape[address] = envelope;
            valid[address] = true;
            recent = address;
        }
        previous = event;
        candidate = packet;
    }
};

struct AdaptiveReadout {
    std::array<std::array<Event, classes>, 2> prototypes{};
    std::array<std::array<unsigned, classes>, 2> hits{};
    std::array<State, 3> weights{};
    Vec<3> bias{};
    State second_moment{};
    unsigned physical_ticks = 0;

    void predict(Result& y, const State& feature, int query, const EventEligibility& event, int dim) const noexcept {
        for (int i = 0; i < 3; ++i) {
            y[classes + i] += bias[i] + dot(weights[i].data(), feature.data(), dim);
        }
        if (!event.valid[query]) return;
        Vec<classes> score;
        float best = -1.f;
        for (int i = 0; i < classes; ++i) {
            score[i] = hits[query][i] == 0 ? -1.f
                : dot(prototypes[query][i].data(), event.trace[query].data(), event_width);
            best = std::max(best, score[i]);
        }
        if (best < .80f) return;
        for (int i = 0; i < classes; ++i) y[i] = score[i] + .015f * std::clamp(y[i], -3.f, 3.f);
    }

    void update(const Feedback& feedback, const Result& prediction, const State& feature,
                int query, const EventEligibility& event, int dim, float rate,
                unsigned physics_budget, unsigned class_budget) noexcept {
        if (feedback.memory >= 0 && event.valid[query]) {
            const int c = feedback.memory;
            auto& n = hits[query][c];
            if (n < class_budget) {
                auto& center = prototypes[query][c];
                const float gain = n == 0 ? 1.f : .65f;
                float square = 0.f;
                for (int j = 0; j < event_width; ++j) {
                    center[j] += gain * (event.trace[query][j] - center[j]);
                    square += center[j] * center[j];
                }
                const float scale = 1.f / std::sqrt(std::max(square, .0001f));
                for (float& v : center) v *= scale;
                ++n;
            }
        }
        if (!feedback.physical || physical_ticks >= physics_budget) return;
        ++physical_ticks;
        State gain;
        float energy = 1.f;
        for (int j = 0; j < dim; ++j) {
            const float f = feature[j];
            second_moment[j] += .0078125f * (f * f - second_moment[j]);
            gain[j] = f / (.12f + second_moment[j]);
            energy += gain[j] * f;
        }
        const Vec<3> error{
            std::clamp(feedback.offset - prediction[classes], -1.f, 1.f),
            std::clamp(feedback.slip - prediction[classes + 1], -1.f, 1.f),
            feedback.risk - sigmoid(prediction[classes + 2]),
        };
        const float step = rate / std::sqrt(1.f + static_cast<float>(std::min(physical_ticks, 48000u)) / 672.f);
        for (int i = 0; i < 3; ++i) {
            const float delta = (i == 2 ? 6.f : 1.f) * step * error[i] / energy;
            bias[i] += delta;
            for (int j = 0; j < dim; ++j) weights[i][j] += delta * gain[j];
        }
    }
};
