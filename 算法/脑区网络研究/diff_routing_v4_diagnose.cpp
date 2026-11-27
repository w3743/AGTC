// Read-only lifetime replay with probes of the active fast-column affines.
#include <fstream>
#include <iomanip>
#include <iostream>

#include "diff_routing_v2_runtime.hpp"

using namespace diff_routing_v2;

struct AffineProbe {
    uint64_t gates = 0, low = 0, high = 0, drives = 0, flat = 0;
    double gate_slope = 0., drive_slope = 0.;

    void add(float logit, const Feature& drive, double coefficient) {
        const double gate = sigmoid(logit);
        ++gates;
        low += gate <= .05;
        high += gate >= .95;
        gate_slope += gate * (1. - gate);
        for (const float u : drive) {
            const double denominator = 1. + coefficient * std::abs(u);
            const double slope = 1. / (denominator * denominator);
            ++drives;
            flat += slope <= .10;
            drive_slope += slope;
        }
    }

    void print() const {
        std::cout << "{\"gate_samples\":" << gates << ",\"gate_le05\":" << low << ",\"gate_ge95\":" << high
                  << ",\"mean_gate_slope\":" << gate_slope / std::max(uint64_t{1}, gates)
                  << ",\"drive_samples\":" << drives << ",\"drive_slope_le10\":" << flat
                  << ",\"mean_drive_slope\":" << drive_slope / std::max(uint64_t{1}, drives) << '}';
    }
};

template<int Kind>
void diagnose(const char* weights, unsigned stream) {
    constexpr bool centered_runtime = Kind == diff_routing_v4::kind;
    constexpr double drive_coefficient = centered_runtime ? .5 : 2.;
    std::ifstream in(weights, std::ios::binary);
    CandidateImpl<Kind> model(in);
    if (model.kind != Kind) throw std::runtime_error("checkpoint version mismatch");
    World world(7654419u + stream * 92393u);
    Random schedule{(5932441u + stream * 49297u) | 1u};
    std::array<int, groups> order{0, 1, 2, 3, 4}, assigned{};
    for (int k = groups - 1; k > 0; --k) std::swap(order[k], order[schedule.next() % (k + 1)]);
    for (int regime = 0; regime < groups; ++regime) {
        const int n = 6300 + schedule.next() % 800;
        for (int t = 0; t < n; ++t) {
            const auto o = world.next(regime);
            model.step_and_learn(o.frame, {o.target, o.label});
        }
        assigned[regime] = model.chosen;
    }
    std::cout << "{\"stream\":" << stream << ",\"windows\":[";
    bool comma = false;
    for (const int regime : order) {
        const int n = 6175 + schedule.next() % 900;
        AffineProbe actual, counterfactual, wrong;
        unsigned correct = 0, incorrect = 0;
        for (int t = 0; t < n; ++t) {
            const auto o = world.next(regime);
            auto predictor = model.predictor;
            model.step(o.frame);
            if ((regime != 0 && regime != 4) || t >= n / 5) continue;
            const auto x = predictor.apply(o.frame);
            auto local = x;
            const auto& slot = model.slot[model.chosen];
            if (model.chosen) {
                for (int i = 0; i < 18; ++i) {
                    const int axis = i < 12 ? i / 6 : 2 + (i - 12) / 3;
                    local[i] -= slot.prototype[axis] - model.slot[0].prototype[axis];
                }
            }
            const bool right = model.chosen == static_cast<unsigned>(assigned[regime]);
            correct += right;
            incorrect += !right;
            for (int lane = 0; lane < 2; ++lane) {
                const int id = model.last_route.ids[lane];
                if (id < 0) continue;
                const auto& gate = slot.modulation[id].gate;
                const auto& drive = slot.columns[id].drive;
                const auto& input = centered_runtime ? local : x;
                (right ? actual : wrong).add(gate(input)[0], drive(input), drive_coefficient);
                if (right) {
                    const auto& other = centered_runtime ? x : local;
                    counterfactual.add(gate(other)[0], drive(other), drive_coefficient);
                }
            }
        }
        if (regime != 0 && regime != 4) continue;
        const auto& prototype = model.slot[assigned[regime]].prototype;
        std::cout << (comma ? "," : "") << "{\"regime\":" << regime << ",\"group\":" << assigned[regime]
                  << ",\"correct_ticks\":" << correct << ",\"wrong_ticks\":" << incorrect << ",\"prototype_shift\":[";
        for (int j = 0; j < 4; ++j)
            std::cout << (j ? "," : "") << prototype[j] - model.slot[0].prototype[j];
        const auto& correction = model.slot[assigned[regime]].learner.correction;
        double squared_weights = 0.;
        for (const auto& axis : correction)
            for (int j = 0; j < width; ++j) squared_weights += static_cast<double>(axis[j]) * axis[j];
        std::cout << "],\"rls_weight_rms\":" << std::sqrt(squared_weights / (2 * width))
                  << ",\"rls_intercept\":[" << correction[0][width] << ',' << correction[1][width]
                  << "],\"actual\":";
        actual.print();
        std::cout << (centered_runtime ? ",\"uncentered_counterfactual\":" : ",\"centered_counterfactual\":");
        counterfactual.print();
        std::cout << ",\"wrong_group_actual\":";
        wrong.print();
        std::cout << '}';
        comma = true;
    }
    std::cout << "]}\n";
}

int main(int argc, char** argv) {
    if (argc != 4) throw std::runtime_error("expected weights, stream and model kind");
    std::cout << std::setprecision(10);
    const unsigned stream = std::stoul(argv[2]);
    const int kind = std::stoi(argv[3]);
    if (kind == bounded_kind) diagnose<bounded_kind>(argv[1], stream);
    else if (kind == diff_routing_v4::kind) diagnose<diff_routing_v4::kind>(argv[1], stream);
    else throw std::runtime_error("invalid diagnostic model");
}
