// Additional latency measurement with the R4 group selected on every timed tick.
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

#include "diff_routing_v2_runtime.hpp"

using namespace diff_routing_v2;

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("expected weights, raw samples and seed");
    using Clock = std::chrono::steady_clock;
    using Runtime = CandidateImpl<diff_routing_v4::kind>;
    constexpr int warm = 4096, samples = 16384, repeats = 3;
    const unsigned seed = std::stoul(argv[3]);
    const std::array<Context, 4> prototypes{{
        {.15f, -1.68f, 0.f, 0.f}, {1.68f, 0.f, 0.f, 0.f},
        {0.f, 1.68f, 0.f, 0.f}, {-1.68f, 0.f, 0.f, 0.f},
    }};
    std::ofstream out(argv[2], std::ios::binary);
    std::cout << '[';
    for (unsigned size = 2; size <= groups; ++size) {
        for (bool online : {false, true}) {
            std::vector<uint32_t> times;
            times.reserve(repeats * samples);
            float sink = 0.f;
            for (unsigned repeat = 0; repeat < repeats; ++repeat) {
                std::ifstream in(argv[1], std::ios::binary);
                Runtime model(in);
                model.growth_enabled = false;
                model.credit_limit = std::numeric_limits<unsigned>::max();
                for (unsigned g = 1; g < size; ++g) {
                    model.reserve();
                    model.activate(g, prototypes[g - 1]);
                }
                World world(11333749u + seed * 24989u + repeat * 4759u);
                for (int t = 0; t < warm; ++t) {
                    const auto o = world.next(0);
                    model.step_and_learn(o.frame, {o.target, o.label});
                }
                for (int t = 0; t < warm; ++t) {
                    const auto o = world.next(4);
                    model.step_and_learn(o.frame, {o.target, o.label});
                }
                const auto credit = model.slot[1].learner.samples;
                for (int t = 0; t < samples; ++t) {
                    const auto o = world.next(4);
                    const Feedback feedback{o.target, o.label};
                    const auto start = Clock::now();
                    const auto y = online ? model.step_and_learn(o.frame, feedback) : model.step(o.frame);
                    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
                    if (model.chosen != 1) throw std::runtime_error("timed call outside recruited group");
                    times.push_back(static_cast<uint32_t>(elapsed));
                    sink += y[classes];
                }
                if (model.slot[1].learner.samples != credit + (online ? samples : 0))
                    throw std::runtime_error("invalid online credit count");
            }
            out.write(reinterpret_cast<const char*>(times.data()), times.size() * sizeof(times[0]));
            std::sort(times.begin(), times.end());
            if (size != 2 || online) std::cout << ',';
            std::cout << "{\"capacity\":" << 12 + 4 * size << ",\"operation\":\""
                      << (online ? "step_and_learn" : "step") << "\",\"samples\":" << times.size()
                      << ",\"p50_ns\":" << times[(50 * times.size() + 99) / 100 - 1]
                      << ",\"p99_ns\":" << times[(99 * times.size() + 99) / 100 - 1]
                      << ",\"max_ns\":" << times.back() << ",\"sink\":" << sink << '}';
        }
    }
    std::cout << "]\n";
    if (!out) throw std::runtime_error("timing write failed");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
