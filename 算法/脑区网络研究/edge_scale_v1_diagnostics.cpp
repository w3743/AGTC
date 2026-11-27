// Recover per-class coverage at the original freeze boundaries.
#define main edge_scale_v1_benchmark_entry
#include "edge_scale_v1_bench.cpp"
#undef main

int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4) throw std::runtime_error("checkpoint, stream seed and optional coverage policy needed");
    const unsigned seed = std::stoul(argv[2]);
    const bool wait_for_coverage = argc == 4 && std::string_view(argv[3]) == "coverage";
    auto model = load(argv[1]);
    World world(7654419u + seed * 92393u);
    Random schedule{(5932441u + seed * 49297u) | 1u};
    std::array<int, groups> order{0, 1, 2, 3, 4};
    for (int k = groups - 1; k > 0; --k) std::swap(order[k], order[schedule.next() % (k + 1)]);
    std::cout << std::setprecision(10) << "{\"seed\":" << seed << ",\"model\":" << model.kind
              << ",\"coverage_policy\":" << (wait_for_coverage ? "true" : "false") << ",\"regimes\":[";
    for (int regime = 0; regime < groups; ++regime) {
        const int ticks = 6300 + schedule.next() % 800;
        std::array<unsigned, classes> offered{}, accepted{};
        for (int t = 0; t < ticks; ++t) {
            const auto o = world.next(regime);
            if (wait_for_coverage) {
                const auto& hits = model.slot[model.open_group].learner.hits;
                const bool has_centers = std::ranges::all_of(hits, [](unsigned n) { return n > 0; });
                model.credit_limit = has_centers ? 4100 : std::numeric_limits<unsigned>::max();
            }
            model.step_and_learn(o.frame, {o.target, o.label});
            if (o.label >= 0) ++offered[o.label];
        }
        accepted = model.slot[model.chosen].learner.hits;
        const auto emit = [](const auto& a) {
            std::cout << '[';
            for (int i = 0; i < classes; ++i) std::cout << (i ? "," : "") << a[i];
            std::cout << ']';
        };
        if (regime) std::cout << ',';
        std::cout << "{\"regime\":" << regime << ",\"ticks\":" << ticks << ",\"group\":" << model.chosen
                  << ",\"offered\":";
        emit(offered);
        std::cout << ",\"accepted\":";
        emit(accepted);
        std::cout << '}';
    }
    std::cout << "],\"tour\":[";
    for (int visit = 0; visit < groups; ++visit) {
        const int regime = order[visit], ticks = 6175 + schedule.next() % 900;
        Metric early;
        for (int t = 0; t < ticks; ++t) {
            const auto o = world.next(regime);
            const auto y = model.step(o.frame);
            if (t < ticks / 5) early.add(y, o);
        }
        if (visit) std::cout << ',';
        std::cout << "{\"regime\":" << regime << ",\"early\":";
        early.print(std::cout);
        std::cout << '}';
    }
    std::cout << "],\"columns\":" << model.columns() << ",\"frozen_groups\":"
              << std::ranges::count_if(model.slot, [](const Slot& s) { return s.frozen; }) << "}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
