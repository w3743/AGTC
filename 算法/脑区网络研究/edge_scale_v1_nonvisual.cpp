// Supplemental scorer for queries whose complete write and retention window
// occurs within one visual fault. Reuse the frozen, gated runtime.
#define main edge_scale_v1_benchmark_entry
#include "edge_scale_v1_bench.cpp"
#undef main

void inspect(const fs::path& weights, unsigned seed, Fault fault, std::ostream& out) {
    auto model = load(weights);
    World calibration(8521971u + seed * 4019u);
    for (int t = 0; t < 4100; ++t) {
        const auto o = calibration.next(0);
        model.step_and_learn(o.frame, {o.target, o.label});
    }
    World world(1723283u + seed * 4289u, fault);
    uint64_t queries = 0, correct = 0;
    std::array<uint64_t, classes> label_counts{};
    for (unsigned t = 0; t < 16384; ++t) {
        const auto o = world.next(0);
        const auto y = model.step(o.frame);
        if (o.label < 0) continue;
        if (fault == Fault::freeze) {
            const unsigned freeze_start = t / 240 * 240;
            if (t % 240 >= 120 || world.last_write <= freeze_start) continue;
        }
        ++queries;
        ++label_counts[o.label];
        correct += std::max_element(y.begin(), y.begin() + classes) - y.begin() == o.label;
    }
    if (!queries) throw std::runtime_error("empty in-fault query cohort");
    const auto largest = *std::max_element(label_counts.begin(), label_counts.end());
    out << "{\"seed\":" << seed << ",\"model\":" << model.kind << ",\"fault\":" << static_cast<int>(fault)
        << ",\"queries\":" << queries << ",\"correct\":" << correct
        << ",\"recall\":" << static_cast<double>(correct) / queries
        << ",\"majority_fraction\":" << static_cast<double>(largest) / queries << '}';
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("checkpoint directory needed");
    const fs::path dir(argv[1]);
    std::cout << std::setprecision(10) << '[';
    bool first = true;
    for (unsigned seed = 0; seed < 3; ++seed) {
        for (unsigned model = 0; model < 5; ++model) {
            const auto weights = dir / ("stage0_s" + std::to_string(seed) + "_m" + std::to_string(model) + ".bin");
            for (const auto fault : {Fault::glare, Fault::mud, Fault::freeze}) {
                if (!first) std::cout << ',';
                first = false;
                inspect(weights, seed, fault, std::cout);
            }
        }
    }
    std::cout << "]\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
