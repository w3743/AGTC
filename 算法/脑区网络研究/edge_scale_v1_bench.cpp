#include "edge_scale_v1_runtime.hpp"
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace edge_scale;
namespace fs = std::filesystem;

struct Metric {
    uint64_t count = 0, queries = 0, correct = 0;
    double squared = 0.;
    unsigned resets = 0;
    void add(const Output& y, const Observation& o) {
        ++count;
        for (int j = 0; j < 2; ++j) {
            const double error = static_cast<double>(y[classes + j]) - o.target[j];
            if (!std::isfinite(error)) throw std::runtime_error("nonfinite tracking");
            squared += error * error;
        }
        if (o.label >= 0) {
            ++queries;
            correct += std::max_element(y.begin(), y.begin() + classes) - y.begin() == o.label;
        }
    }
    void print(std::ostream& out) const {
        out << "{\"ticks\":" << count << ",\"queries\":" << queries << ",\"correct\":" << correct
            << ",\"recall\":" << (queries ? static_cast<double>(correct) / queries : 0.)
            << ",\"rmse\":" << std::sqrt(squared / (2 * count)) << '}';
    }
};

template <typename T> void write(std::ostream& out, const T& x) {
    out.write(reinterpret_cast<const char*>(&x), sizeof(x));
}
template <typename T> void read(std::istream& in, T& x) {
    in.read(reinterpret_cast<char*>(&x), sizeof(x));
}

Runtime load(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    return Runtime(in);
}

std::string frozen_bytes(const Slot& slot) {
    std::string bytes;
    auto feed = [&](const auto& object) {
        bytes.append(reinterpret_cast<const char*>(&object), sizeof(object));
    };
    feed(slot.prototype);
    const auto& r = slot.learner;
    feed(r.center); feed(r.hits); feed(r.correction); feed(r.covariance); feed(r.samples);
    for (size_t j = 0; j < slot.size; ++j) {
        const auto& c = slot.columns[j];
        feed(c.drive.weight); feed(c.drive.bias); feed(c.route); feed(c.route_bias);
        feed(c.tau); feed(c.write); feed(c.edges);
    }
    return bytes;
}

uint64_t hash_bytes(const std::string& bytes) {
    uint64_t value = 14695981039346656037ull;
    for (const unsigned char byte : bytes) {
        value ^= byte;
        value *= 1099511628211ull;
    }
    return value;
}

void worldcheck() {
    float overlap_error = 0.f, norm_error = 0.f;
    for (int pattern = 0; pattern < classes; ++pattern) {
        for (int r = 0; r < groups; ++r) {
            const auto a = World::carrier(pattern, r);
            norm_error = std::max(norm_error, std::abs(dot(a, a) - 1.f));
            for (int s = r + 1; s < groups; ++s) {
                const auto b = World::carrier(pattern, s);
                overlap_error = std::max(overlap_error, std::abs(dot(a, b) - World::rho));
            }
        }
    }
    World clean(3479u), freeze(3479u, Fault::freeze);
    Frame previous{};
    unsigned held_count = 0, nonzero = 0, mismatches = 0;
    for (unsigned t = 0; t < 1280; ++t) {
        const auto normal = clean.next(0), o = freeze.next(0);
        mismatches += normal.target != o.target || normal.label != o.label;
        if (t % 240 == 0) previous = o.frame;
        if (t % 240 < 120) {
            for (int i = 0; i < 47; ++i) {
                const unsigned first = t / 240 % 3 * 2;
                if (!(i >= 31 && i < 44) && !(i < 12 && (i % 6 == first || i % 6 == first + 1))) continue;
                mismatches += o.frame[i] != previous[i];
                ++held_count;
                nonzero += o.frame[i] != 0.f;
            }
        }
    }
    std::cout << "{\"overlap_error\":" << overlap_error << ",\"norm_error\":" << norm_error
              << ",\"held_sensor_ticks\":" << held_count << ",\"held_nonzero\":" << nonzero
              << ",\"mismatches\":" << mismatches << "}\n";
}

void make_dataset(const fs::path& file, unsigned seed, unsigned episodes) {
    std::ofstream out(file, std::ios::binary);
    uint64_t slots = 0, dropped = 0, impulses = 0, frozen = 0;
    for (unsigned e = 0; e < episodes; ++e) {
        World world(19198001u + seed * 4000037u + e * 7919u);
        PredictiveCoding predictor;
        for (int i = 0; i < sequence; ++i) {
            const auto o = world.next(0);
            write(out, o.frame); write(out, predictor.apply(o.frame)); write(out, o.target);
            const float label = static_cast<float>(o.label);
            write(out, label);
        }
        slots += world.observed_slots; dropped += world.dropped;
        impulses += world.impulses; frozen += world.frozen;
    }
    if (!out) throw std::runtime_error("dataset write failed");
    std::cout << "{\"episodes\":" << episodes << ",\"sensor_slots\":" << slots << ",\"dropout_draws\":"
              << dropped << ",\"impulse_draws\":" << impulses << ",\"frozen_ticks\":" << frozen << "}\n";
}

void rewire(Runtime& model, unsigned draw) {
    Random rng{(974563u + draw * 19837u) | 1u};
    for (size_t c = 0; c < model.slot[0].size; ++c) {
        auto& edges = model.slot[0].columns[c].edges;
        for (int k = 0; k < 256; ++k) {
            auto& a = edges[rng.next() % edges.size()];
            auto& b = edges[rng.next() % edges.size()];
            if (a.source == b.source || a.target == b.target) continue;
            const auto occupied = [&](uint32_t source, uint32_t target) {
                return std::ranges::any_of(edges, [&](const Edge& e) { return e.source == source && e.target == target; });
            };
            if (!occupied(b.source, a.target) && !occupied(a.source, b.target)) std::swap(a.source, b.source);
        }
    }
}

void stage0(const fs::path& weights, unsigned seed, int impairment, int lesion, unsigned draw) {
    auto model = load(weights);
    World calibration(8521971u + seed * 4019u);
    for (int t = 0; t < 4100; ++t) {
        const auto o = calibration.next(0);
        model.step_and_learn(o.frame, {o.target, o.label});
    }
    model.lesion = static_cast<Lesion>(lesion);
    if (model.lesion == Lesion::rewire) rewire(model, draw);
    World world(1723283u + seed * 4289u, static_cast<Fault>(impairment));
    Metric metric, frozen_metric, all_visual_suppressed, raw;
    for (int t = 0; t < 16384; ++t) {
        const auto o = world.next(0);
        const auto y = model.step(o.frame);
        metric.add(y, o);
        if (t % 240 < 120) frozen_metric.add(y, o);
        if (static_cast<Fault>(impairment) != Fault::nominal
            && !(static_cast<Fault>(impairment) == Fault::freeze && t % 240 >= 120))
            all_visual_suppressed.add(y, o);
        const auto means = Runtime::observed_context(o.frame);
        Output naive{};
        naive[classes] = means[0];
        naive[classes + 1] = means[1];
        raw.add(naive, o);
    }
    std::cout << "{\"seed\":" << seed << ",\"model\":" << model.kind << ",\"fault\":" << impairment
              << ",\"lesion\":" << lesion << ",\"draw\":" << draw << ",\"full\":";
    metric.print(std::cout);
    std::cout << ",\"phase120\":";
    frozen_metric.print(std::cout);
    if (all_visual_suppressed.count) {
        std::cout << ",\"in_visual_fault\":";
        all_visual_suppressed.print(std::cout);
    }
    std::cout << ",\"naive\":";
    raw.print(std::cout);
    std::cout << ",\"sensor_slots\":" << world.observed_slots << ",\"dropout_draws\":" << world.dropped
              << ",\"impulse_draws\":" << world.impulses << ",\"frozen_slots\":" << world.frozen << "}\n";
}

void lifetime(const fs::path& weights, unsigned seed) {
    auto model = load(weights);
    World world(7654419u + seed * 92393u);
    Random schedule{(5932441u + seed * 49297u) | 1u};
    std::array<int, groups> order{0, 1, 2, 3, 4}, group_for_regime{};
    std::array<unsigned, groups> frozen_at{}, formation_at{};
    std::array<std::string, groups> frozen{};
    for (int k = groups - 1; k > 0; --k) std::swap(order[k], order[schedule.next() % (k + 1)]);
    std::cout << "{\"seed\":" << seed << ",\"model\":" << model.kind << ",\"acquisition\":[";
    for (int regime = 0; regime < groups; ++regime) {
        const int n = 6300 + schedule.next() % 800;
        Metric first, last;
        for (int t = 0; t < n; ++t) {
            const auto o = world.next(regime);
            const auto before = model.allocated;
            const auto y = model.step_and_learn(o.frame, {o.target, o.label});
            if (model.allocated > before) formation_at[model.allocated - 1] = world.tick;
            for (unsigned g = 0; g < model.allocated; ++g) {
                if (model.slot[g].frozen && !frozen_at[g]) {
                    frozen_at[g] = world.tick;
                    frozen[g] = frozen_bytes(model.slot[g]);
                }
            }
            if (t < n / 5) first.add(y, o);
            if (t >= n - n / 5) last.add(y, o);
        }
        group_for_regime[regime] = model.chosen;
        if (regime) std::cout << ',';
        std::cout << "{\"regime\":" << regime << ",\"ticks\":" << n << ",\"group\":" << model.chosen
                  << ",\"columns\":" << model.columns() << ",\"early\":";
        first.print(std::cout);
        std::cout << ",\"late\":";
        last.print(std::cout);
        std::cout << '}';
    }
    std::cout << "],\"tour\":[";
    for (int visit = 0; visit < groups; ++visit) {
        const int regime = order[visit], n = 6175 + schedule.next() % 900;
        Metric early, late, full;
        unsigned wrong = 0, first_correct = n;
        for (int t = 0; t < n; ++t) {
            const auto o = world.next(regime);
            const auto y = model.step(o.frame);
            const bool right = model.chosen == static_cast<unsigned>(group_for_regime[regime]);
            if (right && first_correct == static_cast<unsigned>(n)) first_correct = t;
            full.add(y, o);
            if (t < n / 5) { early.add(y, o); wrong += !right; }
            if (t >= n - n / 5) late.add(y, o);
        }
        if (visit) std::cout << ',';
        std::cout << "{\"regime\":" << regime << ",\"visit\":" << visit << ",\"ticks\":" << n
                  << ",\"first_correct_group_tick\":" << first_correct << ",\"early_misroutes\":" << wrong
                  << ",\"early\":";
        early.print(std::cout);
        std::cout << ",\"late\":";
        late.print(std::cout);
        std::cout << ",\"full\":";
        full.print(std::cout);
        std::cout << '}';
    }
    std::cout << "],\"groups\":[";
    for (unsigned g = 0; g < model.allocated; ++g) {
        if (g) std::cout << ',';
        const auto& s = model.slot[g];
        const auto end = frozen_bytes(s);
        std::cout << "{\"id\":" << g << ",\"start\":" << formation_at[g] << ",\"frozen_at\":" << frozen_at[g]
                  << ",\"samples\":" << s.learner.samples << ",\"initial_hash\":\"" << hash_bytes(frozen[g])
                  << "\",\"end_hash\":\"" << hash_bytes(end) << "\",\"frozen_bytes_equal\":"
                  << (frozen[g] == end ? "true" : "false") << ",\"prototype\":[";
        for (int i = 0; i < 4; ++i) std::cout << (i ? "," : "") << s.prototype[i];
        std::cout << "]}";
    }
    std::cout << "],\"columns\":" << model.columns() << ",\"bytes\":" << model.bytes()
              << ",\"switches\":" << model.switches << "}\n";
}

void trace(const fs::path& weights, const fs::path& fixture, const fs::path& result, unsigned capacity) {
    auto model = load(weights);
    model.growth_enabled = false;
    model.credit_limit = std::numeric_limits<unsigned>::max();
    for (unsigned g = 1; model.dynamic() && g < capacity; ++g) {
        model.reserve();
        model.activate(g, {1.68f * (g == 1) - 1.68f * (g == 3), 1.68f * (g == 2) - 1.68f * (g == 4), 0.f, 0.f});
    }
    std::ifstream in(fixture, std::ios::binary);
    std::ofstream out(result, std::ios::binary);
    for (;;) {
        Observation o;
        uint32_t learn;
        read(in, o.frame);
        if (in.eof()) break;
        read(in, o.target); read(in, o.label); read(in, learn);
        if (!in) throw std::runtime_error("bad fixture");
        const auto y = learn ? model.step_and_learn(o.frame, {o.target, o.label}) : model.step(o.frame);
        write(out, y);
        write(out, model.last_feature);
        write(out, model.chosen);
        write(out, model.last_columns);
        const auto& learner = model.slot[model.chosen].learner;
        write(out, learner.samples);
        write(out, learner.hits); write(out, learner.correction);
        write(out, learner.covariance); write(out, learner.center);
    }
    if (!out) throw std::runtime_error("trace write failed");
}

void growth(const fs::path& weights, unsigned seed) {
    std::cout << '[';
    for (unsigned before = 1; before < groups; ++before) {
        auto a = load(weights);
        auto b = load(weights);
        World world(445199u + seed * 20789u + before * 31u);
        for (unsigned i = 1; i < before; ++i) {
            a.reserve(); b.reserve();
            const Context prototype{1.7f + static_cast<float>(i), 2.f, 0.f, 0.f};
            a.activate(i, prototype); b.activate(i, prototype);
        }
        for (int i = 0; i < 400; ++i) {
            const auto o = world.next(0);
            a.step_and_learn(o.frame, {o.target, o.label});
            b.step_and_learn(o.frame, {o.target, o.label});
        }
        const auto bytes = frozen_bytes(b.slot[0]);
        b.reserve();
        // Newly admitted prototype is outside the nominal input distribution.
        b.activate(before, {-1.7f, -1.5f, 0.f, 0.f});
        int differing = 0;
        float jump = 0.f;
        for (int i = 0; i < 160; ++i) {
            const auto o = world.next(0);
            const auto x = a.step(o.frame), y = b.step(o.frame);
            differing += std::memcmp(x.data(), y.data(), sizeof(x)) != 0;
            for (int j = 0; j < outputs; ++j) jump = std::max(jump, std::abs(x[j] - y[j]));
        }
        if (before > 1) std::cout << ',';
        std::cout << "{\"before\":" << a.columns() << ",\"after\":" << b.columns()
                  << ",\"jump\":" << jump << ",\"bit_differences\":" << differing
                  << ",\"frozen_bytes_equal\":" << (bytes == frozen_bytes(b.slot[0]) ? "true" : "false") << '}';
    }
    std::cout << "]\n";
}

void bench(const fs::path& weights, const fs::path& raw, unsigned seed, unsigned repeats) {
    using Clock = std::chrono::steady_clock;
    constexpr int samples = 16384, warm = 4096;
    std::ofstream out(raw, std::ios::binary);
    const int kind = load(weights).kind;
    const int capacities = kind < 2 ? groups : 1;
    volatile float sink = 0.f;
    std::cout << "{\"compiler\":\"" << __VERSION__ << "\",\"seed\":" << seed << ",\"model\":" << kind << ",\"cells\":[";
    for (int size = 1; size <= capacities; ++size) {
        for (int online = 0; online < 2; ++online) {
            std::vector<uint32_t> times;
            times.reserve(repeats * samples);
            size_t bytes = 0;
            unsigned resident = 0;
            for (unsigned repeat = 0; repeat < repeats; ++repeat) {
                auto model = load(weights);
                model.growth_enabled = false;
                model.credit_limit = std::numeric_limits<unsigned>::max();
                for (int g = 1; g < size; ++g) {
                    model.reserve();
                    model.activate(g, {1.68f * (g == 1) - 1.68f * (g == 3), 1.68f * (g == 2) - 1.68f * (g == 4), 0.f, 0.f});
                }
                bytes = model.bytes();
                resident = model.columns();
                World world(11333749u + seed * 24989u + repeat * 4759u);
                for (int t = 0; t < warm + samples; ++t) {
                    const auto o = world.next(0);
                    const auto fb = Feedback{o.target, o.label};
                    const auto start = Clock::now();
                    const auto y = online || t < warm ? model.step_and_learn(o.frame, fb) : model.step(o.frame);
                    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
                    sink = y[classes];
                    if (t >= warm) times.push_back(static_cast<uint32_t>(elapsed));
                }
                if (model.chosen != 0 || (online && model.slot[0].learner.samples != warm + samples))
                    throw std::runtime_error("invalid timing path");
            }
            out.write(reinterpret_cast<const char*>(times.data()), times.size() * sizeof(times[0]));
            std::sort(times.begin(), times.end());
            const auto quantile = [&](unsigned p) { return times[(p * times.size() + 99) / 100 - 1]; };
            if (size != 1 || online) std::cout << ',';
            std::cout << "{\"columns\":" << resident << ",\"operation\":\"" << (online ? "step_and_learn" : "step")
                      << "\",\"samples\":" << times.size() << ",\"bytes\":" << bytes
                      << ",\"p50_ns\":" << quantile(50) << ",\"p95_ns\":" << quantile(95)
                      << ",\"p99_ns\":" << quantile(99) << ",\"max_ns\":" << times.back() << '}';
        }
    }
    std::cout << "],\"sink\":" << sink << "}\n";
    if (!out) throw std::runtime_error("timing write failed");
}

int main(int argc, char** argv) try {
    std::cout << std::setprecision(10);
    if (argc < 2) throw std::runtime_error("mode missing");
    const std::string_view mode(argv[1]);
    if (mode == "macs" && argc == 2) {
        std::cout << '[';
        for (int i = 0; i < groups; ++i) std::cout << (i ? "," : "") << forward_macs[i];
        std::cout << "]\n";
    }
    else if (mode == "dataset" && argc == 5) make_dataset(argv[2], std::stoul(argv[3]), std::stoul(argv[4]));
    else if (mode == "worldcheck" && argc == 2) worldcheck();
    else if (mode == "ood" && argc == 7) stage0(argv[2], std::stoul(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), std::stoul(argv[6]));
    else if (mode == "lifetime" && argc == 4) lifetime(argv[2], std::stoul(argv[3]));
    else if (mode == "trace" && argc == 6) trace(argv[2], argv[3], argv[4], std::stoul(argv[5]));
    else if (mode == "growth" && argc == 4) growth(argv[2], std::stoul(argv[3]));
    else if (mode == "bench" && argc == 6) bench(argv[2], argv[3], std::stoul(argv[4]), std::stoul(argv[5]));
    else throw std::runtime_error("invalid arguments");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "edge_scale_v1: " << e.what() << '\n';
    return 1;
}
