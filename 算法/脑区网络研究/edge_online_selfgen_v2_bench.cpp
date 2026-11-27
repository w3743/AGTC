#include "edge_online_selfgen_v2_world.hpp"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <new>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

using namespace edge_online;

static std::uint64_t allocations = 0;
void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes == 0 ? 1 : bytes)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

constexpr int record = inputs + 7;
using Packet = Vec<record>;
using Clock = std::chrono::steady_clock;

struct Metrics {
    int n = 0, recall_n = 0, correct = 0, safe = 0, tp = 0, fp = 0, fn = 0;
    double offset = 0, slip = 0;

    void add(const Sample& x, const Result& y) noexcept {
        if (x.label.memory >= 0) {
            ++recall_n;
            correct += std::max_element(y.begin(), y.begin() + classes) - y.begin() == x.label.memory;
        }
        if (x.label.physical) {
            ++n;
            const double a = offset_unit * (y[classes] - x.label.offset);
            const double b = slip_unit * (y[classes + 1] - x.label.slip);
            offset += a * a;
            slip += b * b;
            const bool estimate = y[classes + 2] >= 0.f;
            const bool actual = x.label.risk > 0.f;
            safe += estimate == actual;
            tp += estimate && actual;
            fp += estimate && !actual;
            fn += !estimate && actual;
        }
    }

    void write(std::ostream& o) const {
        o << "{\"recall_n\":" << recall_n << ",\"correct\":" << correct << ",\"n\":" << n
          << ",\"offset_sse\":" << offset << ",\"slip_sse\":" << slip
          << ",\"safe\":" << safe << ",\"tp\":" << tp << ",\"fp\":" << fp << ",\"fn\":" << fn << "}";
    }
};

void data(const std::filesystem::path& path, int seed, int set, int episodes, int delay) {
    if (episodes < 1 || (set == -2 && episodes % 6 != 0)) {
        throw std::runtime_error("invalid dataset episode count");
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot create dataset");
    World stream(9710327, seed);
    for (int i = 0; i < episodes; ++i) {
        World world(500001ULL * static_cast<unsigned>(seed + 1) + 100003ULL * static_cast<unsigned>(set + 3)
            + 2131ULL * static_cast<unsigned>(delay) + static_cast<unsigned>(i), seed);
        auto& source = set == -2 ? stream : world;
        source.begin(set == -2 ? deployment(i / (episodes / 6), i)
                               : set < 0 ? world.training(delay, i) : cohort(set, i, delay));
        for (int t = 0; t < episode_ticks; ++t) {
            const auto s = source.tick();
            Packet values;
            std::copy(s.x.begin(), s.x.end(), values.begin());
            values[inputs] = static_cast<float>(s.query);
            values[inputs + 1] = static_cast<float>(s.label.memory);
            values[inputs + 2] = s.label.offset;
            values[inputs + 3] = s.label.slip;
            values[inputs + 4] = s.label.risk;
            values[inputs + 5] = s.injected_nonvisual ? 1.f : 0.f;
            values[inputs + 6] = s.camera_failure ? 1.f : 0.f;
            out.write(reinterpret_cast<const char*>(values.data()), sizeof(values));
        }
    }
    if (!out) throw std::runtime_error("failed writing dataset");
}

void trace(const std::filesystem::path& weights, const std::filesystem::path& dataset,
           const std::filesystem::path& path, bool online) {
    auto model = std::make_unique<Model>(weights);
    std::ifstream in(dataset, std::ios::binary);
    std::ofstream out(path, std::ios::binary);
    if (!in || !out) throw std::runtime_error("cannot open trace inputs or output");
    Packet v;
    while (in.read(reinterpret_cast<char*>(v.data()), sizeof(v))) {
        Frame x;
        std::copy_n(v.begin(), inputs, x.begin());
        const Feedback f{static_cast<int>(v[inputs + 1]), v[inputs + 2], v[inputs + 3], v[inputs + 4], true};
        const int q = static_cast<int>(v[inputs]);
        const auto before = allocations;
        const auto yy = online ? model->step_and_learn(x, q, f) : model->step(x, q);
        if (allocations != before) throw std::runtime_error("heap allocation during model tick");
        out.write(reinterpret_cast<const char*>(yy.data()), sizeof(yy));
    }
    if (!in.eof() || in.gcount() != 0) throw std::runtime_error("partial trace frame");
    if (online) {
        auto emit = [&](const auto& vec) {
            out.write(reinterpret_cast<const char*>(vec.data()), sizeof(vec));
        };
        for (const auto& layer : model->plastic_weights()) {
            for (const auto& w : layer.weights) emit(w);
            emit(layer.bias);
            emit(layer.second_moment);
            for (const auto& bank : layer.prototypes) {
                for (const auto& center : bank) emit(center);
            }
            for (const auto& bank : layer.hits) {
                Vec<classes> counts;
                std::copy(bank.begin(), bank.end(), counts.begin());
                emit(counts);
            }
            emit(Vec<1>{static_cast<float>(layer.physical_ticks)});
        }
        for (const auto& context : model->context_prototypes()) emit(context);
        const float resident = static_cast<float>(model->resident());
        out.write(reinterpret_cast<const char*>(&resident), sizeof(resident));
    }
    if (!out) throw std::runtime_error("failed writing trace");
}

void probe(const Model& checkpoint, Metrics& metrics, int seed, int rule, int data_case, int episodes,
           int delay = 512, std::uint32_t lesion = 0, std::array<std::uint64_t, capacity>* usage = nullptr,
           int salt = 0) {
    auto model = std::make_unique<Model>(checkpoint);
    model->lesion(lesion);
    for (int i = 0; i < episodes; ++i) {
        model->reset_sequence();
        World world(97013ULL * static_cast<unsigned>(seed + 1) + 12733ULL * static_cast<unsigned>(data_case)
            + static_cast<unsigned>(i) + 20483ULL * static_cast<unsigned>(salt), seed);
        auto s = rule == 0 ? cohort(data_case, i, delay) : deployment(2, i);
        if (rule != 0) {
            auto prefix = s;
            prefix.delay = 512;
            world.begin(prefix);
            for (int t = 0; t < 160; ++t) {
                const auto x = world.tick();
                (void)model->step(x.x, x.query);
            }
        }
        world.begin(s);
        for (int t = 0; t < episode_ticks; ++t) {
            auto x = world.tick();
            if (t < 80) x.label.physical = false;
            metrics.add(x, model->step(x.x, x.query));
        }
    }
    if (usage) {
        for (int i = 0; i < model->resident(); ++i) (*usage)[i] = model->usage()[i] - checkpoint.usage()[i];
    }
}

struct Segment {
    std::vector<Metrics> episodes;
    explicit Segment(int n) : episodes(n) {}
};

void latency(std::ostream& o, std::vector<std::uint64_t>& times) {
    std::sort(times.begin(), times.end());
    auto p = [&](std::size_t percentile) {
        return times[(times.size() * percentile + 99) / 100 - 1];
    };
    o << "{\"n\":" << times.size() << ",\"p50_ns\":" << p(50) << ",\"p95_ns\":" << p(95)
      << ",\"p99_ns\":" << p(99) << ",\"max_ns\":" << times.back() << "}";
}

void process_usage(std::ostream& out) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS memory{};
    const auto process = GetCurrentProcess();
    FILETIME created{}, exited{}, kernel{}, user{};
    const auto seconds = [](FILETIME time) {
        return (static_cast<std::uint64_t>(time.dwHighDateTime) << 32 | time.dwLowDateTime) * 1e-7;
    };
    if (K32GetProcessMemoryInfo(process, &memory, sizeof(memory))
        && GetProcessTimes(process, &created, &exited, &kernel, &user)) {
        out << "{\"peak_rss_bytes\":" << memory.PeakWorkingSetSize << ",\"cpu_seconds\":"
            << seconds(kernel) + seconds(user) << "}";
        return;
    }
#else
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        const auto seconds = [](timeval time) { return time.tv_sec + 1e-6 * time.tv_usec; };
        out << "{\"peak_rss_bytes\":" << usage.ru_maxrss * 1024 << ",\"cpu_seconds\":"
            << seconds(usage.ru_utime) + seconds(usage.ru_stime) << "}";
        return;
    }
#endif
    out << "null";
}

std::uint64_t fingerprint(const Model& model, int group) {
    std::uint64_t hash = 14695981039346656037ULL;
    auto mix = [&](std::uint32_t value) {
        hash = (hash ^ value) * 1099511628211ULL;
    };
    auto floats = [&](const auto& array) {
        for (float value : array) mix(std::bit_cast<std::uint32_t>(value));
    };
    const auto& head = model.plastic_weights()[group];
    for (const auto& row : head.weights) floats(row);
    floats(head.bias);
    floats(head.second_moment);
    for (const auto& bank : head.prototypes) for (const auto& values : bank) floats(values);
    for (const auto& bank : head.hits) for (auto value : bank) mix(value);
    mix(head.physical_ticks);
    floats(model.context_prototypes()[group]);
    return hash;
}

void benchmark(const std::filesystem::path& weights, const std::filesystem::path& path,
               int seed, int episodes, bool online, float rate, int stream_salt) {
    if (episodes < 1) throw std::runtime_error("invalid benchmark episode count");
    auto model = std::make_unique<Model>(weights, rate);
    auto nominal = std::make_unique<Model>(*model);
    std::unique_ptr<Model> mud;
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot create benchmark result");
    out << std::setprecision(17) << "{\"online\":" << (online ? "true" : "false")
        << ",\"rate\":" << rate << ",\"stream_salt\":" << stream_salt
        << ",\"rss_model_bytes\":" << sizeof(Model) << ",\"segments\":[";
    std::vector<std::uint64_t> times(static_cast<std::size_t>(6 * episodes * episode_ticks));
    std::array<std::array<std::uint64_t, 3>, 6> segment_context{};
    std::array<std::array<std::uint64_t, 3>, 6> group_fingerprints{};
    std::size_t index = 0;
    World world(1027951ULL + 238817ULL * static_cast<unsigned>(seed) + static_cast<unsigned>(stream_salt), seed);
    for (int segment = 0; segment < 6; ++segment) {
        if (segment > 0) out << ",";
        out << "[";
        Segment metrics(episodes);
        std::array<std::uint64_t, 3> context_ticks{};
        for (int e = 0; e < episodes; ++e) {
            world.begin(deployment(segment, e));
            for (int t = 0; t < episode_ticks; ++t) {
                auto x = world.tick();
                const auto allocations_before = allocations;
                const auto started = Clock::now();
                const auto y = online ? model->step_and_learn(x.x, x.query, x.label) : model->step(x.x, x.query);
                const auto stopped = Clock::now();
                if (allocations != allocations_before) throw std::runtime_error("allocation in benchmark model tick");
                times[index++] = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(stopped - started).count());
                metrics.episodes[e].add(x, y);
                ++context_ticks[model->context()];
            }
            if (e > 0) out << ",";
            metrics.episodes[e].write(out);
        }
        out << "]";
        if (segment == 0) out.flush();
        segment_context[segment] = context_ticks;
        for (int group = 0; group < 3; ++group) group_fingerprints[segment][group] = fingerprint(*model, group);
        if (segment == 0) nominal = std::make_unique<Model>(*model);
        if (segment == 2) mud = std::make_unique<Model>(*model);
    }
    std::ofstream raw(path.string() + ".ns", std::ios::binary);
    raw.write(reinterpret_cast<const char*>(times.data()), static_cast<std::streamsize>(times.size() * sizeof(times[0])));
    if (!raw) throw std::runtime_error("failed writing raw latency samples");
    out << "],\"context_ticks\":[";
    for (int s = 0; s < 6; ++s) {
        const auto& count = segment_context[s];
        out << (s ? "," : "") << "[" << count[0] << "," << count[1] << "," << count[2] << "]";
    }
    out << "],\"group_fingerprints\":[";
    for (int s = 0; s < 6; ++s) {
        const auto& hash = group_fingerprints[s];
        out << (s ? "," : "") << "[\"" << hash[0] << "\",\"" << hash[1] << "\",\"" << hash[2] << "\"]";
    }
    out << "],\"latency\":";
    latency(out, times);
    out << ",\"resident\":" << model->resident() << ",\"learn_ticks\":" << model->learned()
        << ",\"recruit_ticks\":[" << model->recruitment()[0] << "," << model->recruitment()[1]
        << "],\"usage\":[";
    for (int i = 0; i < model->resident(); ++i) out << (i ? "," : "") << model->usage()[i];
    out << "],\"probes\":[";
    for (int i = 0; i < 4; ++i) {
        if (i > 0) out << ",";
        const Model& checkpoint = i == 0 ? *nominal : i == 2 ? *mud : *model;
        Metrics metric;
        probe(checkpoint, metric, seed, i / 2, 1, 64, 512, 0, nullptr, stream_salt);
        metric.write(out);
    }
    out << "],\"process_usage\":";
    process_usage(out);
    out << "}\n";
    if (!out) throw std::runtime_error("failed writing benchmark result");
}

void evaluate(const std::filesystem::path& weights, const std::filesystem::path& path, int seed, int episodes, int salt) {
    if (episodes < 1) throw std::runtime_error("invalid evaluation episode count");
    const auto model = std::make_unique<Model>(weights);
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot create evaluation record");
    out << std::setprecision(17) << "{\"data_salt\":" << salt << ",\"cohorts\":[";
    for (int i = 0; i < 12; ++i) {
        if (i != 0) out << ",";
        Metrics m;
        const bool short_delay = i >= 8 && i <= 10;
        probe(*model, m, seed, 0, short_delay ? i - 6 : i, episodes, short_delay ? 256 : 512,
              0, nullptr, salt);
        m.write(out);
    }
    out << "]";
    if (model->kind() == Kind::edge) {
        std::array<int, base> ordering{};
        const auto& c = model->sparse_weights().columns;
        for (int i = 0; i < base; ++i) ordering[i] = i;
        std::sort(ordering.begin(), ordering.end(), [&](int a, int b) { return c[a].alpha < c[b].alpha; });
        out << ",\"lesions\":[";
        for (int group = 0; group < 3; ++group) {
            if (group) out << ",";
            std::uint32_t mask = 0;
            for (int i = 0; i < 4; ++i) {
                const int at = group == 0 ? i : group == 1 ? base - 1 - i : base / 2 - 2 + i;
                mask |= 1u << ordering[at];
            }
            Metrics m;
            probe(*model, m, seed, 0, 1, episodes, 512, mask, nullptr, salt);
            out << "{\"mask\":" << mask << ",\"metrics\":";
            m.write(out);
            out << "}";
        }
        out << "],\"tau\":[";
        for (int i = 0; i < base; ++i) out << (i ? "," : "") << c[i].retention;
        std::array<std::uint64_t, capacity> usage{};
        Metrics unused;
        probe(*model, unused, seed, 0, 1, episodes, 512, 0, &usage, salt);
        out << "],\"unseen_route_counts\":[";
        for (int i = 0; i < base; ++i) out << (i ? "," : "") << usage[i];
        out << "]";
    }
    out << "}\n";
    if (!out) throw std::runtime_error("failed writing evaluation record");
}

int main(int argc, char** argv) {
    try {
        const std::string_view cmd = argc > 1 ? argv[1] : "";
        const auto integer = [&](int i) { return std::stoi(argv[i]); };
        if (cmd == "data" && argc == 7) data(argv[2], integer(3), integer(4), integer(5), integer(6));
        else if (cmd == "trace" && argc == 6) trace(argv[2], argv[3], argv[4], integer(5) != 0);
        else if (cmd == "bench" && (argc == 8 || argc == 9)) {
            benchmark(argv[2], argv[3], integer(4), integer(5), integer(6) != 0, std::stof(argv[7]),
                      argc == 9 ? integer(8) : 0);
        } else if (cmd == "eval" && (argc == 6 || argc == 7)) {
            evaluate(argv[2], argv[3], integer(4), integer(5), argc == 7 ? integer(6) : 0);
        }
        else if (cmd == "mac" && argc == 2) {
            for (int x : macs) std::cout << x << "\n";
        } else {
            std::cerr << "usage: data output seed cohort episodes delay | trace weights data output online\n"
                      << "       bench weights output seed episodes online rate [stream-salt] | eval weights output seed episodes [test-salt] | mac\n";
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
