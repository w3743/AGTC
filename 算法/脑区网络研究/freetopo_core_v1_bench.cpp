#include "freetopo_core_v1_runtime.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

namespace {

using namespace freetopo;

struct Cases {
    std::size_t episodes{}, ticks{}, queries{};
    std::vector<Frame> frames;
    std::vector<Physical> physical;
    std::vector<Logits> logits;
    std::vector<std::uint32_t> query, control;
    std::vector<bool> active, arrival;

    explicit Cases(const std::filesystem::path& path) {
        detail::Reader reader(path, std::string_view("FTCASE1\0", 8));
        const auto version = reader.number();
        episodes = reader.number();
        ticks = reader.number();
        queries = reader.number();
        if (version != 1 || !episodes || episodes > 256 || !ticks || ticks > 8192 || !queries || queries > streams) {
            throw std::runtime_error("invalid parity dimensions");
        }
        frames.resize(episodes * ticks);
        for (auto& frame : frames) for (float& x : frame) x = reader.floating();
        query = reader.indices(episodes * queries);
        control = reader.indices(episodes);
        for (auto t : control) if (t >= ticks) throw std::runtime_error("invalid fixture control tick");
        logits.resize(episodes * queries);
        for (auto& row : logits) for (float& x : row) x = reader.floating();
        physical.resize(episodes * ticks);
        for (auto& row : physical) for (float& x : row) x = reader.floating();
        active.resize(episodes * ticks);
        arrival.resize(episodes * ticks);
        for (std::size_t i = 0; i < active.size(); ++i) active[i] = reader.byte() != 0;
        for (std::size_t i = 0; i < arrival.size(); ++i) arrival[i] = reader.byte() != 0;
        reader.finish();
    }
};

template<typename Vector>
float error(const Vector& actual, const Vector& expected) {
    float maximum = 0;
    for (std::size_t j = 0; j < actual.size(); ++j) {
        if (!std::isfinite(actual[j])) return std::numeric_limits<float>::infinity();
        maximum = std::max(maximum, std::abs(actual[j] - expected[j]));
    }
    return maximum;
}

void quantiles(std::ostream& out, std::vector<double>& data) {
    if (data.empty()) {
        out << "null";
        return;
    }
    std::sort(data.begin(), data.end());
    auto sample = [&](double p) { return data[static_cast<std::size_t>(std::ceil(p * data.size())) - 1]; };
    out << "{\"n\":" << data.size() << ",\"p50_us\":" << sample(.50)
        << ",\"p95_us\":" << sample(.95) << ",\"p99_us\":" << sample(.99)
        << ",\"max_us\":" << data.back() << '}';
}

int run(const Model& model, const Cases& cases, unsigned repeats, const char* raw_path) {
    Runtime runtime(model);
    Physical physical;
    std::vector<Logits> logits(cases.queries);
    float max_physical = 0, max_logits = 0;
    std::size_t wake_misses = 0;
    for (std::size_t ep = 0; ep < cases.episodes; ++ep) {
        runtime.reset();
        const auto query = std::span(cases.query).subspan(ep * cases.queries, cases.queries);
        for (std::size_t t = 0; t < cases.ticks; ++t) {
            const auto i = ep * cases.ticks + t;
            const bool active = runtime.step(cases.frames[i], physical);
            wake_misses += active != cases.active[i];
            max_physical = std::max(max_physical, error(physical, cases.physical[i]));
            if (t == cases.control[ep]) {
                runtime.read(query, logits);
                for (std::size_t q = 0; q < cases.queries; ++q) {
                    max_logits = std::max(max_logits, error(logits[q], cases.logits[ep * cases.queries + q]));
                }
            }
        }
    }
    const bool pass = !wake_misses && max_physical < 1e-5f && max_logits < 1e-5f;
    std::vector<double> all, wake, arrivals;
    std::vector<unsigned char> strata;
    double checksum = 0;
    if (pass && repeats) {
        all.reserve(repeats * cases.frames.size());
        wake.reserve(all.capacity());
        arrivals.reserve(all.capacity());
        if (raw_path) strata.reserve(all.capacity());
        using Clock = std::chrono::steady_clock;
        for (unsigned rep = 0; rep <= repeats; ++rep) {
            for (std::size_t ep = 0; ep < cases.episodes; ++ep) {
                runtime.reset();
                const auto query = std::span(cases.query).subspan(ep * cases.queries, cases.queries);
                for (std::size_t t = 0; t < cases.ticks; ++t) {
                    const auto i = ep * cases.ticks + t;
                    const auto start = Clock::now();
                    const bool active = runtime.step(cases.frames[i], physical);
                    runtime.read(query, logits);
                    const auto end = Clock::now();
                    checksum += physical[0] + logits[0][0];
                    if (!rep) continue;
                    const double us = std::chrono::duration<double, std::micro>(end - start).count();
                    all.push_back(us);
                    if (active) wake.push_back(us);
                    if (cases.arrival[i]) arrivals.push_back(us);
                    if (raw_path) strata.push_back(active + 2 * cases.arrival[i]);
                }
            }
        }
        if (raw_path) {
            std::ofstream csv(raw_path);
            if (!csv) throw std::runtime_error("cannot write raw timings");
            csv << "us,wake,arrival\n";
            for (std::size_t i = 0; i < all.size(); ++i) {
                csv << all[i] << ',' << (strata[i] & 1) << ',' << ((strata[i] >> 1) & 1) << '\n';
            }
            if (!csv) throw std::runtime_error("failed to save raw timings");
        }
    }
    std::cout << std::setprecision(9) << "{\"kind\":" << static_cast<unsigned>(model.kind())
              << ",\"stage\":" << model.stage() << ",\"columns\":" << model.columns()
              << ",\"pass\":" << (pass ? "true" : "false") << ",\"max_logits\":" << max_logits
              << ",\"max_physical\":" << max_physical << ",\"wake_mismatches\":" << wake_misses
              << ",\"checksum\":" << checksum << ",\"all\":";
    quantiles(std::cout, all);
    std::cout << ",\"woken\":";
    quantiles(std::cout, wake);
    std::cout << ",\"arrival\":";
    quantiles(std::cout, arrivals);
    std::cout << "}\n";
    return pass ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 5) {
            throw std::invalid_argument("usage: bench weights.ftbin fixture.ftcase [repeats [raw.csv]]");
        }
        return run(freetopo::Model(argv[1]), Cases(argv[2]), argc > 3 ? std::stoul(argv[3]) : 0,
                   argc > 4 ? argv[4] : nullptr);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
