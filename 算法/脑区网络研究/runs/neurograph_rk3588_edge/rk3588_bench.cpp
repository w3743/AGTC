#include "rk3588_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <limits>
#include <new>
#include <sched.h>
#include <stdexcept>
#include <string_view>
#include <sys/resource.h>
#include <vector>

namespace {
thread_local bool auditing = false;
thread_local std::uint64_t cpp_calls = 0, c_calls = 0;
[[gnu::noinline]] void release(void* p) noexcept { std::free(p); }
}

extern "C" {
void* __real_malloc(std::size_t);
void* __real_calloc(std::size_t, std::size_t);
void* __real_realloc(void*, std::size_t);
void* __real_aligned_alloc(std::size_t, std::size_t);
int __real_posix_memalign(void**, std::size_t, std::size_t);

void* __wrap_malloc(std::size_t n) {
    if (auditing) ++c_calls;
    return __real_malloc(n);
}
void* __wrap_calloc(std::size_t n, std::size_t s) {
    if (auditing) ++c_calls;
    return __real_calloc(n, s);
}
void* __wrap_realloc(void* old, std::size_t n) {
    if (auditing) ++c_calls;
    return __real_realloc(old, n);
}
void* __wrap_aligned_alloc(std::size_t alignment, std::size_t n) {
    if (auditing) ++c_calls;
    return __real_aligned_alloc(alignment, n);
}
int __wrap_posix_memalign(void** out, std::size_t alignment, std::size_t n) {
    if (auditing) ++c_calls;
    return __real_posix_memalign(out, alignment, n);
}
}

void* operator new(std::size_t n) {
    if (auditing) ++cpp_calls;
    if (auto* p = __real_malloc(n == 0 ? 1 : n)) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, std::align_val_t alignment) {
    if (auditing) ++cpp_calls;
    void* p = nullptr;
    if (__real_posix_memalign(&p, static_cast<std::size_t>(alignment), n == 0 ? 1 : n) == 0) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release(p); }

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t timed_ticks = 10000;
constexpr std::size_t warm_ticks = 1024;
constexpr std::size_t heap_ticks = 200000;
constexpr std::size_t tape_length = 257;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

std::vector<std::byte> read(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto n = file.tellg();
    check(n > 0 && n <= 64 * 1024 * 1024, "input size outside benchmark limit");
    file.seekg(0);
    std::vector<std::byte> bytes(static_cast<std::size_t>(n));
    file.read(reinterpret_cast<char*>(bytes.data()), n);
    check(bool(file), "cannot read input");
    return bytes;
}

void pin(int cpu) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    check(sched_getaffinity(0, sizeof(allowed), &allowed) == 0, "cannot get affinity");
    check(cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &allowed), "chosen CPU unavailable");
    CPU_ZERO(&allowed);
    CPU_SET(cpu, &allowed);
    check(sched_setaffinity(0, sizeof(allowed), &allowed) == 0, "cannot pin CPU");
    check(sched_getcpu() == cpu, "CPU pin not in effect");
}

std::uint64_t ns(Clock::duration d) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
}

struct TapeRandom {
    std::uint32_t state = 0x905e8581;
    float next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(state >> 8) * (1.f / 8388608.f) - 1.f;
    }
};

template<class R>
auto tape() {
    TapeRandom rng;
    std::array<typename R::Vector, tape_length> inputs{};
    for (auto& row : inputs) for (auto& value : row) value = rng.next();
    return inputs;
}

void parity(auto& runtime, const char* input, const char* output) {
    const auto data = read(input);
    const auto w = runtime.width();
    std::uint32_t ticks = 0;
    check(data.size() >= sizeof(ticks), "short replay header");
    std::memcpy(&ticks, data.data(), sizeof(ticks));
    check(ticks > 0 && data.size() == 4 + ticks * (w * 4 + 1), "replay length mismatch");
    std::ofstream result(output, std::ios::binary);
    check(bool(result), "cannot open replay output");
    const auto* row = data.data() + 4;
    std::array<float, 96> x{};
    for (std::size_t t = 0; t < ticks; ++t) {
        const unsigned reset = std::to_integer<unsigned>(*row++);
        check(reset <= 1, "bad reset flag");
        std::memcpy(x.data(), row, 4 * w);
        row += 4 * w;
        const auto& y = runtime.step(x.data(), reset != 0);
        result.write(reinterpret_cast<const char*>(y.data()), 4 * w);
    }
    check(bool(result), "cannot write replay output");
}

template<class R>
void timing(R& runtime, int cpu, const char* output) {
    const auto inputs = tape<R>();
    std::array<std::uint64_t, timed_ticks> samples{};
    std::array<std::uint64_t, 1024> clock_samples{};
    double checksum = 0;
    for (auto& sample : clock_samples) {
        const auto t = Clock::now();
        sample = ns(Clock::now() - t);
    }
    for (std::size_t t = 0; t < warm_ticks; ++t)
        checksum += runtime.step(inputs[t % tape_length].data(), t == 0)[0];
    const auto base = runtime.structural_cost();
    std::uint64_t executed_macs = 0, executed_products = 0, apical_ticks = 0;
    const auto begin = Clock::now();
    const std::clock_t cpu_start = std::clock();
    for (std::size_t t = 0; t < timed_ticks; ++t) {
        const auto* x = inputs[t % tape_length].data();
        const auto tick = Clock::now();
        const auto& y = runtime.step(x);
        samples[t] = ns(Clock::now() - tick);
        checksum += y[t % runtime.width()];
        const auto cost = runtime.last_cost();
        executed_macs += cost.total_macs;
        executed_products += cost.mixes;
        apical_ticks += cost.apical_rows;
    }
    const double wall_s = std::chrono::duration<double>(Clock::now() - begin).count();
    const double cpu_s = static_cast<double>(std::clock() - cpu_start) / CLOCKS_PER_SEC;
    check(std::isfinite(checksum), "nonfinite timing output");
    std::ofstream raw(output, std::ios::binary);
    check(bool(raw), "cannot write raw timing");
    raw.write(reinterpret_cast<const char*>(samples.data()), sizeof(samples));
    check(bool(raw), "cannot write raw timing");
    std::sort(samples.begin(), samples.end());
    std::sort(clock_samples.begin(), clock_samples.end());
    struct rusage usage{};
    check(getrusage(RUSAGE_SELF, &usage) == 0, "cannot read process usage");
    std::printf("{\"sizeof_bytes\":%zu,\"alignment_bytes\":%zu,\"cpu\":%d,"
                "\"ticks\":%zu,\"warmup_ticks\":%zu,\"p50_us\":%.3f,\"p95_us\":%.3f,"
                "\"p99_us\":%.3f,\"max_us\":%.3f,\"timer_pair_p50_ns\":%llu,"
                "\"static_macs_per_tick\":%llu,\"column_macs_per_tick\":%llu,\"active_columns\":%u,"
                "\"avg_executed_macs_per_tick\":%.5f,\"avg_mixed_edges_per_tick\":%.5f,"
                "\"avg_apical_rows_per_tick\":%.5f,\"peak_rss_kib\":%ld,\"process_cpu_s\":%.6f,"
                "\"loop_wall_s\":%.6f,\"checksum\":%.9g}\n",
                sizeof(R), alignof(R), cpu, timed_ticks, warm_ticks,
                samples[4999] / 1000., samples[9499] / 1000., samples[9899] / 1000., samples.back() / 1000.,
                static_cast<unsigned long long>(clock_samples[511]),
                static_cast<unsigned long long>(base.total_macs), static_cast<unsigned long long>(base.column_macs),
                base.columns, executed_macs / double(timed_ticks), executed_products / double(timed_ticks),
                apical_ticks / double(timed_ticks), usage.ru_maxrss, cpu_s, wall_s, checksum);
}

void heap_audit(auto& runtime) {
    using R = std::remove_reference_t<decltype(runtime)>;
    const auto inputs = tape<R>();
    auto online = neurograph::OnlineConfig{};
    online.lifecycle = true;
    online.automatic_recruitment = true;
    check(runtime.configure_online(online), "heap audit config");
    auditing = true;
    // Explicit allocation-function calls exercise the same hooks as the hot path.
    auto* ptr = ::operator new(19);
    ::operator delete(ptr);
    ptr = ::operator new[](21);
    ::operator delete[](ptr);
    ptr = ::operator new(33, std::align_val_t{64});
    ::operator delete(ptr, std::align_val_t{64});
    ptr = __wrap_malloc(15);
    ptr = __wrap_realloc(ptr, 19);
    std::free(ptr);
    ptr = __wrap_calloc(1, 17);
    std::free(ptr);
    ptr = __wrap_aligned_alloc(64, 64);
    std::free(ptr);
    check(__wrap_posix_memalign(&ptr, 64, 65) == 0, "positive allocation probe");
    std::free(ptr);
    auditing = false;
    const auto cpp_probe = cpp_calls, c_probe = c_calls;
    check(cpp_probe == 3 && c_probe == 5, "allocation probes not detected");
    cpp_calls = c_calls = 0;
    double sum = 0.;
    auditing = true;
    for (std::size_t t = 0; t < heap_ticks; ++t)
        sum += runtime.step(inputs[t % tape_length].data(), t % 10001 == 0)[t % runtime.width()];
    auditing = false;
    const auto step_cpp = cpp_calls, step_c = c_calls;
    cpp_calls = c_calls = 0;
    auditing = true;
    for (std::size_t t = 0; t < heap_ticks; ++t) {
        const auto* x = inputs[t % tape_length].data();
        const auto* y = inputs[(t + 5) % tape_length].data();
        sum += runtime.step_and_learn(x, y, t % 10001 == 0)[t % runtime.width()];
    }
    auditing = false;
    check(std::isfinite(sum), "nonfinite allocation audit output");
    const auto counts = runtime.counters();
    std::printf("{\"ticks_per_api\":%zu,\"step_new\":%llu,\"step_c\":%llu,"
                "\"step_and_learn_new\":%llu,\"step_and_learn_c\":%llu,"
                "\"positive_new\":%llu,\"positive_c\":%llu,\"births\":%llu,\"edge_deaths\":%llu,"
                "\"column_deaths\":%llu,\"consolidations\":%llu,\"checksum\":%.9g}\n",
                heap_ticks, static_cast<unsigned long long>(step_cpp), static_cast<unsigned long long>(step_c),
                static_cast<unsigned long long>(cpp_calls), static_cast<unsigned long long>(c_calls),
                static_cast<unsigned long long>(cpp_probe), static_cast<unsigned long long>(c_probe),
                static_cast<unsigned long long>(counts.births), static_cast<unsigned long long>(counts.edge_deaths),
                static_cast<unsigned long long>(counts.column_deaths),
                static_cast<unsigned long long>(counts.consolidations), sum);
}

float difference(const auto& first, const auto& second, std::size_t w) {
    float jump = 0.f;
    for (std::size_t j = 0; j < w; ++j) {
        check(std::isfinite(first[j]) && std::isfinite(second[j]), "nonfinite lifecycle output");
        jump = std::max(jump, std::abs(first[j] - second[j]));
    }
    return jump;
}

template<class R>
void lifecycle(R& runtime, std::span<const std::byte> model) {
    // This audit expects the four-slot, slot-1 rare-regime fixture.
    static R control, before, adaptive, frozen, automatic;
    check(runtime.capacity() == 4 && control.load(model) && adaptive.load(model) &&
          frozen.load(model) && automatic.load(model), "lifecycle fixture");
    neurograph::OnlineConfig c;
    c.readout_rate = c.synaptic_rate = 0.f;
    c.lifecycle = true;
    c.probation_ticks = 8;
    c.consolidated_ticks = 64;
    c.maximum_stability = 1024;
    c.spacing_ticks = 6;
    c.confirmations = 3;
    c.fade_ticks = 8;
    c.ramp_ticks = 12;
    check(runtime.configure_online(c), "lifecycle config");
    c.spacing_ticks = std::numeric_limits<std::uint32_t>::max();
    check(control.configure_online(c), "no-spacing control config");
    c.lifecycle = false;
    c.readout_rate = .08f;
    c.synaptic_rate = .003f;
    check(adaptive.configure_online(c), "adaptation config");
    c.lifecycle = true;
    c.automatic_recruitment = true;
    c.novelty_ticks = 2;
    c.novelty_error = .25f;
    c.readout_rate = c.synaptic_rate = 0.f;
    check(automatic.configure_online(c), "automatic recruitment config");

    const auto w = runtime.width();
    typename R::Vector x{}, target{};
    x[0] = -1.f;
    x[1] = 1.f;
    before = runtime;
    check(runtime.recruit(3), "fixture slot not available");
    const float birth_jump = difference(runtime.step(x.data()), before.step(x.data()), w);
    const auto birth_stage = runtime.column_memory(3);
    check(birth_stage.present && birth_stage.admission == 0.f, "birth did not start at zero");
    // Independent stimulus and a fresh state for the apoptosis/spacing comparison.
    check(runtime.load(model), "cannot reset lifecycle fixture");
    c.lifecycle = true;
    c.automatic_recruitment = false;
    c.spacing_ticks = 6;
    check(runtime.configure_online(c), "spacing config");

    float automatic_jump = 0.f, automatic_next_jump = 0.f;
    target.fill(2.f);
    for (int t = 0; t < 3; ++t) {
        before = automatic;
        const auto tick_before = automatic.counters().births;
        const auto y_ref = before.step(x.data());
        const auto y = automatic.step_and_learn(x.data(), target.data());
        if (automatic.counters().births != tick_before) {
            automatic_jump = difference(y, y_ref, w);
            automatic_next_jump = difference(automatic.step(x.data()), before.step(x.data()), w);
        }
    }

    float edge_jump = 0.f, edge_next_jump = 0.f, col_jump = 0.f, col_next_jump = 0.f;
    float rare_pre_return_stability = 0.f;
    std::uint64_t edge_events = 0, column_events = 0;
    int first_edge_death = -1, first_column_death = -1;
    target.fill(0.f);
    for (int t = 0; t < 185; ++t) {
        const bool rare = (t >= 19 && t < 26) || (t >= 175);
        x[0] = rare ? 1.f : -1.f;
        x[1] = 1.f;
        // The shadow advances with the same state and zero-admission topology
        // as the learner, but neither finalizes removals nor changes weights.
        before = runtime;
        const auto old = runtime.counters();
        const auto y_ref = before.step(x.data());
        const auto y = runtime.step_and_learn(x.data(), target.data());
        control.step_and_learn(x.data(), target.data());
        const auto now = runtime.counters();
        if (now.edge_deaths != old.edge_deaths || now.column_deaths != old.column_deaths) {
            const auto jump = difference(y, y_ref, w);
            static R after;
            after = runtime;
            const auto next = difference(after.step(x.data()), before.step(x.data()), w);
            if (now.edge_deaths != old.edge_deaths) {
                if (first_edge_death < 0) first_edge_death = t;
                edge_events += now.edge_deaths - old.edge_deaths;
                edge_jump = std::max(jump, edge_jump);
                edge_next_jump = std::max(next, edge_next_jump);
            }
            if (now.column_deaths != old.column_deaths) {
                if (first_column_death < 0) first_column_death = t;
                column_events += now.column_deaths - old.column_deaths;
                col_jump = std::max(jump, col_jump);
                col_next_jump = std::max(next, col_next_jump);
            }
        }
        if (t == 174) rare_pre_return_stability = runtime.column_memory(1).stability;
    }
    const auto rare = runtime.column_memory(1);
    const auto rare_control = control.column_memory(1);
    const bool rare_edge = runtime.edge_memory(1, 4).present;
    const bool no_spacing_edge = control.edge_memory(1, 4).present;
    const auto inputs = tape<R>();
    double fixed_squared = 0., adapted_squared = 0.;
    for (int t = 0; t < 3500; ++t) {
        x = inputs[static_cast<std::size_t>(t) % tape_length];
        const auto& reference = frozen.step(x.data(), t == 0);
        const float bias = .35f * std::sin(static_cast<float>(t) / 333.f);
        for (std::size_t j = 0; j < w; ++j) target[j] = (.7f + .00035f * t) * reference[j] + bias;
        const auto& y = adaptive.step_and_learn(x.data(), target.data(), t == 0);
        if (t < 500) continue;
        for (std::size_t j = 0; j < w; ++j) {
            fixed_squared += (reference[j] - target[j]) * (reference[j] - target[j]);
            adapted_squared += (y[j] - target[j]) * (y[j] - target[j]);
        }
    }
    const double divisor = 3000. * w;
    std::printf("{\"birth_jump\":%.9g,\"automatic_birth_jump\":%.9g,\"automatic_next_jump\":%.9g,"
                "\"automatic_births\":%llu,\"edge_death_jump\":%.9g,\"edge_next_jump\":%.9g,"
                "\"column_death_jump\":%.9g,\"column_next_jump\":%.9g,\"edge_deaths\":%llu,"
                "\"column_deaths\":%llu,\"first_edge_death_tick\":%d,\"first_column_death_tick\":%d,"
                "\"rare_present\":%s,\"rare_without_spacing_present\":%s,\"rare_out_edge_present\":%s,"
                "\"rare_out_edge_without_spacing_present\":%s,\"rare_stability_before_return\":%.9g,"
                "\"rare_stability_after_return\":%.9g,\"fixed_mse\":%.12g,"
                "\"online_mse\":%.12g,\"out_gain_multiplier\":%.9g,\"consolidations\":%llu}\n",
                birth_jump, automatic_jump, automatic_next_jump,
                static_cast<unsigned long long>(automatic.counters().births), edge_jump, edge_next_jump,
                col_jump, col_next_jump, static_cast<unsigned long long>(edge_events),
                static_cast<unsigned long long>(column_events), first_edge_death, first_column_death,
                rare.present ? "true" : "false", rare_control.present ? "true" : "false",
                rare_edge ? "true" : "false", no_spacing_edge ? "true" : "false",
                rare_pre_return_stability, rare.stability, fixed_squared / divisor, adapted_squared / divisor,
                adaptive.gain_multiplier(0, 4), static_cast<unsigned long long>(runtime.counters().consolidations));
}

template<class R>
void run(std::string_view mode, std::span<const std::byte> model, int cpu, int argc, char** argv) {
    static R runtime;
    const bool loaded = runtime.load(model);
    if (mode == "reject") {
        check(!loaded && !runtime.valid() && runtime.width() == 0, "invalid export accepted");
        return;
    }
    check(loaded, "bad NGV3FP32 model or incompatible geometry");
    if (mode == "replay") {
        check(argc == 9, "replay needs input and output");
        parity(runtime, argv[7], argv[8]);
    } else if (mode == "timing") {
        check(argc == 8, "timing needs raw output path");
        timing(runtime, cpu, argv[7]);
    } else if (mode == "heap") {
        heap_audit(runtime);
    } else if (mode == "lifecycle") {
        lifecycle(runtime, model);
    } else {
        check(false, "unknown command");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc >= 7, "usage: rk3588_bench mode model cols width inner cpu [input] [output]");
        const auto model = read(argv[2]);
        const auto c = std::atoi(argv[3]);
        const auto w = std::atoi(argv[4]);
        const auto f = std::atoi(argv[5]);
        const auto cpu = std::atoi(argv[6]);
        pin(cpu);
        const std::string_view mode = argv[1];
        if (c == 4 && w == 40 && f == 48) run<neurograph::Runtime<4, 40, 48, 4, 10>>(mode, model, cpu, argc, argv);
        else if (c == 6 && w == 56 && f == 56)
            run<neurograph::Runtime<6, 56, 56, 4, 14>>(mode, model, cpu, argc, argv);
        else if (c == 6 && w == 72 && f == 80)
            run<neurograph::Runtime<6, 72, 80, 4, 18>>(mode, model, cpu, argc, argv);
        else if (c == 6 && w == 96 && f == 96)
            run<neurograph::Runtime<6, 96, 96, 4, 24>>(mode, model, cpu, argc, argv);
        else if (c == 6 && w == 48 && f == 96)
            run<neurograph::Runtime<6, 48, 96, 4, 12>>(mode, model, cpu, argc, argv);
        else if (c == 6 && w == 56 && f == 72)
            run<neurograph::Runtime<6, 56, 72, 4, 14>>(mode, model, cpu, argc, argv);
        else if (c == 6 && w == 56 && f == 80)
            run<neurograph::Runtime<6, 56, 80, 4, 14>>(mode, model, cpu, argc, argv);
        else run<neurograph::Runtime<>>(mode, model, cpu, argc, argv);
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "%s\n", exc.what());
        return 1;
    }
}

