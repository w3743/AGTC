#include "scale16_runtime.hpp"

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sched.h>
#include <sys/utsname.h>

namespace {
struct HeapCount {
    std::size_t c_alloc{}, c_free{}, cpp_alloc{}, cpp_free{};
};
bool counting = false;
HeapCount heap{};
}

extern "C" {
void* __real_malloc(std::size_t);
void* __real_calloc(std::size_t, std::size_t);
void* __real_realloc(void*, std::size_t);
void* __real_reallocarray(void*, std::size_t, std::size_t);
void* __real_aligned_alloc(std::size_t, std::size_t);
void* __real_memalign(std::size_t, std::size_t);
int __real_posix_memalign(void**, std::size_t, std::size_t);
void __real_free(void*);

void* __wrap_malloc(std::size_t n) {
    heap.c_alloc += counting;
    return __real_malloc(n);
}
void* __wrap_calloc(std::size_t n, std::size_t size) {
    heap.c_alloc += counting;
    return __real_calloc(n, size);
}
void* __wrap_realloc(void* p, std::size_t n) {
    heap.c_alloc += counting;
    return __real_realloc(p, n);
}
void* __wrap_reallocarray(void* p, std::size_t n, std::size_t size) {
    heap.c_alloc += counting;
    return __real_reallocarray(p, n, size);
}
void* __wrap_aligned_alloc(std::size_t alignment, std::size_t n) {
    heap.c_alloc += counting;
    return __real_aligned_alloc(alignment, n);
}
void* __wrap_memalign(std::size_t alignment, std::size_t n) {
    heap.c_alloc += counting;
    return __real_memalign(alignment, n);
}
int __wrap_posix_memalign(void** p, std::size_t alignment, std::size_t n) {
    heap.c_alloc += counting;
    return __real_posix_memalign(p, alignment, n);
}
void __wrap_free(void* p) {
    heap.c_free += counting;
    __real_free(p);
}
}

void* operator new(std::size_t n) {
    heap.cpp_alloc += counting;
    if (auto* p = __real_malloc(std::max(n, std::size_t{1}))) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, std::align_val_t alignment) {
    heap.cpp_alloc += counting;
    void* p = nullptr;
    if (__real_posix_memalign(&p, static_cast<std::size_t>(alignment), std::max(n, std::size_t{1})) == 0)
        return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new(n); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, const std::nothrow_t& tag) noexcept { return ::operator new(n, tag); }
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return ::operator new(n, a); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t& tag) noexcept {
    return ::operator new(n, a, tag);
}
void operator delete(void* p) noexcept {
    heap.cpp_free += counting;
    __real_free(p);
}
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { ::operator delete(p); }

namespace {
using namespace neurograph::scale16;
using Clock = std::chrono::steady_clock;
constexpr std::size_t samples = 10'000, allocation_ticks = 200'000, block = 250;
constexpr std::size_t examples = 16;
constexpr std::array<std::uint32_t, 4> lengths{128, 256, 64, 96};
constexpr std::size_t frames = examples * (128 + 256 + 64 + 96);
volatile float result_sink = 0.f;

struct Frame {
    Vector input, reference;
    std::uint32_t mask;
    std::uint8_t mode;
    bool reset;
};

using Tape = std::array<Frame, frames>;
using Timing = std::array<std::uint64_t, samples>;

template<Arm arm>
struct Trial {
    Runtime<arm> runtime;
    Tape tape;
    Timing times;
    std::array<float, 4> max_error{};
    std::array<std::uint32_t, 4> mismatches{};
    std::size_t sent{};
    HeapCount counts{};
    double long_seconds{};
    std::size_t long_resets{};
};

Trial<Arm::dense4> dense4;
Trial<Arm::top4> sparse;
Trial<Arm::dense16> dense16;

constexpr std::uint64_t ns(Clock::duration elapsed) noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
}

bool load_tape(std::FILE* f, Tape& tape) {
    std::array<char, 8> magic;
    std::uint32_t modes;
    if (!f || std::fread(magic.data(), 1, magic.size(), f) != magic.size()
        || magic != std::array{'N','G','S','1','6','T','A','P'}
        || std::fread(&modes, sizeof(modes), 1, f) != 1 || modes != lengths.size())
        return false;
    std::size_t i = 0;
    for (std::size_t mode = 0; mode < modes; ++mode) {
        std::array<std::uint32_t, 3> layout;
        if (std::fread(layout.data(), sizeof(layout[0]), layout.size(), f) != layout.size()
            || layout[0] != mode || layout[1] != examples || layout[2] != lengths[mode])
            return false;
        for (std::size_t n = 0; n < examples; ++n)
            for (std::size_t t = 0; t < lengths[mode]; ++t) {
                auto& frame = tape[i++];
                frame.mode = static_cast<std::uint8_t>(mode);
                frame.reset = t == 0;
                if (!detail::read_floats(f, frame.input) || !detail::read_floats(f, frame.reference)
                    || std::fread(&frame.mask, sizeof(frame.mask), 1, f) != 1)
                    return false;
            }
    }
    return std::fgetc(f) == EOF && !std::ferror(f);
}

template<Arm arm>
bool load(Trial<arm>& trial, const char* dir) {
    std::array<char, 4096> path;
    auto open = [&](const char* suffix) -> std::FILE* {
        const int len = std::snprintf(path.data(), path.size(), "%s/arm%u.%s", dir,
                                      static_cast<unsigned>(arm), suffix);
        return len > 0 && static_cast<std::size_t>(len) < path.size() ? std::fopen(path.data(), "rb") : nullptr;
    };
    std::FILE* weights = open("weights");
    if (!weights) return false;
    const bool ready = trial.runtime.load(weights);
    std::fclose(weights);
    if (!ready) return false;
    std::FILE* tape = open("tape");
    if (!tape) return false;
    const bool valid = load_tape(tape, trial.tape);
    std::fclose(tape);
    return valid;
}

bool instrument_test() {
    heap = {};
    counting = true;
    auto* c = __wrap_malloc(16);
    auto* cpp = ::operator new(16);
    __wrap_free(c);
    ::operator delete(cpp);
    counting = false;
    return heap.c_alloc == 1 && heap.c_free == 1 && heap.cpp_alloc == 1 && heap.cpp_free == 1;
}

template<Arm arm>
bool check(Trial<arm>& trial) {
    bool invalid_preserves = true;
    for (const auto& frame : trial.tape) {
        if (!frame.reset) {
            Vector invalid = frame.input;
            invalid[0] = std::numeric_limits<float>::infinity();
            invalid_preserves &= !trial.runtime.step(invalid).valid;
        }
        const auto tick = trial.runtime.step(frame.input, frame.reset);
        const auto mode = frame.mode;
        if (!tick.valid || tick.awake != frame.mask || std::popcount(tick.awake) != Runtime<arm>::active_columns)
            ++trial.mismatches[mode];
        for (std::size_t j = 0; j < width; ++j) {
            const float error = std::abs(tick.output[j] - frame.reference[j]);
            trial.max_error[mode] = std::max(trial.max_error[mode], error);
            if (!std::isfinite(error)) ++trial.mismatches[mode];
        }
    }
    return invalid_preserves;
}

template<Arm arm>
void timed_block(Trial<arm>& trial, std::size_t n = block) {
    float sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& frame = trial.tape[trial.sent % frames];
        const auto start = Clock::now();
        const auto tick = trial.runtime.step(frame.input, frame.reset);
        trial.times[trial.sent++] = ns(Clock::now() - start);
        sum += tick.output[i % width];
    }
    result_sink = sum;
}

template<Arm arm>
void long_run(Trial<arm>& trial) {
    float sum = 0;
    trial.runtime.reset();
    heap = {};
    const auto start = Clock::now();
    counting = true;
    for (std::size_t i = 0; i < allocation_ticks; ++i) {
        const auto& frame = trial.tape[i % frames];
        trial.long_resets += frame.reset;
        const auto tick = trial.runtime.step(frame.input, frame.reset);
        sum += tick.output[i % width];
    }
    counting = false;
    trial.long_seconds = ns(Clock::now() - start) * 1e-9;
    trial.counts = heap;
    result_sink = sum;
}

template<Arm arm>
double mean_us(const Trial<arm>& trial) {
    double elapsed_ns = 0;
    for (auto value : trial.times) elapsed_ns += static_cast<double>(value);
    return elapsed_ns / samples / 1000.;
}

template<Arm arm>
bool publish(const Trial<arm>& trial, bool invalid_ok) {
    const auto& c = trial.counts;
    auto sorted = trial.times;
    std::sort(sorted.begin(), sorted.end());
    auto us = [&](std::size_t rank) { return sorted[rank - 1] / 1000.; };
    const float max = *std::max_element(trial.max_error.begin(), trial.max_error.end());
    const bool pass = max < 1e-5f && invalid_ok && !(c.c_alloc || c.c_free || c.cpp_alloc || c.cpp_free)
        && std::all_of(trial.mismatches.begin(), trial.mismatches.end(), [](auto n) { return n == 0; });
    std::printf("{\"arm\":%u,\"active_per_tick\":%zu,\"static_bytes\":%zu,\"coefficient_bytes\":%zu,"
                "\"recurrent_bytes\":%zu,\"mean_us\":%.6f,\"p50_us\":%.6f,\"p95_us\":%.6f,"
                "\"p99_us\":%.6f,\"max_us\":%.6f,\"allocation_ticks\":%zu,\"runs_seconds\":%.6f,"
                "\"resets\":%zu,\"c_alloc\":%zu,\"c_free\":%zu,\"cpp_alloc\":%zu,\"cpp_free\":%zu,"
                "\"reference_ticks_per_mode\":[%u,%u,%u,%u],\"max_abs_per_mode\":[%.9g,%.9g,%.9g,%.9g],"
                "\"mask_or_numeric_mismatches\":[%u,%u,%u,%u],\"invalid_frame_guard\":%s,\"passed\":%s,"
                "\"raw_samples_ns\":[",
                static_cast<unsigned>(arm), Runtime<arm>::active_columns, sizeof(trial.runtime),
                Runtime<arm>::coefficient_bytes, Runtime<arm>::recurrent_bytes,
                mean_us(trial), us(samples / 2), us(samples * 95 / 100), us(samples * 99 / 100), us(samples),
                allocation_ticks, trial.long_seconds, trial.long_resets, c.c_alloc, c.c_free, c.cpp_alloc, c.cpp_free,
                lengths[0] * static_cast<unsigned>(examples), lengths[1] * static_cast<unsigned>(examples),
                lengths[2] * static_cast<unsigned>(examples), lengths[3] * static_cast<unsigned>(examples),
                trial.max_error[0], trial.max_error[1], trial.max_error[2], trial.max_error[3],
                trial.mismatches[0], trial.mismatches[1], trial.mismatches[2], trial.mismatches[3],
                invalid_ok ? "true" : "false", pass ? "true" : "false");
    for (std::size_t i = 0; i < trial.times.size(); ++i)
        std::printf("%s%llu", i == 0 ? "" : ",", static_cast<unsigned long long>(trial.times[i]));
    std::printf("]}");
    return pass;
}

int sys_value(const char* path) {
    std::FILE* f = std::fopen(path, "r");
    if (!f) return -1;
    int value;
    const int n = std::fscanf(f, "%d", &value);
    std::fclose(f);
    return n == 1 ? value : -1;
}

int cpu_frequency(int cpu) {
    char name[128];
    std::snprintf(name, sizeof(name), "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", cpu);
    return sys_value(name);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fputs("用法：scale16_bench <原生导出目录>\n", stderr);
        return 1;
    }
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) || CPU_COUNT(&set) != 1) {
        std::fputs("必须先用 taskset 绑到一个 CPU\n", stderr);
        return 1;
    }
    const int cpu = sched_getcpu();
    if (cpu < 0 || !CPU_ISSET(cpu, &set) || !instrument_test()
        || !load(dense4, argv[1]) || !load(sparse, argv[1]) || !load(dense16, argv[1])) {
        std::fputs("绑核、分配计数器或导出文件校验失败\n", stderr);
        return 2;
    }
    const auto d4_guard = check(dense4), s_guard = check(sparse), d16_guard = check(dense16);
    const int frequency_before = cpu_frequency(cpu);
    const int temp_before = sys_value("/sys/class/thermal/thermal_zone0/temp");
    std::uint64_t clock_ns = 0;
    for (int i = 0; i < 4096; ++i) {
        const auto now = Clock::now();
        clock_ns += ns(Clock::now() - now);
    }
    // Checking the full replay first warms code and data. Start each timing arm
    // at the same example boundary. Every pair appears in ABBA order.
    for (std::size_t repeat = 0; repeat < samples / (block * 2); ++repeat) {
        timed_block(dense16);
        timed_block(sparse);
        timed_block(dense4);
        timed_block(dense4);
        timed_block(sparse);
        timed_block(dense16);
    }
    long_run(dense4);
    long_run(sparse);
    long_run(dense16);
    utsname machine{};
    if (uname(&machine)) return 3;
    std::printf("{\"machine\":\"%s\",\"kernel\":\"%s\",\"compiler\":\"%s\",\"cpu\":%d,"
                "\"frequency_khz_before\":%d,\"frequency_khz_after\":%d,"
                "\"thermal_zone0_millic_before\":%d,\"thermal_zone0_millic_after\":%d,"
                "\"clock_overhead_mean_ns\":%.3f,\"samples_per_arm\":%zu,\"block_ticks\":%zu,"
                "\"allocation_instrument_positive_control\":true,\"dense16_over_top4_mean\":%.8f,\"arms\":[",
                machine.machine, machine.release, __VERSION__, cpu, frequency_before, cpu_frequency(cpu),
                temp_before, sys_value("/sys/class/thermal/thermal_zone0/temp"), clock_ns / 4096., samples, block,
                mean_us(dense16) / mean_us(sparse));
    const bool a = publish(dense4, d4_guard);
    std::printf(",");
    const bool b = publish(sparse, s_guard);
    std::printf(",");
    const bool c = publish(dense16, d16_guard);
    std::puts("]}");
    return a && b && c ? 0 : 4;
}
