#define main archived_benchmark_main
#include "../neurograph_rk3588_edge/rk3588_bench.cpp"
#undef main

namespace {

using Graph = neurograph::Runtime<NG_CAPACITY, NG_WIDTH, NG_INNER, 4, NG_WIDTH / 4, true>;

class Motor {
public:
    using Vector = std::array<float, 8>;
    static constexpr std::size_t width = NG_WIDTH;

    bool load(std::span<const std::byte> model) noexcept {
        using neurograph::detail::Export;
        using neurograph::detail::Json;
        Export file;
        if (!file.parse(model) || !file.v4 || Json::member(file.header, "canonical_column") != "true" ||
            Json::member(file.header, "motor_encoder_skip") != "false" ||
            !graph_.load(model) || !file.array("motor.enc.weight", "<f4", {width, 8}, encoder_.data()) ||
            !file.array("motor.enc.bias", "<f4", {width}, encoder_bias_.data()) ||
            !file.array("motor.actor.weight", "<f4", {4, width}, actor_.data()) ||
            !file.array("motor.actor.bias", "<f4", {4}, bias_.data()) ||
            !file.array("motor.value.weight", "<f4", {1, width}, value_.data()) ||
            !file.array("motor.value.bias", "<f4", {1}, bias_.data() + 4)) return false;
        neurograph::detail::pack_linear<8>(encoder_.data(), width, 8);
        neurograph::detail::pack_linear<width>(actor_.data(), 4, width);
        return true;
    }

    auto step(const float* input, bool reset) noexcept {
        using neurograph::detail::linear;
        std::array<float, width> x{};
        linear(x.data(), encoder_.data(), input, width, 8, encoder_bias_.data());
        for (auto& value : x) value = std::tanh(value);
        const auto& y = graph_.step(x.data(), reset);
        std::array<float, 5> out{};
        linear(out.data(), actor_.data(), y.data(), 4, width, bias_.data());
        linear(out.data() + 4, value_.data(), y.data(), 1, width, bias_.data() + 4);
        return out;
    }

private:
    Graph graph_;
    std::array<float, width * 8> encoder_{};
    std::array<float, width> encoder_bias_{};
    std::array<float, width * 4> actor_{};
    std::array<float, width> value_{};
    std::array<float, 5> bias_{};
};

template<class R>
struct Frame {
    typename R::Vector input{};
    bool reset = false;
};

template<class R>
auto frames(const char* path) {
    const auto data = read(path);
    std::uint32_t count = 0;
    check(data.size() >= sizeof(count), "short replay header");
    std::memcpy(&count, data.data(), sizeof(count));
    constexpr std::size_t bytes = sizeof(typename R::Vector);
    check(count && data.size() == 4 + std::size_t(count) * (1 + bytes), "invalid replay size");
    std::vector<Frame<R>> input(count);
    const auto* row = data.data() + 4;
    for (auto& frame : input) {
        const auto flag = std::to_integer<unsigned>(*row++);
        check(flag <= 1, "invalid reset flag");
        frame.reset = flag != 0;
        std::memcpy(frame.input.data(), row, bytes);
        row += bytes;
    }
    check(input.front().reset, "replay must start with a reset");
    return input;
}

void allocation_probes() {
    cpp_calls = c_calls = 0;
    auditing = true;
    auto* p = ::operator new(19);
    ::operator delete(p);
    p = __wrap_malloc(15);
    std::free(p);
    auditing = false;
    check(cpp_calls == 1 && c_calls == 1, "allocator positive control failed");
}

template<class R>
void measure(R& runtime, std::string_view mode, const char* tape_path, const char* output, int cpu) {
    const auto input = frames<R>(tape_path);
    const auto tick = [&](std::size_t t) -> decltype(auto) {
        const auto& frame = input[t % input.size()];
        return runtime.step(frame.input.data(), frame.reset);
    };
    if (mode == "replay") {
        std::ofstream raw(output, std::ios::binary);
        for (std::size_t t = 0; t < input.size(); ++t) {
            const auto& result = tick(t);
            raw.write(reinterpret_cast<const char*>(result.data()), sizeof(result));
        }
        check(bool(raw), "cannot write replay output");
        return;
    }
    double checksum = 0.;
    if (mode == "heap") {
        allocation_probes();
        cpp_calls = c_calls = 0;
        auditing = true;
        for (std::size_t t = 0; t < heap_ticks; ++t) checksum += tick(t)[0];
        auditing = false;
        check(std::isfinite(checksum), "nonfinite heap audit output");
        std::printf("{\"ticks_per_api\":%zu,\"step_new\":%llu,\"step_c\":%llu,"
                    "\"positive_new\":1,\"positive_c\":1,\"checksum\":%.9g}\n", heap_ticks,
                    static_cast<unsigned long long>(cpp_calls), static_cast<unsigned long long>(c_calls), checksum);
        return;
    }
    check(mode == "timing", "unknown audit mode");
    std::array<std::uint64_t, timed_ticks> samples{};
    for (std::size_t t = 0; t < warm_ticks; ++t) checksum += tick(t)[0];
    const auto begin = Clock::now();
    const auto cpu_start = std::clock();
    for (std::size_t t = 0; t < timed_ticks; ++t) {
        const auto start = Clock::now();
        const auto& result = tick(t);
        samples[t] = ns(Clock::now() - start);
        checksum += result[0];
    }
    const auto wall_s = std::chrono::duration<double>(Clock::now() - begin).count();
    const auto cpu_s = static_cast<double>(std::clock() - cpu_start) / CLOCKS_PER_SEC;
    check(std::isfinite(checksum), "nonfinite timing output");
    std::ofstream raw(output, std::ios::binary);
    raw.write(reinterpret_cast<const char*>(samples.data()), sizeof(samples));
    check(bool(raw), "cannot write raw timing");
    std::sort(samples.begin(), samples.end());
    struct rusage usage{};
    check(getrusage(RUSAGE_SELF, &usage) == 0, "cannot read process usage");
    check(sched_getcpu() == cpu, "unexpected timing CPU");
    std::printf("{\"sizeof_bytes\":%zu,\"cpu\":%d,\"ticks\":%zu,\"warmup_ticks\":%zu,"
                "\"p50_us\":%.3f,\"p95_us\":%.3f,\"p99_us\":%.3f,\"max_us\":%.3f,"
                "\"peak_rss_kib\":%ld,\"process_cpu_s\":%.6f,\"loop_wall_s\":%.6f}\n",
                sizeof(R), cpu, timed_ticks, warm_ticks, samples[4999] / 1000., samples[9499] / 1000.,
                samples[9899] / 1000., samples.back() / 1000., usage.ru_maxrss, cpu_s, wall_s);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 6, "usage: native mode model cpu tape output");
        const int cpu = std::atoi(argv[3]);
        pin(cpu);
        const auto model = read(argv[2]);
        #if NG_CAPACITY == 2
        static Motor runtime;
        #else
        static Graph runtime;
        #endif
        check(runtime.load(model), "invalid NGV4FP32 export");
        measure(runtime, argv[1], argv[4], argv[5], cpu);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
