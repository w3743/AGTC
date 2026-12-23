#define main archived_benchmark_main
#include "../neurograph_rk3588_edge/rk3588_bench.cpp"
#undef main

namespace {

template<class R>
void run_graph(std::string_view mode, std::span<const std::byte> model, int cpu, int argc, char** argv) {
    static R runtime;
    const bool loaded = runtime.load(model);
    if (mode == "reject") {
        check(!loaded && !runtime.valid() && runtime.width() == 0, "invalid export accepted");
        return;
    }
    check(loaded, "bad NGV4FP32 model or incompatible geometry");
    if (mode == "replay" && argc == 9) parity(runtime, argv[7], argv[8]);
    else if (mode == "timing" && argc == 8) timing(runtime, cpu, argv[7]);
    else if (mode == "heap" && argc == 7) heap_audit(runtime);
    else check(false, "invalid backbone benchmark mode or arguments");
}

template<std::size_t Width, std::size_t Inner>
class Motor {
public:
    using Vector = std::array<float, 8>;

    bool load(std::span<const std::byte> model) noexcept {
        using neurograph::detail::Export;
        using neurograph::detail::Json;
        Export file;
        if (!file.parse(model) || !file.v4 || !graph_.load(model)) return false;
        const auto skip = Json::member(file.header, "motor_encoder_skip");
        if (skip != "true" && skip != "false") return false;
        encoder_skip_ = skip == "true";
        if (!file.array("motor.enc.weight", "<f4", {Width, 8}, encoder_.data()) ||
            !file.array("motor.enc.bias", "<f4", {Width}, encoder_bias_.data()) ||
            !file.array("motor.actor.weight", "<f4", {4, Width}, actor_.data()) ||
            !file.array("motor.actor.bias", "<f4", {4}, bias_.data()) ||
            !file.array("motor.value.weight", "<f4", {1, Width}, value_.data()) ||
            !file.array("motor.value.bias", "<f4", {1}, bias_.data() + 4)) return false;
        neurograph::detail::pack_linear<8>(encoder_.data(), Width, 8);
        neurograph::detail::pack_linear<Width>(actor_.data(), 4, Width);
        return true;
    }

    auto step(const float* input, bool reset = false) noexcept {
        using neurograph::detail::linear;
        std::array<float, Width> x{};
        linear(x.data(), encoder_.data(), input, Width, 8, encoder_bias_.data());
        for (auto& value : x) value = std::tanh(value);
        const auto& y = graph_.step(x.data(), reset);
        for (std::size_t i = 0; i < Width; ++i) x[i] = encoder_skip_ ? x[i] + y[i] : y[i];
        std::array<float, 5> output{};
        linear(output.data(), actor_.data(), x.data(), 4, Width, bias_.data());
        linear(output.data() + 4, value_.data(), x.data(), 1, Width, bias_.data() + 4);
        return output;
    }

    std::size_t width() const noexcept { return 5; }
    auto last_cost() const noexcept { return total_cost(graph_.last_cost()); }
    auto structural_cost() const noexcept { return total_cost(graph_.structural_cost()); }

private:
    static auto total_cost(auto cost) noexcept {
        cost.total_macs += Width * 13;
        return cost;
    }

    neurograph::Runtime<2, Width, Inner, 4, Width / 4> graph_;
    std::array<float, Width * 8> encoder_{};
    std::array<float, Width> encoder_bias_{};
    std::array<float, Width * 4> actor_{};
    std::array<float, Width> value_{};
    std::array<float, 5> bias_{};
    bool encoder_skip_ = false;
};

template<class R>
void motor_replay(R& motor, const char* input, const char* output) {
    const auto data = read(input);
    using Vector = typename R::Vector;
    constexpr std::size_t stride = sizeof(Vector) + 1;
    std::uint32_t ticks = 0;
    check(data.size() >= sizeof(ticks), "short motor replay header");
    std::memcpy(&ticks, data.data(), sizeof(ticks));
    check(ticks > 0 && data.size() == 4 + ticks * stride, "motor replay length mismatch");
    std::ofstream result(output, std::ios::binary);
    const auto* row = data.data() + 4;
    for (std::size_t t = 0; t < ticks; ++t, row += stride) {
        const auto reset = std::to_integer<unsigned>(*row);
        check(reset <= 1, "bad reset flag");
        Vector x{};
        std::memcpy(x.data(), row + 1, sizeof(x));
        const auto y = motor.step(x.data(), reset != 0);
        result.write(reinterpret_cast<const char*>(y.data()), sizeof(y));
    }
    check(bool(result), "cannot write motor replay output");
}

void motor_heap(auto& runtime) {
    using R = std::remove_reference_t<decltype(runtime)>;
    const auto inputs = tape<R>();
    cpp_calls = c_calls = 0;
    double sum = 0.;
    auditing = true;
    for (std::size_t t = 0; t < heap_ticks; ++t)
        sum += runtime.step(inputs[t % tape_length].data(), t % 10001 == 0)[t % runtime.width()];
    auditing = false;
    check(std::isfinite(sum), "nonfinite motor audit output");
    std::printf("{\"ticks_per_api\":%zu,\"step_new\":%llu,\"step_c\":%llu,\"checksum\":%.9g}\n",
                heap_ticks, static_cast<unsigned long long>(cpp_calls),
                static_cast<unsigned long long>(c_calls), sum);
}

} // namespace

int main(int argc, char** argv) {
    try {
        check(argc >= 7, "usage: ngv4_rk3588_bench mode model cols width inner cpu [paths]");
        const auto c = std::atoi(argv[3]);
        const auto w = std::atoi(argv[4]);
        const auto f = std::atoi(argv[5]);
        const auto cpu = std::atoi(argv[6]);
        pin(cpu);
        const auto model = read(argv[2]);
        const std::string_view mode = argv[1];
        if (c == 2 && w == 48 && f == 120 && mode.starts_with("motor-")) {
            static Motor<48, 120> motor;
            check(motor.load(model), "invalid NGV4FP32 MotorCore export");
            if (mode == "motor-replay" && argc == 9) motor_replay(motor, argv[7], argv[8]);
            else if (mode == "motor-timing" && argc == 8) timing(motor, cpu, argv[7]);
            else if (mode == "motor-heap" && argc == 7) motor_heap(motor);
            else check(false, "invalid motor benchmark mode or arguments");
        } else if (c == 2 && w == 48 && f == 120) {
            run_graph<neurograph::Runtime<2, 48, 120, 4, 12>>(mode, model, cpu, argc, argv);
        } else if (c == 6 && w == 48 && f == 96) {
            run_graph<neurograph::Runtime<6, 48, 96, 4, 12>>(mode, model, cpu, argc, argv);
        } else if (c == 6 && w == 64 && f == 128) {
            run_graph<neurograph::Runtime<6, 64, 128, 4, 16>>(mode, model, cpu, argc, argv);
        } else if (c == 6 && w == 88 && f == 136) {
            run_graph<neurograph::Runtime<6, 88, 136, 4, 22>>(mode, model, cpu, argc, argv);
        } else if (c == 6 && w == 56 && f == 88) {
            run_graph<neurograph::Runtime<6, 56, 88, 4, 14>>(mode, model, cpu, argc, argv);
        } else {
            check(false, "unsupported NGV4FP32 geometry");
        }
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "%s\n", exc.what());
        return 1;
    }
}
