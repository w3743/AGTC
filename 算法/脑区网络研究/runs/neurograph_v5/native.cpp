#define main archived_benchmark_main
#include "../neurograph_rk3588_edge/rk3588_bench.cpp"
#undef main

int main(int argc, char** argv) {
    try {
        check(argc >= 4, "usage: native mode model cpu [input output]");
        const std::string_view mode = argv[1];
        const int cpu = std::atoi(argv[3]);
        pin(cpu);
        const auto model = read(argv[2]);
        static neurograph::Runtime<6, NG_WIDTH, NG_INNER, 4, NG_WIDTH / 4> runtime;
        check(runtime.load(model), "invalid NGV4FP32 export");
        if (mode == "replay" && argc == 6)
            parity(runtime, argv[4], argv[5]);
        else if (mode == "timing" && argc == 5)
            timing(runtime, cpu, argv[4]);
        else if (mode == "heap" && argc == 4)
            heap_audit(runtime);
        else
            check(false, "invalid benchmark mode or arguments");
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "%s\n", exc.what());
        return 1;
    }
}
