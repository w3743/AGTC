#define main legacy_benchmark_main
#include "rk3588_bench.cpp"
#undef main

int main(int argc, char** argv) {
    try {
        check(argc >= 7, "usage: rk3588_speech_bench mode model cols width inner cpu [input] [output]");
        check(std::atoi(argv[3]) == 6 && std::atoi(argv[4]) == 72 && std::atoi(argv[5]) == 200,
              "expected the full-budget Speech geometry");
        const auto cpu = std::atoi(argv[6]);
        pin(cpu);
        run<neurograph::Runtime<6, 72, 200, 4, 18>>(argv[1], read(argv[2]), cpu, argc, argv);
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "%s\n", exc.what());
        return 1;
    }
}
