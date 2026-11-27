#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(__x86_64__)
#include <cpuid.h>
#include <x86intrin.h>
#endif
#elif defined(__linux__)
#include <sched.h>
#endif

namespace {
constexpr int F = 32, M = 16, D = 40, S = 8, C = 16, E = 509, X = 4;
constexpr int W = 35, I = 77, R = 8, N = 16, H = 3, Q = 3, B = 4;
constexpr float tolerance = 1e-4f;
using Clock = std::chrono::steady_clock;

template <int N> using Vec = std::array<float, N>;
template <int Rows, int Cols> using Mat = std::array<Vec<Cols>, Rows>;

template <class Type> void read(std::ifstream& file, Type& data) {
    file.read(reinterpret_cast<char*>(&data), sizeof(data));
    if (!file) throw std::runtime_error("Unexpected end in a native fixture");
}

template <class Type> void read(std::ifstream& file, std::vector<Type>& data) {
    file.read(reinterpret_cast<char*>(data.data()), sizeof(Type) * data.size());
    if (!file) throw std::runtime_error("Unexpected end in a native trace");
}

template <std::size_t N> float dot(const std::array<float, N>& a,
                                  const std::array<float, N>& b) {
    float sum = 0;
    for (std::size_t j = 0; j < N; ++j) sum += a[j] * b[j];
    return sum;
}

template <std::size_t Rows, std::size_t Cols> auto dense(
        const std::array<std::array<float, Cols>, Rows>& weights,
        const std::array<float, Cols>& input) {
    std::array<float, Rows> out;
    for (std::size_t row = 0; row < Rows; ++row) out[row] = dot(weights[row], input);
    return out;
}

template <std::size_t N> void add(std::array<float, N>& x, const std::array<float, N>& bias) {
    for (std::size_t k = 0; k < N; ++k) x[k] += bias[k];
}

template <std::size_t N> void rms(std::array<float, N>& x, const std::array<float, N>& scale) {
    const float factor = 1 / std::sqrt(dot(x, x) / N + 1e-5f);
    for (std::size_t k = 0; k < N; ++k) x[k] *= scale[k] * factor;
}

float sigmoid(float x) { return 1 / (1 + std::exp(-x)); }
float silu(float x) { return x * sigmoid(x); }

struct ColumnsWeights {
    alignas(64) std::array<Mat<F, 2 * D>, M> projection;
    Mat<M, 2 * D> bias;
    std::array<std::array<Mat<D, C>, M>, S> decoder;
    Mat<F, M> route_x, route_e;
    Vec<M> route_bias;
    Vec<F> predict_gain, predict_bias, write_x, write_e;
    Vec<2> write_energy;
    float write_bias;
    std::array<std::array<std::uint16_t, D + 1>, M> row;
    std::array<std::array<std::uint8_t, E>, M> index;
    Mat<M, E> edge;
    std::array<std::array<std::uint8_t, X>, M> cross_index;
    Mat<M, X> cross_edge;

    explicit ColumnsWeights(std::ifstream& stream) {
        read(stream, projection); read(stream, bias); read(stream, decoder);
        read(stream, route_x); read(stream, route_e); read(stream, route_bias);
        read(stream, predict_gain); read(stream, predict_bias);
        read(stream, write_x); read(stream, write_e); read(stream, write_energy); read(stream, write_bias);
        read(stream, row); read(stream, index); read(stream, edge);
        read(stream, cross_index); read(stream, cross_edge);
        for (int m = 0; m < M; ++m) {
            if (row[m].front() != 0 || row[m].back() != E || !std::is_sorted(row[m].begin(), row[m].end())
                || *std::max_element(index[m].begin(), index[m].end()) >= D
                || *std::max_element(cross_index[m].begin(), cross_index[m].end()) >= M)
                throw std::runtime_error("Invalid CSR support");
        }
    }
};

struct Columns {
    const ColumnsWeights& w;
    Vec<F> previous{};
    Mat<M, D> local{}, state{};
    std::array<int, 2> route{};

    float step(const Vec<F>& input) {
        Vec<F> error;
        for (int f = 0; f < F; ++f)
            error[f] = input[f] - (previous[f] * w.predict_gain[f] + w.predict_bias[f]);
        previous = input;
        const Vec<2> energy{dot(input, input), dot(error, error)};
        const float evidence = dot(input, w.write_x) + dot(error, w.write_e)
                               + dot(energy, w.write_energy) + w.write_bias;
        if (evidence <= 0) return 0;
        const float gate = 2 * sigmoid(evidence) - 1;
        Vec<M> scores = w.route_bias;
        for (int f = 0; f < F; ++f)
            for (int m = 0; m < M; ++m)
                scores[m] += input[f] * w.route_x[f][m] + error[f] * w.route_e[f][m];
        route[0] = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
        scores[route[0]] = -std::numeric_limits<float>::infinity();
        route[1] = int(std::max_element(scores.begin(), scores.end()) - scores.begin());

        Mat<2, D> next_local;
        for (int slot = 0; slot < 2; ++slot) {
            const int col = route[slot];
            auto value = w.bias[col];
            for (int f = 0; f < F; ++f)
                for (int j = 0; j < 2 * D; ++j)
                    value[j] += input[f] * w.projection[col][f][j];
            Vec<D> connected{};
            for (int e = 0; e < X; ++e) {
                const auto& src = local[w.cross_index[col][e]];
                for (int j = 0; j < D; ++j) connected[j] += src[j] * w.cross_edge[col][e];
            }
            for (int j = 0; j < D; ++j) {
                float inside = 0;
                for (int e = w.row[col][j]; e < w.row[col][j + 1]; ++e)
                    inside += local[col][w.index[col][e]] * w.edge[col][e];
                const float alpha = .995f * sigmoid(2.5f * value[j + D] + 1.4f) * gate;
                next_local[slot][j] = (1 - alpha) * local[col][j] + alpha * std::tanh(value[j]);
                const float write = std::tanh(value[j] + .45f * (inside + connected[j]));
                state[col][j] = (1 - alpha) * state[col][j] + alpha * write;
            }
        }
        for (int slot = 0; slot < 2; ++slot) local[route[slot]] = next_local[slot];
        return gate;
    }

    Vec<C> query(std::uint8_t stream) const {
        if (stream >= S) throw std::runtime_error("Invalid query index");
        Vec<C> logits{};
        for (int m = 0; m < M; ++m)
            for (int d = 0; d < D; ++d)
                for (int c = 0; c < C; ++c)
                    logits[c] += state[m][d] * w.decoder[stream][m][d][c];
        for (auto& logit : logits) logit *= .25f;
        return logits;
    }
};

struct MambaWeights {
    Mat<W, F> embed;
    Vec<W> embed_bias, embed_norm;
    Mat<I, W> input, gate;
    Mat<I, H + 1> conv;
    Vec<I> conv_bias;
    Mat<R + N, I> mix;
    Mat<N, I> readout;
    Mat<I, R> delta;
    Vec<I> delta_bias;
    Vec<N> bn, cn;
    Mat<I, N> rate, inv_rate;
    Vec<I> skip;
    Mat<W, I> output;
    Vec<W> head_norm;
    Mat<C, W> head;
    Vec<C> head_bias;
    Vec<F> write;
    float write_bias, energy;

    explicit MambaWeights(std::ifstream& stream) {
        read(stream, embed); read(stream, embed_bias); read(stream, embed_norm);
        read(stream, input); read(stream, gate); read(stream, conv); read(stream, conv_bias);
        read(stream, mix); read(stream, readout); read(stream, delta); read(stream, delta_bias);
        read(stream, bn); read(stream, cn); read(stream, rate); read(stream, skip);
        read(stream, output); read(stream, head_norm); read(stream, head); read(stream, head_bias);
        read(stream, write); read(stream, write_bias); read(stream, energy);
        for (int j = 0; j < I; ++j)
            for (int n = 0; n < N; ++n) {
                rate[j][n] = std::exp(std::clamp(rate[j][n], std::log(.01f), std::log(4.f)));
                inv_rate[j][n] = 1 / rate[j][n];
            }
    }
};

struct Mamba {
    const MambaWeights& w;
    Mat<H, I> history{};
    Mat<I, N> state{};

    Vec<W> embed(const Vec<F>& v) const {
        auto x = dense(w.embed, v);
        add(x, w.embed_bias);
        return x;
    }

    Vec<I> filtered(const Vec<I>& raw) const {
        Vec<I> u;
        for (int j = 0; j < I; ++j) {
            float sum = w.conv_bias[j] + raw[j] * w.conv[j][H];
            for (int h = 0; h < H; ++h) sum += history[h][j] * w.conv[j][h];
            u[j] = silu(sum);
        }
        return u;
    }

    float dt_bias(const Vec<F>& v) const {
        const float logit = dot(v, w.write) + w.energy * dot(v, v) + w.write_bias;
        return -1.3f + 4.5f * std::max(0.f, 2 * sigmoid(logit) - 1);
    }

    template <bool Advance> Vec<I> recurrence(const Vec<I>& u, float offset) {
        const auto mixed = dense(w.mix, u);
        Vec<R> tau;
        Vec<N> b;
        std::copy_n(mixed.begin(), R, tau.begin());
        std::copy_n(mixed.begin() + R, N, b.begin());
        rms(b, w.bn);
        auto delta = dense(w.delta, tau);
        Vec<N> c{};
        Vec<I> result{};
        if constexpr (!Advance) {
            c = dense(w.readout, u);
            rms(c, w.cn);
        }
        for (int j = 0; j < I; ++j) {
            const float dt = std::clamp(std::log1p(std::exp(delta[j] + w.delta_bias[j] + offset)),
                                        .00005f, .22f);
            float sum = 0;
            for (int n = 0; n < N; ++n) {
                const float lost = -std::expm1(-dt * w.rate[j][n]);
                const float drive = lost * w.inv_rate[j][n] * b[n] * u[j];
                const float next = (1 - lost) * state[j][n] + drive;
                if constexpr (Advance) state[j][n] = next;
                else sum += next * c[n];
            }
            if constexpr (!Advance) result[j] = sum + w.skip[j] * u[j];
        }
        return result;
    }

    void step(const Vec<F>& v) {
        auto norm = embed(v);
        rms(norm, w.embed_norm);
        const auto raw = dense(w.input, norm);
        recurrence<true>(filtered(raw), dt_bias(v));
        std::rotate(history.begin(), history.begin() + 1, history.end());
        history.back() = raw;
    }

    Vec<C> query(std::uint8_t stream) {
        if (stream >= S) throw std::runtime_error("Invalid query index");
        Vec<F> v{};
        v[stream] = 1;
        auto x = embed(v);
        auto norm = x;
        rms(norm, w.embed_norm);
        const auto raw = dense(w.input, norm);
        auto result = recurrence<false>(filtered(raw), dt_bias(v));
        const auto gate = dense(w.gate, norm);
        for (int j = 0; j < I; ++j) result[j] *= silu(gate[j]);
        add(x, dense(w.output, result));
        rms(x, w.head_norm);
        auto logits = dense(w.head, x);
        add(logits, w.head_bias);
        return logits;
    }
};

struct Trace {
    std::vector<Vec<F>> input;
    std::array<std::uint8_t, Q> asks;
    std::vector<std::uint8_t> event;
    std::vector<Mat<M, D>> columns, local;
    std::vector<std::array<std::uint8_t, 2>> route;
    std::vector<float> gate;
    Mat<Q, C> columns_query;
    std::vector<Mat<I, N>> mamba;
    Mat<Q, C> mamba_query;

    Trace(std::ifstream& stream, int length)
        : input(length), event(length), columns(length), local(length), route(length),
          gate(length), mamba(length) {
        read(stream, input); read(stream, asks); read(stream, event);
        read(stream, columns); read(stream, local); read(stream, route); read(stream, gate);
        read(stream, columns_query); read(stream, mamba); read(stream, mamba_query);
    }
};

template <class Array> void check(const Array& a, const Array& b, float& max_error) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        if constexpr (std::is_same_v<typename Array::value_type, float>) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
                throw std::runtime_error("Nonfinite native value");
            max_error = std::max(max_error, std::abs(a[i] - b[i]));
        } else {
            check(a[i], b[i], max_error);
        }
    }
}

struct Error {
    float columns{}, local{}, columns_logits{}, gate{}, mamba{}, mamba_logits{};
    int routes{}, active{}, predictions{}, compared{}, gates_equal{}, frames{};
};

Error verify(const std::vector<Trace>& traces, const ColumnsWeights& cw, const MambaWeights& mw) {
    Error e;
    for (const auto& t : traces) {
        Columns columns{cw};
        Mamba mamba{mw};
        for (std::size_t j = 0; j < t.input.size(); ++j) {
            const float gate = columns.step(t.input[j]);
            mamba.step(t.input[j]);
            check(columns.state, t.columns[j], e.columns);
            check(columns.local, t.local[j], e.local);
            check(mamba.state, t.mamba[j], e.mamba);
            e.gate = std::max(e.gate, std::abs(gate - t.gate[j]));
            e.gates_equal += (gate > 0) == (t.gate[j] > 0);
            ++e.frames;
            if (t.gate[j] > 0) {
                ++e.active;
                const auto [a, b] = columns.route;
                const auto [x, y] = t.route[j];
                e.routes += (a == x && b == y) || (b == x && a == y);
            }
        }
        const auto argmax = [](const auto& row) {
            return std::max_element(row.begin(), row.end()) - row.begin();
        };
        for (int q = 0; q < Q; ++q) {
            const auto a = columns.query(t.asks[q]);
            const auto b = mamba.query(t.asks[q]);
            check(a, t.columns_query[q], e.columns_logits);
            check(b, t.mamba_query[q], e.mamba_logits);
            e.predictions += (argmax(a) == argmax(t.columns_query[q]))
                             + (argmax(b) == argmax(t.mamba_query[q]));
            e.compared += 2;
        }
    }
    return e;
}

class Timer {
public:
#if defined(_WIN32) && defined(__x86_64__)
    static constexpr const char* source = "invariant_tsc";
    using Tick = std::uint64_t;

    Timer() {
        unsigned a, b, c, d;
        if (!__get_cpuid(0x80000001, &a, &b, &c, &d) || !(d & (1u << 27))
            || !__get_cpuid(0x80000007, &a, &b, &c, &d) || !(d & (1u << 8)))
            throw std::runtime_error("RDTSCP and an invariant TSC are required on Windows x86-64");
        std::array<double, 3> calibration;
        for (auto& sample : calibration) {
            const auto wall = Clock::now();
            const auto start = stamp();
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
            const auto finish = stamp();
            sample = std::chrono::duration<double, std::micro>(Clock::now() - wall).count()
                     / double(finish - start);
        }
        std::sort(calibration.begin(), calibration.end());
        usec_per_tick = calibration[1];
        calibration_spread = (calibration[2] - calibration[0]) / usec_per_tick;
        if (calibration_spread > .01)
            throw std::runtime_error("Unstable TSC calibration");
    }

    static Tick stamp() {
        unsigned aux;
        _mm_lfence();
        const auto value = __rdtscp(&aux);
        _mm_lfence();
        return value;
    }

    double elapsed(Tick begin) const { return (stamp() - begin) * usec_per_tick; }
    double reference_hz() const { return 1e6 / usec_per_tick; }
    double spread() const { return calibration_spread; }

private:
    double usec_per_tick, calibration_spread;
#else
    static constexpr const char* source = "steady_clock";
    using Tick = Clock::time_point;
    static Tick stamp() { return Clock::now(); }
    double elapsed(Tick begin) const {
        return std::chrono::duration<double, std::micro>(stamp() - begin).count();
    }
    double reference_hz() const { return double(Clock::period::den) / Clock::period::num; }
    double spread() const { return 0; }
#endif
};

unsigned current_cpu() {
#ifdef _WIN32
    return GetCurrentProcessorNumber();
#elif defined(__linux__)
    return unsigned(sched_getcpu());
#else
    return 0;
#endif
}

bool pin(unsigned cpu) {
#ifdef _WIN32
    if (cpu >= sizeof(DWORD_PTR) * 8) return false;
    return SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu) != 0;
#elif defined(__linux__)
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    CPU_SET(cpu, &cpus);
    return sched_setaffinity(0, sizeof(cpus), &cpus) == 0;
#else
    return false;
#endif
}

struct Samples {
    std::vector<double> step, query;
    std::vector<std::uint8_t> write;
};

volatile float checksum = 0;

template <class Model, class Weights>
void time_run(const Trace& trace, const Weights& weights, Samples& samples, const Timer& timer) {
    Model model{weights};
    for (const auto& input : trace.input) {
        const auto begin = timer.stamp();
        if constexpr (std::is_same_v<Model, Columns>) {
            const float gate = model.step(input);
            const double time = timer.elapsed(begin);
            samples.step.push_back(time);
            samples.write.push_back(gate > 0);
        } else {
            model.step(input);
            samples.step.push_back(timer.elapsed(begin));
        }
    }
    for (const auto ask : trace.asks) {
        const auto begin = timer.stamp();
        const auto logits = model.query(ask);
        samples.query.push_back(timer.elapsed(begin));
        checksum = checksum + logits[0];
    }
}

void write_timing(std::ostream& out, const Samples& s, const Trace& trace, int repeat, int episode,
                  const char* model) {
    for (std::size_t t = 0; t < s.step.size(); ++t) {
        const int writing = s.write.empty() ? int(trace.gate[t] > 0) : int(s.write[t]);
        out << model << ',' << repeat << ',' << episode << ',' << t << ','
            << int(trace.event[t]) << ',' << writing << ',' << s.step[t] << '\n';
    }
    for (std::size_t q = 0; q < s.query.size(); ++q)
        out << model << ',' << repeat << ',' << episode << ",-1,-1,-1," << s.query[q] << '\n';
}

int run(const std::filesystem::path& weight, const std::filesystem::path& fixture,
        const std::filesystem::path& output, int repetitions, unsigned cpu) {
    const bool pinned = pin(cpu);
    std::ifstream weights(weight, std::ios::binary);
    std::uint32_t magic;
    read(weights, magic);
    if (magic != 0x34574D53) throw std::runtime_error("Wrong weights format");
    const ColumnsWeights columns(weights);
    const MambaWeights mamba(weights);
    if (weights.peek() != EOF) throw std::runtime_error("Trailing bytes in weights");
    std::ifstream trace(fixture, std::ios::binary);
    std::array<std::uint32_t, 4> header;
    read(trace, header);
    const auto [kind, length, episodes, queries] = header;
    if (kind != 0x34544D53 || (length != 512 && length != 1024) || episodes != B || queries != Q)
        throw std::runtime_error("Wrong trace format");
    std::vector<Trace> cases;
    for (unsigned i = 0; i < episodes; ++i) cases.emplace_back(trace, length);
    if (trace.peek() != EOF) throw std::runtime_error("Trailing bytes in trace");
    const auto e = verify(cases, columns, mamba);
    std::cout << std::setprecision(9)
              << "{\"length\":" << length << ",\"core\":" << cpu << ",\"pinned\":"
              << (pinned ? "true" : "false") << ",\"end_core\":" << current_cpu()
              << ",\"columns_state_max\":" << e.columns << ",\"columns_local_max\":" << e.local
              << ",\"columns_logits_max\":" << e.columns_logits << ",\"gate_max\":" << e.gate
              << ",\"mamba_state_max\":" << e.mamba << ",\"mamba_logits_max\":" << e.mamba_logits
              << ",\"active_routes_equal\":" << e.routes << ",\"active_routes\":" << e.active
              << ",\"gate_decisions_equal\":" << e.gates_equal << ",\"frames\":" << e.frames
              << ",\"predictions_equal\":" << e.predictions << ",\"predictions\":" << e.compared
              << ",\"episodes\":" << episodes << ",\"repetitions\":" << repetitions;
    const bool passed = std::max({e.columns, e.local, e.columns_logits, e.gate, e.mamba,
                                  e.mamba_logits}) < tolerance
                        && e.routes == e.active && e.predictions == e.compared && e.gates_equal == e.frames;
    std::cout << ",\"passed\":" << (passed ? "true" : "false");
    if (!passed) {
        std::cout << "}\n";
        return 2;
    }
    const Timer timer;
    std::vector<double> clock;
    for (int i = 0; i < 8192; ++i) {
        const auto begin = timer.stamp();
        clock.push_back(timer.elapsed(begin));
    }
    std::sort(clock.begin(), clock.end());
    std::cout << ",\"clock_p50_us\":" << clock[clock.size() / 2]
              << ",\"clock_source\":\"" << Timer::source << "\""
              << ",\"clock_reference_hz\":" << timer.reference_hz()
              << ",\"clock_calibration_spread\":" << timer.spread() << "}\n";
    std::ofstream samples(output);
    if (!samples) throw std::runtime_error("Cannot create timing output");
    samples << "model,repeat,episode,step,event,write,microseconds\n"
            << std::fixed << std::setprecision(6);
    Samples a, b;
    for (int i = 0; i < 2; ++i) {
        time_run<Columns>(cases[i], columns, a, timer);
        time_run<Mamba>(cases[i], mamba, b, timer);
    }
    for (int rep = 0; rep < repetitions; ++rep)
        for (unsigned ep = 0; ep < episodes; ++ep) {
            a.step.clear(); a.query.clear(); a.write.clear();
            b.step.clear(); b.query.clear();
            if ((rep + ep) % 2 == 0) {
                time_run<Columns>(cases[ep], columns, a, timer);
                time_run<Mamba>(cases[ep], mamba, b, timer);
            } else {
                time_run<Mamba>(cases[ep], mamba, b, timer);
                time_run<Columns>(cases[ep], columns, a, timer);
            }
            write_timing(samples, a, cases[ep], rep, ep, "columns");
            write_timing(samples, b, cases[ep], rep, ep, "mamba");
        }
    return samples ? 0 : 3;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5 && argc != 6)
            throw std::runtime_error("Usage: bench weights.bin fixture.bin timings.csv repetitions [logical_cpu]");
        const int repetitions = std::stoi(argv[4]);
        const unsigned cpu = argc == 6 ? std::stoul(argv[5]) : current_cpu();
        if (repetitions < 1) throw std::runtime_error("Expected a positive repetition count");
        return run(argv[1], argv[2], argv[3], repetitions, cpu);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
