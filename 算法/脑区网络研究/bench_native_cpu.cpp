// Standalone B=1 benchmark. See export_native_input in brain_audit.py.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t steps = 256;
constexpr std::size_t obs_size = 50;
constexpr std::array<std::size_t, 4> modalities{32, 8, 6, 4};
constexpr std::size_t router_width = 64;
constexpr std::size_t world_size = 16;
constexpr std::size_t warmups = 10;
using Floats = std::vector<float>;

void read_bytes(std::istream& in, char* data, std::size_t size) {
    if (!in.read(data, static_cast<std::streamsize>(size))) {
        throw std::runtime_error("truncated input");
    }
}

Floats read_floats(std::istream& in, std::size_t count) {
    Floats values(count);
    read_bytes(in, reinterpret_cast<char*>(values.data()), count * sizeof(float));
    return values;
}

float dot(const float* a, const float* b, std::size_t count) {
    // Independent accumulators expose SIMD without requiring fast-math.
    std::array<float, 4> sums{};
    std::size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        for (std::size_t lane = 0; lane < 4; ++lane) {
            sums[lane] += a[i + lane] * b[i + lane];
        }
    }
    float result = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for (; i < count; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

void linear(const float* weight, const float* bias, const float* input,
            float* output, std::size_t inputs, std::size_t outputs) {
    for (std::size_t i = 0; i < outputs; ++i) {
        output[i] = dot(weight + i * inputs, input, inputs) + (bias ? bias[i] : 0.0f);
    }
}

void linear_split(const float* weight, const float* bias, const float* first,
                  std::size_t split, const float* second, std::size_t inputs,
                  float* output, std::size_t outputs) {
    for (std::size_t i = 0; i < outputs; ++i) {
        const float* row = weight + i * inputs;
        output[i] = dot(row, first, split) + dot(row + split, second, inputs - split)
            + (bias ? bias[i] : 0.0f);
    }
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void normalize(float* values, std::size_t count) {
    const float norm = std::max(std::sqrt(dot(values, values, count)), 1e-6f);
    for (std::size_t i = 0; i < count; ++i) {
        values[i] /= norm;
    }
}

struct Linear {
    std::size_t inputs, outputs;
    Floats weight, bias;

    Linear(std::istream& in, std::size_t inputs, std::size_t outputs)
        : inputs(inputs), outputs(outputs), weight(read_floats(in, inputs * outputs)),
          bias(read_floats(in, outputs)) {}

    void operator()(const float* input, float* output) const {
        linear(weight.data(), bias.data(), input, output, inputs, outputs);
    }
};

struct RoutingOptions {
    float message_scale;
    std::size_t k_min, k_max;
    bool adaptive, global_mod;
};

struct Policy {
    std::array<Linear, 4> encoders;
    Linear action_head, world_head;
    Floats encoded, h;
    std::array<float, 3> action{};
    std::array<float, world_size> world{};
    std::size_t awake_count = 0;

    Policy(std::istream& in, std::size_t mod, std::size_t hidden)
        : encoders{Linear(in, modalities[0], mod), Linear(in, modalities[1], mod),
                   Linear(in, modalities[2], mod), Linear(in, modalities[3], mod)},
          action_head(in, hidden, 3), world_head(in, hidden, world_size),
          encoded(mod * modalities.size()), h(hidden) {}

    void encode(const float* obs) {
        std::size_t offset = 0;
        float* out = encoded.data();
        for (const Linear& encoder : encoders) {
            encoder(obs + offset, out);
            for (std::size_t j = 0; j < encoder.outputs; ++j) {
                out[j] = std::max(out[j], 0.0f);
            }
            offset += encoder.inputs;
            out += encoder.outputs;
        }
    }

    void heads(const float* features) {
        action_head(features, action.data());
        world_head(features, world.data());
        for (float& value : action) {
            value = std::tanh(value);
        }
    }

    void write_outputs(std::ostream& out) const {
        write(out, action);
        write(out, world);
        write(out, h);
    }

    float output_checksum() const {
        return std::accumulate(world.begin(), world.end(),
                               std::accumulate(action.begin(), action.end(), 0.0f));
    }

    template<class Range>
    static void write(std::ostream& out, const Range& values) {
        out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    }
};

struct DenseGRU : Policy {
    Linear input_gates, hidden_gates;
    Floats input_gate, hidden_gate;

    DenseGRU(std::istream& in, std::size_t mod, std::size_t hidden)
        : Policy(in, mod, hidden), input_gates(in, encoded.size(), 3 * hidden),
          hidden_gates(in, hidden, 3 * hidden), input_gate(3 * hidden), hidden_gate(3 * hidden) {}

    void reset() { std::fill(h.begin(), h.end(), 0.0f); }

    void step(const float* obs) {
        encode(obs);
        input_gates(encoded.data(), input_gate.data());
        hidden_gates(h.data(), hidden_gate.data());
        const std::size_t n = h.size();
        for (std::size_t i = 0; i < n; ++i) {
            const float r = sigmoid(input_gate[i] + hidden_gate[i]);
            const float z = sigmoid(input_gate[n + i] + hidden_gate[n + i]);
            const float candidate = std::tanh(input_gate[2 * n + i] + r * hidden_gate[2 * n + i]);
            h[i] = candidate + z * (h[i] - candidate);
        }
        heads(h.data());
    }
};

struct InputEMA {
    Floats rho, mix, state;

    InputEMA(std::istream& in, std::size_t size)
        : rho(read_floats(in, size)), mix(read_floats(in, size)), state(size) {
        for (float& value : rho) {
            value = sigmoid(value);
        }
    }

    void apply(Floats& encoded) {
        for (std::size_t i = 0; i < state.size(); ++i) {
            state[i] = rho[i] * state[i] + (1.0f - rho[i]) * encoded[i];
            encoded[i] += mix[i] * state[i];
        }
    }
};

struct FastWeights {
    const std::size_t width, projected_size;
    Floats input_weights, input_bias, output_weights, state;
    Floats projected, read, context;

    FastWeights(std::istream& in, std::size_t M, std::size_t d, std::size_t width)
        : width(width), projected_size(3 * width + 2),
          input_weights(read_floats(in, M * projected_size * 2 * d)),
          input_bias(read_floats(in, M * projected_size)),
          output_weights(read_floats(in, M * d * width)), state(M * width * width),
          projected(projected_size), read(width), context(d) {}

    void apply(std::size_t module, const float* x, const float* previous, float* c,
               float delta_beta, float delta_lam) {
        const std::size_t d = context.size();
        linear_split(input_weights.data() + module * projected_size * 2 * d,
                     input_bias.data() + module * projected_size,
                     x, d, previous, 2 * d, projected.data(), projected_size);
        float* k = projected.data();
        const float* v = k + width;
        float* q = k + 2 * width;
        normalize(k, width);
        normalize(q, width);
        const float beta = sigmoid(projected[3 * width] + delta_beta);
        const float lambda = sigmoid(projected[3 * width + 1] + delta_lam);
        float* matrix = state.data() + module * width * width;
        for (std::size_t i = 0; i < width; ++i) {
            float* row = matrix + i * width;
            const float residual = std::tanh(v[i]) - dot(row, k, width);
            for (std::size_t j = 0; j < width; ++j) {
                row[j] = std::clamp(lambda * row[j] + beta * (residual * k[j]), -4.0f, 4.0f);
            }
            read[i] = dot(row, q, width);
        }
        linear(output_weights.data() + module * d * width, nullptr, read.data(),
               context.data(), width, d);
        for (std::size_t i = 0; i < d; ++i) {
            c[i] += context[i];
        }
    }
};

std::array<float, world_size> prediction_error(const std::array<float, world_size>& prev,
                                               const float* obs) {
    // next_observation_target takes lidar, proprio, and context fields 0 and 3.
    constexpr std::size_t lidar_start = modalities[0];
    constexpr std::size_t context_start = lidar_start + modalities[1] + modalities[2];
    std::array<float, world_size> error;
    for (std::size_t i = 0; i < error.size(); ++i) {
        const std::size_t index = i == error.size() - 1 ? context_start + 3 : lidar_start + i;
        error[i] = std::clamp(prev[i] - obs[index], -3.0f, 3.0f);
    }
    return error;
}

struct PredictionError {
    Linear router, projection;
    std::array<float, world_size> error{};
    Floats input_delta, score_delta;

    PredictionError(std::istream& in, std::size_t M, std::size_t sensory_size)
        : router(in, world_size, M), projection(in, world_size, sensory_size),
          input_delta(sensory_size), score_delta(M) {}

    void apply(const std::array<float, world_size>& prev, const float* obs, Floats& encoded) {
        error = prediction_error(prev, obs);
        projection(error.data(), input_delta.data());
        router(error.data(), score_delta.data());
        for (std::size_t i = 0; i < encoded.size(); ++i) {
            encoded[i] += input_delta[i];
        }
    }
};

template<bool Stateful, bool UseFastWeights = false>
struct FreeTopoCAN : Policy {
    const std::size_t M, d, K, r, mod, sensory_size;
    const RoutingOptions routing;
    Linear router_in, router_out;
    Floats E, A, R, alpha, P, W_q, W_k, U, W_cell, b_cell, V;
    Floats m, keys, scores, probs, awake, sensory, cell_input;
    Floats query, packed, cell, features;
    std::array<float, router_width> routed{};
    std::vector<std::size_t> route;
    std::optional<InputEMA> ema;
    std::optional<FastWeights> fast_weights;
    std::optional<PredictionError> pred_error;
    std::optional<Linear> global_mod;
    Floats modulation;
    bool has_prev_pred = false;
    float route_threshold = 0.0f;

    FreeTopoCAN(std::istream& in, std::size_t mod, std::size_t M,
                std::size_t d, std::size_t K, std::size_t r,
                bool use_ema, bool use_pred_error, std::size_t fwp_dim, RoutingOptions routing)
        : Policy(in, mod, M * d), M(M), d(d), K(K), r(r), mod(mod),
          sensory_size(encoded.size()), routing(routing),
          router_in(in, sensory_size + M * r, router_width), router_out(in, router_width, M),
          E(read_floats(in, 4 * M)), A(read_floats(in, M * M)), R(read_floats(in, M)),
          alpha(read_floats(in, M)), P(read_floats(in, M * d * sensory_size)),
          W_q(read_floats(in, M * r * 2 * d)), W_k(read_floats(in, M * r * r)),
          U(read_floats(in, M * d * r)), W_cell(read_floats(in, M * 2 * d * 3 * d)),
          b_cell(read_floats(in, M * 2 * d)), V(read_floats(in, M * r * d)),
          m(M * r), keys(M * r), scores(M), probs(M),
          awake(M), sensory(sensory_size), cell_input(2 * d), query(r),
          packed(r), cell(2 * d), features(M * d), route(M) {
        if (use_ema) {
            ema.emplace(in, sensory_size);
        }
        if constexpr (UseFastWeights) {
            fast_weights.emplace(in, M, d, fwp_dim);
        }
        if (use_pred_error) {
            pred_error.emplace(in, M, sensory_size);
        }
        if (routing.adaptive) {
            route_threshold = read_floats(in, 1)[0];
        }
        if (routing.global_mod) {
            global_mod.emplace(in, 6, 3 * M + 1);
            modulation.resize(3 * M + 1);
        }
    }

    void modulate(const float* obs) {
        constexpr std::size_t lidar = modalities[0];
        constexpr std::size_t proprio = lidar + modalities[1];
        constexpr std::size_t context = proprio + modalities[2];
        const float battery = obs[context];
        float err_rms = 0.0f;
        if (has_prev_pred) {
            const auto error = pred_error ? pred_error->error : prediction_error(world, obs);
            err_rms = std::sqrt(std::max(dot(error.data(), error.data(), error.size())
                                         / error.size(), 1e-12f));
        }
        const std::array<float, 6> signals{
            battery, std::clamp((0.42f - battery) / 0.22f, 0.0f, 1.0f),
            *std::max_element(obs + lidar, obs + proprio), obs[context + 3],
            0.5f * (std::abs(obs[proprio]) + std::abs(obs[proprio + 1])), err_rms
        };
        (*global_mod)(signals.data(), modulation.data());
    }

    void reset() {
        std::fill(h.begin(), h.end(), 0.0f);
        std::fill(m.begin(), m.end(), 0.0f);
        std::fill(keys.begin(), keys.end(), 0.0f);
        std::fill(features.begin(), features.end(), 0.0f);
        if constexpr (Stateful) {
            if (ema) {
                std::fill(ema->state.begin(), ema->state.end(), 0.0f);
            }
            has_prev_pred = false;
        }
        if constexpr (UseFastWeights) {
            std::fill(fast_weights->state.begin(), fast_weights->state.end(), 0.0f);
        }
    }

    void step(const float* obs) {
        encode(obs);
        bool has_error = false;
        if constexpr (Stateful) {
            if (ema) {
                ema->apply(encoded);
            }
            has_error = pred_error && has_prev_pred;
            if (has_error) {
                pred_error->apply(world, obs, encoded);
            }
        }
        if constexpr (Stateful) {
            if (global_mod) {
                modulate(obs);
            }
        }
        linear_split(router_in.weight.data(), router_in.bias.data(), encoded.data(),
                     sensory_size, m.data(), router_in.inputs, routed.data(), router_width);
        for (float& value : routed) {
            value = std::max(value, 0.0f);
        }
        router_out(routed.data(), scores.data());
        if constexpr (Stateful) {
            if (has_error) {
                for (std::size_t j = 0; j < M; ++j) {
                    scores[j] += pred_error->score_delta[j];
                }
            }
        }
        std::iota(route.begin(), route.end(), 0);
        const std::size_t candidates = routing.adaptive ? routing.k_max : K;
        std::partial_sort(route.begin(), route.begin() + candidates, route.end(),
                          [this](auto a, auto b) {
                              return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
                          });
        awake_count = candidates;
        if (routing.adaptive) {
            const float threshold = route_threshold + (global_mod ? modulation[0] : 0.0f);
            awake_count = routing.k_min;
            while (awake_count < candidates && scores[route[awake_count]] > threshold) {
                ++awake_count;
            }
            for (std::size_t j = 0; j < M; ++j) {
                probs[j] = sigmoid(scores[j] - threshold);
            }
        } else {
            const float peak = scores[route[0]];
            float sum = 0.0f;
            for (std::size_t j = 0; j < M; ++j) {
                probs[j] = std::exp(scores[j] - peak);
                sum += probs[j];
            }
            for (float& value : probs) {
                value /= sum;
            }
        }
        std::fill(awake.begin(), awake.end(), 0.0f);

        // The router, sender aggregation and readout see the full network.
        // Index contiguous weight blocks directly. Update only awake receivers.
        for (std::size_t i = 0; i < awake_count; ++i) {
            const std::size_t j = route[i];
            awake[j] = 1.0f;
            for (std::size_t channel = 0; channel < modalities.size(); ++channel) {
                for (std::size_t k = 0; k < mod; ++k) {
                    const std::size_t index = channel * mod + k;
                    sensory[index] = encoded[index] * E[channel * M + j];
                }
            }
            float* previous = h.data() + j * d;
            linear(P.data() + j * d * sensory_size, nullptr, sensory.data(),
                   cell_input.data(), sensory_size, d);
            linear_split(W_q.data() + j * r * 2 * d, nullptr, cell_input.data(), d,
                         previous, 2 * d, query.data(), r);
            normalize(query.data(), r);

            std::fill(packed.begin(), packed.end(), 0.0f);
            for (std::size_t sender = 0; sender < M; ++sender) {
                if (sender == j) {
                    continue;
                }
                const float edge = A[j * M + sender]
                    * sigmoid(3.0f * dot(query.data(), keys.data() + sender * r, r));
                for (std::size_t k = 0; k < r; ++k) {
                    packed[k] += edge * m[sender * r + k];
                }
            }
            for (float& value : packed) {
                value *= routing.message_scale;
            }
            linear(U.data() + j * d * r, nullptr, packed.data(), cell_input.data() + d, r, d);
            if constexpr (UseFastWeights) {
                const float delta_beta = global_mod ? modulation[1 + j] : 0.0f;
                const float delta_lam = global_mod ? modulation[1 + M + j] : 0.0f;
                fast_weights->apply(j, cell_input.data(), previous, cell_input.data() + d,
                                    delta_beta, delta_lam);
            }
            linear_split(W_cell.data() + j * 2 * d * 3 * d, b_cell.data() + j * 2 * d,
                         cell_input.data(), 2 * d, previous, 3 * d, cell.data(), 2 * d);
            for (std::size_t k = 0; k < d; ++k) {
                previous[k] += alpha[j] * sigmoid(cell[k]) * (std::tanh(cell[d + k]) - previous[k]);
                if (!global_mod) {
                    features[j * d + k] = previous[k] * R[j];
                }
            }
        }
        // All queries consumed the previous step's messages. Publish updates together
        // and cache normalized keys until each sender next wakes.
        for (std::size_t i = 0; i < awake_count; ++i) {
            const std::size_t j = route[i];
            float* message = m.data() + j * r;
            float* key = keys.data() + j * r;
            linear(V.data() + j * r * d, nullptr, h.data() + j * d, message, d, r);
            linear(W_k.data() + j * r * r, nullptr, message, key, r, r);
            normalize(key, r);
        }
        if constexpr (Stateful) {
            if (global_mod) {
                // Readout modulation also applies to the frozen states of sleeping columns.
                for (std::size_t j = 0; j < M; ++j) {
                    const float gain = R[j] * (1.0f + 0.5f * std::tanh(modulation[1 + 2 * M + j]));
                    for (std::size_t k = 0; k < d; ++k) {
                        features[j * d + k] = h[j * d + k] * gain;
                    }
                }
            }
            has_prev_pred = true;
        }
        heads(features.data());
    }

    void write_outputs(std::ostream& out) const {
        Policy::write_outputs(out);
        write(out, m);
        write(out, awake);
        write(out, probs);
    }

    float output_checksum() const {
        return std::accumulate(probs.begin(), probs.end(),
                               std::accumulate(awake.begin(), awake.end(), Policy::output_checksum()));
    }
};

double percentile(const std::vector<double>& sorted, double fraction) {
    const double rank = fraction * (sorted.size() - 1);
    const auto low = static_cast<std::size_t>(rank);
    return sorted[low] + (rank - low) * (sorted[static_cast<std::size_t>(std::ceil(rank))] - sorted[low]);
}

template<class Model>
void run(Model& model, std::istream& in, const char* output, std::size_t repeats) {
    const Floats inputs = read_floats(in, steps * obs_size);
    if (in.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("unexpected trailing input");
    }
    std::vector<double> samples;
    volatile float checksum = 0.0f;
    for (std::size_t i = 0; i < warmups + repeats; ++i) {
        model.reset();
        float outputs = 0.0f;
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t j = 0; j < steps; ++j) {
            model.step(inputs.data() + j * obs_size);
            // Keep both heads and the routing outputs observable in optimized builds.
            outputs += model.output_checksum();
        }
        const auto end = std::chrono::steady_clock::now();
        checksum = checksum + outputs;
        if (i >= warmups) {
            samples.push_back(std::chrono::duration<double, std::milli>(end - start).count() / steps);
        }
    }
    std::ofstream trace(output, std::ios::binary);
    model.reset();
    std::size_t total_awake = 0, max_awake = 0;
    for (std::size_t j = 0; j < steps; ++j) {
        model.step(inputs.data() + j * obs_size);
        model.write_outputs(trace);
        total_awake += model.awake_count;
        max_awake = std::max(max_awake, model.awake_count);
    }
    trace.close();
    if (!trace || !std::isfinite(checksum)) {
        throw std::runtime_error("could not write a valid output trace");
    }
    auto sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    std::cout << std::setprecision(12)
              << "{\"median_ms_per_step\":" << percentile(sorted, 0.5)
              << ",\"p95_ms_per_step\":" << percentile(sorted, 0.95)
              << ",\"steps_per_sample\":" << steps << ",\"warmup_rounds\":" << warmups
              << ",\"mean_awake_k\":" << double(total_awake) / steps
              << ",\"max_awake_k\":" << max_awake
              << ",\"samples\":" << repeats << ",\"raw_ms_per_step\":[";
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (i) {
            std::cout << ',';
        }
        std::cout << samples[i];
    }
    std::cout << "]}\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3 && (argc != 5 || std::string(argv[3]) != "--repeats")) {
            throw std::runtime_error("usage: bench_native_cpu INPUT TRACE [--repeats N]");
        }
        std::size_t repeats = 50;
        if (argc == 5) {
            const std::string value(argv[4]);
            if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
                throw std::runtime_error("repeats must be a positive integer");
            }
            repeats = std::stoul(value);
            if (repeats == 0 || repeats > std::numeric_limits<std::size_t>::max() - warmups) {
                throw std::runtime_error("repeats out of range");
            }
        }
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        const std::uint32_t endian = 1;
        if (*reinterpret_cast<const unsigned char*>(&endian) != 1) {
            throw std::runtime_error("little-endian host required");
        }
        std::ifstream in(argv[1], std::ios::binary);
        std::array<char, 8> magic{};
        read_bytes(in, magic.data(), magic.size());
        const std::string version(magic.data(), magic.size());
        if (version != "AGTCBN01" && version != "AGTCBN02" && version != "AGTCBN03") {
            throw std::runtime_error("invalid benchmark input format");
        }
        std::array<std::uint32_t, 6> header{};
        read_bytes(in, reinterpret_cast<char*>(header.data()), header.size() * sizeof(header[0]));
        const auto [kind, mod, M, d, K, r] = header;
        std::array<std::uint32_t, 9> extensions{};
        const bool v3 = version == "AGTCBN03";
        if (v3 || version == "AGTCBN02") {
            read_bytes(in, reinterpret_cast<char*>(extensions.data()),
                       (v3 ? extensions.size() : 5) * sizeof(extensions[0]));
        }
        const auto [use_ema, use_fwp, use_pred_error, signed_graph, fwp_dim,
                    adaptive, k_min, k_max, use_global_mod] = extensions;
        if (use_ema > 1 || use_fwp > 1 || use_pred_error > 1 || signed_graph > 1
            || adaptive > 1 || use_global_mod > 1
            || (adaptive && (k_min == 0 || k_min > k_max || k_max > M))
            || (use_fwp && (fwp_dim == 0 || fwp_dim > 4096))) {
            throw std::runtime_error("invalid extension flags, routing bounds or FWP width");
        }
        const float message_scale = v3 ? read_floats(in, 1)[0] :
            (K ? static_cast<float>(1.0 / std::sqrt(double(K))) : 0.0f);
        if (v3 && (!std::isfinite(message_scale) || (kind == 0 && message_scale <= 0.0f))) {
            throw std::runtime_error("invalid message scale");
        }
        const RoutingOptions routing{message_scale, k_min, k_max, adaptive != 0, use_global_mod != 0};
        if (mod == 0 || mod > 256 || d == 0 || d > 4096) {
            throw std::runtime_error("invalid model dimensions");
        }
        if (kind == 0 && M > 0 && M <= 64 && K > 0 && K <= M && r > 0 && r <= 64 && d <= 256) {
            // A already contains the transformed adjacency for either graph mode.
            if (use_fwp) {
                FreeTopoCAN<true, true> model(in, mod, M, d, K, r, use_ema, use_pred_error, fwp_dim, routing);
                run(model, in, argv[2], repeats);
            } else if (use_ema || use_pred_error || use_global_mod) {
                FreeTopoCAN<true> model(in, mod, M, d, K, r, use_ema, use_pred_error, 0, routing);
                run(model, in, argv[2], repeats);
            } else {
                FreeTopoCAN<false> model(in, mod, M, d, K, r, false, false, 0, routing);
                run(model, in, argv[2], repeats);
            }
        } else if (kind == 1 && M == 0 && K == 0 && r == 0
                   && !use_ema && !use_fwp && !use_pred_error && !signed_graph && fwp_dim == 0
                   && !adaptive && !use_global_mod && k_min == 0 && k_max == 0) {
            DenseGRU model(in, mod, d);
            run(model, in, argv[2], repeats);
        } else {
            throw std::runtime_error("invalid model kind or dimensions");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
