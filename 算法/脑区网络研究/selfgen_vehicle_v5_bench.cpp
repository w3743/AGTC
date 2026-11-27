// Offline ARM64 FP32 model-step benchmark. The old ABI supplies the validated
// tensor reader, SIMD primitives, Transformer, timing and output format.
#define main selfgen_vehicle_v1_benchmark_entry
#include "selfgen_vehicle_bench.cpp"
#undef main

namespace {
struct ColumnStep {
    static constexpr int modules = 16, width = 112, k = 3, slow = 12, dims = 50;
    Linear content, novelty, visual_gate, goal, motor, aux, predict;
    View inputs, bias, ema;
    std::array<std::vector<std::pair<int, float>>, modules * width> local_edges;
    std::array<std::vector<std::pair<int, float>>, modules> long_edges;
    Floats h, norm, memory, prediction, route, goal_out, motor_out, aux_out;

    explicit ColumnStep(const ModelFile& model)
        : content(model, "content"), novelty(model, "novelty"),
          visual_gate(model, "visual_gate"), goal(model, "goal"), motor(model, "motor"),
          aux(model, "aux"), predict(model, "predict"), inputs(model.at("inputs").values),
          bias(model.at("bias").values), ema(model.at("ema").values),
          h(modules * width), norm(h.size()), memory(modules * slow), prediction(dims),
          route(modules), goal_out(4), motor_out(2), aux_out(2) {
        const auto pack = [&](const std::string& name, auto& target, int stride) {
            const auto& values = model.at(name).values;
            const auto& mask = model.at(name + "_mask").values;
            for (std::size_t row = 0; row < target.size(); ++row) {
                for (int col = 0; col < stride; ++col) {
                    const auto at = row * stride + col;
                    if (mask[at] != 0) {
                        target[row].emplace_back(col, values[at]);
                    }
                }
            }
        };
        pack("local", local_edges, width);
        pack("long", long_edges, modules);
    }

    void reset() {
        std::fill(h.begin(), h.end(), 0.f);
        std::fill(prediction.begin(), prediction.end(), 0.f);
    }

    void step(View x) {
        std::array<float, dims> error{};
        std::array<float, modules> score{}, residual{}, visual{};
        std::array<int, modules> ids{};
        std::array<bool, modules> normalized{};
        for (int i = 0; i < dims; ++i) {
            error[i] = std::abs(x[i] - prediction[i]);
        }
        content(x, score);
        novelty(error, residual);
        for (int m = 0; m < modules; ++m) {
            score[m] += .30f * residual[m] - 1.3f * (ema[m] - float(k) / modules);
            ids[m] = m;
        }
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
            return score[a] > score[b] || (score[a] == score[b] && a < b);
        });
        const auto get_norm = [&](int m) {
            if (!normalized[m]) {
                rms(View(h).subspan(m * width, width), Mut(norm).subspan(m * width, width), .12f);
                normalized[m] = true;
            }
        };
        const float available = std::min(1.f, dot(x.data(), x.data(), 24));
        if (available > 0.f) {
            visual_gate(x.first(24), visual);
        }
        // Snapshot the old states of all sources before updating any receiver.
        for (int i = 0; i < k; ++i) {
            get_norm(ids[i]);
            for (const auto& [m, weight] : long_edges[ids[i]]) {
                get_norm(m);
            }
        }
        std::fill(route.begin(), route.end(), 0.f);
        std::array<float, width> pooled{};
        for (int i = 0; i < k; ++i) {
            const int m = ids[i], offset = m * width;
            route[m] = 1.f;
            const float write_gate = available > 0.f ? available * sigmoid(visual[m]) : 0.f;
            std::array<float, width> message{};
            for (const auto& [source, weight] : long_edges[m]) {
                for (int j = 0; j < width; ++j) {
                    message[j] += weight * norm[source * width + j];
                }
            }
            for (int j = 0; j < width; ++j) {
                float recurrent = 0.f;
                for (const auto& [source, weight] : local_edges[offset + j]) {
                    recurrent += weight * norm[offset + source];
                }
                auto& state = h[offset + j];
                if (j >= slow || write_gate > 0.f) {
                    const float sensory = dot(x.data(), inputs.data() + (offset + j) * dims, dims);
                    const float candidate = std::tanh(sensory + recurrent + message[j] + bias[offset + j]);
                    state += j < slow ? write_gate * candidate : .36f * (candidate - state);
                }
                pooled[j] += state;
            }
        }
        for (auto& item : pooled) {
            item /= k;
        }
        for (int m = 0; m < modules; ++m) {
            std::copy_n(h.begin() + m * width, slow, memory.begin() + m * slow);
        }
        goal(memory, goal_out);
        aux(memory, aux_out);
        motor(pooled, motor_out);
        for (auto& item : motor_out) {
            item = std::tanh(item);
        }
        predict(pooled, prediction);
    }

    void dump(std::ostream& out) const {
        for (const auto* item : {&goal_out, &motor_out, &aux_out, &prediction, &route, &h}) {
            write(out, *item);
        }
    }
};


struct MambaStep {
    static constexpr int width = 128, inner = 192, dims = 50, states = 8, rank = 12;
    Linear input, delta_visual, drive_visual, goal, motor, aux, predict;
    MambaBlock block;
    Floats h, normalized, dt_slow, drive_slow, slow, prediction, goal_out, motor_out, aux_out;

    explicit MambaStep(const ModelFile& model)
        : input(model, "input"), delta_visual(model, "delta_visual"),
          drive_visual(model, "drive_visual"), goal(model, "goal"),
          motor(model, "motor"), aux(model, "aux"), predict(model, "predict"),
          block(model, "block.", width), h(width), normalized(width), dt_slow(inner), drive_slow(inner * 2),
          slow(inner * 2), prediction(dims), goal_out(4), motor_out(2), aux_out(2) {}

    void reset() { block.reset(); }

    [[gnu::optimize("fp-contract=off")]] void step(View x) {
        input(x, h);
        rms(h, normalized);
        auto& b = block;
        b.in_proj(normalized, b.projected);
        std::copy_n(b.projected.begin(), inner, b.conv.begin() + b.pos * inner);
        b.pos = (b.pos + 1) % b.kernel;
        for (int i = 0; i < inner; ++i) {
            float mixed = b.conv_bias[i];
            for (int j = 0; j < b.kernel; ++j) {
                mixed += b.conv_weight[i * b.kernel + j] * b.conv[((b.pos + j) % b.kernel) * inner + i];
            }
            b.mixed[i] = silu(mixed);
        }
        b.x_proj(b.mixed, b.select);
        b.dt_proj(View(b.select).first(rank), b.dt);
        const float visual = std::min(1.f, dot(x.data(), x.data(), 24));
        if (visual > 0.f) {
            delta_visual(x.first(24), dt_slow);
            drive_visual(x.first(24), drive_slow);
        }
        for (int i = 0; i < inner; ++i) {
            const float dt = std::clamp(std::log1p(std::exp(std::min(b.dt[i], 20.f))), 1e-4f, 1.f);
            const float dt_memory = visual > 0.f ? .000012f + .14f * visual * sigmoid(dt_slow[i]) : .000012f;
            float scan = 0.f;
            for (int j = 0; j < states; ++j) {
                const int k = i * states + j;
                const float log_decay = (j < 2 ? dt_memory : dt) * b.rates[k];
                const float integral = std::expm1(log_decay);
                const float decay = std::exp(log_decay);
                const float drive = b.select[rank + j] * b.mixed[i]
                    + (visual > 0.f && j < 2 ? drive_slow[2 * i + j] : 0.f);
                // PyTorch updates the carried state with separate FP32 multiply/add kernels.
                const float carry = decay * b.ssm[k];
                b.ssm[k] = carry + (integral / b.rates[k]) * drive;
                scan += b.ssm[k] * b.select[rank + states + j];
            }
            b.y[i] = (scan + b.skip[i] * b.mixed[i]) * silu(b.projected[inner + i]);
            slow[2 * i] = b.ssm[i * states];
            slow[2 * i + 1] = b.ssm[i * states + 1];
        }
        b.out_proj(b.y, b.delta);
        for (int i = 0; i < width; ++i) {
            h[i] += b.delta[i];
        }
        rms(h, normalized);
        goal(slow, goal_out);
        aux(slow, aux_out);
        motor(normalized, motor_out);
        for (auto& item : motor_out) {
            item = std::tanh(item);
        }
        predict(normalized, prediction);
    }

    void dump(std::ostream& out) const {
        for (const auto* item : {&goal_out, &motor_out, &aux_out, &prediction, &block.ssm}) {
            write(out, *item);
        }
        block.dump_conv(out);
    }
};
}  // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "Usage: MODEL WEIGHTS STEPS WARMUPS REPEATS PARITY TRACE\n";
        return EXIT_FAILURE;
    }
    try {
        const std::string kind = argv[1];
        const ModelFile weights(argv[2]), trace(argv[7]);
        const auto& observations = trace.at("observations");
        const auto bench = [&](auto model) {
            run(model, observations, std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), argv[6]);
        };
        if (kind == "columns") {
            bench(ColumnStep(weights));
        } else if (kind == "mamba") {
            bench(MambaStep(weights));
        } else if (kind == "transformer") {
            bench(Transformer(weights, observations.shape.at(1)));
        } else {
            throw std::invalid_argument("unknown model kind");
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
