// Single-thread B=1 inference and parity driver for selfgen_vehicle_native.py.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace {
using Floats = std::vector<float>;
using View = std::span<const float>;
using Mut = std::span<float>;
using Clock = std::chrono::steady_clock;

void read(std::istream& in, void* data, std::size_t bytes) {
    if (!in.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("truncated tensor file");
    }
}

std::uint32_t read_u32(std::istream& in) {
    std::uint32_t value;
    read(in, &value, sizeof(value));
    return value;
}

struct Tensor {
    std::vector<std::uint32_t> shape;
    Floats values;
};

struct ModelFile : std::map<std::string, Tensor> {
    explicit ModelFile(const char* path) {
        std::ifstream in(path, std::ios::binary);
        if (read_u32(in) != 0x53475631) {
            throw std::runtime_error("invalid tensor file");
        }
        const auto tensors = read_u32(in);
        for (unsigned i = 0; i < tensors; ++i) {
            const auto length = read_u32(in);
            std::string name(length, '\0');
            read(in, name.data(), length);
            Tensor tensor;
            tensor.shape.resize(read_u32(in));
            std::size_t count = 1;
            for (auto& dim : tensor.shape) {
                dim = read_u32(in);
                count *= dim;
            }
            tensor.values.resize(count);
            read(in, tensor.values.data(), count * sizeof(float));
            emplace(name, std::move(tensor));
        }
    }
};

float dot(const float* a, const float* b, int size) {
    int i = 0;
    float total = 0;
#ifdef __aarch64__
    auto s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0;
    for (; i + 16 <= size; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= size; i += 4) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    total = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#endif
    for (; i < size; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

void linear(View weights, View bias, View input, Mut output) {
    const auto size = input.size();
    for (std::size_t row = 0; row < output.size(); ++row) {
        output[row] = dot(weights.data() + row * size, input.data(), size);
        if (!bias.empty()) {
            output[row] += bias[row];
        }
    }
}

float sigmoid(float x) {
    return 1.f / (1.f + std::exp(-x));
}

void rms(View input, Mut output, float eps = 1e-5f) {
    const auto n = input.size();
    const float scale = 1.f / std::sqrt(dot(input.data(), input.data(), n) / n + eps);
    for (std::size_t i = 0; i < n; ++i) {
        output[i] = input[i] * scale;
    }
}

float silu(float x) { return x * sigmoid(x); }

void softmax(Mut input) {
    const float best = *std::max_element(input.begin(), input.end());
    float sum = 0.f;
    for (float& value : input) {
        value = std::exp(value - best);
        sum += value;
    }
    const float scale = 1.f / sum;
    for (float& value : input) {
        value *= scale;
    }
}

struct Linear {
    View w, b;

    Linear(const ModelFile& model, const std::string& prefix)
        : w(model.at(prefix + ".weight").values) {
        if (const auto it = model.find(prefix + ".bias"); it != model.end()) {
            b = it->second.values;
        }
    }

    void operator()(View x, Mut y) const {
        linear(w, b, x, y);
    }
};

void write(std::ostream& out, View values) {
    out.write(reinterpret_cast<const char*>(values.data()), values.size_bytes());
}

struct Heads {
    Linear embed_linear, action_linear, risk_linear, predict_linear;
    Floats embedding, action, risk, pred, effective;

    Heads(const ModelFile& model, std::size_t dims)
        : embed_linear(model, "embedding"), action_linear(model, "action"),
          risk_linear(model, "risk"), predict_linear(model, "predict"),
          embedding(model.at("embedding.weight").shape[0]),
          action(model.at("action.weight").shape[0]), risk(model.at("risk.weight").shape[0]),
          pred(dims), effective(dims) {}

    void reset() { std::fill(pred.begin(), pred.end(), 0.f); }

    View observe(View x) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            effective[i] = x[i] + .25f * std::tanh(x[i] - pred[i]);
        }
        return effective;
    }

    void apply(View embed_h, View action_h, View risk_h) {
        embed_linear(embed_h, embedding);
        action_linear(action_h, action);
        risk_linear(risk_h, risk);
        predict_linear(embed_h, pred);
        for (auto& value : action) {
            value = std::tanh(value);
        }
    }

    void dump(std::ostream& out) const {
        write(out, embedding);
        write(out, action);
        write(out, risk);
        write(out, pred);
    }
};

struct GRU {
    Heads heads;
    int width;
    View wi, wh, bi, bh;
    Floats h, gi, gh;

    GRU(const ModelFile& model, int dims)
        : heads(model, dims), width(model.at("gru.weight_hh").shape[1]),
          wi(model.at("gru.weight_ih").values), wh(model.at("gru.weight_hh").values),
          bi(model.at("gru.bias_ih").values), bh(model.at("gru.bias_hh").values),
          h(width), gi(3 * width), gh(3 * width) {}

    void reset() {
        heads.reset();
        std::fill(h.begin(), h.end(), 0.f);
    }

    void step(View obs) {
        linear(wi, bi, heads.observe(obs), gi);
        linear(wh, bh, h, gh);
        for (int j = 0; j < width; ++j) {
            const float r = sigmoid(gi[j] + gh[j]);
            const float z = sigmoid(gi[width + j] + gh[width + j]);
            const float n = std::tanh(gi[2 * width + j] + r * gh[2 * width + j]);
            h[j] = (h[j] - n) * z + n;
        }
        heads.apply(h, h, h);
    }

    void dump(std::ostream& out) const {
        heads.dump(out);
        write(out, h);
    }
};

struct SparseRecurrent {
    std::vector<int> columns;
    Floats weights;

    float evaluate(View h) const {
        float sum = 0.f;
        for (std::size_t i = 0; i < columns.size(); ++i) {
            sum += weights[i] * h[columns[i]];
        }
        return sum;
    }
};

struct FreeTopo {
    Heads heads;
    Linear query, key;
    int modules, width, dims, groups, rank, budget, block;
    float inv_root_rank;
    View wi, bias, group_w, group_b, route_w, route_b, route_input, read_w, read_b;
    std::vector<int> group_index, order;
    std::vector<unsigned char> key_ready;
    std::vector<SparseRecurrent> recurrent;
    std::vector<std::vector<std::pair<int, float>>> graph;
    Floats tau, h, fwp, normalized, keys, q, routes, gate, pre, grouped, pools, used, route_mask;

    FreeTopo(const ModelFile& model, int input_dims)
        : heads(model, input_dims), query(model, "q"), key(model, "k_proj"),
          modules(model.at("w_in").shape[0]), width(model.at("w_in").shape[1]),
          dims(input_dims), groups(model.at("group_w").shape[1]),
          rank(model.at("q.weight").shape[0]), budget(model.at("_budget").values[0]),
          block(model.at("_block").values[0]), inv_root_rank(1.f / std::sqrt(float(rank))),
          wi(model.at("w_in").values),
          bias(model.at("b").values), group_w(model.at("group_w").values),
          group_b(model.at("group_b").values), route_w(model.at("route_w").values),
          route_b(model.at("route_b").values), route_input(model.at("route_input").values),
          read_w(model.at("read_w").values), read_b(model.at("read_b").values),
          group_index(dims), order(modules), key_ready(modules), recurrent(modules * width),
          graph(modules), tau(model.at("tau").values), h(modules * width),
          fwp(modules * width * block), normalized(h.size()), keys(modules * rank),
          q(rank), routes(modules), gate(groups), pre(width),
          grouped(dims), pools(3 * width), used(budget), route_mask(modules) {
        const auto wi_rec = View(model.at("w_h").values);
        const auto mask = View(model.at("_recurrent_mask").values);
        for (int row = 0; row < modules * width; ++row) {
            for (int c = 0; c < width; ++c) {
                if (mask[row * width + c] != 0.f) {
                    recurrent[row].columns.push_back(c);
                    recurrent[row].weights.push_back(wi_rec[row * width + c]);
                }
            }
        }
        const auto adjacency = View(model.at("_adjacency").values);
        for (int m = 0; m < modules; ++m) {
            for (int source = 0; source < modules; ++source) {
                if (adjacency[m * modules + source] != 0.f) {
                    graph[m].emplace_back(source, adjacency[m * modules + source]);
                }
            }
        }
        std::transform(tau.begin(), tau.end(), tau.begin(), sigmoid);
        const auto& exported_groups = model.at("_groups").values;
        std::copy(exported_groups.begin(), exported_groups.end(), group_index.begin());
    }

    void reset() {
        heads.reset();
        for (auto* values : {&h, &fwp}) {
            std::fill(values->begin(), values->end(), 0.f);
        }
    }

    void step(View obs) {
        const auto x = heads.observe(obs);
        std::fill(key_ready.begin(), key_ready.end(), 0);
        const auto norm = View(normalized);
        for (int m = 0; m < modules; ++m) {
            auto nh = Mut(normalized).subspan(m * width, width);
            rms(View(h).subspan(m * width, width), nh);
            routes[m] = route_b[m] + dot(route_w.data() + m * width, nh.data(), width)
                + dot(route_input.data() + m * dims, x.data(), dims);
        }
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + budget, order.end(),
                          [&](int a, int b) { return routes[a] > routes[b]; });
        std::fill(route_mask.begin(), route_mask.end(), 0.f);
        for (int j = 0; j < budget; ++j) {
            const int m = order[j];
            route_mask[m] = 1.f;
            const auto nh = norm.subspan(m * width, width);
            linear(group_w.subspan(m * groups * width, groups * width),
                   group_b.subspan(m * groups, groups), nh, gate);
            softmax(gate);
            for (int i = 0; i < dims; ++i) {
                grouped[i] = x[i] * (groups * gate[group_index[i]]);
            }
            std::fill(pre.begin(), pre.end(), 0.f);
            query(nh, q);
            float denom = 1.f;
            for (const auto& [source, edge] : graph[m]) {
                auto key_out = Mut(keys).subspan(source * rank, rank);
                const auto source_h = norm.subspan(source * width, width);
                if (!key_ready[source]) {
                    key(source_h, key_out);
                    key_ready[source] = 1;
                }
                const float a = edge * std::tanh(1.f + dot(q.data(), key_out.data(), rank) * inv_root_rank);
                denom += std::abs(a);
                for (int i = 0; i < width; ++i) {
                    pre[i] += a * source_h[i];
                }
            }
            for (int i = 0; i < width; ++i) {
                const int row = m * width + i;
                pre[i] = dot(wi.data() + row * dims, grouped.data(), dims)
                    + recurrent[row].evaluate(nh) + pre[i] / denom + bias[row];
            }
            rms(pre, pre);
            auto this_h = Mut(h).subspan(m * width, width);
            auto fast_weights = Mut(fwp).subspan(m * width * block, width * block);
            for (int i = 0; i < width; ++i) {
                const auto k = View(pre).subspan((i / block) * block, block);
                auto weights = fast_weights.subspan(i * block, block);
                const float memory = dot(weights.data(), k.data(), block);
                const float target = std::tanh(pre[i] + memory);
                this_h[i] += tau[m * width + i] * (target - this_h[i]);
                for (int c = 0; c < block; ++c) {
                    weights[c] = std::clamp(.99f * weights[c] + (.04f / block) * (target - memory) * k[c],
                                            -2.f, 2.f);
                }
            }
        }
        std::fill(pools.begin(), pools.end(), 0.f);
        for (int r = 0; r < 3; ++r) {
            for (int j = 0; j < budget; ++j) {
                const int m = order[j];
                used[j] = read_b[r * modules + m]
                    + dot(read_w.data() + (r * modules + m) * width, h.data() + m * width, width);
            }
            softmax(used);
            auto pool = Mut(pools).subspan(r * width, width);
            for (int j = 0; j < budget; ++j) {
                const auto wh = View(h).subspan(order[j] * width, width);
                for (int i = 0; i < width; ++i) {
                    pool[i] += used[j] * wh[i];
                }
            }
        }
        heads.apply(View(pools).subspan(0, width), View(pools).subspan(width, width),
                    View(pools).subspan(2 * width, width));
    }

    void dump(std::ostream& out) const {
        heads.dump(out);
        write(out, h);
        write(out, fwp);
        write(out, route_mask);
    }
};

struct MambaBlock {
    Linear in_proj, x_proj, dt_proj, out_proj;
    int width, inner, rank, states, kernel;
    View conv_weight, conv_bias, skip;
    Floats rates, ssm, conv, norm, projected, mixed, select, dt, y, delta;
    int pos = 0;

    MambaBlock(const ModelFile& model, const std::string& p, int model_width)
        : in_proj(model, p + "in_proj"), x_proj(model, p + "x_proj"),
          dt_proj(model, p + "dt_proj"), out_proj(model, p + "out_proj"),
          width(model_width), inner(model.at(p + "A_log").shape[0]),
          rank(model.at(p + "dt_proj.weight").shape[1]), states(model.at(p + "A_log").shape[1]),
          kernel(model.at(p + "conv_weight").shape.back()), conv_weight(model.at(p + "conv_weight").values),
          conv_bias(model.at(p + "conv_bias").values), skip(model.at(p + "D").values),
          rates(model.at(p + "A_log").values), ssm(inner * states), conv(inner * kernel),
          norm(width), projected(2 * inner), mixed(inner), select(rank + 2 * states),
          dt(inner), y(inner), delta(width) {
        std::transform(rates.begin(), rates.end(), rates.begin(),
                       [](float x) { return -std::exp(std::clamp(x, -8.f, 8.f)); });
    }

    void reset() {
        pos = 0;
        for (auto* values : {&ssm, &conv}) {
            std::fill(values->begin(), values->end(), 0.f);
        }
    }

    void step(Mut residual) {
        rms(residual, norm);
        in_proj(norm, projected);
        std::copy_n(projected.begin(), inner, conv.begin() + pos * inner);
        pos = (pos + 1) % kernel;
        for (int i = 0; i < inner; ++i) {
            float v = conv_bias[i];
            for (int j = 0; j < kernel; ++j) {
                v += conv_weight[i * kernel + j] * conv[((pos + j) % kernel) * inner + i];
            }
            mixed[i] = silu(v);
        }
        x_proj(mixed, select);
        dt_proj(View(select).first(rank), dt);
        for (int i = 0; i < inner; ++i) {
            const float step_size = std::clamp(std::log1p(std::exp(std::min(dt[i], 20.f))), 1e-4f, 1.f);
            float value = skip[i] * mixed[i];
            for (int j = 0; j < states; ++j) {
                const int k = i * states + j;
                const float log_decay = step_size * rates[k];
                // Use expm1 near zero and exp for larger decay to preserve both small terms.
                float decay, integrated;
                if (log_decay > -.5f) {
                    integrated = std::expm1(log_decay);
                    decay = 1.f + integrated;
                } else {
                    decay = std::exp(log_decay);
                    integrated = decay - 1.f;
                }
                const float gain = integrated / rates[k];
                ssm[k] = decay * ssm[k] + gain * select[rank + j] * mixed[i];
                value += ssm[k] * select[rank + states + j];
            }
            y[i] = value * silu(projected[inner + i]);
        }
        out_proj(y, delta);
        for (int i = 0; i < width; ++i) {
            residual[i] += delta[i];
        }
    }

    void dump_conv(std::ostream& out) const {
        std::array<float, 1> value;
        for (int channel = 0; channel < inner; ++channel) {
            for (int i = 1; i < kernel; ++i) {
                value[0] = conv[((pos + i) % kernel) * inner + channel];
                write(out, value);
            }
        }
    }
};

struct Mamba {
    Heads heads;
    Linear input;
    Floats h, norm;
    std::vector<MambaBlock> blocks;

    Mamba(const ModelFile& model, int dims)
        : heads(model, dims), input(model, "input_proj"),
          h(model.at("input_proj.weight").shape[0]), norm(h.size()) {
        for (int layer = 0; ; ++layer) {
            const auto prefix = "blocks." + std::to_string(layer) + ".";
            if (!model.contains(prefix + "in_proj.weight")) {
                break;
            }
            blocks.emplace_back(model, prefix, h.size());
        }
    }

    void reset() {
        heads.reset();
        for (auto& block : blocks) {
            block.reset();
        }
    }

    void step(View obs) {
        input(heads.observe(obs), h);
        for (auto& block : blocks) {
            block.step(h);
        }
        rms(h, norm);
        heads.apply(norm, norm, norm);
    }

    void dump(std::ostream& out) const {
        heads.dump(out);
        for (const auto& block : blocks) {
            write(out, block.ssm);
            block.dump_conv(out);
        }
    }
};

struct TransformerBlock {
    Linear qkv, proj, ff_in, ff_out;
    int width, heads, size, context;
    Floats keys, values, norm, projection, result, scores, delta, ff;

    TransformerBlock(const ModelFile& model, const std::string& p,
                     int width, int heads, int context)
        : qkv(model, p + "qkv"), proj(model, p + "proj"),
          ff_in(model, p + "ff_in"), ff_out(model, p + "ff_out"),
          width(width), heads(heads), size(width / heads), context(context),
          keys(width * context), values(width * context), norm(width),
          projection(3 * width), result(width), scores(context), delta(width),
          ff(model.at(p + "ff_in.weight").shape[0]) {}

    void step(Mut x, int position) {
        rms(x, norm);
        qkv(norm, projection);
        const int slot = position % context;
        const int length = std::min(position + 1, context);
        const float scale = 1.f / std::sqrt(float(size));
        for (int head = 0; head < heads; ++head) {
            const auto offset = head * context * size;
            auto* k = keys.data() + offset;
            auto* v = values.data() + offset;
            std::copy_n(projection.data() + width + head * size, size, k + slot * size);
            std::copy_n(projection.data() + 2 * width + head * size, size, v + slot * size);
            const auto* q = projection.data() + head * size;
            for (int t = 0; t < length; ++t) {
                scores[t] = dot(q, k + t * size, size) * scale;
            }
            softmax(Mut(scores).first(length));
            auto* y = result.data() + head * size;
            std::fill_n(y, size, 0.f);
            for (int t = 0; t < length; ++t) {
                for (int j = 0; j < size; ++j) {
                    y[j] += scores[t] * v[t * size + j];
                }
            }
        }
        proj(result, delta);
        for (int i = 0; i < width; ++i) {
            x[i] += delta[i];
        }
        rms(x, norm);
        ff_in(norm, ff);
        for (float& value : ff) {
            value *= .5f * (1.f + std::erf(value * 0.7071067811865475f));
        }
        ff_out(ff, delta);
        for (int i = 0; i < width; ++i) {
            x[i] += delta[i];
        }
    }

    void dump_cache(std::ostream& out, int position) const {
        const int slots = std::min(position, context);
        const int start = (position - slots) % context;
        for (const auto* cache : {&keys, &values}) {
            for (int head = 0; head < heads; ++head) {
                const auto row = View(*cache).subspan(head * context * size, context * size);
                for (int i = 0; i < slots; ++i) {
                    write(out, row.subspan(((start + i) % context) * size, size));
                }
            }
        }
    }
};

struct Transformer {
    Heads heads;
    Linear input;
    View freq;
    Floats h, norm;
    int position = 0;
    std::vector<TransformerBlock> blocks;

    Transformer(const ModelFile& model, int dims)
        : heads(model, dims), input(model, "input_proj"), freq(model.at("inv_freq").values),
          h(model.at("input_proj.weight").shape[0]), norm(h.size()) {
        const int n_heads = model.at("_heads").values[0];
        const int context = model.at("_context").values[0];
        for (int layer = 0; ; ++layer) {
            const auto prefix = "blocks." + std::to_string(layer) + ".";
            if (!model.contains(prefix + "qkv.weight")) {
                break;
            }
            blocks.emplace_back(model, prefix, h.size(), n_heads, context);
        }
    }

    void reset() { position = 0; }

    void step(View obs) {
        input(obs, h);
        for (std::size_t i = 0; i < freq.size(); ++i) {
            const float radians = position * freq[i];
            h[i] += std::sin(radians);
            h[i + freq.size()] += std::cos(radians);
        }
        for (auto& block : blocks) {
            block.step(h, position);
        }
        ++position;
        rms(h, norm);
        heads.apply(norm, norm, norm);
    }

    void dump(std::ostream& out) const {
        heads.dump(out);
        const std::array<float, 1> at{float(position)};
        write(out, at);
        for (const auto& block : blocks) {
            const int slot = (position - 1) % block.context;
            for (const auto* cache : {&block.keys, &block.values}) {
                for (int head = 0; head < block.heads; ++head) {
                    const int offset = (head * block.context + slot) * block.size;
                    write(out, View(*cache).subspan(offset, block.size));
                }
            }
        }
    }

    void dump_final(std::ostream& out) const {
        for (const auto& block : blocks) {
            block.dump_cache(out, position);
        }
    }
};

double percentile(const std::vector<double>& sorted, double q) {
    return sorted[static_cast<std::size_t>(std::ceil(q * sorted.size())) - 1];
}

template <class Inference>
void run(Inference& model, const Tensor& observations, int length, int warmups,
         int repeats, const char* parity) {
    const int dims = observations.shape.at(1);
    if (length <= 0 || static_cast<unsigned>(length) > observations.shape.at(0)) {
        throw std::runtime_error("invalid trace length");
    }
    if (warmups < 0 || repeats <= 0) {
        throw std::runtime_error("invalid benchmark counts");
    }
    const auto input = View(observations.values);
    const auto sample = [&](int t) { return input.subspan(t * dims, dims); };
    const auto infer = [&](int t) {
        model.step(sample(t));
        // Keep every policy output and mutable state live during timestamped runs.
        asm volatile("" : : "g"(&model) : "memory");
    };
    std::ofstream out(parity, std::ios::binary);
    if (!out) {
        throw std::runtime_error("could not open parity output");
    }
    model.reset();
    for (int t = 0; t < length; ++t) {
        model.step(sample(t));
        model.dump(out);
    }
    if constexpr (requires { model.dump_final(out); }) {
        model.dump_final(out);
    }
    out.close();

    for (int r = 0; r < warmups; ++r) {
        model.reset();
        for (int t = 0; t < length; ++t) {
            infer(t);
        }
    }
    std::vector<double> episode_us, step_us, end_quarter_us;
    episode_us.reserve(repeats);
    step_us.reserve(repeats * length);
    end_quarter_us.reserve(repeats * length / 3);
    for (int r = 0; r < repeats; ++r) {
        model.reset();
        const auto start = Clock::now();
        auto prior = start;
        for (int t = 0; t < length; ++t) {
            infer(t);
            const auto now = Clock::now();
            const double us = std::chrono::duration<double, std::micro>(now - prior).count();
            step_us.push_back(us);
            if (t >= (3 * length) / 4) {
                end_quarter_us.push_back(us);
            }
            prior = now;
        }
        episode_us.push_back(std::chrono::duration<double, std::micro>(prior - start).count() / length);
    }
    std::sort(episode_us.begin(), episode_us.end());
    std::sort(step_us.begin(), step_us.end());
    std::sort(end_quarter_us.begin(), end_quarter_us.end());
    std::cout << std::setprecision(9)
              << "{\"steps\":" << length << ",\"warmups\":" << warmups
              << ",\"repeats\":" << repeats
              << ",\"mean_step_us\":" << std::accumulate(episode_us.begin(), episode_us.end(), 0.) / repeats
              << ",\"p50_step_us\":" << percentile(step_us, .5)
              << ",\"p95_step_us\":" << percentile(step_us, .95)
              << ",\"p99_step_us\":" << percentile(step_us, .99)
              << ",\"max_step_us\":" << step_us.back()
              << ",\"p50_episode_mean_step_us\":" << percentile(episode_us, .5)
              << ",\"p50_final_quarter_step_us\":" << percentile(end_quarter_us, .5)
              << "}\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "Usage: selfgen_vehicle_bench MODEL INPUT STEPS WARMUPS REPEATS PARITY TRACE\n";
        return EXIT_FAILURE;
    }
    try {
        const std::string name = argv[1];
        const ModelFile weights(argv[2]), trace(argv[7]);
        const auto& observations = trace.at("observations");
        const int dims = observations.shape.at(1);
        const auto measure = [&](auto model) {
            run(model, observations, std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), argv[6]);
        };
        if (name == "freetopo") {
            measure(FreeTopo(weights, dims));
        } else if (name == "gru") {
            measure(GRU(weights, dims));
        } else if (name == "mamba") {
            measure(Mamba(weights, dims));
        } else if (name == "transformer") {
            measure(Transformer(weights, dims));
        } else {
            throw std::runtime_error("unknown model");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
