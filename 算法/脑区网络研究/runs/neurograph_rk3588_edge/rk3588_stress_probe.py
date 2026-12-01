"""Trace the original Speech stress tapes with native, unfused and Torch arithmetic."""
from hashlib import sha256
import json
import math
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True

from rk3588_verify import CACHE, COMPILER, HERE, digest, import_graph, np, run, torch, write

PROBE_FLAGS = [*COMPILER, "-Wno-error=array-bounds"]

HARNESS = r"""
#include "runtime.hpp"
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    std::ifstream model(argv[1], std::ios::binary | std::ios::ate);
    std::vector<std::byte> blob(model.tellg());
    model.seekg(0);
    model.read(reinterpret_cast<char*>(blob.data()), blob.size());
    static neurograph::Runtime<6, 96, 96, 4, 24> runtime;
    if (!runtime.load(blob)) return 3;
    std::ifstream tape(argv[2], std::ios::binary);
    std::ofstream output(argv[3], std::ios::binary);
    std::uint32_t ticks{};
    tape.read(reinterpret_cast<char*>(&ticks), sizeof(ticks));
    std::array<float, 96> input{};
    for (std::uint32_t i = 0; i < ticks; ++i) {
        const bool reset = tape.get() != 0;
        tape.read(reinterpret_cast<char*>(input.data()), 4 * input.size());
        const auto& y = runtime.step(input.data(), reset);
        output.write(reinterpret_cast<const char*>(y.data()), 4 * input.size());
        runtime.dump_probe_state(output);
    }
    return tape && output ? 0 : 4;
}
"""
DUMP = r"""
    void dump_probe_state(std::ostream& stream) const {
        auto floats = [&](auto const& v, auto count) {
            stream.write(reinterpret_cast<const char*>(v.data()), count * sizeof(float));
        };
        for (std::size_t i = 0; i < cols_; ++i) {
            const auto& col = columns_[i];
            if (col.kind == 1) floats(col.matrix, heads_ * dim_ * dim_);
            else if (col.kind == 2) floats(col.hidden, width_);
            for (unsigned lag = 0; lag < 3; ++lag)
                floats(col.history[(col.head + lag) % 3], width_);
        }
        for (std::size_t i = 0; i < cols_; ++i) floats(previous_[i], width_);
        for (std::size_t i = 0; i <= cols_; ++i) floats(used_weight_[i], slots);
    }

"""


def build_probes(location):
    source = (HERE / "rk3588_runtime.hpp").read_text(encoding="utf-8")
    instrumented = source.replace("#include <limits>", "#include <limits>\n#include <ostream>")
    instrumented = instrumented.replace("private:\n    static constexpr std::size_t slots", DUMP +
                                        "private:\n    static constexpr std::size_t slots")
    if DUMP not in instrumented:
        raise RuntimeError("Diagnostic state hook could not be inserted")
    import re
    unfused, replacements = re.subn(
        r"vfmaq_n_f32\((p[0-3]|sum), (vld1q_f32\([^)]*\)), x\[i\]\)",
        r"vaddq_f32(\1, vmulq_n_f32(\2, x[i]))", instrumented)
    if replacements != 5:
        raise RuntimeError(f"Expected five linear FMA sites, found {replacements}")
    for name, code in (("native", instrumented), ("unfused_linear", unfused)):
        folder = location / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "runtime.hpp").write_text(code, encoding="utf-8")
        harness = folder / "probe.cpp"
        harness.write_text(HARNESS, encoding="utf-8")
        run(*PROBE_FLAGS, harness, "-o", folder / "probe")
    return sha256(source.encode()).hexdigest()


def state_vector(state):
    return np.concatenate([part.reshape(-1).numpy() for part in state[:-1]])


def state_from_vector(raw, initial):
    parts = []
    left = 0
    for part in initial[:-1]:
        right = left + part.numel()
        parts.append(torch.from_numpy(raw[left:right].copy()).view(part.shape))
        left = right
    if left != len(raw):
        raise ValueError("State shape differs between PyTorch and C++")
    return tuple(parts) + (initial[-1],)


def absolute_diff(a, b):
    return np.abs(a.astype(np.float64) - b.astype(np.float64))


def ulp_at(values):
    magnitude = np.abs(values)
    return np.nextafter(magnitude, np.float32(np.inf)).astype(np.float64) - magnitude


def describe(model_path, tape_path, baseline_path, location):
    graph, (_, width, _) = import_graph(model_path)
    graph.freeze_sparse_inference()
    slots = graph.n_max + 1
    _, _, incoming, _ = graph._structure()
    eligible = np.zeros((slots, slots), dtype=bool)
    for dest, row in enumerate(incoming):
        eligible[dest, list(row)] = True
    eligible = eligible.reshape(-1)
    tape = np.frombuffer(tape_path.read_bytes()[4:], dtype=[("cut", "u1"), ("x", "<f4", (width,))])
    x = torch.from_numpy(tape["x"].copy())
    reset = torch.from_numpy(tape["cut"].astype(bool))
    initial = graph.initial(1, "cpu")
    size = state_vector(initial).size
    truth, states = [], []
    torch_weights = []
    state = initial
    def tick(t, past):
        return graph.step(x[t:t + 1], past, reset[t:t + 1])

    with torch.inference_mode():
        for t in range(len(x)):
            output, state = tick(t, state)
            truth.append(output[0].numpy())
            states.append(state_vector(state))
            source = torch.nn.functional.rms_norm(x[t:t + 1, None], (width,), eps=1.e-6)
            torch_weights.append((graph._routes(source, graph.plan(x.device)) *
                                  graph.plan(x.device)[0]).reshape(-1).numpy())
    truth, states, torch_weights = np.stack(truth), np.stack(states), np.stack(torch_weights)
    prior_truth = np.fromfile(baseline_path, dtype="<f4").reshape(truth.shape)
    if not np.array_equal(truth, prior_truth):
        raise RuntimeError("The PyTorch reference differs from the original frozen stress replay")
    results, variant_outputs = {}, {}
    for name in ("native", "unfused_linear"):
        out = location / f"{model_path.parent.name}-{name}.f32"
        run(location / name / "probe", model_path, tape_path, out)
        trace = np.fromfile(out, dtype="<f4").reshape(len(x), width + size + slots ** 2)
        native_y, native_s, weights = np.split(trace, [width, width + size], axis=1)
        variant_outputs[name] = native_y
        delta = absolute_diff(native_y, truth)
        end, channel = map(int, np.unravel_index(delta.argmax(), delta.shape))
        begin = int(np.flatnonzero(tape["cut"][:end + 1])[-1])
        same_y, same_s = [], []
        with torch.inference_mode():
            for t in range(len(x)):
                past = initial if t == 0 else state_from_vector(native_s[t - 1], initial)
                local_y, local_s = tick(t, past)
                same_y.append(local_y[0].numpy())
                same_s.append(state_vector(local_s))
            # H[j] is the output at the error peak after injecting the C++ state
            # after j, with every subsequent tick executed by the original Torch graph.
            hybrid = [float(truth[end, channel])]
            for j in range(begin, end):
                past = state_from_vector(native_s[j], initial)
                for t in range(j + 1, end + 1):
                    output, past = tick(t, past)
                hybrid.append(float(output[0, channel]))
            hybrid.append(float(native_y[end, channel]))
        local_s_error = absolute_diff(native_s, np.stack(same_s))
        local_y_error = absolute_diff(native_y, np.stack(same_y))
        other = np.array(hybrid, dtype=np.float64)
        terms = np.diff(other)
        closures = [float(math.fsum(terms)), float(other[-1] - other[0])]
        assert closures[0] == closures[1]
        # The simplex also contains competitors with zero gain. Compare support
        # on every edge whose product could contribute to the graph output.
        weight_error = absolute_diff(weights, torch_weights)
        results[name] = dict(
            executable_sha256=digest(location / name / "probe"),
            peak_tick=end, peak_channel=channel, segment_reset_tick=begin, continuous_ticks=end - begin + 1,
            observed_error=float(delta[end, channel]),
            max_same_state_output_error=float(local_y_error.max()),
            max_same_state_carry_error=float(local_s_error.max()),
            first_reset_state_changed_floats=int(np.count_nonzero(local_s_error[0])),
            peak_error_output_ulp=float(delta[end, channel] / ulp_at(truth[end, channel])),
            max_route_weight_error=float(weight_error[:, eligible].max()),
            route_support_disagreements=int(np.count_nonzero(
                ((weights != 0) != (torch_weights != 0))[:, eligible])),
            peak_component_hybrid_terms=terms.tolist(),
            telescoping_signed_delta=closures[0],
            telescoping_absolute_upper_bound=float(math.fsum(np.abs(terms))),
            direct_peak_tick_roundoff=float(local_y_error[end, channel]),
            same_state_carry_linf_by_tick=local_s_error.max(axis=1).tolist(),
            accumulated_carry_linf_by_tick=absolute_diff(native_s, states).max(axis=1).tolist(),
            one_ulp=one_ulp(graph, tick, initial, states, truth, begin, end, channel),
        )
    results["max_native_vs_unfused_linear_output_error"] = float(
        absolute_diff(variant_outputs["native"], variant_outputs["unfused_linear"]).max())
    return dict(model_sha256=digest(model_path), tape_sha256=digest(tape_path), results=results)


def one_ulp(graph, tick, initial, states, truth, begin, end, channel):
    horizon = min(32, end - begin)
    if not horizon:
        return None
    inject_after = end - horizon
    source = states[inject_after]
    # Gradient ranks candidate state elements. Measurements below modify one
    # representable float and execute the original unmodified FP32 operators.
    fresh = state_from_vector(source, initial)
    floating = tuple(part.detach().clone().requires_grad_() for part in fresh[:-1])
    state = floating + (fresh[-1],)
    for t in range(inject_after + 1, end + 1):
        output, state = tick(t, state)
    grads = torch.autograd.grad(output[0, channel], floating, allow_unused=True)
    grad = np.concatenate([np.zeros(p.numel()) if g is None else g.detach().reshape(-1).numpy()
                           for p, g in zip(floating, grads, strict=True)])
    order = np.argsort(np.abs(grad) * ulp_at(source))[-12:][::-1]
    peak = dict(output_error=0.)
    with torch.inference_mode():
        for index in order:
            for direction in (-1, 1):
                perturbed = source.copy()
                perturbed[index] = np.nextafter(source[index], np.float32(direction * np.inf))
                state = state_from_vector(perturbed, initial)
                for t in range(inject_after + 1, end + 1):
                    output, state = tick(t, state)
                difference = abs(float(output[0, channel]) - float(truth[end, channel]))
                if difference > peak["output_error"]:
                    step = abs(float(perturbed[index]) - float(source[index]))
                    gain = difference / step
                    peak = dict(carry_index=int(index), direction=direction, input_ulp=step, output_error=difference,
                                output_ulp=difference / float(ulp_at(truth[end, channel])),
                                directional_gain=gain, log_directional_gain_per_tick=math.log(gain) / horizon)
        if "carry_index" in peak:
            slope = float(grad[peak["carry_index"]])
            peak.update(autograd_derivative=slope,
                        autograd_log_abs_gain_per_tick=math.log(abs(slope)) / horizon if slope else None,
                        autograd_output_row_l1=float(np.abs(grad).sum(dtype=np.float64)))
            start_of_previous = len(source) - initial[-2].numel()
            offset = peak["carry_index"] - start_of_previous
            if offset >= 0:
                slot, feature = divmod(offset, graph.width)
                peak.update(previous_output_slot=slot, previous_output_feature=feature)
                if graph.plan(torch.device("cpu"))[7][slot] == (slot,):
                    peak["output_error_with_self_loop_input_fixed"] = fixed_self_loop(
                        graph, tick, initial, source, inject_after, end, channel, slot,
                        peak["carry_index"], peak["direction"], truth[end, channel])
    return dict(inject_after_tick=inject_after, horizon=horizon, candidates_tested=2 * len(order), **peak)


def fixed_self_loop(graph, tick, initial, source, start, end, channel, slot, index, direction, truth):
    """Replace only the self-loop operand on every tick with its unperturbed value."""
    reference_mix = graph._mix
    recorded = []
    def record(node, basal, apical, *args):
        if node == slot:
            recorded.append(apical)
        return reference_mix(node, basal, apical, *args)

    state = state_from_vector(source, initial)
    with patch.object(graph, "_mix", record):
        for t in range(start + 1, end + 1):
            output, state = tick(t, state)
    assert float(output[0, channel]) == float(truth)
    assert len(recorded) == end - start
    perturbed = source.copy()
    perturbed[index] = np.nextafter(source[index], np.float32(direction * np.inf))
    state = state_from_vector(perturbed, initial)
    at_tick = iter(recorded)
    def fix(node, basal, apical, *args):
        return reference_mix(node, basal, next(at_tick) if node == slot else apical, *args)

    with patch.object(graph, "_mix", fix):
        for t in range(start + 1, end + 1):
            output, state = tick(t, state)
    return abs(float(output[0, channel]) - float(truth))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    location = CACHE / "speech-stress"
    runtime_hash = build_probes(location)
    sources = CACHE / "remote-results" / "SpeechCommands-v2" / "v3" / "0"
    records = {}
    for arm in ("UniformSelfOrg", "SiliconCostSelfOrg"):
        folder = sources / arm
        records[arm] = describe(folder / "terminal.bin", folder / "terminal-parity.input",
                                folder / "terminal-parity.torch-f32", location)
        print(arm, {n: x["observed_error"] for n, x in records[arm]["results"].items()
                    if isinstance(x, dict)}, flush=True)
    write(location / "evidence.json", dict(runtime_sha256=runtime_hash, compiler=PROBE_FLAGS,
                                          torch=str(torch.__version__), cases=records,
                                          probe_sha256=digest(HERE / "rk3588_stress_probe.py"),
                                          scope="Finite measured directions and two fixed tapes."))


if __name__ == "__main__":
    main()
