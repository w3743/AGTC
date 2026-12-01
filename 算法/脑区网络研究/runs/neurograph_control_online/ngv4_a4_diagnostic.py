"""Localize accumulated A4 replay error using the archived state-trace harness."""
import ast

import numpy as np
import torch


def diagnose(graph, checkpoint, folder, result, execute, replay, replay_inputs, command, flags, edge, sha):
    diagnostics = folder / "diagnostic"
    diagnostics.mkdir(exist_ok=True)
    templates = {}
    archived = edge / "rk3588_stress_probe.py"
    for node in ast.parse(archived.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in ("DUMP", "HARNESS"):
                templates[key] = ast.literal_eval(node.value)

    # Reuse the previously reviewed binary layout for carry and router traces.
    runtime = (edge / "rk3588_runtime.hpp").read_text(encoding="utf-8")
    runtime = runtime.replace("#include <limits>", "#include <limits>\n#include <ostream>")
    private = "private:\n    static constexpr std::size_t slots"
    if runtime.count(private) != 1:
        raise ValueError("Cannot locate the archived diagnostic state hook")
    (diagnostics / "runtime.hpp").write_text(runtime.replace(private, templates["DUMP"] + private),
                                            encoding="utf-8")
    cpp = diagnostics / "probe.cpp"
    cpp.write_text(templates["HARNESS"].replace("6, 96, 96, 4, 24", "6, 48, 96, 4, 12")
                   .replace("std::array<float, 96>", "std::array<float, 48>"), encoding="utf-8")
    binary, trace = diagnostics / "probe", diagnostics / "state-f32"
    # This single-geometry instrumentation triggers GCC's speculative inlining
    # diagnostic on the validated heads count. The audited runtime keeps -Werror.
    command("g++", *flags, "-Wno-error=array-bounds", cpp, "-o", binary)
    command(binary, folder / "model.ngv4", folder / "features.input", trace)

    x, cuts = replay_inputs(graph.width, 543)
    initial = graph.initial(1, "cpu")
    sizes = [t.numel() for t in initial[:-1]]
    state_size = sum(sizes)
    trace_rows = np.fromfile(trace, dtype="<f4").reshape(len(x), graph.width + state_size + (graph.n_max + 1) ** 2)
    outputs = trace_rows[:, :graph.width]
    original = np.fromfile(folder / "features.cpp-f32", dtype="<f4").reshape(outputs.shape)
    if not np.array_equal(outputs, original):
        raise ValueError("The instrumented replay changed native output")
    same_state = []
    with torch.inference_mode():
        for t in range(len(x)):
            prior = initial
            if t:
                carry = torch.from_numpy(trace_rows[t - 1, graph.width:graph.width + state_size].copy())
                prior = tuple(p.reshape(ref.shape) for p, ref in zip(carry.split(sizes), initial[:-1], strict=True))
                prior += (initial[-1],)
            want, _ = graph.step(x[t:t + 1], prior, cuts[t:t + 1])
            same_state.append(float(np.max(abs(want[0].numpy() - outputs[t]))))

    embedding = torch.load(checkpoint, weights_only=True, map_location="cpu")["input.weight"]
    features, resets = [], []
    for length in (32, 64, 128):
        generator = torch.Generator().manual_seed(48_000_013 + length)
        ids = torch.randint(len(embedding), (4, length), generator=generator)
        features.append(embedding[ids.flatten()])
        reset = torch.zeros_like(ids, dtype=torch.bool)
        reset[:, 0] = True
        resets.append(reset.flatten())
    embedded = replay(diagnostics / "token-embeddings", graph.step, execute,
                      torch.cat(features), torch.cat(resets))
    peak_tick = result["parity"]["location"][0]
    return dict(reference="Unmodified FP32 Torch initialized from native carry at each tick",
                same_state_peak_tick=int(np.argmax(same_state)), same_state_max_abs_diff=max(same_state),
                free_running_peak_tick=peak_tick, same_state_error_at_free_running_peak=same_state[peak_tick],
                same_state_abs_diff_by_tick=same_state, token_embedding_replay=embedded,
                token_protocol="4 independent CPU-generated words each at L32, L64 and L128, using trained embeddings",
                trace_sha256=sha(trace), archived_trace_harness_sha256=sha(archived))
