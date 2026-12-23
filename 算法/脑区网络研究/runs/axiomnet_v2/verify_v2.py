"""N1X FP32 contracts and host cost checks for each full task model."""
import argparse
from importlib.metadata import version
import platform
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from protocol import CACHE, HERE, make_model, lunar_policy, require_n1x
from common import cache_write
from delta_v2_cuda import delta
from models import parameters
from models_v2 import AxiomBlock, CANDIDATES, DUAL, matrix_reference, vector_reference
from task_models import TASKS, choose_width
from tracking import LENGTHS, multiplication, products
from vector_v2_cuda import vector

TOLERANCE = 1e-5
BENCHMARKS = ("Parity", "A4", "S5-v2", "Hopper-v5", "Walker2d-v5", "ETTm1-H96",
              "LunarLander-v3", "MQAR-256", "SpeechCommands-v2", "WikiText-2")


def error(a, b):
    value = float((a.detach() - b.detach()).abs().max())
    if not value <= TOLERANCE:
        raise AssertionError(f"Absolute FP32 error {value:.9g} exceeds {TOLERANCE:g}")
    return value


def compare_autograd(functions, inputs, reset, outputs, names):
    results = [f(*inputs, reset) for f in functions]
    weights = [torch.randn_like(x) * .05 for x in results[0][:outputs]]
    gradients = [torch.autograd.grad(sum((w * y).sum() for w, y in zip(weights, values)), inputs)
                 for values in results]
    return {
        "forward_max_abs": [error(*items) for items in zip(*results)],
        "gradients_max_abs": {name: error(a, b) for name, a, b in zip(names, *gradients)},
    }


def matrix_audit(dim, length):
    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    b, h = 3, 4
    q, k = (F.normalize(rand(b, length, h, dim), dim=-1) for _ in range(2))
    v = .4 * rand(b, length, h, dim)
    v[0, 2] *= 20
    logits = rand(b, length, h, 2)
    logits[..., 1] += 1
    logits[..., 0] += 3
    coeff = torch.tensor([3., .12, .04], device="cuda").repeat(h, 1)
    initial = rand(b, h, dim, dim) * .1
    reset = torch.zeros(b, length, device="cuda", dtype=torch.bool)
    reset[0, [2, 7]] = True
    reset[1, [0, 3]] = True
    samples = (q, k, v, logits, coeff, initial)
    names = ("query", "key", "value", "logits", "coefficients", "initial_matrix")
    audit = compare_autograd(
        (lambda *args: matrix_reference(*args, trace=True), lambda *args: delta(*args, trace=True)),
        tuple(x.requires_grad_() for x in samples), reset, 2, names
    )
    with torch.no_grad():
        read, state, trace = delta(*samples, reset, trace=True)
        mem, parts, values = initial, [], []
        for t in range(length):
            y, mem, measured = delta(*(x[:, t:t+1] for x in samples[:4]), coeff, mem,
                                      reset[:, t:t+1], trace=True)
            parts.append(y)
            values.append(measured)
        whole = (read, state, trace)
        streamed = (torch.cat(parts, 1), mem, torch.cat(values, 1))
        audit["kernel_stream_bitwise"] = all(torch.equal(a, b) for a, b in zip(whole, streamed))
        if not audit["kernel_stream_bitwise"]:
            raise AssertionError("Core recurrence must be bitwise identical for step inputs")
        changed = initial.clone()
        changed[1] = float("nan")
        y, m, tr = delta(q, k, v, logits, coeff, changed, reset, trace=True)
        audit["kernel_reset_bitwise"] = all(torch.equal(a[1], b[1]) for a, b in zip(whole, (y, m, tr)))
        if not audit["kernel_reset_bitwise"]:
            raise AssertionError("Matrix reset did not fully mask the prior episode")
    return audit


def vector_audit(size, length):
    b = 3
    u, r = (torch.randn(b, length, size, device="cuda").sigmoid() for _ in range(2))
    drive = torch.randn_like(u)
    w = torch.randn(size, size, device="cuda") * (.35 / size ** .5)
    initial = torch.randn(b, size, device="cuda").tanh()
    reset = torch.zeros((b, length), device="cuda", dtype=torch.bool)
    reset[0, [7, 8]] = True
    reset[1, 0] = True
    args = (u, r, drive, w, initial)
    result = compare_autograd(
        (lambda *a: (vector_reference(*a),), lambda *a: (vector(*a),)),
        tuple(x.requires_grad_() for x in args), reset, 1, ("update", "erase", "candidate", "weight", "initial")
    )
    with torch.no_grad():
        expected = vector(*args, reset)
        measured = []
        state = initial
        for t in range(length):
            part = vector(*(x[:, t:t+1] for x in args[:3]), w, state, reset[:, t:t+1])
            state = part[:, -1]
            measured.append(part)
        changed = initial.clone()
        changed[1] = float("nan")
        result["kernel_stream_bitwise"] = torch.equal(expected, torch.cat(measured, 1))
        result["kernel_reset_bitwise"] = torch.equal(expected[1], vector(u, r, drive, w, changed, reset)[1])
        result["max_abs_state"] = float(expected.abs().max())
        if not (result["kernel_stream_bitwise"] and result["kernel_reset_bitwise"]
                and result["max_abs_state"] <= 1):
            raise AssertionError("Bounded vector recurrence streaming/reset contract failed")
    return result


def block_audit(width, heads, dual, device):
    block = AxiomBlock(width, heads, dual=dual).to(device).eval()
    x = torch.randn(3, 19, width, device=device, requires_grad=True)
    reset = torch.zeros(3, 19, dtype=torch.bool, device=device)
    reset[0, [3, 9]] = True
    reset[1, [0, 2, 3, 14]] = True
    audit = {}
    if device == "cuda":
        args = (x, *block.parameters())
        state = tuple(p.uniform_(-.1, .1).requires_grad_() for p in block.initial(3, device))
        args += state
        out, last, _ = block(x, state, reset)
        weight = [torch.randn_like(p) for p in (out, *last)]
        loss = lambda y, fresh: sum((p * w).mean() for p, w in zip((y, *fresh), weight))
        fused = torch.autograd.grad(loss(out, last), args)
        block.fused = False
        expected, eager_last, _ = block(x, state, reset)
        eager = torch.autograd.grad(loss(expected, eager_last), args)
        audit["fused_vs_eager_output_max_abs"] = error(out, expected)
        audit["fused_vs_eager_grad_max_abs"] = max(error(a, b) for a, b in zip(fused, eager))
        block.fused = True

    with torch.inference_mode():
        out, last, trace = block(x, reset=reset, trace=True)
        state = None
        outputs, traces = [], []
        for t in range(x.shape[1]):
            y, state, v = block.step(x[:, t], state, reset[:, t], trace=True)
            outputs.append(y)
            traces.append(v)
        parts = []
        for row, cuts in zip(x, reset):
            starts = [0] + [t for t in cuts.nonzero().flatten().tolist() if t != 0]
            pieces = [block(row[None, a:b])[0] for a, b in zip(starts, starts[1:] + [x.shape[1]])]
            parts.append(torch.cat(pieces, 1))
        steps = torch.stack(outputs, 1)
        audit.update(step_max_abs=error(out, steps),
                     step_state_max_abs=max(error(a, b) for a, b in zip(last, state)),
                     step_trace_max_abs=error(trace, torch.stack(traces, 1)),
                     reset_max_abs=error(out, torch.cat(parts)),
                     block_step_bitwise=torch.equal(out, steps))
    return audit


def spectral_audit():
    dtype = torch.float64
    alpha = torch.linspace(.01, .9999, 64, dtype=dtype)
    beta = torch.linspace(.001, 1.999, 64, dtype=dtype)
    brake = torch.rand(64, dtype=dtype)
    damping = torch.rand(64, dtype=dtype)
    k = F.normalize(torch.randn(64, 8, dtype=dtype), dim=-1)
    identity = torch.eye(8, dtype=dtype)
    outer = k[:, :, None] * k[:, None, :]
    gain = beta * brake * damping
    transition = alpha[:, None, None] * (identity - gain[:, None, None] * outer)
    surplus = float((torch.linalg.matrix_norm(transition, ord=2) - alpha).max())
    reflect = identity - 2 * outer
    involution = float((reflect @ reflect - identity).abs().max())
    if surplus > 1e-12 or involution > 1e-12:
        raise AssertionError("Generalized Householder spectral contract failed")
    return {"largest_norm_minus_alpha": surplus, "reflection_square_minus_identity_max_abs": involution,
            "negative_direction_example": float(alpha[-1] * (1 - beta[-1] * .98 * .99))}


def group_audit():
    result = {}
    for name in LENGTHS:
        table = multiplication(name, "cpu")
        tokens = torch.randint(len(table), (8, 32))
        terms = [tokens[:, 0]]
        for token in tokens[:, 1:].T:
            terms.append(table[terms[-1], token])
        if not torch.equal(products(tokens, table), torch.stack(terms, 1)):
            raise AssertionError("Prefix composition disagrees with serial reference")
        result[name] = {"order": len(table), "commutes": torch.equal(table, table.T),
                        "identity_index": 0, "prefix_reference": "passed"}
    assert result["Parity"]["order"] == 2 and result["Parity"]["commutes"]
    assert result["A4"]["order"] == 12 and not result["A4"]["commutes"]
    assert result["S5-v2"]["order"] == 120 and not result["S5-v2"]["commutes"]
    return result


@torch.inference_mode()
def latency(model, x, reset=None):
    call = (lambda: model(x)) if reset is None else (lambda: model(x, reset, None))
    for _ in range(5):
        call()
    times = []
    for _ in range(40):
        start = time.perf_counter_ns()
        call()
        times.append((time.perf_counter_ns() - start) / 1000)
    return {"p50_us": float(np.percentile(times, 50)), "p95_us": float(np.percentile(times, 95)),
            "batch": 1, "length": x.shape[1], "samples_us": times}


def counted_macs(model, core, x, reset):
    # The core accounts for its own linears, convolution and three matrix
    # contractions. Count other Linear layers at their actual call shapes.
    seen = []
    def hook(layer, inputs, _):
        seen.append(inputs[0].numel() // layer.in_features * layer.in_features * layer.out_features)
    inside = {id(module) for module in core.modules()}
    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, torch.nn.Linear) and id(m) not in inside]
    with torch.inference_mode():
        model(x) if reset is None else model(x, reset, None)
    for h in hooks:
        h.remove()
    return sum(seen) + x.shape[1] * sum(block.macs() for block in core.blocks)


def costs():
    records = {}
    for name in BENCHMARKS:
        entries = records[name] = {}
        for family in ("AxiomNet", *CANDIDATES):
            if name == "LunarLander-v3":
                model = lunar_policy(family).eval()
                core = model.core
                x = torch.randn(1, 1, model.enc.in_features)
                reset = torch.zeros(1, 1, dtype=torch.bool)
            else:
                task = TASKS[name]
                width = choose_width(task, "AxiomNet")
                model = make_model(task, family, width).eval()
                core = model.backbone.axiom
                x = (torch.randint(task.inputs, (1, task.length)) if task.tokens else
                     torch.randn(1, task.length, task.inputs))
                reset = None
            entries[family] = {
                "parameters": parameters(model), "width": core.blocks[0].width,
                "macs_batch1_task_input": counted_macs(model, core, x, reset),
                "carry_elements_batch1": sum(x.numel() for x in core.initial(1, "cpu")),
                "host_cpu": latency(model, x, reset),
            }
        base = entries["AxiomNet"]["parameters"]
        for family in CANDIDATES:
            entries[family]["delta_vs_v1_pct"] = 100 * (entries[family]["parameters"] / base - 1)
            if abs(entries[family]["delta_vs_v1_pct"]) > 5:
                raise AssertionError(f"{name} {family} exceeds parameter budget")
        if abs(entries[DUAL]["parameters"] / entries[CANDIDATES[0]]["parameters"] - 1) > .05:
            raise AssertionError(f"{name} exceeds pairwise parameter budget")
        print(name, {k: v["parameters"] for k, v in entries.items()}, flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    require_n1x()
    torch.manual_seed(7347)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    matrices = {(12, 21), (14, 33), (16, 19), (22, 39), (32, 65)}
    vectors = {(24, 21), (28, 33), (44, 39), (88, 65)}
    for name in BENCHMARKS:
        if name == "LunarLander-v3":
            continue
        task = TASKS[name]
        width = choose_width(task, "AxiomNet")
        matrices.add((width // task.heads, 23))
        vectors.add((width // 2, 23))
    if args.quick:
        matrices, vectors = {(14, 33)}, {(28, 33)}
    audit = {
        "status": "passed",
        "device": {"gpu": torch.cuda.get_device_name(), "bytes": torch.cuda.get_device_properties(0).total_memory,
                   "cuda": torch.version.cuda, "host": platform.platform(),
                   "nvml": subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name,memory.total",
                                                    "--format=csv,noheader"], text=True).strip(),
                   "packages": {p: version(p) for p in ("torch", "triton", "gymnasium", "mujoco", "numpy", "box2d-py", "pygame-ce")}},
        "fp32_absolute_tolerance": TOLERANCE, "spectral": spectral_audit(), "groups": group_audit(),
        "matrix": {f"d{d}_l{n}": matrix_audit(d, n) for d, n in sorted(matrices)},
        "vector": {f"d{d}_l{n}": vector_audit(d, n) for d, n in sorted(vectors)},
    }
    audit["block"] = {f"{family}/{device}": block_audit(56, 4, family == DUAL, device)
                      for family in CANDIDATES for device in ("cpu", "cuda")}
    if not args.quick:
        audit["host_latency_method"] = "WSL CPU, FP32 eager inference, one Torch thread, batch 1, task-native input."
        audit["mac_method"] = "Dense linear, depthwise convolution, and recurrent matrix products. Elementwise operations excluded."
        audit["tasks"] = costs()
        audit["board_acceptance"] = "pending"
        stage = CACHE / "cost_audit.json"
        cache_write(stage, audit)
        stage.replace(HERE / stage.name)
    print({k: v for k, v in audit.items() if k != "tasks"}, flush=True)


if __name__ == "__main__":
    main()
