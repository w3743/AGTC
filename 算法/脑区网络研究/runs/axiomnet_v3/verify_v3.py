"""FP32 recurrence, streaming, reset and rollout graph checks on WSL/N1X."""
from importlib.metadata import version
import platform
import subprocess
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from delta_v3_cuda import delta_v3
from models_v3 import AxiomBlockV3, CANDIDATES, UNIFIED, delta_reference
from protocol_v3 import BONUS, CACHE, FINAL_TASKS, LUNAR, PPO, TASKS, configuration, make_model, require_n1x
from common import cache_write
from run_v3 import sources
from stream_v2 import capture_policy_steps
from verify_v2 import group_audit

TOLERANCE = 1e-5


def errors(actual, expected):
    return max(float((left.detach() - right.detach()).abs().max())
               for left, right in zip(actual, expected, strict=True))


def check(name, value, threshold=TOLERANCE):
    if not np.isfinite(value) or value > threshold:
        raise AssertionError(f"{name}: {value} > {threshold}")
    return value


def matrix_audit(dim):
    device = "cuda"
    shape = (3, 67, 4, dim)
    params = [F.normalize(torch.randn(shape, device=device), dim=-1) for _ in range(2)]
    params.extend([torch.randn(shape, device=device) * .25,
                   torch.randn((*shape[:-1], 2), device=device) * .4,
                   torch.randn(4, 2, device=device) * .08,
                   torch.tensor([1.0474, 1.3, 1.8, 1.999], device=device),
                   torch.randn(3, 4, dim, dim, device=device) * .1])
    inputs = tuple(x.requires_grad_() for x in params)
    reset = torch.rand(shape[:2], device=device) < .12
    reset[0, 21], reset[1, 0] = True, False
    y, carry, trace = delta_v3(*inputs, reset, True)
    weights = [torch.randn_like(x) / x.numel() ** .5 for x in (y, carry)]
    fused_grads = torch.autograd.grad(sum((x * w).sum() for x, w in zip((y, carry), weights)), inputs)
    want = delta_reference(*inputs, reset, True)
    eager_grads = torch.autograd.grad(sum((x * w).sum() for x, w in zip(want[:2], weights)), inputs)
    with torch.inference_mode():
        q, k, v, gates, coeff, max_beta, initial = inputs
        streamed, state = [], initial
        for a, b in ((0, 1), (1, 29), (29, 67)):
            out, state, _ = delta_v3(q[:, a:b], k[:, a:b], v[:, a:b], gates[:, a:b],
                                      coeff, max_beta, state, reset[:, a:b])
            streamed.append(out)
        cut = 21
        isolated = delta_v3(q[:1, cut:], k[:1, cut:], v[:1, cut:], gates[:1, cut:],
                            coeff, max_beta, torch.zeros_like(initial[:1]), reset[:1, cut:])[0]
    return dict(forward_max_abs=check("matrix forward", errors((y, carry, trace), want)),
                gradient_max_abs=check("matrix backward", errors(fused_grads, eager_grads)),
                streaming_max_abs=check("matrix streaming", errors((y, carry), (torch.cat(streamed, 1), state)), 0),
                reset_isolation_max_abs=check("matrix reset", errors((y[:1, cut:],), (isolated,)), 0))


def block_audit(family, device, width, heads, inner):
    block = AxiomBlockV3(width, heads, inner, family == UNIFIED).to(device)
    x = torch.randn(3, 35, width, device=device).requires_grad_()
    initial = tuple((torch.randn_like(v) * .1).requires_grad_() for v in block.initial(3, device))
    reset = torch.zeros(x.shape[:2], device=device, dtype=torch.bool)
    reset[0, [0, 12]], reset[1, [6, 20]] = True, True
    record = {}
    if device == "cuda":
        inputs = (x, *initial, *block.parameters())
        actual, state, trace = block(x, initial, reset, True)
        weights = [torch.randn_like(v) for v in (actual, *state)]
        grad = torch.autograd.grad(sum((v * w).mean() for v, w in zip((actual, *state), weights)), inputs)
        block.fused = False
        want, want_state, ref_trace = block(x, initial, reset, True)
        ref_grad = torch.autograd.grad(sum((v * w).mean() for v, w in zip((want, *want_state), weights)), inputs)
        block.fused = True
        record["forward_max_abs"] = check("fused block forward", errors((actual, *state, trace),
                                                                      (want, *want_state, ref_trace)))
        record["gradient_max_abs"] = check("fused block backward", errors(grad, ref_grad))
        chunks, update = [], initial
        for x_chunk, resets in zip(x.split(9, 1), reset.split(9, 1), strict=True):
            y_chunk, update, _ = block(x_chunk, update, resets)
            chunks.append(y_chunk)
        stream_grad = torch.autograd.grad(
            sum((v * w).mean() for v, w in zip((torch.cat(chunks, 1), *update), weights)), inputs)
        record["stream_gradient_max_abs"] = check("block chunk backward", errors(grad, stream_grad))
        # A reset at position zero cuts the gradient to all incoming state for that lane.
        record["reset_lane_gradient_max_abs"] = check(
            "reset lane gradient", max(float(v[0].abs().max()) for v in grad[1:1 + len(initial)]), 0)
    with torch.inference_mode():
        actual, last, trace = block(x, initial, reset, True)
        read, traces, state = [], [], initial
        for t in range(x.shape[1]):
            out, state, vals = block.step(x[:, t], state, reset[:, t], True)
            read.append(out)
            traces.append(vals)
        streamed_state = state
        isolated, isolated_state, _ = block(x[1:2, 20:])
        full_gru, full_state, _ = block(x)
        state = None
        chunked = []
        for chunk in x.split(9, dim=1):
            output, state, _ = block(chunk, state)
            chunked.append(output)
        streamed = torch.stack(read, 1)
        record.update(
            streaming_max_abs=check("block streaming", errors((actual, *last, trace),
                                                              (streamed, *streamed_state, torch.stack(traces, 1)))),
            streaming_bitwise=torch.equal(streamed, actual),
            reset_max_abs=check("block reset isolation", errors((actual[1:2, 20:], *(z[1:2] for z in last)),
                                                               (isolated, *isolated_state))),
            chunk_max_abs=check("block chunks", errors((full_gru, *full_state), (torch.cat(chunked, 1), *state))),
        )
    return record


def graph_audit(name, family, batch):
    width, inner, _ = configuration(name, family)
    model = make_model(name, family, width, inner).cuda().eval()
    direct = model.forward
    capture_policy_steps(model)
    with torch.inference_mode():
        state = reference = None
        max_abs = 0
        for i in range(8):
            obs = torch.randn(batch, 1, TASKS[name].inputs, device="cuda")
            reset = torch.rand(batch, 1, device="cuda") < .2
            if i == 4:
                model.actor.bias.add_(.01)
            logits, value, state = model(obs, state, reset, True)
            expected, critic, reference = direct(obs, reference, reset, True)
            max_abs = max(max_abs, errors((logits, value, *state), (expected, critic, *reference)))
    return {"batch": batch, "steps": 8, "max_abs": check("policy graph", max_abs), "bitwise": max_abs == 0}


@torch.inference_mode()
def gru_backend_audit():
    block = AxiomBlockV3(48, 4, 96, unified=True).cuda()
    x = torch.randn(4, 32, 48, device="cuda")
    block(x)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        block(x)
    operations = {entry.key for entry in profile.key_averages()}
    if "aten::_cudnn_rnn" not in operations:
        raise AssertionError("Unified contiguous span did not invoke the cuDNN GRU")
    return {"contiguous_cuda_span": "aten::_cudnn_rnn", "batch": 4, "steps": 32, "width": 48}


def spectral_audit():
    k = F.normalize(torch.randn(64, 13, dtype=torch.float64), dim=-1)
    s = torch.linspace(-30, 30, 64, dtype=k.dtype)
    alpha = torch.sigmoid(s)
    beta = (1 + s.sigmoid()) * s.sigmoid()
    projection = k[:, :, None] * k[:, None, :]
    eye = torch.eye(k.shape[-1], dtype=k.dtype)
    transition = alpha[:, None, None] * (eye - beta[:, None, None] * projection)
    bound = (torch.linalg.matrix_norm(transition, ord=2) - alpha).abs().max()
    reflection = eye - 2 * projection
    involution = (reflection @ reflection - eye).abs().max()
    return {"spectral_bound_max_abs": check("frozen spectral bound", float(bound), 1e-12),
            "reflection_square_max_abs": check("reflection identity", float(involution), 1e-12),
            "initial_max_beta": 1 + torch.sigmoid(torch.tensor(-3., dtype=k.dtype)).item(),
            "near_limit_beta": float(beta[-1]), "near_limit_key_eigenvalue": float(alpha[-1] * (1 - beta[-1]))}


@torch.inference_mode()
def cost(name, family):
    width, inner, n = configuration(name, family)
    task = TASKS[name]
    model = make_model(name, family, width, inner).eval()
    if name == LUNAR:
        x, core = torch.randn(1, 1, task.inputs), model.core
        state = model.initial(1, "cpu")
        reset = torch.zeros((1, 1), dtype=torch.bool)
        call = lambda: model(x, reset, state)
    else:
        core = model.backbone.axiom
        if task.group == "vision":
            x = torch.randn(1, 3, 32, 32)
        elif task.tokens:
            x = torch.randint(task.inputs, (1, task.length))
        else:
            x = torch.randn(1, task.length, task.inputs)
        call = lambda: model(x)
    recorded = []

    def count(layer, inputs, output):
        if isinstance(layer, nn.Conv2d):
            recorded.append(output.numel() * layer.in_channels * np.prod(layer.kernel_size) // layer.groups)
        else:
            recorded.append(inputs[0].numel() * layer.out_features)

    internal = set(core.modules())
    hooks = [m.register_forward_hook(count) for m in model.modules()
             if isinstance(m, (nn.Linear, nn.Conv2d)) and m not in internal]
    call()
    for hook in hooks:
        hook.remove()
    for _ in range(5):
        call()
    samples = []
    for _ in range(40):
        start = perf_counter_ns()
        call()
        samples.append((perf_counter_ns() - start) / 1000)
    return dict(parameters=n, width=width, heads=task.heads, ffn_inner=inner, target=task.target,
                parameter_delta_pct=100 * (n / task.target - 1), input_shape=list(x.shape),
                core_macs_per_step=sum(block.macs() for block in core.blocks),
                macs_batch1=int(sum(recorded) + task.length * sum(block.macs() for block in core.blocks)),
                carry_scalars=sum(s.numel() for s in core.initial(1, "cpu")),
                host_cpu={"p50_us": float(np.percentile(samples, 50)), "p95_us": float(np.percentile(samples, 95)),
                          "samples_us": samples})


def verify():
    require_n1x()
    torch.manual_seed(7347)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    all_tasks = (*FINAL_TASKS, BONUS)
    dims = {configuration(name, family)[0] // TASKS[name].heads for name in all_tasks for family in CANDIDATES}
    kernels = {dim: matrix_audit(dim) for dim in sorted(dims)}
    blocks = {f"{family}/{device}": block_audit(family, device, *shape) for family in CANDIDATES
              for device in ("cpu", "cuda") for shape in [(56, 4, 84 if family == UNIFIED else 112)]}
    graphs = {f"{name}/{family}/b{batch}": graph_audit(name, family, batch) for name in PPO
              for family in CANDIDATES for batch in (32, 50)}
    print("FP32 recurrence, block and policy graph checks passed", flush=True)
    costs = {}
    for name in all_tasks:
        costs[name] = {family: cost(name, family) for family in CANDIDATES}
        sizes = [v["parameters"] for v in costs[name].values()]
        if max(sizes) / min(sizes) > 1.10:
            raise AssertionError(f"Pairwise parameter spread exceeds 10% for {name}: {sizes}")
        print(name, sizes, flush=True)
    nvml = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,uuid", "--format=csv,noheader,nounits"], text=True
    ).strip().splitlines()
    n1x = next(row for row in nvml if "N1X" in row)
    _, memory_mib, uuid = [field.strip() for field in n1x.split(",")]
    audit = dict(
        status="passed", source_sha256=sources(), fp32_abs_tolerance=TOLERANCE,
        matrix=kernels, block=blocks, mujoco_graph=graphs, gru_backend=gru_backend_audit(),
        spectral=spectral_audit(), groups=group_audit(), tasks=costs,
        device={"gpu": torch.cuda.get_device_name(),
                "cuda_reported_total_bytes": torch.cuda.get_device_properties(0).total_memory,
                "nvml_total_mib": int(memory_mib), "nvml_uuid": uuid,
                "cpu_architecture": platform.machine(), "host": platform.platform(), "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                "packages": {key: version(key) for key in ("torch", "triton", "gymnasium", "mujoco", "numpy", "box2d-py")}},
        host_latency_method="WSL torch eager FP32 CPU inference, one thread, batch 1, 5 warmups and 40 calls.",
        mac_method="Dense and convolution products, both GRU affine transforms, three delta matrix products. "
                   "Elementwise operations, bias additions and lookups excluded.",
        board_acceptance="pending",
    )
    cache_write(CACHE / "cost_audit.json", audit)
    return audit


if __name__ == "__main__":
    verify()
