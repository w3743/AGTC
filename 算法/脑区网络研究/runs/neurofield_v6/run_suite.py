"""Run NeuroField v6 using the v5 OrthoBench recipes and task heads."""

import argparse
from functools import lru_cache, partial
from itertools import islice
import json
import math
import os
from pathlib import Path
import platform
from statistics import mean, median
import subprocess
import sys
import time
from unittest.mock import patch

import torch

from runs.neurofield_v2 import run_suite as v2
from runs.neurograph_v3 import protocol_ng as ng3
from . import model as field_model
from .model import NeuroFieldV6, StateV6, TraceV6

v1, train, vision = v2.v1, v2.train, v2.vision
PARITY, A4, MQAR, VISION, ETT, LUNAR = v2.PARITY, *v2.TASKS
TASKS, SEEDS, SETTINGS = v2.TASKS, v2.SEEDS, v2.SETTINGS
RUN_ORDER = (MQAR, VISION, PARITY, A4, ETT, LUNAR)
MODULE = "runs.neurofield_v6.run_suite"
FAMILY = "NeuroField v6"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / HERE.name
WARMUP_STEPS = 20
GEOMETRY = {
    PARITY: (32, 82, 4), A4: (32, 85, 4), MQAR: (64, 51, 4),
    VISION: (64, 53, 4), ETT: (64, 20, 4), LUNAR: (32, 59, 2),
}


class LanderPolicy(v1.LanderPolicy):
    family = FAMILY


def task_model(task, width, inner):
    _, _, layers = GEOMETRY[task]
    core = NeuroFieldV6(width, inner, layers=layers)
    if task == LUNAR:
        return LanderPolicy(core)
    if task == VISION:
        with patch.multiple(vision, V5=FAMILY, Backbone=lambda *_: core):
            model = vision.Classifier(FAMILY, width, inner)
    else:
        model = v2.recipe.v3.public.make_model(v2.recipe.v3.TASKS[task], "AxiomNet", width)
    model.backbone = v1.SequenceAdapter(core)
    return model


@lru_cache(maxsize=1)
def parameter_budgets():
    spec = json.loads((HERE.parents[1] / "ortho_bench" / "spec.json").read_text(encoding="utf-8"))
    # Parity is a prerequisite for A4 and has its own inherited protocol budget.
    return {PARITY: SETTINGS[PARITY][2], **{
        row["task"]: row["budget"] for row in spec["dimensions"]
        if row["id"] in ("a4", "mqar", "vision", "ett", "lunar")
    }}


@lru_cache(maxsize=None)
def geometry(task):
    """Validate the fixed, unpadded scan geometry against the complete task model budget."""
    width, inner, _ = GEOMETRY[task]
    budget = parameter_budgets()[task]
    with torch.device("meta"):
        model = task_model(task, width, inner)
    count = sum(p.numel() for p in model.parameters())
    if abs(count - budget) >= .05 * budget:
        raise ValueError(f"{task}: {count:,} parameters outside ±5% of {budget:,}")
    core = model.core if task == LUNAR else model.backbone.core
    return dict(width=width, inner=inner, layers=core.layers, columns=core.columns, heads=core.heads), count


def make(task):
    shape, _ = geometry(task)
    return task_model(task, shape["width"], shape["inner"])


def runtime():
    is_windows = platform.system() == "Windows"
    if not is_windows and (platform.machine() not in ("aarch64", "arm64")
                           or "microsoft-standard-wsl2" not in platform.release().lower()):
        raise RuntimeError("Expected WSL2 ARM64 with RTX Spark N1X or Windows with RTX 5070 Ti")
    if is_windows:
        from torch._inductor import config
        config.use_static_cuda_launcher = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device")
    host = ng3.hardware(allow_remote_gpu=is_windows)
    query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,pci.bus_id", "--format=csv,noheader"],
        encoding="utf-8",
    ).splitlines()
    if len(query) != 1:
        raise RuntimeError(f"Expected one GPU from nvidia-smi, found {query}")
    name, uuid, bus = (part.strip() for part in query[0].split(","))
    if host["gpu_name"] != name or not uuid.startswith("GPU-") or not bus:
        raise RuntimeError(f"CUDA device does not match nvidia-smi: {host['gpu_name']} / {query}")
    host["gpu_identity"] = dict(name=name, uuid=uuid, pci_bus_id=bus)
    host["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
    host["cublas_workspace_config"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    return host


def source_stamp():
    local = [HERE / name for name in ("model.py", "run_suite.py", "triton_scan.py", "local.sh", "remote.ps1")]
    return v2.source_stamp() | {p.relative_to(ROOT).as_posix(): vision.digest(p) for p in local}


def compare(expected, actual, named, upstream, limit):
    errors = []
    for want, got in zip(expected, actual, strict=True):
        error = (got - want).abs().max().item()
        if not math.isfinite(error) or error >= limit:
            raise AssertionError(f"FP32 maximum forward error {error:g} exceeds {limit:g}")
        errors.append(error)
    grads = torch.autograd.grad(actual, tuple(t for _, t in named), upstream)
    return max(errors), grads


def check_gradients(named, expected, actual):
    errors = {}
    for (name, _), want, got in zip(named, expected, actual, strict=True):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4,
                                   msg=lambda details: f"{name} gradient mismatch\n{details}")
        if not torch.count_nonzero(got).item():
            raise AssertionError(f"{name} gradient is all zero")
        errors[name] = (got - want).abs().max().item()
    return errors


def readout(result):
    y, state, trace = result
    return y, state.memory, state.hidden, state.spin, state.conv_tail, *trace


def stream(core, x, initial, reset, *, online_adapt=False):
    state, ys, traces = initial, [], []
    for token, cut in zip(x.unbind(1), reset.unbind(1), strict=True):
        y, state, values = core(token, state, cut, trace=True, online_adapt=online_adapt)
        ys.append(y)
        traces.append(values)
    trace = TraceV6(*(torch.cat(parts, dim=1) for parts in zip(*traces, strict=True)))
    return torch.stack(ys, dim=1), state, trace


def check_reset(core, x, initial, reset, *, reference):
    y, state, _ = core(x, initial, reset, reference=reference)
    # Row 0 last cut is one step from the end, row 1 last cut is two steps from the end.
    for row, cut, empty_taps in ((0, 10, 2), (1, 9, 1)):
        torch.testing.assert_close(state.conv_tail[row, :, :empty_taps],
                                   torch.zeros_like(state.conv_tail[row, :, :empty_taps]), atol=0, rtol=0)
        with torch.no_grad():
            # Keep the original GEMM dimensions and poison only the discarded history.
            poison = x.detach().clone()
            poison[row, :cut] = torch.nan
            poison_state = StateV6(*(t.detach().clone() for t in initial))
            for tensor in poison_state:
                tensor[row].fill_(torch.nan)
            clean_y, clean_state, _ = core(poison, poison_state, reset, reference=reference)
            torch.testing.assert_close(clean_y[row, cut:], y[row, cut:], atol=0, rtol=0)
            for want, got in zip(state, clean_state, strict=True):
                torch.testing.assert_close(got[row], want[row], atol=0, rtol=0)
        loss = y[row, cut:].square().mean() + sum(t[row].square().mean() for t in state)
        inputs = (x, *initial)
        gx, *gs = torch.autograd.grad(loss, inputs, retain_graph=row == 0)
        if torch.count_nonzero(gx[row, :cut]) or any(torch.count_nonzero(g[row]) for g in gs):
            raise AssertionError(f"Gradient leaked across reset at row {row}, step {cut}")
        if not torch.count_nonzero(gx[row, cut:]):
            raise AssertionError("Reset isolation check did not exercise the live inputs")


def verify(task):
    torch.manual_seed(20261204)
    model = make(task).cuda()
    core = model.core if task == LUNAR else model.backbone.core
    with torch.no_grad():
        for block in core.blocks:
            taps = block.conv_weight
            assert torch.count_nonzero(taps[:, :3]).item() == 0
            assert torch.eq(taps[:, 3], 1).all().item()
            # Exercise learned historical taps so the incoming tail has a live adjoint.
            taps[:, :3].copy_(taps.new_tensor([.02, -.03, .01]))
    x = torch.randn(3, 11, core.width, device="cuda", requires_grad=True)
    reset = torch.tensor([[0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1],
                          [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                          [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], device="cuda", dtype=torch.bool)
    zero = core.initial(len(x), x.device)
    identity = zero.spin.new_tensor([1., 0., 0., 0.]).expand_as(zero.spin)
    torch.testing.assert_close(zero.spin, identity, atol=0, rtol=0)
    noise = StateV6(*(torch.randn_like(t) * .25 for t in zero))
    noise = noise._replace(spin=torch.nn.functional.normalize(noise.spin, dim=-1))
    initial = StateV6(*(t.requires_grad_() for t in noise))
    reference = readout(core(x, initial, reset, trace=True, reference=True))
    targets = (("input", x), ("initial.memory", initial.memory), ("initial.hidden", initial.hidden),
               ("initial.spin", initial.spin), ("initial.conv_tail", initial.conv_tail), *core.named_parameters())
    upstream = tuple(torch.randn_like(t) / math.sqrt(t.numel()) for t in reference)
    expected = torch.autograd.grad(reference, tuple(t for _, t in targets), upstream)
    fused, fused_grad = compare(reference, readout(core(x, initial, reset, trace=True)),
                                targets, upstream, 1e-5)
    stepped, stepped_grad = compare(reference, readout(stream(core, x, initial, reset)),
                                   targets, upstream, 1e-5)
    gradients = check_gradients(targets, expected, fused_grad)
    stream_gradients = check_gradients(targets, expected, stepped_grad)
    _, beta, weights, _, spin_norm = TraceV6(*reference[-len(TraceV6._fields):])
    spin_norm_error = (spin_norm - 1).abs().max().item()
    assert spin_norm_error < 1e-5, spin_norm_error
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
    assert bool((weights > 0).all() and (beta > 0).all() and (beta < 2).all())
    assert bool((beta > 1).any() and (beta < 1).any())
    for force_reference in (False, True):
        check_reset(core, x, initial, reset, reference=force_reference)

    if task == LUNAR:
        inputs = (torch.randn(3, 11, 8, device="cuda"), reset, *(t.detach() for t in initial))
    elif task == VISION:
        inputs = (torch.randn(3, 64, model.embed.in_features, device="cuda"),)
    else:
        cfg = v2.recipe.v3.TASKS[task]
        inputs = (torch.randint(cfg.inputs, (3, cfg.length), device="cuda") if cfg.tokens else
                  torch.randn(3, cfg.length, cfg.inputs, device="cuda"),)

    def predict(*values):
        if task == LUNAR:
            return model(values[0], values[1], values[2:])[:2]
        return (model(*values),)

    original = core.forward

    def pure(*args, **kwargs):
        return original(*args, **kwargs, reference=True)

    with patch.object(core, "forward", pure):
        want = predict(*inputs)
    named = tuple(model.named_parameters())
    upstream = tuple(torch.randn_like(t) / math.sqrt(t.numel()) for t in want)
    expected_grads = torch.autograd.grad(want, tuple(t for _, t in named), upstream)
    wrapper, actual_grads = compare(want, predict(*inputs), named, upstream, 1e-4)
    wrapper_gradients = check_gradients(named, expected_grads, actual_grads)

    with v1.mixed_precision():
        outputs = predict(*inputs)
        mixed, mixed_state, _ = core(x, initial, reset)
    bf16_grads = torch.autograd.grad(outputs, tuple(t for _, t in named),
                                    tuple(torch.ones_like(t) / t.numel() for t in outputs))
    assert all(torch.isfinite(t).all().item() for t in (*outputs, mixed, *mixed_state, *bf16_grads))

    with torch.no_grad():
        training = core(x, initial, reset, trace=True)
        with patch.object(field_model, "online_scan", partial(field_model.online_scan, adapt=False)):
            frozen_online = core(x, initial, reset, trace=True, online_adapt=True)
        frozen_values = (*readout(frozen_online), frozen_online[1].slow_memory)
        training_values = (*readout(training), training[1].slow_memory)
        torch.testing.assert_close(frozen_values, training_values, atol=0, rtol=0)
    online = core(x, zero, reset, trace=True, online_adapt=True)
    online_reference = core(x, zero, reset, trace=True, online_adapt=True, reference=True)
    online_ticks = stream(core, x, zero, reset, online_adapt=True)
    online_values = (*readout(online), online[1].slow_memory)
    assert all(not a.requires_grad and torch.isfinite(a).all().item() for a in online_values)
    online_errors = []
    for other in (online_reference, online_ticks):
        expected_online = (*readout(other), other[1].slow_memory)
        torch.testing.assert_close(online_values, expected_online, atol=1e-5, rtol=0)
        online_errors.append(max((a - b).abs().max().item()
                                 for a, b in zip(online_values, expected_online, strict=True)))
    slow_norm = online[1].slow_memory.norm().item()
    hidden_norm = online[1].hidden.norm().item()
    assert slow_norm > 0 and hidden_norm > 0 and not any(p.grad is not None for p in model.parameters())
    # A nonzero incoming slow state must be discarded at an episode boundary.
    fresh = core(x[:, -1:], zero, online_adapt=True)
    cut = torch.tensor([True, True, False], device=x.device)
    restarted = core(x[:, -1:], online[1], cut, online_adapt=True)
    fresh_values = tuple(t[:2] for t in (fresh[0], *fresh[1]))
    restarted_values = tuple(t[:2] for t in (restarted[0], *restarted[1]))
    torch.testing.assert_close(fresh_values, restarted_values, atol=0, rtol=0)
    restart_error = max((a - b).abs().max().item()
                        for a, b in zip(fresh_values, restarted_values, strict=True))

    if task not in (LUNAR, VISION) and v2.recipe.v3.TASKS[task].tokens:
        with torch.no_grad():
            tokens = inputs[0]
            predictions = predict(tokens)[0]
            torch.testing.assert_close(model(tokens, (slice(None), -1)), predictions[:, -1], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(model(tokens[:, :11]), predictions[:, :11], atol=1e-6, rtol=1e-5)

    with torch.inference_mode(), v1.mixed_precision():
        runner = v1.Inference()
        runner(predict, *inputs)
        updated = (inputs[0].roll(1, dims=0), *inputs[1:])
        captured, eager = runner(predict, *updated), predict(*updated)
        torch.testing.assert_close(captured, eager, atol=1e-5, rtol=1e-4)
        graph_error = max((a - b).abs().max().item() for a, b in zip(captured, eager, strict=True))
    result = dict(fused_forward_max_abs=fused, streamed_forward_max_abs=stepped,
                  full_model_forward_max_abs=wrapper, fused_gradient_max_abs=gradients,
                  streamed_gradient_max_abs=stream_gradients, full_model_gradient_max_abs=wrapper_gradients,
                  zero_reset_gradient=True, exact_reset_tail=True, bf16_finite=True, inference_graph=True,
                  inference_graph_max_abs=graph_error, frozen_online_max_abs=0.,
                  online_reference_max_abs=online_errors[0],
                  online_stream_max_abs=online_errors[1], online_restart_max_abs=restart_error,
                  spin_norm_max_abs=spin_norm_error,
                  online_slow_norm=slow_norm, online_hidden_norm=hidden_norm)
    print(f"{task}: forward {max(fused, stepped, wrapper):.3g}, "
          f"grad {max((*gradients.values(), *stream_gradients.values(), *wrapper_gradients.values())):.3g}, "
          f"slow norm {slow_norm:.3g}; reset, BF16 and inference graph passed", flush=True)
    return result


class Audit:
    """Summarize the v6 trace over the same benchmark samples used by v5."""

    def __init__(self):
        self.count = 0
        self.totals = {}

    def add(self, trace, mask=None):
        for name, tensor in zip(TraceV6._fields, trace, strict=True):
            values = tensor.flatten(0, 1) if mask is None else tensor[mask.to(tensor.device)]
            total = values.sum(0, dtype=torch.float64).cpu()
            self.totals[name] = self.totals[name] + total if name in self.totals else total
        self.count += len(values)

    def result(self):
        return dict(samples=self.count, **{name: (total / self.count).tolist()
                                          for name, total in self.totals.items()})


def mechanism(core):
    return dict(alpha_bias=[b.alpha_bias.tolist() for b in core.blocks],
                beta_bias=[b.beta_bias.tolist() for b in core.blocks],
                z_bias=[b.z_bias.tolist() for b in core.blocks],
                gamma_q=[b.gamma_q.tolist() for b in core.blocks],
                gamma_v=[b.gamma_v.tolist() for b in core.blocks],
                gamma_k=[b.gamma_k.tolist() for b in core.blocks],
                spin_bias=[b.spin_bias.tolist() for b in core.blocks],
                gamma_s=[b.gamma_s.tolist() for b in core.blocks],
                spin_residual_scale=[b.spin_residual_scale for b in core.blocks],
                layer_scale=[b.layer_scale.tolist() for b in core.blocks],
                tau=[b.tau.item() for b in core.blocks])


def lunar(seed, path):
    model = initial = None

    def factory(task):
        nonlocal model, initial
        model = make(task)
        initial = mechanism(model.core)
        return model

    with patch.multiple(v2, make=factory, FAMILY=FAMILY, Trace=TraceV6), patch.object(v1, "Audit", Audit):
        result = v2.lunar(seed, path)
    return result | {"mechanism": {"initial": initial, "selected": mechanism(model.core)}}


def run_supervised(task, seed, path, count, lr):
    data = v1.vision_data() if task == VISION else v2.forecast_data() if task == ETT else None
    run = v2.Supervised(task, seed, path, lambda: make(task), count, lr)
    core = run.model.backbone.core
    initial = mechanism(core) if run.position == 0 else v1.read(path / "initial.json")
    v1.write(path / "initial.json", initial)
    if task == VISION:
        result = v1.cifar(run, data) | {"dataset_sha256": data.sha256}
    elif task == MQAR:
        result = v1.mqar(run)
    elif task == ETT:
        result = v2.forecast(run, data)
    else:
        result = v1.tracking(run)
    if task != PARITY:
        audit = v2.audit_forecast if task == ETT else v1.audit_supervised
        started = time.monotonic()
        with patch.object(v1, "Audit", Audit):
            evidence = audit(run, data)
        result.update(audit=evidence, audit_seconds=time.monotonic() - started,
                      mechanism={"initial": initial, "selected": mechanism(core)})
    return result, run.best


def trial(task, seed, host, stamp, keep_checkpoints=False):
    shape, count = geometry(task)
    budget, lr = parameter_budgets()[task], SETTINGS[task][3]
    path = CACHE / "full" / task / f"s{seed}"
    profile = dict(task=task, seed=seed, family=FAMILY, width=shape["width"], inner=shape["inner"],
                   lr=lr, budget=budget, parameters=count, architecture=shape, runtime=host, sources=stamp)
    if task == ETT:
        profile["dataset_sha256"] = v2.task_data(ETT)["ETTm1.csv"]
    if task == LUNAR:
        profile["environment"] = v2.task_data(LUNAR)
    destination, protocol = path / "result.json", path / "protocol.json"
    with v1.trial_lock(path):
        if protocol.exists() and v1.read(protocol) != profile:
            raise ValueError(f"Cache protocol changed: {path}")
        if not destination.exists():
            v1.write(protocol, profile)
            before = v1.gpu_sample()
            started = time.monotonic()
            print(f"{task} s{seed}: full budget, {count:,} parameters", flush=True)
            if task == LUNAR:
                result, checkpoint = lunar(seed, path), path / "checkpoint.pt"
            else:
                result, checkpoint = run_supervised(task, seed, path, count, lr)
            result.update(profile, gpu_before=before, gpu_after=v1.gpu_sample(),
                          checkpoint_sha256=vision.digest(checkpoint),
                          current_invocation_seconds=time.monotonic() - started)
            v1.write(destination, result)
        prune = ("resume.bin", "resume.pt") + (() if keep_checkpoints else ("selected.bin", "checkpoint.pt"))
        for name in prune:
            (path / name).unlink(missing_ok=True)
        result = v1.read(destination)
    print(f"{task} s{seed}: {result['test']}; {result['elapsed_seconds']:.2f} s", flush=True)
    if task == PARITY:
        passed = set(result["test"]) == {"L32", "L64", "L128", "L256"} and all(
            value == 1. for value in result["test"].values())
        print(f"Parity s{seed}: {'PASS' if passed else 'FAIL'}", flush=True)


def warmup(version, host):
    if host["remote_gpu"]:
        raise RuntimeError("The comparative warmup runs only on local N1X")
    stamp = source_stamp()
    if version == "v5":
        from runs.neurofield_v5 import run_suite as baseline
        factory, count = lambda: baseline.make(MQAR), baseline.geometry(MQAR)
        stamp = stamp | baseline.source_stamp()
    else:
        factory, count = lambda: make(MQAR), geometry(MQAR)[1]

    path = CACHE / "warmup"
    schedule = train.schedule(MQAR, "full")
    lr = SETTINGS[MQAR][3]
    # The first training epoch has seed 0 and the initial LR from the official schedule.
    run = v2.Supervised(MQAR, 0, path / version, factory, count, lr)
    run.model.train()
    train.set_seed(0)
    run.lr.fill_(lr / schedule.warmup)
    data = train.open_data(MQAR, "cuda")
    batches = data.batches("train", schedule.batch, train.generator(0), steps=WARMUP_STEPS)
    before = v1.gpu_sample()
    torch.cuda.synchronize()
    started = time.perf_counter()
    checkpoints, losses, times = [], [], []
    for x, y, indices in islice(batches, WARMUP_STEPS):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        loss = run.runner(x, y, *indices)
        end.record()
        checkpoints.append((begin, end))
        losses.append(loss.clone())
        times.append(time.perf_counter() - started)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    step_ms = [begin.elapsed_time(end) for begin, end in checkpoints]
    loss_values = torch.stack(losses).tolist()
    if len(step_ms) != WARMUP_STEPS or not all(map(math.isfinite, loss_values)):
        raise AssertionError(f"{version}: incomplete training steps or nonfinite loss")
    counts = run.runner.counts
    if counts != dict(eager=2, watch=0, captures=1, replays=WARMUP_STEPS - 2):
        raise AssertionError(f"{version}: unexpected CUDA Graph counts {counts}")
    tokens = x.numel()
    replay = step_ms[3:]  # Exclude two eager steps and the capture step.
    result = dict(version=version, steps=WARMUP_STEPS, batch=schedule.batch, sequence=x.size(1), seed=0, lr=lr,
                  parameters=count, elapsed_seconds=elapsed, tokens_per_second=WARMUP_STEPS * tokens / elapsed,
                  replay_mean_ms=mean(replay), replay_median_ms=median(replay),
                  replay_tokens_per_second=1000 * tokens / mean(replay),
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20, cuda_graph=counts,
                  step_cuda_ms=step_ms, step_enqueued_seconds=times, losses=loss_values,
                  runtime=host, precision="BF16 autocast", sources=stamp, gpu_before=before, gpu_after=v1.gpu_sample())
    v1.write(path / f"{version}.json", result)
    print(f"{version}: {elapsed:.3f} s / {WARMUP_STEPS} steps, "
          f"{result['tokens_per_second']:,.0f} tokens/s end-to-end, "
          f"{result['replay_tokens_per_second']:,.0f} tokens/s CUDA Graph replay, "
          f"{result['peak_allocated_mib']:.1f} MiB allocated", flush=True)


def print_geometry():
    for task in (PARITY, *TASKS):
        shape, count = geometry(task)
        budget = parameter_budgets()[task]
        print(f"{task:<16} {'/'.join(str(value) for value in shape.values()):<16} "
              f"{count:>8,} / {budget:>7,} ({count / budget - 1:+.2%})")


def main():
    global CACHE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("geometry", "verify", "warmup", "screen", "pipeline"))
    parser.add_argument("tasks", nargs="*", metavar="TASK")
    parser.add_argument("--seed", type=int, choices=SEEDS, help=argparse.SUPPRESS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--no-report", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--keep-checkpoints", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--warmup-version", choices=("v5", "v6"), help=argparse.SUPPRESS)
    parser.add_argument("--cache", type=Path, help="override the v6 results and equivalence directory")
    args = parser.parse_args()
    cache_args = []
    if args.cache is not None:
        CACHE = args.cache.expanduser().resolve()
        cache_args = ["--cache", str(CACHE)]
    if set(args.tasks) - {*TASKS, PARITY}:
        parser.error("Unknown task. Choose from " + ", ".join((PARITY, *TASKS)))
    if args.seed is not None and (args.action not in ("pipeline", "screen") or len(args.tasks) != 1):
        parser.error("--seed requires one pipeline or screen task")
    if args.action == "geometry":
        print_geometry()
        return

    torch.set_float32_matmul_precision("highest")
    if args.action in ("verify", "screen", "pipeline"):
        # Long-horizon state tracking is sensitive to small changes between identical seeds.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch._dynamo.config.recompile_limit = 128
    torch._dynamo.config.accumulated_recompile_limit = 512
    if args.action == "warmup":
        if args.tasks not in ([], [MQAR]):
            parser.error("warmup only supports MQAR-256")
        if args.warmup_version:
            warmup(args.warmup_version, runtime())
            return
        with v1.trial_lock(ROOT / ".cache" / "ortho_bench" / "gpu_n1x"):
            for version in ("v6", "v5"):
                subprocess.run([sys.executable, "-u", "-m", MODULE, "warmup",
                                "--warmup-version", version, *cache_args], check=True)
            old, new = (v1.read(CACHE / "warmup" / f"{version}.json") for version in ("v5", "v6"))
            speedup = {metric: new[metric] / old[metric] for metric in
                       ("tokens_per_second", "replay_tokens_per_second")}
            v1.write(CACHE / "warmup" / "comparison.json", dict(v5=old, v6=new, speedup=speedup))
            print(f"v6/v5: {speedup['tokens_per_second']:.2f}x end-to-end, "
                  f"{speedup['replay_tokens_per_second']:.2f}x CUDA Graph replay", flush=True)
        return

    selected = args.tasks or list((PARITY, *TASKS) if args.action == "verify" else RUN_ORDER)
    if args.action in ("screen", "pipeline") and args.seed is None:
        if A4 in selected and PARITY not in selected:
            selected = [PARITY, *selected]
        for task in selected:
            for seed in args.seeds:
                cmd = [sys.executable, "-u", "-m", MODULE, args.action, task, "--seed", str(seed)]
                if args.keep_checkpoints:
                    cmd.append("--keep-checkpoints")
                subprocess.run([*cmd, *cache_args], check=True)
        return

    host, stamp = runtime(), source_stamp()
    tag = "rtx5070ti" if host["remote_gpu"] else "n1x"
    with v1.trial_lock(ROOT / ".cache" / "ortho_bench" / f"gpu_{tag}"):
        path = CACHE / f"equivalence_{tag}.json"
        prior = v1.read(path) if path.exists() else {}
        records = prior["records"] if prior.get("sources") == stamp and prior.get("runtime") == host else {}
        for task in selected:
            if args.action == "verify" or task not in records:
                records[task] = verify(task)
                v1.write(path, dict(sources=stamp, runtime=host, records=records))
        if args.seed is not None:
            trial(selected[0], args.seed, host, stamp, keep_checkpoints=args.keep_checkpoints)


if __name__ == "__main__":
    main()
