"""Preflight complete-model budgets, host latency and local FP32 parity."""
import argparse
from importlib.metadata import version
import platform
import subprocess
import time

import numpy as np
import torch

from data import HERE, atomic_json, hashes
from fair_models import ANCHORS, FAMILIES, Backbone
from task_models import TASKS, choose_width, families, make_model, parameters
from train import require_n1x, set_seed


def example(task, device):
    if task.group == "vision":
        return torch.zeros(1, 3, 32, 32, device=device)
    if task.tokens:
        return torch.zeros(1, task.length, dtype=torch.long, device=device)
    return torch.zeros(1, task.length, task.inputs, device=device)


@torch.inference_mode()
def latency(model, task):
    model.eval()
    x = example(task, "cpu")
    runs = 12 if task.length >= 1000 else 30
    for _ in range(3):
        model(x)
    times = []
    for _ in range(runs):
        before = time.perf_counter_ns()
        model(x)
        times.append((time.perf_counter_ns() - before) / 1000)
    return {"p50_us": float(np.percentile(times, 50)), "p95_us": float(np.percentile(times, 95)),
            "samples": runs, "length": task.length, "batch": 1, "torch_threads": torch.get_num_threads()}


def max_error(a, b):
    torch.testing.assert_close(a, b, rtol=2e-5, atol=1e-5)
    return float((a - b).abs().max())


@torch.no_grad()
def parity(family, device, width, heads):
    model = Backbone(family, width, 2, heads).to(device).eval()
    x = torch.randn(3, 33, width, device=device)
    reset = torch.zeros((3, 33), dtype=torch.bool, device=device)
    reset[0, [0, 7, 21]] = True
    reset[1, [12, 13, 29]] = True
    fused, _ = model(x)
    cached, _ = model(x, cache=True)
    with_reset, _ = model(x, reset=reset, cache=True)
    state, chunks = None, []
    for lo, hi in ((0, 9), (9, 10), (10, 23), (23, 33)):
        z, state = model(x[:, lo:hi], state, reset[:, lo:hi], cache=True)
        chunks.append(z)
    state, steps = None, []
    for index in range(x.shape[1]):
        z, state = model(x[:, index:index+1], state, reset[:, index:index+1], cache=True)
        steps.append(z)
    pieces = []
    for i in range(len(x)):
        boundaries = [0] + [j for j in reset[i].nonzero().flatten().tolist() if j > 0] + [x.shape[1]]
        pieces.append(torch.cat([model(x[i:i+1, a:b])[0] for a, b in zip(boundaries, boundaries[1:])], 1))
    return {"full_vs_cached_max_abs": max_error(fused, cached),
            "reset_vs_isolated_max_abs": max_error(with_reset, torch.cat(pieces, dim=0)),
            "reset_vs_chunks_max_abs": max_error(with_reset, torch.cat(chunks, dim=1)),
            "reset_vs_steps_max_abs": max_error(with_reset, torch.cat(steps, dim=1))}


def backward_mamba():
    model = Backbone("MambaSSM", 64, 2, 4).cuda()
    x = torch.randn(2, 39, 64, device="cuda", requires_grad=True)
    params = (x, *model.parameters())
    target = torch.randn_like(x)
    fused = torch.autograd.grad((model(x)[0] * target).mean(), params)
    eager = torch.autograd.grad((model(x, cache=True)[0] * target).mean(), params)
    return max(max_error(a, b) for a, b in zip(fused, eager))


def run_audit(skip_latency=False):
    require_n1x()
    set_seed(3917)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    base = HERE.parent / "axiomnet_v1"
    files = ("models.py", "delta_cuda.py", "mamba_scan.py")
    source = {name: hashes(base / name, "sha256")["sha256"] for name in files}
    relative = base.relative_to(HERE.parents[3]).as_posix()
    for name in files:
        git_blob = subprocess.check_output(["git", "show", f"1f73a63a:{relative}/{name}"], cwd=HERE)
        if git_blob.replace(b"\r\n", b"\n") != (base / name).read_bytes().replace(b"\r\n", b"\n"):
            raise RuntimeError(f"{name} differs from the source at 1f73a63a")
    result = {"status": "passed", "upstream_sha256": source, "cpu": platform.machine(),
              "cuda": torch.version.cuda, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
              "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory, "parameter_tolerance": 0.10,
              "host_latency_method": "FP32 eval inference, one thread, batch 1, task-native input",
              "runtime_packages": {name: version(name) for name in (
                  "torch", "torchvision", "triton", "gymnasium", "popgym", "mujoco", "imageio",
                  "numpy", "pandas", "scipy", "matplotlib", "einops", "reformer-pytorch")},
              "strict_fp32_cudnn_tf32": False, "parity": {}, "tasks": {}}
    for family in FAMILIES:
        print(f"FP32 streaming parity: {family}", flush=True)
        result["parity"][family] = {device: parity(family, device, 64, 4) for device in ("cpu", "cuda")}
    transformer = result["parity"]["CausalTransformer"]
    transformer["cuda_unaligned_popgym_width56"] = parity("CausalTransformer", "cuda", 56, 4)
    transformer["cuda_unaligned_mujoco_width60"] = parity("CausalTransformer", "cuda", 60, 4)
    result["parity"]["MambaSSM"]["cuda"]["fused_vs_recurrence_gradient_max_abs"] = backward_mamba()
    for name, task in TASKS.items():
        costs, matched = {}, []
        for family in families(task):
            width = choose_width(task, family)
            model = make_model(task, family, width)
            count = parameters(model)
            comparable = family not in ANCHORS
            costs[family] = {"width": width, "parameters": count, "budget_matched": comparable,
                             "relative_to_budget": count / task.target if comparable else None}
            if not skip_latency:
                costs[family]["host_fp32"] = latency(model, task)
            if comparable:
                matched.append(count)
        passed = (min(matched) / task.target >= 0.90 and max(matched) / task.target <= 1.10
                  and max(matched) / min(matched) <= 1.10)
        result["tasks"][name] = {"target": task.target, "matched_max_min_ratio": max(matched) / min(matched),
                                 "passed": passed, "families": costs}
        if not passed:
            result["status"] = "failed"
        print(f"{name}: {dict(zip(costs, (x['parameters'] for x in costs.values())))} pass={passed}", flush=True)
    if skip_latency:
        result["status"] = "diagnostic"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()
    audit = run_audit(args.skip_latency)
    if not args.skip_latency:
        atomic_json(HERE / "cost_audit.json", audit)
    raise SystemExit(audit["status"] == "failed")
