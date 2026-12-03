"""在本地 N1X 验证梯度、计时和执行全预算训练。"""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import tempfile
from time import perf_counter
from unittest.mock import patch

import torch
import triton

from runs.neurograph_v85 import run_full as recipe
from runs.neurograph_v85.model import NeuroGraphV85, SiliconCostV85
from runs.neurograph_v85.supervised import training
from .graph_runner import NeuroGraphFastCore

HERE = Path(__file__).resolve().parent
RESULT = HERE / "fastcore_summary.json"
WORK = (
    ("A4", 128, 32, 48, 96, 4),
    ("Patch-CIFAR-10", 256, 64, 64, 152, 4),
    ("Patch-CIFAR-10", 256, 64, 64, 152, 0),
    ("MQAR-256", 64, 256, 64, 128, 2),
    ("MQAR-256", 64, 256, 64, 128, 4),
    ("SpeechCommands-v2", 64, 160, 80, 176, 4),
    ("Scale-16 v2", 64, 128, 48, 96, 4),
)


def record(section, key, value):
    report = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    report.setdefault(section, {})[key] = value
    data = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if len(data.encode()) >= 2_000_000:
        raise ValueError("实测证据超过大小限制")
    temp = RESULT.with_suffix(".tmp")
    temp.write_text(data)
    temp.replace(RESULT)


def environment():
    return dict(platform=platform.platform(), torch=torch.__version__, triton=triton.__version__,
                device=torch.cuda.get_device_name(), sm=list(torch.cuda.get_device_capability()),
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                sources={path.name: sha256(path.read_bytes()).hexdigest()
                         for path in sorted(HERE.glob("*.py"))},
                gpu=recipe.gpu_sample())


def pair(width, inner, delta, *, gru=True, dag=False, envelope=False):
    torch.manual_seed(0)
    reference = NeuroGraphV85(width, inner).cuda()
    if dag:
        reference.set_edge(3, 1, 0., 0.)
    with torch.no_grad():
        for d, column in enumerate(reference.columns):
            column.gru_active = gru
            column.delta_active = d < delta
            if envelope:
                column.gru_gate.fill_(.72 + .03 * d)
                column.delta_gate.fill_(.53 + .04 * d)
    fast = NeuroGraphFastCore(width, inner).cuda()
    fast.load_state_dict(reference.state_dict())
    return reference, fast


def compare(name, reference, fast, x, reset, *, watch=False):
    def evaluate(model):
        model.watch = watch
        signal = x.detach().clone().requires_grad_()
        y, carry = model(signal, reset=reset)
        loss = y.square().mean() + sum(t.square().mean() * .01 for t in carry[:-1])
        params = dict(model.named_parameters())
        gradients = torch.autograd.grad(loss, (signal, *params.values()), allow_unused=True)
        return (y, *carry[:-1]), dict(zip(("输入", *params), gradients, strict=True))

    left, g0 = evaluate(reference)
    right, g1 = evaluate(fast)
    errors = [float((a - b).detach().abs().max()) for a, b in zip(left, right, strict=True)]
    rows = {}
    for key, a in g0.items():
        b = g1[key]
        if a is None or b is None:
            rows[key] = dict(pass_=a is b, unused=a is b)
            continue
        diff = (a - b).abs()
        rows[key] = dict(max_abs=diff.max().item(),
                         max_rel=diff.div(a.abs().clamp_min(1e-6)).max().item(),
                         rel_l2=(diff.norm() / a.norm().clamp_min(1e-12)).item(),
                         pass_=bool(torch.allclose(a, b, atol=2e-6, rtol=2e-3)))
    passed = max(errors) < 1e-4 and all(row["pass_"] for row in rows.values())
    record("fp32", name, dict(output_max_abs=errors[0], state_max_abs=max(errors[1:]),
                              grads=rows, pass_=passed))
    print(name, errors[0], max(errors[1:]), passed, flush=True)
    if not passed:
        raise AssertionError(name)


def verify():
    torch.manual_seed(97)
    x = torch.randn(8, 16, 48, device="cuda")
    reset = torch.rand(x.shape[:2], device="cuda") < .15
    for name, delta, gru, dag, cut, watch in (
        ("全支路成环", 4, True, False, None, False),
        ("全支路随机重置", 4, True, False, reset, False),
        ("仅GRU随机重置", 0, True, False, reset, False),
        ("仅Delta随机重置", 4, False, False, reset, False),
        ("纯DAG随机重置", 4, True, True, reset, False),
        ("硅基观测随机重置", 4, True, False, reset, True),
    ):
        compare(name, *pair(48, 96, delta, gru=gru, dag=dag, envelope=True), x, cut, watch=watch)
    for width, inner in ((64, 152), (80, 176)):
        x = torch.randn(8, 16, width, device="cuda")
        reset = torch.rand(x.shape[:2], device="cuda") < .15
        compare(f"宽度{width}随机重置", *pair(width, inner, 4, envelope=True), x, reset)


def measure(model, x, amp, samples, capture):
    opt = torch.optim.AdamW(model.parameters(), lr=.001, capturable=True, fused=True)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out, _ = model(x)
            loss = out.square().mean()
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    started = perf_counter()
    with torch.cuda.stream(stream):
        step()
        step()
    stream.synchronize()
    warmup = perf_counter() - started
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()
        run = graph.replay
    else:
        run = step
    values = []
    with torch.cuda.stream(stream):
        for i in range(samples + 3):
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            run()
            end.record()
            end.synchronize()
            if i >= 3:
                values.append(begin.elapsed_time(end))
    return dict(ms=values, median_ms=median(values), warmup_seconds=warmup,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20)


def benchmark(samples, selected, amp):
    for task, batch, length, width, inner, delta in WORK:
        if selected and task != selected:
            continue
        reference, fast = pair(width, inner, delta)
        x = torch.randn(batch, length, width, device="cuda")
        key = f"{task} Delta={delta} {'混合BF16' if amp else 'FP32'}"
        for capture in (True, False):
            baseline = measure(reference, x, amp, samples, capture)
            candidate = measure(fast, x, amp, samples, capture)
            mode = "CUDA Graph" if capture else "即时执行"
            value = dict(shape=[batch, length, width, inner], baseline=baseline,
                         fastcore=candidate, speedup=baseline["median_ms"] / candidate["median_ms"])
            record("train_step", f"{key} {mode}", value)
            print(key, mode, baseline["median_ms"], candidate["median_ms"], value["speedup"], flush=True)


def full(task):
    with tempfile.TemporaryDirectory(prefix="fastcore-") as tmp:
        cell = replace(recipe.get_cell(task, 0), path=Path(tmp))
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        data = recipe.vision_data() if task == recipe.VISION else None
        before = recipe.gpu_sample()
        started = perf_counter()
        with (patch.object(recipe, "NeuroGraphV85", NeuroGraphFastCore),
              training(cell.lr, SiliconCostV85) as schedule):
            row = recipe.run_vision(cell, data) if data is not None else recipe.recipe.run_tracking(cell)
        wall = perf_counter() - started
        archived = recipe.previous.read(recipe.HERE / f"{task}.json")
        baseline = next(record for record in archived["records"] if record["seed"] == 0)
        row.update(supervised_schedule=schedule.evidence(), full_wall_seconds=wall,
                   gpu_before=before, gpu_after=recipe.gpu_sample())
        record("full_budget", task, {"fastcore": row, "baseline_v85": baseline})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("verify", "bench", "full"))
    p.add_argument("--task")
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    record("environment", f"{args.action} {args.task or '全部'} {'混合BF16' if args.bf16 else ''}".strip(),
           environment())
    if args.action == "verify":
        verify()
    elif args.action == "bench":
        benchmark(args.samples, args.task, args.bf16)
    else:
        for task in (args.task,) if args.task else (recipe.A4, recipe.VISION):
            full(task)


if __name__ == "__main__":
    main()
