"""Run NeuroField v7 (CEL + Route-K Mode S) on the frozen 6-task OrthoBench suite."""

from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import islice
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time
from unittest.mock import patch

import torch

from torch.nn import functional as F

from runs.neurofield_v2 import run_suite as v2
from runs.neurofield_v6 import run_suite as v6_suite
from runs.neurograph_v3 import protocol_ng as ng3
from .backbone import NeuroFieldV7Backbone, StateV7, TraceV7

v1, train, vision = v2.v1, v2.train, v2.vision
PARITY, A4, MQAR, VISION, ETT, LUNAR = v2.PARITY, *v2.TASKS
TASKS, SEEDS, SETTINGS = v2.TASKS, v2.SEEDS, v2.SETTINGS
RUN_ORDER = (PARITY, A4, MQAR, VISION, ETT, LUNAR)
MODULE = "runs.neurofield_v7.orthobench_suite"
FAMILY = "NeuroField v7"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / "neurofield_v7" / "orthobench_v730"

# Canonical NeuroField v7.30 single-column geometry (b_a=4, matched +/-0.2% of task budgets)
# (width, inner, layers, heads, assoc_heads, a_lanes, m_a, k_props)
GEOMETRY = {
    PARITY: (48, 126, 4, 1, 3, 2, 4, 1),
    A4: (48, 133, 4, 1, 3, 2, 4, 1),
    MQAR: (64, 193, 4, 1, 4, 2, 4, 1),
    VISION: (64, 204, 4, 1, 4, 2, 4, 1),
    ETT: (64, 72, 4, 1, 4, 2, 4, 1),
    LUNAR: (48, 64, 2, 1, 3, 2, 4, 1),
}


class LanderPolicy(v1.LanderPolicy):
    family = FAMILY


def task_model(
    task: str,
    width: int,
    inner: int,
    layers: int,
    heads: int,
    assoc_heads: int,
    a_lanes: int,
    m_a: int,
    k_props: int,
):
    core = NeuroFieldV7Backbone(
        width=width,
        inner=inner,
        layers=layers,
        heads=heads,
        assoc_heads=assoc_heads,
        d_h=16,
        a_lanes=a_lanes,
        b_a=4,
        m_a=m_a,
        k_props=k_props,
        route="K",
        mode="S",
        tau=0.25,
        c_a=4.0,
        tau_route=0.75,
        tau_gate=1.0,
        sinkhorn_iters=6,
        eta_init_bias=-1.5,
    )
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
def parameter_budgets() -> dict[str, int]:
    spec = json.loads((HERE.parents[1] / "ortho_bench" / "spec.json").read_text(encoding="utf-8"))
    return {
        PARITY: SETTINGS[PARITY][2],
        **{row["task"]: row["budget"] for row in spec["dimensions"] if row["id"] in ("a4", "mqar", "vision", "ett", "lunar")},
    }


@lru_cache(maxsize=None)
def geometry(task: str):
    w, inner, layers, heads, assoc_heads, a_lanes, m_a, k_props = GEOMETRY[task]
    budget = parameter_budgets()[task]
    with torch.device("meta"):
        model = task_model(task, w, inner, layers, heads, assoc_heads, a_lanes, m_a, k_props)
    count = sum(p.numel() for p in model.parameters())
    if abs(count - budget) >= 0.05 * budget:
        raise ValueError(f"{task}: {count:,} parameters outside ±5% of {budget:,}")
    return dict(
        width=w,
        inner=inner,
        layers=layers,
        heads=heads,
        assoc_heads=assoc_heads,
        a_lanes=a_lanes,
        m_a=m_a,
        k_props=k_props,
    ), count


def make(task: str):
    g, _ = geometry(task)
    return task_model(
        task,
        g["width"],
        g["inner"],
        g["layers"],
        g["heads"],
        g["assoc_heads"],
        g["a_lanes"],
        g["m_a"],
        g["k_props"],
    )


def runtime() -> dict:
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device")
    import platform

    is_windows = platform.system() == "Windows"
    host = ng3.hardware(allow_remote_gpu=is_windows)
    query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,pci.bus_id", "--format=csv,noheader"],
        encoding="utf-8",
    ).splitlines()
    name, uuid, bus = (part.strip() for part in query[0].split(","))
    host["gpu_identity"] = dict(name=name, uuid=uuid, pci_bus_id=bus)
    host["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
    host["cublas_workspace_config"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    return host


def source_stamp() -> dict[str, str]:
    local = [HERE / name for name in ("cel_core.py", "triton_cel.py", "backbone.py", "orthobench_suite.py")]
    return v2.source_stamp() | {p.relative_to(ROOT).as_posix(): vision.digest(p) for p in local}


def readout(result):
    y, state, trace = result
    return y, state.C, state.E, state.G, state.M_assoc, state.conv_tail, *trace


def stream(core, x, initial, reset):
    state, ys, traces = initial, [], []
    for token, cut in zip(x.unbind(1), reset.unbind(1), strict=True):
        y, state, values = core(token, state, cut, trace=True)
        ys.append(y)
        traces.append(values)
    trace = TraceV7(*(torch.cat(parts, dim=1) for parts in zip(*traces, strict=True)))
    return torch.stack(ys, dim=1), state, trace


def check_reset(core, x, initial, reset, *, reference: bool):
    y, state, _ = core(x, initial, reset, reference=reference)
    for row, cut, empty_taps in ((0, 10, 2), (1, 9, 1)):
        torch.testing.assert_close(
            state.conv_tail[row, :, :empty_taps],
            torch.zeros_like(state.conv_tail[row, :, :empty_taps]),
            atol=0,
            rtol=0,
        )
        with torch.no_grad():
            poison = x.detach().clone()
            poison[row, :cut] = torch.nan
            poison_state = StateV7(*(t.detach().clone() for t in initial))
            for tensor in poison_state:
                tensor[row].fill_(torch.nan)
            clean_y, clean_state, _ = core(poison, poison_state, reset, reference=reference)
            torch.testing.assert_close(clean_y[row, cut:], y[row, cut:], atol=0, rtol=0)
            for want, got in zip(state, clean_state, strict=True):
                torch.testing.assert_close(got[row], want[row], atol=0, rtol=0)
        loss = y[row, cut:].square().mean() + sum(t[row].square().mean() for t in state)
        inputs = (x, *initial)
        gx, *gs = torch.autograd.grad(loss, inputs, retain_graph=(row == 0))
        if torch.count_nonzero(gx[row, :cut]) or any(torch.count_nonzero(g[row]) for g in gs):
            raise AssertionError(f"Gradient leaked across reset at row {row}, step {cut}")
        if not torch.count_nonzero(gx[row, cut:]):
            raise AssertionError("Reset isolation check did not exercise live inputs")


def check_gradients(named, expected, actual, *, atol: float = 1e-4, rtol: float = 1e-3):
    errors = {}
    for (name, _), want, got in zip(named, expected, actual, strict=True):
        torch.testing.assert_close(
            got, want, atol=atol, rtol=rtol, msg=lambda details: f"{name} gradient mismatch\n{details}"
        )
        if not torch.count_nonzero(got).item():
            raise AssertionError(f"{name} gradient is all zero")
        errors[name] = (got - want).abs().max().item()
    return errors


def verify(task: str):
    torch.manual_seed(20261205)
    model = make(task).cuda()
    core = model.core if task == LUNAR else model.backbone.core
    with torch.no_grad():
        for block in core.blocks:
            taps = block.conv_weight
            assert torch.count_nonzero(taps[:, :3]).item() == 0
            assert torch.eq(taps[:, 3], 1).all().item()
            taps[:, :3].copy_(taps.new_tensor([0.02, -0.03, 0.01]))

    x = torch.randn(3, 11, core.width, device="cuda", requires_grad=True)
    reset = torch.tensor(
        [
            [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        device="cuda",
        dtype=torch.bool,
    )
    zero = core.initial(len(x), x.device)
    v_c = torch.randn_like(zero.C) * 0.5
    c_spd = torch.matmul(v_c, v_c.transpose(-1, -2))
    g_init = F.normalize(torch.randn_like(zero.G), dim=-1, eps=1e-6)
    initial = StateV7(
        C=c_spd.detach().requires_grad_(),
        E=(torch.randn_like(zero.E) * 0.25).detach().requires_grad_(),
        G=g_init.detach().requires_grad_(),
        M_assoc=(torch.randn_like(zero.M_assoc) * 0.25).detach().requires_grad_(),
        conv_tail=(torch.randn_like(zero.conv_tail) * 0.25).detach().requires_grad_(),
    )

    reference = readout(core(x, initial, reset, trace=True, reference=True))
    targets = (
        ("input", x),
        ("initial.C", initial.C),
        ("initial.E", initial.E),
        ("initial.G", initial.G),
        ("initial.M_assoc", initial.M_assoc),
        ("initial.conv_tail", initial.conv_tail),
        *core.named_parameters(),
    )
    upstream = tuple(torch.randn_like(t) / math.sqrt(t.numel()) for t in reference)
    expected = torch.autograd.grad(reference, tuple(t for _, t in targets), upstream)
    fused, fused_grad = v6_suite.compare(reference, readout(core(x, initial, reset, trace=True)), targets, upstream, 1e-4)
    stepped, stepped_grad = v6_suite.compare(reference, readout(stream(core, x, initial, reset)), targets, upstream, 1e-4)
    gradients = check_gradients(targets, expected, fused_grad)
    stepped_gradients = check_gradients(targets, expected, stepped_grad)
    stream_gradients = stepped_gradients
    for force_reference in (False, True):
        check_reset(core, x, initial, reset, reference=force_reference)

    if task == LUNAR:
        inputs = (torch.randn(3, 11, 8, device="cuda"), reset, *(t.detach() for t in initial))
    elif task == VISION:
        inputs = (torch.randn(3, 64, model.embed.in_features, device="cuda"),)
    else:
        cfg = v2.recipe.v3.TASKS[task]
        inputs = (
            torch.randint(cfg.inputs, (3, cfg.length), device="cuda")
            if cfg.tokens
            else torch.randn(3, cfg.length, cfg.inputs, device="cuda"),
        )

    def predict(*values):
        if task == LUNAR:
            return model(values[0], values[1], values[2:])[:2]
        return (model(*values),)

    original = core.forward
    with patch.object(core, "forward", lambda *args, **kwargs: original(*args, **kwargs, reference=True)):
        want = predict(*inputs)
    named = tuple(model.named_parameters())
    up2 = tuple(torch.randn_like(t) / math.sqrt(t.numel()) for t in want)
    exp2 = torch.autograd.grad(want, tuple(t for _, t in named), up2)
    wrapper, act2 = v6_suite.compare(want, predict(*inputs), named, up2, 2e-4)
    wrapper_grads = check_gradients(named, exp2, act2, atol=5e-4, rtol=2e-2)

    with v1.mixed_precision():
        outputs = predict(*inputs)
        mixed, mixed_state, _ = core(x, initial, reset)
    bf16_grads = torch.autograd.grad(
        outputs, tuple(t for _, t in named), tuple(torch.ones_like(t) / t.numel() for t in outputs)
    )
    assert all(torch.isfinite(t).all().item() for t in (*outputs, mixed, *mixed_state, *bf16_grads))

    with torch.inference_mode(), v1.mixed_precision():
        runner = v1.Inference()
        runner(predict, *inputs)
        updated = (inputs[0].roll(1, dims=0), *inputs[1:])
        captured, eager = runner(predict, *updated), predict(*updated)
        torch.testing.assert_close(captured, eager, atol=2e-4, rtol=1e-3)
        graph_err = max((a - b).abs().max().item() for a, b in zip(captured, eager, strict=True))

    print(
        f"{task:<16}: fwd<= {max(fused, stepped, wrapper):.3g}, grad<= {max((*gradients.values(), *stream_gradients.values(), *wrapper_grads.values())):.3g}, graph<= {graph_err:.3g}; BF16/reset/graph PASS",
        flush=True,
    )
    return dict(
        fused_max_abs=fused,
        stream_max_abs=stepped,
        wrapper_max_abs=wrapper,
        grad_max_abs=max((*gradients.values(), *stream_gradients.values(), *wrapper_grads.values())),
        graph_max_abs=graph_err,
    )


class Audit:
    """Summarize TraceV7 statistics over frozen benchmark audit batches."""

    def __init__(self):
        self.count = 0
        self.totals: dict[str, torch.Tensor] = {}

    def add(self, trace, mask=None):
        for name, tensor in zip(TraceV7._fields, trace, strict=True):
            values = tensor.flatten(0, 1) if mask is None else tensor[mask.to(tensor.device)]
            total = values.sum(0, dtype=torch.float64).cpu()
            self.totals[name] = self.totals[name] + total if name in self.totals else total
        self.count += len(values)

    def result(self):
        return dict(
            samples=self.count,
            **{name: (total / max(1, self.count)).tolist() for name, total in self.totals.items()},
        )


def _extract_learned_taus(core: NeuroFieldV7Backbone) -> list[dict[str, float]]:
    return [
        {
            "tau_route": float(block.cel._get_tau_route().detach().cpu().item()),
            "tau_gate": float(block.cel._get_tau_gate().detach().cpu().item()),
        }
        for block in core.blocks
    ]


def lunar(seed: int, path: Path):
    model = None

    def factory(task):
        nonlocal model
        model = make(task)
        return model

    with patch.multiple(v2, make=factory, FAMILY=FAMILY, Trace=TraceV7), patch.object(v1, "Audit", Audit):
        result = v2.lunar(seed, path)
    if model is not None:
        result["learned_taus"] = _extract_learned_taus(model.core)
    return result


def run_supervised(task: str, seed: int, path: Path, count: int, lr: float):
    data = v1.vision_data() if task == VISION else v2.forecast_data() if task == ETT else None
    run = v2.Supervised(task, seed, path, lambda: make(task), count, lr)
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
        result.update(audit=evidence, audit_seconds=time.monotonic() - started)
    result["learned_taus"] = _extract_learned_taus(run.model.backbone.core)
    return result, run.best


def trial(task: str, seed: int, host: dict, stamp: dict, keep_checkpoints: bool = False):
    shape, count = geometry(task)
    budget, lr = parameter_budgets()[task], SETTINGS[task][3]
    path = CACHE / "full" / task / f"s{seed}"
    profile = dict(
        task=task,
        seed=seed,
        family=FAMILY,
        width=shape["width"],
        inner=shape["inner"],
        lr=lr,
        budget=budget,
        parameters=count,
        architecture=shape,
        runtime=host,
        sources=stamp,
    )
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
            started = time.monotonic()
            print(f"{task} s{seed}: full budget, {count:,} parameters ({count / budget - 1:+.2%})", flush=True)
            if task == LUNAR:
                result, checkpoint = lunar(seed, path), path / "checkpoint.pt"
            else:
                result, checkpoint = run_supervised(task, seed, path, count, lr)
            result.update(
                profile,
                checkpoint_sha256=vision.digest(checkpoint),
                current_invocation_seconds=time.monotonic() - started,
            )
            v1.write(destination, result)
        prune = ("resume.bin", "resume.pt") + (() if keep_checkpoints else ("selected.bin", "checkpoint.pt"))
        for name in prune:
            (path / name).unlink(missing_ok=True)
        result = v1.read(destination)
    print(f"{task} s{seed}: {result['test']}; {result.get('elapsed_seconds', 0):.2f} s", flush=True)
    return result


def score_task(task: str, test: dict[str, float]) -> float:
    spec = json.loads((HERE.parents[1] / "ortho_bench" / "spec.json").read_text(encoding="utf-8"))
    if task == PARITY:
        return 100.0 * float(test.get("L256", 0.0))
    for dim in spec["dimensions"]:
        if dim["task"] == task and dim["id"] in ("a4", "mqar", "vision", "ett", "lunar"):
            total = 0.0
            for m in dim["metrics"]:
                v = float(test[m["key"]])
                lo, hi = float(m["low"]), float(m["high"])
                s = max(0.0, min(100.0, 100.0 * (v - lo) / (hi - lo)))
                total += float(m["weight"]) * s
            return total
    return 0.0


def print_geometry():
    for task in RUN_ORDER:
        shape, count = geometry(task)
        budget = parameter_budgets()[task]
        state_b = task_model(task, **shape).core.state_bytes_per_layer() if task == LUNAR else task_model(task, **shape).backbone.core.state_bytes_per_layer()
        print(
            f"{task:<16} W={shape['width']} I={shape['inner']} L={shape['layers']} H={shape['heads']} Ha={shape['assoc_heads']} A={shape['a_lanes']} m={shape['m_a']} "
            f"| {count:>8,} / {budget:>7,} ({count / budget - 1:+.2%}) | state/layer={state_b:,}B"
        )


def print_summary(seeds: list[int]):
    v6_sum = json.loads((HERE.parent / "neurofield_v6" / "summary_v6.json").read_text(encoding="utf-8"))
    print("\n=== OrthoBench 6-Dim Screen (NeuroField v7 vs Frozen Reference 3-Seed Means) ===")
    v7_scores: dict[str, float] = {}
    for task in RUN_ORDER:
        rows = []
        for s in seeds:
            p = CACHE / "full" / task / f"s{s}" / "result.json"
            if p.exists():
                rows.append(json.loads(p.read_text(encoding="utf-8")))
        if not rows:
            continue
        sc = mean(score_task(task, r["test"]) for r in rows)
        v7_scores[task] = sc
        v6_ref = v6_sum["six_dimension_scores"]["NeuroField v6"]["dimensions"].get(task, float("nan"))
        gd_ref = v6_sum["six_dimension_scores"]["GatedDeltaNet"]["dimensions"].get(task, float("nan"))
        m2_ref = v6_sum["six_dimension_scores"]["Mamba2"]["dimensions"].get(task, float("nan"))
        r7_ref = v6_sum["six_dimension_scores"]["RWKV7"]["dimensions"].get(task, float("nan"))
        rp_ref = v6_sum["six_dimension_scores"]["RoPE-Transformer"]["dimensions"].get(task, float("nan"))
        t0 = {k: round(float(v), 4) for k, v in rows[0]["test"].items()}
        print(
            f"{task:<16} n={len(rows)}: v7={sc:5.1f} | v6={v6_ref:5.1f} Mamba2={m2_ref:5.1f} GDN={gd_ref:5.1f} RWKV7={r7_ref:5.1f} RoPE={rp_ref:5.1f} | test[s0]={t0}"
        )
    if len(v7_scores) == 6:
        vals = list(v7_scores.values())
        gmean = math.prod(max(v, 0.0) for v in vals) ** (1.0 / 6.0)
        amean = sum(vals) / 6.0
        print(f"Summary 6-Dim: GeoMean={gmean:.2f} (v6=85.95), ArithMean={amean:.2f} (v6=86.47), Weakest={min(vals):.2f} (v6=74.85)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("geometry", "verify", "screen", "summary"))
    parser.add_argument("tasks", nargs="*", metavar="TASK")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[0])
    args = parser.parse_args()

    if set(args.tasks) - {*TASKS, PARITY}:
        parser.error("Unknown task. Choose from " + ", ".join(RUN_ORDER))

    if args.action == "geometry":
        print_geometry()
        return
    if args.action == "summary":
        print_summary(args.seeds)
        return

    torch.set_float32_matmul_precision("highest")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch._dynamo.config.recompile_limit = 128
    torch._dynamo.config.accumulated_recompile_limit = 512

    selected = args.tasks or list(RUN_ORDER)
    if args.action == "screen" and args.seed is None:
        for task in selected:
            for s in args.seeds:
                subprocess.run(
                    [sys.executable, "-u", "-m", MODULE, "screen", task, "--seed", str(s)],
                    check=True,
                )
        print_summary(args.seeds)
        return

    host, stamp = runtime(), source_stamp()
    for task in selected:
        if args.action == "verify":
            verify(task)
        else:
            trial(task, int(args.seed), host, stamp)


if __name__ == "__main__":
    main()
