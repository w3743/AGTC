"""双卡（本地 N1X + 远程 RTX 5070 Ti）数值门禁、阶段 A 并筛与五任务全预算实验。"""
import argparse
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from unittest.mock import patch

import torch

from runs.neurofield_v2 import run_suite as v2
from runs.neurograph_v3 import protocol_ng as ng3
from .model import NeuroField, State, compiled_step

v1, train, vision = v2.v1, v2.train, v2.vision
PARITY, A4, MQAR, VISION, ETT, LUNAR = v2.PARITY, *v2.TASKS
TASKS, SEEDS, SETTINGS = v2.TASKS, v2.SEEDS, v2.SETTINGS
FAMILY = "NeuroField v5"
RUN_ORDER = (MQAR, VISION, PARITY, A4, ETT, LUNAR)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / HERE.name


class LanderPolicy(v1.LanderPolicy):
    family = FAMILY


def architecture(task):
    return dict(waves=2, cols_per_wave=1 if task == LUNAR else 2, heads=4, slots=4)


def make(task):
    width, inner, _, _ = SETTINGS[task]
    core = NeuroField(width, inner, **architecture(task))
    if task == LUNAR:
        return LanderPolicy(core)
    if task == VISION:
        with patch.multiple(vision, V5=FAMILY, Backbone=lambda *_: core):
            model = vision.Classifier(FAMILY, width, inner)
    else:
        model = v2.recipe.v3.public.make_model(v2.recipe.v3.TASKS[task], "AxiomNet", width)
    model.backbone = v1.SequenceAdapter(core)
    return model


def geometry(task):
    with torch.device("meta"):
        return v2.budget_count(make(task), task)


def runtime():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    props = torch.cuda.get_device_properties(0)
    is_remote = platform.system() == "Windows" and "RTX 5070 Ti" in props.name
    is_local = platform.machine() == "aarch64" and "microsoft" in platform.release().lower() and "RTX Spark N1X" in props.name
    if not (is_remote or is_local):
        raise RuntimeError(f"未授权的运行环境：{platform.platform()} / {props.name}")
    query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,pci.bus_id", "--format=csv,noheader"],
        encoding="utf-8",
    ).splitlines()
    if len(query) != 1:
        raise RuntimeError(f"仅允许单张可见 GPU，实际：{query}")
    name, uuid, bus = (part.strip() for part in query[0].split(","))
    host = ng3.hardware(allow_remote_gpu=is_remote)
    host["gpu_identity"] = dict(name=name, uuid=uuid, pci_bus_id=bus)
    return host


def device_tag(host):
    return "rtx5070ti" if host.get("remote_gpu") else "n1x"


def source_stamp():
    paths = (HERE / "model.py", HERE / "run_suite.py", HERE / "local.sh", HERE / "remote.ps1",
             Path(v2.__file__), Path(v1.__file__),
             HERE.parent / "neurograph_v3/protocol_ng.py",
             HERE.parent / "neurograph_v4/protocol_ng.py",
             HERE.parent / "axiomnet_public_suite_v1/task_models.py",
             HERE.parent / "axiomnet_public_suite_v1/fair_models.py",
             HERE.parent / "axiomnet_public_suite_v1/train.py",
             HERE.parent.parent / "ortho_bench/run_vision_cifar.py",
             HERE / "../neurofield_v1/model.py")
    resolved = {p.resolve() for p in paths}
    return {p.relative_to(ROOT).as_posix(): vision.digest(p) for p in sorted(resolved)}


def compare(reference, measured, named_targets, errors, gradients):
    for a, b in zip(reference, measured, strict=True):
        error = (a - b).abs().max().item()
        if not math.isfinite(error) or error >= 1e-4:
            raise AssertionError(f"FP32 前向最大绝对误差 {error}")
        errors.append(error)
    params = tuple(tensor for _, tensor in named_targets)
    upstream = tuple(torch.randn_like(v) / math.sqrt(v.numel()) for v in reference)
    actual = torch.autograd.grad(measured, params, upstream)
    expected = torch.autograd.grad(reference, params, upstream)
    for (name, _), a, b in zip(named_targets, expected, actual, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4,
                                   msg=lambda details: f"{name} 梯度误差\n{details}")
        if not torch.count_nonzero(b).item():
            raise AssertionError(f"{name} 梯度全零")
        gradients[name] = (a - b).abs().max().item()


def verify_equivalence(task):
    torch.manual_seed(20261204)
    model = make(task).cuda()
    core = model.core if task == LUNAR else model.backbone.core
    device = "cuda"
    x = torch.randn(3, 5, core.width, device=device, requires_grad=True)
    reset = torch.tensor([[0, 0, 1, 0, 0], [1, 0, 0, 0, 1], [0, 0, 0, 0, 0]],
                         device=device, dtype=torch.bool)
    initial = State(*(torch.randn_like(tensor) * .25 for tensor in core.initial(3, device)))
    weights = core.weights(torch.float32)
    states, rows, initial_slot_ranges = [initial, initial], [[], []], []
    for token, cut in zip(x.unbind(1), reset.unbind(1), strict=True):
        for i, step in enumerate((NeuroField.step, compiled_step)):
            y, state, trace = step(core, token, states[i], cut, weights, i == 0, True)
            states[i] = state
            rows[i].extend((y, *state, *trace))
            for weights_by_slot in trace[2:]:
                torch.testing.assert_close(weights_by_slot.sum(-1), torch.ones_like(weights_by_slot[..., 0]))
                assert bool((weights_by_slot > 0).all())
        with torch.no_grad():
            if not initial_slot_ranges:
                for slot_weights in trace[2:]:
                    first_wave = slot_weights[cut, :core.cols_per_wave]
                    spread = (first_wave.amax(-1) - first_wave.amin(-1)).amin().item()
                    if spread <= 0:
                        raise AssertionError("空工作空间首波的槽权重仍相同")
                    initial_slot_ranges.append(spread)
            y, state, _ = NeuroField.step(core, token, core.initial(len(x), device), cut, weights, True)
            for a, b in zip((y, *state), rows[0][-8:-4], strict=True):
                torch.testing.assert_close(a[cut], b[cut], atol=0, rtol=0)
    errors, gradients, wrapper_errors, wrapper_gradients = [], {}, [], {}
    named = (("输入", x), *core.named_parameters())
    compare(*rows, named, errors, gradients)

    if task == LUNAR:
        inputs = (torch.randn(3, 5, 8, device=device), reset, initial)
    elif task == VISION:
        inputs = (torch.randn(3, 5, model.embed.in_features, device=device),)
    else:
        cfg = v2.recipe.v3.TASKS[task]
        inputs = (torch.randint(cfg.inputs, (3, 5), device=device) if cfg.tokens else
                  torch.randn(3, cfg.length if task == ETT else 5, cfg.inputs, device=device),)

    def wrapper(reference):
        forward = core.forward

        def with_reset(sequence, state=None, cut=None, **kwargs):
            cuts = reset.repeat(1, math.ceil(sequence.size(1) / reset.size(1)))[:, :sequence.size(1)]
            return forward(sequence, state, cuts if cut is None else cut, reference=reference, **kwargs)

        with patch.object(core, "forward", with_reset):
            output = model(*inputs)
        return output[:2] if task == LUNAR else (output,)

    compare(wrapper(True), wrapper(False), tuple(model.named_parameters()), wrapper_errors, wrapper_gradients)
    with v1.mixed_precision():
        mixed, state, _ = core(x, initial, reset)
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in (mixed, *state))
    assert all(torch.isfinite(t).all().item() for t in torch.autograd.grad(mixed.square().mean(),
                                                                        tuple(t for _, t in named)))
    ref = core(x, initial, reset, reference=True)[0]
    result = dict(task=task, forward_max_abs=max(errors), gradient_max_abs=gradients,
                  full_model_forward_max_abs=max(wrapper_errors), full_model_gradient_max_abs=wrapper_gradients,
                  bf16_diagnostic_max_abs=(mixed - ref).abs().max().item(),
                  mixed_reset=True, positive_slot_weights=True, all_parameter_gradients=True,
                  initial_slot_range_min=dict(zip(("read", "write"), initial_slot_ranges, strict=True)))
    print(f"{task} 数值通过，逐拍误差 {max(errors):.2g}，完整模型梯度误差 {max(wrapper_gradients.values()):.2g}",
          flush=True)
    return result


@torch.no_grad()
def mechanism(core):
    carry_slots = core.carry_gate.sigmoid().mean(-1).tolist()
    half_life = [-math.log(2.0) / math.log(max(min(g, 1.0 - 1e-7), 1e-7)) for g in carry_slots]
    return dict(alpha_bias=core.cell.alpha_bias.tolist(),
                alpha_from_bias=core.cell.alpha_bias.sigmoid().tolist(),
                beta_bias=core.cell.beta_bias.tolist(),
                layer_scale=core.layer_scale.tolist(),
                carry_gate=carry_slots,
                carry_half_life=half_life,
                mem_scale=core.cell.mem_scale.tolist(),
                slot_embed_rms=core.slot_embed.square().mean(-1).sqrt().tolist())


def lunar(seed, path):
    model = initial = None

    def factory(task):
        nonlocal model, initial
        model = make(task)
        initial = mechanism(model.core)
        return model

    with patch.multiple(v2, make=factory, FAMILY=FAMILY):
        result = v2.lunar(seed, path)
    result["mechanism"] = {"initial": initial, "selected": mechanism(model.core)}
    return result


def trial(task, seed, host, stamp):
    width, inner, budget, lr = SETTINGS[task]
    count = geometry(task)
    path = CACHE / "full" / task / f"s{seed}"
    profile = dict(task=task, seed=seed, family=FAMILY, width=width, inner=inner, lr=lr, budget=budget,
                   parameters=count, architecture=architecture(task), runtime=host, sources=stamp)
    if task == ETT:
        profile["dataset_sha256"] = v2.task_data(ETT)["ETTm1.csv"]
    if task == LUNAR:
        profile["environment"] = v2.task_data(LUNAR)
    destination, protocol = path / "result.json", path / "protocol.json"
    with v1.trial_lock(path):
        if protocol.exists() and v1.read(protocol) != profile:
            raise ValueError(f"缓存配方已经变化：{path}")
        if not destination.exists():
            v1.write(protocol, profile)
            before = v1.gpu_sample()
            started = time.monotonic()
            print(f"{task} s{seed} 全预算开始，{count:,} 参数（设备 {device_tag(host)}）", flush=True)
            if task == LUNAR:
                result = lunar(seed, path)
                checkpoint = path / "checkpoint.pt"
            else:
                data = v1.vision_data() if task == VISION else v2.forecast_data() if task == ETT else None
                run = v2.Supervised(task, seed, path, lambda: make(task), count, lr)
                initial = mechanism(run.model.backbone.core) if run.position == 0 else v1.read(path / "initial.json")
                v1.write(path / "initial.json", initial)
                if task == VISION:
                    result = v1.cifar(run, data) | {"dataset_sha256": data.sha256}
                elif task == MQAR:
                    result = v1.mqar(run)
                elif task == ETT:
                    result = v2.forecast(run, data)
                else:
                    result = v1.tracking(run)
                checkpoint = run.best
                if task != PARITY:
                    audit = v2.audit_forecast if task == ETT else v1.audit_supervised
                    audit_started = time.monotonic()
                    result.update(audit=audit(run, data), audit_seconds=time.monotonic() - audit_started,
                                  mechanism={"initial": initial, "selected": mechanism(run.model.backbone.core)})
            result.update(profile, gpu_before=before, gpu_after=v1.gpu_sample(),
                          checkpoint_sha256=vision.digest(checkpoint), current_invocation_seconds=time.monotonic() - started)
            v1.write(destination, result)
            print(f"{task} s{seed} 正式评估 {result['test']}，耗时 {result['elapsed_seconds']:.2f} 秒", flush=True)
        for name in ("resume.bin", "selected.bin", "resume.pt", "checkpoint.pt"):
            (path / name).unlink(missing_ok=True)
        return v1.read(destination)


def parity_pass(row):
    return set(row["test"]) == {"L32", "L64", "L128", "L256"} and all(
        value == 1. for value in row["test"].values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("geometry", "verify", "screen", "pipeline"))
    parser.add_argument("tasks", nargs="*", metavar="任务")
    parser.add_argument("--seed", type=int, choices=SEEDS, help=argparse.SUPPRESS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    if set(args.tasks) - {*TASKS, PARITY}:
        parser.error("任务名称须为 " + "、".join((*TASKS, PARITY)))
    if args.seed is not None and (args.action not in ("pipeline", "screen") or len(args.tasks) != 1):
        parser.error("指定 --seed 时须使用 pipeline/screen 并给出一个任务")
    if args.action == "geometry":
        for task in (*TASKS, PARITY):
            print(task, architecture(task), geometry(task), SETTINGS[task][2])
        return

    for task in RUN_ORDER:
        geometry(task)

    torch._dynamo.config.recompile_limit = 128
    torch._dynamo.config.accumulated_recompile_limit = 512
    host, stamp = runtime(), source_stamp()
    tag = device_tag(host)
    selected = list(args.tasks or RUN_ORDER)
    if args.action in ("pipeline", "screen") and A4 in selected and PARITY not in selected:
        selected = [PARITY, *selected]
    verify_tasks = tuple(t for t in selected if t in TASKS) or TASKS

    with v1.trial_lock(ROOT / ".cache" / "ortho_bench" / f"gpu_{tag}"):
        path = CACHE / f"equivalence_{tag}.json"
        prior = v1.read(path) if path.exists() else {}
        trusted = prior.get("sources") == stamp and prior.get("runtime") == host
        records = prior["records"] if trusted else {}
        for task in verify_tasks:
            if task not in records:
                records[task] = verify_equivalence(task)
                v1.write(path, dict(sources=stamp, runtime=host, records=records))
        if args.seed is not None:
            task = args.tasks[0]
            result = trial(task, args.seed, host, stamp)
            if task == PARITY:
                print(f"奇偶校验 s{args.seed} {'通过' if parity_pass(result) else '未通过'}", flush=True)
            return
    if args.action == "verify":
        return
    seeds = args.seeds
    for task in selected:
        for seed in seeds:
            subprocess.run([sys.executable, "-u", "-m", "runs.neurofield_v5.run_suite",
                            args.action, task, "--seed", str(seed)], check=True)
    if not args.no_report:
        subprocess.run([sys.executable, "-W", "error", "-m", "runs.neurofield_v5.plot_report"], check=True)


if __name__ == "__main__":
    main()
