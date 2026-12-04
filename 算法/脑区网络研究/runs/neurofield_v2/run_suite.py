"""本机数值门禁、全预算基准及断点续跑。"""
import argparse
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from runs.neurofield_v1 import run_suite as v1
from neurograph_v4.protocol_ng import task_data
from .model import NeuroField, State, Trace, compiled_step

vision, recipe, train, TRACK = v1.vision, v1.recipe, v1.train, v1.TRACK
PARITY, A4, MQAR, VISION, LUNAR = v1.PARITY, v1.A4, v1.MQAR, v1.VISION, v1.LUNAR
ETT = recipe.v3.FORECAST
TASKS, SEEDS = (A4, MQAR, VISION, ETT, LUNAR), v1.SEEDS
SETTINGS = v1.SETTINGS | {ETT: (56, 140, 210_000, .0001), LUNAR: (48, 96, 62_500, .0003)}
FAMILY = "NeuroField v2"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / HERE.name


def architecture(task):
    return dict(columns=2 if task == LUNAR else 4, heads=4, slots=4)


class LanderPolicy(v1.LanderPolicy):
    family = FAMILY


def make(task):
    width, inner, _, _ = SETTINGS[task]
    core = NeuroField(width, inner, **architecture(task))
    if task == LUNAR:
        return LanderPolicy(core)
    if task == VISION:
        with patch.multiple(vision, V5=FAMILY, Backbone=lambda *_: core):
            model = vision.Classifier(FAMILY, width, inner)
    else:
        model = recipe.v3.public.make_model(recipe.v3.TASKS[task], "AxiomNet", width)
    model.backbone = v1.SequenceAdapter(core)
    return model


@lru_cache
def parameters(task):
    with torch.device("meta"):
        return budget_count(make(task), task)


def budget_count(model, task):
    total = sum(p.numel() for p in model.parameters())
    budget = SETTINGS[task][2]
    if abs(total - budget) > .05 * budget:
        raise ValueError(f"{task} 参数量 {total} 超预算 {budget}")
    return total


def source_stamp():
    local = (HERE / "model.py", HERE / "run_suite.py", HERE / "local.sh",
             Path(v1.__file__), HERE.parent / "neurograph_v4/protocol_ng.py",
             Path(recipe.__file__), Path(recipe.v3.public.__file__),
             Path(train.ForecastData.batches.__code__.co_filename),
             HERE.parent / "neurofield_v1/model.py")
    return v1.source_stamp() | {p.relative_to(ROOT).as_posix(): vision.digest(p) for p in local}


def verify_equivalence(task):
    """逐拍比较两种 FP32 实现，并检查两条实际执行路径的完整反传。"""
    torch.manual_seed(20261204)
    device = "cuda"
    core = make(task).cuda()
    core = core.core if task == LUNAR else core.backbone.core
    reset = torch.tensor([[0, 0, 1, 0, 0], [1, 0, 0, 0, 1], [0, 0, 0, 0, 0]],
                         device=device, dtype=torch.bool)
    x = torch.randn(3, 5, core.width, device=device).requires_grad_()
    initial = State(*(torch.randn_like(v) * .25 for v in core.initial(len(x), device)))
    weights = core.weights(torch.float32)
    named = ("输入", *(n for n, _ in core.named_parameters()))
    targets = (x, *core.parameters())
    errors, grad_errors = [], dict.fromkeys(named, 0.)

    def compare(rows):
        for reference, measured in zip(*rows, strict=True):
            error = (reference - measured).abs().max().item()
            assert error < 1e-4, (task, error)
            errors.append(error)
        upstream = [torch.randn_like(v) / math.sqrt(v.numel()) for v in rows[0]]
        gradients = [torch.autograd.grad(row, targets, upstream) for row in rows]
        for name, reference, measured in zip(named, *gradients, strict=True):
            torch.testing.assert_close(reference, measured, atol=1e-5, rtol=1e-4,
                                       msg=f"{task} 参数梯度 {name}")
            grad_errors[name] = max(grad_errors[name], (reference - measured).abs().max().item())
        return gradients

    active = [(y, *s) for y, s, _ in (core(x, initial, reset, reference=True), core(x, initial, reset))]
    assert all(torch.count_nonzero(g).item() for g in compare(active)[1])
    with torch.no_grad():
        core.threshold[-1] = 100.
    rows, states = ([], []), [initial, initial]
    for token, cut in zip(x.unbind(1), reset.unbind(1), strict=True):
        for index, step in enumerate((NeuroField.step, compiled_step)):
            prior = states[index]
            y, state, trace = step(core, token, prior, cut, weights, index == 0, True)
            for old, new in zip(prior[:2], state[:2], strict=True):
                expected = torch.where(cut.view(-1, *([1] * (old.ndim - 2))), 0., old[:, -1])
                torch.testing.assert_close(new[:, -1], expected, atol=0, rtol=0)
            assert trace.read_resonance[:, -1].count_nonzero().item() == 0
            assert trace.write_resonance[:, -1].count_nonzero().item() == 0
            torch.testing.assert_close(trace.write_resonance.sum(-1), trace.read_resonance.sum(-1) /
                                       (.25 + trace.read_resonance.sum(-1)), atol=1e-7, rtol=1e-6)
            states[index] = state
            rows[index].extend((y, *state, *trace))
    compare(rows)
    with v1.mixed_precision():
        mixed, state, _ = core(x, initial, reset)
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in (mixed, *state))
    assert all(torch.isfinite(t).all().item() for t in torch.autograd.grad(mixed.square().mean(), targets))
    reference = core(x, initial, reset, reference=True)[0]
    result = dict(task=task, forward_max_abs=max(errors), gradient_max_abs=grad_errors,
                  bf16_diagnostic_max_abs=(mixed - reference).abs().max().item(),
                  reset_and_exact_sleep=True, active_gradients=True)
    print(f"{task} 数值通过，前向 {max(errors):.2g}，梯度 {max(grad_errors.values()):.2g}", flush=True)
    return result


class Supervised(v1.Supervised):
    def __init__(self, task, seed, path, factory, count, lr):
        if task == ETT:
            # 预测与联想采用同一套 AdamW 参数分组、裁剪和断点格式。
            super().__init__(MQAR, seed, path, None, baseline=(factory, count, lr))
            self.task = ETT
            self.best_score = self.best_score if self.best_model is not None else math.inf
        else:
            super().__init__(task, seed, path, None, baseline=(factory, count, lr))

    def update(self, x, y, *extras):
        if self.task != ETT:
            return super().update(x, y, *extras)
        self.opt.zero_grad(set_to_none=True)
        with v1.mixed_precision():
            loss = train.objective(ETT, self.model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.opt.step()
        return loss.detach()


def forecast(run, data):
    schedule = train.schedule(ETT, "full")
    predict = train.predict
    inference = v1.Inference()

    def evaluate(model, name, x, select):
        with v1.mixed_precision():
            return inference(lambda batch: predict(model, name, batch, None), x)

    for epoch in range(run.position, schedule.epochs):
        if run.best_model is not None and epoch - run.best_position >= schedule.patience:
            break
        run.model.train()
        train.set_seed(4_000_000 * run.seed + epoch)
        rng = train.generator(8_000_000 * run.seed + epoch)
        progress = (epoch - schedule.warmup) / (schedule.epochs - schedule.warmup - 1)
        factor = ((epoch + 1) / schedule.warmup if epoch < schedule.warmup else
                  .05 + .95 * (1 + math.cos(math.pi * progress)) / 2)
        run.lr.fill_(run.base_lr * factor)
        losses = torch.zeros((), device="cuda")
        for step, (x, y, _) in enumerate(data.batches("train", schedule.batch, rng), 1):
            losses += run.runner(x, y, eligible=len(x) == schedule.batch)
        loss = float(losses / step)
        if not math.isfinite(loss):
            raise FloatingPointError(f"{ETT} 第 {epoch + 1} 轮训练损失非有限")
        with patch.object(train, "predict", evaluate):
            score = train.evaluate(run.model, data, ETT, "valid", schedule.batch)["mse"]
        if score < run.best_score:
            run.select(score, epoch + 1)
        run.history.append(dict(epoch=epoch + 1, steps=step, loss=loss, validation=score))
        run.save(epoch + 1)
        print(f"{ETT} s{run.seed} {epoch + 1}/{schedule.epochs} 损失 {loss:.5f} 验证 {score:.5f}", flush=True)

    def test():
        with patch.object(train, "predict", evaluate):
            return train.final_metrics(run.model, data, ETT, schedule.batch)

    row = run.finish(sum(h["steps"] for h in run.history), test)
    row["test_detail"] = row["test"]
    row["test"] = {case: metrics["mse"] for case, metrics in row["test_detail"].items()}
    return row


@torch.inference_mode()
def audit_forecast(run, data):
    from itertools import islice

    model = run.model
    audit = v1.Audit()
    graph = v1.Inference()

    def predict(x):
        normalized, _ = model.revin.normalize(x)
        return model.backbone.core(model.input(normalized), trace=True)[2]

    for x, _, _ in islice(data.batches("test", train.schedule(ETT, "full").batch, train.generator(43981)), 4):
        with v1.mixed_precision():
            trace = graph(predict, x)
        audit.add(trace)
    return {"clean": audit.result()}


def lunar(seed, path):
    import control

    control.configure(seed, "cuda", 1)
    torch.cuda.reset_peak_memory_stats()
    model = make(LUNAR)
    args = argparse.Namespace(task="lunar", family=FAMILY, seed=seed, updates=None, envs=64, episodes=32,
                              device="cuda", cache=path, graph=True, archived=False)
    evaluate = control.evaluate
    audit = {}
    evaluation_started = None

    class Updater(control.Updater):
        def __init__(self, trained, device, graph):
            super().__init__(trained, device, graph)
            self.runner = recipe.CudaTrainingStep(SimpleNamespace(watch=False, topology_version=0), self.step)

        def __call__(self, *inputs):
            return self.runner(*inputs)

    def score(options, policy, regime, *args, **kwargs):
        nonlocal evaluation_started
        if evaluation_started is None:
            evaluation_started = time.monotonic()
        policy.audit_frames = []
        try:
            result = evaluate(options, policy, regime, *args, **kwargs)
            values = policy.audit_frames
        finally:
            policy.audit_frames = None
        out = v1.Audit()
        lengths = torch.tensor(result[0]["lengths"])
        for start in range(0, len(values), 64):
            subset = values[start:start + 64]
            trace = Trace(*(torch.cat(parts, dim=1) for parts in zip(*subset, strict=True)))
            mask = torch.arange(start, start + len(subset))[None] < lengths[:, None]
            out.add(trace, mask)
        audit[regime] = out.result()
        return result

    with patch.multiple(control, policy_for=lambda *_: model, Updater=Updater, evaluate=score):
        control.train_and_score(args, f"{LUNAR} {FAMILY} s{seed}", path)
    row = v1.read(path / "summary.json")
    regimes = row.pop("regimes")
    row.update(test={key: value["mean"] for key, value in regimes.items()}, episodes=regimes,
               audit=audit, gradient_steps=513 * 8,
               elapsed_seconds=row["history"][-1]["elapsed"] + time.monotonic() - evaluation_started,
               peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    return row


@lru_cache(maxsize=1)
def forecast_data():
    return train.open_data(ETT, "cuda")


def trial(task, seed, host, stamp, *, family=FAMILY, width=None, baseline_inner=None, factory=None, lr=None):
    width_v2, inner, budget, rate = SETTINGS[task]
    path = CACHE / "full" / task / f"s{seed}"
    if factory is None:
        width, lr = width_v2, rate
        factory, count = lambda: make(task), parameters(task)
    else:
        inner = baseline_inner
        path = CACHE / "baselines" / task / family / f"s{seed}"
        with torch.device("meta"):
            count = budget_count(factory(), task)
    destination = path / "result.json"
    common = dict(task=task, seed=seed, family=family, width=width, inner=inner, budget=budget, lr=lr,
                  parameters=count, architecture=architecture(task) if family == FAMILY else None,
                  runtime=host, sources=stamp)
    if task == ETT:
        common["dataset_sha256"] = task_data(ETT)["ETTm1.csv"]
    if task == LUNAR:
        common["environment"] = task_data(LUNAR)
    with v1.trial_lock(path):
        protocol = path / "protocol.json"
        if protocol.exists() and v1.read(protocol) != common:
            raise ValueError(f"缓存配方已经变化：{path}")
        if not destination.exists():
            v1.write(protocol, common)
            before = v1.gpu_sample()
            additional = {}
            if task == LUNAR:
                row = lunar(seed, path)
                checkpoint = path / "checkpoint.pt"
            else:
                data = v1.vision_data() if task == VISION else forecast_data() if task == ETT else None
                run = Supervised(task, seed, path, factory, count, lr)
                if task == VISION:
                    row = v1.cifar(run, data)
                    additional["dataset_sha256"] = data.sha256
                elif task == MQAR:
                    row = v1.mqar(run)
                elif task == ETT:
                    row = forecast(run, data)
                else:
                    row = v1.tracking(run)
                if family == FAMILY and task != PARITY:
                    row["audit"] = audit_forecast(run, data) if task == ETT else v1.audit_supervised(run, data)
                checkpoint = run.best
            row.update(common, **additional, gpu_before=before, gpu_after=v1.gpu_sample(),
                       checkpoint_sha256=vision.digest(checkpoint))
            v1.write(destination, row)
        for name in ("resume.bin", "selected.bin", "resume.pt", "checkpoint.pt"):
            (path / name).unlink(missing_ok=True)
        return v1.read(destination)


def publish():
    subprocess.run([sys.executable, "-W", "error", "-m", "runs.neurofield_v2.plot_report"], check=True)


def forecast_baselines(host, stamp):
    from models import AxiomBackbone

    public = HERE.parent / "axiomnet_public_suite_v1/benchmark_summary.json"
    historical = v1.read(public)["cells"][ETT]
    task = recipe.v3.TASKS[ETT]
    stamp = stamp | {p.relative_to(ROOT).as_posix(): vision.digest(p) for p in
                     (public, HERE.parent / "axiomnet_public_suite_v1/fair_models.py",
                      HERE.parent / "axiomnet_v1/models.py")}
    for label, name in (("Transformer", "CausalTransformer"), ("DeltaNet", "AxiomNet")):
        target = SETTINGS[ETT][2]
        anchor = historical[name]["0"]
        if name == "AxiomNet":
            # 等宽调整的两档分别低于和高于窗口，保留历史头宽并匹配 SwiGLU 内宽。
            width = anchor["width"]
            inner = 2 * width + round((target - anchor["parameters"]) / (3 * width * task.depth))
        else:
            with torch.device("meta"):
                options = [(w, sum(p.numel() for p in recipe.v3.public.make_model(task, name, w).parameters()))
                           for w in range(task.heads, 129, task.heads)]
            width, _ = min(options, key=lambda entry: abs(entry[1] - target))
            inner = None

        def build():
            model = recipe.v3.public.make_model(task, name, width)
            if inner is not None:
                model.backbone.axiom = AxiomBackbone(width, task.heads, task.depth, inner)
            return model

        for seed in SEEDS:
            trial(ETT, seed, host, stamp, family=label, width=width, baseline_inner=inner,
                  factory=build, lr=historical[name][str(seed)]["lr"])
            publish()
    forecast_data.cache_clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("geometry", "verify", "pipeline", "baselines"))
    parser.add_argument("tasks", nargs="*", metavar="任务")
    args = parser.parse_args()
    if set(args.tasks) - {*TASKS, PARITY}:
        parser.error("任务名称须为 " + "、".join((*TASKS, PARITY)))
    if args.action == "geometry":
        for task in (*TASKS, PARITY):
            print(task, architecture(task), SETTINGS[task][:3], parameters(task))
        return
    torch._dynamo.config.recompile_limit = 128
    torch._dynamo.config.accumulated_recompile_limit = 512
    host, stamp = v1.runtime(), source_stamp()
    with v1.trial_lock(ROOT / ".cache" / "ortho_bench" / "gpu"):
        if args.action == "baselines":
            forecast_baselines(host, stamp)
            return
        gate_path = CACHE / "equivalence.json"
        prior = v1.read(gate_path) if gate_path.exists() else {}
        trusted = prior.get("sources") == stamp and prior.get("runtime") == host
        gate = dict(sources=stamp, runtime=host, records=prior["records"] if trusted else {})
        for task in TASKS:
            if task not in gate["records"]:
                gate["records"][task] = verify_equivalence(task)
                v1.write(gate_path, gate)
        if args.action == "verify":
            return
        parity = trial(PARITY, 0, host, stamp)
        passed = all(value == 1. for value in parity["test"].values())
        print(f"奇偶校验{'通过' if passed else '未通过'}，各长度准确率 {parity['test']}", flush=True)
        publish()
        for task in args.tasks or TASKS:
            if task == PARITY:
                continue
            for seed in SEEDS:
                trial(task, seed, host, stamp)
                publish()
            if task == VISION:
                v1.vision_data.cache_clear()
            if task == ETT:
                forecast_data.cache_clear()
        if not args.tasks:
            forecast_baselines(host, stamp)


if __name__ == "__main__":
    main()
