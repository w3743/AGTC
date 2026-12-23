"""Offline adapter for the published AxiomNet v3 and public-suite task recipes."""
import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from neurograph_model import NeuroGraphBackbone, NeuroGraphPolicy, match_budget
from plasticity import PlasticityConfig, SelfOrganizationController
import protocol_v3 as v3
from models_v3 import CLEAN, UNIFIED

HERE = Path(__file__).resolve().parent
CACHE = v3.ROOT / ".cache" / "neurograph_v2"
TASKS = ("Parity", "A4", "MQAR-256", "SpeechCommands-v2", v3.LUNAR, v3.FORECAST)
FAMILIES = ("NeuroGraphV2", "NeuroGraphV2-SelfOrg", "NeuroGraphV2-Static", "NeuroGraphV2-NoFeedback")
RATES = {"Parity": (.001, .003), "A4": (.001, .003), "MQAR-256": (.001,),
         "SpeechCommands-v2": (.001,), v3.LUNAR: (.0003,), v3.FORECAST: (.0001, .0005, .001)}


class SuiteBackbone(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.graph = core

    def forward(self, x, state=None, reset=None, cache=False):
        return self.graph(x, state, reset)


def make_model(task, family, width, inner, homogeneous=False):
    if family not in FAMILIES or task not in TASKS:
        raise ValueError(f"Unknown NeuroGraph cell {task}/{family}")
    config = v3.TASKS[task]
    slots = (4, 2) if config.target <= 80_000 else (6, 3) if config.target <= 250_000 else (6, 4)
    core = NeuroGraphBackbone(width, config.heads, inner, *slots,
                              feedback=family != "NeuroGraphV2-NoFeedback", homogeneous=homogeneous)
    if task == v3.LUNAR:
        return NeuroGraphPolicy(config.inputs, config.outputs, core)
    model = v3.public.make_model(config, "AxiomNet", width)
    model.backbone = SuiteBackbone(core)
    return model


def graph_of(model):
    return model.core if isinstance(model, NeuroGraphPolicy) else model.backbone.graph


@lru_cache
def configuration(task, homogeneous=False):
    config = v3.TASKS[task]
    baselines = tuple(v3.configuration(task, family)[-1] for family in (CLEAN, UNIFIED))
    def factory(width, inner):
        return make_model(task, FAMILIES[0], width, inner, homogeneous)

    target = config.target
    if 80_000 < target <= 250_000:
        return match_budget(target, config.heads, factory, baselines)
    widths = (32, 40, 48) if target <= 80_000 else (64, 72)
    options = []
    with torch.device("meta"):
        for width in widths:
            if width % config.heads:
                continue
            low, high = (sum(p.numel() for p in factory(width, inner).parameters()) for inner in (8, 16))
            slope = (high - low) // 8
            for inner in range(width, 4 * width + 1, 8):
                total = low + (inner - 8) * slope
                if all(max(b, total) / min(b, total) <= 1.10 for b in (target, *baselines)):
                    options.append((abs(total / target - 1), abs(inner / width - 2), width, inner, total))
    if not options:
        raise ValueError(f"No NeuroGraph v2 configuration matches {task}: {target}, {baselines}")
    return min(options)[-3:]


def install_controller(model, optimizer, seed, config=None, hooks=True, total_steps=None):
    controller = SelfOrganizationController(graph_of(model), config=config, seed=seed, total_steps=total_steps)
    controller.attach(optimizer, hooks=hooks)
    if not hooks:
        optimizer.register_step_pre_hook(lambda *_: controller.observe_backward() if controller.graph.watch else None)

    def restore(_optimizer):
        if controller.graph.lifecycle is not None:
            controller.restore(controller.graph.lifecycle)
            controller.arm()

    optimizer.register_load_state_dict_post_hook(restore)
    return controller


def plasticity_schedule(steps, ticks):
    config = PlasticityConfig()
    stride = max(1, math.ceil(steps / (25 * config.period)))
    interval_ticks = config.period * ticks
    return replace(config, decision_intervals=stride, probation_ticks=interval_ticks,
                   spacing_ticks=interval_ticks, consolidated_ticks=8 * interval_ticks,
                   maximum_stability=64 * interval_ticks)


class CudaTrainingStep:
    """Own one fixed-shape optimizer graph per topology version."""
    def __init__(self, graph, update, controller=None):
        self.graph = graph
        self.update = update
        self.controller = controller
        self.stream = torch.cuda.Stream()
        self.key = self.capture = self.inputs = self.loss = None
        self.warmups = 0
        self.counts = dict(eager=0, watch=0, captures=0, replays=0)
        self.phase_counts = {}

    def __call__(self, *args, eligible=True):
        watch = self.graph.watch
        if watch or not eligible:
            mode = "watch" if watch else "remainder"
            self.counts["watch" if watch else "eager"] += 1
            loss = self.update(*args)
        else:
            key = (self.graph.topology_version, tuple(
                None if x is None else (x.shape, x.dtype, x.device) for x in args))
            if key != self.key:
                self.capture = self.inputs = self.loss = None
                self.key, self.warmups = key, 0
            caller = torch.cuda.current_stream()
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                if self.warmups < 2:
                    loss = self.update(*args)
                    self.warmups += 1
                    self.counts["eager"] += 1
                    mode = "warmup"
                else:
                    if self.capture is None:
                        self.inputs = tuple(None if x is None else x.clone() for x in args)
                        self.capture = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(self.capture, stream=self.stream):
                            self.loss = self.update(*self.inputs)
                        self.counts["captures"] += 1
                    else:
                        for dst, src in zip(self.inputs, args, strict=True):
                            if dst is not None:
                                dst.copy_(src)
                    self.capture.replay()
                    self.counts["replays"] += 1
                    mode = "replay"
                    loss = self.loss
            caller.wait_stream(self.stream)
            # Inputs were allocated on the caller stream and consumed on the side stream.
            for value in args:
                if value is not None:
                    value.record_stream(self.stream)
            loss.record_stream(caller)
        if self.controller is not None:
            phase = self.controller.phase(self.controller.index + 1)
            counts = self.phase_counts.setdefault(phase, {})
            counts[mode] = counts.get(mode, 0) + 1
            self.controller.after_step()
        return loss


class PublicEvaluation:
    """Replay full held-out batches through the archived scoring loop."""
    def __init__(self, predict, batch):
        self.predict = predict
        self.batch = batch
        self.graphs = {}
        self.version = None
        self.stream = torch.cuda.Stream()

    def __call__(self, model, name, x, select):
        if len(x) != self.batch:
            return self.predict(model, name, x, select)
        version = graph_of(model).topology_version
        if version != self.version:
            self.graphs.clear()
            self.version = version
        key = (x.shape, x.dtype)
        if key not in self.graphs:
            static_x = x.clone()
            static_select = None if select is None else tuple(index.clone() for index in select)
            capture = torch.cuda.CUDAGraph()
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                self.predict(model, name, static_x, static_select)
            with torch.cuda.graph(capture, stream=self.stream), torch.autocast("cuda", dtype=torch.bfloat16,
                                                                              cache_enabled=False):
                output = self.predict(model, name, static_x, static_select)
            self.graphs[key] = capture, static_x, static_select, output
        else:
            capture, static_x, static_select, output = self.graphs[key]
            static_x.copy_(x)
            if select is not None:
                for target, data in zip(static_select, select, strict=True):
                    target.copy_(data)
        capture.replay()
        return output


def finish_graph(result, model, initial, terminal, counts, controller, path):
    graph = graph_of(model)
    result.update(initial_topology=initial, selected_topology=graph.export_topology(),
                  terminal_topology=terminal, selected_backbone_cost=graph.cost(), cuda_training_steps=counts)
    total = sum(p.numel() for p in model.parameters())
    cost = result["selected_backbone_cost"]
    result["selected_active_parameters"] = total - cost["allocated_parameters"] + cost["active_parameters"]
    if controller is not None:
        write_json(path / "plasticity.json", controller.record())
    return result


@dataclass(frozen=True)
class Cell:
    task: str
    family: str
    seed: int
    lr: float
    stage: str
    path: Path
    homogeneous: bool = False

    @property
    def adaptive(self):
        return self.family != "NeuroGraphV2-Static"

    def make(self, width=None):
        selected, inner, _ = configuration(self.task, self.homogeneous)
        return make_model(self.task, self.family, selected if width is None else width, inner, self.homogeneous)


def run_public(cell):
    import train

    v3.require_n1x()
    torch.cuda.reset_peak_memory_stats()
    train.set_seed(cell.seed)
    torch.set_float32_matmul_precision("high")
    started = time.monotonic()
    name = cell.task
    task = v3.TASKS[name]
    recipe = train.schedule(name, cell.stage)
    model = cell.make().cuda()
    graph = graph_of(model)
    initial = graph.export_topology()
    data = train.open_data(name, "cuda")
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    lr = torch.tensor(cell.lr, device="cuda")
    opt = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0}],
                            lr=lr, weight_decay=.01, fused=True, capturable=True)
    if name == "MQAR-256":
        batches, ticks = recipe.steps, 256
    elif task.group == "audio":
        batches, ticks = math.ceil(len(data.x["train"]) / recipe.batch), 101
    else:
        ticks = len(data.offset) - data.horizon
        lo, hi = data.bounds["train"]
        batches = math.ceil((hi - lo - len(data.offset) + 1) / recipe.batch)
    controller = (install_controller(model, opt, cell.seed,
                                     plasticity_schedule(recipe.epochs * batches, ticks), hooks=False,
                                     total_steps=recipe.epochs * batches)
                  if cell.adaptive else None)

    def update(x, y, *indices):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = train.objective(name, train.predict(model, name, x, indices or None), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss.detach()

    stepper = CudaTrainingStep(graph, update, controller)
    resume, best = cell.path / "resume.pt", cell.path / "best.pt"
    start, history, best_value, best_epoch, prior_elapsed = 0, [], None, -1, 0.
    if resume.exists():
        payload = torch.load(resume, weights_only=True, map_location="cpu")
        model.load_state_dict(payload["model"])
        opt.load_state_dict(payload["optimizer"])
        for group in opt.param_groups:
            group["lr"] = lr
        start, history, best_value, best_epoch = (payload[k] for k in ("epoch", "history", "best_value", "best_epoch"))
        stepper.counts.update(payload["cuda_training_steps"])
        stepper.phase_counts.update(payload.get("phase_cuda_steps", {}))
        prior_elapsed = payload["elapsed"]
    metric = train.metric_key(name)
    evaluation = PublicEvaluation(train.predict, recipe.batch)
    for epoch in range(start, recipe.epochs):
        if recipe.patience and epoch - best_epoch >= recipe.patience:
            break
        model.train()
        train.set_seed(4_000_000 * cell.seed + epoch)
        rng = train.generator(8_000_000 * cell.seed + epoch)
        progress = (epoch - recipe.warmup) / max(1, recipe.epochs - recipe.warmup - 1)
        factor = ((epoch + 1) / recipe.warmup if epoch < recipe.warmup else
                  .05 + .95 * (1 + math.cos(math.pi * progress)) / 2)
        lr.fill_(cell.lr * factor)
        losses = torch.zeros((), device="cuda")
        for step, (x, y, select) in enumerate(data.batches("train", recipe.batch, rng, steps=recipe.steps), 1):
            if task.group == "audio":
                x = data.normalize(x)
            losses += stepper(x, y, *(select or ()), eligible=len(x) == recipe.batch)
        avg_loss = float(losses / step)
        if not math.isfinite(avg_loss):
            raise FloatingPointError(f"{name} {cell.family} LR {cell.lr}: nonfinite mean loss")
        with patch.object(train, "predict", evaluation):
            validation = train.evaluate(model, data, name, "valid", recipe.batch)
        value = validation[metric]
        history.append(dict(epoch=epoch + 1, steps=step, mean_loss=avg_loss, validation=validation))
        if best_value is None or (value < best_value if metric == "mse" else value > best_value):
            best_value, best_epoch = value, epoch + 1
            train.cache_checkpoint(best, model.state_dict())
        train.cache_checkpoint(resume, dict(model=model.state_dict(), optimizer=opt.state_dict(),
                                           epoch=epoch + 1, best_value=best_value, best_epoch=best_epoch,
                                           history=history, cuda_training_steps=stepper.counts,
                                           phase_cuda_steps=stepper.phase_counts,
                                           elapsed=prior_elapsed + time.monotonic() - started))
        print(f"{name} {cell.family} s{cell.seed} e{epoch + 1}/{recipe.epochs} loss={avg_loss:.5g} val={validation}",
              flush=True)
    terminal = graph.export_topology()
    stepper.capture = stepper.inputs = stepper.loss = None
    model.load_state_dict(torch.load(best, weights_only=True, map_location="cpu"))
    result = dict(width=graph.width, parameters=sum(p.numel() for p in model.parameters()), epochs=len(history),
                  gradient_steps=sum(h["steps"] for h in history), selected_epoch=best_epoch,
                  validation={metric: best_value})
    if cell.stage == "full":
        with patch.object(train, "predict", evaluation):
            result["test"] = train.final_metrics(model, data, name, recipe.batch)
    result.update(phase_cuda_steps=stepper.phase_counts,
                  elapsed_seconds=prior_elapsed + time.monotonic() - started,
                  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
    return finish_graph(result, model, initial, terminal, stepper.counts, controller, cell.path)


def run_tracking(cell):
    import train

    tracking = v3.tracking
    v3.require_n1x()
    torch.cuda.reset_peak_memory_stats()
    tracking.set_seed(cell.seed)
    torch.set_float32_matmul_precision("high")
    started = time.monotonic()
    model = cell.make().cuda()
    graph = graph_of(model)
    initial = graph.export_topology()
    opt = torch.optim.AdamW(model.parameters(), lr=cell.lr, weight_decay=.01, fused=True, capturable=True)
    controller = (install_controller(model, opt, cell.seed, plasticity_schedule(tracking.STEPS, 32),
                                     hooks=False, total_steps=tracking.STEPS)
                  if cell.adaptive else None)
    table = tracking.multiplication(cell.task, "cuda")
    rng = torch.Generator(device="cuda").manual_seed(cell.seed + 1_500_017)
    tokens = torch.empty((tracking.BATCH, 32), dtype=torch.long, device="cuda")
    positions = torch.arange(32, device="cuda")
    validation = tracking.heldout(table, 32, 42_000_017, count=2048)
    best, best_step, start, prior_elapsed = -1., 0, 0, 0.
    best_path = cell.path / "best.pt"

    def update(tokens, labels, include):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tokens)
            losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
            loss = (losses * include).sum() / include.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss.detach()

    stepper = CudaTrainingStep(graph, update, controller)
    resume = cell.path / "resume.pt"
    if resume.exists():
        payload = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"])
        opt.load_state_dict(payload["optimizer"])
        rng.set_state(payload["rng"])
        start, best, best_step, prior_elapsed = (payload[k] for k in ("step", "best", "best_step", "elapsed"))
        stepper.counts.update(payload["cuda_training_steps"])
        stepper.phase_counts.update(payload.get("phase_cuda_steps", {}))
    for step in range(start + 1, tracking.STEPS + 1):
        tokens.random_(len(table), generator=rng)
        lengths = torch.randint(4, 33, (tracking.BATCH, 1), generator=rng, device="cuda")
        loss = stepper(tokens, tracking.products(tokens, table), positions < lengths)
        if step % 200 == 0 or step == tracking.STEPS:
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"{cell.task} {cell.family}: nonfinite training loss")
            value = tracking.accuracy(model, *validation)
            if value >= best:
                best, best_step = value, step
                train.cache_checkpoint(best_path, model.state_dict())
            print(f"{cell.task} {cell.family} s{cell.seed} LR={cell.lr} {step}/{tracking.STEPS} val={value:.4f}",
                  flush=True)
        if step % 100 == 0 or step == tracking.STEPS:
            train.cache_checkpoint(resume, dict(model=model.state_dict(), optimizer=opt.state_dict(),
                                               rng=rng.get_state(), step=step, best=best, best_step=best_step,
                                               elapsed=prior_elapsed + time.monotonic() - started,
                                               cuda_training_steps=stepper.counts,
                                               phase_cuda_steps=stepper.phase_counts))
    terminal = graph.export_topology()
    stepper.capture = stepper.inputs = stepper.loss = None
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    model.eval()
    test = {f"L{length}": {"accuracy": tracking.accuracy(model, *tracking.heldout(table, length, 47_000_013 + length))}
            for length in tracking.LENGTHS[cell.task]}
    result = dict(width=graph.width, parameters=sum(p.numel() for p in model.parameters()), gradient_steps=tracking.STEPS,
                  selected_step=best_step, validation={"accuracy": best}, test=test,
                  phase_cuda_steps=stepper.phase_counts,
                  elapsed_seconds=prior_elapsed + time.monotonic() - started,
                  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
    return finish_graph(result, model, initial, terminal, stepper.counts, controller, cell.path)


def run_lunar(cell):
    import control

    v3.require_n1x()
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    control.configure(cell.seed, "cuda", 1)
    model = cell.make()
    initial = model.core.export_topology()
    args = argparse.Namespace(task="lunar", family=cell.family, seed=cell.seed, updates=None, envs=64,
                              episodes=32, device="cuda", cache=cell.path, graph=True, archived=False)
    original_updater = control.Updater
    controller = stepper = None

    class Updater(original_updater):
        def __init__(self, trained, device, graph):
            nonlocal controller, stepper
            super().__init__(trained, device, graph)
            trained.core.capture_safe = True
            if cell.adaptive:
                controller = install_controller(trained, self.opt, cell.seed,
                                                plasticity_schedule(513 * 8, control.HORIZON),
                                                hooks=False, total_steps=513 * 8)
            stepper = CudaTrainingStep(trained.core, self.step, controller)

        def __call__(self, *inputs):
            return stepper(*inputs)

    with patch.object(control, "policy_for", return_value=model), patch.object(control, "Updater", Updater):
        control.train_and_score(args, f"{v3.LUNAR} {cell.family} s{cell.seed}", cell.path)
    result = v3.read(cell.path / "summary.json")
    result["test"] = {key: dict(values, **{"return": values["mean"]}) for key, values in result.pop("regimes").items()}
    trained_topology = model.core.export_topology()
    if cell.adaptive and controller is None:
        controller = SelfOrganizationController(model.core, plasticity_schedule(513 * 8, control.HORIZON),
                                                cell.seed, total_steps=513 * 8)
    counts = stepper.counts if stepper is not None else None
    result.update(width=model.core.width, elapsed_seconds=time.monotonic() - started,
                  phase_cuda_steps=stepper.phase_counts if stepper is not None else {},
                  gradient_steps=513 * 8, peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
    return finish_graph(result, model, initial, trained_topology, counts, controller, cell.path)


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def source_hashes():
    local = (HERE / name for name in ("local.sh", "neurograph_model.py", "plasticity.py", "protocol_ng.py", "verify_ng.py"))
    archive = (v3.HERE / name for name in ("models_v3.py", "delta_v3_cuda.py", "protocol_v3.py"))
    v1 = (v3.V1 / name for name in ("models.py", "control.py"))
    public = (v3.PUBLIC / name for name in ("train.py", "task_models.py", "fair_models.py", "sequence_data.py", "media.py"))
    ng_v1 = (HERE.parent / "neurograph_v1" / name for name in ("neurograph_model.py", "plasticity.py"))
    sources = (*local, *archive, *v1, *public, *ng_v1, v3.V2 / "tracking.py", HERE.parents[1] / "public_benchmark_models.py")
    return {str(path.relative_to(HERE.parents[1])): v3.digest(path) for path in sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--family", choices=FAMILIES, default=FAMILIES[0])
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", choices=("sweep", "full"), default="full")
    parser.add_argument("--homogeneous", action="store_true")
    args = parser.parse_args()
    rates = RATES[args.task]
    if args.lr is None and len(rates) > 1:
        parser.error(f"Specify a published learning rate for {args.task}: {rates}")
    lr = args.lr if args.lr is not None else rates[0]
    if lr not in rates:
        parser.error(f"Published learning rates for {args.task}: {rates}")
    path = CACHE / "cells" / args.task / args.family / ("unified" if args.homogeneous else "differentiated")
    path = path / args.stage / f"s{args.seed}-{lr:g}"
    from common import trial_lock

    with trial_lock(path):
        stamp = path / "sources.json"
        sources = source_hashes()
        if stamp.exists() and v3.read(stamp) != sources:
            raise RuntimeError(f"Existing cell has different source digests: {path}")
        if (path / "result.json").exists():
            return
        write_json(stamp, sources)
        cell = Cell(args.task, args.family, args.seed, lr, args.stage, path, args.homogeneous)
        torch.backends.cudnn.allow_tf32 = True
        run = run_tracking if cell.task in v3.TRACKING else run_lunar if cell.task == v3.LUNAR else run_public
        result = run(cell)
        _, inner, total = configuration(cell.task, cell.homogeneous)
        if result["parameters"] != total:
            raise RuntimeError(f"Parameter count changed for {cell}")
        write_json(path / "result.json", dict(result, task=cell.task, family=cell.family, seed=cell.seed,
                                             lr=cell.lr, stage=cell.stage, inner=inner, source_sha256=sources))


if __name__ == "__main__":
    main()
