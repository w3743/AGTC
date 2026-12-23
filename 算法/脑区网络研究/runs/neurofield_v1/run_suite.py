"""本机全预算实验、逐拍数值验收及断点续跑。"""
import argparse
from functools import lru_cache
import json
import math
import platform
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from ortho_bench import run_vision_cifar as vision
from neurograph_v2 import protocol_ng as recipe
from neurograph_v4.protocol_ng import gpu_identity, gpu_sample, hardware
from common import trial_lock
import train

from .model import NeuroField, State, Trace


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / HERE.name
TRACK = recipe.v3.tracking
PARITY, A4, MQAR, VISION, LUNAR = "Parity", "A4", "MQAR-256", "Patch-CIFAR-10", "LunarLander-v3"
TASKS, SEEDS = (A4, MQAR, VISION, LUNAR), (0, 1, 2)
SETTINGS = {PARITY: (48, 136, 163_000, .003), A4: (48, 136, 163_000, .003),
            MQAR: (80, 128, 300_000, .001), VISION: (80, 136, 300_000, vision.LR),
            LUNAR: (40, 48, 62_500, .0003)}
ARCH = dict(columns=4, heads=4, slots=4)
LOCKED_PULSES = 1
FAMILY = "NeuroField v1"
REGIMES = ("nominal", "sensor_faults", "heavy_wind", "composite")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, row):
    payload = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if len(payload.encode("utf-8")) >= 2_000_000:
        raise ValueError(f"证据文件超过 2 MB：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def source_stamp():
    paths = (HERE / "model.py", HERE / "run_suite.py", HERE / "local.sh",
             Path(TRACK.__file__), Path(train.__file__), Path(vision.__file__),
             HERE.parent / "axiomnet_v1/control.py", HERE.parent.parent / "ortho_bench/spec.json")
    return {p.relative_to(ROOT).as_posix(): vision.digest(p) for p in paths}


class SequenceAdapter(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, x, state=None, reset=None, cache=False):
        y, state, _ = self.core(x, state, reset)
        return y, state


class LanderPolicy(nn.Module):
    family, gaussian = FAMILY, False

    def __init__(self, core):
        super().__init__()
        self.core = core
        self.enc, self.actor, self.value = (nn.Linear(a, b) for a, b in
                                            ((8, core.width), (core.width, 4), (core.width, 1)))
        nn.init.orthogonal_(self.actor.weight, .01)
        nn.init.orthogonal_(self.value.weight)
        nn.init.zeros_(self.actor.bias)
        nn.init.zeros_(self.value.bias)
        self.audit_frames = None

    def initial(self, batch, device):
        return tuple(self.core.initial(batch, device))

    def forward(self, obs, reset, state, trace=False):
        y, state, values = self.core(self.enc(obs).tanh(), state, reset, trace=self.audit_frames is not None)
        if self.audit_frames is not None:
            self.audit_frames.append(values)
        return self.actor(y), self.value(y).squeeze(-1), tuple(state), None


def make(task, pulses=LOCKED_PULSES):
    width, inner, _, _ = SETTINGS[task]
    core = NeuroField(width, inner, **ARCH, pulses=pulses)
    if task == LUNAR:
        return LanderPolicy(core)
    if task == VISION:
        # 保留官方输入线性投影、末 16 拍均值和分类头。
        with patch.multiple(vision, V5=FAMILY, Backbone=lambda *_: core):
            model = vision.Classifier(FAMILY, width, inner)
        model.backbone = SequenceAdapter(core)
        return model
    model = recipe.v3.public.make_model(recipe.v3.TASKS[task], "AxiomNet", width)
    model.backbone = SequenceAdapter(core)
    return model


@lru_cache
def parameters(task):
    with torch.device("meta"):
        total = sum(p.numel() for p in make(task).parameters())
    budget = SETTINGS[task][2]
    if abs(total - budget) > .05 * budget:
        raise ValueError(f"{task} 参数量 {total} 超预算 {budget}")
    return total


def runtime():
    host = hardware()
    if platform.machine() != "aarch64" or "wsl2" not in platform.release().lower():
        raise RuntimeError("全预算实验仅允许在本机 ARM64 WSL2 运行")
    train.require_n1x()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("仅允许一张可见本机 N1X")
    return dict(hardware=host, gpu_identity=gpu_identity(), torch=str(torch.__version__),
                cuda=torch.version.cuda)


def verify_equivalence(pulses, cached=()):
    """各实际柱宽、混合重置、强制休眠和两个脉动配置的逐拍验收。"""
    torch.manual_seed(20261204)
    device = "cuda"
    records = {(r["task"], r["pulses"]): r for r in cached}
    for task, pulses in [(t, pulses) for t in TASKS] + [(A4, 3 - pulses)]:
        if (task, pulses) in records:
            continue
        width, inner, _, _ = SETTINGS[task]
        core = NeuroField(width, inner, **ARCH, pulses=pulses).to(device)
        with torch.no_grad():
            core.threshold[-1] = 100.
        reset = torch.tensor([[0, 0, 1, 0, 0], [1, 0, 0, 0, 1], [0, 0, 0, 0, 0]],
                             device=device, dtype=torch.bool)
        x = torch.randn(3, 5, width, device=device).requires_grad_()
        initial = State(*(torch.randn_like(p) * .25 for p in core.initial(len(x), device)))
        weights = core.weights(torch.float32)
        errors = []
        states = [initial, initial]
        records = [[], []]
        from .model import compiled_step
        for signal, cut in zip(x.unbind(1), reset.unbind(1), strict=True):
            for index, step in enumerate((NeuroField.step, compiled_step)):
                y, state, values = step(core, signal, states[index], cut, weights, not index, True)
                states[index] = state
                records[index].extend((y, *state, *(v for tr in values for v in tr)))
        upstream = [torch.randn_like(t) / math.sqrt(t.numel()) for t in records[0]]
        targets = (x, *core.parameters())
        grads = [torch.autograd.grad(row, targets, upstream) for row in records]
        for a, b in zip(*records, strict=True):
            error = (a - b).abs().max().item()
            if error >= 1e-4 or not math.isfinite(error):
                raise AssertionError(f"{task} 前向误差 {error}")
            errors.append(error)
        grad_diff = {}
        for name, a, b in zip(("输入", *(n for n, _ in core.named_parameters())), *grads, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4, msg=f"{task} 参数梯度 {name}")
            grad_diff[name] = (a - b).abs().max().item()
        torch.testing.assert_close(states[1].memory[2, -1], initial.memory[2, -1], rtol=0, atol=0)
        torch.testing.assert_close(states[1].tail[2, -1], initial.tail[2, -1], rtol=0, atol=0)
        assert states[1].memory[:2, -1].count_nonzero().item() == 0
        assert states[1].tail[:2, -1].count_nonzero().item() == 0
        # 同时核对训练实际调用的不返回审计张量路径。
        a, sa, _ = core(x, initial, reset, reference=True)
        b, sb, _ = core(x, initial, reset)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            mixed, sm, _ = core(x, initial, reset)
        for ref, result in zip((a, *sa), (b, *sb), strict=True):
            torch.testing.assert_close(ref, result, atol=1e-5, rtol=1e-4)
            errors.append((ref - result).abs().max().item())
        upstream = torch.rand_like(a)
        for name, ref, result in zip(("输入", *(n for n, _ in core.named_parameters())),
                                     torch.autograd.grad(a, targets, upstream),
                                     torch.autograd.grad(b, targets, upstream), strict=True):
            torch.testing.assert_close(ref, result, atol=1e-5, rtol=1e-4, msg=f"{task} 训练梯度 {name}")
            grad_diff[name] = max(grad_diff[name], (ref - result).abs().max().item())
        assert all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in (mixed, *sm))
        torch.autograd.grad(mixed, targets, upstream)
        records[task, pulses] = dict(task=task, pulses=pulses, forward_max_abs=max(errors),
                                     gradient_max_abs=grad_diff, bf16_diagnostic_max_abs=(mixed - a).abs().max().item(),
                                     reset_and_exact_sleep=True)
        print(f"{task} 脉动 {pulses} 前向 {max(errors):.2g} 梯度 {max(grad_diff.values()):.2g}", flush=True)
    return list(records.values())


class Inference:
    """测试时复用固定形状图，保留官方样本、精度和批大小。"""
    def __init__(self):
        self.graphs = {}

    def __call__(self, predict, x, *indices):
        key = tuple((v.shape, v.dtype) for v in (x, *indices))
        if key not in self.graphs:
            static = tuple(t.clone() for t in (x, *indices))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                predict(*static)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = predict(*static)
            self.graphs[key] = graph, static, output
        graph, static, output = self.graphs[key]
        for dst, src in zip(static, (x, *indices), strict=True):
            dst.copy_(src)
        graph.replay()
        return output


def mixed_precision():
    return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)


class Supervised:
    def __init__(self, task, seed, path, pulses, *, baseline=None):
        train.set_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        self.started = time.monotonic()
        self.task, self.seed, self.path = task, seed, path
        if baseline is None:
            self.model = make(task, pulses).cuda()
            count, self.base_lr = parameters(task), SETTINGS[task][3]
        else:
            factory, count, self.base_lr = baseline
            self.model = factory().cuda()
        assert sum(p.numel() for p in self.model.parameters()) == count
        self.lr = torch.tensor(self.base_lr, device="cuda")
        groups = self.model.parameters()
        if task == MQAR:
            weights, biases = ([p for p in self.model.parameters() if (p.ndim > 1) == decay]
                               for decay in (True, False))
            groups = [{"params": weights}, {"params": biases, "weight_decay": 0.}]
        self.opt = torch.optim.AdamW(groups, lr=self.lr, fused=True, capturable=True,
                                     weight_decay=vision.DECAY if task == VISION else .01)
        static = SimpleNamespace(watch=False, topology_version=0)
        self.runner = recipe.CudaTrainingStep(static, self.update)
        self.resume, self.best = path / "resume.bin", path / "selected.bin"
        self.history, self.position, self.elapsed = [], 0, 0.
        self.best_score, self.best_position, self.best_model = -1., 0, None
        self.rng = torch.Generator(device="cuda").manual_seed(seed + 1_500_017)
        if self.resume.exists():
            row = torch.load(self.resume, map_location="cpu", weights_only=True)
            self.model.load_state_dict(row["weights"])
            self.opt.load_state_dict(row["optimizer"])
            for group in self.opt.param_groups:
                group["lr"] = self.lr
            self.rng.set_state(row["rng"])
            self.history = row["history"]
            self.position, self.elapsed = row["position"], row["elapsed"]
            self.best_score, self.best_position, self.best_model = row["best"]
            self.runner.counts.update(row["cuda_graph"])

    def update(self, x, y, *extras):
        self.opt.zero_grad(set_to_none=True)
        with mixed_precision():
            if self.task == VISION:
                loss = F.cross_entropy(self.model(x), y)
            elif self.task == MQAR:
                loss = train.objective(self.task, train.predict(self.model, self.task, x, extras), y)
            else:
                losses = F.cross_entropy(self.model(x).transpose(1, 2), y, reduction="none")
                (include,) = extras
                loss = (losses * include).sum() / include.sum()
        loss.backward()
        if self.task != VISION:
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.opt.step()
        return loss.detach()

    def elapsed_seconds(self):
        return self.elapsed + time.monotonic() - self.started

    def select(self, score, position):
        self.best_score, self.best_position = score, position
        self.best_model = {k: t.detach().cpu() for k, t in self.model.state_dict().items()}

    def save(self, position):
        train.cache_checkpoint(self.resume, dict(weights=self.model.state_dict(), optimizer=self.opt.state_dict(),
                               position=position, elapsed=self.elapsed_seconds(), history=self.history,
                               best=(self.best_score, self.best_position, self.best_model),
                               rng=self.rng.get_state(), cuda_graph=self.runner.counts))

    def finish(self, steps, evaluation):
        self.runner.capture = self.runner.inputs = self.runner.loss = None
        if self.best_model is not None:
            self.model.load_state_dict(self.best_model)
        self.model.eval()
        test = evaluation()
        torch.cuda.synchronize()
        elapsed = self.elapsed_seconds()
        train.cache_checkpoint(self.best, self.model.state_dict())
        return dict(test=test, history=self.history, gradient_steps=steps, elapsed_seconds=elapsed,
                    validation=self.best_score if self.best_model is not None else None,
                    selected_position=self.best_position if self.best_model is not None else None,
                    peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    cuda_graph=self.runner.counts)


def tracking(run, max_steps=TRACK.STEPS, final=True):
    task = run.task
    table = TRACK.multiplication(task, "cuda")
    val = TRACK.heldout(table, 32, 42_000_017, count=2048)
    positions = torch.arange(32, device="cuda")
    eval_graph = Inference()

    def predict(x, select):
        return eval_graph(lambda tokens: run.model(tokens, select), x)

    def accuracy(data):
        # 官方准确率调用模型后立即消费 logits，缓存只替换前向执行。
        return TRACK.accuracy(predict, *data)

    run.model.train()
    for i in range(run.position + 1, max_steps + 1):
        x = torch.randint(len(table), (TRACK.BATCH, 32), generator=run.rng, device="cuda")
        lengths = torch.randint(4, 33, (TRACK.BATCH, 1), generator=run.rng, device="cuda")
        loss = run.runner(x, TRACK.products(x, table), positions < lengths)
        if i % 200 == 0 or i == max_steps:
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"{task} 第 {i} 步训练损失非有限")
            with mixed_precision():
                score = accuracy(val)
            if score >= run.best_score:
                run.select(score, i)
            run.history.append(dict(step=i, loss=loss_value, validation=score))
            print(f"{task} s{run.seed} {i}/{max_steps} 损失 {loss_value:.5f} 验证 {score:.4%}", flush=True)
        if i % 100 == 0 or i == max_steps:
            run.save(i)

    def test():
        if not final:
            return {}
        with mixed_precision():
            return {f"L{length}": accuracy(TRACK.heldout(table, length, 47_000_013 + length))
                    for length in TRACK.LENGTHS[task]}

    return run.finish(max_steps, test)


def mqar(run):
    schedule = train.schedule(MQAR, "full")
    data = train.open_data(MQAR, "cuda")
    predict = train.predict
    eval_graph = Inference()

    def evaluate(model, name, x, select):
        with mixed_precision():
            return eval_graph(lambda value, *indices: predict(model, name, value, indices), x, *select)

    for epoch in range(run.position, schedule.epochs):
        run.model.train()
        train.set_seed(4_000_000 * run.seed + epoch)
        rng = train.generator(8_000_000 * run.seed + epoch)
        progress = (epoch - schedule.warmup) / (schedule.epochs - schedule.warmup - 1)
        factor = ((epoch + 1) / schedule.warmup if epoch < schedule.warmup else
                  .05 + .95 * (1 + math.cos(math.pi * progress)) / 2)
        run.lr.fill_(run.base_lr * factor)
        losses = torch.zeros((), device="cuda")
        for x, y, select in data.batches("train", schedule.batch, rng, steps=schedule.steps):
            losses += run.runner(x, y, *select)
        loss = float(losses / schedule.steps)
        if not math.isfinite(loss):
            raise FloatingPointError(f"{MQAR} 第 {epoch + 1} 轮训练损失非有限")
        with patch.object(train, "predict", evaluate):
            score = train.evaluate(run.model, data, MQAR, "valid", schedule.batch)["accuracy"]
        if score > run.best_score:
            run.select(score, epoch + 1)
        run.history.append(dict(epoch=epoch + 1, loss=loss, validation=score))
        run.save(epoch + 1)
        print(f"{MQAR} s{run.seed} {epoch + 1}/{schedule.epochs} 损失 {loss:.5f} 验证 {score:.4%}", flush=True)

    def test():
        with patch.object(train, "predict", evaluate):
            return {key: value["accuracy"] for key, value in
                    train.final_metrics(run.model, data, MQAR, schedule.batch).items()}

    return run.finish(schedule.epochs * schedule.steps, test)


def cifar(run, data):
    for epoch in range(run.position, vision.EPOCHS):
        run.lr.fill_(vision.LR * (1 + math.cos(math.pi * epoch / vision.EPOCHS)) / 2)
        losses = torch.zeros((), device="cuda")
        for x, y in data.batches(run.seed, epoch):
            losses += len(y) * run.runner(x, y, eligible=len(y) == vision.BATCH)
        loss = float(losses / len(data.y))
        if not math.isfinite(loss):
            raise FloatingPointError(f"{VISION} 第 {epoch + 1} 轮训练损失非有限")
        run.history.append(dict(epoch=epoch + 1, loss=loss))
        run.save(epoch + 1)
        print(f"{VISION} s{run.seed} {epoch + 1}/{vision.EPOCHS} 损失 {loss:.5f}", flush=True)

    @torch.inference_mode()
    def test():
        graph = Inference()
        with mixed_precision():
            hits = sum((graph(run.model, x).argmax(-1) == y).sum() for x, y in
                       zip(data.test.split(vision.BATCH), data.test_y.split(vision.BATCH), strict=True))
        return {"top1": int(hits) / len(data.test_y)}

    return run.finish(vision.EPOCHS * math.ceil(len(data.y) / vision.BATCH), test)



class Audit:
    bins = 20

    def __init__(self):
        self.count = 0
        self.asleep = self.read = self.write = self.alpha = self.bias = self.tau = None
        self.alpha_hist = self.bias_hist = None

    def add(self, trace, mask=None):
        # 完成的环境不再计入统计。保留脉动、柱、头和槽位维度。
        alpha, bias, read, write = (
            x.reshape(-1, *x.shape[2:]) if mask is None else x[mask] for x in trace)
        if not len(alpha):
            return
        self.count += len(alpha)
        totals = dict(asleep=read.sum(-1).eq(0), read=read, write=write, alpha=alpha, bias=bias,
                      tau=-1 / alpha.clamp(1e-7, 1 - 1e-7).log())
        for name, value in totals.items():
            row = value.sum(0, dtype=torch.float64).cpu()
            prior = getattr(self, name)
            setattr(self, name, row if prior is None else prior + row)
        for name, value in (("alpha_hist", alpha), ("bias_hist", bias)):
            indices = (value.cpu() * self.bins).long().clamp_(0, self.bins - 1).flatten(1).T.contiguous()
            counts = torch.zeros((len(indices), self.bins), dtype=torch.int64)
            counts.scatter_add_(1, indices, torch.ones_like(indices))
            counts = counts.reshape(*value.shape[1:], self.bins)
            prior = getattr(self, name)
            setattr(self, name, counts if prior is None else prior + counts)

    def result(self):
        return dict(samples=self.count, bin_edges=[i / self.bins for i in range(self.bins + 1)],
                    **{name: (getattr(self, name) / self.count).tolist()
                       for name in ("asleep", "read", "write", "alpha", "bias", "tau")},
                    alpha_hist=self.alpha_hist.tolist(), bias_hist=self.bias_hist.tolist())


@torch.inference_mode()
def audit_supervised(run, data):
    model, task = run.model, run.task
    graph = Inference()
    core = model.backbone.core
    def audit(batches, encode):
        out = Audit()
        for x in batches:
            with mixed_precision():
                values = graph(lambda batch: core(encode(batch), trace=True)[2], x)
            out.add(values)
        return out.result()

    if task == VISION:
        return {"test": audit(data.test[:4 * vision.BATCH].split(vision.BATCH), model.embed)}
    if task == MQAR:
        task_data = train.open_data(MQAR, "cuda")
        from itertools import islice
        return {f"L{length}": audit((x for x, _, _ in islice(
            task_data.batches("test", 64, train.generator(43981), length=length), 4)), model.input)
                for length in (256, 512)}
    table = TRACK.multiplication(task, "cuda")
    return {f"L{length}": audit(TRACK.heldout(table, length, 47_000_013 + length, count=512)[0].split(128),
                                model.input)
            for length in TRACK.LENGTHS[task]}


def lunar(seed, path, pulses):
    import control
    control.configure(seed, "cuda", 1)
    torch.cuda.reset_peak_memory_stats()
    model = make(LUNAR, pulses)
    args = argparse.Namespace(task="lunar", family=FAMILY, seed=seed, updates=None, envs=64, episodes=32,
                              device="cuda", cache=path, graph=True, archived=False)
    evaluate = control.evaluate
    parent_updater = control.Updater
    audit = {}
    evaluation_started = None

    class Updater(parent_updater):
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
        out = Audit()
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
    row = read(path / "summary.json")
    regimes = row.pop("regimes")
    row.update(test={key: value["mean"] for key, value in regimes.items()}, episodes=regimes,
               audit=audit, gradient_steps=513 * 8,
               elapsed_seconds=row["history"][-1]["elapsed"] + time.monotonic() - evaluation_started,
               peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    return row


@lru_cache(maxsize=1)
def vision_data():
    return vision.Data()


def run_seed(task, seed, host, stamp, *, pulses=LOCKED_PULSES, pilot_steps=None):
    mode = f"pilot_p{pulses}_{pilot_steps}" if pilot_steps is not None else "full"
    path = CACHE / mode / task / f"s{seed}"
    destination = path / "result.json"
    width, inner, budget, lr = SETTINGS[task]
    common = dict(task=task, seed=seed, width=width, inner=inner, budget=budget, lr=lr,
                  parameters=parameters(task), pulses=pulses,
                  mode=mode, architecture=ARCH, runtime=host, sources=stamp)
    with trial_lock(path):
        protocol = path / "protocol.json"
        if protocol.exists() and read(protocol) != common:
            raise ValueError(f"缓存配方已经变化：{path}")
        if destination.exists():
            row = read(destination)
        else:
            write(protocol, common)
            before = gpu_sample()
            if task == LUNAR:
                row = lunar(seed, path, pulses)
                checkpoint = path / "checkpoint.pt"
            else:
                data = vision_data() if task == VISION else None
                run = Supervised(task, seed, path, common["pulses"])
                if pilot_steps is not None:
                    row = tracking(run, pilot_steps, final=False)
                elif task == VISION:
                    row = cifar(run, data)
                    common["dataset_sha256"] = data.sha256
                elif task == MQAR:
                    row = mqar(run)
                else:
                    row = tracking(run)
                if task != PARITY and pilot_steps is None:
                    row["audit"] = audit_supervised(run, data)
                checkpoint = run.best
            row.update(common, gpu_before=before, gpu_after=gpu_sample(),
                       checkpoint_sha256=vision.digest(checkpoint))
            write(destination, row)
        for name in ("resume.bin", "selected.bin", "resume.pt", "checkpoint.pt"):
            (path / name).unlink(missing_ok=True)
    return row


def baseline_geometry(factory, task, stride=1):
    target = SETTINGS[task][2]
    with torch.device("meta"):
        options = [(w, sum(p.numel() for p in factory(w).parameters())) for w in range(24, 81, stride)]
    width, count = min(options, key=lambda p: abs(p[1] - target))
    if abs(count - target) > .05 * target:
        raise ValueError(f"{task} 对照无法匹配预算：{count}")
    return width, count


def run_baselines(host, stamp):
    """补测历史参数超差或缺测的对照，沿用原架构和同一评分协议。"""
    import control
    from lunar_fair_baselines import LunarPolicy
    tracking_source = HERE.parent / "axiomnet_v2/benchmark_summary.json"
    reference = read(tracking_source)["cells"][A4]
    source = (Path(LunarPolicy.__init__.__code__.co_filename), HERE.parent / "axiomnet_v1/models.py",
              HERE.parent / "axiomnet_public_suite_v1/fair_models.py", tracking_source)
    stamp = stamp | {p.relative_to(ROOT).as_posix(): vision.digest(p) for p in source}
    from .plot_report import publish

    def delta_policy(width):
        from models import AxiomBackbone
        model = control.Policy("AxiomNet", 8, 4, False, "lunar")
        model.core = AxiomBackbone(width, 4, 2)
        model.enc, model.actor, model.value = nn.Linear(8, width), nn.Linear(width, 4), nn.Linear(width, 1)
        if model.actor.weight.device.type != "meta":
            for module, gain in ((model.actor, .01), (model.value, 1.)):
                nn.init.orthogonal_(module.weight, gain)
                nn.init.zeros_(module.bias)
        return model

    for task, names in ((A4, ("MambaSSM", "GRU")), (LUNAR, ("MambaSSM", "GRU", "AxiomNet"))):
        for family in names:
            def factory(width):
                if task == A4:
                    return recipe.v3.public.make_model(recipe.v3.TASKS[A4], family, width)
                return delta_policy(width) if family == "AxiomNet" else LunarPolicy(family, width)

            width, count = baseline_geometry(factory, task, stride=4 if family == "AxiomNet" else 1)
            for seed in SEEDS:
                path = CACHE / "baselines" / task / family / f"s{seed}"
                dest = path / "result.json"
                with trial_lock(path):
                    if dest.exists():
                        continue
                    lr = reference[family][str(seed)]["lr"] if task == A4 else .0003
                    config = dict(task=task, family=family, seed=seed, width=width, parameters=count,
                                  lr=lr, mode="matched_baseline", sources=stamp, runtime=host)
                    protocol = path / "protocol.json"
                    if protocol.exists() and read(protocol) != config:
                        raise ValueError(f"补测断点的配方不一致：{path}")
                    write(protocol, config)
                    if task == A4:
                        run = Supervised(task, seed, path, LOCKED_PULSES,
                                         baseline=(lambda: factory(width), count, lr))
                        row = tracking(run)
                        checkpoint = run.best
                    else:
                        settings = argparse.Namespace(task="lunar", family=family, seed=seed, updates=None,
                                                      envs=64, episodes=32, device="cuda", cache=path,
                                                      graph=True, archived=False)
                        control.configure(seed, "cuda", 1)
                        with patch.object(control, "policy_for", return_value=factory(width)):
                            control.train_and_score(settings, f"{LUNAR} {family} s{seed}", path)
                        row = read(path / "summary.json")
                        row["test"] = {k: row["regimes"][k]["mean"] for k in REGIMES}
                        row["elapsed_seconds"] = row["history"][-1]["elapsed"]
                        checkpoint = path / "checkpoint.pt"
                    write(dest, dict(row, **config, checkpoint_sha256=vision.digest(checkpoint)))
                    for name in ("resume.bin", "selected.bin", "resume.pt", "checkpoint.pt"):
                        (path / name).unlink(missing_ok=True)
                    publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("geometry", "verify", "pilot", "pipeline", "baselines"))
    parser.add_argument("--pulses", choices=(1, 2), type=int, default=LOCKED_PULSES)
    parser.add_argument("tasks", nargs="*", metavar="任务")
    args = parser.parse_args()
    if set(args.tasks) - {*TASKS, PARITY}:
        parser.error("任务名称须为 A4、MQAR-256、Patch-CIFAR-10、LunarLander-v3 或 Parity")
    if args.action == "geometry":
        for task in (*TASKS, PARITY):
            print(task, SETTINGS[task][:3], parameters(task))
        return
    torch._dynamo.config.recompile_limit = 128
    torch._dynamo.config.accumulated_recompile_limit = 512
    host = runtime()
    stamp = source_stamp()
    with trial_lock(ROOT / ".cache" / "ortho_bench" / "gpu"):
        if args.action == "baselines":
            run_baselines(host, stamp)
            return
        gate_path = CACHE / "equivalence.json"
        gate = read(gate_path) if gate_path.exists() else {}
        model_key = (HERE / "model.py").relative_to(ROOT).as_posix()
        trusted = gate.get("sources", {}).get(model_key) == stamp[model_key] and gate.get("runtime") == host
        required = {(t, args.pulses) for t in TASKS} | {(A4, 3 - args.pulses)}
        cached = gate["records"] if trusted else []
        if not required <= {(r["task"], r["pulses"]) for r in cached}:
            gate = dict(sources=stamp, runtime=host, records=verify_equivalence(args.pulses, cached))
            write(gate_path, gate)
        if args.action == "verify":
            return
        if args.action == "pilot":
            for pulses in (1, 2):
                run_seed(A4, 0, host, stamp, pulses=pulses, pilot_steps=400)
            return
        parity = run_seed(PARITY, 0, host, stamp, pulses=args.pulses)
        if any(value != 1. for value in parity["test"].values()):
            print(f"奇偶校验门禁未通过，后续结果仍用于定量诊断：{parity['test']}", flush=True)
        from .plot_report import publish
        publish()
        for task in args.tasks or TASKS:
            if task == PARITY:
                continue
            for seed in SEEDS:
                run_seed(task, seed, host, stamp, pulses=args.pulses)
                publish()
            if task == VISION:
                vision_data.cache_clear()


if __name__ == "__main__":
    main()
