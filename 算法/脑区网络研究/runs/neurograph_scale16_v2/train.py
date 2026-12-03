"""本地 N1X 的三臂联合训练、断点续跑与正式评估。"""

import argparse
import fcntl
from hashlib import sha256
import json
from math import cos, log, pi
from pathlib import Path
import platform
from statistics import mean, median
import subprocess
from time import perf_counter

import torch
from torch.nn import functional as F
import triton

from .data import CACHE, CASES, PRIMARY_CASES, ROOT, TRAIN_BATCHES, Data, generator
from .model import ARMS, TASKS, CorticalAreaGraph, routing_loss

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
STREAM_STAY = .15
STREAM_REPEAT = 16
STREAM_STABLE = 4


def save_json(path, payload):
    raw = (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    if len(raw) >= 2_000_000:
        raise ValueError(f"证据超过大小限制：{path}")
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)


def gpu():
    keys = "name,driver_version,temperature.gpu,utilization.gpu,memory.used,clocks.sm,power.draw"
    output = subprocess.check_output(("nvidia-smi", "-i", "0", f"--query-gpu={keys}",
                                      "--format=csv,noheader,nounits"), text=True).strip()
    return dict(zip(keys.split(","), [s.strip() for s in output.split(",")], strict=True))


def environment(data):
    sources = (HERE / "data.py", HERE / "model.py", HERE / "train.py",
               HERE.parent / "neurograph_fastcore" / "fused_core.py",
               HERE.parent / "neurograph_v8" / "model.py")
    return dict(commit=subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=ROOT, text=True).strip(),
                sources={p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sources},
                platform=platform.platform(), torch=torch.__version__, triton=triton.__version__,
                device=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                data=data.provenance)


def loss_for(model, task, x, y, queries, p=None, selected=None):
    features = model.backbone(x, selected)
    if selected is not None:
        chosen = p.gather(1, selected[:, None])
        features = features * (1.0 + (chosen - chosen.detach()))[..., None]
    prediction = model.predict(task, features, queries).float()
    if task == "ETT":
        return F.mse_loss(prediction, y)
    return F.cross_entropy(prediction.reshape(-1, prediction.size(-1)), y.flatten())


class JointUpdate:
    def __init__(self, model, optimizer):
        self.model, self.optimizer = model, optimizer
        self.static = self.graph = self.result = None

    def step(self, batches, noise=None):
        model = self.model
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            x = [model.encode(task, batch[0]) for task, batch in zip(TASKS, batches)]
            if model.sentinel is None:
                probabilities, selected = (None,) * 4, (None,) * 4
                route_loss = x[0].new_zeros(())
            else:
                routes = [model.choose(signal[:, 0], perturb) for signal, perturb in zip(x, noise)]
                probabilities, selected = zip(*routes)
                route_loss = routing_loss(probabilities, selected)
            losses = torch.stack([
                loss_for(model, task, features, y, q, p, s)
                for task, features, (_, y, q), p, s in zip(TASKS, x, batches, probabilities, selected)
            ])
            l1 = .001 * torch.stack([area.apical_scale.abs() for area in model.areas]).sum()
            total = losses.sum() + losses[-1] + l1 + route_loss
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        self.optimizer.step()
        return torch.cat((losses.detach(), route_loss.detach()[None], norm.detach()[None]))

    def run(self, batches, noise, invocation):
        if invocation < 3:
            return self.step(batches, noise)
        if self.graph is None:
            self.static = tuple(tuple(x.clone() if x is not None else None for x in batch)
                                for batch in batches)
            self.noise = None if noise is None else tuple(value.clone() for value in noise)
            self.graph = torch.cuda.CUDAGraph()
            self.optimizer.zero_grad(set_to_none=True)
            with torch.cuda.graph(self.graph):
                self.result = self.step(self.static, self.noise)
        else:
            for target, source in zip(self.static, batches):
                for dst, src in zip(target, source):
                    if dst is not None:
                        dst.copy_(src)
            if noise is not None:
                for dst, src in zip(self.noise, noise):
                    dst.copy_(src)
        self.graph.replay()
        return self.result


def route_stats(counts):
    matrix = [[n / sum(row) for n in row] for row in counts]
    p_area = [mean(column) for column in zip(*matrix)]
    h_area = -sum(p * log(p) for p in p_area if p > 0)
    conditional = -mean([sum(p * log(p) for p in row if p > 0) for row in matrix])
    info = max(0., h_area - conditional)
    h_task = log(4.)
    return dict(counts=counts, frequencies=matrix, nmi=2 * info / (h_area + h_task),
                conditional_area_given_task_nats=conditional,
                conditional_task_given_area_nats=h_task - info, marginal_area_entropy_nats=h_area)


@torch.no_grad()
def routing_probe(model, data):
    matched = []
    with torch.autocast("cuda", torch.bfloat16):
        for task, x in zip(TASKS, data.routing_probe()):
            p, a = model.choose(model.encode(task, x)[:, 0])
            matched.append(dict(counts=a.bincount(minlength=4).tolist(), entropy=float(
                -(p * p.clamp_min(1e-12).log()).sum(-1).mean())))
    result = route_stats([row["counts"] for row in matched])
    result["mean_soft_entropy_nats"] = mean(row["entropy"] for row in matched)
    return result


@torch.no_grad()
def evaluate(model, data):
    metrics, routing = {}, []
    for task, case, length in CASES:
        total = torch.zeros((), dtype=torch.float64, device="cuda")
        area_counts = torch.zeros(4, dtype=torch.long, device="cuda")
        n_sequences, n_predictions = 0, 0
        for x, y, q in data.evaluation(task, case, length):
            with torch.autocast("cuda", torch.bfloat16):
                features = model.encode(task, x)
                selected = model.choose(features[:, 0])[1] if model.sentinel is not None else None
                result = model.predict(task, model.backbone(features, selected), q).float()
            if selected is not None:
                area_counts += selected.bincount(minlength=4)
            if task == "ETT":
                total += (result - y).square().sum(dtype=torch.float64)
            elif task == "A4":
                y = y[:, -1]
                total += (result[:, -1].argmax(-1) == y).sum()
            else:
                total += (result.argmax(-1) == y).sum()
            n_predictions += y.numel()
            n_sequences += len(x)
        metrics[case] = dict(value=float(total) / n_predictions, sequences=n_sequences,
                             scored_values=n_predictions)
        if model.sentinel is not None and case in PRIMARY_CASES:
            routing.append(area_counts.tolist())
        print(f"  {case} = {metrics[case]['value']:.6f}", flush=True)
    return metrics, route_stats(routing) if routing else None


@torch.no_grad()
def streaming(model, data, routing):
    order = ("A4", "CIFAR", "ETT", "MQAR")
    candidates = {task: next(data.evaluation(task, case, length))[0]
                  for task, case, length in CASES if case in PRIMARY_CASES}
    lengths = [candidates[task].size(1) for task in order]
    targets = [max(range(4), key=routing["frequencies"][TASKS.index(task)].__getitem__) for task in order]
    runs = []
    with torch.autocast("cuda", torch.bfloat16):
        for row in range(STREAM_REPEAT):
            x = torch.cat([model.encode(task, candidates[task][row:row + 1])[0] for task in order])
            trace = model.stream(x, STREAM_STAY)
            delay, purity, switches = [], [], []
            start = 0
            for size, target in zip(lengths, targets):
                segment = trace[start:start + size]
                delay.append(next((i for i in range(size - STREAM_STABLE + 1)
                                   if segment[i:i + STREAM_STABLE] == [target] * STREAM_STABLE), None))
                purity.append(segment.count(target) / size)
                switches.append(sum(a != b for a, b in zip(segment, segment[1:])))
                start += size
            runs.append(dict(trace=trace, first_stable_delay=delay, target_purity=purity, switches=switches))
    transitions = []
    for j in range(1, 4):
        distinct = targets[j] != targets[j - 1]
        # 区分「路由器在边界前已在目标区」和观察到切区后的延迟。
        boundary = sum(lengths[:j])
        prelocked = [r for r in runs if r["trace"][boundary - 1] == targets[j]] if distinct else []
        eligible = [r for r in runs if distinct and r["trace"][boundary - 1] != targets[j]]
        stable = [r["first_stable_delay"][j] for r in eligible if r["first_stable_delay"][j] is not None]
        transitions.append(dict(distinct_targets=distinct, prelocked=len(prelocked), attempted=len(eligible),
                                detected=len(stable), unresolved=len(eligible) - len(stable),
                                mean_delay_frames=mean(stable) if stable else None))
    return dict(order=order, lengths=lengths, targets=targets, stay_bonus=STREAM_STAY,
                ema=.85, stable_frames=STREAM_STABLE, trials=runs, transitions=transitions,
                segment_purity=[mean(r["target_purity"][i] for r in runs) for i in range(4)])


def run_cell(arm, seed, args, data, env):
    folder = CACHE / ("诊断" if args.diagnostic else "正式") / str(ARMS.index(arm)) / f"s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    result_path, state_path = folder / "result.json", folder / "resume.ckpt"
    torch.manual_seed(seed)
    model = CorticalAreaGraph(arm).cuda()
    steps = args.diagnostic or args.steps
    protocol = json.loads(json.dumps(dict(arm=arm, seed=seed, steps=steps, batch=TRAIN_BATCHES, lr=args.lr,
                                          weight_decay=.01, precision="BF16 + FP32 state", **env)))
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["protocol"] != protocol:
            raise ValueError(f"结果协议变化：{result_path}")
        state_path.unlink(missing_ok=True)
        return result
    lr = torch.tensor(args.lr, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01, fused=True, capturable=True)
    update = JointUpdate(model, optimizer)
    start, seconds, history, timing = 0, 0., [], []
    if state_path.exists():
        saved = torch.load(state_path, map_location="cuda", weights_only=False)
        if saved["protocol"] != protocol:
            raise ValueError(f"续跑协议变化：{state_path}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        optimizer.param_groups[0]["lr"] = lr
        start, seconds, history, timing = (saved[key] for key in ("step", "seconds", "history", "timing"))
        del saved
    print(f"{arm} 种子 {seed}，从 {start}/{steps} 继续", flush=True)
    warm = max(1, (steps + 19) // 20)
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    before = gpu()
    previous = started
    if not history and model.sentinel is not None:
        history.append(dict(step=0, routing=routing_probe(model, data)))
    for step in range(start, steps):
        batches = data.training(seed, step)
        scale = ((step + 1) / warm if step < warm else
                 .5 * (1 + cos(pi * (step + 1 - warm) / max(1, steps - warm))))
        lr.fill_(args.lr * scale)
        noise = None
        if model.sentinel is not None:
            rng = generator(2_000_000_000 + seed * 20_000_000 + step)
            sigma = .25 * max(0., 1 - 4 * step / steps)
            noise = [torch.randn((len(x), 4), device="cuda", generator=rng) * sigma
                     if sigma > 0 else torch.zeros((len(x), 4), device="cuda") for x, _, _ in batches]
        losses = update.run(batches, noise, step - start)
        if args.diagnostic or (step + 1) % 100 == 0 or step + 1 == steps:
            values = losses.tolist()
            if not all(float("-inf") < value < float("inf") for value in values):
                raise FloatingPointError(f"{arm} 种子 {seed} 第 {step+1} 步出现非有限损失或梯度")
            now = perf_counter()
            timing.append(dict(step=step+1, interval_seconds=now - previous))
            previous = now
            if not args.diagnostic or step == 0 or step + 1 == steps:
                row = dict(step=step+1, losses=dict(zip(TASKS, values[:4], strict=True)),
                           route_loss=values[4], gradient_norm=values[5])
                if model.sentinel is not None:
                    row["routing"] = routing_probe(model, data)
                history.append(row)
            print(f"  {step+1:4d}/{steps} {now - started:.1f} 秒，四损失 {values[:4]}", flush=True)
            if not args.diagnostic:
                temporary = state_path.with_suffix(".tmp")
                torch.save(dict(protocol=protocol, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                step=step+1, history=history, timing=timing,
                                seconds=seconds + perf_counter() - started), temporary)
                temporary.replace(state_path)
    elapsed = seconds + perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    updates = int(optimizer.state[model.heads["A4"].weight]["step"])
    if updates != steps:
        raise RuntimeError(f"统一更新次数为 {updates}，预算为 {steps}")
    del update, optimizer
    torch.cuda.empty_cache()
    model.eval()
    data_out = dict(protocol=protocol, history=history, timing=timing, train_seconds=elapsed,
                    parameters=sum(p.numel() for p in model.parameters()),
                    column_parameters=len(model.areas) * 160_928,
                    active_column_parameters=643_712 if arm == ARMS[2] else 160_928,
                    optimizer_updates=updates, peak_allocated_mib=peak, gpu_before=before, gpu_after=gpu(),
                    apical_scale_abs=[float(area.apical_scale.detach().abs()) for area in model.areas])
    if args.diagnostic:
        data_out["warmed_seconds_per_step_median"] = median(t["interval_seconds"] for t in timing[-5:])
    else:
        metrics, routing = evaluate(model, data)
        data_out.update(metrics=metrics, routing=routing)
        if routing is not None:
            data_out["streaming"] = streaming(model, data, routing)
    save_json(result_path, data_out)
    state_path.unlink(missing_ok=True)
    print(f"{arm} 种子 {seed} 结果已写入 {result_path}", flush=True)
    return data_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000, choices=range(3000, 4001), metavar="3000–4000")
    parser.add_argument("--lr", type=float, default=.002, choices=(.002, .0015))
    parser.add_argument("--arm", type=int, choices=(0, 1, 2), action="append")
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--diagnostic", type=int, metavar="步数")
    args = parser.parse_args()
    if args.diagnostic is not None and args.diagnostic < 10:
        parser.error("短诊断至少 10 步")
    if platform.machine() != "aarch64" or not torch.cuda.is_available() or "N1X" not in torch.cuda.get_device_name():
        raise RuntimeError("本实验只允许在本地 ARM64 WSL 的 RTX Spark N1X 上执行")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "training.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = Data()
        env = environment(data)
        arms = args.arm if args.arm is not None else ([0, 1] if args.diagnostic else range(3))
        seeds = args.seed if args.seed is not None else ([0] if args.diagnostic else SEEDS)
        for seed in seeds:
            for arm in arms:
                run_cell(ARMS[arm], seed, args, data, env)


if __name__ == "__main__":
    main()
