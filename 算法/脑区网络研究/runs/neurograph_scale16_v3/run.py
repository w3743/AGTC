"""远端全预算训练、固定测试及连续流验证。"""
import argparse
import gc
from itertools import chain, permutations
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import BATCHES, LENGTHS, Data, digest, generator, write_json
from model import (ARMS, MODES, WIDTH, COLUMN_PARAMETERS, REFERENCE,
                   CorticalAreaGraph, GroupedProjection, rms)

STEPS = 3000
SEEDS = (0, 1, 2)
AUDIT_LENGTHS = (128, 256, 0, 0)
SPECS = (("A4-L32", 0, 32), ("A4-L128", 0, 128),
         ("MQAR-L128", 1, 128), ("MQAR-L256", 1, 256), ("CIFAR", 2, 0),
         ("ETT-clean", 3, 0), ("ETT-stress", 3, 1))
HERE = Path(__file__).resolve().parent


def gpu_status():
    fields = "name,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used"
    row = subprocess.check_output(["nvidia-smi", f"--query-gpu={fields}",
                                   "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0]
    return dict(zip(fields.split(","), (v.strip() for v in row.split(",")), strict=True))


class Replay:
    def __init__(self, fn, sample, pool=None):
        self.inputs = tuple(x.clone() for x in sample)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.output = fn(*self.inputs)

    def __call__(self, *args):
        for dst, src in zip(self.inputs, args, strict=True):
            dst.copy_(src)
        self.graph.replay()
        return self.output


def counts(ids, valid=None):
    mask = ids[:, None].eq(torch.arange(4, device=ids.device))
    return (mask if valid is None else mask & valid[:, None]).sum(0)


def entropy(prob):
    support = prob[prob > 0]
    return -(support * np.log2(support)).sum()


def differentiation(raw):
    raw = np.asarray(raw, dtype=np.int64)
    assignment = raw / raw.sum(1, keepdims=True)
    joint = assignment / 4
    a = joint.sum(0, keepdims=True)
    m = joint.sum(1, keepdims=True)
    uniform = a * m
    support = joint > 0
    mutual = (joint[support] * np.log2(joint[support] / uniform[support])).sum()
    h_a, h_m = entropy(a), entropy(m)
    reverse = np.divide(joint, a, out=np.zeros_like(joint), where=a > 0)
    winners = max(permutations(range(4)), key=lambda perm: sum(assignment[i, j] for i, j in enumerate(perm)))
    # 一对一独占要求双向纯度均至少百分之九十五。
    exclusive = sum(assignment[i, j] >= .95 and reverse[i, j] >= .95 for i, j in enumerate(winners))
    return dict(raw_counts=raw.tolist(), area_given_modality=assignment.tolist(),
                modality_given_area=reverse.tolist(), nmi=float(2 * mutual / (h_a + h_m)),
                h_area_given_modality_bits=float(max(0., h_a - mutual)),
                h_modality_given_area_bits=float(max(0., h_m - mutual)), matching=list(winners),
                exclusive=int(exclusive), dormant=int((a == 0).sum()))


@torch.no_grad()
def audit(model, dataset):
    rows = []
    for mode, variant in enumerate(AUDIT_LENGTHS):
        x, _ = next(dataset.test(mode, variant, 256, audit=True))
        encoded, _ = model.encode(x, mode)
        ids, _, _ = model.route(encoded, 0.)
        rows.append(counts(ids).tolist())
    return differentiation(rows)


def forecast_stream(model, x):
    # 与序列预测使用的整窗 RevIN 分开。滚动原始时序窗口只含已到达采样。
    z = torch.stack([((x[:, i] - w.mean(1)) / (w.var(1, unbiased=False) + 1e-5).sqrt())
                     for i in range(x.size(1)) for w in (x[:, max(0, i - 95):i + 1],)], 1)
    return model.encoder[3](z).float()


@torch.no_grad()
def stream(model, dataset, matching):
    size = 64
    segments = []
    for mode in (0, 2, 3, 1):
        variant = (128, 256, 0, 0)[mode]
        x, _ = next(dataset.test(mode, variant, size))
        encoded = forecast_stream(model, x) if mode == 3 else model.encode(x, mode)[0]
        segments.append((mode, encoded))
    encoded = torch.cat([x for _, x in segments], 1)
    decisions = model.streaming_routes(encoded)
    edge = 0
    rows = []
    for mode, part in segments:
        length = part.size(1)
        expect = matching[mode]
        observed = decisions[:, edge:edge + length]
        correct = observed.eq(expect)
        # 八个连续正确路由确认锁区。真值只用于离线评分。
        good = correct.unfold(1, 8, 1).all(-1)
        latencies = [next((i for i, ok in enumerate(row) if ok), None) for row in good.tolist()]
        settled = [(i, tick) for i, tick in enumerate(latencies) if tick is not None]
        hits = sum(int(correct[index, tick:].sum()) for index, tick in settled)
        samples = sum(length - tick for _, tick in settled)
        switched = [tick for index, tick in settled
                    if edge and int(decisions[index, edge - 1]) != expect]
        rows.append(dict(modality=MODES[mode], begin=edge, length=length, target=expect,
                         arrivals=len(settled), actual_switches=len(switched), samples=size,
                         already_active=int(decisions[:, edge - 1].eq(expect).sum()) if edge else None,
                         latencies=latencies, switch_latencies=switched, lock_hits=hits, lock_ticks=samples,
                         correct_ticks=int(correct.sum()), total_ticks=size * length))
        edge += length
    # 反事实前缀验证。删除后缀及改变后缀均不得影响共同前缀。
    for cut in (1, 7, 8, 128, 192, 288):
        prefix = model.streaming_routes(encoded[:4, :cut])
        altered = torch.cat((encoded[:4, :cut], encoded[4:8, cut:]), 1)
        if not torch.equal(prefix, decisions[:4, :cut]) or not torch.equal(
                model.streaming_routes(altered)[:, :cut], prefix):
            raise RuntimeError("连续路由前缀因果检验失败")
    return dict(segments=rows, timeline=decisions[0].tolist(), causal_prefix_checks=6,
                settling_window=8)


@torch.no_grad()
def evaluate(model, data, mode, variant):
    batch = (128, 64, 128, 128)[mode]
    batches = iter(data.test(mode, variant, batch))
    first = next(batches)
    totals = torch.zeros(6, device=data.device, dtype=torch.float64)
    n_valid = torch.empty((), device=data.device, dtype=torch.long)

    def measure(x, y, n):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores, ids, _ = model(x, mode)
        valid = torch.arange(batch, device=x.device) < n
        if mode == 3:
            value = ((scores - y).square() * valid[:, None, None]).sum(dtype=torch.float64)
            all_pos = value
        elif mode == 0:
            correct = scores.argmax(-1) == y
            value = (correct[:, -1] & valid).sum()
            all_pos = (correct & valid[:, None]).sum()
        elif mode == 1:
            value = ((scores.argmax(-1) == y) & valid[:, None]).sum()
            all_pos = value
        else:
            value = ((scores.argmax(-1) == y) & valid).sum()
            all_pos = value
        wake = counts(ids, valid) if ids is not None else torch.zeros(4, device=x.device)
        return torch.cat((value.reshape(1), all_pos.reshape(1), wake)).double()

    n_valid.fill_(batch)
    measure(*first, n_valid)
    torch.cuda.synchronize()
    graph = Replay(measure, (*first, n_valid))
    examples = 0
    for x, y in chain((first,), batches):
        n = len(x)
        if n < batch:
            x, y = (torch.cat((v, v[:1].expand(batch - n, *v.shape[1:]))) for v in (x, y))
        n_valid.fill_(n)
        totals.add_(graph(x, y, n_valid))
        examples += n
    value, positions, *wake = totals.tolist()
    targets = examples * (96 * 7 if mode == 3 else 16 if mode == 1 else 1)
    if not math.isfinite(value):
        raise FloatingPointError("测试分数非有限")
    row = dict(value=value / targets, aggregate=value, targets=targets, examples=examples)
    if mode == 0:
        row.update(all_positions_accuracy=positions / (examples * variant),
                   all_positions_correct=int(positions))
    return row, [int(v) for v in wake]


def train_trial(args, data, arm, seed):
    folder = args.output / f"arm{arm}-seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    result, checkpoint = folder / "result.json", folder / "resume.pt"
    protocol = dict(steps=args.steps, seed=seed, arm=arm, batches=BATCHES, lengths=LENGTHS,
                    datasets=data.hashes, sources={p.name: digest(p) for p in
                    (HERE / "model.py", HERE / "data.py", HERE / "run.py")},
                    canonical_column_sha256=digest(REFERENCE / "runs/neurograph_v8/model.py"),
                    torch=str(torch.__version__), cuda=torch.version.cuda)
    if result.exists():
        import json
        finished = json.loads(result.read_text(encoding="utf-8"))
        if finished["protocol"] != {**protocol, "batches": list(BATCHES), "lengths": list(LENGTHS)}:
            raise RuntimeError(f"结果协议不一致：{folder}")
        checkpoint.unlink(missing_ok=True)
        return

    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = CorticalAreaGraph(arm).cuda()
    lr = torch.tensor(.0015, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=True, capturable=True, weight_decay=.01)
    history, evolution, start, elapsed, previous_peak = [], [], 0, 0., (0, 0)
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cuda", weights_only=True)
        if state["protocol"] != protocol:
            raise RuntimeError(f"续跑协议不一致：{folder}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        lr = opt.param_groups[0]["lr"]
        history, evolution, start, elapsed, previous_peak = (state[k] for k in
            ("history", "evolution", "step", "elapsed", "peaks"))
        del state

    print(f"开始 {ARMS[arm]} 种子 {seed}，从第 {start} 步继续", flush=True)
    if model.sparse and not evolution:
        evolution.append(dict(step=0, **audit(model, data)))
    begun = time.monotonic()

    graphs = {}
    pool = torch.cuda.graph_pool_handle()
    params = tuple(model.parameters())
    for param in params:
        param.grad = torch.zeros_like(param)
    acc = torch.zeros(8, device="cuda")
    total_load = torch.zeros(4, device="cuda")
    steps_running = 0
    last_status = begun

    def accumulate(x, y, noise, mode):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output, ids, entropy_term = model(x, mode, noise)
        task = (F.mse_loss(output, y) if mode == 3 else
                F.cross_entropy(output.reshape(-1, output.size(-1)), y.reshape(-1)))
        loss = 2. * task if mode == 3 else task
        if model.sparse:
            loss = loss + (.01 / 4) * entropy_term
        loss.backward()
        load = counts(ids) / len(x) if model.sparse else total_load
        return task.detach(), load

    def clear_training():
        opt.zero_grad(set_to_none=False)

    for step in range(start, args.steps):
        progress = step / max(1, args.steps - 1)
        warm = max(1, math.ceil(args.steps * .05))
        factor = ((step + 1) / warm if step < warm else
                  .5 + .5 * math.cos(math.pi * (step - warm) / max(1, args.steps - 1 - warm)))
        lr.fill_(.0015 * factor)
        noise_sd = .10 * max(0., 1 - progress / .20)
        gamma = .01 - .008 * max(0., (progress - .50) / .50)
        clear_training()
        total_load.zero_()
        for mode in range(4):
            x, y = data.train(mode, seed, step)
            if model.sparse and noise_sd > 0:
                rng = generator(data.device, 61_100_017 + seed * 31_337 + step * 7 + mode)
                noise = torch.randn((len(x), 4), device=data.device, generator=rng) * noise_sd
            else:
                noise = x.new_zeros((len(x), 4), dtype=torch.float32)
            if step == start:
                task, load = accumulate(x, y, noise, mode)
            else:
                if mode not in graphs:
                    graphs[mode] = Replay(lambda u, v, w, m=mode: accumulate(u, v, w, m),
                                          (x, y, noise), pool)
                task, load = graphs[mode](x, y, noise)
            acc[mode].add_(task)
            if model.sparse:
                total_load.add_(load, alpha=.25)
        (.001 * model.apical_scale.abs().sum()).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        if model.sparse:
            model.update_bias(total_load, gamma)
            acc[4:].add_(total_load)
        steps_running += 1
        current = step + 1
        if current % 50 == 0 or current == args.steps:
            values = (acc / steps_running).tolist()
            if not all(math.isfinite(v) for v in (*values, float(grad_norm))):
                raise FloatingPointError(f"第 {current} 步损失或梯度非有限")
            now = time.monotonic()
            history.append(dict(step=current, task_loss=values[:4], area_load=values[4:] if model.sparse else None,
                                seconds_per_step=(now - last_status) / steps_running,
                                training_seconds=elapsed + now - begun))
            last_status = now
            steps_running = 0
            acc.zero_()
            write_json(args.output / "progress.json", dict(arm=arm, seed=seed, **history[-1]))
            print(f"步骤 {current}/{args.steps}，每步 {history[-1]['seconds_per_step']:.3f} 秒", flush=True)
        if model.sparse and (current % 250 == 0 or current == args.steps):
            evolution.append(dict(step=current, **audit(model, data)))
        if current % 100 == 0 or current == args.steps:
            torch.cuda.synchronize()
            peaks = (max(previous_peak[0], torch.cuda.max_memory_allocated()),
                     max(previous_peak[1], torch.cuda.max_memory_reserved()))
            temp = checkpoint.with_suffix(".tmp")
            torch.save(dict(protocol=protocol, model=model.state_dict(), optimizer=opt.state_dict(),
                            history=history, evolution=evolution, step=current, peaks=peaks,
                            elapsed=elapsed + time.monotonic() - begun), temp)
            temp.replace(checkpoint)

    torch.cuda.synchronize()
    training_seconds = elapsed + time.monotonic() - begun
    training_peaks = (max(previous_peak[0], torch.cuda.max_memory_allocated()),
                      max(previous_peak[1], torch.cuda.max_memory_reserved()))
    graphs.clear()
    clear_training()
    del pool, opt
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    metrics, wakes = {}, {}
    evaluation_start = time.monotonic()
    if not args.smoke:
        for name, mode, variant in SPECS:
            metrics[name], wakes[name] = evaluate(model, data, mode, variant)
            print(f"  测试 {name}：{metrics[name]['value']:.6f}", flush=True)
    final_audit = (differentiation([wakes[k] for k in ("A4-L128", "MQAR-L256", "CIFAR", "ETT-clean")])
                   if model.sparse and wakes else None)
    live = stream(model, data, final_audit["matching"] if final_audit else evolution[-1]["matching"]
                  ) if model.sparse else None
    evaluation_seconds = time.monotonic() - evaluation_start
    row = dict(arm=arm, seed=seed, protocol=protocol, metrics=metrics, routing=final_audit,
               routing_evolution=evolution, boundary_free_stream=live,
               feedback=model.apical_scale.detach().tolist(),
               bounded_feedback=model.apical_scale.detach().tanh().tolist(),
               area_bias=model.area_bias.tolist() if model.sparse else None,
               training_seconds=training_seconds, evaluation_seconds=evaluation_seconds,
               training_allocated_peak_bytes=training_peaks[0], training_reserved_peak_bytes=training_peaks[1],
               evaluation_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
               evaluation_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
               gpu=gpu_status(), history=history,
               backbone_total_parameters=model.areas * 4 * COLUMN_PARAMETERS,
               backbone_active_parameters=(1 if model.sparse else model.areas) * 4 * COLUMN_PARAMETERS,
               total_model_parameters=sum(p.numel() for p in params))
    write_json(result, row)
    checkpoint.unlink()
    print(f"完成 {ARMS[arm]} 种子 {seed}，训练 {training_seconds:.1f} 秒", flush=True)


def verify_kernels():
    torch.manual_seed(614)
    x = torch.randn(38, 48, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 144, 48, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ends = torch.tensor((0, 5, 5, 32, 38), device="cuda", dtype=torch.int32)
    y = GroupedProjection.apply(x, w, ends)
    ref = torch.cat([F.linear(x[a:b], w[i]) for i, (a, b) in enumerate(((0, 5), (5, 5), (5, 32), (32, 38)))])
    g = torch.randn_like(y)
    actual = torch.autograd.grad(y, (x, w), g)
    expected = torch.autograd.grad(ref, (x, w), g)
    errors = [float((a.detach().float() - b.detach().float()).abs().max()) for a, b in zip((y, *actual), (ref, *expected), strict=True)]
    for a, b in zip((y, *actual), (ref, *expected), strict=True):
        torch.testing.assert_close(a, b, atol=.04, rtol=.008)

    with torch.no_grad():
        model = CorticalAreaGraph(1).eval()
        encoded = torch.randn(4, 11, WIDTH)
        ids = torch.tensor((3, 0, 3, 2))
        actual = model.run_core(encoded, ids)
        expected = []
        for x_i, area in zip(encoded, ids.tolist(), strict=True):
            modules = [model.canonical(area, i) for i in range(4)]
            state = [col.initial(1, "cpu") for col in modules]
            last = torch.zeros(1, 1, WIDTH)
            out = []
            for tick in x_i[None].split(1, dim=1):
                for i, col in enumerate(modules):
                    if i == 1:
                        tick = tick + model.apical_scale[area].tanh() * rms(last)
                    tick, state[i] = col(tick, state[i], None)
                last = tick
                out.append(rms(tick) * model.output_norm)
            expected.append(torch.cat(out, 1)[0])
        expected = torch.stack(expected)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        fp32_error = float((actual - expected).abs().max())
    return dict(grouped_bf16_max_abs_error=errors, canonical_fp32_max_abs_error=fp32_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("measurements"))
    parser.add_argument("--arms", type=int, nargs="+", choices=range(3), default=(1, 0, 2))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.steps = 3 if args.smoke else STEPS
    if not torch.cuda.is_available() or "RTX 5070 Ti" not in torch.cuda.get_device_name():
        raise RuntimeError("训练仅允许运行在授权的 RTX 5070 Ti")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    args.output.mkdir(parents=True, exist_ok=True)
    check = verify_kernels()
    write_json(args.output / "verification.json", dict(**check, gpu=gpu_status()))
    data = Data(args.data, "cuda")
    print(f"环境 {torch.cuda.get_device_name()}，PyTorch {torch.__version__}", flush=True)
    for seed in args.seeds:
        for arm in args.arms:
            train_trial(args, data, arm, seed)
    write_json(args.output / "completed.json", dict(arms=args.arms, seeds=args.seeds, steps=args.steps))


if __name__ == "__main__":
    main()

