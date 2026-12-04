"""远端全预算训练、固定测试及连续流验证。"""
import argparse
import gc
from itertools import chain, permutations
import json
import math
import os
import sys
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import ARMS, COLUMNS, HEADS, MODES, WIDTH, CorticalAreaGraph, GroupedProjection, sinkhorn

HERE = Path(__file__).resolve().parent
V4 = Path(os.environ.get("NEUROFIELD_SCALE16_V4", HERE.parent / "neurograph_scale16_v4")).resolve()
sys.path.insert(0, str(V4.parent))
from neurograph_scale16_v4.data import BATCHES, LENGTHS, Data, digest, generator, write_json

STEPS = 3000
PROBE_INTERVAL, PROBE_PER_STREAM, SCOUT_UPDATES = 16, 16, 3
TASK_LR, SCOUT_LR = .002, .002
SEEDS = (0, 1, 2)
AUDIT_LENGTHS = (128, 256, 0, 0)
SPECS = (("A4-L32", 0, 32), ("A4-L128", 0, 128),
         ("MQAR-L128", 1, 128), ("MQAR-L256", 1, 256), ("CIFAR", 2, 0),
         ("ETT-clean", 3, 0), ("ETT-stress", 3, 1))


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
    strict = sum(raw[i, j] == raw[i].sum() == raw[:, j].sum() for i, j in enumerate(winners))
    return dict(raw_counts=raw.tolist(), area_given_modality=assignment.tolist(),
                modality_given_area=reverse.tolist(), nmi=float(2 * mutual / (h_a + h_m)),
                h_area_given_modality_bits=float(max(0., h_a - mutual)),
                h_modality_given_area_bits=float(max(0., h_m - mutual)), matching=list(winners),
                exclusive=int(exclusive), strict_exclusive=int(strict), dormant=int((a == 0).sum()))


@torch.no_grad()
def audit(model, dataset):
    rows = []
    for mode, variant in enumerate(AUDIT_LENGTHS):
        x, _ = next(dataset.test(mode, variant, 256, audit=True))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            encoded = model.route_input(x, mode)
        ids = model.route(encoded)
        rows.append(counts(ids).tolist())
    return differentiation(rows)


@torch.no_grad()
def stream(model, dataset, matching):
    size = 64
    segments = []
    for mode in (0, 2, 3, 1):
        variant = (128, 256, 0, 0)[mode]
        x, _ = next(dataset.test(mode, variant, size))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            encoded = model.route_input(x, mode)
            if mode == 3:
                for cut in (1, 7, 8, 33, 64, 95):
                    changed = torch.cat((x[:4, :cut], x[4:8, cut:]), 1)
                    torch.testing.assert_close(model.route_input(x[:4, :cut], mode),
                                               encoded[:4, :cut], rtol=0., atol=0.)
                    torch.testing.assert_close(model.route_input(changed, mode)[:, :cut],
                                               encoded[:4, :cut], rtol=0., atol=0.)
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
        preceding = decisions[:, edge - 1].eq(expect).tolist() if edge else [False] * size
        eligible = [(index, tick) for index, tick in settled if not preceding[index]]
        hits = sum(int(correct[index, tick:].sum()) for index, tick in eligible)
        samples = sum(length - tick for _, tick in eligible)
        switched = [tick for _, tick in eligible] if edge else []
        rows.append(dict(modality=MODES[mode], begin=edge, length=length, target=expect,
                         arrivals=len(settled), actual_switches=len(switched), samples=size,
                         already_active=sum(preceding) if edge else None,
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
                ett_frontend_prefix_checks=6,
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
            scores, ids = model(x, mode)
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


@torch.no_grad()
def probe_batch(model, x, y, mode):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction, features = model.probe_predictions(x, mode)
    if mode == 3:
        errors = (prediction - y).square().mean((2, 3))
    else:
        labels = y.unsqueeze(0).expand(model.areas, *y.shape)
        loss = F.cross_entropy(prediction.flatten(0, -2), labels.flatten(),
                               reduction="none").reshape_as(labels)
        errors = loss if mode == 2 else loss.sum(-1) / labels.ne(-100).sum(-1)
    return errors.T.contiguous(), features


def update_scout(model, optimizer, error, feature, jitter):
    q, residual = sinkhorn(error, jitter)
    target = q.sum(1, keepdim=True)
    log_q = q.clamp_min(1e-12).log()
    for _ in range(SCOUT_UPDATES):
        optimizer.zero_grad(set_to_none=True)
        log_p = model.scout(feature).log_softmax(-1)
        kl = (q * (log_q - log_p)).sum(-1).mean()
        entropy = -(log_p.exp() * log_p).sum(-1).mean()
        (kl + .01 * entropy).backward()
        optimizer.step()
    return torch.stack((residual, (target - 1.).abs().max(),
                        (q.sum(0) - len(q) / model.areas).abs().max(),
                        kl.detach(), entropy.detach(),
                        q.argmax(-1).eq(error.argmin(-1)).float().mean(),
                        model.scout(feature).detach().argmax(-1).eq(q.argmax(-1)).float().mean()))


@torch.no_grad()
def alpha_audit(model, data):
    """在同一固定样本上强制运行四区，保留每柱每头的衰减均值与对数均值。"""
    rows = []
    for mode, variant in enumerate(AUDIT_LENGTHS):
        alpha_sum = torch.zeros((4, COLUMNS, HEADS), device=data.device, dtype=torch.float64)
        log_sum = torch.zeros_like(alpha_sum)
        observations = 0
        for x, _ in data.test(mode, variant, 64, audit=True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _ = model.encode(x, mode)
                forced = torch.arange(4, device=x.device).repeat_interleave(len(x))
                _, alpha = model.run_core(z.repeat(4, 1, 1), forced, trace=True)
            alpha = alpha.reshape(4, len(x), z.size(1), COLUMNS, HEADS)
            alpha_sum += alpha.sum((1, 2), dtype=torch.float64)
            log_sum += alpha.clamp_min(torch.finfo(alpha.dtype).tiny).log().sum((1, 2), dtype=torch.float64)
            observations += len(x) * z.size(1)
        rows.append(dict(modality=MODES[mode], samples=256, ticks_per_sample=z.size(1),
                         observations_per_column_head=observations,
                         alpha=float_list(alpha_sum / observations),
                         log_alpha=float_list(log_sum / observations)))
    return rows


def float_list(tensor):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError("时间尺度审计出现非有限数据")
    return tensor.tolist()


def train_trial(args, data, arm, seed):
    folder = args.output / f"arm{arm}-seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    result, checkpoint = folder / "result.json", folder / "resume.pt"
    protocol = dict(steps=args.steps, seed=seed, arm=arm, batches=BATCHES, lengths=LENGTHS,
                    datasets=data.hashes, sources={p.name: digest(p) for p in
                    (HERE / "model.py", HERE / "run.py", V4 / "data.py")},
                    reference_commit="45da0fd6", precision="BF16 projections / FP32 state",
                    phase="smoke" if args.smoke else "formal",
                    torch=str(torch.__version__), cuda=torch.version.cuda,
                    learning_rate=TASK_LR, scout_learning_rate=SCOUT_LR,
                    probe_interval=PROBE_INTERVAL, probe_per_stream=PROBE_PER_STREAM,
                    scout_updates=SCOUT_UPDATES)
    if result.exists():
        finished = json.loads(result.read_text(encoding="utf-8"))
        if finished["protocol"] != {**protocol, "batches": list(BATCHES), "lengths": list(LENGTHS)}:
            raise RuntimeError(f"结果协议不一致：{folder}")
        checkpoint.unlink(missing_ok=True)
        return

    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = CorticalAreaGraph(arm).cuda()
    lr = torch.tensor(TASK_LR, device="cuda")
    params = tuple(p for name, p in model.named_parameters() if not name.startswith("scout."))
    opt = torch.optim.AdamW(params, lr=lr, fused=True, capturable=True, weight_decay=.01)
    scout_opt = (torch.optim.AdamW(model.scout.parameters(), lr=SCOUT_LR, fused=True, weight_decay=.01)
                 if model.sparse else None)
    history, evolution, start, elapsed, previous_peak = [], [], 0, 0., (0, 0)
    competition = []
    initial_gpu = gpu_status()
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cuda", weights_only=True)
        if state["protocol"] != protocol:
            raise RuntimeError(f"续跑协议不一致：{folder}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if scout_opt is not None:
            scout_opt.load_state_dict(state["scout_optimizer"])
        lr = opt.param_groups[0]["lr"]
        history, evolution, start, elapsed, previous_peak = (state[k] for k in
            ("history", "evolution", "step", "elapsed", "peaks"))
        competition, initial_gpu = state["competition"], state["initial_gpu"]
        del state

    print(f"开始 {ARMS[arm]} 种子 {seed}，从第 {start} 步继续", flush=True)
    if model.sparse and not evolution:
        evolution.append(dict(step=0, **audit(model, data), area_bias=model.area_bias.tolist()))
    begun = time.monotonic()

    graphs, probe_graphs = {}, {}
    pool = torch.cuda.graph_pool_handle()
    for param in params:
        param.grad = torch.zeros_like(param)
    acc = torch.zeros(12, device="cuda")
    total_load = torch.zeros(4, device="cuda")
    physical_load = torch.zeros_like(total_load)
    pending_probes = []
    steps_running = 0
    last_status = begun

    def accumulate(x, y, mode):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output, ids = model(x, mode)
        task = (F.mse_loss(output, y) if mode == 3 else
                F.cross_entropy(output.reshape(-1, output.size(-1)), y.reshape(-1)))
        loss = 2. * task if mode == 3 else task
        loss.backward()
        load = counts(ids) if model.sparse else total_load
        return task.detach(), load

    def clear_training():
        opt.zero_grad(set_to_none=False)

    for step in range(start, args.steps):
        current = step + 1
        probing = model.sparse and current % PROBE_INTERVAL == 0
        if probing:
            task_begin, probe_begin, probe_end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            task_begin.record()
            samples = []
        warm = max(1, math.ceil(args.steps * .05))
        factor = ((step + 1) / warm if step < warm else
                  .5 + .5 * math.cos(math.pi * (step - warm) / max(1, args.steps - 1 - warm)))
        lr.fill_(TASK_LR * factor)
        clear_training()
        total_load.zero_()
        physical_load.zero_()
        for mode in range(4):
            x, y = data.train(mode, seed, step)
            if probing:
                samples.append((x[:PROBE_PER_STREAM], y[:PROBE_PER_STREAM]))
            if step == start:
                task, load = accumulate(x, y, mode)
            else:
                if mode not in graphs:
                    graphs[mode] = Replay(lambda u, v, m=mode: accumulate(u, v, m), (x, y), pool)
                task, load = graphs[mode](x, y)
            acc[mode].add_(task)
            if model.sparse:
                total_load.add_(load, alpha=.25 / len(x))
                physical_load.add_(load, alpha=1. / sum(BATCHES))
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        if model.sparse:
            envelope = min(1., (args.steps - current) / max(1., .2 * args.steps))
            model.update_bias(total_load, envelope)
            acc[4:8].add_(total_load)
            acc[8:].add_(physical_load)
        if probing:
            probe_begin.record()
            outputs = []
            for mode, sample in enumerate(samples):
                if mode not in probe_graphs:
                    probe_batch(model, *sample, mode)
                    torch.cuda.synchronize()
                    probe_graphs[mode] = Replay(lambda u, v, m=mode: probe_batch(model, u, v, m), sample)
                outputs.append(probe_graphs[mode](*sample))
            error, feature = (torch.cat(v) for v in zip(*outputs, strict=True))
            rng = generator(data.device, 74831 + seed * 3001 + current)
            order = torch.randperm(len(error), generator=rng, device=data.device)
            error, feature = error.index_select(0, order), feature.index_select(0, order)
            jitter = (torch.randn(error.shape, device=data.device, generator=rng) * .05
                      if current <= 2 * PROBE_INTERVAL else None)
            stats = update_scout(model, scout_opt, error, feature, jitter)
            probe_end.record()
            pending_probes.append((current, stats, task_begin, probe_begin, probe_end))
        steps_running += 1
        if current % 50 == 0 or current in (args.steps, args.interrupt_after):
            values = (acc / steps_running).tolist()
            if not all(math.isfinite(v) for v in (*values, float(grad_norm))):
                raise FloatingPointError(f"第 {current} 步损失或梯度非有限")
            for tick, stats, a, b, c in pending_probes:
                values_probe = stats.tolist()
                if (not all(math.isfinite(value) for value in values_probe)
                        or max(values_probe[1:3]) > 2e-5):
                    raise FloatingPointError(f"第 {tick} 步竞争目标或边际失效：{values_probe}")
                competition.append(dict(step=tick, stats=values_probe,
                                        task_ms=a.elapsed_time(b), probe_ms=b.elapsed_time(c)))
            pending_probes.clear()
            now = time.monotonic()
            history.append(dict(step=current, task_loss=values[:4], area_load=values[4:8] if model.sparse else None,
                                sample_weighted_load=values[8:] if model.sparse else None,
                                area_bias=model.area_bias.tolist() if model.sparse else None,
                                seconds_per_step=(now - last_status) / steps_running,
                                training_seconds=elapsed + now - begun,
                                gpu=gpu_status() if current % 250 == 0 or current == args.steps else None))
            last_status = now
            steps_running = 0
            acc.zero_()
            write_json(args.output / "progress.json", dict(arm=arm, seed=seed, **history[-1]))
            print(f"步骤 {current}/{args.steps}，每步 {history[-1]['seconds_per_step']:.3f} 秒", flush=True)
        if model.sparse and (current % 250 == 0 or current == args.steps):
            evolution.append(dict(step=current, **audit(model, data), area_bias=model.area_bias.tolist()))
        if current % 100 == 0 or current in (args.steps, args.interrupt_after):
            torch.cuda.synchronize()
            peaks = (max(previous_peak[0], torch.cuda.max_memory_allocated()),
                     max(previous_peak[1], torch.cuda.max_memory_reserved()))
            temp = checkpoint.with_suffix(".tmp")
            torch.save(dict(protocol=protocol, model=model.state_dict(), optimizer=opt.state_dict(),
                            history=history, evolution=evolution, step=current, peaks=peaks,
                            elapsed=elapsed + time.monotonic() - begun, competition=competition,
                            scout_optimizer=None if scout_opt is None else scout_opt.state_dict(),
                            initial_gpu=initial_gpu), temp)
            temp.replace(checkpoint)
            if current == args.interrupt_after:
                raise SystemExit(75)

    torch.cuda.synchronize()
    training_seconds = elapsed + time.monotonic() - begun
    training_peaks = (max(previous_peak[0], torch.cuda.max_memory_allocated()),
                      max(previous_peak[1], torch.cuda.max_memory_reserved()))
    graphs.clear()
    probe_graphs.clear()
    clear_training()
    del pool, opt, scout_opt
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
    time_constants = alpha_audit(model, data) if final_audit else None
    evaluation_seconds = time.monotonic() - evaluation_start
    row = dict(arm=arm, seed=seed, protocol=protocol, metrics=metrics, routing=final_audit,
               routing_evolution=evolution, boundary_free_stream=live,
               competition=competition, initial_gpu=initial_gpu,
               alpha_audit=time_constants,
               area_bias=model.area_bias.tolist() if model.sparse else None,
               training_seconds=training_seconds, evaluation_seconds=evaluation_seconds,
               training_allocated_peak_bytes=training_peaks[0], training_reserved_peak_bytes=training_peaks[1],
               evaluation_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
               evaluation_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
               gpu=gpu_status(), history=history,
               backbone_total_parameters=model.backbone_parameters,
               backbone_active_parameters=model.backbone_parameters // (4 if model.sparse else 1),
               total_model_parameters=sum(p.numel() for p in model.parameters()))
    write_json(result, row)
    checkpoint.unlink()
    print(f"完成 {ARMS[arm]} 种子 {seed}，训练 {training_seconds:.1f} 秒", flush=True)


def verify_kernels():
    torch.manual_seed(614)
    x = torch.randn(38, 48, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 144, 48, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ends = torch.tensor((0, 5, 5, 32, 38), device="cuda", dtype=torch.int32)
    y = GroupedProjection.apply(x, w, ends, len(x))
    ref = torch.cat([F.linear(x[a:b], w[i]) for i, (a, b) in enumerate(((0, 5), (5, 5), (5, 32), (32, 38)))])
    g = torch.randn_like(y)
    actual = torch.autograd.grad(y, (x, w), g)
    expected = torch.autograd.grad(ref, (x, w), g)
    errors = [float((a.detach().float() - b.detach().float()).abs().max()) for a, b in zip((y, *actual), (ref, *expected), strict=True)]
    for a, b in zip((y, *actual), (ref, *expected), strict=True):
        torch.testing.assert_close(a, b, atol=.04, rtol=.008)

    with torch.no_grad():
        torch.manual_seed(7409)
        model = CorticalAreaGraph(1).eval()
        torch.manual_seed(7409)
        single = CorticalAreaGraph(0).eval()
        torch.manual_seed(7409)
        dense = CorticalAreaGraph(2).eval()
        assert single.backbone_parameters == 161_696
        assert model.backbone_parameters == dense.backbone_parameters == 646_784
        assert sum(p.numel() for p in model.scout.parameters()) == 9_540
        for key, p in single.cell.items():
            axis = 0 if key == "carry" else 2
            torch.testing.assert_close(p, model.cell[key].narrow(axis, 0, 1), rtol=0., atol=0.)
            torch.testing.assert_close(dense.cell[key], model.cell[key], rtol=0., atol=0.)
        encoded = torch.randn(6, 11, WIDTH)
        ids = torch.tensor((3, 0, 3, 2, 3, 0))
        actual, alpha = model.run_core(encoded, ids, trace=True)
        area_outputs = []
        for area in range(model.areas):
            for key, p in single.cell.items():
                p.copy_(model.cell[key].narrow(0 if key == "carry" else 2, area, 1))
            area_outputs.append(single.run_core(encoded))
        expected = torch.stack(area_outputs)[ids, torch.arange(len(ids))]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dense.run_core(encoded), torch.stack(area_outputs).mean(0),
                                   atol=1e-5, rtol=1e-5)
        assert alpha.dtype == torch.float32 and alpha.shape == (6, 11, COLUMNS, HEADS)
        assert alpha.min() > 0. and alpha.max() < 1.
        fp32_error = float((actual - expected).abs().max())
    return dict(grouped_bf16_max_abs_error=errors, model_grouped_fp32_max_abs_error=fp32_error,
                equal_initialization_and_dense_fusion=True, alpha_trace_dtype="FP32")


def verify_competition(data):
    torch.manual_seed(1306)
    model = CorticalAreaGraph(1).cuda()
    x, _ = data.train(1, 0, 0)
    x = x[:16, :40]
    with torch.no_grad():
        synthetic = torch.randn(64, 4, device="cuda")
        q, _ = sinkhorn(synthetic)
        scaled, _ = sinkhorn(synthetic * 100 + 20)
        torch.testing.assert_close(q, scaled, atol=.002, rtol=0.)
        torch.testing.assert_close(q.sum(1), torch.ones_like(q[:, 0]), atol=2e-6, rtol=0.)
        torch.testing.assert_close(q.sum(0), torch.full_like(q[0], 16.), atol=5e-6, rtol=0.)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual, features = model.probe_predictions(x, 1)
            encoded, norm = model.encode(x, 1)
            expected = torch.stack([model.predict(model.run_core(
                encoded, torch.full((len(x),), area, device=x.device)), 1, norm) for area in range(4)])
            torch.testing.assert_close(actual, expected, atol=.015, rtol=.01)
            task, _ = model(x, 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores, _ = model(x, 1)
    # 融合 FP32 逐元素核可以改变末位舍入，并使中间 BF16 投影相差一个量化格。
    train_eval_error = (scores.detach() - task).abs().max().item()
    torch.testing.assert_close(scores, task, atol=.015, rtol=.01)
    scores.square().mean().backward()
    if any(p.grad is not None for p in model.scout.parameters()):
        raise RuntimeError("任务反向传播进入丘脑")
    model.zero_grad(set_to_none=True)
    opt = torch.optim.AdamW(model.scout.parameters(), lr=SCOUT_LR)
    # 验证时使用合成误差，只检查前哨的优化边界。
    update_scout(model, opt, synthetic[:len(x)], features, None)
    if any(p.grad is not None for name, p in model.named_parameters() if not name.startswith("scout.")):
        raise RuntimeError("竞争反向传播进入任务网络")
    with torch.no_grad():
        load = torch.tensor((1., 0., 0., 0.), device=x.device)
        for _ in range(250):
            model.update_bias(load, 1.)
        if model.area_bias.abs().max().item() > 1.:
            raise RuntimeError("动态偏置超限")
        model.update_bias(load, 0.)
        if model.area_bias.count_nonzero().item():
            raise RuntimeError("动态偏置终态未归零")
    return dict(probe_vs_single_area_bf16_max_abs_error=(actual - expected).abs().max().item(),
                fused_train_vs_eager_eval_bf16_max_abs_error=train_eval_error,
                sinkhorn_marginals=True, optimizer_isolation=True, bias_bounds=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("measurements"))
    parser.add_argument("--arms", type=int, nargs="+", choices=range(3), default=(1, 0, 2))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--interrupt-after", type=int, choices=(1, 2, 3, 4, 5, 10))
    args = parser.parse_args()
    if args.interrupt_after is not None and not args.smoke:
        parser.error("--interrupt-after 仅用于冒烟续跑测试")
    args.steps = 20 if args.smoke else STEPS
    if not torch.cuda.is_available() or "RTX 5070 Ti" not in torch.cuda.get_device_name():
        raise RuntimeError("训练仅允许运行在授权的 RTX 5070 Ti")
    if str(torch.__version__) != "2.8.0+cu128":
        raise RuntimeError(f"训练环境 PyTorch 版本错误：{torch.__version__}")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    args.output.mkdir(parents=True, exist_ok=True)
    check = verify_kernels()
    data = Data(args.data, "cuda")
    check.update(verify_competition(data))
    write_json(args.output / "verification.json", dict(**check, gpu=gpu_status()))
    print(f"环境 {torch.cuda.get_device_name()}，PyTorch {torch.__version__}", flush=True)
    for seed in args.seeds:
        for arm in args.arms:
            train_trial(args, data, arm, seed)
    write_json(args.output / "completed.json", dict(arms=args.arms, seeds=args.seeds, steps=args.steps))


if __name__ == "__main__":
    main()

