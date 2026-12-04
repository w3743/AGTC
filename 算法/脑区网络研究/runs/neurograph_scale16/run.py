"""远程联合训练、固定测试集评估与独立原生回放导出。"""
import argparse
import hashlib
from itertools import permutations
import json
import math
import os
from pathlib import Path
import pickle
import struct
import subprocess
import tarfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import ARMS, MODES, WIDTH, COLUMN_PARAMETERS, CorticalScale16

SEEDS = (0, 1, 2)
ROUNDS = 1200
BATCHES = (64, 32, 96, 48)
LENGTHS = (32, 128, 64, 96)
END_TRAIN, END_VALID, END_TEST = (v * 30 * 24 * 4 for v in (12, 16, 20))
MD5_CIFAR = "c58f30108f718f92721af3b95e74349a"
SHA_ETT = "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e"


def digest(path, kind="sha256"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, kind).hexdigest()


def write_json(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def a4_table(device):
    elements = [p for p in permutations(range(4))
                if sum(a > b for j, a in enumerate(p) for b in p[j + 1:]) % 2 == 0]
    ids = {p: i for i, p in enumerate(elements)}
    return torch.tensor([[ids[tuple(p[j] for j in g)] for g in elements] for p in elements], device=device)


def a4(batch, length, rng, device, table):
    x = torch.randint(12, (batch, length), generator=rng, device=device)
    y = x
    stride = 1
    while stride < length:
        y = torch.cat((y[:, :stride], table[y[:, :-stride], y[:, stride:]]), 1)
        stride *= 2
    return x, y


def mqar(batch, length, rng, device):
    pairs = 32
    keys = torch.rand((batch, 63), device=device, generator=rng).argsort(1)[:, :pairs] + 1
    answers = torch.rand((batch, 64), device=device, generator=rng).argsort(1)[:, :pairs]
    slots = torch.arange(1, (length - 2 * pairs) // 2 + 1, dtype=torch.float32, device=device)
    gap = torch.multinomial(slots.pow(-.99).expand(batch, -1), pairs, generator=rng)
    insert = 2 * pairs + 2 * gap
    x = torch.randint(128, (batch, length), device=device, generator=rng)
    x[:, :2 * pairs:2] = keys
    x[:, 1:2 * pairs:2] = answers + 64
    x.scatter_(1, insert, keys)
    labels = torch.full_like(x, -100).scatter_(1, insert, answers)
    return x, labels


class Data:
    def __init__(self, root, device):
        self.device = device
        self.table = a4_table(device)
        cifar, ett = root / "cifar-10-python.tar.gz", root / "ETTm1.csv"
        if digest(cifar, "md5") != MD5_CIFAR or digest(ett) != SHA_ETT:
            raise ValueError("数据文件校验失败")
        self.hashes = {path.name: digest(path) for path in (cifar, ett)}
        with tarfile.open(cifar, "r:gz") as tar:
            def images(names):
                xs, ys = [], []
                for name in names:
                    with tar.extractfile(f"cifar-10-batches-py/{name}") as stream:
                        record = pickle.load(stream, encoding="bytes")
                    xs.append(record[b"data"].reshape(-1, 3, 32, 32))
                    ys.extend(record[b"labels"])
                return torch.from_numpy(np.concatenate(xs)).to(device), torch.tensor(ys, device=device)

            self.train_img, self.train_labels = images(f"data_batch_{idx}" for idx in range(1, 6))
            self.test_img, self.test_labels = images(("test_batch",))
        if (len(self.train_img), len(self.test_img)) != (50_000, 10_000):
            raise ValueError("CIFAR-10 划分大小不一致")
        self.channel_mean = torch.tensor((.4914, .4822, .4465), device=device)[None, :, None, None]
        self.channel_sd = torch.tensor((.2470, .2435, .2616), device=device)[None, :, None, None]
        values = np.loadtxt(ett, delimiter=",", skiprows=1, usecols=range(1, 8))
        if values.shape != (69_680, 7) or not np.isfinite(values).all():
            raise ValueError("ETTm1 通道值无效")
        train = values[:END_TRAIN]
        self.ett = torch.tensor((values - train.mean(0)) / train.std(0), device=device, dtype=torch.float32)
        self.offset = torch.arange(192, device=device)
        self.img_order = {}

    def vision(self, x, rng=None):
        if rng is not None:
            b = len(x)
            padded = F.pad(x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
            yy, xx = torch.randint(9, (2, b, 1), device=self.device, generator=rng)
            axis = torch.arange(32, device=self.device)
            flip = torch.rand((b, 1), device=self.device, generator=rng) < .5
            yy, xx = yy + axis, xx + torch.where(flip, 31 - axis, axis)
            x = padded[torch.arange(b, device=self.device)[:, None, None], yy[:, :, None],
                       xx[:, None, :]].permute(0, 3, 1, 2)
        x = (x.float().mul_(1 / 255.) - self.channel_mean) / self.channel_sd
        return x.reshape(-1, 3, 8, 4, 8, 4).permute(0, 2, 4, 3, 5, 1).reshape(-1, 64, 48)

    def forecast(self, rows):
        windows = self.ett[rows[:, None] + self.offset]
        return windows[:, :96], windows[:, 96:]

    def train(self, mode, seed, tick):
        rng = generator(self.device, 1_500_017 + seed * 1_000_003 + tick * 5 + mode)
        b, length = BATCHES[mode], LENGTHS[mode]
        if mode == 0:
            return a4(b, length, rng, self.device, self.table)
        if mode == 1:
            return mqar(b, length, rng, self.device)
        if mode == 2:
            span = len(self.train_img) // b
            epoch, offset = divmod(tick, span)
            key = (seed, epoch)
            if key not in self.img_order:
                self.img_order = {key: torch.randperm(len(self.train_img), device=self.device,
                                                     generator=generator(self.device, 510017 + seed * 97 + epoch))}
            rows = self.img_order[key][offset * b:(offset + 1) * b]
            return self.vision(self.train_img[rows], rng), self.train_labels[rows]
        rows = torch.randint(END_TRAIN - 192 + 1, (b,), device=self.device, generator=rng)
        return self.forecast(rows)

    def test(self, mode, variant, batch, audit=False):
        rng = generator(self.device, 48_000_017 if audit else 47_000_013 + int(variant or 0))
        if mode < 2:
            length = int(variant)
            count = 32 if audit else 4096
            sample = a4(count, length, rng, self.device, self.table) if mode == 0 else (
                mqar(count, length, rng, self.device))
            yield from zip(*(v.split(batch) for v in sample), strict=True)
        elif mode == 2:
            if audit:
                rows = torch.randperm(len(self.train_img), device=self.device, generator=rng)[:32]
                x, y = self.train_img[rows], self.train_labels[rows]
            else:
                x, y = self.test_img, self.test_labels
            for px, py in zip(x.split(batch), y.split(batch), strict=True):
                yield self.vision(px), py
        else:
            rng = generator(self.device, 43982)
            rows = torch.arange(END_TRAIN - 96 if audit else END_VALID - 96,
                                END_VALID - 192 + 1 if audit else END_TEST - 192 + 1,
                                device=self.device)
            if audit:
                rows = rows[torch.linspace(0, len(rows) - 1, 32, device=self.device).long()]
            for selection in rows.split(batch):
                x, y = self.forecast(selection)
                if variant:
                    keep = torch.rand((len(x), 1, x.size(-1)), generator=rng, device=self.device) >= .10
                    noise = torch.randn(x.shape, generator=rng, device=self.device) * .25
                    x = (x + noise).masked_fill(~keep, 0.)
                yield x, y


def utilization():
    fields = "name,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used"
    info = subprocess.check_output(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                                   text=True).strip().splitlines()[0]
    return dict(zip(fields.split(","), (v.strip() for v in info.split(",")), strict=True))


def differentiation(counts, rings, ticks):
    # Balance modalities before the joint distribution, regardless of split sizes.
    freq = np.asarray(counts, np.float64) / np.asarray(ticks)[:, None]
    if not np.allclose(freq.sum(1), 4):
        raise ValueError("活跃柱数偏离硬封顶")
    joint = (freq / 16).T
    by_column, by_mode = joint.sum(1), joint.sum(0)
    independent = by_column[:, None] * by_mode
    support = joint > 0
    mutual = (joint[support] * np.log2(joint[support] / independent[support])).sum()
    live = by_column > 0
    h_column = -(by_column[live] * np.log2(by_column[live])).sum()
    h_mode = -(by_mode * np.log2(by_mode)).sum()
    conditional = joint / np.maximum(by_column[:, None], 1e-20)
    peak = conditional.max(1)
    return dict(frequencies=freq.T.tolist(), raw_counts=np.asarray(counts).T.tolist(),
                mode_ticks=list(ticks), nmi=float(2 * mutual / (h_column + h_mode)),
                conditional_mode_entropy_bits=float(h_mode - mutual),
                column_entropy_bits=float(h_column), mode_entropy_bits=float(h_mode),
                dedicated=int((peak > .5).sum()), shared=int(((peak <= .5) & live).sum()),
                dormant=int((~live).sum()), per_column_modal_fraction=conditional.tolist(),
                area_activation_mass=(freq.reshape(4, 4, 4).sum(2) / 4).tolist(),
                rings=[dict(active_areas=sum(n > 0 for n in per_area), ticks_by_area=per_area)
                       for per_area in rings])


def counts_for(active, feedback):
    awake = active.unflatten(-1, (4, 4))
    ring = awake[:, 1:, :, 1:].all(-1) & awake[:, :-1, :, 3] & feedback.ne(0)
    return active.sum((0, 1)), ring.sum((0, 1))


class Replay:
    def __init__(self, fn, sample, pool=None):
        self.inputs = tuple(torch.empty_like(v) for v in sample)
        for dst, src in zip(self.inputs, sample, strict=True):
            dst.copy_(src)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.output = fn(*self.inputs)

    def __call__(self, *args):
        for dst, src in zip(self.inputs, args, strict=True):
            dst.copy_(src)
        self.graph.replay()
        return self.output


@torch.no_grad()
def evaluate(model, data, mode, variant, audit=False):
    model.eval()
    batch = 32 if audit else (128, 64, 128, 128)[mode]
    rows = iter(data.test(mode, variant, batch, audit))
    first = next(rows)
    total = torch.zeros((), device=data.device, dtype=torch.float64)
    count, ticks = 0, 0
    wake = torch.zeros(16, device=data.device, dtype=torch.long)
    rings = torch.zeros(4, device=data.device, dtype=torch.long)

    def measure(x, y, n):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores, active, _ = model(x, mode)
        valid = torch.arange(batch, device=x.device) < n
        if mode == 3:
            value = ((scores - y).square() * valid[:, None, None]).sum(dtype=torch.float64)
        elif mode == 1:
            value = ((scores.argmax(-1) == y) & valid[:, None]).sum()
        elif mode == 0:
            value = ((scores[:, -1].argmax(-1) == y[:, -1]) & valid).sum()
        else:
            value = ((scores.argmax(-1) == y) & valid).sum()
        if model.sparse:
            support, loop = counts_for(active & valid[:, None, None], model.effective_feedback())
        else:
            support, loop = wake, rings
        return value, support, loop

    from itertools import chain
    fixed_count = torch.empty((), device=data.device, dtype=torch.long)
    graph = None
    for x, y in chain((first,), rows):
        n = len(x)
        if n < batch:
            x = torch.cat((x, x[:1].expand(batch - n, *x.shape[1:])))
            y = torch.cat((y, y[:1].expand(batch - n, *y.shape[1:])))
        fixed_count.fill_(n)
        if graph is None:
            # Preload evaluation kernels before capture on the training process.
            measure(x, y, fixed_count)
            graph = Replay(measure, (x, y, fixed_count))
        value, support, loop = graph(x, y, fixed_count)
        total += value
        if model.sparse:
            wake += support
            rings += loop
        count += n * (96 * 7 if mode == 3 else 32 if mode == 1 else 1)
        ticks += n * x.size(1)
    return dict(value=float(total) / count, targets=count), wake.tolist(), rings.tolist(), ticks


def audit_model(model, data):
    modalities = [evaluate(model, data, mode, variant, audit=True)
                  for mode, variant in enumerate((128, 256, 0, 0))]
    _, wake, rings, ticks = zip(*modalities, strict=True)
    return differentiation(wake, rings, ticks)


def score_model(model, data):
    specs = (("A4-L32", 0, 32), ("A4-L128", 0, 128), ("MQAR-L128", 1, 128),
             ("MQAR-L256", 1, 256), ("CIFAR", 2, 0), ("ETT-clean", 3, 0), ("ETT-stress", 3, 1))
    metrics, route = {}, {}
    for name, mode, variant in specs:
        metrics[name], *route[name] = evaluate(model, data, mode, variant)
        print(f"  测试 {name}：{metrics[name]['value']:.6f}", flush=True)
    keys = ("A4-L128", "MQAR-L256", "CIFAR", "ETT-clean")
    wake, rings, ticks = zip(*(route[key] for key in keys), strict=True)
    return metrics, (differentiation(wake, rings, ticks) if model.sparse else None)


def train_trial(args, data, arm, seed):
    folder = args.output / f"arm{arm}-seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    result, checkpoint = folder / "result.json", folder / "resume.pt"
    if result.exists():
        return
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model = CorticalScale16(arm).cuda()
    lr = torch.tensor(.0015, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=True, capturable=True, weight_decay=.01)
    ema = torch.full((4, 16), 1 / 16., device="cuda")
    protocol = dict(rounds=ROUNDS, batches=BATCHES, lengths=LENGTHS, seed=seed, arm=arm,
                    datasets=data.hashes, sources={p.name: digest(p) for p in
                                                  (Path(__file__), Path(__file__).with_name("model.py"))})
    history, evolution, start, old_elapsed = [], [], 0, 0.
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cuda", weights_only=True)
        if saved["protocol"] != protocol:
            raise ValueError(f"恢复协议变化：{folder}")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        # The optimizer restores its own LR tensor, which must also be updated.
        lr = opt.param_groups[0]["lr"]
        ema.copy_(saved["ema"])
        history, evolution, start, old_elapsed = (saved[k] for k in ("history", "evolution", "round", "elapsed"))

    begun = time.monotonic()
    print(f"开始 {ARMS[arm]} 种子 {seed}，从第 {start} 轮继续", flush=True)
    if model.sparse and not evolution:
        row = audit_model(model, data)
        evolution.append(dict(round=0, nmi=row["nmi"], conditional_mode_entropy_bits=row["conditional_mode_entropy_bits"]))
    model.train()
    graphs = {}
    pool = torch.cuda.graph_pool_handle()
    accum = torch.zeros(4, device="cuda")

    def update(x, y, mode):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output, _, load = model(x, mode)
        if mode == 3:
            main = F.mse_loss(output, y)
        else:
            main = F.cross_entropy(output.reshape(-1, output.size(-1)), y.reshape(-1))
        loss = main + 1e-3 * model.feedback.abs().sum()
        if model.sparse:
            # Marginal entropy across all modalities. The current stream supplies
            # gradients, while the other three contribute detached EMA estimates.
            marginal = (load + ema.sum(0) - ema[mode]) / 4.
            balance = (marginal * (marginal * 16).clamp_min(1e-8).log()).sum()
            loss = loss + .02 * balance
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if model.sparse:
            ema[mode].lerp_(load.detach(), .05)
        return main.detach()

    for round_id in range(start, ROUNDS):
        factor = min(1., (round_id + 1) / 60) * (.15 + .85 * (.5 + .5 * math.cos(math.pi * round_id / ROUNDS)))
        lr.fill_(.0015 * factor)
        for mode in range(4):
            batch = data.train(mode, seed, round_id)
            if round_id < start + 2:
                loss = update(*batch, mode)
            else:
                if mode not in graphs:
                    graphs[mode] = Replay(lambda x, y: update(x, y, mode), batch, pool)
                loss = graphs[mode](*batch)
            accum[mode].add_(loss)
        done = round_id + 1
        if done in (start + 1, start + 3) or done % 20 == 0:
            torch.cuda.synchronize()
            print(f"  第 {done}/{ROUNDS} 轮，用时 {old_elapsed + time.monotonic() - begun:.1f} 秒",
                  flush=True)
        if done % 100 == 0:
            losses = (accum / 100).tolist()
            if not np.isfinite(losses).all():
                raise FloatingPointError(f"训练损失异常：{folder}")
            accum.zero_()
            history.append(dict(round=done, task_loss=losses, gpu=utilization()))
            if model.sparse and done % 300 == 0:
                row = audit_model(model, data)
                evolution.append(dict(round=done, nmi=row["nmi"],
                                      conditional_mode_entropy_bits=row["conditional_mode_entropy_bits"]))
                model.train()
            elapsed = old_elapsed + time.monotonic() - begun
            tmp = checkpoint.with_suffix(".pending")
            torch.save(dict(protocol=protocol, model=model.state_dict(), optimizer=opt.state_dict(),
                            ema=ema, round=done, history=history, evolution=evolution, elapsed=elapsed), tmp)
            tmp.replace(checkpoint)

    graphs.clear()
    torch.cuda.empty_cache()
    training_seconds = old_elapsed + time.monotonic() - begun
    metrics, route = score_model(model, data)
    export_state = folder / "weights.pt"
    torch.save(model.state_dict(), export_state)
    row = dict(**protocol, name=ARMS[arm], task_metrics=metrics, differentiation=route, evolution=evolution,
               task_history=history, trained_samples=[b * ROUNDS for b in BATCHES],
               parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
               column_parameters=COLUMN_PARAMETERS, training_seconds=training_seconds,
               elapsed_seconds=old_elapsed + time.monotonic() - begun, torch_version=torch.__version__,
               gpu=utilization(), gpu_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
               gpu_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
               feedback=model.effective_feedback().detach().cpu().tolist(), weights_sha256=digest(export_state))
    write_json(result, row)
    print(f"完成 {ARMS[arm]} 种子 {seed}，训练 {training_seconds:.1f} 秒", flush=True)


@torch.inference_mode()
def export(args):
    torch.set_num_threads(1)
    data = Data(args.data, "cpu")
    args.native.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        folder = args.output / f"arm{arm}-seed0"
        weight_path = folder / "weights.pt"
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        if digest(weight_path) != result["weights_sha256"]:
            raise ValueError("训练权重哈希不匹配")
        model = CorticalScale16(arm).eval()
        model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
        weight_order = (
            "gru_norm_weight", "gru_weight_ih_l0", "gru_weight_hh_l0", "gru_bias_ih_l0", "gru_bias_hh_l0",
            "norm_weight", "conv", "qkv_weight", "gates_weight", "gates_bias", "out_gate_weight", "out_weight",
            "mem_scale", "ff_norm_weight", "ff_up_weight", "ff_down_weight",
        )
        with (args.native / f"arm{arm}.weights").open("wb") as out:
            out.write(struct.pack("<8sII", b"NGS16F32", arm, model.areas))
            def floats(tensor):
                out.write(tensor.detach().numpy().astype("<f4").tobytes())
            if model.sparse:
                floats(model.route.weight)
            floats(model.output_norm)
            floats(model.effective_feedback())
            for area in range(model.areas):
                for depth in range(4):
                    for key in weight_order:
                        floats(model.cell[key][depth, area])

        with (args.native / f"arm{arm}.tape").open("wb") as out:
            out.write(struct.pack("<8sI", b"NGS16TAP", 4))
            for mode, variant in enumerate((128, 256, 0, 0)):
                examples, _ = next(data.test(mode, variant, 16))
                encoded, _ = model.encode(examples, mode)
                out.write(struct.pack("<III", mode, len(encoded), encoded.size(1)))
                for x in encoded.split(1):
                    reference, active = model.reference(x)
                    batched, batched_active, _ = model.core(x)
                    if not torch.equal(active, batched_active) or (reference - batched).abs().max() >= 1e-5:
                        raise ValueError("区域批处理与原版微柱参考不一致")
                    ids = (active.to(torch.int32) * (1 << torch.arange(active.size(-1)))).sum(-1)
                    for frame, target, mask in zip(x[0], reference[0], ids[0], strict=True):
                        out.write(frame.numpy().astype("<f4").tobytes())
                        out.write(target.numpy().astype("<f4").tobytes())
                        out.write(struct.pack("<I", int(mask)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "export"))
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("measurements"))
    parser.add_argument("--native", type=Path, default=Path("native"))
    parser.add_argument("--arms", type=int, nargs="+", choices=range(3), default=(0, 1, 2))
    args = parser.parse_args()
    if args.command == "export":
        export(args)
        return
    if not torch.cuda.is_available() or "RTX 5070 Ti" not in torch.cuda.get_device_name():
        raise RuntimeError("Scale-16 训练仅允许运行在授权的 RTX 5070 Ti")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    print(f"训练设备 {torch.cuda.get_device_name()}，PyTorch {torch.__version__}", flush=True)
    data = Data(args.data, "cuda")
    for seed in SEEDS:
        for arm in args.arms:
            train_trial(args, data, arm, seed)


if __name__ == "__main__":
    main()
