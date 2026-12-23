"""Paired supervised Zoology-style MQAR and permuted sequential MNIST."""
import argparse
import math
from pathlib import Path
import sys
sys.dont_write_bytecode = True

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST

from common import accuracy, cache_write, checkpoint, configure, provenance, trial_lock
from models import AttentionBlock, AxiomBackbone, parameters

FAMILIES = ("AxiomNet", "MambaSSM", "CausalTransformer", "GRU")
VOCAB = 128


class MambaBlock(nn.Module):
    """Mamba-1-style input-selective diagonal SSM, with the repository CUDA scan."""
    def __init__(self, width, inner, state=16, fused_scan=False):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.state, self.rank = state, math.ceil(width / 16)
        self.fused_scan = fused_scan
        self.input = nn.Linear(width, inner * 2, bias=False)
        self.conv = nn.Conv1d(inner, inner, 4, padding=3, groups=inner)
        self.select = nn.Linear(inner, self.rank + 2 * state, bias=False)
        self.delta = nn.Linear(self.rank, inner)
        self.log_a = nn.Parameter(torch.arange(1, state + 1).float().log().repeat(inner, 1))
        self.skip = nn.Parameter(torch.ones(inner))
        self.out = nn.Linear(inner, width, bias=False)
        with torch.no_grad():
            dt = torch.empty(inner).uniform_(math.log(.001), math.log(.1)).exp()
            self.delta.bias.copy_(dt + (-dt).expm1().neg().log())

    def forward(self, x):
        input, gate = self.input(self.norm(x)).chunk(2, dim=-1)
        z = F.silu(self.conv(input.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2))
        dt, bv, cv = self.select(z).split((self.rank, self.state, self.state), dim=-1)
        dt = F.softplus(self.delta(dt).float())
        if x.is_cuda and self.fused_scan:
            from mamba_scan import scan
            y = scan(z, dt, -self.log_a.exp(), bv, cv) + z * self.skip
            return x + self.out(y.to(z.dtype) * F.silu(gate))
        a = torch.exp(-dt[..., None] * self.log_a.exp())
        v = (dt * z.float())[..., None] * bv.float()[:, :, None]
        start = torch.zeros_like(v[:, 0])
        if x.is_cuda:
            states = affine_scan()(a, v, start)
        else:
            states = []
            for at, vt in zip(a.unbind(1), v.unbind(1)):
                start = at * start + vt
                states.append(start)
            states = torch.stack(states, dim=1)
        y = (states * cv.float()[:, :, None]).sum(-1) + z * self.skip
        return x + self.out(y.to(z.dtype) * F.silu(gate))


def affine_scan():
    directory = Path(__file__).resolve().parents[1] / "omnitopo_v1"
    root = directory.parents[1]
    for path in (root, directory):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    from omni_mamba_cuda import AffineScan
    return AffineScan.apply


class Sequence(nn.Module):
    def __init__(self, family, task):
        super().__init__()
        self.family, self.task = family, task
        # Match the complete model, including its input and classification head.
        width = {"AxiomNet": 80, "MambaSSM": 128, "CausalTransformer": 88, "GRU": 104}[family]
        self.input = nn.Embedding(VOCAB, width) if task == "mqar" else nn.Linear(1, width)
        self.register_buffer("position", self.positions(width), persistent=False)
        if family == "AxiomNet":
            self.core = AxiomBackbone(width, 5, 2)
        elif family == "MambaSSM":
            self.core = nn.Sequential(*(MambaBlock(width, 136, fused_scan=task == "psmnist")
                                        for _ in range(2)))
        elif family == "CausalTransformer":
            self.core = nn.Sequential(AttentionBlock(width, 4, True), AttentionBlock(width, 4, True))
        else:
            self.core = nn.GRU(width, width, num_layers=2, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, VOCAB // 2 if task == "mqar" else 10)

    @staticmethod
    def positions(width):
        omega = torch.exp(-math.log(10000.) * torch.arange(0, width, 2) / width)
        phases = torch.arange(784)[:, None] * omega
        return torch.stack((phases.sin(), phases.cos()), -1).flatten(1) * .2

    def forward(self, x, query=None):
        if self.task == "psmnist":
            x = x.unsqueeze(-1)
        z = self.input(x)
        hidden = self.core(z + self.position[:x.shape[1]])
        if self.family in ("AxiomNet", "GRU"):
            hidden = hidden[0]
        hidden = hidden[torch.arange(len(x), device=x.device)[:, None], query] if query is not None else hidden[:, -1]
        return self.readout(self.norm(hidden))


def mqar(length, count, rng, device, noise=False, overwrite=False):
    pairs = length // 8
    # Uniform unique key/value draws, followed by power-law query positions,
    # following Zoology's generator. Keep its disjoint key/value token spaces.
    keys = torch.rand(count, VOCAB//2 - 1, generator=rng, device=device).argsort(1)[:, :pairs] + 1
    values = torch.rand(count, VOCAB//2, generator=rng, device=device).argsort(1)[:, :pairs]
    offset = 2 * int(overwrite)
    query_start = 2 * pairs + offset
    weights = torch.arange(1, (length - query_start)//2 + 1, device=device).float().pow(-.99)
    queries = 2 * torch.multinomial(weights.expand(count, -1), pairs, generator=rng) + query_start
    x = torch.randint(VOCAB, (count, length), device=device, generator=rng)
    if noise:
        mask = torch.rand(count, length, device=device, generator=rng) < .25
        # OOD burst token beyond the training filler distribution intensity.
        burst = torch.randint(4, (count, length), device=device, generator=rng)
        x = torch.where(mask, burst, x)
    x[:, :2*pairs:2] = keys
    x[:, 1:2*pairs:2] = values + VOCAB//2
    x.scatter_(1, queries, keys)
    if overwrite:
        rows = torch.arange(count, device=device)
        index = torch.randint(pairs, (count,), generator=rng, device=device)
        delta = torch.randint(1, VOCAB//2, (count,), generator=rng, device=device)
        next_value = (values[rows, index] + delta) % (VOCAB//2)
        x[:, 2*pairs] = keys[rows, index]
        x[:, 2*pairs+1] = next_value + VOCAB//2
        values[rows, index] = next_value
        return x, values, queries, index
    return x, values, queries


def mnist(args):
    perm = torch.randperm(784, generator=torch.Generator().manual_seed(31833))
    data = []
    for training in (True, False):
        ds = MNIST(args.cache / "data", train=training, download=True)
        data.append((ds.data.reshape(-1, 784)[:, perm].to(args.device), ds.targets.to(args.device)))
    return data


def examples(args, data, train, seed, length=None, noise=False):
    rng = torch.Generator(device=args.device).manual_seed(seed)
    if args.task == "mqar":
        count = args.mqar_steps * args.batch if train else 4096
        for begin in range(0, count, args.batch):
            yield mqar(length or args.length, min(args.batch, count - begin), rng, args.device, noise)
    else:
        x, y = data[0 if train else 1]
        ids = torch.randperm(len(x), generator=rng, device=args.device) if train else torch.arange(len(x), device=args.device)
        for batch in ids.split(args.batch):
            yield x[batch].float().div(127.5).sub(1.), y[batch], None


@torch.inference_mode()
def evaluate(model, runs):
    model.eval()
    right, total = 0, 0
    for x, y, q in runs:
        pred = model(x, q)
        right += accuracy(pred, y)
        total += y.numel()
    return right / total


def run(args):
    configure(args.seed, args.device)
    if args.prepare:
        mnist(args)
        return
    name = f"{args.task}{args.length if args.task == 'mqar' else ''}-{args.family}-s{args.seed}"
    dest = args.cache / name
    with trial_lock(dest):
        if not (dest / "summary.json").is_file():
            train_case(args, name, dest)


def train_case(args, name, dest):
    data = mnist(args) if args.task == "psmnist" else None
    model = Sequence(args.family, args.task).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01, fused=args.device == "cuda")
    epochs = 1 if args.task == "mqar" else args.epochs
    batches = args.mqar_steps if args.task == "mqar" else math.ceil(len(data[0][0]) / args.batch)
    total = epochs * batches
    result = dict(provenance=provenance(args), parameters=parameters(model), progress=[])
    step = 0
    for epoch in range(epochs):
        for x, y, q in examples(args, data, True, 55821 + args.seed + 10000 * epoch):
            p = step / total
            lr = .001 * min(1., (step + 1) / max(1, total // 20)) * (.10 + .90 * (.5 + .5 * math.cos(math.pi*p)))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            model.train()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                pred = model(x, q)
                loss = F.cross_entropy(pred.flatten(0, -2), y.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            step += 1
            if step == 1 or step % 100 == 0 or step == total:
                value = loss.item()
                if not math.isfinite(value):
                    raise FloatingPointError("Sequence loss is non-finite")
                result["progress"].append(dict(step=step, loss=value))
                print(name, step, total, round(value, 4), flush=True)
                cache_write(dest / "progress.json", result)
    checkpoint(dest / "checkpoint.pt", model.state_dict())
    acc = dict(clean=evaluate(model, examples(args, data, False, 71920)))
    if args.task == "mqar" and args.length == 128:
        acc["ood_256_32pairs"] = evaluate(model, examples(args, data, False, 71921, 256))
        acc["ood_noise_128"] = evaluate(model, examples(args, data, False, 71922, 128, True))
    result["accuracy"] = acc
    cache_write(dest / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=FAMILIES, default="AxiomNet")
    parser.add_argument("--task", choices=("mqar", "psmnist"), default="mqar")
    parser.add_argument("--length", type=int, choices=(128, 256), default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mqar-steps", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache", type=Path, default=Path(".cache/axiomnet_v1"))
    parser.add_argument("--prepare", action="store_true")
    run(parser.parse_args())
