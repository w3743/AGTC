"""Prefix group products and deterministic length extrapolation probes."""
from itertools import permutations
import time

import torch
from torch.nn import functional as F

from models_v2 import CANDIDATES
from task_models import TASKS, Task, choose_width
from train import require_n1x, set_seed

TASKS.update({
    "Parity": Task(2, 2, 175_000, 4, 4, 32, True),
    "A4": Task(12, 12, 175_000, 4, 4, 32, True),
    "S5-v2": Task(120, 120, 175_000, 4, 4, 32, True),
})
LENGTHS = {"Parity": (32, 64, 128, 256), "A4": (32, 64, 128), "S5-v2": (32, 64, 128, 256)}
STEPS = 1200
BATCH = 128
SAMPLES = 4096
EVAL_BATCH = 128


def multiplication(task, device):
    degree = {"Parity": 2, "A4": 4, "S5-v2": 5}[task]
    elements = list(permutations(range(degree)))
    if task == "A4":
        elements = [p for p in elements if sum(a > b for j, a in enumerate(p) for b in p[j+1:]) % 2 == 0]
    indices = {p: i for i, p in enumerate(elements)}
    # Left-to-right word order: prefix P followed by g is P composed with g.
    return torch.tensor([[indices[tuple(p[j] for j in g)] for g in elements] for p in elements], device=device)


def products(tokens, table):
    """Associative prefix scan by doubling, also used by the data generator."""
    prefixes = tokens
    stride = 1
    while stride < tokens.shape[1]:
        tail = table[prefixes[:, :-stride], prefixes[:, stride:]]
        prefixes = torch.cat((prefixes[:, :stride], tail), dim=1)
        stride *= 2
    return prefixes


@torch.inference_mode()
def accuracy(model, batch_tokens, batch_targets):
    matched = torch.zeros((), device="cuda", dtype=torch.int64)
    for x, y in zip(batch_tokens.split(EVAL_BATCH), batch_targets.split(EVAL_BATCH)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, (slice(None), -1))
        matched += (logits.argmax(-1) == y).sum()
    return float(matched) / len(batch_tokens)


def heldout(table, length, seed, count=SAMPLES):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randint(len(table), (count, length), generator=rng, device="cuda")
    return x, products(x, table)[:, -1]


def run_tracking(name, family, seed, lr, directory, model_factory):
    require_n1x()
    torch.cuda.reset_peak_memory_stats()
    set_seed(seed)
    torch.set_float32_matmul_precision("high")
    start = time.monotonic()
    task = TASKS[name]
    width = choose_width(task, "AxiomNet" if family in CANDIDATES else family)
    model = model_factory(task, family, width).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01,
                            fused=True, capturable=True)
    steps = 20_000 if name == "S5-v2" else STEPS
    table = multiplication(name, "cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed + 1_500_017)
    x = torch.empty((BATCH, 32), dtype=torch.long, device="cuda")
    y = torch.empty_like(x)
    include = torch.empty_like(x, dtype=torch.bool)
    position = torch.arange(32, device="cuda")
    val = heldout(table, 32, 42_000_017, count=2048)
    graph = torch.cuda.CUDAGraph()
    best_path = directory / "best.pt"
    best, best_step = -1., 0

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            losses = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
            loss = (losses * include).sum() / include.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss.detach()

    for i in range(steps):
        x.random_(len(table), generator=rng)
        lengths = torch.randint(4, 33, (BATCH, 1), generator=rng, device="cuda")
        include.copy_(position < lengths)
        y.copy_(products(x, table))
        if i < 3:
            loss = update()
        else:
            if i == 3:
                opt.zero_grad(set_to_none=True)
                with torch.cuda.graph(graph):
                    loss = update()
            graph.replay()
        if (i + 1) % 200 == 0 or i + 1 == steps:
            value = accuracy(model, *val)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"{name} {family}: nonfinite training loss")
            if value >= best:
                best, best_step = value, i + 1
                torch.save(model.state_dict(), best_path)
            print(f"{name} {family} s{seed} LR={lr} {i+1}/{steps} val={value:.4f}", flush=True)

    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    model.eval()
    test = {f"L{length}": {"accuracy": accuracy(model, *heldout(table, length, 47_000_013 + length))}
            for length in LENGTHS[name]}
    return dict(task=name, family=family, seed=seed, lr=lr, width=width,
                parameters=sum(p.numel() for p in model.parameters()), gradient_steps=steps,
                selected_step=best_step, validation={"accuracy": best}, test=test,
                elapsed_seconds=time.monotonic() - start,
                peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
