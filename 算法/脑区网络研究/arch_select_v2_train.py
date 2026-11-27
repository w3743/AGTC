"""Paired nominal-only Stage-0 training on the N1X. Resume on completed checkpoints."""
import argparse
import hashlib
import json
import time

import numpy as np
import torch
from torch.nn import functional as fn

from arch_select_v2_model import KINDS, REF, NAMES, Model, export_ftbin
from arch_select_v2_descriptor import calibrate
from pathlib import Path
HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "arch_select_v2"
from arch_select_v2_tasks import generate

BATCH, TICKS, CORPUS = 32, 256, 2688
INITIAL_LR = 0.003
STEPS = 720



def experiment_signature():
    digest = hashlib.sha256()
    for suffix in ("model.py", "tasks.py", "train.py", "descriptor.py"):
        digest.update((HERE / ("arch_select_v2_" + suffix)).read_bytes())
    return digest.hexdigest()


def path_for(seed, kind):
    return RUN / f"seed{seed}" / NAMES[kind]


def write_json(path, payload):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    partial.replace(path)


def corpus(seed):
    return generate(16233 + seed, CORPUS, TICKS, anchor=True)


def batch_schedule(seed, steps):
    rng = np.random.default_rng(26027 + seed)
    indices = []
    while len(indices) < steps:
        permutation = rng.permutation(CORPUS).reshape(-1, BATCH)
        indices.extend(permutation)
    return torch.as_tensor(np.stack(indices[:steps]), device="cuda")


def loss_for(pred, y, mask, penalty):
    mask = mask.float()
    labels = y[..., :16].argmax(dim=-1)
    ce = fn.cross_entropy(pred[..., :16].transpose(1, 2), labels, reduction="none")
    tracking = (pred[..., 16:18] - y[..., 16:18]).square().mean()
    event = fn.binary_cross_entropy_with_logits(pred[..., 18], y[..., 18], reduction="none")
    event_weight = 1 + 4 * y[..., 18]
    weight = mask / mask.sum().clamp_min(1)
    memory = (ce * weight).sum()
    logic = (event * event_weight * weight).sum()
    loss = memory + 4 * tracking + 0.45 * logic + 0.045 * penalty
    accuracy = ((pred[..., :16].argmax(dim=-1) == labels) * weight).sum()
    return loss, torch.stack((loss.detach(), memory.detach(), tracking.detach(),
                             logic.detach(), accuracy.detach()))


def developmental(progress, kind):
    if kind >= 4 or progress < .25:
        return np.zeros(16, dtype="f")
    ramp1 = min(1, (progress - .25) / .31)
    if progress < .625:
        return np.array([0.] * 16 + [np.log(max(ramp1, 1e-6))] * 4, dtype="f")
    ramp2 = min(1, (progress - .625) / .375)
    return np.array([0.] * 20 + [np.log(max(ramp2, 1e-6))] * 4, dtype="f")


def train(seed, kind, examples, order, digest, signature, steps):
    directory = path_for(seed, kind)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / "stage0.json"
    if metadata.exists():
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if record["training_signature"] == signature and record["steps"] == steps:
            if (directory / "stage0.pt").exists() and (directory / "stage0.ftbin").exists():
                print("resume", seed, NAMES[kind], flush=True)
                return
        raise RuntimeError(f"checkpoint configuration changed at {directory}")
    torch.manual_seed(42601 + 123 * seed + kind)
    model = Model(kind).cuda()
    if kind == 3:
        sensory = calibrate(model, examples, seed, TICKS)
        write_json(directory / "sensory_calibration.json", sensory)
        print("nominal sensory calibration", seed, sensory, flush=True)
    lr = torch.as_tensor(INITIAL_LR, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.001,
                                  fused=True, capturable=True)
    x, y, score, _, _ = examples
    fixed_x = torch.empty_like(x[:BATCH])
    fixed_y = torch.empty_like(y[:BATCH])
    fixed_mask = torch.empty_like(score[:BATCH])
    fixed_stats = x.new_zeros(5)
    graph = None
    previous_columns = None
    dev_bias = None
    started = time.monotonic()
    history = []
    for i in range(steps):
        p = i / (steps - 1)
        # Same learning-rate schedule and exactly the same examples for every architecture.
        lr.fill_(INITIAL_LR * (.22 + .78 * (.5 + .5 * np.cos(np.pi * p))))
        selected = order[i]
        fixed_x.copy_(x.index_select(0, selected))
        fixed_y.copy_(y.index_select(0, selected))
        fixed_mask.copy_(score.index_select(0, selected))
        bias = developmental(p, kind)
        columns = len(bias)
        changed = columns != previous_columns
        if changed:
            graph = None
            dev_bias = torch.from_numpy(bias).cuda()
        else:
            dev_bias.copy_(torch.from_numpy(bias))
        previous_columns = columns

        def update():
            optimizer.zero_grad(set_to_none=True)
            pred, penalty = model(fixed_x, columns, dev_bias)
            loss, stats = loss_for(pred, fixed_y, fixed_mask, penalty)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
            optimizer.step()
            fixed_stats.copy_(stats)

        if changed or i < 3 or (kind < 4 and
                (i in (int(np.ceil((steps-1)*.25))+1, int(np.ceil((steps-1)*.625))+1))):
            update()
        elif graph is None:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                update()
            graph.replay()
        else:
            graph.replay()
        if (i + 1) % 80 == 0 or i + 1 == steps:
            vals = fixed_stats.cpu().tolist()
            record = dict(step=i+1, columns=columns, loss=vals[0], memory_loss=vals[1],
                          tracking_mse=vals[2], event_loss=vals[3], memory_accuracy=vals[4],
                          seconds=round(time.monotonic() - started, 2))
            history.append(record)
            print(f"seed {seed} {NAMES[kind]} {record}", flush=True)
    model.cpu().eval()
    checkpoint = directory / "stage0.pt"
    torch.save(model.state_dict(), checkpoint.with_suffix(".pt.partial"))
    checkpoint.with_suffix(".pt.partial").replace(checkpoint)
    checkpoint = directory / "stage0.ftbin"
    export_ftbin(model, checkpoint.with_suffix(".ftbin.partial"))
    checkpoint.with_suffix(".ftbin.partial").replace(checkpoint)
    write_json(metadata, dict(seed=seed, kind=kind, steps=steps, batch=BATCH, ticks=TICKS,
                              distinct_sequences=CORPUS, data_sha256=digest, history=history,
                              training_signature=signature, device=torch.cuda.get_device_name(),
                              torch=torch.__version__, elapsed=time.monotonic() - started))
    del graph
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--kinds", nargs="+", type=int, default=[*KINDS, REF])
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    if not torch.cuda.is_available() or "N1X" not in torch.cuda.get_device_name():
        raise RuntimeError("the requested N1X GPU is unavailable")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    signature = experiment_signature()
    for seed in args.seeds:
        data = corpus(seed)
        hashed = hashlib.sha256()
        arrays = (data.x, data.y, data.score, data.write, data.key)
        for array in arrays:
            hashed.update(array.tobytes())
        examples = tuple(torch.as_tensor(a, device="cuda") for a in arrays)
        digest = hashed.hexdigest()
        del data
        order = batch_schedule(seed, args.steps)
        for kind in args.kinds:
            train(seed, kind, examples, order, digest, signature, args.steps)


if __name__ == "__main__":
    main()


