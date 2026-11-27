"""Nominal Stage-0, with identical corpora, schedules, and losses across models."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from arch_select_v2_model import Model as Baseline, export_ftbin as export_baseline
from arch_select_v2_train import BATCH, CORPUS, INITIAL_LR, STEPS, TICKS, batch_schedule, developmental
from arch_select_v3_front import candidate_features, clean
from arch_select_v3_tasks import generate

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "arch_select_v3"
NAMES = {3: "PredDelta-v3", 0: "C1_DevGrow_Vector", 4: "B1_StaticSparse",
         5: "B2_BlindGated_MambaSSM", 6: "B3_CausalTransformer", 7: "B3_LongWin_512"}
PROTOCOLS = {"A": (3, 0, 4, 5, 6, 7), "B": (3, 5, 6)}


def path_for(protocol, seed, kind):
    return RUN / protocol / f"seed{seed}" / NAMES[kind]


def write_json(path, payload):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    partial.replace(path)


def digest_for(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(np.ascontiguousarray(a).tobytes())
    return digest.hexdigest()


def signature(kind):
    common = ["arch_select_v3_train.py", "arch_select_v3_tasks.py", "arch_select_v3_front.py",
              "arch_select_v2_train.py", "arch_select_v2_model.py"]
    if kind == 3:
        common.append("arch_select_v3_model.py")
    return hashlib.sha256(b"".join((HERE / name).read_bytes() for name in common)).hexdigest()


class TaskModel(nn.Module):
    def __init__(self, kind, auxiliary):
        super().__init__()
        if kind == 3:
            from arch_select_v3_model import PredDelta
            self.model = PredDelta()
        else:
            self.model = Baseline(kind)
        self.kind = kind
        self.auxiliary = nn.Linear(19, 9) if auxiliary else None

    def forward(self, data, columns, bias):
        if self.kind == 3:
            output = self.model(*data, columns, bias)
        else:
            output, _ = self.model(data[0], columns, bias)
        return output, None if self.auxiliary is None else self.auxiliary(output)


def objective(output, target, query, aux, key=None, write=None):
    label = target[..., :16].argmax(-1)
    memory = fn.cross_entropy(output[..., :16].transpose(1, 2), label, reduction="none")
    event = fn.binary_cross_entropy_with_logits(output[..., 18], target[..., 18], reduction="none")
    tracking = (output[..., 16:18] - target[..., 16:18]).square().mean()
    weight = query / query.sum().clamp_min(1)
    task = (memory*weight).sum() + 4*tracking + .45*(event*(1+4*target[..., 18])*weight).sum()
    auxiliary = output.new_zeros(())
    if aux is not None:
        auxiliary = (fn.cross_entropy(aux[..., :8].transpose(1, 2), key)
                     + fn.binary_cross_entropy_with_logits(aux[..., 8], write))
    loss = task + .25*auxiliary
    accuracy = ((output[..., :16].argmax(-1) == label)*weight).sum()
    return loss, torch.stack((loss.detach(), task.detach(), auxiliary.detach(),
                             tracking.detach(), accuracy.detach()))


def train(protocol, seed, kind, arrays, extras, order, provenance, steps):
    directory = path_for(protocol, seed, kind)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / "stage0.json"
    source = signature(kind)
    if metadata.exists():
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if (record["source_sha256"], record["steps"]) != (source, steps):
            raise RuntimeError(f"checkpoint configuration changed at {directory}")
        if all((directory / name).is_file() for name in ("stage0.pt", "stage0.ftbin")):
            print("resume", protocol, seed, NAMES[kind], flush=True)
            return
    torch.manual_seed(42601 + 123*seed + kind)
    model = TaskModel(kind, protocol == "A").cuda()
    lr = torch.as_tensor(INITIAL_LR, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.001,
                                  fused=True, capturable=True)
    x, y, query = arrays[:3]
    labels = arrays[3:] if protocol == "A" else ()
    inputs = (x, *extras) if kind == 3 else (x,)
    fixed = [torch.empty_like(a[:BATCH]) for a in (*inputs, y, query, *labels)]
    feature_count = len(inputs)
    stats = x.new_zeros(5)
    graph = None
    prior = 0
    history = []
    start = time.monotonic()
    for i in range(steps):
        progress = i / max(1, steps-1)
        lr.fill_(INITIAL_LR*(.22 + .78*(.5+.5*np.cos(np.pi*progress))))
        for destination, array in zip(fixed, (*inputs, y, query, *labels)):
            destination.copy_(array.index_select(0, order[i]))
        bias = developmental(progress, kind)
        columns = len(bias)
        changed = columns != prior
        if changed:
            graph = None
            dev_bias = torch.from_numpy(bias).cuda()
        else:
            dev_bias.copy_(torch.from_numpy(bias))
        prior = columns

        def update():
            optimizer.zero_grad(set_to_none=True)
            output, aux = model(fixed[:feature_count], columns, dev_bias)
            loss, values = objective(output, *fixed[feature_count:feature_count+2],
                                     aux, *fixed[feature_count+2:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
            optimizer.step()
            stats.copy_(values)

        if changed or i < 3:
            update()
        elif graph is None:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                update()
            graph.replay()
        else:
            graph.replay()
        if (i+1) % 80 == 0 or i+1 == steps:
            values = stats.cpu().tolist()
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite Stage-0 loss for {protocol}/{seed}/{kind}")
            row = dict(step=i+1, columns=columns, loss=values[0], query_tracking_event=values[1],
                       auxiliary=values[2], tracking_mse=values[3], accuracy=values[4],
                       seconds=round(time.monotonic()-start, 2))
            history.append(row)
            print(protocol, seed, NAMES[kind], row, flush=True)
    model.cpu().eval()
    destination = directory / "stage0.pt"
    torch.save(model.state_dict(), destination.with_suffix(".pt.partial"))
    destination.with_suffix(".pt.partial").replace(destination)
    if kind == 3:
        from arch_select_v3_model import export
    else:
        export = export_baseline
    destination = directory / "stage0.ftbin"
    export(model.model, destination.with_suffix(".ftbin.partial"))
    destination.with_suffix(".ftbin.partial").replace(destination)
    write_json(metadata, dict(protocol=protocol, seed=seed, kind=kind, steps=steps, batch=BATCH,
                              ticks=TICKS, corpus=CORPUS, labels=list(("key", "write") if labels else ()),
                              source_sha256=source, history=history, **provenance,
                              gpu=torch.cuda.get_device_name(), torch=torch.__version__))
    del graph
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    parser.add_argument("--kinds", nargs="+", type=int, choices=NAMES)
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    if not torch.cuda.is_available() or "N1X" not in torch.cuda.get_device_name():
        raise RuntimeError("local N1X CUDA is required")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for seed in args.seeds:
        data = generate(16233+seed, CORPUS, TICKS, anchor=True, ood=False)
        assert not data.impulse.any() and not data.freeze.any()
        x, keep = clean(data.x)
        order = batch_schedule(seed, args.steps)
        provenance = dict(task_sha256=digest_for(data.x, data.y, data.score),
                          schedule_sha256=digest_for(order.cpu().numpy()),
                          nominal_dropout=float(data.dropout.mean()), ood_training_ticks=0)
        extras = ()
        if args.kinds is None or 3 in args.kinds:
            extras = tuple(torch.as_tensor(a, device="cuda") for a in candidate_features(x, keep))
        inputs = tuple(torch.as_tensor(a, device="cuda") for a in (x, data.y, data.score))
        for protocol in args.protocols:
            arrays = inputs
            metadata = dict(provenance)
            if protocol == "A":
                arrays += (torch.as_tensor(data.key, device="cuda"),
                           torch.as_tensor(data.write, device="cuda", dtype=torch.float32))
                metadata["aux_sha256"] = digest_for(data.key, data.write)
            for kind in PROTOCOLS[protocol]:
                if args.kinds is None or kind in args.kinds:
                    train(protocol, seed, kind, arrays, extras, order, metadata, args.steps)


if __name__ == "__main__":
    main()
