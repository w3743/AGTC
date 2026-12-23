"""Complete-model parameter budgets, analytic MACs and offline CPU timings."""
import argparse
import importlib.metadata as metadata
import platform
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from common import cache_write, configure
from control import Arena, FAMILIES, policy_for, select_archived_sources
from models import AttentionBlock, AxiomBlock, parameters
from sequence import MambaBlock, Sequence
from vision import FAMILIES as IMAGES, Vision


def latency(call, warmup=12, samples=80):
    with torch.inference_mode():
        for _ in range(warmup):
            call()
        times = []
        for _ in range(samples):
            start = time.perf_counter_ns()
            call()
            times.append((time.perf_counter_ns() - start) / 1000)
    return dict(median_us=float(np.median(times)), p95_us=float(np.quantile(times, .95)),
                samples=samples, warmup=warmup)


def counted_macs(model, x, query=None):
    total, hooks = [0], []

    def linear(module, _args, out):
        total[0] += out.numel() * module.in_features

    def convolution(module, _args, out):
        total[0] += out.numel() * np.prod(module.kernel_size).item() * module.in_channels // module.groups

    def axiom(module, args, _out):
        total[0] += args[0].shape[1] * (3 * module.heads * module.dim**2 +
                                       (4*module.width if module.conv is not None else 0))

    def attention(module, args, _out):
        length = args[0].shape[1]
        pairs = length * (length+1) // 2 if module.causal else length**2
        total[0] += 2 * module.width * pairs

    def gru(module, args, _out):
        length = args[0].shape[1]
        widths = [module.input_size] + [module.hidden_size] * (module.num_layers - 1)
        total[0] += length * sum(3 * module.hidden_size * (i + module.hidden_size) for i in widths)

    def mamba(module, args, _out):
        total[0] += args[0].shape[1] * 2 * module.log_a.numel()

    kinds = {nn.Linear: linear, nn.Conv1d: convolution, nn.Conv2d: convolution,
             AxiomBlock: axiom, AttentionBlock: attention, nn.GRU: gru, MambaBlock: mamba}
    for module in model.modules():
        if type(module) in kinds:
            hooks.append(module.register_forward_hook(kinds[type(module)]))
    with torch.inference_mode():
        if query is None:
            model(x)
        else:
            model(x, query)
    for hook in hooks:
        hook.remove()
    return int(total[0])


def run(args):
    configure(2026, "cpu", 1)
    select_archived_sources()
    output = dict(python=platform.python_version(), torch=torch.__version__, platform=platform.platform(),
                  cpu=platform.machine(), threads=torch.get_num_threads(), timing="steady state; batch 1",
                  versions={p: metadata.version(p) for p in ("gymnasium", "popgym", "torchvision", "triton")},
                  control={}, sequence={}, vision={})
    lengths = {"mqar128": 128, "mqar256": 256, "psmnist": 784}
    for case, length in lengths.items():
        task = "mqar" if case.startswith("mqar") else case
        output["sequence"][case] = {}
        for family in FAMILIES:
            model = Sequence(family, task).eval()
            x = torch.zeros(1, length, dtype=torch.long if task == "mqar" else torch.float32)
            query = torch.arange(length // 8)[None] if task == "mqar" else None
            row = dict(parameters=parameters(model), effective_macs=counted_macs(model, x, query))
            if args.timing:
                row.update(latency(lambda: model(x, query), 2, 12))
            output["sequence"][case][family] = row
    for task in ("bipedal", "lunar", "repeat"):
        output["control"][task] = {}
        for family in (*FAMILIES, "OmniTopo") if task != "bipedal" else FAMILIES:
            model = policy_for(task, family).eval()
            arena = Arena(task)
            x = torch.from_numpy(arena.reset(15100)[0])[None, None]
            arena.close()
            state = model.initial(1, "cpu")
            cut = torch.zeros(1, 1, dtype=torch.bool)
            row = dict(parameters=parameters(model), effective_macs=int(model.macs()),
                       state_bytes=sum(t.numel() * t.element_size() for t in state))
            if args.timing:
                def run_tick():
                    nonlocal state
                    _, _, state, _ = model(x, cut, state)
                row.update(latency(run_tick))
            output["control"][task][family] = row
    for family in IMAGES:
        model = Vision(family).eval()
        x = torch.zeros(1, 3, 32, 32)
        row = dict(parameters=parameters(model), effective_macs=counted_macs(model, x))
        if args.timing:
            row.update(latency(lambda: model(x), 5, 25))
        output["vision"][family] = row
    for group in (output["sequence"], output["control"], {"cifar": output["vision"]}):
        for task, families in group.items():
            target = families["AxiomNet"]["parameters"]
            for family, row in families.items():
                row["vs_axiom_fraction"] = row["parameters"] / target - 1
                row["match"] = abs(row["vs_axiom_fraction"]) <= .1
    cache_write(args.output, output)
    for section in ("sequence", "control", "vision"):
        print(section, output[section], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/axiomnet_v1/cost_audit.json"))
    parser.add_argument("--timing", action="store_true")
    run(parser.parse_args())
