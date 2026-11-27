"""Batch replay and artifact helpers for the two offline GPU studies."""

import hashlib
import json
import time
from pathlib import Path

import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


class BackwardReplay:
    """Capture forward/backward at fixed shapes, using the live parameter storage."""

    def __init__(self, loss_fn, args, parameters, optimizer):
        self.inputs = tuple(item.clone() for item in args)
        self.parameters = tuple(parameters)
        rng = torch.cuda.get_rng_state()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                loss_fn(*self.inputs).backward()
        torch.cuda.current_stream().wait_stream(stream)
        optimizer.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss = loss_fn(*self.inputs)
            self.loss.backward()
        self.gradients = tuple(parameter.grad for parameter in self.parameters)
        torch.cuda.set_rng_state(rng)

    def run(self, args):
        for static, live in zip(self.inputs, args, strict=True):
            static.copy_(live)
        self.graph.replay()
        for parameter, gradient in zip(self.parameters, self.gradients, strict=True):
            parameter.grad = gradient
        return self.loss.detach()
