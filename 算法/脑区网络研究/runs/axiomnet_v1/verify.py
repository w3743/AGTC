"""Parity, contraction, parameter accounting and batch-one host timing."""
import argparse
import json
import platform
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

from common import cache_write, configure
from models import AxiomBlock, parameters


def checks(device):
    configure(2026, device, 1)
    rows = []
    for dim, conv in ((16, True), (13, True), (16, False)):
        block = AxiomBlock(dim * 4, 4, conv=conv).to(device)
        # Exercise both learned gate paths and reuse live nonzero state.
        with torch.no_grad():
            block.surprise.uniform_(-.4, .4)
        x = torch.randn(3, 97, dim * 4, device=device)
        reset = torch.rand(3, 97, device=device) < .07
        with torch.no_grad():
            out, after, traces = block(x, reset=reset, trace=True)
            state, ys, ts = None, [], []
            for xt, cut in zip(x.unbind(1), reset.unbind(1)):
                y, state, trace = block.step(xt, state, cut, trace=True)
                ys.append(y)
                ts.append(trace)
            diff = (torch.stack(ys, 1) - out).abs().max().item()
            state_diff = max((a - b).abs().max().item() for a, b in zip(after, state) if a.numel())
            trace_diff = (torch.stack(ts, 1) - traces).abs().max().item()
        assert max(diff, state_diff, trace_diff) < 1e-5, (diff, state_diff, trace_diff)
        row = dict(head_dim=dim, conv=conv, max_diff=diff, state_diff=state_diff, trace_diff=trace_diff)
        if device == "cuda":
            state = tuple(torch.randn_like(t).requires_grad_() for t in block.initial(3, device))
            vector = x.requires_grad_()
            params = tuple(block.parameters())
            z, last, _ = block(vector, state, reset)
            grads = torch.autograd.grad(z.square().mean() + last[0].square().mean(),
                                        (vector, *state, *params), allow_unused=True)
            block.fused = False
            eager, last, _ = block(vector, state, reset)
            expected = torch.autograd.grad(eager.square().mean() + last[0].square().mean(),
                                           (vector, *state, *params), allow_unused=True)
            row["fused_forward_error"] = (z - eager).abs().max().item()
            row["fused_gradient_error"] = max((a - b).abs().max().item()
                                              for a, b in zip(grads, expected) if a is not None)
            assert max(row["fused_forward_error"], row["fused_gradient_error"]) < 1e-5, row
        rows.append(row)
    key = F.normalize(torch.randn(64, 16, device=device), dim=-1)
    beta = torch.rand(64, 1, 1, device=device)
    alpha = torch.rand(64, 1, 1, device=device)
    update = torch.eye(16, device=device) - beta * key[:, :, None] * key[:, None, :]
    norm = torch.linalg.matrix_norm(update.double().cpu(), ord=2)
    retained = torch.linalg.matrix_norm((alpha * update).double().cpu(), ord=2)
    assert norm.max().item() <= 1 + 1e-6
    assert (retained - alpha.flatten().cpu()).max().item() < 1e-6
    return dict(device=device, torch=torch.__version__, parity=rows,
                max_transition_norm=norm.max().item(),
                max_retained_norm_minus_alpha=(retained - alpha.flatten().cpu()).max().item())


def mamba_checks():
    from mamba_scan import scan

    configure(50653, "cuda", 1)
    rows = []
    for batch, length, width in ((2, 73, 9), (8, 784, 136)):
        z = torch.randn(batch, length, width, device="cuda")
        dt = torch.rand_like(z) * .09 + .001
        a = -torch.rand(width, 16, device="cuda") * 12
        b = torch.randn(batch, length, 16, device="cuda") * .1
        c = torch.randn_like(b) * .1
        inputs = tuple(x.requires_grad_() for x in (z, dt, a, b, c))
        state = torch.zeros(batch, width, 16, device="cuda")
        output = []
        for t in range(length):
            state = (dt[:, t, :, None] * a).exp() * state + (dt[:, t] * z[:, t])[..., None] * b[:, t, None]
            output.append((state * c[:, t, None]).sum(-1))
        expected = torch.stack(output, 1)
        gradient = torch.randn_like(expected) / 1000
        expected_grads = torch.autograd.grad((expected * gradient).sum(), inputs)
        actual = scan(*inputs)
        actual_grads = torch.autograd.grad((actual * gradient).sum(), inputs)
        diff = (actual - expected).abs().max().item()
        grad_diff = max((actual - expected).abs().max().item() for actual, expected in zip(actual_grads, expected_grads))
        assert max(diff, grad_diff) < 1e-5, (diff, grad_diff)
        rows.append(dict(batch=batch, length=length, width=width, max_forward=diff, max_gradient=grad_diff))
    return dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), parity=rows)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mamba", action="store_true")
    args = parser.parse_args()
    result = mamba_checks() if args.mamba else checks(args.device)
    print(json.dumps(result, indent=2), flush=True)
    if args.output:
        cache_write(args.output, result)
