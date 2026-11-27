"""Compare graph replay and eager probing with the training route noise enabled."""

from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from internal_rewire import attach_rewire
from internal_rewire_twocue import BackwardGraph, backward, build_optdigits_freetopo, cue_groups, prepare


def main():
    torch.manual_seed(91273)
    model = build_optdigits_freetopo(5, 4, 12).cuda()
    decoder = nn.Linear(192, 8).cuda()
    ctl = attach_rewire(model, arm="gradient", seed=91273, degree=4)
    parameters = [*model.parameters(), *decoder.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=0.002, fused=True)
    rng = torch.Generator().manual_seed(125)
    observed_wakes = []
    base_route = model._route

    def record_route(*args, **kwargs):
        result = base_route(*args, **kwargs)
        observed_wakes.append(result[1])
        return result

    model._route = record_route
    graph = None
    for step in range(1, 5):
        x, y = cue_groups(4, 8, rng)
        inputs = (*prepare(x, "cuda"), y.cuda().flatten(0, 1))
        initial_rng = torch.cuda.get_rng_state()
        route_count = len(inputs[0]) + 1
        if graph is None:
            graph = BackwardGraph(model, decoder, inputs, parameters, optimizer)
            graph_wakes = observed_wakes[-route_count:]
            assert torch.equal(initial_rng, torch.cuda.get_rng_state())
        graph_loss = graph.replay(inputs, parameters).clone()
        graph_grads = [p.grad.clone() if p.grad is not None else None for p in parameters]
        graph_rng = torch.cuda.get_rng_state()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.set_rng_state(initial_rng)
        with ctl.capture_gradients(step, 2):
            eager_loss = backward(model, decoder, *inputs)
        eager_wakes = observed_wakes[-route_count:]
        assert all(torch.equal(a, b) for a, b in zip(graph_wakes, eager_wakes, strict=True))
        assert torch.equal(graph_rng, torch.cuda.get_rng_state())
        torch.testing.assert_close(graph_loss, eager_loss, rtol=0, atol=0)
        maximum_gradient_delta = 0.0
        for expected, parameter in zip(graph_grads, parameters, strict=True):
            if expected is None:
                assert parameter.grad is None
            else:
                maximum_gradient_delta = max(maximum_gradient_delta, (expected - parameter.grad).abs().max().item())
        assert maximum_gradient_delta == 0.0
        optimizer.step()
        if step % 2 == 0:
            assert ctl.maybe_rewire(optimizer, step, 2) == 192
        print(f"Step {step}: hard routes and RNG match, loss and gradient deltas 0")


if __name__ == "__main__":
    main()
