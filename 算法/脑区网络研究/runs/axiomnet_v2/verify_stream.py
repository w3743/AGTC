"""Verify MuJoCo rollout graph replay against the unchanged policy call."""
import torch

from protocol import CACHE, make_model, require_n1x
from common import cache_write
from models_v2 import CANDIDATES
from stream_v2 import capture_policy_steps
from task_models import TASKS, choose_width
from train import set_seed


def verify(family, name, batch):
    task = TASKS[name]
    model = make_model(task, family, choose_width(task, "AxiomNet")).cuda()
    eager = model.forward
    capture_policy_steps(model)
    with torch.no_grad():
        forecast = baseline = None
        errors = []
        for i in range(8):
            data = torch.randn(batch, 1, task.inputs, device="cuda")
            cut = torch.rand(batch, 1, device="cuda") < .2
            if i == 4:
                model.actor.bias.add_(0.01)
            a, u, forecast = model(data, forecast, cut, cache=True)
            b, v, baseline = eager(data, baseline, cut, cache=True)
            errors.extend(float((x - y).abs().max()) for x, y in zip((a, u, *forecast), (b, v, *baseline)))
    if max(errors) != 0:
        raise AssertionError(f"Graph changed policy output: {family} {name} {batch} {max(errors)}")
    return {"steps": 8, "batch": batch, "max_abs": max(errors), "bitwise": True}


def main():
    require_n1x()
    set_seed(4813)
    torch.set_float32_matmul_precision("highest")
    audit = {f"{f}/{name}": verify(f, name, batch) for f in CANDIDATES
             for name, batch in (("Hopper-v5", 50), ("Walker2d-v5", 32))}
    cache_write(CACHE / "policy_graph_audit.json", audit)
    print(audit, flush=True)


if __name__ == "__main__":
    main()
