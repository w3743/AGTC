"""Check sequence/stream parity, Entmax gradients and the v2 lifetime formulas."""

import numpy as np
import torch

from public_benchmark import ROOT, TASKS, Observation, make_env, model_for, write_json
from public_benchmark_models import MODELS, entmax15, predcode
from public_benchmark_tour import Bank, MemoryCurve, S_CONS


@torch.inference_mode()
def sequence_parity():
    results = {}
    for task in TASKS:
        env = make_env(task)
        encoding = Observation(env.observation_space)
        obs = torch.randn(2, 73, len(encoding.continuous))
        reset = torch.zeros(2, 73, dtype=torch.bool)
        reset[:, 0] = True
        reset[0, 45] = reset[1, 71] = True
        results[task] = {}
        for family in MODELS:
            model = model_for(family, task, env, encoding).eval()
            logits, values, _ = model(obs, reset, model.initial(2, "cpu"))
            state = model.initial(2, "cpu")
            one_logits, one_values = [], []
            for j in range(obs.shape[1]):
                a, v, state = model(obs[:, j:j + 1], reset[:, j:j + 1], state)
                one_logits.append(a)
                one_values.append(v)
            error = max((torch.cat(one_logits, 1) - logits).abs().max().item(),
                        (torch.cat(one_values, 1) - values).abs().max().item())
            assert error < 3e-6, (task, family, error)
            results[task][family] = error
        env.close()
    return results


def lifecycle():
    curve = MemoryCurve()
    curve.banks[0] = Bank(np.array([0.]), 0, 0, S_CONS, frozen=True)
    curve.banks[1] = Bank(np.array([10.]), 0, 0, S_CONS, age=108_000, frozen=True)
    curve.scale = np.array([1.])
    curve.open = None
    curve.tick(np.array([[0.]]))
    assert curve.banks[1] is None and curve.events[-1][1] == "natural_death"
    curve.banks[1] = Bank(np.array([10.]), 0, 1, S_CONS, age=100_000, frozen=True)
    for _ in range(15):
        curve.tick(np.array([[10.]]))
    assert curve.events[-1][1] == "natural_death"
    curve.tick(np.array([[10.]]))
    assert curve.events[-1][1] == "spacing"
    boosted = float(curve.banks[1].stability)
    assert np.isclose(boosted, 40698.9765625)
    return dict(consolidated_death_idle_tick=108001, boosted_stability=boosted)


def input_ownership():
    obs = torch.tensor([[.2, -.3]])
    expected = obs.clone()
    reset = torch.tensor([True])
    continuous = torch.tensor([True, True])
    _, state = predcode(obs, reset, (torch.zeros_like(obs),) * 5, continuous)
    obs.copy_(torch.tensor([[.4, -.1]]))
    assert torch.equal(state[3], expected)
    _, state = predcode(obs, ~reset, state, continuous)
    assert torch.equal(state[4], torch.zeros_like(obs))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    parity = sequence_parity()
    scores = torch.randn(3, 15, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(entmax15, (scores,))
    assert torch.allclose(entmax15(scores).sum(-1), torch.ones(3, dtype=scores.dtype))
    assert entmax15(torch.tensor([[13., 0., -13.]])).tolist() == [[1., 0., 0.]]
    input_ownership()
    result = dict(cpu_stream_sequence_max_error=parity, entmax_float64_gradcheck=True,
                  predcode_input_buffer_ownership=True, lifecycle=lifecycle())
    write_json(ROOT / "verification.json", result)
    print(result)


if __name__ == "__main__":
    main()
