"""Audit exact jumps, sparse/stream parity, causal resets and host latency."""

import argparse
import copy
import os
import platform
import time

import numpy as np
import torch

import public_benchmark as public
from clean_evaluate import trajectory
from clean_run import configure, ppo_terms
from v2_eval import Evaluator, flight
from v2_forward import Bank, FlightRouting, PARAMETERS, ResidualCurve, features
from v2_model import CAPACITY, Economy, FAN_IN
from v2_run import FIXED, HERE, RAW, SEEDS, V2, case_path, load, make_policy, read, require_pilots
from v2_sparse import SparseStep
from v2_tour import load_tour


@torch.inference_mode()
def jumps(model):
    model = copy.deepcopy(model).eval()
    device = model.drive.device
    obs = torch.randn(3, 13, model.obs, device=device)
    reset = torch.rand(3, 13, device=device) < .15
    state = model.initial(3, device)
    state[0].normal_()
    a = model(obs, reset, state)
    child = int((~model.alive).nonzero()[0])
    model.split(0, child, torch.Generator().manual_seed(11))
    b = model(obs, reset, state)
    row, slot = (~model.mask[0]).nonzero()[0].tolist()
    assert model.edge_weight[0, row, slot].item() == 0.
    model.mask[0, row, slot] = True
    c = model(obs, reset, state)
    split = [float((x - y).abs().max()) for x, y in zip((*a[:2], a[2][0]), (*b[:2], b[2][0]))]
    grow = [float((x - y).abs().max()) for x, y in zip((*b[:2], b[2][0]), (*c[:2], c[2][0]))]
    assert split == grow == [0., 0., 0.]
    return dict(mitosis=split, regrowth=grow)


def gradient():
    model = make_policy("lunar")
    c = model.limit
    w = (model.edge_weight[:c].detach() * model.mask[:c]).requires_grad_()
    obs, cut = torch.randn(4, 9, model.obs), torch.zeros(4, 9, dtype=torch.bool)
    state = model.initial(4, "cpu")
    state[0].normal_()
    shapes = obs.shape[:2]
    acts, old, adv, target = torch.randint(model.actions, shapes), torch.full(shapes, -1.4), torch.randn(shapes), torch.randn(shapes)
    def loss(weights):
        a, b, _ = model(obs, cut, state, probe=weights)
        return ppo_terms(a, b, acts, old, adv, target)[0]
    dx = torch.autograd.grad(loss(w), w)[0]
    idx = int((dx.abs() * ~model.mask[:c]).argmax())
    with torch.no_grad():
        down, up = w.clone(), w.clone()
        down.flatten()[idx] -= .002
        up.flatten()[idx] += .002
        finite = float((loss(up) - loss(down)) / .004)
    d = float(dx.flatten()[idx])
    assert abs(d) > 1e-6 and abs(finite - d) < 8e-5
    before = model.mask.clone()
    eco = Economy(CAPACITY, 0)
    eco.rewire(model, 32, dx.numpy())
    for event in eco.events:
        col = event["column"]
        for row, slot, magnitude in event["grown"]:
            assert not before[col, row, slot]
            assert magnitude == float(dx[col, row][~before[col, row]].abs().max())
            assert model.edge_weight[col, row, slot] == 0.
    assert (model.mask[model.alive].sum(-1) == FAN_IN).all()
    return dict(masked_ppo_gradient=d, finite_difference=finite, rigl_events=len(eco.events))


def causal():
    curve = ResidualCurve()
    curve.banks[1] = Bank(np.zeros(1), 0, 0)
    curve.predictors[1] = curve.predictors[0].copy()
    # Identical observations with different commands must be scored by the
    # corresponding action-conditioned prediction once the next state arrives.
    curve.predictors[0].first.fill(0.)
    curve.predictors[1].first.fill(0.)
    curve.predictors[1].first[8, 0] = 1.
    curve.predictors[1].last[0, -1] = 1.
    route = FlightRouting(curve, 2)
    obs = np.zeros((2, 8), np.float32)
    cut = np.ones(2, bool)
    initial = route(obs, cut)
    assert initial[:, -1].tolist() == [0., 0.]
    seq = []
    for _ in range(12):
        route.commanded[:] = [0, 1]
        p = curve.predictors[1]
        obs[:, :6] += p.delta(obs, features(obs, route.commanded))
        trial = route(obs, ~cut, commit=False)
        phases = route.count.copy()
        actual = route(obs, ~cut)
        np.testing.assert_array_equal(trial, actual)
        np.testing.assert_array_equal(route.count, phases + 1)
        seq.append(actual[:, -1].astype(int).tolist())
    assert seq[6] == [0, 0] and seq[-1] == [0, 1]
    assert route(obs, cut)[:, -1].tolist() == [0., 0.] and not route.ema.any()
    assert sum(w.size for w in curve.predictors[1].weights()) == PARAMETERS
    return dict(first_route=[0, 0], post_warmup_route=seq[-1], reset=True, lookup_parameters=PARAMETERS)


def track_inputs():
    env = public.make_env("lunar")
    encoding = public.Observation(env.observation_space)
    try:
        tracks = [trajectory(env, encoding, seed, random_offset=29) for seed in range(94_000_000, 94_000_032)]
    finally:
        env.close()
    data = [(torch.from_numpy(x.copy())[None, None], torch.tensor([[i == 0]]))
            for track in tracks for i, x in enumerate(track)]
    return data


@torch.inference_mode()
def measure(model, data, cpu_device=True):
    device = model.drive.device
    obs = torch.cat([x for x, _ in data[:144]], dim=1).reshape(3, 48, -1).to(device)
    cut = torch.cat([c for _, c in data[:144]], dim=1).reshape(3, 48).to(device)
    ref = model(obs, cut, model.initial(3, device))
    state, a, b = model.initial(3, device), [], []
    for tick in range(obs.shape[1]):
        logits, value, state = model(obs[:, tick:tick+1], cut[:, tick:tick+1], state)
        a.append(logits)
        b.append(value)
    diff = [float((ref[0] - torch.cat(a, 1)).abs().max()), float((ref[1] - torch.cat(b, 1)).abs().max()),
            float((ref[2][0] - state[0]).abs().max())]
    assert max(diff) < (3e-3 if not cpu_device else 2e-5), diff
    if not cpu_device:
        return dict(sequence_stream=diff)
    sparse = SparseStep(model)
    state_p = model.initial(1, device)
    state_s = sparse.initial(1, device)
    routes, error = [], np.zeros(3)
    for x, c in data:
        ap, bp, state_p, r = model(x, c, state_p, diagnostics=True)
        a, b, state_s = sparse(x, c, state_s)
        routes.append(r[0, 0].numpy())
        error = np.maximum(error, [float(abs(ap - a).max()), float(abs(bp - b).max()),
                                   float(abs(state_p[0] - state_s[0]).max())])
    assert max(error) < 2e-4, error
    latencies = {}
    for name, call in (("torch_packed", model), ("numpy_sparse", sparse)):
        timings = []
        for _ in range(3):
            state = call.initial(1, "cpu")
            for i, (x, c) in enumerate(data):
                at = time.perf_counter_ns()
                _, _, state = call(x, c, state)
                if i >= 100:
                    timings.append((time.perf_counter_ns() - at) / 1000)
        latencies[name] = dict(samples=len(timings), p50=float(np.quantile(timings, .5)),
                               p95=float(np.quantile(timings, .95)), p99=float(np.quantile(timings, .99)))
    return dict(sequence_stream=diff, sparse_packed=error.tolist(), cpu_us=latencies,
                cost=model.cost(), macs=model.macs(np.asarray(routes)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    configure()
    torch.manual_seed(1471)
    model = make_policy("lunar")
    data = track_inputs()
    verified = dict(host=platform.platform(), processor=platform.processor(),
                    cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
                    comparisons=["actor", "critic", "state"],
                    jumps_cpu=jumps(model), gradient=gradient(), causal=causal())
    if torch.cuda.is_available():
        verified["jumps_cuda"] = jumps(copy.deepcopy(model).cuda())
    if not args.checks_only:
        require_pilots()
        verified["cost_cases"] = {}
        for family in (V2, FIXED):
            rows = []
            for seed in SEEDS:
                trained = load("lunar", seed, family)[0]
                row = measure(trained, data)
                if torch.cuda.is_available():
                    row["cuda_sequence_stream"] = measure(copy.deepcopy(trained).cuda(), data, False)["sequence_stream"]
                rows.append(row)
            verified["cost_cases"][family] = rows
        verified["frozen_return_bank_ticks"] = []
        for seed in SEEDS:
            model, curve = load_tour(seed)
            expected = read(case_path("lunar", seed) / "tour.json")["returned"]
            rows = []
            for regime, saved in enumerate(expected):
                evaluator = Evaluator(model, curve)
                score = flight(model, seed, regime, evaluator=evaluator)
                assert np.array_equal(score["returns"], saved["returns"])
                rows.append(evaluator.bank_ticks.tolist())
            verified["frozen_return_bank_ticks"].append(rows)
    target = RAW / "verification-smoke.json" if args.checks_only else HERE / "verification.json"
    public.write_json(target, verified)
    print(verified, flush=True)


if __name__ == "__main__":
    main()
