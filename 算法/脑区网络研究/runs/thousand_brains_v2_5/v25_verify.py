"""Check zero jumps, specialist isolation, action calibration and host inference."""

import argparse
import copy
import os
import platform
import time

import numpy as np
import torch

import public_benchmark as public
from clean_run import configure, ppo_terms
from public_benchmark_tour import Bank
from v2_verify import jumps, measure, track_inputs
from v25_eval import Evaluator, flight
from v25_forward import FlightRouting, PARAMETERS, ResidualCurve, action_distances, features
from v25_model import Economy, FAN_IN
from v25_run import FIXED, HERE, RAW, SEEDS, V2, load, make_policy
from v25_tour import extend, load_tour, slots


def gradient():
    model = make_policy("lunar")
    limit = model.limit
    weights = (model.edge_weight[:limit].detach() * model.mask[:limit]).requires_grad_()
    obs, cut = torch.randn(4, 9, model.obs), torch.zeros(4, 9, dtype=torch.bool)
    state = model.initial(4, "cpu")
    state[0].normal_()
    shape = obs.shape[:2]
    action = torch.randint(model.actions, shape)
    old, adv, target = torch.full(shape, -1.4), torch.randn(shape), torch.randn(shape)

    def loss(probe):
        logits, value, _ = model(obs, cut, state, probe=probe)
        return ppo_terms(logits, value, action, old, adv, target)[0]

    derivative = torch.autograd.grad(loss(weights), weights)[0]
    idx = int((derivative.abs() * ~model.mask[:limit]).argmax())
    with torch.no_grad():
        down, up = weights.clone(), weights.clone()
        down.flatten()[idx] -= .002
        up.flatten()[idx] += .002
        finite = float((loss(up) - loss(down)) / .004)
    analytical = float(derivative.flatten()[idx])
    assert abs(analytical) > 1e-6 and abs(finite - analytical) < 8e-5
    before = model.mask.clone()
    economy = Economy(model.capacity, 0)
    economy.rewire(model, 32, derivative.numpy())
    for event in economy.events:
        col = event["column"]
        for row, slot, magnitude in event["grown"]:
            assert not before[col, row, slot]
            assert magnitude == float(derivative[col, row][~before[col, row]].abs().max())
            assert model.edge_weight[col, row, slot] == 0.
    assert (model.mask[model.alive].sum(-1) == FAN_IN).all()
    return dict(masked_ppo_gradient=analytical, finite_difference=finite,
                rigl_events=len(economy.events))


@torch.inference_mode()
def specialist():
    model = extend(make_policy("lunar"))
    children = slots(1)
    for parent, child in enumerate(children):
        model.clone_specialist(parent, child, 1)
    model.trained.copy_(model.alive & (model.bank == 1))
    model.refresh()
    x = torch.randn(2, 4, model.obs)
    reset = torch.zeros(2, 4, dtype=torch.bool)
    base, selected = tuple(torch.cat((x, torch.full((*x.shape[:2], 1), float(bank))), -1)
                           for bank in (0, 1))
    state = model.initial(2, "cpu")
    state[0][:, :2].normal_()
    state[0][:, children] = state[0][:, :2]
    a, va, _, ra = model(base, reset, state, diagnostics=True)
    b, vb, _, rb = model(selected, reset, state, diagnostics=True)
    assert not rb[..., :children[0]].any()
    assert not ra[..., children].any()
    np.testing.assert_allclose(rb[..., children].sum(-1), 1., atol=2e-6)
    diff = [float((x - y).abs().max()) for x, y in ((a, b), (va, vb), (ra[..., :2], rb[..., children]))]
    assert max(diff) < 2e-6
    return dict(clone_equivalence=diff, exclusive_authority=True, columns=children)


def causal():
    curve = ResidualCurve()
    curve.open = None
    curve.banks[1] = Bank(np.zeros(1), 0, 0)
    p0 = curve.predictors[0]
    p0.first.fill(0.)
    p1 = curve.predictors[1] = p0.copy()
    p1.first[8, 0] = 1.
    p1.last[0, -1] = 1.
    nominal = [dict(center=[0.] * 6, spread=[.1] * 6, cutoff=1., mean_error=0.,
                    p99_error=.15, residual_cutoff=1.) for _ in range(4)]
    for i in range(2):
        curve.calibration[i] = dict(pool=nominal, flight=nominal)
        curve.refresh_calibration(i)
    flight_route = FlightRouting(curve, 2)
    obs, cut = np.zeros((2, 8), np.float32), np.ones(2, bool)
    assert not flight_route(obs, cut)[:, -1].any()
    for _ in range(12):
        flight_route.commanded[:] = [0, 1]
        obs[:, :6] += p1.delta(obs, features(obs, flight_route.commanded))
        before = flight_route.stats.copy()
        trial = flight_route(obs, ~cut, commit=False)
        np.testing.assert_array_equal(before, flight_route.stats)
        actual = flight_route(obs, ~cut)
        np.testing.assert_array_equal(trial, actual)
    assert actual[:, -1].tolist() == [0., 1.] and flight_route.focus[1] == 1
    assert flight_route.scores[1, 1] < flight_route.scores[1, 0]
    assert not flight_route(obs, cut)[:, -1].any() and not flight_route.stats.any()
    d = np.zeros((4, 7))
    d[1, 6] = .3
    assert action_distances(d, curve.route_calibration[0]["pool"]).tolist() == [0., 2., 0., 0.]
    assert sum(w.size for w in p1.weights()) == PARAMETERS
    return dict(action_focus=1, post_warmup=[0, 1], predictor_parameters=PARAMETERS,
                read_only_preview=True, reset=True)


class TimedEvaluator(Evaluator):
    def __init__(self, model, curve):
        super().__init__(model, curve)
        self.timings = []

    def __call__(self, obs, state, start):
        start_ns = time.perf_counter_ns()
        result = super().__call__(obs, state, start)
        self.timings.append((time.perf_counter_ns() - start_ns) / 1000.)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    configure()
    torch.manual_seed(1471)
    model = make_policy("lunar")
    checked = dict(host=platform.platform(), processor=platform.processor(),
                   cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
                   jumps_cpu=jumps(model), gradient=gradient(), specialist=specialist(), causal=causal(),
                   comparison_order=["actor", "critic", "state"])
    if torch.cuda.is_available():
        checked["jumps_cuda"] = jumps(copy.deepcopy(model).cuda())
    if not args.checks_only:
        data = track_inputs()
        checked["cost_cases"] = {}
        for family in (V2, FIXED):
            samples = []
            for seed in SEEDS:
                trained = load("lunar", seed, family)[0]
                stats = measure(trained, data)
                if torch.cuda.is_available():
                    stats["cuda_sequence_stream"] = measure(copy.deepcopy(trained).cuda(), data, False)["sequence_stream"]
                samples.append(stats)
            checked["cost_cases"][family] = samples
        checked["seed0_r3_batch1_policy_router_cpu_us"] = []
        model, curve = load_tour(0)
        for _ in range(3):
            evaluator = TimedEvaluator(model, curve)
            flight(model, 0, 3, evaluator=evaluator, episodes=1)
            checked["seed0_r3_batch1_policy_router_cpu_us"].extend(evaluator.timings[8:])
        tour_us = checked["seed0_r3_batch1_policy_router_cpu_us"]
        if tour_us:
            checked["seed0_r3_batch1_policy_router_cpu_us"] = dict(
                samples=len(tour_us), p50=float(np.quantile(tour_us, .5)),
                p95=float(np.quantile(tour_us, .95)), p99=float(np.quantile(tour_us, .99)))
    path = RAW / "verification-smoke.json" if args.checks_only else HERE / "verification.json"
    public.write_json(path, checked)
    print(path, flush=True)


if __name__ == "__main__":
    main()
