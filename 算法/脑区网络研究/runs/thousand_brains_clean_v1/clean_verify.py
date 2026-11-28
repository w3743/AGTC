"""Audit zero jumps, PPO gradient probes, streaming parity and measured host cost."""

import copy
import json
import platform
import time

import numpy as np
import torch

import public_benchmark as public
from public_benchmark_models import entmax15
from clean_evaluate import trajectory
from clean_guard import BypassGuard, DROPOUT, HOLD, NONFINITE, SPIKE, fit
from clean_model import CAPACITY, Economy
from clean_run import CLEAN, FIXED, HERE, SEEDS, case_path, configure, load, make_policy, ppo_terms
from clean_sparse import SparseStep


@torch.inference_mode()
def jumps(device, sparse=False):
    torch.manual_seed(42)
    model = make_policy("lunar").eval().to(device)
    gen = torch.Generator().manual_seed(3)
    obs = torch.randn(1, 1 if sparse else 17, model.obs, device=device)
    reset = torch.zeros_like(obs[..., 0], dtype=torch.bool)
    h = torch.randn(1, CAPACITY, model.drive.shape[-1], device=device)
    forward = lambda: (SparseStep(model) if sparse else model)(obs, reset, (h,))
    initial = forward()
    model.split(0, 4, gen)
    divided = forward()
    col = 0
    dest, src = (~model.mask[col]).nonzero()[0].tolist()
    assert model.edge_weight[col, dest, src].item() == 0.
    model.mask[col, dest, src] = True
    grown = forward()
    def differences(left, right):
        return [float((a - b).abs().max()) for a, b in zip(left[:2], right[:2])]
    mitosis, regrowth = differences(initial, divided), differences(divided, grown)
    assert mitosis == regrowth == [0., 0.]
    return dict(mitosis_actor_critic=mitosis, regrowth_actor_critic=regrowth)


def gradient_checks():
    torch.manual_seed(27)
    model = make_policy("lunar")
    obs = torch.randn(5, 9, model.obs)
    reset = torch.zeros(5, 9, dtype=torch.bool)
    state = model.initial(5, "cpu")
    state[0].normal_()
    c = model.limit
    weight = (model.edge_weight[:c].detach() * model.mask[:c]).requires_grad_()
    action = torch.zeros(5, 9, dtype=torch.long)
    target = torch.randn(5, 9)
    adv = torch.randn_like(target)
    old = torch.full_like(adv, -1.4)
    logits, value, _ = model(obs, reset, state, probe=weight)
    base, _ = ppo_terms(logits, value, action, old, adv, target)
    salience = torch.autograd.grad(base, weight)[0]
    inactive = ~model.mask[:c]
    coord = (salience.abs() * inactive).flatten().argmax()
    original = salience.flatten()[coord].item()
    assert abs(original) > 1e-6
    with torch.no_grad():
        w = weight.detach().clone()
        samples = []
        for perturb in (-.002, .002):
            w.flatten()[coord] = perturb
            a, b, _ = model(obs, reset, state, probe=w)
            samples.append(float(ppo_terms(a, b, action, old, adv, target)[0]))
        numerical = (samples[1] - samples[0]) / .004
    assert abs(original - numerical) < 8e-5
    economy = Economy(CAPACITY, 0)
    before = model.mask.clone()
    economy.rewire(model, 32, salience.numpy())
    for event in economy.events:
        col = event["column"]
        candidates = salience[col].abs()[~before[col]].sort(descending=True).values[:4].numpy()
        assert np.array_equal(candidates, np.array([r[2] for r in event["grown"][:4]], dtype=np.float32))
        assert event["gradient"] == 4 and event["random"] == 1
        assert all(model.edge_weight[col, dest, src].item() == 0. for dest, src, _ in event["grown"])
    z = torch.tensor([[1.2, .7, .25, -2.]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(entmax15, z, eps=1e-6, atol=1e-6)
    route = entmax15(z)
    assert route[0, -1].item() == 0. and abs(route.sum().item() - 1.) < 1e-12
    return dict(masked_ppo_gradient=original, finite_difference=numerical, trial_rewire_events=len(economy.events),
                entmax_gradcheck=True, entmax_support=int((route > 0).sum()))


def guard_checks():
    # Exact zero and negative zero can be clean. Binary contacts can hold indefinitely.
    x = np.column_stack((np.linspace(-1, 1, 33), np.zeros(33), np.ones(33))).astype(np.float32)
    c = fit([x], [True, True, True])
    frozen = json.dumps(c.export(), sort_keys=True)
    guard = BypassGuard(c)
    for i, raw in enumerate(x):
        out, reason = guard.step(raw[None], np.array([i == 0]))
        assert np.array_equal(out.view(np.uint32), raw[None].view(np.uint32))
        assert not reason.any()
    tests = ((np.nan, NONFINITE), (5, SPIKE), (0, DROPOUT))
    for bad, bit in tests:
        obs, reason = guard.step(np.asarray([[bad, -0., 1.]], dtype=np.float32), np.array([False]))
        assert reason[0, 0] & bit and np.isfinite(obs).all() and reason[0, 1:].sum() == 0
        assert np.signbit(obs[0, 1])
    for _ in range(int(c.hold[0]) + 1):
        _, reason = guard.step(np.array([[1., 0., 1.]], dtype=np.float32), np.array([False]))
    assert reason[0, 0] & HOLD and not reason[0, 1:].any()
    assert frozen == json.dumps(c.export(), sort_keys=True)
    return dict(nan_replaced=True, spike_replaced=True, dropout_replaced=True, hold_replaced=True,
                binary_constant_pass=True, frozen_scale=True, signed_zero_pass=True)


def inputs():
    env = public.make_env("lunar")
    encoding = public.Observation(env.observation_space)
    try:
        tracks = [trajectory(env, encoding, s, random_offset=11) for s in range(92_000_000, 92_000_016)]
    finally:
        env.close()
    prepared = [(torch.from_numpy(x.copy())[None, None], torch.tensor([[i == 0]]))
                for track in tracks for i, x in enumerate(track)]
    return prepared, np.concatenate(tracks)


@torch.inference_mode()
def parity(model, track, device):
    model = copy.deepcopy(model).to(device)
    obs = torch.from_numpy(np.stack((track[:48], track[48:96], track[96:144]))).to(device)
    reset = torch.zeros(3, 48, dtype=torch.bool, device=device)
    reset[:, [0, 11, 29]] = True
    batch = model(obs, reset, model.initial(3, device))
    parts = [[], []]
    state = model.initial(3, device)
    for i in range(obs.shape[1]):
        a, b, state = model(obs[:, i:i + 1], reset[:, i:i + 1], state)
        parts[0].append(a)
        parts[1].append(b)
    errors = [(whole - torch.cat(ticks, dim=1)).abs().max().item() for whole, ticks in zip(batch[:2], parts)]
    state_error = (batch[2][0] - state[0]).abs().max().item()
    assert max(*errors, state_error) < (.003 if device == "cuda" else 1e-5)
    return dict(actor=errors[0], critic=errors[1], state=state_error)


@torch.inference_mode()
def measure(model, prepared, track):
    routes = model.routing(torch.from_numpy(track)).numpy()
    ref, sparse = model.initial(1, "cpu"), model.initial(1, "cpu")
    step = SparseStep(model)
    peak = np.zeros(3)
    for obs, cut in prepared:
        a, b, ref = model(obs, cut, ref)
        x, y, sparse = step(obs, cut, sparse)
        peak = np.maximum(peak, [float((a - x).abs().max()), float((b - y).abs().max()),
                                 float((ref[0] - sparse[0]).abs().max())])
    assert peak.max() < 1e-5
    paths = {"packed": model, "sparse": step}
    latency = {}
    for name, call in paths.items():
        state = call.initial(1, "cpu")
        times = []
        for i, (obs, cut) in enumerate(prepared[:1200]):
            start = time.perf_counter_ns()
            _, _, state = call(obs, cut, state)
            elapsed = (time.perf_counter_ns() - start) / 1000
            if i >= 200:
                times.append(elapsed)
        latency[name] = dict(samples=len(times), p50_us=float(np.median(times)),
                             p95_us=float(np.quantile(times, .95)), p99_us=float(np.quantile(times, .99)),
                             max_us=max(times))
    return dict(cost=model.cost(), macs=model.macs(routes), cpu_latency=latency,
                sparse_vs_packed=dict(zip(("actor", "critic", "state"), peak.tolist())))


def main():
    gpu = torch.cuda.is_available()
    configure("cuda" if gpu else "cpu", gpu)
    prepared, track = inputs()
    checks = dict(cpu=jumps("cpu"), sparse_cpu=jumps("cpu", True),
                  cuda=jumps("cuda") if gpu else None, gradient=gradient_checks(), guard=guard_checks(),
                  platform=platform.platform(), torch=str(torch.__version__), threads=1,
                  shared_macs_observations=len(track), latency_warmup=200)
    checks["checkpoints"] = {}
    for family in (CLEAN, FIXED):
        trials = []
        for seed in SEEDS:
            model, saved = load("lunar", seed, family)
            trial = measure(model, prepared, track)
            trial["stream_cpu"] = parity(model, track, "cpu")
            trial["stream_cuda"] = parity(model, track, "cuda") if gpu else None
            events = saved["events"]
            trial["mitosis_updates"] = [event["update"] for event in events if event["kind"] == "mitosis"]
            trial["structural_operations"] = {name: sum(e.get(name, 0) for e in events)
                                               for name in ("pruned", "regrown", "gradient", "random")}
            trials.append(trial)
        checks["checkpoints"][family] = trials
    for seed in SEEDS:
        tour = json.loads((case_path("lunar", seed) / "tour.json").read_text(encoding="utf-8"))
        assert tour["frozen_max_change"] == 0.
    public.write_json(HERE / "verification.json", checks)
    print("Verified CPU/CUDA streaming, CPU sparse parity, topology zero jumps, guard, and frozen tour weights")


if __name__ == "__main__":
    main()
