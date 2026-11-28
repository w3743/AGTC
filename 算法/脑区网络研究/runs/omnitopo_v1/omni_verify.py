"""Numerical checks and batch-1 host performance for the offline reference."""
from itertools import product
import platform
from time import perf_counter_ns

import numpy as np
import torch

import public_benchmark as public
from clean_evaluate import trajectory
from omni_eval import Controller
from omni_model import parameters
from omni_route import ALPHA_MAX, L1, SLOTS, NoveltyWindow, Routing, bounded_nnls
from omni_run import CONTROLS, HERE, OMNI, SEEDS, configure, dest, load, make_policy
from omni_tour import birth, bits_equal, load_tour, tour_folder, trainable
from v2_evaluate import REFERENCE_PROBES, probe
from v2_forward import PARAMETERS, PREDICTION_MACS


def quantiles(samples):
    return {name: float(np.percentile(samples, q))
            for name, q in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))}


def sequence_and_freeze(scale):
    torch.manual_seed(313)
    model = make_policy("lunar", OMNI, scale)
    generator = torch.Generator().manual_seed(463)
    obs = torch.randn(3, 85, 8, generator=generator)
    reset = torch.zeros(3, 85, dtype=torch.bool)
    reset[:, 0] = True
    reset[0, 2] = reset[1, 17] = reset[2, 78] = True
    with torch.no_grad():
        whole = model(obs, reset, model.initial(3, "cpu"))
        state = model.initial(3, "cpu")
        chunks = []
        for i in range(85):
            a, v, state = model(obs[:, i:i+1], reset[:, i:i+1], state)
            chunks.append((a, v))
        parity = max(float((actual - torch.cat(parts, 1)).abs().max())
                     for actual, parts in zip(whole[:2], zip(*chunks)))
        independent = model(obs[1:2, 17:], reset[1:2, 17:], model.initial(1, "cpu"))
        reset_max = max(float((part[1, 17:] - alone[0]).abs().max())
                        for part, alone in zip(whole[:2], independent[:2]))
        changed = obs.clone()
        changed[:, 60:] += 12.
        suffix = model(changed, reset, model.initial(3, "cpu"))
        causal = max(float((a[:, :60] - b[:, :60]).abs().max())
                     for a, b in zip(whole[:2], suffix[:2]))
    assert parity < 1e-5 and reset_max < 1e-5 and causal == 0.
    initial = parameters(model)
    state = model.initial(3, "cpu")
    probe_obs, cut = obs[:, 0].numpy(), reset[:, 0].numpy()
    first_jump = birth(model, 1, probe_obs, cut, state)
    with torch.no_grad():
        model.adapters["1"].head_out.weight.fill_(.01)
    second_jump = birth(model, 2, probe_obs, cut, state)
    adapter = (parameters(model) - initial) // 2
    assert (8000 <= adapter <= 12000) if scale == 1 else (70000 <= adapter <= 100000)
    trainable(model, 2)
    frozen = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("adapters.2.")}
    train_before = model.adapters["2"].head_out.weight.clone()
    x = torch.cat((obs[:, :32], torch.ones((3, 32, SLOTS))), -1)
    optimizer = torch.optim.Adam(model.adapters["2"].parameters())
    for _ in range(3):
        optimizer.zero_grad()
        actor, value, _ = model(x, reset[:, :32], state)
        (actor.square().mean() + value.square().mean()).backward()
        optimizer.step()
    assert all(bits_equal(v, model.state_dict()[k]) for k, v in frozen.items())
    assert not bits_equal(train_before, model.adapters["2"].head_out.weight)
    return dict(batch_vs_stream_max=parity, reset_max=reset_max, future_suffix_max=causal,
                first_birth_jump=first_jump, second_birth_jump=second_jump,
                frozen_bitwise=True, base=initial, adapter=adapter, expanded=parameters(model))


def nnls_check():
    rng = np.random.default_rng(89)
    maximum = 0.
    for k in range(1, 5):
        matrix = rng.normal(size=(24, 10, k))
        if k > 1:
            matrix[:6, :, -1] = matrix[:6, :, 0] * 1.00001
        target = rng.normal(size=matrix.shape[:2])
        gram = matrix.transpose(0, 2, 1) @ matrix
        cross = np.einsum("bik,bi->bk", matrix, target)
        coeff = bounded_nnls(gram, cross)
        for a, h, b, y, trial in zip(matrix, gram, cross, target, coeff):
            reg = 1e-8
            # Express the regularizer and positive-domain L1 penalty as extra LS rows.
            augmented = np.concatenate((a, np.eye(k) * np.sqrt(reg)))
            values = np.concatenate((y, np.full(k, -L1 / (2 * np.sqrt(reg)))))
            candidates = []
            for status in product((0, 1, 2), repeat=k):
                state = np.asarray(status)
                x = np.where(state == 2, ALPHA_MAX, 0.)
                free = state == 1
                if free.any():
                    x[free] = np.linalg.lstsq(augmented[:, free], values - augmented @ x, rcond=None)[0]
                if x.min() >= 0. and x.max() <= ALPHA_MAX:
                    candidates.append(x)
            optimum = min(candidates, key=lambda x: np.sum((augmented @ x - values) ** 2))
            objective = lambda x: float(x @ h @ x - 2 * b @ x + L1 * x.sum() + reg * (x @ x))
            maximum = max(maximum, abs(objective(trial) - objective(optimum)))
    assert maximum < 1e-6
    directions = np.array([[[1., 0.], [0., 1.], [0., 0.]]])
    gram = directions.transpose(0, 2, 1) @ directions
    combo = np.array([[.7, 1.1, 0.]])
    alpha = bounded_nnls(gram, np.einsum("nci,nc->ni", directions, combo), l1=0.)
    orth = np.linalg.norm(combo - np.einsum("nci,ni->nc", directions, alpha))
    novel = combo + [0., 0., .2]
    orth_novel = np.linalg.norm(novel - np.einsum("nci,ni->nc", directions, alpha))
    assert orth < 1e-7 and abs(orth_novel - .2) < 1e-7
    # The novelty score is driven by projected residual moments, without phase labels.
    directions = np.zeros((64, 3, SLOTS))
    directions[:, 0, 0], directions[:, 1, 1] = 1., 1.
    actions = np.tile(np.arange(4), 16)
    calibration = dict(center=np.zeros((4,6)), spread=np.full((4,6), .025), cutoff=1.)
    evidence = np.ones(4) * 4.
    residual = np.einsum("nci,i->nc", directions, [.7, 1.1, 0., 0.])
    match, noise = NoveltyWindow().observe(residual, directions, actions, evidence,
                                         False, np.arange(2), calibration)
    missed, strong_noise = NoveltyWindow().observe(residual + [0,0,.6], directions, actions,
                                                   evidence, False, np.arange(2), calibration)
    assert match is not None and missed is None and strong_noise > noise
    return dict(reference_max_objective_delta=maximum, combo_alpha=alpha[0].tolist(),
                combo_span_match=match is not None, unrelated_residual_match=missed is not None,
                combo_orthogonal=float(orth), novel_orthogonal=float(orth_novel))


def guard_checks(task):
    env = public.make_env(task)
    encoding = public.Observation(env.observation_space)
    try:
        random = [(s, trajectory(env, encoding, s, random_offset=11)) for s in REFERENCE_PROBES]
        policies = {}
        for scale in (1, 10) if task == "lunar" else (1,):
            for seed in SEEDS:
                path = dest(task, OMNI, scale, seed) / "checkpoint.pt"
                if not path.is_file():
                    continue
                model, _ = load(task, OMNI, scale, seed, path)
                base = 90_000_000 + 10_000 * seed
                tracks = [(s, trajectory(env, encoding, s, model)) for s in range(base, base + 32)]
                policies[f"{scale}x-s{seed}"] = probe(task, tracks, faults=False)
    finally:
        env.close()
    return dict(random=probe(task, random), policies=policies)


@torch.inference_mode()
def latency(policy, curve=None, guarded=False, n=1800):
    env = public.make_env("lunar")
    obs, _ = env.reset(seed=92_010_000)
    states = []
    rng = np.random.default_rng(57)
    begin = True
    try:
        for j in range(n + 200):
            action = int(rng.integers(4))
            states.append((obs.copy()[None], np.array([begin]), action))
            obs, _, terminal, truncated, _ = env.step(action)
            begin = terminal or truncated
            if begin:
                obs, _ = env.reset(seed=92_010_001 + j)
    finally:
        env.close()
    state = policy.initial(1, "cpu")
    runtime = Controller("lunar", policy, curve=curve, guarded=guarded)
    times, routed, effective = [], [], []
    span = 0
    for j, (obs, reset, action) in enumerate(states):
        span = 1 if reset[0] else min(64, span + 1)
        start = perf_counter_ns()
        _, state = runtime.step(obs, state, reset)
        runtime.command(np.array([action]))
        elapsed = perf_counter_ns() - start
        if j >= 200:
            times.append(elapsed / 1000)
            weights = runtime.weights(0)
            routed.append(int((weights > 0).sum()))
            selected = sum(bank.cost() + policy.core.width + policy.core.actor.out_features + 1
                           for key, bank in policy.adapters.items() if weights[int(key)-1] > 0)
            effective.append(policy.core.cost(span) + selected)
    routing_us = None
    if curve is not None:
        route = Routing(curve, 1)
        routing_samples = []
        for j, (obs, reset, action) in enumerate(states):
            start = perf_counter_ns()
            route(obs, reset)
            elapsed = perf_counter_ns() - start
            route.commanded[0] = action
            if j >= 200:
                routing_samples.append(elapsed / 1000)
        routing_us = quantiles(routing_samples)
    return dict(us=quantiles(times), routing_us=routing_us, ticks=n,
                mean_active_adapters=float(np.mean(routed)),
                mean_effective_policy_macs=float(np.mean(effective)))


def cuda_scan_check():
    from omni_mamba_cuda import AffineScan

    def archive(a, v, initial):
        v = torch.cat((v[:, :1] + a[:, :1] * initial[:, None], v[:, 1:]), 1)
        hop = 1
        while hop < a.shape[1]:
            v = torch.cat((v[:, :hop], v[:, hop:] + a[:, hop:] * v[:, :-hop]), 1)
            a = torch.cat((a[:, :hop], a[:, hop:] * a[:, :-hop]), 1)
            hop *= 2
        return v

    generator = torch.Generator(device="cuda").manual_seed(84)
    shape = (16, 32, 540, 48)
    kwargs = dict(device="cuda", generator=generator)
    a = torch.rand(shape, **kwargs).requires_grad_()
    v = torch.randn(shape, **kwargs).requires_grad_()
    initial = torch.randn((shape[0], *shape[2:]), **kwargs).requires_grad_()
    dy = torch.randn(shape, **kwargs)
    inputs = a, v, initial
    expected, actual = archive(*inputs), AffineScan.apply(*inputs)
    value_error = (expected - actual).abs().max().item()
    gradients = [float((l-r).abs().max()) for l, r in zip(
        torch.autograd.grad(expected, inputs, dy), torch.autograd.grad(actual, inputs, dy)
    )]
    assert value_error < 5e-6 and max(gradients) < 1e-5
    timings = {}
    for name, fn in (("archive", archive), ("triton", AffineScan.apply)):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        for _ in range(5):
            torch.autograd.grad(fn(*inputs), inputs, dy)
        torch.cuda.synchronize()
        timings[name] = (perf_counter_ns() - start) / 5e6
    return dict(shape=list(shape), forward_max=value_error, gradient_max=gradients,
                forward_backward_ms=timings)


def main():
    configure()
    numeric = {str(s): sequence_and_freeze(s) for s in (1, 10)}
    archive = public.ROOT / "benchmark_summary.json"
    from omni_run import read_json
    reference = read_json(archive)
    matching = {}
    for task in public.TASKS:
        small = make_policy(task, OMNI, 1).cost()["parameters"]
        assert 53_000 <= small <= 64_000
        assert all(.90 <= small / v["cost"]["parameters"] <= 1.10
                   for v in reference["tasks"][task]["models"].values())
        if task in ("lunar", "cards"):
            broad = {f: make_policy(task, f, 10).cost()["parameters"] for f in (OMNI, *CONTROLS)}
            assert all(550_000 <= v <= 620_000 for v in broad.values())
            assert max(broad.values()) / min(broad.values()) <= 1.10
            matching[task] = broad
    solver = nnls_check()
    guards = {task: guard_checks(task) for task in ("lunar", "cart")}
    engineering = {}
    for scale in (1, 10):
        nominal, _ = load("lunar", OMNI, scale, 0) if (dest("lunar", OMNI, scale, 0) /
                           "checkpoint.pt").exists() else (make_policy("lunar", OMNI, scale), None)
        key = str(scale)
        engineering[key] = dict(base=nominal.cost(), raw=latency(nominal), guard=latency(nominal, guarded=True))
        directory = tour_folder(OMNI, scale, 0, "standard")
        if (directory / "tour.json").exists():
            model, curve = load_tour(OMNI, scale, 0, "standard")
            cost = model.cost()
            residents = sum(p is not None for p in curve.predictors)
            cost["forward_parameters"] = residents * PARAMETERS
            cost["forward_macs_airborne"] = residents * PREDICTION_MACS
            engineering[key].update(expanded=cost, expanded_raw=latency(model, curve),
                                    expanded_guarded=latency(model, curve, guarded=True))
    public.write_json(HERE / "verification.json", dict(
        platform=platform.platform(), torch=torch.__version__, cpu_threads=torch.get_num_threads(),
        sequence=numeric, solver=solver, guard=guards, engineering=engineering, matching_10x=matching,
        cuda_scan=cuda_scan_check() if torch.cuda.is_available() else None
    ))
    print("Numerical verification written", flush=True)


if __name__ == "__main__":
    main()
