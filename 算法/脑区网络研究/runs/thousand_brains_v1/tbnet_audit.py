"""Numerical, sensor, sparse-cost and degree-matched structural audits."""

from itertools import product
import platform
import random

import networkx as nx
import numpy as np
import torch

import public_benchmark as public
from public_benchmark_metrics import latency, sensor_audit
from tbnet_model import WIDTH, Economy
from tbnet_run import HERE, RAW, SEEDS, batch_loss, case_path, load, make_policy


TASK_VARIANTS = (("cards", "TBNet"), ("repeat", "TBNet"), ("cart", "TBNet"),
                 ("lunar", "TBNet"), ("repeat", "NoEdgeMem"), ("lunar", "RandomWire"))
SENSOR_CHANNELS = ("x", "y", "vx", "vy", "angle", "angular velocity", "left contact", "right contact")
NULL_DRAWS = 99


def max_diff(a, b):
    return max(float((x.detach().float() - y.detach().float()).abs().max()) for x, y in zip(a, b))


@torch.inference_mode()
def numerical():
    results = {}
    for task in public.TASKS:
        torch.manual_seed(1002)
        model = make_policy(task, "TBNet").eval()
        sequence = torch.randn(2, 30, model.obs) * .15
        cut = torch.zeros(2, 30, dtype=torch.bool)
        cut[:, 0] = True
        cut[0, 17], cut[1, 19] = True, True
        init = model.initial(2, "cpu")
        logits, val, reference_state = model(sequence, cut, init)
        stream_logits, stream_values, state = [], [], init
        for t in range(sequence.shape[1]):
            l, v, state = model(sequence[:, t:t+1], cut[:, t:t+1], state)
            stream_logits.append(l)
            stream_values.append(v)
        parity = max_diff((logits, val, *reference_state),
                          (torch.cat(stream_logits, 1), torch.cat(stream_values, 1), *state))
        assert parity < 2e-6, (task, parity)
        x, reset = sequence[:, -1:], torch.zeros(2, 1, dtype=torch.bool)
        reference = model(x, reset, state)
        model.split(0, 4, torch.Generator().manual_seed(146))
        split = model(x, reset, state)
        split_diff = max_diff(reference[:2], split[:2])
        assert split_diff == 0., (task, split_diff)

        model.mask[0, 0, 0] = False
        srcs = model.sources[0, 0, 1:].tolist()
        new_src = next(i for i in range(WIDTH) if i not in srcs)
        for runtime in ("packed", "sparse"):
            model.mask[0, 0, 0] = False
            model.refresh()
            model.sparse_cpu = runtime == "sparse"
            one_state = tuple(part[:1] for part in state)
            reference = model(x[:1], reset[:1], one_state)
            model.add_edge(0, 0, 0, new_src)
            new = model(x[:1], reset[:1], one_state)
            diff = max_diff(reference[:2], new[:2])
            assert diff == 0., (task, runtime, diff)
            results.setdefault(task, {})[f"regrowth_{runtime}_max_diff"] = diff
        model.mask[0, 0, 1:4] = False
        model.refresh()
        model.sparse_cpu = True
        sparse_state = model.initial(1, "cpu")
        packed_state = model.initial(1, "cpu")
        sparse_diff = 0.
        for t in range(sequence.shape[1]):
            xt, rt = sequence[:1, t:t+1], cut[:1, t:t+1]
            sparse = model(xt, rt, sparse_state)
            model.sparse_cpu = False
            dense = model(xt, rt, packed_state)
            model.sparse_cpu = True
            sparse_state, packed_state = sparse[2], dense[2]
            sparse_diff = max(sparse_diff, max_diff((*sparse[:2], *sparse_state),
                                                   (*dense[:2], *packed_state)))
        assert sparse_diff < 2e-6, (task, sparse_diff)

        # Force all but column 0 out of the true entmax support. Non-zero
        # dormant state must survive without an episode reset.
        model.route[0, -1] = 20.
        state = tuple(s[:1] for s in state)
        for sparse_runtime in (False, True):
            model.sparse_cpu = sparse_runtime
            _, _, unchanged, (routes, _) = model(x[:1], reset[:1], state, diagnostics=True)
            freeze_diff = max_diff(tuple(s[:, 1:] for s in state[:4]),
                                   tuple(s[:, 1:] for s in unchanged[:4]))
            assert (routes[:, :, 1:] == 0).all() and freeze_diff == 0.
        # Exact zero-jump on the true sparse path, including after pruning.
        model.alive[4] = False
        model.refresh()
        old = model(x[:1], reset[:1], state)
        model.split(0, 4, torch.Generator().manual_seed(214))
        new = model(x[:1], reset[:1], state)
        sparse_split = max_diff(old[:2], new[:2])
        assert sparse_split == 0.
        results[task].update(sequence_stream_max_diff=parity, sparse_packed_max_diff=sparse_diff,
                             mitosis_packed_max_diff=split_diff, mitosis_sparse_max_diff=sparse_split,
                             dormant_state_max_diff=freeze_diff)
    return results


@torch.inference_mode()
def cuda_numerical():
    if not torch.cuda.is_available():
        return None
    torch.set_float32_matmul_precision("high")
    results = {}
    for task in public.TASKS:
        torch.manual_seed(1002)
        model = make_policy(task, "TBNet").cuda().eval()
        x = torch.randn(2, 30, model.obs, device="cuda") * .15
        cut = torch.zeros(2, 30, dtype=torch.bool, device="cuda")
        cut[:, 0] = True
        cut[0, 17], cut[1, 19] = True, True
        init = model.initial(2, "cuda")
        logits, values, state = model(x, cut, init)
        lstream, vstream, streamed = [], [], init
        for i in range(x.shape[1]):
            l, v, streamed = model(x[:, i:i+1], cut[:, i:i+1], streamed)
            lstream.append(l)
            vstream.append(v)
        parity = max_diff((logits, values), (torch.cat(lstream, 1), torch.cat(vstream, 1)))
        assert parity < 2e-4, (task, parity)
        tail, reset = x[:, -1:], cut[:, 1:2]
        before = model(tail, reset, state)
        model.split(0, 4, torch.Generator().manual_seed(20))
        split = max_diff(before[:2], model(tail, reset, state)[:2])
        model.mask[0, 0, 0] = False
        source = next(i for i in range(WIDTH) if i not in model.sources[0, 0, 1:].tolist())
        before = model(tail, reset, state)
        model.add_edge(0, 0, 0, source)
        grow = max_diff(before[:2], model(tail, reset, state)[:2])
        assert split == grow == 0., (task, split, grow)
        results[task] = dict(sequence_stream_logit_value_max_diff=parity, mitosis_max_diff=split,
                             regrowth_max_diff=grow)
    return results


def freeze_check():
    """A PPO update moves the admitted child and preserves the old weights."""
    torch.manual_seed(289)
    model = make_policy("lunar", "TBNet", 16).train()
    model.split(0, 12, torch.Generator().manual_seed(20), bank=1)
    model.admit[12] = 1.
    model.freeze_grad = True
    model.trained.copy_(model.alive & (model.bank == 1))
    opt = torch.optim.Adam(model.parameters(), lr=.0003, eps=1e-5)
    x = torch.randn(3, 9, model.obs) * .1
    banks = torch.nn.functional.one_hot(torch.ones(3, 9, dtype=torch.long), 5)
    obs = torch.cat((x, banks), -1)
    cut = torch.zeros(3, 9, dtype=torch.bool)
    cut[:, 0] = True
    act = torch.randint(0, model.actions, (3, 9))
    old, adv, target = (torch.randn(3, 9) for _ in range(3))
    saved = [p.detach().clone() for p in model.parameters()]
    batch_loss(model, opt, obs, cut, act, old, adv, target, model.initial(3, "cpu"))
    frozen = max_diff([p[:4] for p in model.parameters()], [p[:4] for p in saved])
    child = max_diff([p[12] for p in model.parameters()], [p[12] for p in saved])
    assert frozen == 0. and child > 0.
    return dict(frozen_max_update=frozen, child_max_update=child)


@torch.inference_mode()
def sensor_connections(policy):
    task = "lunar"
    env = public.make_env(task)
    encoding = public.Observation(env.observation_space)
    errors = np.zeros((3, policy.obs))
    count = 0
    traces, gates, hold_data, innovation_data = [], [], [], []
    for seed in range(92_000_000, 92_000_016):
        faults = public.Faults(task, encoding, seed + 7)
        rng = np.random.default_rng(seed + 11)
        obs = env.reset(seed=seed)[0]
        state = policy.initial(2, "cpu")
        k = 0
        while True:
            clean = encoding(obs)
            noisy = faults(clean)
            x = torch.from_numpy(np.stack((clean, noisy)))[:, None]
            seen_input, clean_scale = state[2][0], state[5][0].clamp_min(.018)
            _, _, state, (route, gamma) = policy(
                x, torch.full((2, 1), k == 0), state, diagnostics=True)
            r = route[:, 0]
            traces.append(r[0].numpy())
            estimate = (state[2] * r.unsqueeze(-1)).sum(1).numpy()
            errors += np.stack((estimate[0] - clean, noisy - clean, estimate[1] - clean)) ** 2
            g = gamma[:, 0].numpy()
            gates.append((g * r[0, :len(g), None].numpy()).sum(0))
            hold_data.append(state[6][0].numpy() >= 4)
            surprise = (x[0, 0] - seen_input).abs() / clean_scale
            innovation_data.append(((surprise > 6) * r[0, :, None]).sum(0).numpy() > .5 if k else
                                   np.zeros_like(clean, dtype=bool))
            count += 1
            obs, _, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
            k += 1
            if term or trunc:
                break
    env.close()
    gammas = np.stack(gates)
    return dict(samples=count, labels=["clean_filtered", "fault_raw", "fault_filtered"],
                channel_rmse=np.sqrt(errors / count).tolist(),
                overall_rmse=np.sqrt(errors.mean(1) / count).tolist(),
                clean_effective_gamma_mean=gammas.mean(0).tolist(),
                clean_effective_gamma_quantiles=np.quantile(gammas, (.05, .5, .95, .99), axis=0).tolist(),
                repeated_value_counts=np.sum(hold_data, axis=0).tolist(),
                clean_over_6scale_counts=np.sum(innovation_data, axis=0).tolist(),
                cost=policy.macs(np.stack(traces)))


def spectral_data(policy, covariance):
    live = policy.alive
    active = policy.mask & live[:, None, None]
    learned = policy.edge_logit.detach()[active].sigmoid().numpy()
    effective = np.zeros_like(learned) if policy.variant == "NoEdgeMem" else learned
    bins = np.linspace(0, 1, 31)
    return dict(input_base=policy.input_logit.detach()[live].sigmoid().numpy().tolist(),
                input_sensitivity=torch.nn.functional.softplus(policy.sensitivity.detach()[live]).numpy().tolist(),
                input_threshold=policy.threshold.detach()[live].numpy().tolist(),
                edge_gamma_bins=bins.tolist(), edge_gamma_hist=np.histogram(effective, bins)[0].tolist(),
                edge_gamma_quantiles=np.quantile(effective, (.05, .5, .95)).tolist(),
                edge_gamma_initial_prior=[.026597, .5, .973403],
                self_loops=int((active & (policy.sources == torch.arange(WIDTH)[None, :, None])).sum()),
                covariance_nonzero=int((covariance[live] != 0).sum()))


def descriptors(edges, alignment):
    g = nx.DiGraph()
    g.add_nodes_from(range(WIDTH))
    g.add_edges_from(edges)
    communities = nx.community.greedy_modularity_communities(g)
    return np.array([nx.average_clustering(g), nx.community.modularity(g, communities),
                     np.mean([alignment[a, b] for a, b in edges])])


def shuffle_edges(edges, rng, degrees):
    """Directed double swaps preserve every node's in- and out-degree."""
    changed = list(edges)
    lookup = set(edges)
    swaps = 0
    for _ in range(16 * len(edges)):
        i, j = rng.sample(range(len(edges)), 2)
        a, b = changed[i]
        c, d = changed[j]
        first, second = (a, d), (c, b)
        if a == c or b == d or a == d or c == b or first in lookup or second in lookup:
            continue
        lookup.remove((a, b))
        lookup.remove((c, d))
        lookup.update((first, second))
        changed[i], changed[j] = first, second
        swaps += 1
        if swaps == 2 * len(edges):
            break
    assert swaps >= len(edges), (swaps, len(edges))
    src, dst = zip(*changed)
    assert np.array_equal(degrees, [np.bincount(src, minlength=WIDTH),
                                    np.bincount(dst, minlength=WIDTH)])
    return changed


def graph_null(policy, covariance, seed, draws):
    rng = random.Random(seed + 64521)
    observed, simulated = [], []
    for c in policy.alive.nonzero().flatten().tolist():
        dest, slot = policy.mask[c].nonzero(as_tuple=True)
        sources = policy.sources[c, dest, slot].tolist()
        edges = [(s, d) for s, d in zip(sources, dest.tolist()) if s != d]
        src, dst = zip(*edges)
        degrees = np.array([np.bincount(src, minlength=WIDTH), np.bincount(dst, minlength=WIDTH)])
        cov = covariance[c].numpy()
        norm = np.sqrt(np.diag(cov)[:, None] * np.diag(cov)[None]).clip(min=1e-12)
        alignment = cov / norm
        observed.append(descriptors(edges, alignment))
        simulated.append([descriptors(shuffle_edges(edges, rng, degrees), alignment) for _ in range(draws)])
    return np.asarray(observed).mean(0), np.asarray(simulated).mean(0)


def aggregate_null(per_seed):
    observed = np.asarray([o for o, _ in per_seed])
    null = np.asarray([n for _, n in per_seed])
    aggregate = null.mean(0)
    effects = observed - null.mean(1)
    # Monte Carlo conditional on each trained graph and its recorded activity.
    p_null = (1 + (aggregate >= observed.mean(0)).sum(0)) / (1 + len(aggregate))
    # Seeds are the units for the separate, low-resolution sign-flip test.
    flips = np.asarray(list(product((-1, 1), repeat=len(effects))))
    p_seed = ((flips[..., None] * effects).mean(1) >= effects.mean(0) - 1e-12).mean(0)
    return dict(labels=["directed clustering", "directed modularity", "signed coactivity cosine"],
                observed=observed.tolist(), null_means=null.mean(1).tolist(),
                aggregate_null_quantiles=np.quantile(aggregate, (.025, .5, .975), axis=0).tolist(),
                p_upper_conditional=p_null.tolist(), p_upper_seed_sign_flip=p_seed.tolist(),
                draws=len(aggregate))


def run(draws=NULL_DRAWS):
    numerical_results = numerical()
    cuda = cuda_numerical()
    freeze = freeze_check()
    source_sensor = sensor_audit("lunar")
    tasks = {}
    for task, variant in TASK_VARIANTS:
        rows, nulls = [], []
        for seed in SEEDS:
            if not (case_path(task, seed, variant) / "checkpoint.pt").exists():
                continue
            model, data = load(task, seed, variant)
            cov, structure = data["covariance"], data["events"]
            row = dict(seed=seed, spectral=spectral_data(model, cov),
                       pruned=sum(e.get("pruned", 0) for e in structure),
                       regrown=sum(e.get("regrown", 0) for e in structure),
                       births=sum(e["kind"] == "mitosis" for e in structure),
                       retirements=sum(e["kind"] == "retire" for e in structure))
            if task == "lunar":
                row["sensor"] = sensor_connections(model)
                row["packed_batch1_latency"] = latency(task, model)
                model.sparse_cpu = True
                row["sparse_batch1_latency"] = latency(task, model)
            nulls.append(graph_null(model, cov, seed, draws))
            rows.append(row)
            print("AUDIT", task, variant, seed, "observed", nulls[-1][0].tolist(), flush=True)
        if rows:
            tasks[f"{task}/{variant}"] = dict(trials=rows, null=aggregate_null(nulls))
    data = dict(verification=numerical_results, cuda_verification=cuda, freeze_verification=freeze,
                sensor_reference=source_sensor, tasks=tasks,
                latency_platform=platform.platform(), torch=torch.__version__, threads=torch.get_num_threads())
    public.write_json(HERE / "mechanism_audit.json", data)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--null-draws", type=int, default=NULL_DRAWS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.verify_only:
        public.write_json(RAW / "numerical.json", dict(cpu=numerical(), cuda=cuda_numerical(),
                                                      freeze=freeze_check()))
        print("Numerical verification passed", flush=True)
    else:
        run(args.null_draws)
