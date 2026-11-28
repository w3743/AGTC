"""Run paired TBNet PPO using the public benchmark simulator, sampler and trainer."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import public_benchmark as public
from public_benchmark_tour import CAPACITY as BANKS
from public_benchmark_tour import MemoryCurve, Routing, TOUR_UPDATES
from tbnet_model import CAPACITY, CHANGE_EVERY, Economy, WARMUP, make_model

TRAIN = public.TRAIN
HERE = Path(__file__).resolve().parent
RAW = HERE.parent.parent / ".cache" / "thousand_brains_v1"
VARIANTS = ("TBNet", "NoEdgeMem", "RandomWire")
SEEDS = (0, 1, 2)
EPISODES = 32


def case_path(task, seed, variant):
    return RAW / f"{task}-{variant}-s{seed}"


def make_policy(task, variant, capacity=CAPACITY):
    env = public.make_env(task)
    try:
        encoding = public.Observation(env.observation_space)
        return make_model(env, encoding, variant, capacity)
    finally:
        env.close()


def atomic_save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def batch_loss(model, optimizer, obs, cut, action, old, adv, target, state):
    logits, value, _ = model(obs, cut, state)
    lp = logits.log_softmax(-1)
    ratio = (lp.gather(-1, action[..., None])[..., 0] - old).exp()
    clipped = ratio.clamp(1 - TRAIN["clip"], 1 + TRAIN["clip"])
    policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
    entropy = -(lp.exp() * lp).sum(-1).mean()
    value_loss = F.mse_loss(value, target)
    loss = policy_loss + TRAIN["value"] * value_loss - TRAIN["entropy"] * entropy + model.penalty
    model.penalty = None
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad"])
    optimizer.step()
    return loss.detach(), value_loss.detach()


class Updater:
    def __init__(self, model, optimizer, device, use_graph):
        self.model, self.optimizer = model, optimizer
        self.use_graph = use_graph and device == "cuda"
        self.graph = None
        self.warmed = 0
        self.buffers = None

    def __call__(self, *inputs):
        if not self.use_graph or self.warmed < 3:
            self.warmed += 1
            loss, self.value_loss = batch_loss(self.model, self.optimizer, *inputs[:6], inputs[6:])
            return loss
        if self.graph is None:
            self.buffers = tuple(x.clone() for x in inputs)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.loss, self.value_loss = batch_loss(self.model, self.optimizer, *self.buffers[:6],
                                                         self.buffers[6:])
        else:
            for dst, src in zip(self.buffers, inputs):
                dst.copy_(src)
        self.graph.replay()
        return self.loss

    def invalidate(self):
        if self.graph is not None:
            # Clear graph-local gradients before releasing its allocation pool.
            self.optimizer.zero_grad(set_to_none=True)
            self.graph = self.buffers = None


def clear_slots(model, optimizer, indices, edges):
    with torch.no_grad():
        for param in model.parameters():
            for value in optimizer.state.get(param, {}).values():
                if value.shape != param.shape:
                    continue
                if indices:
                    value[indices] = 0
                if edges and (param is model.edge_weight or param is model.edge_logit):
                    coords = tuple(zip(*sorted(edges)))
                    value[coords] = 0


def clear_state(rollout, slots, edges):
    if not slots and not edges:
        return
    with torch.inference_mode():
        h, trace, inputs, seen, *_ = rollout.state
        for chunk in (h, trace, inputs, seen):
            if slots:
                chunk[:, slots] = 0
        if edges:
            coords = tuple(zip(*sorted(edges)))
            trace[(slice(None), *coords)] = 0


class Trainer:
    def __init__(self, inference, device, graph):
        self.device = device
        self.inference = inference.eval()
        self.model = copy.deepcopy(inference).to(device).train()
        self.lr = torch.tensor(TRAIN["lr"], device=device) if device == "cuda" else TRAIN["lr"]
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, eps=1e-5,
                                          fused=device == "cuda", capturable=device == "cuda")
        self.updater = Updater(self.model, self.optimizer, device, graph)
        self.headroom = None

    def weights_from_cpu(self):
        if self.model.limit != self.inference.limit:
            self.updater.invalidate()
            self.model.limit = self.inference.limit
        self.model.load_state_dict(self.inference.state_dict())

    def step(self, rollout, rngs, schedule_fraction, update, economy, route=None, plastic=True):
        minibatches, actions = rngs
        model, inference = self.model, self.inference
        inference.capture = []
        inference.capture_limit = TRAIN["envs"]
        batch, initial, returns = rollout.collect(actions, TRAIN["horizon"], route)
        captures, inference.capture = inference.capture[:TRAIN["horizon"]], None
        assert len(captures) == TRAIN["horizon"]
        lr = TRAIN["lr"] * (1 - .85 * schedule_fraction)
        if isinstance(self.lr, torch.Tensor):
            self.lr.fill_(lr)
        else:
            self.optimizer.param_groups[0]["lr"] = lr
        model.cost_scale.fill_(min(1., max(0., (update - WARMUP) / WARMUP)))
        public.update_policy(self.updater, batch, initial, minibatches, self.device)
        err = float(self.updater.value_loss)
        self.headroom = err if self.headroom is None else .90 * self.headroom + .10 * err
        inference.load_state_dict(model.state_dict())
        cost = economy.observe(captures, inference)
        prior = len(economy.events)
        economy.plasticity(inference, update, self.headroom, allow_split=plastic)
        updated = economy.events[prior:]
        slots = [ev["column"] for ev in updated if ev["kind"] in ("mitosis", "retire")]
        clear_state(rollout, slots, economy.changed)
        clear_slots(model, self.optimizer, slots, economy.changed)
        self.weights_from_cpu()
        row = dict(update=update, steps=update * TRAIN["envs"] * TRAIN["horizon"],
                   episodes=len(returns), mean=float(np.mean(returns)) if returns else None,
                   value_mse=err, energy=economy.energy.tolist(), usage=economy.usage.tolist(),
                   **inference.cost(), **cost)
        return row


def rngs(seed, first, second):
    return (torch.Generator().manual_seed(first + seed), torch.Generator().manual_seed(second + seed))


def train(task, seed, variant, device="cuda", graph=True, smoke=None):
    start = time.perf_counter()
    dest = case_path(task, seed, variant)
    if smoke:
        dest = dest / f"smoke-{smoke}"
    dest.mkdir(parents=True, exist_ok=True)
    checkpoint = dest / "checkpoint.pt"
    if checkpoint.exists() and (dest / "evaluation.json").exists():
        return
    if checkpoint.exists():
        return evaluate_checkpoint(task, seed, variant, dest, smoke)
    torch.manual_seed(seed)
    trainer = Trainer(make_policy(task, variant), device, graph)
    economy = Economy(CAPACITY, seed, variant)
    curves = []
    normal = public.UPDATES[task] if smoke is None else smoke
    phases = [(0, normal, 0)]
    if task == "cards" and smoke is None:
        phases.append((normal, public.CARDS_EXTENDED_UPDATES, 50))
    for begin, end, offset in phases:
        if begin and (dest / "checkpoint-initial.pt").exists():
            saved = torch.load(dest / "checkpoint-initial.pt", map_location="cpu", weights_only=False)
            trainer.inference.load_state_dict(saved["model"])
            trainer.inference.refresh()
            trainer.weights_from_cpu()
            trainer.optimizer.load_state_dict(saved["optimizer"])
            if device == "cuda":
                trainer.optimizer.param_groups[0]["lr"] = trainer.lr
            economy = saved["economy"]
            curves, trainer.headroom = saved["curves"], saved["headroom"]
        if end == normal and len(phases) > 1 and (dest / "checkpoint-initial.pt").exists():
            continue
        rollout = public.Rollout(task, trainer.inference, seed + offset)
        streams = rngs(seed + offset, 21, 41)
        for k in range(begin, end):
            row = trainer.step(rollout, streams, (k - begin) / (end - begin), k + 1, economy)
            curves.append(row)
            if k == 0 or (k + 1) % 16 == 0 or k + 1 == end:
                progress(task, seed, variant, row, end, start, curves)
                public.write_json(dest / "progress.json", dict(curves=curves, events=economy.events))
        rollout.close()
        weights = dict(model=trainer.inference.state_dict(), curves=curves, updates=end, seed=seed,
                       covariance=torch.from_numpy(economy.cov), activity=torch.from_numpy(economy.usage),
                       events=economy.events, elapsed=time.perf_counter() - start)
        if end < phases[-1][1]:
            weights.update(optimizer=trainer.optimizer.state_dict(), economy=economy, headroom=trainer.headroom)
            atomic_save(weights, dest / "checkpoint-initial.pt")
        else:
            atomic_save(weights, checkpoint)
    del trainer
    evaluate_checkpoint(task, seed, variant, dest, smoke)


def progress(task, seed, variant, row, end, start, curves, prefix=""):
    scores = [r["mean"] for r in curves[-8:] if r["mean"] is not None]
    value = float(np.mean(scores)) if scores else float("nan")
    speed = len(curves) * TRAIN["envs"] * TRAIN["horizon"] / (time.perf_counter() - start)
    print(f"{prefix}{task} {variant} s{seed} {row['update']}/{end} return={value:.3f} "
          f"cols={row['columns']} edges={row['edges']} {speed:.0f} transitions/s", flush=True)


def load(task, seed, variant="TBNet", dest=None, tour=False):
    dest = dest or case_path(task, seed, variant)
    name = "tour.pt" if tour else "checkpoint.pt"
    data = torch.load(dest / name, weights_only=True, map_location="cpu")
    capacity = len(data["model"]["alive"])
    policy = make_policy(task, variant, capacity)
    policy.load_state_dict(data["model"])
    policy.refresh()
    return policy.eval(), data


def evaluate_checkpoint(task, seed, variant, dest, smoke=None):
    policy, data = load(task, seed, variant, dest)
    n = EPISODES if smoke is None else 2
    nominal = public.evaluate(task, policy, seed, n)
    ood = public.evaluate(task, policy, seed, n, corrupt=True) if policy.has_continuous else None
    result = dict(task=task, variant=variant, seed=seed, updates=data["updates"],
                  nominal=nominal, ood=ood, cost=policy.cost(),
                  checkpoint_sha256=hashlib.sha256((dest / "checkpoint.pt").read_bytes()).hexdigest())
    public.write_json(dest / "evaluation.json", result)
    print(f"EVALUATION {task} {variant} s{seed} {nominal['mean']:.4f}"
          + (f" fault={ood['mean']:.4f}" if ood is not None else ""), flush=True)


class FlightRouting(Routing):
    """The original causal novelty detector and MemoryCurve v2 lifecycle."""

    def __init__(self, curve, train=False):
        super().__init__(curve, train)
        self.used = None

    def __call__(self, obs, reset, commit=True):
        return super().__call__(obs, reset, commit).astype(np.float32, copy=False)


class FlightEvaluator:
    def __init__(self, policy, curve):
        self.policy = policy
        self.routing = FlightRouting(curve) if curve is not None else None
        self.routes = None
        self.retention = None

    def __call__(self, obs, state, start):
        reset = np.full(len(obs), start, dtype=bool)
        if self.routing is not None:
            obs = self.routing(obs, reset)
        logits, _, state, (route, gamma) = self.policy(
            torch.from_numpy(obs[:, None]), torch.from_numpy(reset[:, None]), state, diagnostics=True)
        self.routes, self.retention = route[:, 0].numpy(), gamma.squeeze(0).numpy() if gamma.ndim == 4 else gamma.numpy()
        return logits[:, 0].softmax(-1).numpy(), state

    def hud(self, i):
        route = self.routes[i] > 0
        edges = float(self.policy.mask[route].float().mean()) if route.any() else 0.
        return dict(routed=int(route.sum()), resident=int(self.policy.alive.sum()), edges=edges,
                    gamma=float(self.retention[:len(route), i][route[:len(self.retention)]].mean()),
                    bank=self.routing.hud(i)[0] if self.routing is not None else 0)


def score(policy, curve, seed, regime, episodes=EPISODES, **kwargs):
    evaluator = FlightEvaluator(policy, curve)
    return public.evaluate("lunar", policy, seed, episodes, regime=regime, evaluator=evaluator, **kwargs)


def extend_policy(policy):
    extended = make_policy("lunar", policy.variant, CAPACITY + BANKS - 1)
    with torch.no_grad():
        for key, source in policy.state_dict().items():
            target = extended.state_dict()[key]
            if source.shape == target.shape:
                target.copy_(source)
            else:
                target[:CAPACITY].copy_(source)
    extended.refresh()
    extended.freeze_grad = True
    return extended


def tour(seed, device="cuda", graph=True, smoke=None):
    dest = case_path("lunar", seed, "TBNet")
    if smoke:
        dest = dest / f"smoke-{smoke}"
    if (dest / "tour.json").exists() and (dest / "tour.pt").exists():
        return
    initial, data = load("lunar", seed, dest=dest)
    torch.manual_seed(seed)
    model = extend_policy(initial)
    trainer = Trainer(model, device, graph)
    curve = MemoryCurve()
    economy = Economy(model.capacity, seed + 10, "TBNet")
    economy.cov[:CAPACITY] = data["covariance"].numpy()
    economy.usage[:CAPACITY] = data["activity"].numpy()
    updates = TOUR_UPDATES if smoke is None else smoke
    episodes = EPISODES if smoke is None else 2
    before, after, rows = [], [], []
    streams = rngs(seed, 1201, 1301)
    start = time.perf_counter()
    for regime in range(4):
        before.append(score(model, curve, seed, regime, episodes))
        rollout = public.Rollout("lunar", model, seed + 10, regime)
        routing = FlightRouting(curve, train=True)
        for k in range(updates):
            prev_open = curve.open
            update = regime * updates + k + 1
            row = trainer.step(rollout, streams, k / updates, update, economy, routing, plastic=False)
            rows.append(row)
            curve.finish_update(routing.winner, routing.samples)
            routing.samples = 0
            if prev_open != curve.open or any(curve.banks[i] is None and (model.bank == i).any()
                                              for i in range(1, BANKS)):
                removed = []
                born = []
                for bank in range(1, BANKS):
                    col = CAPACITY + bank - 1
                    if curve.banks[bank] is None and model.alive[col]:
                        model.alive[col], model.admit[col], model.bank[col] = False, 0., 0
                        removed.append(col)
                if curve.open not in (0, None) and prev_open != curve.open:
                    col = CAPACITY + curve.open - 1
                    # Pick an already consolidated parent by measured usage from
                    # the nominal voting cohort. No regime ID reaches the model.
                    parent = int(np.where(model.alive[:CAPACITY].numpy(),
                                          economy.usage[:CAPACITY], -np.inf).argmax())
                    economy.birth(model, parent, col, update, curve.open)
                    born.append(col)
                model.trained.copy_(model.alive & (model.bank == (-1 if curve.open is None else curve.open)))
                model.refresh()
                clear_slots(trainer.model, trainer.optimizer, list(range(model.capacity)), set())
                clear_state(rollout, removed + born, set())
                trainer.weights_from_cpu()
            if (k + 1) % 16 == 0 or k + 1 == updates:
                progress("lunar", seed, "TBNet", row, (regime + 1) * updates, start, rows, f"tour R{regime} ")
        rollout.close()
        after.append(score(model, curve, seed, regime, episodes))
        if regime == 0 and curve.open == 0:
            curve.freeze()
            model.trained.zero_()
            clear_slots(trainer.model, trainer.optimizer, list(range(model.capacity)), set())
            trainer.weights_from_cpu()
    if curve.open is not None:
        curve.freeze()
    model.trained.zero_()
    returned = [score(model, curve, seed, regime, episodes) for regime in range(4)]
    atomic_save(dict(model=model.state_dict()), dest / "tour.pt")
    public.write_json(dest / "tour.json", dict(updates=updates, before=before, after=after,
                                              returned=returned, events=curve.events,
                                              structure=economy.events, routing=curve.snapshot(),
                                              cost=model.cost(), curves=rows))
    print(f"TOUR lunar TBNet s{seed} {[r['mean'] for r in returned]}", flush=True)


def verify_reference():
    summary = json.loads((public.ROOT / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary["trainer"] == TRAIN
    assert summary["budgets"] == dict(public.UPDATES, cards=public.CARDS_EXTENDED_UPDATES)
    assert summary["seeds"] == list(SEEDS) and summary["evaluation_episodes"] == EPISODES
    for task, entry in summary["tasks"].items():
        assert entry["env_id"] == public.TASKS[task]
        counts = [m["cost"]["parameters"] for m in entry["models"].values()]
        count = make_policy(task, "TBNet").cost()["parameters"]
        assert 53_000 <= count <= 64_000 and all(.90 <= count / other <= 1.10 for other in counts)
        if task == "lunar":
            assert all(r["tour"]["updates"] == TOUR_UPDATES for m in entry["models"].values()
                       for r in m["trials"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "tour"))
    parser.add_argument("task", choices=tuple(public.TASKS))
    parser.add_argument("seed", choices=SEEDS, type=int)
    parser.add_argument("variant", choices=VARIANTS, nargs="?", default="TBNet")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--smoke", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.device == "cuda" and not args.no_graph:
        torch.autograd.graph.set_override_stale_capture_stream(True)
    verify_reference()
    if args.stage == "tour":
        if args.task != "lunar" or args.variant != "TBNet":
            parser.error("tour requires lunar TBNet")
        tour(args.seed, args.device, not args.no_graph, args.smoke)
    else:
        train(args.task, args.seed, args.variant, args.device, not args.no_graph, args.smoke)


if __name__ == "__main__":
    main()
