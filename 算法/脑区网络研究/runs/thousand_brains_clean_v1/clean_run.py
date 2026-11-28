"""Train TBNet-Clean with the saved paired PPO settings and only nominal inputs."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import public_benchmark as public
from clean_model import CAPACITY, INTERVAL, WARMUP, CleanPolicy, Economy


HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / ".cache" / HERE.name
SEEDS = (0, 1, 2)
EPISODES = 32
TRAIN = public.TRAIN
BUDGETS = dict(public.UPDATES, cards=public.CARDS_EXTENDED_UPDATES)
CLEAN, FIXED = "TBNet-Clean", "TBNet-Clean-Fixed12"


def case_path(task, seed, family=CLEAN):
    return RAW / f"{task}-{family}-s{seed}"


def make_policy(task, family=CLEAN, capacity=CAPACITY):
    env = public.make_env(task)
    try:
        encoding = public.Observation(env.observation_space)
        return CleanPolicy(len(encoding.continuous), int(env.action_space.n), family == FIXED, capacity)
    finally:
        env.close()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_save(data, path):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def load(task, seed, family=CLEAN, dest=None, tour=False):
    dest = dest or case_path(task, seed, family)
    weights = torch.load(dest / ("tour.pt" if tour else "checkpoint.pt"),
                         map_location="cpu", weights_only=True)
    model = make_policy(task, family, len(weights["model"]["alive"]))
    model.load_state_dict(weights["model"])
    model.refresh()
    return model.eval(), weights


def ppo_terms(logits, value, action, old, adv, target):
    lp = logits.log_softmax(-1)
    ratio = (lp.gather(-1, action[..., None])[..., 0] - old).exp()
    clipped = ratio.clamp(1 - TRAIN["clip"], 1 + TRAIN["clip"])
    policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
    entropy = -(lp.exp() * lp).sum(-1).mean()
    mse = F.mse_loss(value, target)
    return policy_loss + TRAIN["value"] * mse - TRAIN["entropy"] * entropy, mse


class Updater(public.PPOUpdater):
    def optimize(self, *inputs):
        obs, cut, action, old, adv, target, *state = inputs
        logits, value, _ = self.model(obs, cut, state)
        loss, mse = ppo_terms(logits, value, action, old, adv, target)
        loss = loss + self.model.penalty
        self.model.penalty = None
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), TRAIN["grad"])
        self.optimizer.step()
        return loss.detach(), mse.detach()

    def __call__(self, *inputs):
        if not self.use_graph or self.warmed < 3:
            self.warmed += 1
            self.loss, self.mse = self.optimize(*inputs)
            return self.loss
        if self.graph is None:
            self.buffers = tuple(value.clone() for value in inputs)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.loss, self.mse = self.optimize(*self.buffers)
        else:
            for dst, src in zip(self.buffers, inputs):
                dst.copy_(src)
        self.graph.replay()
        return self.loss

    def invalidate(self):
        if self.graph is not None:
            self.optimizer.zero_grad(set_to_none=True)
            self.graph = self.buffers = self.loss = self.mse = None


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

    def sync(self):
        if self.model.limit != self.inference.limit:
            self.updater.invalidate()
            self.model.limit = self.inference.limit
        self.model.load_state_dict(self.inference.state_dict())

    @torch.no_grad()
    def clear_moments(self, columns=(), edges=()):
        for param in self.model.parameters():
            for value in self.optimizer.state.get(param, {}).values():
                if value.shape != param.shape:
                    continue
                if len(columns):
                    value[columns] = 0
                if edges and param is self.model.edge_weight:
                    value[tuple(zip(*edges))] = 0

    def salience(self, batch, state):
        """PPO gradient at zero for inactive weights, without an optimizer step."""
        model = self.model
        c = model.limit
        weight = (model.edge_weight[:c].detach() * model.mask[:c]).requires_grad_()
        obs, cut, action, old, adv, target = (x.to(self.device) for x in batch)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        # One reproducible probe over the clean rollout, with no draws from the
        # paired PPO minibatch/sampling random streams.
        state = tuple(x.to(self.device).detach().clone() for x in state)
        logits, critic, _ = model(obs, cut, state, probe=weight)
        loss, _ = ppo_terms(logits, critic, action, old, adv, target)
        result = torch.autograd.grad(loss, weight)[0].detach().cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite RigL probe")
        return result

    def step(self, rollout, rngs, fraction, update, economy, routing=None, plastic=True):
        minibatches, actions = rngs
        model, inference = self.model, self.inference
        inference.capture, inference.capture_limit = [], TRAIN["envs"]
        batch, initial, returns = rollout.collect(actions, TRAIN["horizon"], routing)
        captures, inference.capture = inference.capture[:TRAIN["horizon"]], None
        assert len(captures) == TRAIN["horizon"]
        lr = TRAIN["lr"] * (1 - .85 * fraction)
        if isinstance(self.lr, torch.Tensor):
            self.lr.fill_(lr)
        else:
            self.optimizer.param_groups[0]["lr"] = lr
        model.cost_scale.fill_(min(1., max(0., (update - WARMUP) / WARMUP)))
        public.update_policy(self.updater, batch, initial, minibatches, self.device)
        mse = float(self.updater.mse)
        self.headroom = mse if self.headroom is None else .90 * self.headroom + .10 * mse
        inference.load_state_dict(model.state_dict())
        cost = economy.observe(inference, captures)
        if plastic and update >= WARMUP and update % INTERVAL == 0:
            salience = self.salience(batch, initial)
            edges = economy.rewire(inference, update, salience)
            cols = economy.mitosis(inference, update, self.headroom)
            self.clear_moments(cols, edges)
            if cols:
                with torch.inference_mode():
                    rollout.state[0][:, cols] = 0
        self.sync()
        return dict(update=update, steps=update * TRAIN["envs"] * TRAIN["horizon"],
                    episodes=len(returns), mean=float(np.mean(returns)) if returns else None,
                    value_mse=mse, energy=economy.energy.tolist(), usage=economy.usage.tolist(),
                    **inference.cost(), **cost)


def streams(seed, first, second):
    return (torch.Generator().manual_seed(first + seed), torch.Generator().manual_seed(second + seed))


def progress(name, rows, end, t0):
    row = rows[-1]
    scores = [r["mean"] for r in rows[-8:] if r["mean"] is not None]
    speed = len(rows) * TRAIN["envs"] * TRAIN["horizon"] / (time.perf_counter() - t0)
    print(f"{name} {row['update']}/{end} return={np.mean(scores) if scores else float('nan'):.3f} "
          f"cols={row['columns']} edges={row['edges']} {speed:.0f} transitions/s", flush=True)


def train(task, seed, family, device="cuda", graph=True, smoke=None):
    start = time.perf_counter()
    dest = case_path(task, seed, family)
    if smoke:
        dest = dest / f"smoke-{smoke}"
    dest.mkdir(parents=True, exist_ok=True)
    checkpoint = dest / "checkpoint.pt"
    if checkpoint.exists():
        return
    torch.manual_seed(seed)
    trainer = Trainer(make_policy(task, family), device, graph)
    economy = Economy(CAPACITY, seed)
    curves = []
    nominal = public.UPDATES[task] if smoke is None else smoke
    phases = [(0, nominal, 0)]
    if task == "cards" and smoke is None:
        phases.append((nominal, BUDGETS[task], 50))
    first_checkpoint = dest / "checkpoint-initial.pt"
    if first_checkpoint.exists() and len(phases) == 2:
        saved = torch.load(first_checkpoint, map_location="cpu", weights_only=False)
        trainer.inference.load_state_dict(saved["model"])
        trainer.inference.refresh()
        trainer.sync()
        trainer.optimizer.load_state_dict(saved["optimizer"])
        if device == "cuda":
            trainer.optimizer.param_groups[0]["lr"] = trainer.lr
        economy, curves, trainer.headroom = saved["economy"], saved["curves"], saved["headroom"]
        phases = phases[1:]
    for begin, end, offset in phases:
        rollout = public.Rollout(task, trainer.inference, seed + offset)
        rngs = streams(seed + offset, 21, 41)
        try:
            for k in range(begin, end):
                row = trainer.step(rollout, rngs, (k - begin) / (end - begin), k + 1,
                                   economy, plastic=family != FIXED)
                curves.append(row)
                if k == begin or (k + 1) % 16 == 0 or k + 1 == end:
                    progress(f"{task} {family} s{seed}", curves, end, start)
                    public.write_json(dest / "progress.json", dict(curves=curves, events=economy.events))
        finally:
            rollout.close()
        saved = dict(model=trainer.inference.state_dict(), curves=curves, updates=end, seed=seed,
                     usage=economy.usage.tolist(), events=economy.events,
                     elapsed=time.perf_counter() - start)
        if end == phases[-1][1]:
            atomic_save(saved, checkpoint)
        else:
            saved.update(optimizer=trainer.optimizer.state_dict(), economy=economy, headroom=trainer.headroom)
            atomic_save(saved, first_checkpoint)


def verify_reference():
    public_data = json.loads((public.ROOT / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert public_data["trainer"] == TRAIN and public_data["budgets"] == BUDGETS
    assert public_data["seeds"] == list(SEEDS) and public_data["evaluation_episodes"] == EPISODES
    for task, entry in public_data["tasks"].items():
        assert entry["env_id"] == public.TASKS[task]
        count = make_policy(task).cost()["parameters"]
        assert 53_000 <= count <= 64_000
        assert all(.90 <= count / m["cost"]["parameters"] <= 1.10 for m in entry["models"].values())


def configure(device="cpu", graph=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    if device == "cuda" and graph:
        torch.autograd.graph.set_override_stale_capture_stream(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(public.TASKS))
    parser.add_argument("seed", choices=SEEDS, type=int)
    parser.add_argument("family", choices=(CLEAN, FIXED), nargs="?", default=CLEAN)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--smoke", type=int)
    args = parser.parse_args()
    configure(args.device, not args.no_graph)
    verify_reference()
    train(args.task, args.seed, args.family, args.device, not args.no_graph, args.smoke)


if __name__ == "__main__":
    main()
