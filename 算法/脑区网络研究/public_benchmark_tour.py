"""Streaming regime acquisition with the same PPO loop and no past-regime buffer."""

from dataclasses import asdict, dataclass
import argparse
import copy
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from public_benchmark import (TRAIN, PPOUpdater, Rollout, evaluate, load, path_for,
                              update_policy, write_json)
from public_benchmark_models import HEAD, MODELS, predcode


CAPACITY = 5
TOUR_UPDATES = 128
S_PROB, S_CONS, S_MAX = 800., 12000., 128000.
MIN_GAP, CONFIRM, MAX_AGE, MIN_AGE = 256, 16, 8400, 3600


@dataclass
class Bank:
    signature: np.ndarray
    start: int
    generation: int
    stability: float = S_PROB
    age: int = 0
    frozen: bool = False
    streak: int = 0
    quality: float = 0.
    wake: float = 0.
    evidence: bool = False
    ppo_samples: int = 0
    ppo_tick: int = 0

    def retention(self):
        return np.float32(self.stability) / np.float32(self.stability + self.age)


class MemoryCurve:
    """Residual-only v2 lifespan arithmetic, with PPO acquisition evidence."""

    def __init__(self):
        self.banks = [None] * CAPACITY
        self.gen = [0] * CAPACITY
        self.open = 0
        self.clock = 0
        self.scale = np.ones(1)
        self.pending = None
        self.events = []

    def snapshot(self):
        banks = []
        for bank in self.banks:
            if bank is None:
                banks.append(None)
            else:
                item = asdict(bank)
                item["signature"] = item["signature"].tolist()
                for name, value in item.items():
                    if isinstance(value, np.generic):
                        item[name] = value.item()
                banks.append(item)
        return dict(banks=banks, scale=self.scale.tolist(), clock=self.clock)

    @classmethod
    def from_snapshot(cls, data):
        curve = cls()
        curve.clock, curve.scale, curve.open = data["clock"], np.asarray(data["scale"]), None
        for i, item in enumerate(data["banks"]):
            if item is not None:
                curve.banks[i] = Bank(**{**item, "signature": np.asarray(item["signature"])})
        return curve

    def distances(self, signatures):
        active = [i for i, bank in enumerate(self.banks) if bank is not None]
        p = np.stack([self.banks[i].signature for i in active])
        distance = np.mean(((signatures[:, None] - p) / self.scale) ** 2, axis=-1)
        return np.asarray(active), distance

    def retire(self, index, kind):
        bank = self.banks[index]
        self.events.append([self.clock, kind, index, bank.generation, float(bank.retention()),
                            float(bank.stability)])
        if index == self.open:
            self.open = None
        self.banks[index] = None
        self.gen[index] += 1

    def route(self, signatures):
        if self.banks[0] is None:
            return np.zeros(len(signatures), dtype=np.intp)
        allowed, distance = self.distances(signatures)
        return allowed[distance.argmin(1)]

    def tick(self, signatures):
        sample = signatures.mean(0)
        spread = np.maximum(signatures.std(0) / math.sqrt(len(signatures)), .00005)
        if self.banks[0] is None:
            self.banks[0] = Bank(sample.copy(), self.clock, 0, stability=S_CONS)
            self.scale = spread
        active, distances = self.distances(sample[None])
        order = np.argsort(distances[0], kind="stable")
        best = int(active[order[0]])
        distance = float(distances[0, order[0]])
        second = float(distances[0, order[1]]) if len(order) > 1 else 1e6
        if self.open == best:
            bank = self.banks[best]
            bank.signature += .0035 * (sample - bank.signature)
            if best == 0:
                self.scale += .0035 * (spread - self.scale)
        for i, bank in enumerate(self.banks):
            if i == 0 or bank is None:
                continue
            selected = i == best
            matched = distance <= 1.12
            if selected and ((i == self.open and not bank.frozen)
                             or (matched and bank.age < MIN_GAP)):
                bank.age = 0
                continue
            if selected and bank.frozen and self.open is None and matched and self.pending is None:
                if bank.streak == 0:
                    bank.wake = bank.retention()
                bank.evidence |= distance < .65
                if bank.streak < CONFIRM:
                    margin = (min(4., second) - min(4., distance)) * .25
                    bank.quality += np.float32(max(0., margin) * (1 - .25 * distance))
                    bank.streak += 1
                if bank.streak >= CONFIRM and bank.evidence:
                    gap = np.float32(1) - bank.wake
                    old = bank.stability
                    boost = np.float32(3) * gap * gap * np.float32(bank.quality / bank.streak)
                    bank.stability = min(S_MAX, np.float32(old) * (np.float32(1) + boost))
                    if bank.stability > old:
                        self.events.append([self.clock, "spacing", i, bank.generation,
                                            float(bank.wake), float(old), float(bank.stability)])
                    bank.age = bank.streak = 0
                    bank.wake = bank.quality = 0.
                    bank.evidence = False
                    continue
                bank.age += 1
                continue
            bank.streak = 0
            bank.wake = bank.quality = 0.
            bank.evidence = False
            bank.age += 1
            threshold = .10 if bank.frozen else .15
            protected = (i == self.open and self.clock - bank.start < MAX_AGE and
                         bank.ppo_tick > 0 and self.clock - bank.ppo_tick <= 64)
            if not selected and bank.retention() < threshold and not protected:
                self.retire(i, "natural_death")
        if self.open is None and self.clock % 32 == 0:
            if distance <= 1.12:
                self.pending = None
            elif self.pending is None:
                self.pending = (sample.copy(), 1)
            else:
                previous, count = self.pending
                similar = float(np.mean(((sample - previous) / self.scale) ** 2)) < .65
                self.pending = (sample.copy(), count + 1 if similar else 1)
        self.clock += 1
        return best

    def finish_update(self, winner, samples):
        """Promote and recruit between PPO batches, preserving transition routes."""
        if self.open is not None:
            bank = self.banks[self.open]
            bank.ppo_samples += samples
            if samples:
                bank.ppo_tick = self.clock
            age = self.clock - bank.start
            if age >= MAX_AGE or (age >= MIN_AGE and bank.ppo_samples >= 600):
                self.freeze()
            return
        if self.pending is None or self.pending[1] < 2:
            return
        choices = [i for i in range(1, CAPACITY) if self.banks[i] is None]
        if choices:
            slot = choices[0]
        else:
            indices = [i for i in range(1, CAPACITY) if i != winner]
            slot = min(indices, key=lambda i: self.banks[i].retention() *
                       (self.banks[i].stability / S_CONS) ** 2)
            self.retire(slot, "pressure_eviction")
        self.banks[slot] = Bank(self.pending[0], self.clock, self.gen[slot])
        self.open = slot
        self.pending = None
        self.events.append([self.clock, "recruit", slot, self.gen[slot], 1., S_PROB])

    def freeze(self):
        bank = self.banks[self.open]
        bank.frozen = True
        bank.stability = max(bank.stability, S_CONS)
        self.events.append([self.clock, "consolidate", self.open, bank.generation,
                            float(bank.retention()), float(bank.stability)])
        self.open = None


class Signature:
    """Per-flight causal innovations. No actuator, regime or privileged state input."""

    def __init__(self):
        self.x = self.dx = self.stats = None

    def step(self, obs, cut, commit=True):
        if self.x is None:
            self.x = obs.copy()
            self.dx = np.zeros_like(obs)
            self.stats = np.zeros((len(obs), 3 * obs.shape[-1]), dtype=np.float32)
        diff = np.where(cut[:, None], 0., obs - self.x)
        error = np.clip(diff - .925 * self.dx, -.45, .45)
        instant = np.column_stack((error, np.abs(error), np.abs(diff)))
        out = self.stats + .004 * (instant - self.stats)
        out[cut] = 0.
        if commit:
            self.x = obs.copy()
            self.dx, self.stats = diff, out
        return out


class Routing:
    extra_dim = CAPACITY

    def __init__(self, curve, train=False):
        self.curve = curve
        self.train = train
        self.stream = Signature()
        self.selected = None
        self.winner = 0
        self.samples = 0
        self.eye = np.eye(CAPACITY, dtype=np.float32)

    def __call__(self, obs, reset, commit=True):
        signature = self.stream.step(obs, reset, commit)
        if self.train and commit:
            self.winner = self.curve.tick(signature)
        ids = self.curve.route(signature)
        if commit:
            self.selected = ids
            self.samples += int((ids == self.curve.open).sum())
        return np.column_stack((obs, self.eye[ids]))

    def terminal(self, obs, ids):
        return np.column_stack((obs, self.eye[self.selected[ids]]))

    def hud(self, i):
        idx = int(self.selected[i])
        bank = self.curve.banks[idx]
        if bank is None:
            return [0, 1., float(S_CONS)]
        return [idx, 1. if idx == 0 else float(bank.retention()), float(bank.stability)]


class BankPolicy(nn.Module):
    """Fixed-capacity residual actor-critic heads around a frozen nominal core."""

    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.base.eval()
        self.extra = nn.Parameter(torch.zeros(CAPACITY, HEAD + 1, base.actor.out_features + 1))
        self.register_buffer("frozen", torch.zeros_like(self.extra))
        self.register_buffer("open", torch.zeros(CAPACITY, 1, 1, dtype=torch.bool))
        self.open[0] = True

    def initial(self, batch, device):
        return self.base.initial(batch, device)

    def forward(self, obs, reset, state):
        base = self.base
        raw, route = obs.split((base.obs, CAPACITY), -1)
        filtered = []
        sensor = state[1:6]
        for x, cut in zip(raw.unbind(1), reset.unbind(1)):
            clean, sensor = predcode(x, cut, sensor, base.continuous)
            filtered.append(clean)
        x = base.enc(torch.stack(filtered, 1)).tanh()
        core, (state_col,) = base.freetopo(x, reset, state)
        head = (base.skip(x) + base.mix(core)).tanh()
        weights = torch.where(self.open, self.extra, self.frozen)
        adjust = torch.einsum("...i,bio->...bo", F.pad(head, (0, 1), value=1.), weights)
        adjust = (adjust * route[..., None]).sum(-2)
        value = base.value(head).squeeze(-1) + adjust[..., 0]
        return base.actor(head) + adjust[..., 1:], value, (state_col, *sensor)

    @torch.no_grad()
    def update_banks(self, previous, current, optimizer):
        if previous == current:
            return
        if previous is not None:
            self.frozen[previous].copy_(self.extra[previous])
        self.open.zero_()
        if current is not None:
            self.extra[current].zero_()
            for value in optimizer.state.get(self.extra, {}).values():
                if value.shape == self.extra.shape:
                    value[current].zero_()
            self.open[current] = True


class Evaluator:
    def __init__(self, model, curve):
        self.model = model
        self.routing = Routing(curve)

    def __call__(self, obs, state, start):
        cut = np.full(len(obs), start, dtype=bool)
        x = self.routing(obs, cut)
        logits, _, state = self.model(torch.from_numpy(x[:, None]), torch.from_numpy(cut[:, None]),
                                      state)
        return logits[:, 0].softmax(-1).numpy(), state

    def hud(self, i):
        return self.routing.hud(i)


def score(model, curve, seed, regime, **kwargs):
    evaluator = Evaluator(model, curve) if curve is not None else None
    return evaluate("lunar", model, seed, regime=regime, evaluator=evaluator, **kwargs)


def run(family, seed, device="cuda", updates=TOUR_UPDATES):
    torch.manual_seed(seed)
    dest = path_for("lunar", family, seed)
    if (dest / "tour.json").exists() and (dest / "tour.pt").exists():
        if json.loads((dest / "tour.json").read_text())["updates"] == updates:
            return
    initial, data = load("lunar", family, seed)
    curve = MemoryCurve() if family == "FreeTopo" else None
    inference = BankPolicy(initial) if curve is not None else initial
    model = copy.deepcopy(inference).to(device)
    lr = torch.tensor(TRAIN["lr"], device=device)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=lr, eps=1e-5, fused=device == "cuda", capturable=device == "cuda")
    if curve is None:
        optimizer.load_state_dict(data["optimizer"])
        optimizer.param_groups[0]["lr"] = lr
    updater = PPOUpdater(model, optimizer, device, True)
    minibatches = torch.Generator().manual_seed(1201 + seed)
    actions = torch.Generator().manual_seed(1301 + seed)
    before, after = [], []
    for regime in range(4):
        before.append(score(inference, curve, seed, regime))
        # Fresh simulator streams. Policy parameters and existing optimizer state persist.
        rollout = Rollout("lunar", inference, seed + 10, regime)
        route = Routing(curve, train=True) if curve is not None else None
        for k in range(updates):
            batch, state, returns = rollout.collect(actions, TRAIN["horizon"], route)
            lr.fill_(TRAIN["lr"] * (1 - .85 * k / updates))
            update_policy(updater, batch, state, minibatches, device)
            if route is not None:
                previous = curve.open
                curve.finish_update(route.winner, route.samples)
                model.update_banks(previous, curve.open, optimizer)
                route.samples = 0
            inference.load_state_dict(model.state_dict())
            if (k + 1) % 16 == 0 or k + 1 == updates:
                print(f"{family} seed={seed} regime={regime} {k+1}/{updates} "
                      f"rollout_R={np.mean(returns) if returns else math.nan:.2f}", flush=True)
        rollout.close()
        after.append(score(inference, curve, seed, regime))
        # Freeze nominal at the end of its budget. Subsequent banks use age and
        # evidence gates and can span transitions without access to the regime ID.
        if regime == 0 and curve is not None and curve.open == 0:
            curve.freeze()
            model.update_banks(0, None, optimizer)
            inference.load_state_dict(model.state_dict())
    returned = [score(inference, curve, seed, regime) for regime in range(4)]
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(inference.state_dict(), dest / "tour.pt")
    write_json(dest / "tour.json", dict(updates=updates, before=before, after=after,
                                      returned=returned, events=curve.events if curve else [],
                                      routing=curve.snapshot() if curve else None,
                                      parameters=sum(p.numel() for p in inference.parameters())))


def load_tour(family, seed):
    initial, _ = load("lunar", family, seed)
    dest = path_for("lunar", family, seed)
    weights = torch.load(dest / "tour.pt", weights_only=True, map_location="cpu")
    routing = json.loads((dest / "tour.json").read_text())["routing"]
    curve = MemoryCurve.from_snapshot(routing) if routing is not None else None
    model = BankPolicy(initial) if curve is not None else initial
    model.load_state_dict(weights)
    return model.eval(), curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=MODELS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--updates", type=int, default=TOUR_UPDATES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    run(args.family, args.seed, updates=args.updates)


if __name__ == "__main__":
    main()
