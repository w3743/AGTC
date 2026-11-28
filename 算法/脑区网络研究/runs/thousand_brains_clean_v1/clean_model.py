"""Offline homogeneous actor-critic columns with sharp recurrent connections."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from public_benchmark_models import entmax15


WIDTH = 24
INITIAL_FAN_IN = 8
CAPACITY = 12
INITIAL_COLUMNS = 4
WARMUP = 32
INTERVAL = 16
EDGE_L1 = 5e-4


class CleanPolicy(nn.Module):
    def __init__(self, obs, actions, fixed=False, capacity=CAPACITY):
        super().__init__()
        self.obs, self.actions, self.fixed, self.capacity = obs, actions, fixed, capacity
        self.limit = CAPACITY if fixed else INITIAL_COLUMNS
        self.freeze_grad = False
        self.capture = None
        self.capture_limit = 0
        self.register_buffer("alive", torch.arange(capacity) < self.limit)
        self.register_buffer("admit", self.alive.float())
        self.register_buffer("trained", self.alive.clone())
        self.register_buffer("bank", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("cost_scale", torch.tensor(0.))
        c, h, a = capacity, WIDTH, actions
        target = 55_200 + 150 * max(0, a - 4)
        overhead = (obs + 1) * (h + 1) + h * h + a + 1
        self.hidden = v = (target // CAPACITY - overhead) // (h + a + 2)
        sources = torch.rand(c, h, h).argsort(-1)[..., :INITIAL_FAN_IN]
        mask = torch.zeros(c, h, h, dtype=torch.bool).scatter_(-1, sources, True)
        self.register_buffer("mask", torch.ones_like(mask) if fixed else mask)
        self.edge_weight = nn.Parameter(torch.empty(c, h, h).uniform_(-.30, .30))
        self.drive = nn.Parameter(torch.empty(c, obs + 1, h).uniform_(-1 / obs**.5, 1 / obs**.5))
        self.mid = nn.Parameter(torch.empty(c, h + 1, v).uniform_(-1 / h**.5, 1 / h**.5))
        self.vote = nn.Parameter(torch.empty(c, v + 1, a + 1).uniform_(-1 / v**.5, 1 / v**.5))
        self.route = nn.Parameter(torch.empty(c, obs + 1).uniform_(-.65 / obs**.5, .65 / obs**.5))
        with torch.no_grad():
            self.edge_weight.masked_fill_(~self.mask, 0.)
            self.vote[..., :a].mul_(.01)
            self.vote[:, -1].zero_()
            self.route[:, -1].zero_()

    def refresh(self):
        self.limit = int((self.alive & (self.admit > 0)).nonzero().max()) + 1

    def initial(self, batch, device):
        return (torch.zeros(batch, self.capacity, WIDTH, device=device),)

    def local(self, parameter):
        parameter = parameter[:self.limit]
        if self.freeze_grad:
            train = self.trained[:self.limit].reshape((-1,) + (1,) * (parameter.ndim - 1))
            parameter = torch.where(train, parameter, parameter.detach())
        return parameter

    def routing(self, obs, banks=None):
        w = self.local(self.route)
        scores = F.pad(F.linear(obs.clamp(-3, 3), w[:, :-1], w[:, -1]),
                       (0, self.capacity - self.limit))
        allowed = self.alive & (self.admit > 0)
        if banks is not None:
            allowed = allowed & ((self.bank == 0) | (self.bank == banks[..., None]))
        return entmax15((scores - 2.2 * (1 - self.admit)).masked_fill(~allowed, -1e5))

    def forward(self, obs, reset, state, *, diagnostics=False, probe=None):
        banks = obs[..., self.obs:].argmax(-1) if obs.shape[-1] > self.obs else None
        obs = obs[..., :self.obs]
        routes = self.routing(obs, banks)
        c, b, t = self.limit, *obs.shape[:2]
        h = state[0][:, :c].transpose(0, 1).contiguous()
        weight = self.local(self.edge_weight) * self.mask[:c] if probe is None else probe
        drive, mid, vote = (self.local(w) for w in (self.drive, self.mid, self.vote))
        pre = (torch.mm(obs.reshape(b * t, self.obs), drive[:, :-1].transpose(0, 1).reshape(self.obs, -1))
               .reshape(b, t, c, WIDTH).permute(1, 2, 0, 3) + drive[:, None, -1])
        support = routes[..., :c].permute(1, 2, 0).unsqueeze(-1) > 0
        history = []
        for drive_t, cut, active in zip(pre, reset.unbind(1), support):
            h = h * ~cut[None, :, None]
            current = (drive_t + torch.bmm(h, weight.transpose(1, 2))).tanh()
            h = torch.where(active, current, h)
            history.append(h)
        features = torch.stack(history, dim=2).reshape(c, b * t, WIDTH)
        hidden = (torch.bmm(features, mid[:, :-1]) + mid[:, None, -1]).tanh()
        votes = (torch.bmm(hidden, vote[:, :-1]) + vote[:, None, -1]).reshape(c, b, t, -1)
        padded = F.pad(votes, (0, 0, 0, 0, 0, 0, 0, self.capacity - c))
        out = (routes.unsqueeze(-1) * padded.permute(1, 2, 0, 3)).sum(-2)
        inactive = state[0][:, c:] * ~reset.any(1)[:, None, None]
        state = (torch.cat((h.transpose(0, 1), inactive), 1),)
        if self.capture is not None and b == self.capture_limit and t == 1:
            self.capture.append((routes[:, 0], votes[:, :, 0].transpose(0, 1)))
        if diagnostics:
            return out[..., :-1], out[..., -1], state, routes
        if self.training and probe is None:
            live = self.mask[:c] & (self.alive[:c] & self.trained[:c])[:, None, None]
            edge_l1 = (self.local(self.edge_weight).abs() * live).sum() / live.sum().clamp_min(1)
            self.penalty = self.cost_scale * EDGE_L1 * edge_l1
        return out[..., :-1], out[..., -1], state

    @torch.no_grad()
    def split(self, parent, child, generator, bank=0):
        for p in self.parameters():
            p[child].copy_(p[parent])
        self.mask[child].copy_(self.mask[parent])
        noise = torch.randn(self.drive[child].shape, generator=generator, device="cpu")
        self.drive[child].add_(noise.to(self.drive.device), alpha=.007)
        self.alive[child] = self.trained[child] = True
        self.admit[child], self.bank[child] = 0., bank
        self.refresh()

    def cost(self):
        resident = sum(p.numel() for p in self.parameters())
        per_col = resident // self.capacity
        count = int(self.alive.sum())
        trained = int((self.alive & self.trained).sum())
        edges = int(self.mask[self.alive].sum())
        return dict(parameters=resident, per_column=per_col, active_parameters=count * per_col,
                    trainable_parameters=trained * per_col, frozen_parameters=(count - trained) * per_col,
                    columns=count, edges=edges, edge_fraction=edges / (count * WIDTH**2))

    def macs(self, routes):
        col = self.obs * WIDTH + WIDTH * self.hidden + (self.hidden + 1) * (self.actions + 1)
        live = routes > 0
        edges = live @ self.mask.sum((1, 2)).numpy()
        count = live.sum(-1)
        router = self.limit * self.obs
        packed = router + self.limit * (col + WIDTH**2)
        effective = router + count * col + edges
        return dict(effective_macs=float(effective.mean()), packed_macs=packed,
                    routed_columns=float(count.mean()), routed_edges=float(edges.mean()))


class Economy:
    """Usage and vote energy fund mitosis. PPO gradients rank dormant edges."""

    def __init__(self, capacity, seed):
        self.energy, self.usage = np.zeros(capacity), np.zeros(capacity)
        self.age = np.zeros(capacity, dtype=np.int64)
        self.rng = np.random.default_rng(seed + 52_007)
        self.generator = torch.Generator().manual_seed(seed + 52_019)
        self.events = []

    @torch.no_grad()
    def observe(self, model, captures):
        route, vote = (torch.stack(x) for x in zip(*captures))
        c, steps = model.limit, len(route)
        decay = .995
        w = decay ** torch.arange(steps - 1, -1, -1) * (1 - decay)
        mix = route[..., :c]
        incoming = (mix * vote.square().mean(-1).sqrt()).mean(1)
        self.usage[:c] = decay**steps * self.usage[:c] + (w[:, None] * mix.mean(1)).sum(0).numpy()
        tax = .024 + .042 * model.mask[:c].float().mean((1, 2)).numpy()
        self.energy[:c] = np.clip(decay**steps * self.energy[:c]
                                  + 3 * (w[:, None] * incoming).sum(0).numpy()
                                  - (1 - decay**steps) * tax, -.25, 1.)
        live = model.alive & model.trained
        macs = model.macs(route.flatten(0, 1).numpy())
        self.age[live.numpy()] += 1
        model.admit[live] = (model.admit[live] + 1 / 12).clamp_max(1)
        model.refresh()
        return macs

    @torch.no_grad()
    def rewire(self, model, update, salience):
        changed = []
        for col in (model.alive & model.trained).nonzero().flatten().tolist():
            mask, weight = model.mask[col].numpy(), model.edge_weight[col].numpy()
            flat_mask, flat_weight = mask.ravel(), weight.ravel()
            indices = np.flatnonzero(flat_mask)
            weak = indices[np.argsort(np.abs(flat_weight[indices]), kind="stable")]
            fan = mask.sum(1)
            # Up to 10 net prunes/checkpoint down toward five edges/unit, plus
            # five replacement edges. Keep at least two inputs per destination.
            budget = 5 + min(10, max(0, len(indices) - 5 * WIDTH))
            pruned = []
            for slot in weak:
                dest = slot // WIDTH
                if fan[dest] > 2:
                    fan[dest] -= 1
                    pruned.append(slot)
                    if len(pruned) == budget:
                        break
            if len(pruned) < 5:
                continue
            flat_mask[pruned] = False
            flat_weight[pruned] = 0.
            candidates = np.flatnonzero(~flat_mask)
            candidates = candidates[~np.isin(candidates, pruned)]
            grad = np.abs(salience[col].ravel())
            sorted_slots = candidates[np.argsort(-grad[candidates], kind="stable")]
            ranked, remaining = sorted_slots[:4], sorted_slots[4:]
            grown = [*ranked, self.rng.choice(remaining)]
            flat_mask[grown] = True
            flat_weight[grown] = 0.
            changed.extend((col, slot // WIDTH, slot % WIDTH) for slot in [*pruned, *grown])
            self.events.append(dict(update=update, kind="edges", column=col, before=len(indices),
                                    pruned=len(pruned), regrown=5, gradient=4, random=1,
                                    after=int(mask.sum()),
                                    grown=[[int(slot // WIDTH), int(slot % WIDTH), float(grad[slot])]
                                           for slot in grown]))
        return changed

    def mitosis(self, model, update, critic_error):
        eligible = (model.alive & model.trained).numpy() & (self.age >= 24) & (self.usage > .045)
        vacant = (~model.alive).nonzero().flatten().tolist()
        if vacant and eligible.any() and critic_error > .0005:
            parent = int(np.argmax(np.where(eligible, self.energy, -np.inf)))
            if self.energy[parent] > .035:
                child = vacant[0]
                self.birth(model, parent, child, update, 0)
                return [child]
        return []

    def birth(self, model, parent, child, update, bank):
        model.split(parent, child, self.generator, bank)
        self.energy[child] = self.energy[parent] * .35
        self.energy[parent] *= .65
        self.usage[child] = self.age[child] = 0
        self.events.append(dict(update=update, kind="mitosis", parent=parent, column=child, bank=bank))
