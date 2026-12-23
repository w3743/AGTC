"""Offline sensorimotor columns with a shared readout and horizontal consensus."""

import math
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from clean_model import Economy as CleanEconomy
from public_benchmark_models import entmax15


WIDTH, STEM, CAPACITY = 40, 16, 6
PROFILE = os.environ.get("V2_PROFILE", "v2")
HEAD, VOTE, INITIAL = {
    "a": (40, 26, 3), "b": (48, 26, 3),
    "c": (56, 22, 3), "d": (56, 22, 2), "e": (64, 19, 3),
    "f": (56, 22, 2), "g": (56, 22, 2), "v2": (56, 22, 2),
}[PROFILE]
GATES = 3 * WIDTH
FAN_IN = WIDTH // 5


def rms(x, eps=.1):
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()


class Policy(nn.Module):
    column_names = ("edge_weight", "drive", "mid", "vote", "route")

    def __init__(self, obs, actions, fixed=False, capacity=CAPACITY, continuous=False):
        super().__init__()
        self.obs, self.actions, self.capacity = obs, actions, capacity
        self.vote_width = {"a": 19, "b": 16, "e": 13}.get(PROFILE, 14) if actions > 4 else VOTE
        self.recurrent_eps = .2 if PROFILE == "g" or (PROFILE == "v2" and continuous) else .1
        self.limit = CAPACITY if fixed else INITIAL
        self.capture = None
        self.capture_limit = 0
        self.freeze_grad = False
        self.stem = nn.Linear(obs, STEM)
        activation = nn.SiLU if PROFILE in ("a", "b") else nn.Tanh
        self.anchor = nn.Sequential(nn.Linear(obs, HEAD), activation(), nn.Linear(HEAD, HEAD),
                                    activation(), nn.Linear(HEAD, actions + 1))
        if PROFILE == "b":
            self.consensus_in = nn.Sequential(nn.Linear(WIDTH, 7, bias=False), nn.Linear(7, HEAD, bias=False))
        self.edge_weight = nn.Parameter(torch.empty(capacity, GATES, WIDTH))
        self.drive = nn.Parameter(torch.empty(capacity, STEM + 1, GATES))
        self.mid = nn.Parameter(torch.empty(capacity, 2 * WIDTH + 1, self.vote_width))
        self.vote = nn.Parameter(torch.empty(capacity, self.vote_width + 1, actions + 1))
        self.route = nn.Parameter(torch.empty(capacity, STEM + 1))
        alive = torch.arange(capacity) < self.limit
        self.register_buffer("alive", alive)
        self.register_buffer("admit", alive.float())
        self.register_buffer("trained", alive.clone())
        self.register_buffer("bank", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("cost_scale", torch.tensor(0.))
        sources = torch.rand(capacity, GATES, WIDTH).argsort(-1)[..., :FAN_IN]
        mask = torch.zeros(capacity, GATES, WIDTH, dtype=torch.bool).scatter_(-1, sources, True)
        self.register_buffer("mask", torch.ones_like(mask) if fixed else mask)
        with torch.no_grad():
            fan = WIDTH if fixed else FAN_IN
            self.edge_weight.uniform_(-.7 / math.sqrt(fan), .7 / math.sqrt(fan)).masked_fill_(~self.mask, 0.)
            self.drive.uniform_(-1 / math.sqrt(STEM), 1 / math.sqrt(STEM))
            self.drive[:, -1].zero_()
            self.drive[:, -1, WIDTH:2 * WIDTH] = 1.4 if INITIAL == 2 else 1.
            self.mid.uniform_(-1 / math.sqrt(WIDTH), 1 / math.sqrt(WIDTH))
            self.mid[:, -1].zero_()
            self.vote.uniform_(-1 / math.sqrt(self.vote_width), 1 / math.sqrt(self.vote_width))
            self.vote[..., -1].mul_(.3)
            self.vote[..., :actions].mul_(.08)
            self.vote[:, -1].zero_()
            self.anchor[-1].weight[:actions].mul_(.08)
            self.anchor[-1].bias.zero_()
            self.route.uniform_(-.7 / math.sqrt(STEM), .7 / math.sqrt(STEM))
            self.route[:, -1].zero_()

    def refresh(self):
        enabled = (self.alive & (self.admit > 0)).nonzero()
        self.limit = int(enabled.max()) + 1

    def initial(self, batch, device):
        return (torch.zeros(batch, self.capacity, WIDTH, device=device),)

    def local(self, parameter):
        parameter = parameter[:self.limit]
        if self.freeze_grad:
            train = self.trained[:self.limit].reshape((-1,) + (1,) * (parameter.ndim - 1))
            parameter = torch.where(train, parameter, parameter.detach())
        return parameter

    def routing(self, stem, banks):
        w = self.local(self.route)
        scores = F.linear(stem, w[:, :-1], w[:, -1])
        allowed = self.alive[:self.limit] & (self.admit[:self.limit] > 0)
        if banks is not None:
            allowed = allowed & ((self.bank[:self.limit] == 0) | (self.bank[:self.limit] == banks[..., None]))
        scores = (scores - 3. * (1 - self.admit[:self.limit])).masked_fill(~allowed, -1e5)
        return entmax15(scores)

    def forward(self, obs, reset, state, *, diagnostics=False, probe=None):
        # Optional tour feature is the bank selected by a causal residual router.
        banks = obs[..., self.obs].long() if obs.shape[-1] > self.obs else None
        obs = obs[..., :self.obs]
        b, t, _ = obs.shape
        c = self.limit
        stem = F.silu(self.stem(obs))
        route = self.routing(stem, banks)
        h = state[0][:, :c].transpose(0, 1).contiguous()
        weight = self.local(self.edge_weight) * self.mask[:c] if probe is None else probe
        drive, mid, vote = (self.local(w) for w in (self.drive, self.mid, self.vote))
        drive_weight = drive[:, :-1].transpose(0, 1).reshape(STEM, c * GATES)
        pre = (stem.reshape(b * t, STEM) @ drive_weight).reshape(b, t, c, GATES)
        pre = pre.permute(1, 2, 0, 3) + drive[:, None, -1]
        active = route.permute(1, 2, 0).unsqueeze(-1) > 0
        history = []
        for drive_t, cut, active_t in zip(pre.unbind(), reset.unbind(1), active.unbind()):
            h = h * ~cut[None, :, None]
            rec = torch.bmm(rms(h, self.recurrent_eps), weight.transpose(1, 2))
            r, z, n = drive_t.split(WIDTH, -1)
            rr, rz, rn = rec.split(WIDTH, -1)
            proposed = (n + (r + rr).sigmoid() * rn).tanh()
            h = torch.where(active_t, torch.lerp(h, proposed, (z + rz).sigmoid()), h)
            history.append(h)
        features = torch.stack(history, dim=2).reshape(c, b * t, WIDTH)
        mix = route.reshape(b * t, c).T.unsqueeze(-1)
        consensus = rms((mix * features).sum(0, keepdim=True))
        local = rms(features)
        # A new column has no effect while its route mass is zero. The shared
        # observation anchor keeps the routed critic residual smooth and bounded.
        lateral = torch.cat((local, consensus - local), -1)
        hidden = torch.bmm(lateral, mid[:, :-1]) + mid[:, None, -1]
        hidden = hidden.tanh() if PROFILE == "e" else F.silu(hidden)
        votes = torch.bmm(hidden, vote[:, :-1]) + vote[:, None, -1]
        weighted = (mix * votes).sum(0).reshape(b, t, -1)
        if PROFILE == "b":
            common = self.anchor[0](obs) + self.consensus_in(consensus.reshape(b, t, WIDTH))
            anchor = self.anchor[1:](common)
        else:
            anchor = self.anchor(obs)
        critic_scale = .35 if PROFILE == "f" else .75
        out = anchor + torch.cat((weighted[..., :-1], critic_scale * weighted[..., -1:].tanh()), -1)
        inactive = state[0][:, c:] * ~reset.any(1)[:, None, None]
        state = (torch.cat((h.transpose(0, 1), inactive), 1),)
        if self.capture is not None and b == self.capture_limit and t == 1:
            self.capture.append((F.pad(route[:, 0], (0, self.capacity - c)), votes.transpose(0, 1)))
        if diagnostics:
            return out[..., :-1], out[..., -1], state, F.pad(route, (0, self.capacity - c))
        if self.training and probe is None:
            self.penalty = self.cost_scale * 0.
        return out[..., :-1], out[..., -1], state

    @torch.no_grad()
    def split(self, parent, child, generator, bank=0):
        for name in self.column_names:
            table = getattr(self, name)
            table[child].copy_(table[parent])
        self.mask[child].copy_(self.mask[parent])
        noise = torch.randn(self.drive[child].shape, generator=generator)
        self.drive[child].add_(noise.to(self.drive.device), alpha=.007)
        self.alive[child] = self.trained[child] = True
        self.admit[child], self.bank[child] = 0., bank
        self.refresh()

    def cost(self):
        resident = sum(p.numel() for p in self.parameters())
        per_col = sum(getattr(self, name)[0].numel() for name in self.column_names)
        shared = resident - self.capacity * per_col
        count, trained = int(self.alive.sum()), int((self.alive & self.trained).sum())
        edges = int(self.mask[self.alive].sum())
        shared_train = shared if self.anchor[0].weight.requires_grad else 0
        return dict(parameters=resident, per_column=per_col, shared=shared,
                    active_parameters=count * per_col + shared,
                    trainable_parameters=trained * per_col + shared_train,
                    frozen_parameters=(count - trained) * per_col + shared - shared_train,
                    columns=count, edges=edges, edge_fraction=edges / (count * GATES * WIDTH))

    def macs(self, routes):
        shared = self.obs * (STEM + HEAD) + HEAD**2 + HEAD * (self.actions + 1)
        if PROFILE == "b":
            shared += 7 * (WIDTH + HEAD)
        per_col = STEM * GATES + self.vote_width * (2 * WIDTH + self.actions + 1)
        router = self.limit * STEM
        live = routes > 0
        edges = live @ self.mask.sum((1, 2)).numpy()
        count = live.sum(-1)
        # Matrix MACs plus the two route-weighted reductions. Pointwise math
        # (RMS, gates, nonlinearities, sort and masking) is timed separately.
        local = per_col + WIDTH + self.actions + 1
        return dict(effective_macs=float((shared + router + count * local + edges).mean()),
                    packed_macs=shared + router + self.limit * (local + GATES * WIDTH),
                    routed_columns=float(count.mean()), routed_edges=float(edges.mean()))


class Economy(CleanEconomy):
    @torch.no_grad()
    def rewire(self, model, update, salience):
        changed = []
        for col in (model.alive & model.trained).nonzero().flatten().tolist():
            mask = model.mask[col].numpy()
            weight = model.edge_weight[col].numpy()
            # Same fan-in for every destination, including each of the gates.
            swaps = max(4, round(24 * (1 - update / 384))) if PROFILE == "f" else GATES // 5
            rows = self.rng.choice(GATES, size=swaps, replace=False)
            grown = []
            for row in rows:
                active, dormant = np.flatnonzero(mask[row]), np.flatnonzero(~mask[row])
                prune = int(active[np.argmin(abs(weight[row, active]))])
                scores = abs(salience[col, row, dormant])
                grow = int(dormant[np.argmax(scores)])
                mask[row, prune], mask[row, grow] = False, True
                weight[row, prune] = weight[row, grow] = 0.
                changed.extend(((col, row, prune), (col, row, grow)))
                grown.append([int(row), grow, float(abs(salience[col, row, grow]))])
            self.events.append(dict(update=update, kind="edges", column=col,
                                    pruned=len(rows), regrown=len(rows), grown=grown))
        return changed
