"""Homogeneous sparse actor-critic columns with retained connection traces."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from public_benchmark_models import entmax15


WIDTH, FAN_IN, CAPACITY, SEEDS = 24, 8, 12, 4
WARMUP, CHANGE_EVERY = 32, 16
EDGE_L1, ROUTE_COST = 5e-4, 5e-4
PRUNE_BELOW, SPLIT_AT, BASE_TAX, EDGE_TAX = .035, .07, .024, .042


@dataclass(frozen=True)
class Layout:
    obs: int
    actions: int

    @property
    def hidden(self):
        # Common parameter-budget rule for all spaces. The larger action head
        # on Concentration shares more of its parameters with its local critic.
        fixed = WIDTH * (self.obs + 1) + 2 * WIDTH * FAN_IN + 4 * self.obs + self.actions + 2
        target = 55_200 + 150 * max(0, self.actions - 4)
        return (target // CAPACITY - fixed) // (WIDTH + self.actions + 2)


class TBNet(nn.Module):
    def __init__(self, obs, actions, continuous, variant="TBNet", capacity=CAPACITY):
        super().__init__()
        self.layout = Layout(obs, actions)
        self.obs, self.actions, self.capacity, self.variant = obs, actions, capacity, variant
        self.has_continuous = any(continuous)
        self.limit = SEEDS
        self.freeze_grad = False
        self.capture = None
        self.capture_limit = 0
        self.sparse_cpu = False
        c, h, k, a = capacity, WIDTH, FAN_IN, actions
        v = self.layout.hidden
        self.register_buffer("continuous", torch.tensor(continuous, dtype=torch.bool))
        self.register_buffer("alive", torch.arange(c) < SEEDS)
        self.register_buffer("trained", torch.ones(c, dtype=torch.bool))
        self.register_buffer("admit", torch.where(self.alive, 1., 0.))
        self.register_buffer("bank", torch.zeros(c, dtype=torch.long))
        self.register_buffer("mask", torch.ones(c, h, k, dtype=torch.bool))
        # Independent, uniform directed simple graphs, with self-loops present
        # only by chance. The slot and destination stay fixed across rewires.
        self.register_buffer("sources", torch.rand(c, h, h).argsort(-1)[..., :k].contiguous())
        self.register_buffer("cost_scale", torch.tensor(0.))
        self.input_logit = nn.Parameter(torch.full((c, obs), -7.))
        self.sensitivity = nn.Parameter(torch.full((c, obs), 4.5))
        self.threshold = nn.Parameter(torch.full((c, obs), 4.5))
        self.edge_logit = nn.Parameter(torch.empty(c, h, k).uniform_(-4., 4.))
        self.edge_weight = nn.Parameter(torch.empty(c, h, k).uniform_(-.30, .30))
        self.drive = nn.Parameter(torch.empty(c, obs + 1, h).uniform_(-1 / obs**.5, 1 / obs**.5))
        self.mid = nn.Parameter(torch.empty(c, h + 1, v).uniform_(-1 / h**.5, 1 / h**.5))
        self.vote = nn.Parameter(torch.empty(c, v + 1, a + 1).uniform_(-1 / v**.5, 1 / v**.5))
        with torch.no_grad():
            self.vote[..., :a].mul_(.01)
            self.vote[:, -1].zero_()
        self.route = nn.Parameter(torch.empty(c, obs + 1).uniform_(-.65 / obs**.5, .65 / obs**.5))
        self.route.data[:, -1].zero_()

    def refresh(self):
        self.limit = int(self.alive.nonzero().max().item()) + 1
        self._sparse_cache = None

    def initial(self, batch, device):
        c, d = self.capacity, self.obs

        def zeros(*dim):
            return torch.zeros(batch, *dim, device=device)

        return (zeros(c, WIDTH), zeros(c, WIDTH, FAN_IN), zeros(c, d), zeros(c).bool(),
                zeros(d), zeros(d), zeros(d))

    def local(self, parameter):
        parameter = parameter[:self.limit]
        if self.freeze_grad:
            m = self.trained[:self.limit].reshape((-1,) + (1,) * (parameter.ndim - 1))
            parameter = torch.where(m, parameter, parameter.detach())
        return parameter

    def routing(self, obs, banks=None):
        scores = F.linear(obs.clamp(-3, 3), self.local(self.route)[:, :-1],
                          self.local(self.route)[:, -1])
        scores = F.pad(scores, (0, self.capacity - self.limit))
        # For a candidate below max-2, entmax-1.5 assigns exactly zero mass.
        # Newborns are excluded at birth, then enter the support as their gate ramps.
        scores = scores - 2.2 * (1 - self.admit)
        allowed = self.alive & (self.admit > 0)
        if banks is not None:
            allowed = allowed & ((self.bank == 0) | (self.bank == banks[..., None]))
        return entmax15(scores.masked_fill(~allowed, -1e5))

    def sensor(self, x, state, seen, prev, scale, holds, cut, base, gain, threshold):
        if self.has_continuous:
            innovation = (x - prev).abs()
            # Scale comes from the previous causal EMA. Censor the influence of
            # spikes on the estimator with a bounded per-tick contribution.
            old_scale = torch.where(cut, .06, scale)
            noise = old_scale.clamp_min(.018)
            holds = torch.where((x == prev) & ~cut, (holds + 1).clamp_max(8), 0.)
            error = (x.unsqueeze(0) - state).abs() / noise.unsqueeze(0)
            surprise = torch.maximum(error, torch.where(holds >= 4, 8., 0.).unsqueeze(0))
            gamma = torch.where(self.continuous, (base + gain * F.softplus(surprise - threshold)).sigmoid(),
                                base.sigmoid())
            scale = old_scale + .025 * (innovation.minimum(noise * 3) - old_scale)
            scale = torch.where(cut, old_scale, scale)
        else:
            gamma = base
        candidate = torch.where(seen, gamma * state + (1 - gamma) * x, x)
        return candidate, scale, holds, gamma

    def forward(self, obs, reset, state, *, diagnostics=False):
        if self.sparse_cpu and obs.device.type == "cpu" and obs.shape[:2] == (1, 1):
            from tbnet_sparse import step
            return step(self, obs, reset, state, diagnostics)
        banks = obs[..., self.obs:].argmax(-1) if obs.shape[-1] > self.obs else None
        obs = obs[..., :self.obs]
        full_route = self.routing(obs, banks)
        c, b, t = self.limit, obs.shape[0], obs.shape[1]
        h, edge, mem, seen = (part[:, :c].transpose(0, 1).contiguous() for part in state[:4])
        prev, scale, held = state[4:]
        src = self.sources[:c].reshape(c, 1, -1).expand(c, b, -1)
        mask = self.mask[:c, None]
        retention = self.local(self.edge_logit).sigmoid().unsqueeze(1)
        if self.variant == "NoEdgeMem":
            retention = torch.zeros_like(retention)
        weights = self.local(self.edge_weight).unsqueeze(1) * mask
        base = self.local(self.input_logit).unsqueeze(1)
        gain = F.softplus(self.local(self.sensitivity)).unsqueeze(1)
        threshold = self.local(self.threshold).unsqueeze(1).clamp_min(0)
        if not self.has_continuous:
            base = base.sigmoid()
        local_route = full_route[..., :c].transpose(0, 1)
        drive, mid, vote = (self.local(w) for w in (self.drive, self.mid, self.vote))
        hs = []
        for x, cut, route in zip(obs.unbind(1), reset.unbind(1), local_route.unbind(0)):
            cut = cut[:, None]
            keep = ~cut.unsqueeze(0)
            step = route.t().unsqueeze(-1) > 0
            h = h * keep
            edge = edge * keep.unsqueeze(-1)
            seen = seen.unsqueeze(-1) & keep
            candidate, scale, held, gamma = self.sensor(
                x, mem, seen, prev, scale, held, cut, base, gain, threshold)
            mem = torch.where(step, candidate, mem * keep)
            pre = torch.bmm(mem, drive[:, :-1]) + drive[:, None, -1]
            source = h.gather(-1, src).reshape(c, b, WIDTH, FAN_IN)
            trace = retention * edge + (1 - retention) * source
            edge = torch.where(step.unsqueeze(-1), trace * mask, edge)
            recurrent = (edge * weights).sum(-1)
            h = torch.where(step, (pre + recurrent).tanh(), h)
            seen = (seen | step).squeeze(-1)
            prev = x.clone()
            hs.append(h)
        flat = torch.stack(hs, dim=2).reshape(c, b * t, WIDTH)
        hidden = (torch.bmm(flat, mid[:, :-1]) + mid[:, None, -1]).tanh()
        votes = (torch.bmm(hidden, vote[:, :-1]) + vote[:, None, -1]).reshape(c, b, t, -1)
        votes = F.pad(votes, (0, 0, 0, 0, 0, 0, 0, self.capacity - c))
        out = (full_route.unsqueeze(-1) * votes.permute(1, 2, 0, 3)).sum(-2)
        old = state[:4]
        updated = []
        for i, live in enumerate((h, edge, mem, seen)):
            pad = old[i][:, c:]
            keep = ~reset.any(1).reshape((b,) + (1,) * (pad.ndim - 1))
            updated.append(torch.cat((live.transpose(0, 1), pad * keep), 1))
        state = (*updated, prev, scale, held)
        if self.capture is not None and b == self.capture_limit and t == 1:
            self.capture.append((h, full_route[:, 0, :c], votes[:c, :, 0]))
        if diagnostics:
            return out[..., :-1], out[..., -1], state, (full_route, gamma)
        if self.training:
            live = self.mask[:c] & self.alive[:c, None, None] & self.trained[:c, None, None]
            edge_cost = (self.local(self.edge_weight).abs() * live).sum() / live.sum().clamp_min(1)
            route_cost = (1 - full_route.square().sum(-1)).mean()
            self.penalty = self.cost_scale * (EDGE_L1 * edge_cost + ROUTE_COST * route_cost)
        return out[..., :-1], out[..., -1], state

    @torch.no_grad()
    def split(self, parent, child, generator, bank=0):
        for p in self.parameters():
            p[child].copy_(p[parent])
        self.sources[child].copy_(self.sources[parent])
        self.mask[child].copy_(self.mask[parent])
        # The parent's input retention, graph mask and heads are copied exactly.
        # Perturb the child drive while it is excluded from consensus.
        perturbation = torch.randn(self.drive[child].shape, generator=generator)
        self.drive[child].add_(perturbation.to(self.drive.device), alpha=.007)
        self.alive[child], self.trained[child] = True, True
        self.admit[child], self.bank[child] = 0., bank
        self.refresh()

    @torch.no_grad()
    def add_edge(self, col, dest, slot, source):
        self.sources[col, dest, slot] = source
        self.edge_weight[col, dest, slot] = 0
        self.mask[col, dest, slot] = True
        self._sparse_cache = None

    def cost(self):
        resident = sum(p.numel() for p in self.parameters())
        per_column = resident // self.capacity
        alive = self.alive
        count = int(alive.sum())
        trainable = int((alive & self.trained).sum())
        edges = int(self.mask[alive].sum())
        return dict(parameters=resident, per_column=per_column, active_parameters=count * per_column,
                    trainable_parameters=trainable * per_column, frozen_parameters=(count - trainable) * per_column,
                    unused_parameters=(self.capacity - count) * per_column,
                    columns=count, edges=edges, edge_fraction=edges / (count * WIDTH * FAN_IN))

    def macs(self, routes):
        # Convention: dot products, each scalar EMA's single fused MAC, and each
        # weighted consensus accumulation. Excludes comparisons, nonlinearities,
        # bias adds, normalisation, memory bandwidth and zero-filled PPO padding.
        per_col = self.obs * WIDTH + WIDTH * self.layout.hidden + self.layout.hidden * (self.actions + 1)
        per_col += self.obs + self.actions + 1
        live = routes > 0
        edges = self.mask.sum((1, 2)).cpu().numpy()
        routed_edges = live @ edges
        counts = live.sum(-1)
        router = int(self.alive.sum()) * self.obs + (self.obs if self.has_continuous else 0)
        effective = router + counts * per_col + 2 * routed_edges
        dense = router + int(self.alive.sum()) * (per_col + 2 * WIDTH * WIDTH)
        slots = router + int(self.alive.sum()) * (per_col + 2 * WIDTH * FAN_IN)
        return dict(effective_macs=float(effective.mean()), dense_macs=int(dense),
                    all_live_slot_macs=int(slots), routed_columns=float(counts.mean()),
                    routed_edges=float(routed_edges.mean()))


def make_model(env, encoding, variant="TBNet", capacity=CAPACITY):
    return TBNet(len(encoding.continuous), env.action_space.n, encoding.continuous,
                 variant=variant, capacity=capacity)


class Economy:
    """Per-column EMA income, co-activity, maintenance and topology changes."""

    def __init__(self, capacity, seed, variant):
        self.energy = np.zeros(capacity)
        self.usage = np.zeros(capacity)
        self.cov = np.zeros((capacity, WIDTH, WIDTH), np.float64)
        self.age = np.zeros(capacity, np.int64)
        self.hunger = np.zeros(capacity, np.int64)
        self.rng = np.random.default_rng(seed + 52_007)
        self.variant = variant
        self.events = []
        self.generator = torch.Generator().manual_seed(seed + 52_019)
        self.changed = set()

    @torch.no_grad()
    def observe(self, captures, model):
        h, route, vote = (torch.stack(items) for items in zip(*captures))
        c = h.shape[1]
        active = (route > 0).permute(0, 2, 1)
        # Exact decay weights for a per-tick EMA over only real rollouts.
        length = len(h)
        decay = .995
        weights = decay ** torch.arange(length - 1, -1, -1) * (1 - decay)
        incoming = (route.permute(0, 2, 1) * vote.square().mean(-1).sqrt()).mean(-1)
        self.usage[:c] = decay**length * self.usage[:c] + (weights[:, None] * route.mean(1)).sum(0).numpy()
        activity = (h * active.unsqueeze(-1) * weights[:, None, None, None].sqrt())
        paired = activity.permute(1, 0, 2, 3).flatten(1, 2)
        covariance = paired.transpose(1, 2) @ paired / h.shape[2]
        self.cov[:c] = decay**length * self.cov[:c] + covariance.numpy()
        tax = BASE_TAX + EDGE_TAX * model.mask[:c].float().mean((1, 2)).numpy()
        revenue = (weights[:, None] * incoming).sum(0).numpy()
        self.energy[:c] = np.clip(decay**length * self.energy[:c] + 3 * revenue
                                  - (1 - decay**length) * tax, -.25, 1.)
        live = model.alive.numpy() & model.trained.numpy()
        self.age[live] += 1
        self.hunger = np.where(live & (self.energy < -.035) & (self.usage < .02), self.hunger + 1, 0)
        model.admit[live] = (self.age[live] / 12.).clip(0, 1).astype(np.float32).tolist() if False else (
            torch.minimum(torch.ones_like(model.admit[live]), model.admit[live] + 1 / 12))
        return model.macs(torch.cat((route.flatten(0, 1), torch.zeros(route.shape[0] * route.shape[1],
                                                                    model.capacity - c)), -1).numpy())

    @torch.no_grad()
    def plasticity(self, model, update, headroom, *, allow_split=True):
        self.changed.clear()
        if update < WARMUP or update % CHANGE_EVERY:
            return
        for col in (model.alive & model.trained).nonzero().flatten().tolist():
            mask = model.mask[col]
            old = int(mask.sum())
            starving = self.hunger[col] >= 16 and self.age[col] >= 32
            cutoff = PRUNE_BELOW * (1.65 if starving else 1.)
            weak = model.edge_weight[col].abs() < cutoff
            pruned = []
            for dest in range(WIDTH):
                candidates = (mask[dest] & weak[dest]).nonzero().flatten()
                budget = min(2, max(0, int(mask[dest].sum()) - 2))
                order = model.edge_weight[col, dest, candidates].abs().argsort()[:budget]
                for slot in candidates[order].tolist():
                    mask[dest, slot] = False
                    model.edge_weight[col, dest, slot] = 0.
                    pruned.append((col, dest, slot))
            self.changed.update(pruned)
            grown = []
            if self.energy[col] > .015 and self.age[col] >= 16:
                vacancies = (~mask).nonzero().tolist()
                n = min(10, len(vacancies) // 3)
                choices = []
                # One candidate per destination prevents duplicate pairs within
                # the same birth batch, even when it has multiple vacant slots.
                unique = {}
                for dest, slot in vacancies:
                    unique.setdefault(dest, slot)
                for dest, slot in unique.items():
                    used = model.sources[col, dest, mask[dest]].tolist()
                    for source in range(WIDTH):
                        if source not in used:
                            choices.append((self.cov[col, source, dest], dest, slot, source))
                ranked = (self.rng.permutation(len(choices)).tolist() if self.variant == "RandomWire"
                          else sorted(range(len(choices)), key=lambda i: -choices[i][0]))
                picked = set()
                n_hebb = round(.8 * n)
                for j in range(n):
                    if j < n_hebb:
                        idx = next((i for i in ranked if choices[i][1] not in picked), None)
                    else:
                        options = [i for i, x in enumerate(choices) if x[1] not in picked]
                        idx = self.rng.choice(options) if options else None
                    if idx is None:
                        break
                    score, dst, slot, source = choices[idx]
                    model.add_edge(col, dst, slot, source)
                    picked.add(dst)
                    grown.append((col, dst, slot, source, float(score)))
                self.changed.update(x[:3] for x in grown)
                self.energy[col] -= .001 * len(grown)
            if pruned or grown:
                self.events.append(dict(update=update, kind="edges", column=col, before=old,
                                        pruned=len(pruned), regrown=len(grown), grown=grown,
                                        after=int(mask.sum())))
            if allow_split and self.hunger[col] >= 64 and int(model.alive.sum()) > 2:
                model.alive[col] = False
                model.admit[col] = 0.
                self.events.append(dict(update=update, kind="retire", column=col,
                                        energy=float(self.energy[col])))
        model.refresh()
        if not allow_split or update % 32 or headroom <= .002:
            return
        vacant = (~model.alive).nonzero().flatten().tolist()
        eligible = (model.alive & model.trained).numpy() & (self.age >= 24) & (self.usage > .07)
        if vacant and eligible.any():
            parent = int(np.argmax(np.where(eligible, self.energy, -np.inf)))
            if self.energy[parent] > SPLIT_AT:
                self.birth(model, parent, vacant[0], update)

    def birth(self, model, parent, child, update, bank=0):
        model.split(parent, child, self.generator, bank)
        self.energy[child] = self.energy[parent] * .35
        self.energy[parent] *= .65
        self.usage[child] = self.age[child] = self.hunger[child] = 0
        self.cov[child].fill(0)
        self.events.append(dict(update=update, kind="mitosis", parent=parent, column=child, bank=bank))
