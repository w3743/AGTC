"""TBNet-v2.5 unified recurrent backbone and exclusive specialist routing."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from public_benchmark_models import entmax15
from v2_model import CAPACITY, GATES, HEAD, INITIAL, STEM, VOTE, WIDTH
from v2_model import Economy as V2Economy, Policy as V2Policy


FAN_IN = 22
RMS_FLOOR = .10
SPECIALIST_SIZE = 2


class Policy(V2Policy):
    def __init__(self, obs, actions, fixed=False, capacity=CAPACITY):
        nn.Module.__init__(self)
        self.obs, self.actions, self.capacity = obs, actions, capacity
        self.vote_width = 14 if actions > 4 else VOTE
        self.recurrent_eps = RMS_FLOOR
        self.limit = CAPACITY if fixed else INITIAL
        self.capture, self.capture_limit, self.freeze_grad = None, 0, False
        self.stem = nn.Linear(obs, STEM)
        self.anchor = nn.Sequential(nn.Linear(obs, HEAD), nn.Tanh(), nn.Linear(HEAD, HEAD),
                                    nn.Tanh(), nn.Linear(HEAD, actions + 1))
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
            self.drive[:, -1, WIDTH:2 * WIDTH] = 1.4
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

    def routing(self, stem, banks):
        if banks is None:
            return super().routing(stem, None)
        weights = self.local(self.route)
        scores = F.linear(stem, weights[:, :-1], weights[:, -1])
        admitted = self.alive[:self.limit] & (self.admit[:self.limit] > 0)
        columns = self.bank[:self.limit]
        selected = (columns == banks[..., None]) & admitted
        allowed = torch.where(selected.any(-1, keepdim=True), selected, (columns == 0) & admitted)
        return entmax15((scores - 3 * (1 - self.admit[:self.limit])).masked_fill(~allowed, -1e5))

    @torch.no_grad()
    def clone_specialist(self, parent, child, bank):
        for name in self.column_names:
            parameter = getattr(self, name)
            parameter[child].copy_(parameter[parent])
        self.mask[child].copy_(self.mask[parent])
        self.alive[child] = self.trained[child] = True
        self.admit[child], self.bank[child] = 1., bank


class Economy(V2Economy):
    @torch.no_grad()
    def rewire(self, model, update, salience):
        changed = super().rewire(model, update, salience)
        # RigL prunes weak edges as well as inserting zero weights. Only the
        # insertion is function-preserving. Measure the two effects separately.
        assert all(model.edge_weight[index].item() == 0. for index in changed)
        return changed
