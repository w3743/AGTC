"""Sparse cortical memory and an independent learned sensorimotor recurrence."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from selfgen_vehicle_model import _balanced_mask
from selfgen_vehicle_v5_models import Columns, Mamba, Output, Transformer

MODELS = ("devgrow_reflex", "static_reflex", "mamba_stable", "causal_transformer")
M, K, H, SLOW, D, FAST = 16, 3, 80, 12, 50, 32
LOCAL_EDGES, LONG_EDGES = M * H * 24, M * 4
KIN = (40, 41, 43)
PROTOTYPES = 8
CONTEXT_WINDOW = 22
ADAPTER_LIMIT = 7.5


class State(NamedTuple):
    cortex: torch.Tensor
    prediction: torch.Tensor
    fast: torch.Tensor
    kinematics: torch.Tensor
    novelty: torch.Tensor
    tick: torch.Tensor
    gate: torch.Tensor
    z: torch.Tensor


class Reflex(Columns):
    def __init__(self, seed, develop, goals=4):
        nn.Module.__init__(self)
        self.seed, self.develop, self.growing = seed, develop, develop
        self.goals = goals
        self.phase1_training = False
        bits = int(math.log2(goals))
        self.content = nn.Linear(D, M)
        self.novelty = nn.Linear(D, M, bias=False)
        self.visual_gate = nn.Linear(24, M)
        self.inputs = nn.Parameter(torch.randn(M, H, D) / math.sqrt(D))
        self.local = nn.Parameter(torch.randn(M, H, H) * .055)
        self.long = nn.Parameter(torch.randn(M, M) * .065)
        self.bias = nn.Parameter(torch.zeros(M, H))
        self.goal = nn.Linear(M * SLOW, goals)
        self.aux = nn.Linear(M * SLOW, bits)
        self.motor = nn.Linear(H, 2)
        self.predict = nn.Linear(H, D)
        self.fast_input = nn.Linear(26, 3 * FAST)
        self.fast_rec = nn.Linear(FAST, 3 * FAST)
        self.fast_motor = nn.Linear(FAST, 2)
        # Predict the next encoder speeds and gyro from a sensor/action pair.
        self.kin_in = nn.Linear(10 + 2, FAST)
        self.kin_out = nn.Linear(FAST, len(KIN))
        self.adapter = nn.Linear(FAST + 26, 2)
        self.order_goal = nn.Linear(M * SLOW, goals)
        self.order_aux = nn.Linear(M * SLOW, bits)
        for layer in (self.motor, self.fast_motor, self.adapter, self.order_goal, self.order_aux):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("ema", torch.full((M,), K / M))
        self.register_buffer("kin_mean", torch.zeros(()))
        self.register_buffer("kin_std", torch.ones(()))
        self.register_buffer("kin_floor", torch.zeros(()))
        self.register_buffer("kin_ready", torch.zeros(()))
        self.register_buffer("proto_ready", torch.zeros(()))
        self.register_buffer("old_proto", torch.zeros(PROTOTYPES, M))
        self.register_buffer("new_proto", torch.zeros(PROTOTYPES, M))
        self.register_buffer("reserve", torch.arange(K))
        self.register_buffer("reserve_mask", F.one_hot(torch.arange(K), M).sum(0).float())
        self.register_buffer("kin_index", torch.tensor(KIN), persistent=False)
        self.register_buffer("local_mask", _balanced_mask(M * H, H,
                             LOCAL_EDGES // (4 if develop else 1)).view(M, H, H))
        self.register_buffer("long_mask", _balanced_mask(M, M, LONG_EDGES // (4 if develop else 1),
                             exclude_diagonal=True))
        self.register_buffer("local_score", torch.zeros_like(self.local), persistent=False)
        self.register_buffer("long_score", torch.zeros_like(self.long), persistent=False)
        self.register_buffer("allowed_long", ~torch.eye(M, dtype=torch.bool), persistent=False)
        self.register_buffer("lesion", torch.ones(M), persistent=False)
        self.register_buffer("fast_lesion", torch.ones(()), persistent=False)
        with torch.no_grad():
            self.local.masked_fill_(~self.local_mask, 0)
            self.long.masked_fill_(~self.long_mask, 0)
            self.visual_gate.bias.fill_(-.3)

    def initial(self, x):
        n = len(x)
        return State(x.new_zeros(n, M, H), x.new_zeros(x.shape), x.new_zeros(n, FAST),
                     x.new_zeros(n, len(KIN)), x.new_zeros(n, 1), x.new_zeros(()),
                     x.new_zeros(n, 1), x.new_zeros(n, 1))

    def embed(self, visual):
        projection = self.content.weight[:, :24].reshape(M, 6, 4).mean(1)[:, :3] * math.sqrt(6.)
        return F.linear(visual, projection)

    def kinematic(self, body, action):
        return self.kin_out(self.kin_in(torch.cat((body, action), -1)).tanh())

    def after_action(self, sensor, action, state):
        if self.phase1_training:
            return state
        return state._replace(kinematics=self.kinematic(sensor[:, 40:], action))

    def forward(self, x, state, prepared):
        h, prediction, fast, kinematics, novelty, tick, _, _ = state
        score = self.content(x) + .30 * self.novelty((x - prediction).abs()) - 1.3 * (self.ema - K / M)
        visual = x[:, :24]
        available = visual.square().sum(-1, keepdim=True).clamp(max=1.)
        primary = score.topk(K, dim=-1).indices
        choice = primary
        if not self.phase1_training:
            patches = visual.unflatten(-1, (6, 4))
            embed = self.embed(patches[..., :3])
            old_distance = (embed[:, :, None] - self.old_proto).square().mean(-1).amin(-1)
            new_distance = (embed[:, :, None] - self.new_proto).square().mean(-1).amin(-1)
            new_patch = (1.35*new_distance+.000015 < old_distance) & (patches[..., 3] > 0)
            new = new_patch.any(-1, keepdim=True) & (tick < CONTEXT_WINDOW)
            novelty = torch.maximum(novelty, new.float() * self.proto_ready)
            # Preserve the two strongest receivers and let a visible novel episode recruit an idle third.
            exclude = torch.zeros_like(score).scatter_(1, primary[:, :K-1], 1.)
            eligible = (self.reserve_mask > 0) & (exclude == 0)
            idle = score.masked_fill(~eligible, -torch.inf).argmax(-1, keepdim=True)
            last = torch.where((novelty > 0) & (available > .2), idle, primary[:, K-1:])
            choice = torch.cat((primary[:, :K-1], last), -1)
        hard = torch.zeros_like(score).scatter_(1, choice, 1.)
        probabilities = score.softmax(-1)
        relaxed = (K * probabilities).clamp(0, 1)
        route = hard + .40 * (relaxed - relaxed.detach()) if self.training else hard
        route = route * self.lesion
        h = h * self.lesion[None, :, None]
        norm = h * (h.square().mean(-1, keepdim=True) + .12).rsqrt()
        local, long = prepared
        sensory = F.linear(x, self.inputs.flatten(0, 1)).unflatten(-1, (M, H))
        recurrent = torch.bmm(norm.transpose(0, 1), local.transpose(1, 2)).transpose(0, 1)
        candidate = (sensory + recurrent + long @ norm + self.bias).tanh()
        write_gain = self.visual_gate(visual).sigmoid() * available
        slow = h[..., :SLOW] + (route * write_gain)[..., None] * candidate[..., :SLOW]
        local_fast = h[..., SLOW:] + .36 * route[..., None] * (candidate[..., SLOW:] - h[..., SLOW:])
        h = torch.cat((slow, local_fast), -1)
        memory = slow.reshape(len(x), M * SLOW)
        pool = (h * route[..., None]).sum(1) / K

        proprio = x[:, 24:]
        r_x, z_x, n_x = self.fast_input(proprio).chunk(3, -1)
        r_h, z_h, n_h = self.fast_rec(fast).chunk(3, -1)
        reset = (r_x + r_h).sigmoid()
        update = (z_x + z_h).sigmoid()
        fast = torch.lerp((n_x + reset * n_h).tanh(), fast, update) * self.fast_lesion
        base = (self.motor(pool) + self.fast_lesion * self.fast_motor(fast)).tanh()
        if self.phase1_training:
            gate = z = x.new_zeros((len(x),1))
            residual = base
        else:
            error = ((x.index_select(1, self.kin_index) - kinematics).square().sum(-1, keepdim=True) + 1e-12).sqrt()
            z = (error - self.kin_mean) / self.kin_std.clamp_min(1e-5)
            gate = ((z - self.kin_floor) / 3).clamp(0, 1).square() * (tick > 0) * self.kin_ready
            correction = ADAPTER_LIMIT * gate * self.adapter(torch.cat((proprio, fast), -1)).tanh()
            residual = base + correction * self.fast_lesion
        next_pred = self.predict(pool)
        goal, aux = self.goal(memory), self.aux(memory)
        if not self.phase1_training:
            goal = (1-.90*novelty)*goal + novelty*self.order_goal(memory)
            aux = (1-.90*novelty)*aux + novelty*self.order_aux(memory)
        out = Output(goal, residual, aux, next_pred, hard, probabilities)
        return out, State(h, next_pred, fast, kinematics, novelty, tick + 1, gate, z)

    def grow(self, optimizer, event, events=8):
        from selfgen_vehicle_v6_growth import grow
        return grow(self, optimizer, event, events)

    def macs(self):
        per_column = self.local_mask.sum((1, 2)) + H * self.long_mask.sum(1)
        # Includes all affine/recurrent reductions, state normalization, both prototype
        # comparisons, predictor, both heads, always-on GRU, and an active adapter.
        task = self.goals + self.aux.out_features
        fixed = (2*D + 24 + 6*3)*M + 6*2*PROTOTYPES*M + 2*task*M*SLOW + (D+2)*H
        fixed += M*H + 24 + len(KIN) + 3*FAST*(26+FAST) + 2*FAST
        fixed += (12+len(KIN))*FAST + 2*(26+FAST)
        return int(fixed + K*H*D + per_column.topk(K).values.sum())

    @torch.no_grad()
    def reserve_unused(self):
        self.reserve.copy_(self.ema.argsort()[:K].sort().values)
        self.reserve_mask.zero_().scatter_(0, self.reserve, 1.)


def make(name, seed, goals=4):
    torch.manual_seed(912_437 + seed)
    if name in MODELS[:2]:
        return Reflex(seed, name == MODELS[0], goals)
    bits = int(math.log2(goals))
    if name == MODELS[2]:
        model = Mamba()
        if goals != 4:
            model.goal, model.aux = nn.Linear(384, goals), nn.Linear(384, bits)
    elif name == MODELS[3]:
        model = Transformer()
        if goals != 4:
            model.embedding, model.risk = nn.Linear(96, goals), nn.Linear(96, bits)
    else:
        raise ValueError(name)
    return model

