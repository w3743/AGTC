"""V5 offline model backbones. Forward receives only the 50 raw sensor values."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from selfgen_vehicle_model import CausalTransformer, _MambaBlock, _balanced_mask, _rms
import selfgen_vehicle_v5_env as env


MODELS = ("devgrow_mi_freetopo", "static_freetopo", "mamba_stable", "causal_transformer")
M, H, K, SLOW = 16, 112, 3, 12
LOCAL_EDGES, LONG_EDGES = M * H * 28, M * 4


class Output(NamedTuple):
    goal: torch.Tensor
    residual: torch.Tensor
    aux: torch.Tensor
    predict: torch.Tensor
    route: torch.Tensor
    probability: torch.Tensor


class Columns(nn.Module):
    def __init__(self, seed, develop):
        super().__init__()
        self.develop = develop
        self.content = nn.Linear(env.OBS_DIM, M)
        self.novelty = nn.Linear(env.OBS_DIM, M, bias=False)
        self.visual_gate = nn.Linear(24, M)
        self.inputs = nn.Parameter(torch.randn(M, H, env.OBS_DIM) / math.sqrt(env.OBS_DIM))
        self.local = nn.Parameter(torch.randn(M, H, H) * .055)
        self.long = nn.Parameter(torch.randn(M, M) * .065)
        self.bias = nn.Parameter(torch.zeros(M, H))
        self.goal = nn.Linear(M * SLOW, 4)
        self.aux = nn.Linear(M * SLOW, 2)
        self.motor = nn.Linear(H, 2)
        self.predict = nn.Linear(H, env.OBS_DIM)
        nn.init.zeros_(self.motor.weight)
        nn.init.zeros_(self.motor.bias)
        self.register_buffer("ema", torch.full((M,), K / M))
        self.register_buffer("local_mask",
                             _balanced_mask(M * H, H, LOCAL_EDGES // (4 if develop else 1)).view(M, H, H))
        self.register_buffer("long_mask",
                             _balanced_mask(M, M, LONG_EDGES // (4 if develop else 1), exclude_diagonal=True))
        self.register_buffer("local_score", torch.zeros_like(self.local), persistent=False)
        self.register_buffer("long_score", torch.zeros_like(self.long), persistent=False)
        self.register_buffer("allowed_long", ~torch.eye(M, dtype=torch.bool), persistent=False)
        self.register_buffer("lesion", torch.ones(M), persistent=False)
        self.register_buffer("routing_offset", torch.zeros(M), persistent=False)
        self.growing = develop
        self.seed = seed
        with torch.no_grad():
            self.local.masked_fill_(~self.local_mask, 0)
            self.long.masked_fill_(~self.long_mask, 0)
            self.visual_gate.bias.fill_(-.3)

    def initial(self, x):
        return x.new_zeros((len(x), M, H)), x.new_zeros(x.shape)

    def prepare(self):
        weights = self.local * self.local_mask, self.long * self.long_mask
        if self.training and self.develop:
            weights = tuple(w + (p - p.detach()) * ~m for w, p, m in zip(
                weights, (self.local, self.long), (self.local_mask, self.long_mask), strict=True))
        return weights

    def forward(self, x, state, prepared):
        h, prediction = state
        errors = (x - prediction).abs()
        score = self.content(x) + .30 * self.novelty(errors) - 1.3 * (self.ema - K / M)
        score = score + self.routing_offset
        choice = score.topk(K, dim=-1).indices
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
        message = long @ norm
        candidate = (sensory + recurrent + message + self.bias).tanh()
        # RGB energy is zero for a missing camera. The gate is learned and
        # can distinguish useful visible content from non-task panels.
        visual = x[:, :24]
        available = visual.square().sum(-1).clamp(max=1.)
        gate = self.visual_gate(visual).sigmoid() * available[:, None]
        slow = h[..., :SLOW] + (route * gate)[..., None] * candidate[..., :SLOW]
        fast = h[..., SLOW:] + .36 * route[..., None] * (candidate[..., SLOW:] - h[..., SLOW:])
        h = torch.cat((slow, fast), -1)
        memory = h[..., :SLOW].reshape(len(x), M * SLOW)
        pool = (h * route[..., None]).sum(1) / K
        predicted = self.predict(pool)
        return Output(self.goal(memory), self.motor(pool).tanh(), self.aux(memory), predicted,
                      hard, probabilities), (h, predicted)

    @torch.no_grad()
    def collect(self):
        for p, m, score in ((self.local, self.local_mask, self.local_score),
                            (self.long, self.long_mask, self.long_score)):
            if self.growing:
                score.addcmul_(p.grad, p.grad)
            p.grad.masked_fill_(~m, 0.)

    @torch.no_grad()
    def grow(self, optimizer, event, events=8):
        result = []
        for p, m, score, available, budget in (
            (self.local, self.local_mask, self.local_score, ~self.local_mask, LOCAL_EDGES),
            (self.long, self.long_mask, self.long_score, ~self.long_mask & self.allowed_long, LONG_EDGES),
        ):
            target = round(budget * (.25 + .75 * event / events))
            chosen = score.masked_fill(~available, -torch.inf).flatten().topk(target - int(m.sum())).indices
            m.flatten().index_fill_(0, chosen, True)
            p.flatten().index_fill_(0, chosen, 0.)
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                value = optimizer.state.get(p, {}).get(key)
                if value is not None:
                    value.flatten().index_fill_(0, chosen, 0.)
            score.zero_()
            result.append(target)
        return result

    def macs(self):
        per_column = self.local_mask.sum((1, 2)) + H * self.long_mask.sum(1)
        fixed = (2 * env.OBS_DIM + 24) * M + (4 + 2) * M * SLOW + (env.OBS_DIM + 2) * H
        return int(fixed + K * H * env.OBS_DIM + per_column.topk(K).values.sum())


class Mamba(nn.Module):
    """One pre-RMSNorm selective ZOH SSM with an observation-selective slow bank."""

    def __init__(self):
        super().__init__()
        self.width = 128
        self.input = nn.Linear(env.OBS_DIM, self.width)
        self.block = _MambaBlock(self.width, 192, 8, 12, 4)
        self.delta_visual = nn.Linear(24, 192)
        self.drive_visual = nn.Linear(24, 192 * 2, bias=False)
        self.goal = nn.Linear(192 * 2, 4)
        self.aux = nn.Linear(192 * 2, 2)
        self.motor = nn.Linear(self.width, 2)
        self.predict = nn.Linear(self.width, env.OBS_DIM)
        nn.init.zeros_(self.motor.weight)
        nn.init.zeros_(self.motor.bias)

    def initial(self, x):
        return (x.new_zeros((len(x), self.block.inner, self.block.kernel - 1)),
                x.new_zeros((len(x), self.block.inner, self.block.state_size)))

    def prepare(self):
        return self.block.coefficients()

    def forward(self, x, state, poles):
        history, ssm = state
        block = self.block
        pre = self.input(x)
        value, gate = block.in_proj(_rms(pre)).chunk(2, -1)
        window = torch.cat((history, value[..., None]), -1)
        value = F.silu((window * block.conv_weight).sum(-1) + block.conv_bias)
        delta, drive, read = block.x_proj(value).split((12, 8, 8), -1)
        dt = F.softplus(block.dt_proj(delta)).clamp(1e-4, 1.)
        visual = x[:, :24]
        dt_slow = (.000012 + .14 * self.delta_visual(visual).sigmoid()
                   * visual.square().sum(-1, keepdim=True).clamp(max=1.))
        dt = torch.cat((dt_slow[..., None].expand(-1, -1, 2),
                        dt[..., None].expand(-1, -1, 6)), -1)
        exponent = dt * poles
        drive = drive[:, None] * value[..., None]
        drive = torch.cat((drive[..., :2] + self.drive_visual(visual).unflatten(-1, (-1, 2)),
                           drive[..., 2:]), -1)
        ssm = exponent.exp() * ssm + (exponent.expm1() / poles) * drive
        scan = (ssm * read[:, None]).sum(-1)
        output = _rms(pre + block.out_proj((scan + block.D * value) * F.silu(gate)))
        slow = ssm[..., :2].flatten(1)
        prediction = self.predict(output)
        empty = x[:, :0]
        return Output(self.goal(slow), self.motor(output).tanh(), self.aux(slow), prediction,
                      empty, empty), (window[..., 1:], ssm)

    def macs(self):
        # Linear reductions, causal convolution, SSM dot-products and state updates.
        i, s, d = self.block.inner, self.block.state_size, self.block.dt_rank
        return (env.OBS_DIM * self.width + 3 * self.width * i + 4 * i +
                2 * i * (d + s) + 4 * i * s + 72 * i + 12 * i +
                (2 + env.OBS_DIM) * self.width)


class Transformer(CausalTransformer):
    def __init__(self):
        super().__init__(env.OBS_DIM, action_dim=2, embedding_dim=4, risk_dim=2,
                         width=96, layers=2, heads=4, context=640)
        nn.init.zeros_(self.action.weight)
        nn.init.zeros_(self.action.bias)
        with torch.no_grad():
            self.input_proj.weight[:, :24].mul_(3.)
            self.inv_freq.mul_(.015)

    def initial(self, obs):
        return self.initial_state(len(obs), obs.device)

    def prepare(self):
        return None

    def forward(self, x, state, prepared=None):
        outputs, state = super().forward(x[:, None], state)
        empty = x[:, :0]
        return Output(outputs["embedding"][:, 0], outputs["action"][:, 0], outputs["risk"][:, 0],
                      outputs["pred_obs"][:, 0], empty, empty), state

    def macs(self):
        return (env.OBS_DIM * self.width + (4 + 2 + env.OBS_DIM) * self.width
                + len(self.blocks) * (12 * self.width ** 2 + 2 * self.width * self.context))


def make(name, seed):
    torch.manual_seed(912_437 + seed)
    if name in MODELS[:2]:
        return Columns(seed, name == MODELS[0])
    if name == MODELS[2]:
        return Mamba()
    if name == MODELS[3]:
        return Transformer()
    raise ValueError(name)
