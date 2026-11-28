"""Unified causal actor-critic and dynamically allocated residual banks."""
import torch
from torch import nn
from torch.nn import functional as F

from public_benchmark_models import Policy, WINDOW


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.bias = nn.Parameter(torch.zeros(4, WINDOW))

    def forward(self, x, reset, state):
        past_k, past_v, valid = state
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, 4, width // 4).unbind(2)
        keys = torch.cat((past_k, k), 1)
        values = torch.cat((past_v, v), 1)
        steps = torch.arange(length, device=x.device)
        distance = steps[:, None] - torch.arange(1 - WINDOW, length, device=x.device)
        episode = reset.long().cumsum(1)
        history_episode = F.pad(episode, (WINDOW - 1, 0))
        valid = torch.cat((valid, torch.ones_like(reset)), 1)
        same = episode[:, :, None] == history_episode[:, None]
        visible = valid[:, None] & same & (distance >= 0) & (distance < WINDOW)
        bias = self.bias[:, distance.clamp(0, WINDOW - 1)]
        mask = bias[None].masked_fill(~visible[:, None], -torch.inf)
        result = F.scaled_dot_product_attention(
            q.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2), attn_mask=mask
        )
        tail = slice(1 - WINDOW, None)
        retained = valid & (history_episode == episode[:, -1:])
        return self.out(result.transpose(1, 2).reshape(batch, length, width)), (
            keys[:, tail], values[:, tail], retained[:, tail]
        )


class HybridCore(nn.Module):
    def __init__(self, obs, actions, scale):
        super().__init__()
        width, hidden, state, rank, ff = (64, 80, 8, 8, 64) if scale == 1 else (200, 252, 24, 24, 224)
        self.obs, self.width, self.hidden, self.state_size = obs, width, hidden, state
        self.stem = nn.Linear(obs, width)
        self.pre = nn.LayerNorm(width)
        # These names and shapes implement the archived selective SSM equations.
        self.in_proj = nn.Linear(width, 2 * hidden, bias=False)
        self.conv = nn.Conv1d(hidden, hidden, 4, groups=hidden)
        self.select = nn.Linear(hidden, rank + 2 * state, bias=False)
        self.dt = nn.Linear(rank, hidden)
        nn.init.uniform_(self.dt.bias, -4., -1.5)
        self.log_a = nn.Parameter(torch.arange(1, state + 1).float().log().repeat(hidden, 1))
        self.d = nn.Parameter(torch.ones(hidden))
        self.rec_out = nn.Linear(hidden, width)
        self.attention = Attention(width)
        self.fuse = nn.Linear(2 * width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff_in = nn.Linear(width, 2 * ff)
        self.ff_out = nn.Linear(ff, width)
        self.actor = nn.Linear(width, actions)
        self.value = nn.Linear(width, 1)
        init_heads(self.actor, self.value)

    def initial(self, batch, device):
        def zeros(*shape):
            return torch.zeros(batch, *shape, device=device)
        key = (WINDOW - 1, 4, self.width // 4)
        return (zeros(self.hidden, self.state_size), zeros(3, self.hidden),
                zeros(*key), zeros(*key), zeros(WINDOW - 1).bool())

    def features(self, obs, reset, state):
        x = self.stem(obs)
        normalized = self.pre(x)
        rec, rec_state = Policy.ssm(self, normalized, reset, state[:2])
        rec = self.rec_out(rec)
        att, att_state = self.attention(normalized, reset, state[2:])
        gate = self.fuse(torch.cat((rec, att), -1)).sigmoid()
        hidden = x + torch.lerp(rec, att, gate)
        u, gate = self.ff_in(self.ff_norm(hidden)).chunk(2, -1)
        return (hidden + self.ff_out(u * F.silu(gate))).tanh(), rec_state + att_state

    def heads(self, x):
        return self.actor(x), self.value(x)

    def cost(self, window=WINDOW):
        macs = sum(m.in_features * m.out_features for m in self.modules()
                   if isinstance(m, nn.Linear))
        return macs + 4 * self.hidden + 2 * self.hidden * self.state_size + 2 * self.width * window


def init_heads(actor, value):
    nn.init.orthogonal_(actor.weight, .01)
    nn.init.zeros_(actor.bias)
    nn.init.orthogonal_(value.weight, 1.)
    nn.init.zeros_(value.bias)


class AdapterBank(nn.Module):
    def __init__(self, width, actions, scale):
        super().__init__()
        hidden, head = (64, 32) if scale == 1 else (180, 84)
        self.norm = nn.LayerNorm(width)
        self.hidden_in = nn.Linear(width, hidden)
        self.hidden_out = nn.Linear(hidden, width, bias=False)
        self.head_in = nn.Linear(width, head)
        self.head_out = nn.Linear(head, actions + 1, bias=False)
        nn.init.zeros_(self.hidden_out.weight)
        nn.init.zeros_(self.head_out.weight)

    def forward(self, base):
        x = self.norm(base)
        return self.hidden_out(F.silu(self.hidden_in(x))), self.head_out(F.silu(self.head_in(x)))

    def cost(self):
        return sum(m.in_features * m.out_features for m in self.modules() if isinstance(m, nn.Linear))


class OmniTopo(nn.Module):
    def __init__(self, obs, actions, scale):
        super().__init__()
        self.scale = scale
        self.core = HybridCore(obs, actions, scale)
        self.adapters = nn.ModuleDict()

    def initial(self, batch, device):
        return self.core.initial(batch, device)

    def allocate(self, slot):
        key = str(slot)
        if key in self.adapters or slot < 1:
            raise ValueError(f"Invalid adapter allocation: {slot}")
        bank = AdapterBank(self.core.width, self.core.actor.out_features, self.scale)
        self.adapters[key] = bank.to(self.core.stem.weight.device)

    def forward(self, obs, reset, state):
        dim = self.core.obs
        features, updated = self.core.features(obs[..., :dim], reset, state)
        shared, correction = features, None
        if obs.shape[-1] > dim:
            for key, bank in self.adapters.items():
                alpha = obs[..., dim + int(key) - 1:dim + int(key)]
                hidden, heads = bank(features)
                shared = shared + alpha * hidden
                contribution = alpha * heads
                correction = contribution if correction is None else correction + contribution
        logits, value = self.core.heads(shared)
        if correction is not None:
            logits = logits + correction[..., :-1]
            value = value + correction[..., -1:]
        return logits, value.squeeze(-1), updated

    def cost(self):
        return dict(parameters=parameters(self), macs=self.core.cost() + sum(
            bank.cost() + self.core.width + self.core.actor.out_features + 1
            for bank in self.adapters.values()
        ))


def parameters(model):
    return sum(p.numel() for p in model.parameters())


class ScaledBaseline(Policy):
    """Widen the archived topology while retaining its forward and state equations."""
    def __init__(self, family, obs, actions, continuous):
        nn.Module.__init__(self)
        self.family, self.obs = family, obs
        self.use_predcode = False
        self.register_buffer("continuous", torch.as_tensor(continuous, dtype=torch.bool))
        enc, head = 196, 296
        self.enc = nn.Linear(obs, enc)
        self.skip = nn.Linear(enc, head, bias=False)
        if family == "GRU":
            hidden = 288
            self.core = nn.GRU(enc, hidden, batch_first=True)
        elif family == "MambaSSM":
            hidden, state, rank = 540, 48, 36
            self.state_size = state
            self.in_proj = nn.Linear(enc, 2 * hidden, bias=False)
            self.conv = nn.Conv1d(hidden, hidden, 4, groups=hidden)
            self.select = nn.Linear(hidden, rank + 2 * state, bias=False)
            self.dt = nn.Linear(rank, hidden)
            nn.init.uniform_(self.dt.bias, -4., -1.5)
            self.log_a = nn.Parameter(torch.arange(1, state + 1).float().log().repeat(hidden, 1))
            self.d = nn.Parameter(torch.ones(hidden))
        elif family == "CausalTransformer":
            hidden, ff = 232, 352
            self.embed = nn.Linear(enc, hidden)
            self.norm = nn.LayerNorm(hidden)
            self.qkv = nn.Linear(hidden, 3 * hidden)
            self.attn_out = nn.Linear(hidden, hidden)
            self.ff = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, ff),
                                    nn.GELU(), nn.Linear(ff, hidden))
            self.relative = nn.Parameter(torch.zeros(4, WINDOW))
        else:
            raise ValueError(family)
        self.hidden = hidden
        self.mix = nn.Linear(hidden, head)
        self.actor = nn.Linear(head, actions)
        self.value = nn.Linear(head, 1)
        init_heads(self.actor, self.value)

    def cost(self):
        macs = sum(m.in_features * m.out_features for m in self.modules()
                   if isinstance(m, nn.Linear))
        if self.family == "GRU":
            macs += 3 * self.hidden * (self.enc.out_features + self.hidden) + self.hidden
        elif self.family == "MambaSSM":
            macs += 4 * self.hidden + 2 * self.hidden * self.state_size
        else:
            macs += 2 * self.hidden * WINDOW
        return dict(parameters=parameters(self), macs=macs)
