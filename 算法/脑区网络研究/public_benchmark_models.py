"""Causal actor-critics for the public PPO comparison (offline only)."""

import torch
from torch import nn
from torch.nn import functional as F


MODELS = ("FreeTopo", "MambaSSM", "CausalTransformer", "GRU")
ENC = 64
HEAD = 96
WINDOW = 64
COLUMNS = 16
WIDTH = 26
SLOTS = 8


def entmax15(x):
    """Full exact alpha=1.5 projection. Backpropagate through the selected prefix."""
    z = (x - x.amax(-1, keepdim=True)) * .5
    s = z.sort(descending=True).values
    rho = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    mu = s.cumsum(-1) / rho
    delta = (1 - s.square().cumsum(-1)) / rho + mu.square()
    tau = mu - delta.clamp_min(1e-12).sqrt()
    # Keep the longest admissible prefix. The first entry is always admissible.
    k = (s > tau).cumprod(-1).sum(-1, keepdim=True).long() - 1
    return (z - tau.gather(-1, k)).clamp_min(0).square()


def predcode(x, reset, state, continuous):
    """Independent alpha-beta predictors with running innovation scales."""
    level, velocity, scale, prev, hold = (
        torch.where(reset[:, None], torch.zeros_like(s), s) for s in state
    )
    hold = torch.where((x == prev) & ~reset[:, None], (hold + 1).clamp_max(15), 0)
    prediction = level + .72 * velocity
    prediction = torch.where(reset[:, None], x.clamp(-2.6, 2.6), prediction)
    error = x - prediction
    limit = (.15 + 2.5 * scale).clamp(.15, 1.)
    valid = (x != 0) & (hold < 3) & (error.abs() <= (4 * limit).clamp(1, 2.6))
    innovation = torch.where(valid, error.clamp(-limit, limit), 0)
    scale = torch.where(valid, scale.lerp(error.abs(), .04), scale)
    level = prediction + .78 * innovation
    velocity = .72 * velocity + .16 * innovation
    # The residual path keeps a valid sharp observation visible to the policy.
    clean = torch.where(valid, level + .55 * (x - level), level)
    # The simulator can reuse its input buffer immediately after this step.
    return torch.where(continuous, clean, x), (level, velocity, scale, x.clone(), hold)


class Policy(nn.Module):
    def __init__(self, family, obs, actions, continuous, memory):
        super().__init__()
        self.family = family
        self.obs = obs
        self.memory = memory and family == "FreeTopo"
        self.register_buffer("continuous", torch.as_tensor(continuous, dtype=torch.bool))
        self.use_predcode = family == "FreeTopo" and any(continuous)
        self.enc = nn.Linear(obs, ENC)
        # All families receive the same direct current-observation path.
        self.skip = nn.Linear(ENC, HEAD, bias=False)
        if family == "GRU":
            hidden = 84
            self.core = nn.GRU(ENC, hidden, batch_first=True)
        elif family == "MambaSSM":
            hidden, state, rank = 160, 16, 12
            self.state_size = state
            self.in_proj = nn.Linear(ENC, 2 * hidden, bias=False)
            self.conv = nn.Conv1d(hidden, hidden, 4, groups=hidden)
            self.select = nn.Linear(hidden, rank + 2 * state, bias=False)
            self.dt = nn.Linear(rank, hidden)
            nn.init.uniform_(self.dt.bias, -4., -1.5)
            self.log_a = nn.Parameter(torch.arange(1, state + 1).float().log().repeat(hidden, 1))
            self.d = nn.Parameter(torch.ones(hidden))
        elif family == "CausalTransformer":
            hidden = 72
            self.embed = nn.Linear(ENC, hidden)
            self.norm = nn.LayerNorm(hidden)
            self.qkv = nn.Linear(hidden, 3 * hidden)
            self.attn_out = nn.Linear(hidden, hidden)
            self.ff = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 112),
                                    nn.GELU(), nn.Linear(112, hidden))
            # Relative distance bias on the causal, 64-token attention window.
            self.relative = nn.Parameter(torch.zeros(4, WINDOW))
        else:
            hidden = 128
            self.drive = nn.Linear(ENC, COLUMNS * WIDTH)
            self.router = nn.Linear(ENC, COLUMNS - 1)
            self.gate = nn.Linear(ENC, COLUMNS)
            self.rate = nn.Parameter(torch.zeros(COLUMNS, WIDTH))
            with torch.no_grad():
                self.rate[-1].fill_(-2.)
            self.edge = nn.Parameter(torch.empty(3, COLUMNS, WIDTH).uniform_(-.2, .2))
            self.read = nn.Linear(WIDTH, hidden)
            if self.memory:
                self.keys = nn.Linear(ENC, 2 * SLOTS + 1)
                self.write = nn.Linear(ENC, WIDTH)
        self.hidden = hidden
        self.mix = nn.Linear(hidden, HEAD)
        self.actor = nn.Linear(HEAD, actions)
        self.value = nn.Linear(HEAD, 1)
        nn.init.orthogonal_(self.actor.weight, .01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.value.weight, 1.)
        nn.init.zeros_(self.value.bias)

    def initial(self, batch, device):
        def zero(*shape):
            return torch.zeros(batch, *shape, device=device)

        if self.family == "GRU":
            return (zero(self.hidden),)
        if self.family == "MambaSSM":
            return zero(self.hidden, self.state_size), zero(3, self.hidden)
        if self.family == "CausalTransformer":
            shape = WINDOW - 1, 4, self.hidden // 4
            return zero(*shape), zero(*shape), zero(WINDOW - 1).bool()
        return (zero(COLUMNS, WIDTH),
                *((zero(self.obs),) * 5 if self.use_predcode else ()),
                *((zero(SLOTS, WIDTH),) if self.memory else ()))

    def gru(self, x, reset, state):
        (h,) = state
        if x.shape[1] == 1:
            z, h = self.core(x, h.masked_fill(reset[:, :1], 0)[None])
            return z, (h[0],)
        gates = F.linear(x, self.core.weight_ih_l0, self.core.bias_ih_l0)
        z = []
        for xt, cut in zip(gates.unbind(1), reset.unbind(1)):
            h = h.masked_fill(cut[:, None], 0)
            ir, iz, inn = xt.chunk(3, -1)
            hr, hz, hn = F.linear(h, self.core.weight_hh_l0, self.core.bias_hh_l0).chunk(3, -1)
            zt = (iz + hz).sigmoid()
            candidate = (inn + (ir + hr).sigmoid() * hn).tanh()
            h = candidate + zt * (h - candidate)
            z.append(h)
        return torch.stack(z, 1), (h,)

    def ssm(self, x, reset, state):
        h, hist = state
        u, gate = self.in_proj(x).chunk(2, -1)
        joined = torch.cat((hist, u), 1)
        segment = F.pad(reset.long().cumsum(1), (3, 0))
        # Mask convolution taps crossing an environment restart.
        spans = joined.unfold(1, 4, 1)
        same = segment.unfold(1, 4, 1) == segment[:, 3:, None]
        taps = self.conv.weight[:, 0]
        u = F.silu((spans * same[:, :, None, :] * taps).sum(-1) + self.conv.bias)
        dt, b, c = self.select(u).split((self.dt.in_features, self.state_size, self.state_size), -1)
        dt = F.softplus(self.dt(dt))
        a = torch.exp(-dt[..., None] * self.log_a.exp())
        a = a.masked_fill(reset[..., None, None], 0)
        v = (dt * u)[..., None] * b[:, :, None]
        if x.shape[1] == 1:
            h = a[:, 0] * h + v[:, 0]
            states = h[:, None]
        else:
            # Inclusive associative scan for h[t] = a[t]*h[t-1]+v[t].
            v = torch.cat((v[:, :1] + a[:, :1] * h[:, None], v[:, 1:]), 1)
            hop = 1
            while hop < x.shape[1]:
                v = torch.cat((v[:, :hop], v[:, hop:] + a[:, hop:] * v[:, :-hop]), 1)
                a = torch.cat((a[:, :hop], a[:, hop:] * a[:, :-hop]), 1)
                hop *= 2
            states, h = v, v[:, -1]
        out = ((states * c[:, :, None]).sum(-1) + self.d * u) * F.silu(gate)
        last = segment[:, -3:] == segment[:, -1:]
        return out, (h, joined[:, -3:].masked_fill(~last[:, :, None], 0))

    def transformer(self, x, reset, state):
        past_k, past_v, past_valid = state
        x = self.embed(x)
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, t, 3, 4, d // 4).unbind(2)
        keys = torch.cat((past_k, k), 1)
        vals = torch.cat((past_v, v), 1)
        steps = torch.arange(t, device=x.device)
        distance = steps[:, None] - torch.arange(1 - WINDOW, t, device=x.device)
        episode = reset.long().cumsum(1)
        all_episode = F.pad(episode, (WINDOW - 1, 0))
        valid = torch.cat((past_valid, torch.ones_like(reset)), 1)
        valid = valid[:, None] & (episode[:, :, None] == all_episode[:, None])
        valid = valid & (distance >= 0) & (distance < WINDOW)
        bias = self.relative[:, distance.clamp(0, WINDOW - 1)]
        bias = bias[None].masked_fill(~valid[:, None], -torch.inf)
        attended = F.scaled_dot_product_attention(q.transpose(1, 2), keys.transpose(1, 2),
                                                   vals.transpose(1, 2), attn_mask=bias)
        x = x + self.attn_out(attended.transpose(1, 2).reshape(b, t, d))
        x = x + self.ff(x)
        valid = torch.cat((past_valid, torch.ones_like(reset)), 1) & (all_episode == episode[:, -1:])
        return x, (keys[:, 1 - WINDOW:], vals[:, 1 - WINDOW:], valid[:, 1 - WINDOW:])

    def freetopo(self, x, reset, state):
        h = state[0]
        drive = self.drive(x).unflatten(-1, (COLUMNS, WIDTH))
        route = F.pad(entmax15(self.router(x)), (0, 1), value=1.)
        gate = self.gate(x).sigmoid()
        exposure = (route * (2 - route) * (1 + (1 - route).square())).clamp_max(1.)
        modulation = torch.cat((exposure[..., :-1] * (.45 + .55 * gate[..., :-1]),
                                gate[..., -1:]), -1)
        gain = self.rate.sigmoid() * modulation[..., None]
        z = []
        for xt, g, r, w in zip(drive.unbind(1), gain.unbind(1), reset.unbind(1), route.unbind(1)):
            h = h.masked_fill(r[:, None, None], 0)
            xt = xt + h * self.edge[0] + h.roll(1, -1) * self.edge[1] + h.roll(7, -1) * self.edge[2]
            h = h + g * (F.softsign(xt) - h)
            z.append((h * w[..., None]).sum(-2))
        z = self.read(torch.stack(z, 1))
        if not self.memory:
            return z, (h,)
        slot = state[-1]
        wk, rk, gate = self.keys(x).split((SLOTS, SLOTS, 1), -1)
        # Differentiable addressing of Delta-Rule rows from observation only.
        mix = wk.softmax(-1) * gate.sigmoid()
        target = self.write(x).tanh()
        recalled = []
        for w, r, v, cut in zip(mix.unbind(1), rk.softmax(-1).unbind(1),
                                target.unbind(1), reset.unbind(1)):
            slot = slot.masked_fill(cut[:, None, None], 0)
            slot = slot + w[..., None] * (v[:, None] - slot)
            recalled.append((r[..., None] * slot).sum(1))
        return z + F.linear(torch.stack(recalled, 1), self.read.weight), (h, slot)

    def forward(self, obs, reset, state):
        sensor_state = ()
        if self.use_predcode:
            filtered = []
            sensor_state = state[1:6]
            for xt, cut in zip(obs.unbind(1), reset.unbind(1)):
                clean, sensor_state = predcode(xt, cut, sensor_state, self.continuous)
                filtered.append(clean)
            obs = torch.stack(filtered, 1)
        x = self.enc(obs).tanh()
        if self.family == "FreeTopo":
            z, updated = self.freetopo(x, reset, state)
            updated = (updated[0], *sensor_state, *updated[1:])
        elif self.family == "GRU":
            z, updated = self.gru(x, reset, state)
        elif self.family == "MambaSSM":
            z, updated = self.ssm(x, reset, state)
        else:
            z, updated = self.transformer(x, reset, state)
        head = (self.skip(x) + self.mix(z)).tanh()
        return self.actor(head), self.value(head).squeeze(-1), updated

    def cost(self):
        """Batch 1 steady-state MACs for dot products and recurrence updates."""
        parameters = sum(p.numel() for p in self.parameters())
        macs = sum(m.in_features * m.out_features for m in self.modules()
                   if isinstance(m, nn.Linear))
        if self.family == "GRU":
            macs += 3 * self.hidden * (ENC + self.hidden) + self.hidden
        elif self.family == "MambaSSM":
            macs += 4 * self.hidden + 2 * self.hidden * self.state_size
        elif self.family == "CausalTransformer":
            macs += 2 * self.hidden * WINDOW
        else:
            macs += 5 * COLUMNS * WIDTH
            if self.memory:
                macs += 2 * SLOTS * WIDTH + WIDTH * self.hidden
        return {"parameters": parameters, "macs": macs}
