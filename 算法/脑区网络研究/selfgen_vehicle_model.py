"""Recurrent models for the offline driving study."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _rms(x):
    return x * (x.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt()


def _recurrent_rms(x, training):
    square_mean = x.square().mean(dim=-1, keepdim=True)
    exact = x * (square_mean + 1e-5).rsqrt()
    if not training or not torch.is_grad_enabled():
        return exact
    # Dormant modules can stay near zero. Bound the RMS Jacobian's gain
    # there while keeping forward normalization and residual state intact.
    surrogate = x * (square_mean + 0.36).rsqrt()
    return exact.detach() + 0.5 * (surrogate - surrogate.detach())


def _bounded_carry(gradient):
    # Bound the temporal branch per trajectory and per module while
    # preserving its direction and the same-step readout gradient.
    limit = 0.05
    norm2 = gradient.flatten(2).square().sum(-1).clamp_min(limit**2)
    scale = (limit * norm2.rsqrt()).view(*norm2.shape, *((1,) * (gradient.ndim - 2)))
    return gradient * scale


def _gradient_scale(x, scale):
    return x.detach() + scale * (x - x.detach())


def _feedback(obs, prediction, scale=1.0):
    return obs + 0.25 * torch.tanh(obs - _gradient_scale(prediction, scale))


def _balanced_mask(rows, cols, budget, *, exclude_diagonal=False):
    permissible = torch.ones(rows, cols, dtype=torch.bool)
    if exclude_diagonal:
        permissible.fill_diagonal_(False)
    if not 0 <= budget <= int(permissible.sum()):
        raise ValueError("edge budget is outside the permissible range")
    order = torch.randperm(rows)
    degrees = torch.full((rows,), budget // rows)
    degrees[order[:budget % rows]] += 1
    picks = torch.rand(rows, cols).masked_fill(~permissible, 2).argsort(-1)
    positions = torch.arange(cols).expand(rows, -1) < degrees[:, None]
    return torch.zeros_like(permissible).scatter_(1, picks, positions)


def _masked_weight(weight, mask, trainable):
    masked = weight * mask
    if trainable:
        masked = masked + (weight - weight.detach()) * (~mask)
    return masked


class _Heads(nn.Module):
    def __init__(self, width, obs_dim, action_dim, embedding_dim, risk_dim):
        super().__init__()
        self.obs_dim = obs_dim
        self.embedding = nn.Linear(width, embedding_dim)
        self.action = nn.Linear(width, action_dim)
        self.risk = nn.Linear(width, risk_dim)
        self.predict = nn.Linear(width, obs_dim)

    def _outputs(self, embedding_pool, action_pool=None, risk_pool=None):
        return {
            "embedding": self.embedding(embedding_pool),
            "action": self.action(embedding_pool if action_pool is None else action_pool).tanh(),
            "risk": self.risk(embedding_pool if risk_pool is None else risk_pool),
            "pred_obs": self.predict(embedding_pool),
        }

    def _zeros(self, shape, device, dtype):
        exemplar = self.embedding.weight
        return exemplar.new_zeros(shape, device=device, dtype=dtype)

    def forward(self, obs, state=None, **kwargs):
        if obs.ndim == 2:
            if state is None:
                state = self.initial_state(obs.shape[0], obs.device, obs.dtype)
            return self.step(obs, state, **kwargs)
        if obs.ndim != 3 or obs.shape[1] == 0:
            raise ValueError("obs must have shape [B,D] or [B,T,D] with T > 0")
        if state is None:
            state = self.initial_state(obs.shape[0], obs.device, obs.dtype)
        outputs = []
        for t in range(obs.shape[1]):
            output, state = self.step(obs[:, t], state, **kwargs)
            outputs.append(output)
        return {key: torch.stack([output[key] for output in outputs], dim=1) for key in outputs[0]}, state


class FreeTopo(_Heads):
    def __init__(
        self, obs_dim, group_sizes, action_dim=2, embedding_dim=16, risk_dim=1, *,
        modules=24, k=5, width=64, block_size=8, rank=8, hidden_budget=None,
        adjacency_budget=None, dynamic=True,
    ):
        super().__init__(width, obs_dim, action_dim, embedding_dim, risk_dim)
        if group_sizes is None:
            group_sizes = (obs_dim,)
        self.group_names = tuple(group_sizes) if isinstance(group_sizes, dict) else ()
        sizes = tuple(group_sizes.values()) if isinstance(group_sizes, dict) else tuple(group_sizes)
        if not sizes or min(sizes) <= 0 or sum(sizes) != obs_dim:
            raise ValueError("group_sizes must partition the original observation columns")
        if not (1 <= k <= modules) or block_size <= 0 or width % block_size:
            raise ValueError("invalid route count or FWP block size")
        self.M, self.k, self.width = modules, k, width
        self.block_size, self.rank = block_size, rank
        self.dynamic = dynamic
        self.groups = len(sizes)
        self.group_sizes = sizes
        self.register_buffer("obs_group", torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes)))
        hidden_budget = modules * width * width // 4 if hidden_budget is None else hidden_budget
        adjacency_budget = modules * k if adjacency_budget is None else adjacency_budget
        self.hidden_budget, self.adjacency_budget = hidden_budget, adjacency_budget
        self.register_buffer("hidden_mask", _balanced_mask(modules * width, width, hidden_budget).view(modules, width, width))
        self.register_buffer("adjacency_mask", _balanced_mask(modules, modules, adjacency_budget, exclude_diagonal=True))
        self.register_buffer("adjacency_allowed", ~torch.eye(modules, dtype=torch.bool), persistent=False)

        self.w_in = nn.Parameter(torch.randn(modules, width, obs_dim) / math.sqrt(obs_dim))
        self.w_h = nn.Parameter(torch.randn(modules, width, width) / math.sqrt(width))
        self.b = nn.Parameter(torch.zeros(modules, width))
        self.a_base = nn.Parameter(torch.randn(modules, modules) * 0.15)
        self.a_left = nn.Parameter(torch.randn(modules, rank) * 0.35)
        self.a_right = nn.Parameter(torch.randn(modules, rank) * 0.35)
        self.tau = nn.Parameter(torch.zeros(modules, width))
        self.group_w = nn.Parameter(torch.randn(modules, self.groups, width) * (0.1 / math.sqrt(width)))
        self.group_b = nn.Parameter(torch.randn(modules, self.groups) * 0.05)
        self.route_w = nn.Parameter(torch.randn(modules, width) * (0.1 / math.sqrt(width)))
        self.route_input = nn.Parameter(torch.randn(modules, obs_dim) * (0.3 / math.sqrt(obs_dim)))
        self.route_b = nn.Parameter(torch.zeros(modules))
        self.q = nn.Linear(width, rank, bias=False)
        self.k_proj = nn.Linear(width, rank, bias=False)
        self.read_w = nn.Parameter(torch.randn(3, modules, width) * (0.1 / math.sqrt(width)))
        self.read_b = nn.Parameter(torch.zeros(3, modules))

    def initial_state(self, batch_size, device=None, dtype=None):
        b, m, h, s = batch_size, self.M, self.width, self.block_size
        return (
            self._zeros((b, m, h), device, dtype),
            self._zeros((b, m, h // s, s, s), device, dtype),
            self._zeros((b, self.obs_dim), device, dtype),
        )

    def shuffled_wiring(self, seed, *, scope="white"):
        """Reassign sources within each row while preserving degree and values."""
        if scope not in {"white", "hidden", "joint"}:
            raise ValueError(f"unknown shuffle scope {scope!r}")
        rng = torch.Generator().manual_seed(int(seed))
        m = self.M
        if scope in {"white", "joint"}:
            allowed = ~torch.eye(m, dtype=torch.bool)
            source = torch.rand(m, m, generator=rng).masked_fill(~allowed, 2).argsort(dim=1)
            destination = torch.arange(m).expand(m, -1).masked_fill(~allowed, m).argsort(dim=1)
            permutation = torch.empty_like(source).scatter_(1, destination, source)
        else:
            permutation = torch.arange(m).expand(m, -1)
        permutation = permutation.to(self.a_base.device)
        white = permutation, self.adjacency_mask.gather(1, permutation)
        if scope == "white":
            return white
        hidden_source = torch.rand(tuple(self.hidden_mask.shape), generator=rng).argsort(dim=-1)
        hidden_source = hidden_source.to(self.w_h.device)
        return *white, hidden_source, self.hidden_mask.gather(-1, hidden_source)

    def shuffled(self, seed, *, scope="joint"):
        return self.shuffled_wiring(seed, scope=scope)

    def _low_rank_a(self):
        return torch.tanh(self.a_left @ self.a_right.T / math.sqrt(self.rank))

    def _slow_weights(self, wiring):
        raw_a = self.a_base + self._low_rank_a()
        hidden = _masked_weight(self.w_h, self.hidden_mask, self.dynamic and self.training)
        if wiring is None:
            raw_a = _masked_weight(raw_a, self.adjacency_mask, self.dynamic and self.training)
        else:
            permutation, mask = wiring[:2]
            raw_a = raw_a.gather(1, permutation) * mask
            if len(wiring) == 4:
                hidden_source, hidden_mask = wiring[2:]
                hidden = self.w_h.gather(-1, hidden_source) * hidden_mask
        return hidden, raw_a

    def _step(self, obs, state, slow_weights, freeze_mask):
        h, fwp, prediction = state
        hidden, base = slow_weights
        effective_obs = _feedback(obs, prediction, scale=0.1)
        norm_h = _recurrent_rms(h, self.training)
        if freeze_mask is None:
            allowed = torch.ones_like(h[..., 0], dtype=torch.bool)
        else:
            allowed = ~freeze_mask.to(device=h.device, dtype=torch.bool).expand_as(h[..., 0])
        score = (norm_h * self.route_w).sum(-1) + F.linear(effective_obs, self.route_input, self.route_b)
        masked_score = score.masked_fill(~allowed, torch.finfo(score.dtype).min)
        # A lesion removes its original routing slot and outgoing messages.
        chosen = score.topk(self.k, dim=-1).indices
        active = torch.zeros_like(allowed).scatter(1, chosen, True) & allowed
        route = active.to(h.dtype)
        if self.training:
            relaxed = (self.k * masked_score.softmax(-1)).clamp(max=1) * allowed
            route = route + 0.25 * (relaxed - relaxed.detach())

        group_route = (torch.einsum("bmh,mgh->bmg", norm_h, self.group_w) + self.group_b).softmax(-1)
        routed_input = effective_obs.unsqueeze(1) * group_route.index_select(-1, self.obs_group) * self.groups
        sensory = torch.bmm(routed_input.transpose(0, 1), self.w_in.transpose(-1, -2)).transpose(0, 1)
        recurrent = torch.bmm(norm_h.transpose(0, 1), hidden.transpose(-1, -2)).transpose(0, 1)
        query, key = self.q(norm_h), self.k_proj(norm_h)
        edges = base * torch.tanh(1 + (query @ key.transpose(-1, -2)) / math.sqrt(self.rank))
        edges = edges * allowed.unsqueeze(1)
        message = (edges @ norm_h) / (1 + edges.abs().sum(-1, keepdim=True))

        pre = _rms(sensory + recurrent + message + self.b).unflatten(-1, (-1, self.block_size))
        fast = (fwp @ pre.unsqueeze(-1)).squeeze(-1)
        candidate = (pre + fast).tanh()
        next_h = h + route.unsqueeze(-1) * self.tau.sigmoid() * (candidate.flatten(-2) - h)
        correction = (candidate - fast).unsqueeze(-1) * pre.unsqueeze(-2)
        next_fwp = (0.99 * fwp + (0.04 / self.block_size) * correction).clamp(-2, 2)
        next_fwp = torch.where(active[..., None, None, None], next_fwp, fwp)

        logits = torch.einsum("bmh,emh->bem", next_h, self.read_w) + self.read_b
        masked_logits = logits.masked_fill(~active.unsqueeze(1), torch.finfo(logits.dtype).min)
        readout = masked_logits.softmax(-1) * active.unsqueeze(1)
        pooled = readout @ next_h
        output = self._outputs(*pooled.unbind(dim=1))
        output.update(route=route, group_route=group_route, readout=readout)
        if self.training and torch.is_grad_enabled():
            next_h, next_fwp = next_h.view_as(next_h), next_fwp.view_as(next_fwp)
            next_h.register_hook(_bounded_carry)
            next_fwp.register_hook(_bounded_carry)
        return output, (next_h, next_fwp, output["pred_obs"])

    def step(self, obs, state, *, wiring=None, freeze_mask=None):
        return self._step(obs, state, self._slow_weights(wiring), freeze_mask)

    def forward(self, obs, state=None, *, wiring=None, freeze_mask=None):
        if obs.ndim == 2:
            return super().forward(obs, state, wiring=wiring, freeze_mask=freeze_mask)
        if obs.ndim != 3 or obs.shape[1] == 0:
            raise ValueError("obs must have shape [B,D] or [B,T,D] with T > 0")
        if state is None:
            state = self.initial_state(obs.shape[0], obs.device, obs.dtype)
        slow = self._slow_weights(wiring)
        outputs = []
        for t in range(obs.shape[1]):
            output, state = self._step(obs[:, t], state, slow, freeze_mask)
            outputs.append(output)
        return {key: torch.stack([output[key] for output in outputs], dim=1) for key in outputs[0]}, state

    @torch.no_grad()
    def rewire(self, optimizer, fraction=0.05):
        if not 0 <= fraction <= 1:
            raise ValueError("rewire fraction must be in [0, 1]")
        counts = {"hidden": 0, "adjacency": 0}
        if not self.dynamic:
            return counts
        for name, mask, weight, allowed, budget in (
            ("hidden", self.hidden_mask, self.w_h, None, self.hidden_budget),
            ("adjacency", self.adjacency_mask, self.a_base, self.adjacency_allowed, self.adjacency_budget),
        ):
            if weight.grad is None:
                continue
            active = mask.flatten()
            capacity = active.numel() if allowed is None else self.M * (self.M - 1)
            count = min(round(budget * fraction), budget, capacity - budget)
            if not count:
                continue
            low_rank = self._low_rank_a().flatten() if name == "adjacency" else None
            values = weight.detach().flatten()
            if low_rank is not None:
                values = values + low_rank
            derivatives = weight.grad.detach().flatten().abs()
            inactive = ~active if allowed is None else ~active & allowed.flatten()
            prune = values.abs().masked_fill(~active, float("inf")).topk(count, largest=False).indices
            grow = derivatives.masked_fill(~inactive, -float("inf")).topk(count).indices
            active.index_fill_(0, prune, False)
            active.index_fill_(0, grow, True)
            reset_indices = torch.cat((prune, grow))
            weight.view(-1).index_fill_(0, reset_indices, 0)
            if low_rank is not None:
                weight.view(-1).index_copy_(0, grow, -low_rank.index_select(0, grow))
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                moment = optimizer.state.get(weight, {}).get(key)
                if moment is not None:
                    moment.view(-1).index_fill_(0, reset_indices, 0)
            counts[name] = count
        return counts

    @torch.no_grad()
    def structure_summary(self):
        """Report learned structure in a format suitable for JSON snapshots."""
        adjacency = (self.a_base + self._low_rank_a()) * self.adjacency_mask
        return {
            "modules": self.M,
            "k": self.k,
            "hidden_budget": self.hidden_budget,
            "adjacency_budget": self.adjacency_budget,
            "hidden_row_degree": self.hidden_mask.sum(-1).tolist(),
            "hidden_module_degree": self.hidden_mask.sum((-2, -1)).tolist(),
            "adjacency_row_degree": self.adjacency_mask.sum(-1).tolist(),
            "adjacency_column_degree": self.adjacency_mask.sum(-2).tolist(),
            "adjacency_mask": self.adjacency_mask.tolist(),
            "adjacency_signed": adjacency.tolist(),
            "adjacency_positive": (adjacency > 0).sum().item(),
            "adjacency_negative": (adjacency < 0).sum().item(),
            "tau": self.tau.sigmoid().tolist(),
            "group_names": list(self.group_names),
            "group_sizes": list(self.group_sizes),
            "group_weight_norm": self.group_w.norm(dim=-1).tolist(),
            "group_bias": self.group_b.tolist(),
            "readout_order": ["embedding", "action", "risk"],
            "readout_weight_norm": self.read_w.norm(dim=-1).tolist(),
            "readout_bias": self.read_b.tolist(),
        }


SelfGenFreeTopo = FreeTopo


class DenseGRU(_Heads):
    def __init__(self, obs_dim, action_dim=2, embedding_dim=16, risk_dim=1, *, width=304):
        super().__init__(width, obs_dim, action_dim, embedding_dim, risk_dim)
        self.width = width
        self.gru = nn.GRUCell(obs_dim, width)

    def initial_state(self, batch_size, device=None, dtype=None):
        return self._zeros((batch_size, self.width), device, dtype), self._zeros((batch_size, self.obs_dim), device, dtype)

    def step(self, obs, state, **_):
        h, prediction = state
        h = self.gru(_feedback(obs, prediction), h)
        output = self._outputs(h)
        return output, (h, output["pred_obs"])


class _MambaBlock(nn.Module):
    def __init__(self, width, inner, state_size, dt_rank, kernel):
        super().__init__()
        self.inner, self.state_size, self.dt_rank, self.kernel = inner, state_size, dt_rank, kernel
        self.in_proj = nn.Linear(width, 2 * inner)
        self.conv_weight = nn.Parameter(torch.empty(inner, kernel))
        self.conv_bias = nn.Parameter(torch.zeros(inner))
        nn.init.uniform_(self.conv_weight, -1 / math.sqrt(kernel), 1 / math.sqrt(kernel))
        self.x_proj = nn.Linear(inner, dt_rank + 2 * state_size, bias=False)
        self.dt_proj = nn.Linear(dt_rank, inner)
        dt_init = torch.empty(inner).uniform_(math.log(0.001), math.log(0.1)).exp()
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt_init + torch.log(-torch.expm1(-dt_init)))
        self.A_log = nn.Parameter(torch.arange(1, state_size + 1, dtype=torch.float32).log().repeat(inner, 1))
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, width)

    def coefficients(self):
        return -self.A_log.float().clamp(-8, 8).exp()

    def step(self, residual, history, ssm, poles):
        value, gate = self.in_proj(_rms(residual)).chunk(2, dim=-1)
        window = torch.cat((history, value.unsqueeze(-1)), dim=-1)
        value = F.silu((window * self.conv_weight).sum(-1) + self.conv_bias)
        delta, drive, read = self.x_proj(value).split((self.dt_rank, self.state_size, self.state_size), dim=-1)
        dt = F.softplus(self.dt_proj(delta).float()).clamp(1e-4, 1.0).unsqueeze(-1)
        exponent = dt * poles
        decay = exponent.exp()
        zoh = exponent.expm1() / poles
        ssm = decay * ssm + zoh * drive.float().unsqueeze(1) * value.float().unsqueeze(-1)
        scan = (ssm * read.float().unsqueeze(1)).sum(-1).to(value.dtype)
        output = residual + self.out_proj((scan + self.D * value) * F.silu(gate))
        return output, window[..., 1:], ssm


class StableMamba(_Heads):
    def __init__(
        self, obs_dim, action_dim=2, embedding_dim=16, risk_dim=1, *,
        width=144, inner=None, state_size=16, dt_rank=12, kernel=4, layers=2,
        feedback_grad_scale=0.1,
    ):
        super().__init__(width, obs_dim, action_dim, embedding_dim, risk_dim)
        if kernel < 1 or layers < 1:
            raise ValueError("kernel and layer count must be positive")
        inner = 2 * width if inner is None else inner
        self.feedback_grad_scale = feedback_grad_scale
        self.input_proj = nn.Linear(obs_dim, width)
        self.blocks = nn.ModuleList(_MambaBlock(width, inner, state_size, dt_rank, kernel) for _ in range(layers))

    def initial_state(self, batch_size, device=None, dtype=None):
        return (
            self._zeros((batch_size, self.obs_dim), device, dtype),
            *(
                (
                    self._zeros((batch_size, block.inner, block.kernel - 1), device, dtype),
                    self._zeros((batch_size, block.inner, block.state_size), device, torch.float32),
                )
                for block in self.blocks
            ),
        )

    def _step(self, obs, state, coefficients):
        previous, *block_states = state
        x = self.input_proj(_feedback(obs, previous, self.feedback_grad_scale))
        next_states = []
        for block, (history, ssm), poles in zip(self.blocks, block_states, coefficients):
            x, history, ssm = block.step(x, history, ssm, poles)
            next_states.append((history, ssm))
        output = self._outputs(_rms(x))
        return output, (output["pred_obs"], *next_states)

    def step(self, obs, state, **_):
        return self._step(obs, state, [block.coefficients() for block in self.blocks])

    def forward(self, obs, state=None, **kwargs):
        if obs.ndim == 2:
            return super().forward(obs, state, **kwargs)
        if obs.ndim != 3 or obs.shape[1] == 0:
            raise ValueError("obs must have shape [B,D] or [B,T,D] with T > 0")
        if state is None:
            state = self.initial_state(obs.shape[0], obs.device, obs.dtype)
        coefficients = [block.coefficients() for block in self.blocks]
        outputs = []
        for t in range(obs.shape[1]):
            output, state = self._step(obs[:, t], state, coefficients)
            outputs.append(output)
        return {key: torch.stack([output[key] for output in outputs], dim=1) for key in outputs[0]}, state


class _TransformerBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ff_in = nn.Linear(width, 4 * width)
        self.ff_out = nn.Linear(4 * width, width)

    def forward(self, x, old_key, old_value, mask):
        q, key, value = (
            part.unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for part in self.qkv(_rms(x)).chunk(3, dim=-1)
        )
        key = torch.cat((old_key, key), dim=2)
        value = torch.cat((old_value, value), dim=2)
        attn = F.scaled_dot_product_attention(q, key, value, attn_mask=mask)
        x = x + self.proj(attn.transpose(1, 2).flatten(-2))
        return x + self.ff_out(F.gelu(self.ff_in(_rms(x)))), key, value


class CausalTransformer(_Heads):
    def __init__(
        self, obs_dim, action_dim=2, embedding_dim=16, risk_dim=1, *,
        width=96, layers=3, heads=4, context=128,
    ):
        super().__init__(width, obs_dim, action_dim, embedding_dim, risk_dim)
        if heads <= 0 or width % heads or width % 2 or context <= 0:
            raise ValueError("invalid transformer dimensions")
        self.width, self.heads, self.context = width, heads, context
        self.input_proj = nn.Linear(obs_dim, width)
        self.blocks = nn.ModuleList(_TransformerBlock(width, heads) for _ in range(layers))
        inv_freq = torch.exp(-math.log(10000.0) * torch.arange(0, width, 2) / width)
        self.register_buffer("inv_freq", inv_freq)

    def initial_state(self, batch_size, device=None, dtype=None):
        cache_shape = batch_size, self.heads, self.context, self.width // self.heads
        return (
            self._zeros((), device, torch.int64),
            *(tuple(self._zeros(cache_shape, device, dtype) for _ in range(2)) for _ in self.blocks),
        )

    def forward(self, obs, state=None, **_):
        if obs.ndim == 2:
            return super().forward(obs, state)
        if obs.ndim != 3 or obs.shape[1] == 0:
            raise ValueError("obs must have shape [B,D] or [B,T,D] with T > 0")
        if state is None:
            state = self.initial_state(obs.shape[0], obs.device, obs.dtype)
        pos, *caches = state
        steps = torch.arange(obs.shape[1], device=obs.device)
        positions = (pos + steps).unsqueeze(-1) * self.inv_freq
        sinusoid = torch.cat((positions.sin(), positions.cos()), dim=-1).to(obs.dtype)
        x = self.input_proj(obs) + sinusoid
        key_offsets = torch.arange(-self.context, obs.shape[1], device=obs.device)
        distance = steps[:, None] - key_offsets
        mask = (distance >= 0) & (distance < self.context) & (pos + key_offsets >= 0)
        next_caches = []
        for block, (key, value) in zip(self.blocks, caches):
            x, key, value = block(x, key, value, mask)
            next_caches.append((key[:, :, -self.context :], value[:, :, -self.context :]))
        return self._outputs(_rms(x)), (pos + obs.shape[1], *next_caches)

    def step(self, obs, state, **_):
        output, state = self.forward(obs.unsqueeze(1), state)
        return {key: value[:, 0] for key, value in output.items()}, state


def detach_state(state):
    """Detach recurrence between truncated backpropagation segments."""
    if isinstance(state, torch.Tensor):
        return state.detach()
    return tuple(detach_state(item) for item in state)


def build_model(name, obs_dim, group_sizes=None, action_dim=2, embedding_dim=16, risk_dim=1, **kwargs):
    """Construct a study model from one of its CLI or display names."""
    name = name.lower().replace("-", "").replace("_", "").replace("+", "").replace(" ", "")
    heads = dict(action_dim=action_dim, embedding_dim=embedding_dim, risk_dim=risk_dim)
    if name in {"selfgen", "selfgenfreetopo", "dynamic", "freetopo"}:
        return FreeTopo(obs_dim, group_sizes, **heads, **kwargs, dynamic=True)
    if name in {"static", "staticfreetopo", "freetopostatic"}:
        return FreeTopo(obs_dim, group_sizes, **heads, **kwargs, dynamic=False)
    if name in {"mamba", "stablemamba", "mambastable", "mambastyle"}:
        return StableMamba(obs_dim, **heads, **kwargs)
    if name in {"gru", "densegru"}:
        return DenseGRU(obs_dim, **heads, **kwargs)
    if name in {"transformer", "causaltransformer"}:
        return CausalTransformer(obs_dim, **heads, **kwargs)
    raise ValueError(f"unknown study architecture {name!r}")
