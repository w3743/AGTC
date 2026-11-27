"""Parameter-matched recurrent, transformer, and fixed-topology controls."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from freetopo_can import FreeTopoCAN, PolicyModel, StepOutput
from micro_agtc import MODALITY_DIMS


def parameter_count(model: nn.Module, *, trainable_only=False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def _freetopo_parameter_count(M: int, mod_dim: int) -> int:
    with torch.random.fork_rng(devices=[]):
        return parameter_count(FreeTopoCAN(M=M, K=min(5, M), mod_dim=mod_dim))


def _matched_width(target: int, multiple: int, quadratic: int, linear: int, constant: int) -> int:
    root = (math.sqrt(linear**2 + 4 * quadratic * max(target - constant, 0))
            - linear) / (2 * quadratic)
    lower = max(multiple, math.floor(root / multiple) * multiple)
    return min((lower, lower + multiple),
               key=lambda width: abs(quadratic * width**2 + linear * width + constant - target))


def matched_gru_width(target: int, M: int = 16, mod_dim: int = 16) -> int:
    # Encoder and head biases plus the three exploration log standard deviations.
    constant = (sum(MODALITY_DIMS.values()) + len(MODALITY_DIMS)) * mod_dim + 19 + 3
    linear = 3 * 4 * mod_dim + 6 + 19
    return _matched_width(target, M, 3, linear, constant)


class DenseGRU(PolicyModel):
    def __init__(self, target_params=None, M=16, mod_dim=16, *, hidden_size=None):
        if hidden_size is None:
            if target_params is None:
                target_params = _freetopo_parameter_count(M, mod_dim)
            hidden_size = matched_gru_width(target_params, M, mod_dim)
        if hidden_size < M or hidden_size % M:
            raise ValueError("hidden_size must be a positive multiple of M")
        super().__init__(mod_dim, hidden_size)
        self.M, self.hidden_size = M, hidden_size
        self.gru = nn.GRUCell(4 * mod_dim, hidden_size)

    def initial_state(self, batch_size: int) -> Tensor:
        return self.gru.weight_hh.new_zeros(batch_size, self.hidden_size)

    def step(self, obs, state, lesion_mask=None, *, noise=None) -> StepOutput:
        z = self.encoder(obs).flatten(1)
        awake = torch.ones(self.M, dtype=torch.bool, device=state.device)
        if lesion_mask is not None:
            awake = ~lesion_mask.to(device=state.device, dtype=torch.bool)
            hidden_mask = (~awake).repeat_interleave(self.hidden_size // self.M)
            state = state.masked_fill(hidden_mask, 0)
        state = self.gru(z, state)
        if lesion_mask is not None:
            state = state.masked_fill(hidden_mask, 0)
        awake = awake.expand(state.shape[0], -1)
        return self._outputs(state, state, awake, awake.to(state.dtype), noise)


def matched_mamba_width(target_params: int, M: int, mod_dim: int, n_layers: int,
                        d_state: int, dt_rank: int) -> int:
    constant = (sum(MODALITY_DIMS.values()) + len(MODALITY_DIMS)) * mod_dim + 22 + 2 * n_layers * d_state
    # Embedding, heads, final norm, and the per-block norm, dt bias, A, and D.
    linear = 4 * mod_dim + 21 + n_layers * (1 + 2 * (2 * dt_rank + 3 * d_state + 2))
    return _matched_width(target_params, M, 6 * n_layers, linear, constant)


def matched_transformer_dims(target_params: int, M: int, mod_dim: int,
                             n_layers: int, n_heads: int = 4) -> tuple[int, int]:
    constant = (sum(MODALITY_DIMS.values()) + len(MODALITY_DIMS)) * mod_dim + 22
    linear = 4 * mod_dim + 21 + 2 * n_layers + (2 * n_layers) // n_heads
    # Start near the SwiGLU ratio of 8/3, then fit the hidden width to the budget.
    width = _matched_width(target_params, M, 12 * n_layers, linear, constant)
    qk_norm = 2 * n_layers * (width // n_heads)
    remaining = target_params - (4 * n_layers * width**2 + (4 * mod_dim + 21 + 2 * n_layers) * width + constant + qk_norm)
    return width, max(1, round(remaining / (3 * n_layers * width)))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return x * (x.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt() * self.weight


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_inner: int, d_state: int, dt_rank: int, n_layers: int):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner)
        with torch.no_grad():
            dt = torch.empty_like(self.dt_proj.bias).uniform_(0.05, 0.30)
            self.dt_proj.bias.copy_(dt.expm1().log())
        self.b_norm = RMSNorm(d_state)
        self.c_norm = RMSNorm(d_state)
        rates = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(rates.log().repeat(d_inner, 1))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2 * n_layers))


class MambaSSM(PolicyModel):
    def __init__(self, target_params=None, M=16, mod_dim=16, n_layers=2, d_state=16,
                 dt_rank=16, *, d_model=None, stable_discretization=False):
        if min(M, mod_dim, n_layers, d_state, dt_rank) < 1:
            raise ValueError("M, mod_dim, n_layers, d_state and dt_rank must be positive")
        if d_model is None:
            if target_params is None:
                target_params = _freetopo_parameter_count(M, mod_dim)
            d_model = matched_mamba_width(target_params, M, mod_dim, n_layers, d_state, dt_rank)
        if d_model < M or d_model % M:
            raise ValueError("d_model must be a positive multiple of M")
        super().__init__(mod_dim, d_model)
        self.M, self.d_model, self.d_inner = M, d_model, 2 * d_model
        self.n_layers, self.d_state, self.dt_rank = n_layers, d_state, dt_rank
        self.stable_discretization = stable_discretization
        self.in_embed = nn.Linear(4 * mod_dim, d_model)
        self.blocks = nn.ModuleList(
            MambaBlock(d_model, self.d_inner, d_state, dt_rank, n_layers) for _ in range(n_layers))
        self.final_norm = RMSNorm(d_model)
        nn.init.constant_(self.final_norm.weight, 0.25)

    def initial_state(self, batch_size: int) -> Tensor:
        return self.in_embed.weight.new_zeros(batch_size, self.n_layers, self.d_inner, self.d_state)

    def step(self, obs, state: Tensor, lesion_mask=None, *, noise=None) -> StepOutput:
        x = self.in_embed(self.encoder(obs).flatten(1))
        awake = torch.ones(self.M, dtype=torch.bool, device=x.device)
        if lesion_mask is not None:
            awake = ~lesion_mask.to(device=x.device, dtype=torch.bool)
            model_mask = (~awake).repeat_interleave(self.d_model // self.M)
            inner_mask = (~awake).repeat_interleave(self.d_inner // self.M)
            x = x.masked_fill(model_mask, 0)

        next_states = []
        for layer, block in enumerate(self.blocks):
            u, gate = block.in_proj(block.norm(x)).chunk(2, dim=-1)
            u = F.silu(u)
            dt_in, b, c = block.x_proj(u).split((self.dt_rank, self.d_state, self.d_state), dim=-1)
            b, c = block.b_norm(b), block.c_norm(c)
            dt = F.softplus(block.dt_proj(dt_in)).unsqueeze(-1)
            if self.stable_discretization:
                rate = block.A_log.clamp(math.log(0.05), math.log(64)).exp()
                log_decay = -dt.clamp(1e-4, 0.5) * rate
                decay = log_decay.exp()
                # Integrate the input over the same interval as the decay.
                input_gain = -log_decay.expm1() / rate
            else:
                dt = dt.clamp(max=5.0)
                decay = (dt * -block.A_log.exp().unsqueeze(0)).exp()
                input_gain = dt
            drive = (input_gain * b.unsqueeze(1)) * u.unsqueeze(-1)
            h = decay * state[:, layer] + drive
            if lesion_mask is not None:
                h = h.masked_fill(inner_mask.unsqueeze(-1), 0)
            next_states.append(h)
            y = (h * c.unsqueeze(1)).sum(dim=-1) + u * block.D
            x = x + block.out_proj(y * F.silu(gate))
            if lesion_mask is not None:
                x = x.masked_fill(model_mask, 0)

        feat = self.final_norm(x)
        if lesion_mask is not None:
            feat = feat.masked_fill(model_mask, 0)
        awake = awake.expand(x.shape[0], -1)
        return self._outputs(feat, torch.stack(next_states, dim=1), awake, awake.to(x.dtype), noise)

    def core_macs_per_step(self) -> int:
        projections = self.d_inner * (3 * self.d_model + 2 * self.dt_rank + 2 * self.d_state)
        return self.n_layers * (projections + 4 * self.d_inner * self.d_state)


class TransformerState(NamedTuple):
    step_idx: int
    k_cache: Tensor
    v_cache: Tensor


def _apply_rope(q_or_k: Tensor, pos: int) -> Tensor:
    head_dim = q_or_k.shape[-1]
    indices = torch.arange(0, head_dim, 2, device=q_or_k.device, dtype=torch.float32)
    angles = pos * torch.exp((-math.log(10_000) / head_dim) * indices)
    cos, sin = angles.cos().to(q_or_k.dtype), angles.sin().to(q_or_k.dtype)
    even, odd = q_or_k[..., ::2], q_or_k[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, mlp_hidden: int, n_heads: int, n_layers: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(d_model // n_heads)
        self.k_norm = RMSNorm(d_model // n_heads)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.gate_up_proj = nn.Linear(d_model, 2 * mlp_hidden, bias=False)
        self.down_proj = nn.Linear(mlp_hidden, d_model, bias=False)
        residual_std = 0.02 / math.sqrt(2 * n_layers)
        nn.init.normal_(self.o_proj.weight, std=residual_std)
        nn.init.normal_(self.down_proj.weight, std=residual_std)


class CausalTransformer(PolicyModel):
    def __init__(self, target_params=None, M=16, mod_dim=16, n_layers=2, n_heads=4, *,
                 d_model=None, mlp_hidden=None):
        if min(M, mod_dim, n_layers, n_heads) < 1:
            raise ValueError("M, mod_dim, n_layers and n_heads must be positive")
        # RoPE rotates pairs of channels within each attention head.
        multiple = math.lcm(M, 2 * n_heads)
        if d_model is None or mlp_hidden is None:
            if (d_model is None) != (mlp_hidden is None):
                raise ValueError("Provide both d_model and mlp_hidden to set explicit dimensions")
            if target_params is None:
                target_params = _freetopo_parameter_count(M, mod_dim)
            d_model, mlp_hidden = matched_transformer_dims(target_params, multiple, mod_dim, n_layers, n_heads)
        if d_model < multiple or d_model % multiple or mlp_hidden < 1:
            raise ValueError("Expected positive widths, d_model divisible by M, and an even head_dim")
        super().__init__(mod_dim, d_model)
        self.M, self.d_model, self.mlp_hidden = M, d_model, mlp_hidden
        self.n_layers, self.n_heads, self.head_dim = n_layers, n_heads, d_model // n_heads
        self.in_embed = nn.Linear(4 * mod_dim, d_model)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, mlp_hidden, n_heads, n_layers) for _ in range(n_layers))
        self.final_norm = RMSNorm(d_model)
        nn.init.constant_(self.final_norm.weight, 0.25)

    def initial_state(self, batch_size: int) -> TransformerState:
        shape = (self.n_layers, batch_size, self.n_heads, 0, self.head_dim)
        weight = self.in_embed.weight
        return TransformerState(0, weight.new_empty(shape), weight.new_empty(shape))

    def step(self, obs, state: TransformerState, lesion_mask=None, *, noise=None) -> StepOutput:
        x = self.in_embed(self.encoder(obs).flatten(1))
        batch_size = x.shape[0]
        awake = torch.ones(self.M, dtype=torch.bool, device=x.device)
        if lesion_mask is not None:
            awake = ~lesion_mask.to(device=x.device, dtype=torch.bool)
            model_mask = (~awake).repeat_interleave(self.d_model // self.M)
            x = x.masked_fill(model_mask, 0)

        next_keys, next_values = [], []
        for layer, block in enumerate(self.blocks):
            qkv = block.qkv_proj(block.norm1(x)).reshape(batch_size, 3, self.n_heads, 1, self.head_dim)
            q, k, v = qkv.unbind(dim=1)
            q = _apply_rope(block.q_norm(q), state.step_idx)
            k = _apply_rope(block.k_norm(k), state.step_idx)
            keys = torch.cat((state.k_cache[layer], k), dim=2)
            values = torch.cat((state.v_cache[layer], v), dim=2)
            next_keys.append(keys)
            next_values.append(values)
            scores = torch.matmul(q, keys.transpose(-2, -1)) / math.sqrt(self.head_dim)
            ctx = torch.matmul(scores.softmax(dim=-1), values).reshape(batch_size, self.d_model)
            x = x + block.o_proj(ctx)
            gate, up = block.gate_up_proj(block.norm2(x)).chunk(2, dim=-1)
            x = x + block.down_proj(F.silu(gate) * up)
            if lesion_mask is not None:
                x = x.masked_fill(model_mask, 0)

        feat = self.final_norm(x)
        if lesion_mask is not None:
            feat = feat.masked_fill(model_mask, 0)
        awake = awake.expand(batch_size, -1)
        next_state = TransformerState(state.step_idx + 1, torch.stack(next_keys), torch.stack(next_values))
        return self._outputs(feat, next_state, awake, awake.to(x.dtype), noise)

    def core_macs_per_step(self, seq_len: int = 96) -> int:
        projections = 4 * self.d_model**2 + 3 * self.d_model * self.mlp_hidden
        return self.n_layers * (projections + self.d_model * (seq_len + 1))


class FixedRandomSparseCAN(FreeTopoCAN):
    route_noise_std = 0.0

    def __init__(self, *args, density=1 / (1 + math.exp(0.4)), **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= density <= 1:
            raise ValueError("density must lie in [0, 1]")
        indices = self.off_diagonal.nonzero()
        selected = torch.randperm(len(indices), device=indices.device)[:round(density * len(indices))]
        edges = indices[selected]
        mask = torch.zeros_like(self.A_logits)
        mask[edges[:, 0], edges[:, 1]] = 1
        if self.use_signed_graph:
            negative_edges = edges[:len(edges) // 2]
            mask[negative_edges[:, 0], negative_edges[:, 1]] = -1
        self.register_buffer("fixed_A", mask)
        self.A_logits.requires_grad_(False)
        self.E_logits.requires_grad_(False)
        self.R_logits.requires_grad_(False)
        self.router.requires_grad_(False)
        # A seeded random subset is fixed for the entire run.
        self.register_buffer("fixed_scores", torch.rand_like(self.A_logits[0]) - 0.5)

    @property
    def A(self) -> Tensor:
        return self.fixed_A

    def _scores(self, z: Tensor, m: Tensor) -> Tensor:
        return self.fixed_scores.expand(z.shape[0], -1)
