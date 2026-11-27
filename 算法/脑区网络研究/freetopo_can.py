"""FreeTopo-RNN with a dense reference and sparse CPU inference."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from micro_agtc import MODALITY_DIMS, next_observation_target, split_observation


class CANState(NamedTuple):
    h: Tensor
    m: Tensor
    ema: Tensor | None = None
    fast_w: Tensor | None = None
    prev_pred: Tensor | None = None


class StepOutput(NamedTuple):
    action: Tensor
    state: CANState | Tensor | tuple[int, Tensor, Tensor]
    world_pred: Tensor
    awake: Tensor
    wake_probs: Tensor
    hard_det: Tensor


class ModalityEncoder(nn.Module):
    def __init__(self, mod_dim: int):
        super().__init__()
        self.encoders = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(size, mod_dim), nn.ReLU())
            for name, size in MODALITY_DIMS.items()
        })

    def forward(self, obs: dict[str, Tensor] | Tensor) -> Tensor:
        if isinstance(obs, Tensor):
            obs = split_observation(obs)
        return torch.stack([encoder(obs[name]) for name, encoder in self.encoders.items()], dim=1)


class PolicyModel(nn.Module):
    def __init__(self, mod_dim: int, feature_dim: int):
        super().__init__()
        self.encoder = ModalityEncoder(mod_dim)
        self.action_head = nn.Linear(feature_dim, 3)
        self.world_head = nn.Linear(feature_dim, 16)
        self.log_std = nn.Parameter(torch.full((3,), math.log(0.30)))
        self.pre_action: Tensor | None = None
        nn.init.zeros_(self.action_head.bias)

    def _outputs(self, feat: Tensor, state, awake: Tensor, probs: Tensor, noise: Tensor | None,
                 hard_det: Tensor | None = None):
        pre_action = self.action_head(feat)
        if noise is not None:
            pre_action = pre_action + self.log_std.clamp(-5, 1).exp() * noise
        self.pre_action = pre_action
        return StepOutput(pre_action.tanh(), state, self.world_head(feat), awake, probs,
                          awake if hard_det is None else hard_det)


class TaskQuery(nn.Module):
    """Use the observable instruction and urgency to modulate microcolumn use."""

    def __init__(self, columns: int, mode: str):
        super().__init__()
        if mode not in ("readout", "route", "binding"):
            raise ValueError(f"unknown task query mode: {mode!r}")
        self.mode = mode
        self.read_gain = nn.Linear(6, columns)
        nn.init.zeros_(self.read_gain.weight)
        nn.init.zeros_(self.read_gain.bias)
        if mode != "readout":
            self.route_bias = nn.Linear(6, columns)
            nn.init.zeros_(self.route_bias.weight)
            nn.init.zeros_(self.route_bias.bias)

    def forward(self, obs):
        context = obs["context"]
        rule = context[:, 1:3]
        urgency = ((0.42 - context[:, :1]).relu() / 0.22).clamp(max=1.0)
        camera = obs["gimbal_cam"].reshape(-1, 8, 4)
        target = (camera[:, :, 1:3] * rule[:, None, :]).sum(dim=-1)
        charger = camera[:, :, 3] * urgency
        target_visible = target.amax(dim=-1, keepdim=True)
        charger_visible = charger.amax(dim=-1, keepdim=True)
        intent = torch.cat((rule * (1 - urgency), urgency, target_visible,
                            charger_visible, context[:, :1]), dim=-1)
        if self.mode == "binding":
            # Canonical goal channel shared across rules. Keep the obstacle
            # channel and expose the charger only to the extent of its urgency.
            camera = torch.stack((camera[:, :, 0], target, torch.zeros_like(target), charger), dim=-1)
            obs = {**obs, "gimbal_cam": camera.flatten(1),
                   "context": torch.cat((context[:, :3], target_visible), dim=-1)}
        bias = None if self.mode == "readout" else self.route_bias(intent)
        return obs, self.read_gain(intent), bias


class FreeTopoCAN(PolicyModel):
    """Modular recurrent network with optional self-edges in the signed message graph."""

    observation_target = staticmethod(next_observation_target)
    _version = 4
    route_noise_std = 0.05

    def __init__(self, M=16, d=48, K=5, r=8, mod_dim=16, *,
                 use_input_ema=False, use_block_fwp=False, use_pred_err=False,
                 use_signed_graph=False, fwp_dim=16, use_adaptive_k=False,
                 k_min=2, k_max=8, k_target=4.0, use_global_mod=False,
                 allow_self_loops=False, use_task_query_readout=False, task_query_mode="binding"):
        if min(M, d, K, r, mod_dim, fwp_dim) < 1 or K > M:
            raise ValueError("Expected positive dimensions and K <= M")
        if use_adaptive_k and not (1 <= k_min <= k_target <= k_max <= M):
            raise ValueError("Adaptive-K requires 1 <= k_min <= k_target <= k_max <= M")
        if allow_self_loops and not use_signed_graph:
            raise ValueError("Self-loops require use_signed_graph=True")
        super().__init__(mod_dim, M * d)
        self.M, self.d, self.K, self.r, self.mod_dim = M, d, K, r, mod_dim
        self.use_input_ema, self.use_block_fwp = use_input_ema, use_block_fwp
        self.use_pred_err, self.use_signed_graph = use_pred_err, use_signed_graph
        self.allow_self_loops = allow_self_loops
        self.fwp_dim = fwp_dim
        self.use_adaptive_k, self.use_global_mod = use_adaptive_k, use_global_mod
        self.k_min, self.k_max, self.k_target = k_min, k_max, k_target
        self.register_buffer("off_diagonal", ~torch.eye(
            M, dtype=torch.bool, device=self.action_head.weight.device))
        self.E_logits = nn.Parameter(torch.empty(4, M).normal_(mean=0.8, std=0.2))
        self.A_logits = nn.Parameter(torch.empty(M, M).normal_(mean=-0.2, std=0.2))
        if allow_self_loops:
            # Keep the original draw so off-diagonal weights and subsequent RNG stay paired.
            with torch.no_grad():
                self.A_logits.fill_diagonal_(0)
        self.R_logits = nn.Parameter(torch.empty(M).normal_(mean=1.0, std=0.2))
        self.router = nn.Sequential(nn.Linear(4 * mod_dim + M * r, 64), nn.ReLU(), nn.Linear(64, M))
        nn.init.normal_(self.router[-1].weight, std=0.2)
        nn.init.zeros_(self.router[-1].bias)

        # Store weights as contiguous [column, out, in] blocks.
        self.P = self._matrix(M, 4 * mod_dim, d)
        self.W_q = self._matrix(M, 2 * d, r)
        self.W_k = self._matrix(M, r, r)
        self.U = self._matrix(M, r, d)
        self.W_cell = self._matrix(M, 3 * d, 2 * d)
        self.b_cell = nn.Parameter(torch.zeros(M, 2 * d))
        self.V = self._matrix(M, d, r)
        self.message_scale = 1 / math.sqrt(k_target if use_adaptive_k else K)
        alpha = torch.linspace(math.log(0.18), math.log(0.95), M,
                               device=self.P.device, dtype=self.P.dtype).exp()
        self.tau_logits = nn.Parameter(alpha.logit())
        if use_input_ema:
            rho = torch.linspace(math.log(0.50), math.log(0.96), mod_dim,
                                 device=self.P.device, dtype=self.P.dtype).exp()
            self.ema_logits = nn.Parameter(rho.logit().repeat(4, 1))
            self.ema_mix = nn.Parameter(self.P.new_full((4, mod_dim), 0.2))
        if use_block_fwp:
            self.W_fwp_in = self._matrix(M, 2 * d, 3 * fwp_dim + 2)
            self.b_fwp_in = nn.Parameter(self.P.new_zeros(M, 3 * fwp_dim + 2))
            self.W_fwp_out = self._matrix(M, fwp_dim, d)
            with torch.no_grad():
                self.b_fwp_in[:, -1].fill_(math.log(0.85 / 0.15))
            nn.init.normal_(self.W_fwp_out, std=0.02)
        if use_pred_err:
            self.err_router = nn.Linear(16, M)
            self.err_proj = nn.Linear(16, 4 * mod_dim)
            nn.init.zeros_(self.err_router.weight)
            nn.init.zeros_(self.err_router.bias)
            nn.init.normal_(self.err_proj.weight, std=0.02)
            nn.init.zeros_(self.err_proj.bias)
        if use_adaptive_k:
            self.route_threshold = nn.Parameter(self.P.new_zeros(1))
        if use_global_mod:
            self.global_mod = nn.Linear(6, 3 * M + 1)
            nn.init.zeros_(self.global_mod.weight)
            nn.init.zeros_(self.global_mod.bias)
        self.task_query = TaskQuery(M, task_query_mode) if use_task_query_readout else None

    @staticmethod
    def _matrix(blocks: int, inputs: int, outputs: int) -> nn.Parameter:
        bound = math.sqrt(6 / (inputs + outputs))
        return nn.Parameter(torch.empty(blocks, outputs, inputs).uniform_(-bound, bound))

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        metadata = getattr(destination, "_metadata", None)
        if metadata is not None:
            metadata[prefix[:-1]]["allow_self_loops"] = self.allow_self_loops

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        version = local_metadata.get("version")
        old_norm = state_dict.pop(prefix + "read_norm.weight", None)
        state_dict.pop(prefix + "read_norm.bias", None)
        query = state_dict.get(prefix + "W_q")
        cell = state_dict.get(prefix + "W_cell")
        legacy_layout = version == 1 or (
            version is None and old_norm is None and cell is not None
            and cell.shape == (self.M, 3 * self.d, 2 * self.d))
        if legacy_layout:
            for name in ("P", "W_q", "W_k", "U", "W_cell", "V"):
                key = prefix + name
                if key in state_dict:
                    state_dict[key] = state_dict[key].transpose(1, 2).contiguous()
            query = state_dict.get(prefix + "W_q")
        if query is not None and query.shape == (self.M, self.r, self.d):
            # V1/V2 queried hidden state only. Retain that block and zero the new sensory block.
            state_dict[prefix + "W_q"] = F.pad(query, (self.d, 0))
        adjacency = state_dict.get(prefix + "A_logits")
        if (self.allow_self_loops and not local_metadata.get("allow_self_loops", False)
                and adjacency is not None and adjacency.shape == (self.M, self.M)):
            # Masked graphs and weights without metadata may contain dormant random logits.
            state_dict[prefix + "A_logits"] = adjacency.clone().fill_diagonal_(0)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    @property
    def E(self) -> Tensor:
        return self.E_logits.sigmoid()

    @property
    def A(self) -> Tensor:
        edges = self.A_logits.tanh() if self.use_signed_graph else self.A_logits.sigmoid()
        if self.allow_self_loops and self.use_signed_graph:
            return edges
        return edges * self.off_diagonal

    @property
    def R(self) -> Tensor:
        return self.R_logits.sigmoid()

    @property
    def alpha(self) -> Tensor:
        return self.tau_logits.sigmoid().clamp(0.01, 0.95)

    def topology_densities(self) -> dict[str, Tensor]:
        adjacency = self.A
        if self.allow_self_loops and self.use_signed_graph:
            adjacency = adjacency * self.off_diagonal
        edge_mass = (adjacency.abs() if self.use_signed_graph else adjacency).sum()
        return {
            "A_density": edge_mass / max(self.M * (self.M - 1), 1),
            "E_density": self.E.mean(), "R_density": self.R.mean(),
        }

    def routing_regularizer(self, hard_det: Tensor, probs: Tensor) -> Tensor:
        f = hard_det.float().mean(dim=(0, 1)).detach()
        p = probs.mean(dim=(0, 1))
        dead_push = ((0.12 - f).relu() * (-p.clamp_min(1e-6).log())).sum()
        monopoly_push = (2.0 * (f - 0.60).relu() * p).sum()
        loss = dead_push + monopoly_push
        if self.use_adaptive_k:
            hard_k = hard_det.float().sum(dim=-1)
            soft_k = probs.sum(dim=-1)
            k_ste = hard_k + (soft_k - soft_k.detach())
            loss = loss + 0.15 * (k_ste.mean() - self.k_target).square()
        return loss

    def initial_state(self, batch_size: int, *, fast_w_base: Tensor | None = None) -> CANState:
        ema = self.P.new_zeros(batch_size, 4, self.mod_dim) if self.use_input_ema else None
        fast_w = None
        if self.use_block_fwp:
            fast_w = (self._initial_fast_weights(batch_size) if fast_w_base is None else
                      fast_w_base.to(self.P).expand(batch_size, -1, -1, -1).clone())
        return CANState(self.P.new_zeros(batch_size, self.M, self.d),
                        self.P.new_zeros(batch_size, self.M, self.r), ema, fast_w)

    def _initial_fast_weights(self, batch_size):
        return self.P.new_zeros(batch_size, self.M, self.fwp_dim, self.fwp_dim)

    def consolidate_fast_weights(self, prev_base: Tensor | None, episode_fast_w: Tensor,
                                 decay: float = 0.75) -> Tensor:
        mean_fw = episode_fast_w.detach().mean(dim=0, keepdim=True)
        blended = (1.0 - decay) * mean_fw
        if prev_base is not None:
            blended = decay * prev_base + blended
        return blended.clamp(-4.0, 4.0)

    def _inputs(self, obs, state: CANState):
        if isinstance(obs, Tensor):
            obs = split_observation(obs)
        query_gain, query_bias = None, None
        if self.task_query is not None:
            obs, query_gain, query_bias = self.task_query(obs)
        z = self.encoder(obs)
        if self.use_input_ema:
            rho = self.ema_logits.sigmoid()
            ema = (1 - rho) * z
            if state.ema is not None:
                ema = rho * state.ema + ema
            state = state._replace(ema=ema)
            z = z + self.ema_mix * ema
        if self.use_block_fwp and state.fast_w is None:
            state = state._replace(fast_w=self._initial_fast_weights(z.shape[0]))
        error, error_scores = None, None
        if (self.use_pred_err or self.use_global_mod) and state.prev_pred is not None:
            error = (state.prev_pred - self.observation_target(obs)).detach().clamp(-3.0, 3.0)
        if self.use_pred_err and error is not None:
            z = z + self.err_proj(error).reshape_as(z)
            error_scores = self.err_router(error)
        modulation = self._modulation(obs, error) if self.use_global_mod else (None,) * 4
        if query_bias is not None:
            error_scores = query_bias if error_scores is None else error_scores + query_bias
        if query_gain is not None:
            threshold, beta, lam, gain = modulation
            modulation = threshold, beta, lam, query_gain if gain is None else gain + query_gain
        return z, state, error_scores, modulation

    def _modulation(self, obs, error):
        battery = obs["context"][:, 0]
        urgency = ((0.42 - battery).relu() / 0.22).clamp(max=1.0)
        hazard = obs["lidar"].amax(dim=-1)
        target_vis = obs["context"][:, 3]
        speed = obs["proprio"][:, :2].abs().mean(dim=-1)
        err_rms = (battery.new_zeros(battery.shape[0]) if error is None else
                   error.square().mean(dim=-1).clamp_min(1e-12).sqrt())
        g = torch.stack((battery, urgency, hazard, target_vis, speed, err_rms), dim=-1)
        return self.global_mod(g).split((1, self.M, self.M, self.M), dim=-1)

    def _scores(self, z: Tensor, m: Tensor) -> Tensor:
        return self.router(torch.cat((z.flatten(1), m.flatten(1)), dim=-1))

    def _route(self, z: Tensor, state: CANState, lesion_mask: Tensor | None,
               error_scores: Tensor | None = None, route_indices: Tensor | None = None,
               delta_thresh: Tensor | None = None):
        scores = self._scores(z, state.m)
        if error_scores is not None:
            scores = scores + error_scores
        if self.use_adaptive_k and route_indices is None:
            thresh = self.route_threshold if delta_thresh is None else self.route_threshold + delta_thresh
            probs = (scores - thresh).sigmoid()
            idx, hard_det = self._adaptive_route(scores, thresh)
            hard = hard_det
            if self.training and self.route_noise_std:
                routed_scores = scores + self.route_noise_std * torch.randn_like(scores)
                idx, hard = self._adaptive_route(routed_scores, thresh)
        else:
            probs = scores.softmax(dim=-1)
            idx = (scores.topk(self.K, dim=-1).indices if route_indices is None
                   else route_indices.expand(scores.shape[0], -1))
            hard_det = torch.zeros_like(scores, dtype=torch.bool).scatter(1, idx, True)
            hard = hard_det
            if route_indices is None and self.training and self.route_noise_std:
                routed_scores = scores + self.route_noise_std * torch.randn_like(scores)
                idx = routed_scores.topk(self.K, dim=-1).indices
                hard = torch.zeros_like(hard_det).scatter(1, idx, True)
        # Select on the original route, then silence lesions without backfilling.
        if lesion_mask is not None:
            lesion_mask = lesion_mask.to(device=z.device, dtype=torch.bool)
            hard = hard & ~lesion_mask
            hard_det = hard_det & ~lesion_mask
            probs = probs.masked_fill(lesion_mask, 0)
            fast_w = state.fast_w
            if fast_w is not None:
                fast_w = fast_w.masked_fill(lesion_mask[:, None, None], 0)
            state = state._replace(h=state.h.masked_fill(lesion_mask[:, None], 0),
                                   m=state.m.masked_fill(lesion_mask[:, None], 0), fast_w=fast_w)
        return state, hard, probs, idx, hard_det

    def _adaptive_route(self, scores: Tensor, thresh: Tensor):
        values, idx = scores.topk(self.k_max, dim=-1, sorted=True)
        keep = values > thresh
        keep[:, :self.k_min] = True
        return idx, torch.zeros_like(scores, dtype=torch.bool).scatter(1, idx, keep)

    def _keys(self, m: Tensor) -> Tensor:
        # Sleeping columns still provide their frozen messages as sender context.
        return torch.bmm(m.transpose(0, 1), self.W_k.transpose(1, 2)).transpose(0, 1)

    @staticmethod
    def _dynamic(q: Tensor, k: Tensor) -> Tensor:
        q_norm = F.normalize(q, dim=-1, eps=1e-6)
        k_norm = F.normalize(k, dim=-1, eps=1e-6)
        return (3.0 * torch.bmm(q_norm, k_norm.transpose(1, 2))).sigmoid()

    def _cell(self, x, c, h, weight, bias, alpha):
        cell = torch.bmm(torch.cat((x, c, h), dim=-1), weight.transpose(1, 2)) + bias[:, None]
        return self._cell_update(cell, h, alpha[:, None, None])

    @staticmethod
    def _cell_update(cell, h, alpha):
        gate, candidate = cell.chunk(2, dim=-1)
        return alpha * gate.sigmoid() * (candidate.tanh() - h)

    def _fast_weight_step(self, query_input, fast_w, *, gate=None, idx=None,
                          delta_beta=None, delta_lam=None):
        w_in, bias, w_out = self.W_fwp_in, self.b_fwp_in, self.W_fwp_out
        previous = fast_w
        if idx is not None:
            w_in = w_in.index_select(0, idx)
            bias = bias.index_select(0, idx)
            w_out = w_out.index_select(0, idx)
            previous = fast_w.index_select(1, idx)
            if delta_beta is not None:
                delta_beta = delta_beta.index_select(1, idx)
                delta_lam = delta_lam.index_select(1, idx)
        projected = torch.bmm(query_input, w_in.transpose(1, 2)) + bias[:, None]
        k, v, q, beta, lam = projected.transpose(0, 1).split(
            (self.fwp_dim, self.fwp_dim, self.fwp_dim, 1, 1), dim=-1)
        if delta_beta is not None:
            beta = beta + delta_beta.unsqueeze(-1)
            lam = lam + delta_lam.unsqueeze(-1)
        k = F.normalize(k, dim=-1, eps=1e-6)
        q = F.normalize(q, dim=-1, eps=1e-6)
        predicted = torch.einsum("bmij,bmj->bmi", previous, k)
        correction = torch.einsum("bmi,bmj->bmij", v.tanh() - predicted, k)
        candidate = (lam.sigmoid().unsqueeze(-1) * previous
                     + beta.sigmoid().unsqueeze(-1) * correction).clamp(-4.0, 4.0)
        updated = candidate if gate is None else previous + gate.unsqueeze(-1) * (candidate - previous)
        read = torch.einsum("bmij,bmj->bmi", updated, q)
        context = torch.bmm(read.transpose(0, 1), w_out.transpose(1, 2))
        return (updated if idx is None else fast_w.index_copy(1, idx, updated)), context

    def _read(self, state, awake, probs, noise=None, hard_det=None, read_gain=None):
        eff_R = self.R.view(1, self.M)
        if read_gain is not None:
            eff_R = eff_R * (1.0 + 0.5 * read_gain.tanh())
        feat = (state.h * eff_R.unsqueeze(-1)).flatten(1)
        out = self._outputs(feat, state, awake, probs, noise, hard_det)
        if self.use_pred_err or self.use_global_mod:
            out = out._replace(state=state._replace(prev_pred=out.world_pred.detach()))
        return out

    def step(self, obs, state: CANState, lesion_mask=None, *, noise=None,
             route_indices: Tensor | None = None) -> StepOutput:
        """Run a reference step, optionally forcing K unique module indices for an audit."""
        z, state, error_scores, (delta_thresh, delta_beta, delta_lam, read_gain) = self._inputs(obs, state)
        state, hard, probs, _, hard_det = self._route(
            z, state, lesion_mask, error_scores, route_indices, delta_thresh)
        gate = hard.to(z.dtype)
        if self.training:
            p_st = probs if self.use_adaptive_k else (probs * self.K).clamp(max=1.0)
            gate = gate + (p_st - p_st.detach())
        gate = gate.unsqueeze(-1)

        sensory = z.unsqueeze(0) * self.E.T[:, None, :, None]
        x = torch.bmm(sensory.flatten(2), self.P.transpose(1, 2))
        previous = state.h.transpose(0, 1)
        query_input = torch.cat((x, previous), dim=-1)
        q = torch.bmm(query_input, self.W_q.transpose(1, 2)).transpose(0, 1)
        dynamic = self._dynamic(q, self._keys(state.m))
        packed = torch.bmm(dynamic * self.A, state.m) * self.message_scale
        c = torch.bmm(packed.transpose(0, 1), self.U.transpose(1, 2))
        fast_w = state.fast_w
        if self.use_block_fwp:
            fast_w, read = self._fast_weight_step(
                query_input, fast_w, gate=gate, delta_beta=delta_beta, delta_lam=delta_lam)
            c = c + read
        delta = self._cell(x, c, previous, self.W_cell, self.b_cell, self.alpha)
        h = state.h + gate * delta.transpose(0, 1)
        m_cand = torch.bmm(h.transpose(0, 1), self.V.transpose(1, 2)).transpose(0, 1)
        m = state.m + gate * (m_cand - state.m)
        return self._read(CANState(h, m, state.ema, fast_w), hard, probs, noise, hard_det, read_gain)

    @torch.no_grad()
    def step_sparse_cpu(self, obs, state: CANState, lesion_mask=None) -> StepOutput:
        if self.training or state.h.device.type != "cpu" or state.h.shape[0] != 1:
            raise ValueError("step_sparse_cpu requires eval() and a single CPU sample")
        z, state, error_scores, (delta_thresh, delta_beta, delta_lam, read_gain) = self._inputs(obs, state)
        state, hard, probs, indices, _ = self._route(
            z, state, lesion_mask, error_scores, delta_thresh=delta_thresh)
        if self.use_adaptive_k:
            idx = hard[0].nonzero(as_tuple=True)[0]
        else:
            idx = indices[0]
            if lesion_mask is not None:
                idx = idx[hard[0, idx]]
        if idx.numel() == 0:
            return self._read(state, hard, probs, read_gain=read_gain)

        if self.d >= 96:
            updated = self._sparse_linear(z, state, idx, delta_beta=delta_beta, delta_lam=delta_lam)
            return self._read(updated, hard, probs, read_gain=read_gain)

        sensory = z.unsqueeze(0) * self.E.T.index_select(0, idx)[:, None, :, None]
        x = torch.bmm(sensory.flatten(2), self.P.index_select(0, idx).transpose(1, 2))
        previous = state.h.transpose(0, 1).index_select(0, idx)
        query_input = torch.cat((x, previous), dim=-1)
        q = torch.bmm(query_input, self.W_q.index_select(0, idx).transpose(1, 2))
        dynamic = self._dynamic(q.transpose(0, 1), self._keys(state.m))
        packed = torch.bmm(dynamic * self.A.index_select(0, idx), state.m) * self.message_scale
        c = torch.bmm(packed.transpose(0, 1), self.U.index_select(0, idx).transpose(1, 2))
        fast_w = state.fast_w
        if self.use_block_fwp:
            fast_w, read = self._fast_weight_step(
                query_input, fast_w, idx=idx, delta_beta=delta_beta, delta_lam=delta_lam)
            c = c + read
        updated = previous + self._cell(x, c, previous, self.W_cell.index_select(0, idx),
                                         self.b_cell.index_select(0, idx), self.alpha.index_select(0, idx))
        message = torch.bmm(updated, self.V.index_select(0, idx).transpose(1, 2))
        h, m = state.h.clone(), state.m.clone()
        h.index_copy_(1, idx, updated.transpose(0, 1))
        m.index_copy_(1, idx, message.transpose(0, 1))
        return self._read(CANState(h, m, state.ema, fast_w), hard, probs, read_gain=read_gain)

    def _sparse_linear(self, z: Tensor, state: CANState, idx: Tensor, *,
                       delta_beta=None, delta_lam=None) -> CANState:
        columns = idx.tolist()
        # Integer indexing gives F.linear a view of each contiguous weight block.
        sensory = (z * self.E.T.index_select(0, idx).unsqueeze(-1)).flatten(1)
        x = torch.stack([F.linear(sensory[i], self.P[j]) for i, j in enumerate(columns)])
        previous = state.h[0].index_select(0, idx)
        query_input = torch.cat((x, previous), dim=-1)
        q = torch.stack([F.linear(query_input[i], self.W_q[j]) for i, j in enumerate(columns)])
        dynamic = self._dynamic(q.unsqueeze(0), self._keys(state.m))
        packed = torch.bmm(dynamic * self.A.index_select(0, idx), state.m)[0] * self.message_scale
        c = torch.stack([F.linear(packed[i], self.U[j]) for i, j in enumerate(columns)])
        fast_w = state.fast_w
        if self.use_block_fwp:
            fast_w, read = self._fast_weight_step(
                query_input.unsqueeze(1), fast_w, idx=idx, delta_beta=delta_beta, delta_lam=delta_lam)
            c = c + read.squeeze(1)
        cell_input = torch.cat((x, c, previous), dim=-1)
        cell = torch.stack([F.linear(cell_input[i], self.W_cell[j], self.b_cell[j])
                            for i, j in enumerate(columns)])
        updated = previous + self._cell_update(cell, previous, self.alpha.index_select(0, idx)[:, None])
        message = torch.stack([F.linear(updated[i], self.V[j]) for i, j in enumerate(columns)])
        return CANState(state.h.index_copy(1, idx, updated.unsqueeze(0)),
                        state.m.index_copy(1, idx, message.unsqueeze(0)),
                        state.ema, fast_w)


FreeTopoRNN = FreeTopoCAN
