"""Offline, fixed-capacity graph with dense recurrent columns and discrete feedback."""
from functools import lru_cache
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
for directory in (RUNS / "axiomnet_v1", RUNS / "axiomnet_v3", RUNS.parent):
    sys.path.append(str(directory))

from models import SwiGLU, history
from models_v3 import AxiomBlockV3
from public_benchmark_models import entmax15


@triton.jit(do_not_specialize=["length"])
def delta_scan(Q, K, V, G, M0, CUT, READ, LAST, SAVED, GATES,
               length, heads: tl.constexpr, dim: tl.constexpr, tile: tl.constexpr,
               clip_inv_sq: tl.constexpr, save: tl.constexpr):
    # Layout and matrix scan follow delta_v3_cuda.py. The innovation has a smooth
    # vector norm bound, so its Jacobian is included in delta_reverse.
    p = tl.program_id(0)
    x = tl.arange(0, tile)
    valid = (x[:, None] < dim) & (x[None, :] < dim)
    matrix = x[:, None] * dim + x[None, :]
    index = p * dim * dim + matrix
    memory = tl.load(M0 + index, valid, 0)
    for t in range(length):
        i = p * length + t
        offset = i * dim + x
        cut = tl.load(CUT + (p // heads) * length + t)
        memory = tl.where(cut, 0., memory)
        a = tl.sigmoid(tl.load(G + 2 * i))
        b = tl.sigmoid(tl.load(G + 2 * i + 1))
        q = tl.load(Q + offset, x < dim, 0)
        k = tl.load(K + offset, x < dim, 0)
        v = tl.load(V + offset, x < dim, 0)
        if save:
            tl.store(SAVED + i * dim * dim + matrix, memory, valid)
            tl.store(GATES + 2 * i, a)
            tl.store(GATES + 2 * i + 1, b)
        error = v - a * tl.sum(memory * k[None, :], 1)
        damping = tl.rsqrt(1. + clip_inv_sq * tl.sum(error * error, 0))
        memory = a * memory + (b * damping * error[:, None]) * k[None, :]
        tl.store(READ + offset, tl.sum(memory * q[None, :], 1), x < dim)
    tl.store(LAST + index, memory, valid)


@triton.jit(do_not_specialize=["length"])
def delta_reverse(Q, K, V, CUT, LAST_GRAD, READ_GRAD, SAVED, GATES,
                  DQ, DK, DV, DG, DM, length, heads: tl.constexpr,
                  dim: tl.constexpr, tile: tl.constexpr, clip_inv_sq: tl.constexpr):
    p = tl.program_id(0)
    x = tl.arange(0, tile)
    valid = (x[:, None] < dim) & (x[None, :] < dim)
    matrix = x[:, None] * dim + x[None, :]
    index = p * dim * dim + matrix
    grad = tl.load(LAST_GRAD + index, valid, 0)
    for reverse in range(length):
        t = length - reverse - 1
        i = p * length + t
        offset = i * dim + x
        old = tl.load(SAVED + i * dim * dim + matrix, valid, 0)
        a = tl.load(GATES + 2 * i)
        b = tl.load(GATES + 2 * i + 1)
        q = tl.load(Q + offset, x < dim, 0)
        k = tl.load(K + offset, x < dim, 0)
        v = tl.load(V + offset, x < dim, 0)
        dy = tl.load(READ_GRAD + offset, x < dim, 0)
        prediction = tl.sum(old * k[None, :], 1)
        error = v - a * prediction
        damping = tl.rsqrt(1. + clip_inv_sq * tl.sum(error * error, 0))
        update = b * damping * error
        after = a * old + update[:, None] * k[None, :]
        dq = tl.sum(after * dy[:, None], 0)
        grad += dy[:, None] * q[None, :]
        grad_update = tl.sum(grad * k[None, :], 1)
        projection = tl.sum(error * grad_update, 0)
        dv = b * damping * (grad_update - clip_inv_sq * damping * damping * projection * error)
        dp = -a * dv
        dk = tl.sum(grad * update[:, None] + old * dp[:, None], 0)
        da = (tl.sum(tl.sum(grad * old, 1), 0) - tl.sum(dv * prediction, 0)) * a * (1. - a)
        db = damping * projection * b * (1. - b)
        tl.store(DQ + offset, dq, x < dim)
        tl.store(DK + offset, dk, x < dim)
        tl.store(DV + offset, dv, x < dim)
        tl.store(DG + 2 * i, da)
        tl.store(DG + 2 * i + 1, db)
        cut = tl.load(CUT + (p // heads) * length + t)
        grad = tl.where(cut, 0., a * grad + dp[:, None] * k[None, :])
    tl.store(DM + index, grad, valid)


class _DeltaScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, logits, memory, reset, clip_inv_sq, save):
        batch, heads, length, dim = q.shape
        read, last = torch.empty_like(q), torch.empty_like(memory)
        saved = q.new_empty((batch, heads, length, dim, dim)) if save else q.new_empty(0)
        gates = torch.empty_like(logits) if save else q.new_empty(0)
        delta_scan[(batch * heads,)](
            q, k, v, logits, memory, reset, read, last, saved, gates, length, heads,
            dim, triton.next_power_of_2(dim), clip_inv_sq, save,
            num_warps=4 if dim > 16 else 2, enable_fp_fusion=False)
        if save:
            ctx.save_for_backward(q, k, v, reset, saved, gates)
            ctx.clip_inv_sq = clip_inv_sq
        return read, last

    @staticmethod
    def backward(ctx, grad_read, grad_last):
        q, k, v, reset, saved, gates = ctx.saved_tensors
        batch, heads, length, dim = q.shape
        dq, dk, dv, dg = (torch.empty_like(value) for value in (q, k, v, gates))
        dm = q.new_empty((batch, heads, dim, dim))
        delta_reverse[(batch * heads,)](
            q, k, v, reset, grad_last.contiguous(), grad_read.contiguous(), saved, gates,
            dq, dk, dv, dg, dm, length, heads, dim, triton.next_power_of_2(dim),
            ctx.clip_inv_sq, num_warps=4 if dim > 16 else 2, enable_fp_fusion=False)
        return dq, dk, dv, dg, dm, None, None, None


def delta(q, k, v, logits, memory, reset, clip_inv_sq, fused):
    if fused and q.is_cuda:
        save = torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, logits, memory))
        q, k, v, logits = (x.transpose(1, 2).contiguous() for x in (q, k, v, logits))
        read, memory = _DeltaScan.apply(q, k, v, logits, memory.contiguous(),
                                       reset.contiguous(), clip_inv_sq, save)
        return read.transpose(1, 2), memory
    reads = []
    alpha, beta = logits.sigmoid().unbind(-1)
    for qt, kt, vt, a, b, cut in zip(*(x.unbind(1) for x in (q, k, v, alpha, beta, reset))):
        memory = memory.masked_fill(cut[:, None, None, None], 0)
        prediction = (memory * kt.unsqueeze(-2)).sum(-1)
        error = vt - a[..., None] * prediction
        damping = (1 + clip_inv_sq * error.square().sum(-1)).rsqrt()
        update = (b * damping)[..., None] * error
        memory = a[..., None, None] * memory + update.unsqueeze(-1) * kt.unsqueeze(-2)
        reads.append((memory * qt.unsqueeze(-2)).sum(-1))
    return torch.stack(reads, 1), memory


class DeltaColumn(nn.Module):
    parts = 2

    def __init__(self, width, heads, inner, fused=True):
        super().__init__()
        if width % heads:
            raise ValueError("Head width must be integral")
        self.width, self.heads, self.dim = width, heads, width // heads
        self.fused = fused
        self.clip_inv_sq = 1 / (4 * self.dim)
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.conv = nn.Parameter(torch.zeros(width, 4))
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.gates = nn.Linear(width, 2 * heads)
        self.out = nn.Linear(width, width, bias=False)
        self.out_gate = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.RMSNorm(width, eps=1e-6)
        self.ff = SwiGLU(width, inner)
        lives = torch.logspace(math.log10(2), math.log10(256), heads)
        with torch.no_grad():
            self.conv[:, -1] = 1
            self.gates.bias.view(heads, 2)[:, 0] = (-math.log(2) / lives).exp().logit()
            self.gates.bias.view(heads, 2)[:, 1] = 0

    def initial(self, batch, device):
        return (torch.zeros(batch, self.heads, self.dim, self.dim, device=device),
                torch.zeros(batch, 3, self.width, device=device))

    def forward(self, x, state, reset, gru_spans=None):
        memory, tail = state
        if reset is None:
            reset = x.new_zeros(x.shape[:2], dtype=torch.bool)
        z = self.norm(x)
        if z.size(1) == 1:
            tail = tail.masked_fill(reset[..., None], 0)
            window = torch.cat((tail, z), 1)
            z = (window.transpose(1, 2) * self.conv).sum(-1)[:, None]
            tail = window[:, 1:]
        else:
            windows, tail = history(z, reset, tail)
            z = (windows * self.conv).sum(-1)
        q, k, v = self.qkv(z).float().reshape(*x.shape[:2], 3, self.heads, self.dim).unbind(2)
        q, k = (F.normalize(value, dim=-1, eps=1e-6) for value in (q, k))
        gates = self.gates(z).float().reshape(*x.shape[:2], self.heads, 2)
        read, memory = delta(q, k, v, gates, memory, reset, self.clip_inv_sq, self.fused)
        read = read * (1 + read.square().mean(-1, keepdim=True)).rsqrt()
        x = x + self.out(read.flatten(-2) * F.silu(self.out_gate(z)))
        return x + self.ff(self.ff_norm(x)), (memory, tail)

    def macs(self):
        return linear_macs(self) + 4 * self.width + 3 * self.heads * self.dim ** 2


class GRUColumn(nn.Module):
    parts = 1

    def __init__(self, width, heads, inner):
        super().__init__()
        self.width = width
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.ff_norm = nn.RMSNorm(width, eps=1e-6)
        self.ff = SwiGLU(width, inner)

    def initial(self, batch, device):
        return (torch.zeros(batch, self.width, device=device),)

    def forward(self, x, state, reset, gru_spans=None):
        with torch.autocast(x.device.type, enabled=False):
            z = self.norm(x.float())
            hidden = state[0].unsqueeze(0)
            if z.size(1) == 1 and z.is_cuda:
                # Same weights and gate order as nn.GRU. ATen dispatches the
                # one-token GPU path to the fused GRUCell pointwise operation.
                h = state[0] if reset is None else state[0].masked_fill(reset, 0)
                h = torch._VF.gru_cell(z[:, 0], h, self.gru.weight_ih_l0, self.gru.weight_hh_l0,
                                       self.gru.bias_ih_l0, self.gru.bias_hh_l0)
                y, hidden = h[:, None], h[None]
            elif reset is None or z.size(1) == 1:
                if reset is not None:
                    hidden = hidden.masked_fill(reset[None, :, 0, None], 0)
                y, hidden = self.gru(z, hidden)
            else:
                reads = []
                if gru_spans is None:
                    gru_spans = tuple(range(z.size(1) + 1))
                for start, end in zip(gru_spans, gru_spans[1:]):
                    hidden = hidden.masked_fill(reset[None, :, start, None], 0)
                    y, hidden = self.gru(z[:, start:end], hidden)
                    reads.append(y)
                y = torch.cat(reads, 1)
        x = x + y
        return x + self.ff(self.ff_norm(x)), (hidden.squeeze(0),)

    def macs(self):
        return linear_macs(self) + 6 * self.width ** 2


class UnifiedColumn(AxiomBlockV3):
    parts = 3

    def __init__(self, width, heads, inner):
        super().__init__(width, heads, inner, unified=True)

    def forward(self, x, state, reset, gru_spans=None):
        y, state, _ = super().forward(x, state, reset)
        return y, state


def linear_macs(module):
    return sum(m.in_features * m.out_features for m in module.modules() if isinstance(m, nn.Linear))


def normalized(value):
    return F.rms_norm(value.float(), (value.size(-1),), eps=1e-6)


def components(nodes, incoming):
    """Mutual reachability and stable Kahn order. Both loops are capacity bounded."""
    reach = {node: {node} for node in nodes}
    for dst in nodes:
        for src in incoming[dst]:
            if src in reach:
                reach[src].add(dst)
    for pivot in nodes:
        for node in nodes:
            if pivot in reach[node]:
                reach[node].update(reach[pivot])
    groups = []
    remaining = set(nodes)
    for node in nodes:
        if node in remaining:
            group = tuple(src for src in nodes if src in reach[node] and node in reach[src])
            groups.append(group)
            remaining.difference_update(group)
    ordered = []
    while groups:
        group = next(g for g in groups if not any(
            dst in reach[src] for old in groups if old != g for src in old for dst in g))
        groups.remove(group)
        ordered.append(group)
    return tuple(ordered)


class NeuroGraphBackbone(nn.Module):
    """Slot and edge indices stay fixed. The last source is IN and last target OUT."""
    def __init__(self, width, heads, inner, n_max=8, n_init=4, feedback=True, homogeneous=False):
        super().__init__()
        if not 1 <= n_init <= n_max:
            raise ValueError("Expected 1 <= n_init <= n_max")
        self.width, self.n_max, self.n_init = width, n_max, n_init
        self.allow_feedback, self.homogeneous = feedback, homogeneous
        kinds = (UnifiedColumn,) if homogeneous else (DeltaColumn, GRUColumn)
        self.columns = nn.ModuleList(kinds[i % len(kinds)](width, heads, inner) for i in range(n_max))
        self.query = nn.Linear(width, 4, bias=False)
        self.keys = nn.Parameter(torch.empty(n_max + 1, n_max + 1, 4))
        self.gain = nn.Parameter(torch.zeros(n_max + 1, n_max + 1, width))
        self.alive = [i < n_init for i in range(n_max)]
        self.generation = [0] * n_max
        self.admission = [float(x) for x in self.alive]
        self.edges = [[False] * (n_max + 1) for _ in range(n_max + 1)]
        self.edge_admission = [[0.] * (n_max + 1) for _ in range(n_max + 1)]
        self._plan = {}
        self._sparse = None
        self.topology_version = 0
        self.capture_safe = False
        self.watch = False
        self.observations = []
        self.lifecycle = None
        with torch.no_grad():
            nn.init.normal_(self.keys, std=.20)
            for dst in range(n_init):
                self.set_edge(n_max, dst, 1., 1.)
                self.set_edge(dst, n_max, 1., 1.)
                if dst in (1, 2):
                    self.set_edge(0, dst, 1., 1.)
                if dst >= 3:
                    for src in sorted({0, dst - 2, dst - 1}):
                        self.set_edge(src, dst, 1., 1.)
        offsets = [0]
        for column in self.columns:
            offsets.append(offsets[-1] + column.parts)
        self.offsets = tuple(offsets)

    def get_extra_state(self):
        return dict(alive=self.alive.copy(), generation=self.generation.copy(),
                    admission=self.admission.copy(), edges=[row.copy() for row in self.edges],
                    edge_admission=[row.copy() for row in self.edge_admission],
                    lifecycle=self.lifecycle)

    def set_extra_state(self, state):
        self.alive, self.generation, self.admission = (list(state[k]) for k in
                                                       ("alive", "generation", "admission"))
        self.edges, self.edge_admission = ([list(row) for row in state[k]] for k in ("edges", "edge_admission"))
        self.lifecycle = state["lifecycle"]
        self.invalidate()

    def invalidate(self):
        self.topology_version += 1
        self._plan.clear()
        self._sparse = None

    def train(self, mode=True):
        if mode and self._sparse is not None:
            self.invalidate()
        return super().train(mode)

    @torch.no_grad()
    def set_edge(self, src, dst, admission, gain=None):
        if not self.valid_edge(src, dst):
            raise ValueError(f"Invalid edge {src} -> {dst}")
        if not 0 <= admission <= 1:
            raise ValueError("Admission must be in [0, 1]")
        self.edges[dst][src] = True
        self.edge_admission[dst][src] = admission
        if gain is not None:
            self.gain[dst, src].fill_(gain)
        self.invalidate()

    def valid_edge(self, src, dst):
        n = self.n_max
        return (0 <= src <= n and 0 <= dst <= n and (src, dst) != (n, n)
                and (self.allow_feedback or src == n or src < dst))

    def effective(self):
        n = self.n_max
        return [[self.edge_admission[d][s] * (self.admission[s] if s < n else 1.)
                 if self.edges[d][s] and (d == n or self.alive[d]) and (s == n or self.alive[s])
                 else 0. for s in range(n + 1)] for d in range(n + 1)]

    @torch.no_grad()
    def freeze_sparse_inference(self):
        """Skip provably output-disconnected blocks and zero-gain edge products."""
        if self.training:
            raise RuntimeError("Freeze the inference plan on an eval model")
        live = (self.gain != 0).any(-1).tolist()
        admission = self.effective()
        n = self.n_max
        enabled = [[bool(a and g) for a, g in zip(row, gains)] for row, gains in zip(admission, live)]
        needed = {s for s in range(n) if enabled[n][s]}
        for _ in range(n):
            needed.update(s for d in tuple(needed) for s in range(n) if enabled[d][s])
        self._plan.clear()
        self._sparse = needed, enabled

    def _structure(self):
        admission = self.effective()
        nodes = tuple(i for i, alive in enumerate(self.alive) if alive)
        if self._sparse is not None:
            needed, enabled = self._sparse
            nodes = tuple(i for i in nodes if i in needed)
            enabled = [row if d == self.n_max or d in needed else [False] * len(row)
                       for d, row in enumerate(enabled)]
        else:
            enabled = [[bool(a) for a in row] for row in admission]
        incoming = tuple(tuple(s for s, on in enumerate(row) if on) for row in enabled)
        groups = components(nodes, incoming)
        return admission, nodes, incoming, tuple((g, len(g) > 1 or g[0] in incoming[g[0]]) for g in groups)

    def plan(self, device):
        if device not in self._plan:
            admission, nodes, incoming, groups = self._structure()
            with torch.inference_mode(False), torch.no_grad():
                values = torch.tensor(admission, device=device)
                generation = torch.tensor(self.generation, dtype=torch.int64, device=device)
                self._plan[device] = (values, values.clamp_min(1e-30).log(), generation,
                                      nodes, incoming, groups)
        return self._plan[device]

    def initial(self, batch, device):
        old = tuple(part for col in self.columns for part in col.initial(batch, device))
        generation = self.plan(torch.device(device))[2]
        return old + (torch.zeros(batch, self.n_max, self.width, device=device), generation.expand(batch, -1))

    def _old(self, x, state, plan):
        generation = plan[2]
        if state is None:
            state = self.initial(len(x), x.device)
        carry = [state[self.offsets[i]:self.offsets[i + 1]] for i in range(self.n_max)]
        previous = state[-2]
        if any(self.generation):
            stale = state[-1] != generation
            previous = previous.masked_fill(stale[..., None], 0)
            for i in plan[3]:
                if self.generation[i]:
                    carry[i] = tuple(p.masked_fill(stale[:, i].view(-1, *((1,) * (p.ndim - 1))), 0)
                                     for p in carry[i])
        return carry, previous

    def _routes(self, source, admission, log_admission):
        size = self.n_max + 1
        logits = F.linear(self.query(source), self.keys.flatten(0, 1)).float()
        logits = logits.reshape(*source.shape[:2], size, size) + log_admission
        # Scores relative to the strongest admitted candidate. Entmax-1.5 gives
        # exactly zero to a candidate whose logit trails the maximum by >= 2.
        enabled = admission > 0
        top = logits.masked_fill(~enabled, -torch.inf).amax(-1, keepdim=True)
        top = torch.where(torch.isfinite(top), top, 0.)
        centered = (logits - top).clamp_min(-4).masked_fill(~enabled, -4.)
        return entmax15(centered).masked_fill(~enabled, 0.)

    @staticmethod
    def _sum(terms, empty):
        terms = iter(terms)
        result = next(terms, None)
        if result is None:
            return torch.zeros_like(empty)
        for term in terms:
            result = result + term
        return result

    @staticmethod
    def _delay(value, previous, reset):
        delayed = torch.cat((previous[:, None], value[:, :-1]), 1)
        return delayed if reset is None else delayed.masked_fill(reset[..., None], 0)

    def _column(self, node, u, carry, reset, inputs, spans=None):
        if inputs is not None:
            if not u.requires_grad:
                u.requires_grad_()
            u.retain_grad()
            inputs[node].append(u)
        y, carry[node] = self.columns[node](u, carry[node], reset, spans)
        return normalized(y)

    def _gru_spans(self, x, reset, groups):
        if (reset is None or self.capture_safe or x.size(1) == 1 or not any(
                not cyclic and isinstance(self.columns[g[0]], GRUColumn) for g, cyclic in groups)):
            return None
        boundaries = reset.any(0).tolist()
        return (0, *(t for t in range(1, len(boundaries)) if boundaries[t]), len(boundaries))

    def forward(self, x, state=None, reset=None):
        """x [B,T,D], reset [B,T] and flat batch-first recurrent state."""
        if x.ndim != 3 or not x.size(1) or x.size(-1) != self.width:
            raise ValueError("Expected a nonempty [batch, ticks, width] tensor")
        return self._execute(x, state, reset)

    def step(self, x, state=None, reset=None):
        y, state = self._execute(x[:, None], state, None if reset is None else reset[:, None])
        return y[:, 0], state

    def _execute(self, x, state, reset):
        n = self.n_max
        admission, log_admission, generation, nodes, edges, groups = plan = self.plan(x.device)
        carry, previous = self._old(x, state, plan)
        inputs = [[] for _ in range(n)] if self.training and self.watch and torch.is_grad_enabled() else None
        source = normalized(x)
        weights = self._routes(source, admission, log_admission)
        if self._sparse is not None and x.device.type == "cpu":
            support = weights.detach().ne(0).any(dim=(0, 1)).tolist()
            edges = tuple(tuple(s for s in row if support[d][s]) for d, row in enumerate(edges))
        scaled = [{s: (weights[:, :, d, s] * admission[d, s])[..., None] * self.gain[d, s]
                   for s in row} for d, row in enumerate(edges)]
        outputs = {n: source}
        delayed = {}
        if x.size(1) == 1:
            old = previous if reset is None else previous.masked_fill(reset[..., None], 0)
            for d in nodes:
                u = self._sum(((old[:, s:s + 1] if d <= s < n else outputs[s]) * scaled[d][s]
                               for s in edges[d]), source)
                outputs[d] = self._column(d, u, carry, reset, inputs)
        else:
            spans = self._gru_spans(x, reset, groups)
            for group, cyclic in groups:
                members = set(group)
                external = {}
                for d in group:
                    terms = []
                    for s in edges[d]:
                        if s in members:
                            continue
                        value = outputs[s]
                        if d <= s < n:
                            if s not in delayed:
                                delayed[s] = self._delay(value, previous[:, s], reset)
                            value = delayed[s]
                        terms.append(value * scaled[d][s])
                    external[d] = self._sum(terms, source)
                if not cyclic:
                    d = group[0]
                    outputs[d] = self._column(d, external[d], carry, reset, inputs, spans)
                    continue
                self._cyclic(group, members, edges, external, scaled, previous, outputs, carry, reset, inputs)
        result = self._sum((outputs[s] * scaled[n][s] for s in edges[n]), source)
        last = torch.stack([outputs[d][:, -1] if d in outputs else previous[:, d] for d in range(n)], 1)
        if inputs is not None:
            if not result.requires_grad:
                result.requires_grad_()
            result.retain_grad()
            self.observations.append((inputs, outputs, weights, result, previous, reset))
        return result, tuple(part for slot in carry for part in slot) + (last, generation.expand(len(x), -1))

    def _cyclic(self, group, members, edges, external, scaled, previous, outputs, carry, reset, inputs):
        past = {d: previous[:, d:d + 1] for d in group}
        reads = {d: [] for d in group}
        internal = {d: tuple(s for s in edges[d] if s in members) for d in group}
        slices = {d: {s: scaled[d][s].split(1, dim=1) for s in internal[d]} for d in group}
        external = {d: external[d].split(1, dim=1) for d in group}
        length = len(external[group[0]])
        cuts = (None,) * length if reset is None else reset.split(1, dim=1)
        delayed = {s for d in group for s in internal[d] if s >= d}
        for t, cut in enumerate(cuts):
            old = past if cut is None else {s: past[s].masked_fill(cut[..., None], 0) for s in delayed}
            current = {}
            for d in group:
                u = external[d][t]
                for s in internal[d]:
                    u = u + (old[s] if s >= d else current[s]) * slices[d][s][t]
                current[d] = self._column(d, u, carry, cut, inputs)
                reads[d].append(current[d])
            past = current
        outputs.update({d: torch.cat(reads[d], 1) for d in group})

    def export_topology(self):
        _, nodes, incoming, groups = self._structure()
        n = self.n_max
        return dict(capacity=n, in_slot=n, out_slot=n, alive=list(self.alive),
                    generation=list(self.generation), column_admission=list(self.admission),
                    kinds=[type(c).__name__ for c in self.columns], scheduled=list(nodes),
                    components=[dict(slots=list(g), cyclic=cyclic) for g, cyclic in groups],
                    edges=[dict(src=s, dst=d, delay=int(d <= s < n), admission=self.edge_admission[d][s])
                           for d, row in enumerate(self.edges) for s, on in enumerate(row) if on],
                    active_edges=sum(map(len, incoming)))

    def cost(self):
        _, nodes, incoming, groups = self._structure()
        dense = sum(column.macs() for column in self.columns)
        active = sum(self.columns[d].macs() for d in nodes)
        routes = sum(map(len, incoming))
        size = self.n_max + 1
        # Multiplications in routing scores and signed vector mixing. Elementwise
        # norms, transcendental functions and entmax sorting are separate costs.
        routing = self.width * 4 + size ** 2 * 4 + 2 * self.width * routes
        return dict(macs=active + routing, dense_column_macs=active,
                    routing_macs=routing, capacity_column_macs=dense,
                    active_blocks=len(nodes), capacity_blocks=self.n_max, scheduled_edges=routes,
                    feedback_scc_blocks=sum(len(g) for g, cyclic in groups if cyclic),
                    dense_parameter_fraction=sum(p.numel() for p in self.columns.parameters()) /
                    sum(p.numel() for p in self.parameters()))


class NeuroGraphPolicy(nn.Module):
    """LunarLander heads and encoding match the archived Axiom v3 policy."""
    def __init__(self, inputs, actions, core):
        super().__init__()
        self.family, self.gaussian = "NeuroGraph", False
        self.core = core
        self.enc = nn.Linear(inputs, core.width)
        self.actor = nn.Linear(core.width, actions)
        self.value = nn.Linear(core.width, 1)
        if self.actor.weight.device.type != "meta":
            for module, gain in ((self.actor, .01), (self.value, 1.)):
                nn.init.orthogonal_(module.weight, gain)
                nn.init.zeros_(module.bias)

    def initial(self, batch, device):
        return self.core.initial(batch, device)

    def forward(self, obs, reset, state, trace=False):
        if obs.size(1) == 1:
            x, state = self.core.step(self.enc(obs[:, 0]).tanh(), state, reset[:, 0] if reset is not None else None)
            x = x[:, None]
        else:
            x, state = self.core(self.enc(obs).tanh(), state, reset)
        return self.actor(x), self.value(x).squeeze(-1), state, None

    def step(self, obs, state=None, reset=None):
        x, state = self.core.step(self.enc(obs).tanh(), state, reset)
        return self.actor(x), self.value(x).squeeze(-1), state

    def macs(self):
        return self.core.cost()["macs"] + linear_macs(self.enc) + linear_macs(self.actor) + linear_macs(self.value)


def match_budget(target, heads, factory, baselines=()):
    """Search exact allocated counts on meta, including dormant slots and task heads."""
    counts = (target, *baselines)
    options = []
    with torch.device("meta"):
        for width in range(heads * math.ceil(16 / heads), 193, heads):
            # Match the full task model. Width and an 8-aligned FFN are the
            # only tunable dimensions. Count is affine in the FFN width.
            lower, upper = (sum(p.numel() for p in factory(width, inner).parameters()) for inner in (8, 16))
            slope = (upper - lower) // 8
            ideal = target - (lower - 8 * slope)
            center = round(ideal / (8 * slope)) * 8
            for inner in sorted({8 * math.ceil(width / 16), 8 * math.ceil(width / 8),
                                 center - 8, center, center + 8, 8 * (4 * width // 8)}):
                if not width / 2 <= inner <= 4 * width or inner % 8:
                    continue
                total = lower + (inner - 8) * slope
                if abs(total / target - 1) > .10 or any(max(b, total) / min(b, total) > 1.10 for b in counts):
                    continue
                options.append((inner < width, abs(total / target - 1) > .05, width % 8 != 0,
                                abs(total / target - 1), abs(inner / width - 2), width, inner, total))
    if not options:
        raise ValueError(f"No NeuroGraph configuration matches {counts}")
    return min(options)[-3:]
