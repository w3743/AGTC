"""Offline, fixed-capacity graph with dense recurrent columns and discrete feedback."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
sys.path.insert(0, str(RUNS))
from neurograph_v1.neurograph_model import (
    DeltaColumn, NeuroGraphPolicy, UnifiedColumn, components, delta, entmax15,
    history, linear_macs, match_budget, normalized, SwiGLU,
)


class GRUColumn(nn.Module):
    parts = 2

    def __init__(self, width, heads, inner):
        super().__init__()
        self.width = width
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.conv = nn.Parameter(torch.zeros(width, 4))
        with torch.no_grad():
            self.conv[:, -1] = 1
        self.gru = nn.GRU(width, width, batch_first=True)
        self.ff_norm = nn.RMSNorm(width, eps=1e-6)
        self.ff = SwiGLU(width, inner)

    def initial(self, batch, device):
        return (torch.zeros(batch, self.width, device=device),
                torch.zeros(batch, 3, self.width, device=device))

    def forward(self, x, state, reset, gru_spans=None):
        with torch.autocast(x.device.type, enabled=False):
            z = self.norm(x.float())
            hidden = state[0].unsqueeze(0)
            tail = state[1]
            if z.size(1) == 1:
                if reset is not None:
                    tail = tail.masked_fill(reset[..., None], 0)
                window = torch.cat((tail, z), dim=1)
                z = (window.transpose(1, 2) * self.conv).sum(-1)[:, None]
                tail = window[:, 1:]
            else:
                cuts = reset if reset is not None else z.new_zeros(z.shape[:2], dtype=torch.bool)
                windows, tail = history(z, cuts, tail)
                z = (windows * self.conv).sum(-1)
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
        return x + self.ff(self.ff_norm(x)), (hidden.squeeze(0), tail)

    def macs(self):
        return linear_macs(self) + 6 * self.width ** 2 + 4 * self.width


class NeuroGraphBackbone(nn.Module):
    """Slot and edge indices stay fixed. The last source is IN and last target OUT."""
    def __init__(self, width, heads, inner, n_max=6, n_init=4, feedback=True, homogeneous=False):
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
        self.apical_scale = nn.Parameter(torch.full((n_max,), .5))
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
                if dst % 2 == 0:
                    self.set_edge(n_max, dst, 1., 1.)
                self.set_edge(dst, n_max, 1., 1.)
                for src in range(dst):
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
            n = self.n_max
            basal = tuple(tuple(s for s in row if s < d or s == n) for d, row in enumerate(incoming))
            apical = tuple(tuple(s for s in row if d <= s < n) for d, row in enumerate(incoming))
            with torch.inference_mode(False), torch.no_grad():
                values = torch.tensor(admission, device=device)
                logs = values.clamp_min(1e-30).log()
                generation = torch.tensor(self.generation, dtype=torch.int64, device=device)
                # Routing competitors remain on the simplex even if an exact
                # zero gain allows sparse inference to skip their products.
                basal_mask = torch.tensor([[s < d or s == n for s in range(n + 1)]
                                           for d in range(n + 1)], device=device)
                basal_enabled = (values > 0) & basal_mask
                apical_rows = [d for d, row in enumerate(admission)
                               if any(row[s] > 0 for s in range(d, n))]
                basal_ids = basal_mask.flatten().nonzero().flatten()
                apical_plan = None
                if apical_rows:
                    rows = torch.tensor(apical_rows, device=device)
                    enabled = ((values > 0) & ~basal_mask).index_select(0, rows)
                    pairs = enabled.nonzero()
                    apical_ids = rows[pairs[:, 0]] * (n + 1) + pairs[:, 1]
                    packed_ids = pairs[:, 0] * (n + 1) + pairs[:, 1]
                    apical_plan = rows, enabled, apical_ids, packed_ids
                routing = basal_enabled, basal_ids, apical_plan
                self._plan[device] = values, logs, generation, nodes, incoming, groups, basal, apical, routing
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

    @staticmethod
    def _simplex(logits, enabled):
        top = logits.masked_fill(~enabled, -torch.inf).amax(-1, keepdim=True)
        top = torch.where(torch.isfinite(top), top, 0.)
        centered = (logits - top).clamp_min(-4).masked_fill(~enabled, -4.)
        return entmax15(centered).masked_fill(~enabled, 0.)

    def _routes(self, source, plan):
        _, logs, *_, routing = plan
        basal_enabled, basal_ids, apical_plan = routing
        size = self.n_max + 1
        q = self.query(source)
        keys = self.keys.flatten(0, 1)
        basal_scores = F.linear(q, keys.index_select(0, basal_ids)).float()
        basal_logits = basal_scores.new_zeros(*source.shape[:2], size * size)
        basal_logits = basal_logits.index_copy(-1, basal_ids, basal_scores).unflatten(-1, (size, size))
        weights = self._simplex(basal_logits + logs, basal_enabled)
        if apical_plan is None:
            return weights
        rows, enabled, ids, packed = apical_plan
        scores = F.linear(q, keys.index_select(0, ids)).float()
        logits = scores.new_zeros(*source.shape[:2], len(rows) * size)
        logits = logits.index_copy(-1, packed, scores).unflatten(-1, (len(rows), size))
        apical = self._simplex(logits + logs.index_select(0, rows), enabled)
        return weights.index_add(-2, rows, apical)

    def _apical_pullback(self, raw, grad, scale):
        # J^T g for f(r) = tanh(scale) r / sqrt(1 + mean(r^2)).
        if raw is None:
            return grad * scale
        inv = (1 + raw.square().mean(-1, keepdim=True)).rsqrt()
        return scale * inv * (grad - raw * (grad * raw).mean(-1, keepdim=True) * inv.square())

    def _mix(self, d, basal, apical, empty, scale, observations):
        u = self._sum(basal, empty)
        raw = self._sum(apical, empty) if apical else None
        if observations is not None:
            observations[d].append(None if raw is None else raw.detach())
        if raw is not None:
            u = u + scale[d] * (raw * (1 + raw.square().mean(-1, keepdim=True)).rsqrt())
        return u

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
        plan = self.plan(x.device)
        admission, _, generation, nodes, edges, groups, basal, apical, _ = plan
        carry, previous = self._old(x, state, plan)
        watching = self.training and self.watch and torch.is_grad_enabled()
        inputs = [[] for _ in range(n)] if watching else None
        raw = [[] for _ in range(n)] if watching else None
        source = normalized(x)
        weights = self._routes(source, plan)
        if self._sparse is not None and x.device.type == "cpu":
            support = weights.detach().ne(0).any(dim=(0, 1)).tolist()
            edges, basal, apical = (tuple(tuple(s for s in row if support[d][s]) for d, row in enumerate(rows))
                                     for rows in (edges, basal, apical))
        scaled = [{s: (weights[:, :, d, s] * admission[d, s])[..., None] * self.gain[d, s]
                   for s in row} for d, row in enumerate(edges)]
        outputs = {n: source}
        scale = {d: self.apical_scale[d].tanh() for d in nodes if apical[d]}
        if x.size(1) == 1:
            old = previous if reset is None or not scale else previous.masked_fill(reset[..., None], 0)
            for d in nodes:
                u = self._mix(d, [outputs[s] * scaled[d][s] for s in basal[d]],
                              [old[:, s:s + 1] * scaled[d][s] for s in apical[d]], source, scale, raw)
                outputs[d] = self._column(d, u, carry, reset, inputs)
        else:
            spans = self._gru_spans(x, reset, groups)
            delayed = {}
            for group, cyclic in groups:
                members = set(group)
                external = {}
                for d in group:
                    terms = {}
                    for s in edges[d]:
                        if s in members:
                            continue
                        value = outputs[s]
                        if d <= s < n:
                            if s not in delayed:
                                delayed[s] = self._delay(value, previous[:, s], reset)
                            value = delayed[s]
                        terms[s] = value * scaled[d][s]
                    external[d] = terms
                if not cyclic:
                    d = group[0]
                    u = self._mix(d, [external[d][s] for s in basal[d]], [external[d][s] for s in apical[d]],
                                  source, scale, raw)
                    outputs[d] = self._column(d, u, carry, reset, inputs, spans)
                    continue
                self._cyclic(group, members, basal, apical, external, scaled, previous, outputs,
                             carry, reset, inputs, scale, raw)
        result = self._sum((outputs[s] * scaled[n][s] for s in edges[n]), source)
        last = torch.stack([outputs[d][:, -1] if d in outputs else previous[:, d] for d in range(n)], 1)
        if watching:
            if not result.requires_grad:
                result.requires_grad_()
            result.retain_grad()
            self.observations.append((inputs, outputs, weights, result, previous, reset, raw))
        return result, tuple(part for slot in carry for part in slot) + (last, generation.expand(len(x), -1))

    def _cyclic(self, group, members, basal, apical, external, scaled, previous, outputs,
                carry, reset, inputs, scale, raw):
        past = {d: previous[:, d:d + 1] for d in group}
        reads = {d: [] for d in group}
        internal = {d: {s: value.split(1, dim=1) for s, value in scaled[d].items() if s in members}
                    for d in group}
        external = {d: {s: value.split(1, dim=1) for s, value in external[d].items()} for d in group}
        length = outputs[self.n_max].size(1)
        cuts = (None,) * length if reset is None else reset.split(1, dim=1)
        delayed = {s for d in group for s in apical[d] if s in members}
        for t, cut in enumerate(cuts):
            old = past if cut is None else {s: past[s].masked_fill(cut[..., None], 0) for s in delayed}
            current = {}
            for d in group:
                basal_terms = [current[s] * internal[d][s][t] if s in members else external[d][s][t]
                               for s in basal[d]]
                apical_terms = [old[s] * internal[d][s][t] if s in members else external[d][s][t]
                                for s in apical[d]]
                u = self._mix(d, basal_terms, apical_terms, past[d], scale, raw)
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
        n = self.n_max
        admitted = self.effective()
        basal_scores = n * (n + 3) // 2 + 1  # IN -> OUT is a masked basal score.
        apical_scores = sum(a > 0 for d, row in enumerate(admitted[:n]) for a in row[d:n])
        apical_columns = sum(any(s >= d for s in incoming[d] if s < n) for d in nodes)
        key_count = sum(a > 0 for row in admitted for a in row)
        # Includes score projections and signed vector mixing. Elementwise
        # norms, nonlinearities, entmax sorting and memory traffic are separate.
        routing = self.width * 4 + (basal_scores + apical_scores) * 4 + 2 * self.width * routes
        column_parameters = sum(p.numel() for d in nodes for p in self.columns[d].parameters())
        active_parameters = column_parameters + self.query.weight.numel() + 4 * key_count
        active_parameters += self.width * routes + apical_columns
        return dict(macs=active + routing, dense_column_macs=active,
                    active_parameters=active_parameters,
                    allocated_parameters=sum(p.numel() for p in self.parameters()),
                    apical_columns=apical_columns,
                    routing_macs=routing, capacity_column_macs=dense,
                    active_blocks=len(nodes), capacity_blocks=self.n_max, scheduled_edges=routes,
                    feedback_scc_blocks=sum(len(g) for g, cyclic in groups if cyclic),
                    dense_parameter_fraction=sum(p.numel() for p in self.columns.parameters()) /
                    sum(p.numel() for p in self.parameters()))


