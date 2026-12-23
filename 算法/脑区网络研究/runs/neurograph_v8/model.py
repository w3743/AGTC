"""规范微柱、基底链与硅基算力税。训练代码只在开发机运行。"""
from dataclasses import asdict
import json
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from runs.neurograph_v7.model import NeuroGraphV7, SiliconCost as EdgeTax
from runs.neurograph_v6.model import MotorCoreV55, ROOT, RUNS, SEEDS
from neurograph_v2.neurograph_model import NeuroGraphBackbone as FixedGraph, history
from neurograph_v1.neurograph_model import delta
from neurograph_v1.plasticity import MemoryCurve
from neurograph_v4.neurograph_model import DeltaColumn, normalized

HERE = RUNS / "neurograph_v8"
CACHE = ROOT / ".cache" / HERE.name
MOTOR_WIDTH, MOTOR_INNER = 44, 72
BRANCHES = ("gru", "delta")


class CanonicalColumn(DeltaColumn):
    parts = 3

    def __init__(self, width, heads, inner):
        super().__init__(width, heads, inner)
        self.gru_norm = nn.RMSNorm(width, eps=1e-6)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.mem_scale = nn.Parameter(torch.full((width,), .25))
        for name in BRANCHES:
            self.register_buffer(f"{name}_gate", torch.ones(()))
            setattr(self, f"{name}_active", True)
        self.signals = {name: [] for name in BRANCHES}

    def initial(self, batch, device):
        return (torch.zeros(batch, self.width, device=device), *super().initial(batch, device))

    def branch_macs(self, name):
        w = self.width
        if name == "gru":
            return 6 * w * w
        return 5 * w * w + 2 * self.heads * w + 3 * self.heads * self.dim ** 2 + 4 * w

    def branch_bytes(self, name):
        w = self.width
        if name == "gru":
            return 4 * (self.branch_macs(name) + 9 * w)
        return 4 * (5 * w * w + 2 * self.heads * (w + 1) + 12 * w
                    + 2 * self.heads * self.dim ** 2)

    def macs(self):
        active = (self.branch_macs(name) for name in BRANCHES if getattr(self, f"{name}_active"))
        return self.ff.up.weight.numel() + self.ff.down.weight.numel() + sum(active)

    def branch_parameters(self, name):
        w = self.width
        return 6 * w * w + 7 * w if name == "gru" else (
            5 * w * w + 2 * self.heads * (w + 1) + 6 * w)

    def silicon_cost(self):
        fixed_macs = self.ff.up.weight.numel() + self.ff.down.weight.numel()
        return fixed_macs + 4 * (fixed_macs + self.width) + sum(
            self.branch_macs(name) + self.branch_bytes(name)
            for name in BRANCHES if getattr(self, f"{name}_active"))

    def _gru(self, x, hidden, reset, spans):
        with torch.autocast(x.device.type, enabled=False):
            z = self.gru_norm(x.float())
            if z.size(1) == 1 and z.is_cuda:
                h = hidden if reset is None else hidden.masked_fill(reset, 0)
                h = torch._VF.gru_cell(z[:, 0], h, self.gru.weight_ih_l0, self.gru.weight_hh_l0,
                                       self.gru.bias_ih_l0, self.gru.bias_hh_l0)
                return h[:, None], h
            hidden = hidden.unsqueeze(0)
            if reset is None:
                out, hidden = self.gru(z, hidden)
                return out, hidden.squeeze(0)
            cuts = spans if spans is not None else range(z.size(1) + 1)
            reads = []
            for start, end in zip(cuts, cuts[1:]):
                hidden = hidden.masked_fill(reset[None, :, start, None], 0)
                out, hidden = self.gru(z[:, start:end], hidden)
                reads.append(out)
            return torch.cat(reads, 1), hidden.squeeze(0)

    def _delta(self, x, memory, tail, reset):
        if reset is None:
            reset = x.new_zeros(x.shape[:2], dtype=torch.bool)
        z = self.norm(x)
        if z.size(1) == 1:
            window = torch.cat((tail.masked_fill(reset[..., None], 0), z), 1)
            z = (window.transpose(1, 2) * self.conv).sum(-1)[:, None]
            tail = window[:, 1:]
        else:
            windows, tail = history(z, reset, tail)
            z = (windows * self.conv).sum(-1)
        q, k, v = self.qkv(z).float().reshape(*x.shape[:2], 3, self.heads, self.dim).unbind(2)
        q, k = (F.normalize(value, dim=-1, eps=1e-6) for value in (q, k))
        logits = self.gates(z).float().reshape(*x.shape[:2], self.heads, 2)
        read, memory = delta(q, k, v, logits, memory, reset, self.clip_inv_sq, self.fused)
        read = read * (1 + read.square().mean(-1, keepdim=True)).rsqrt()
        inc = self.out(read.flatten(-2) * F.silu(self.out_gate(z)))
        return self.mem_scale * inc, memory, tail

    def forward(self, x, state, reset, gru_spans=None, *, watch=False):
        hidden, memory, tail = state
        if self.gru_active:
            inc, hidden = self._gru(x, hidden, reset, gru_spans)
            x = x + self._contribution("gru", inc * self.gru_gate, watch)
        if self.delta_active:
            inc, memory, tail = self._delta(x, memory, tail, reset)
            x = x + self._contribution("delta", inc * self.delta_gate, watch)
        return x + self.ff(self.ff_norm(x)), (hidden, memory, tail)

    def _contribution(self, name, value, watch):
        if watch:
            value.retain_grad()
            self.signals[name].append(value)
        return value


class NeuroGraphV8(NeuroGraphV7):
    def __init__(self, width, inner, *, motor=False):
        nn.Module.__init__(self)
        if width <= 0 or width % 4 or width > 96 or inner < width or inner > 224 or inner % 8:
            raise ValueError("柱宽须为 4 的倍数，前馈宽度须为 8 的倍数")
        n = 2 if motor else 4
        self.width, self.heads, self.inner = width, 4, inner
        self.n_max = self.n_init = n
        self.allow_feedback, self.homogeneous = not motor, True
        self.cross_stream = self.macro_residual = False
        self.final_out_norm = not motor
        self.columns = nn.ModuleList(CanonicalColumn(width, self.heads, inner) for _ in range(n))
        self.query = nn.Linear(width, 4, bias=False)
        self.keys = nn.Parameter(torch.empty(n + 1, n + 1, 4))
        nn.init.normal_(self.keys, std=.20)
        self.gain = nn.Parameter(torch.zeros(n + 1, n + 1, width))
        self.apical_scale = nn.Parameter(torch.full((n,), .05), requires_grad=not motor)
        self.out_norm = nn.RMSNorm(width, eps=1e-6) if self.final_out_norm else nn.Identity()
        self.alive, self.generation, self.admission = [True] * n, [0] * n, [1.] * n
        self.edges = [[False] * (n + 1) for _ in range(n + 1)]
        self.edge_admission = [[0.] * (n + 1) for _ in range(n + 1)]
        self.offsets = tuple(i * CanonicalColumn.parts for i in range(n + 1))
        self._plan, self._sparse, self.topology_version = {}, None, 0
        self.capture_safe = motor
        self.watch, self.observations, self.lifecycle = False, [], None
        for src, dst in zip((n, *range(n)), (*range(n), n)):
            self.set_edge(src, dst, 1., 1.)
        if not motor:
            self.set_edge(3, 1, 1., 1.)

    def valid_edge(self, src, dst):
        n = self.n_max
        return (0 <= src <= n and 0 <= dst <= n and src != dst
                and (self.allow_feedback or src == n or src < dst))

    def get_extra_state(self):
        return dict(super().get_extra_state(), branches=[
            [getattr(c, f"{name}_active") for name in BRANCHES] for c in self.columns])

    def set_extra_state(self, state):
        # Use the shared topology restoration without v7's single-backedge restriction.
        if any(on and not self.valid_edge(s, d) for d, row in enumerate(state["edges"])
               for s, on in enumerate(row)):
            raise ValueError("检查点含非法规范柱连边")
        FixedGraph.set_extra_state(self, state)
        for col, flags in zip(self.columns, state["branches"], strict=True):
            for name, enabled in zip(BRANCHES, flags, strict=True):
                setattr(col, f"{name}_active", bool(enabled))

    def _mix(self, d, basal, apical, empty, scale, observations):
        u = self._sum(basal, empty)
        return u + scale[d] * self._sum(apical, empty) if apical else u

    def _apical_pullback(self, raw, grad, scale):
        return scale * grad

    def _gru_spans(self, x, reset, groups):
        if reset is None or self.capture_safe or not any(not cyclic for _, cyclic in groups):
            return None
        boundaries = reset.any(0).tolist()
        return (0, *(t for t in range(1, len(boundaries)) if boundaries[t]), len(boundaries))

    def _column(self, node, u, carry, reset, inputs, spans=None):
        if inputs is not None:
            if not u.requires_grad:
                u.requires_grad_()
            u.retain_grad()
            inputs[node].append(u)
        out, carry[node] = self.columns[node](u, carry[node], reset, spans, watch=inputs is not None)
        return out

    def _execute(self, x, state, reset):
        n = self.n_max
        plan = self.plan(x.device)
        admission, _, generation, nodes, edges, groups, basal, apical, _ = plan
        carry, previous = self._old(x, state, plan)
        watching = self.training and self.watch and torch.is_grad_enabled()
        inputs = [[] for _ in range(n)] if watching else None
        raw = [[] for _ in range(n)] if watching else None
        source = x.float()
        weights = self._routes(normalized(source), plan)
        if self._sparse is not None and x.device.type == "cpu":
            support = weights.detach().ne(0).any(dim=(0, 1)).tolist()
            edges, basal, apical = (tuple(tuple(s for s in row if support[d][s]) for d, row in enumerate(rows))
                                     for rows in (edges, basal, apical))
        scaled = [{s: (weights[:, :, d, s] * admission[d, s])[..., None] * self.gain[d, s]
                   for s in row} for d, row in enumerate(edges)]
        outputs = {n: source}
        scale = {d: self.apical_scale[d].tanh() for d in nodes if apical[d]}
        if x.size(1) == 1:
            feedback = {}
            for d in nodes:
                for s in apical[d]:
                    if s not in feedback:
                        old = previous[:, s:s + 1]
                        feedback[s] = normalized(old if reset is None else old.masked_fill(reset[..., None], 0))
                u = self._mix(d, [outputs[s] * scaled[d][s] for s in basal[d]],
                              [feedback[s] * scaled[d][s] for s in apical[d]], source, scale, raw)
                outputs[d] = self._column(d, u, carry, reset, inputs)
        else:
            spans = self._gru_spans(x, reset, groups)
            delayed = {}
            for group, cyclic in groups:
                members = set(group)
                external = {}
                for d in group:
                    terms = {s: outputs[s] * scaled[d][s] for s in basal[d] if s not in members}
                    for s in apical[d]:
                        if s not in members:
                            if s not in delayed:
                                delayed[s] = normalized(self._delay(outputs[s], previous[:, s], reset))
                            terms[s] = delayed[s] * scaled[d][s]
                    external[d] = terms
                if cyclic:
                    self._cyclic(group, members, basal, apical, external, scaled, previous, outputs,
                                 carry, reset, inputs, scale, raw)
                else:
                    d = group[0]
                    u = self._mix(d, [external[d][s] for s in basal[d]], [external[d][s] for s in apical[d]],
                                  source, scale, raw)
                    outputs[d] = self._column(d, u, carry, reset, inputs, spans)
        result = self._sum((outputs[s] * scaled[n][s] for s in edges[n]), source)
        last = torch.stack([outputs[d][:, -1] if d in outputs else previous[:, d] for d in range(n)], 1)
        if watching:
            if not result.requires_grad:
                result.requires_grad_()
            result.retain_grad()
            self.observations.append((inputs, outputs, weights, result, previous, reset, raw))
        return self.out_norm(result), tuple(part for slot in carry for part in slot) + (
            last, generation.expand(len(x), -1))

    def export_topology(self):
        topology = super().export_topology()
        live = topology["scheduled"]
        topology["active_branches"] = {name: sum(getattr(self.columns[d], f"{name}_active") for d in live)
                                       for name in BRANCHES}
        topology["branch_active"] = [[getattr(c, f"{name}_active") for name in BRANCHES]
                                     for c in self.columns]
        return topology

    def cost(self):
        cost = super().cost()
        topology = self.export_topology()
        cost["active_branches"] = topology["active_branches"]
        cost["active_parameters"] -= sum(
            self.columns[d].branch_parameters(name) for d in topology["scheduled"] for name in BRANCHES
            if not getattr(self.columns[d], f"{name}_active"))
        return cost

    def export_static_dict(self):
        manifest = super().export_static_dict()
        manifest.update(canonical_column=True, final_out_norm=self.final_out_norm)
        flags = np.asarray(manifest["topology"]["branch_active"], dtype="u1")
        manifest["arrays"]["branch_active"] = dict(dtype=flags.dtype.str, shape=list(flags.shape),
                                                 values=flags.flatten())
        manifest["arrays"]["column_kind"]["values"].fill(3)
        for d, c in enumerate(self.columns):
            for name in BRANCHES:
                array = np.asarray(getattr(c, f"{name}_gate").detach().cpu(), dtype="<f4").reshape(1)
                manifest["arrays"][f"columns.{d}.{name}_gate"] = dict(dtype="<f4", shape=[1], values=array)
        return manifest


class SiliconCostV8(EdgeTax):
    def __init__(self, graph, *args, **kwargs):
        self.branches = {}
        self.branch_sample = {}
        super().__init__(graph, *args, **kwargs)
        if not self.branches:
            self.branches = {(d, name): (self.new_curve(), 0) for d in self.columns for name in BRANCHES
                             if getattr(graph.columns[d], f"{name}_active")}

    def record(self):
        return dict(super().record(), branches=[
            [d, name, asdict(curve), elapsed] for (d, name), (curve, elapsed) in self.branches.items()])

    def restore(self, state):
        super().restore(state)
        self.branches = {(d, name): (MemoryCurve(**curve), elapsed) for d, name, curve, elapsed in state["branches"]}

    @torch.no_grad()
    def observe_backward(self):
        graph = self.graph
        if not graph.observations:
            return
        output = [sample[3] for sample in graph.observations]
        unit = sum(x.grad.float().norm(dim=-1).sum() for x in output if x.grad is not None)
        unit = torch.as_tensor(unit, device=graph.gain.device).clamp_min(1e-20)
        samples = {}
        for d, col in enumerate(graph.columns):
            for name, values in col.signals.items():
                if values:
                    samples[d, name] = sum((value.detach().float() * value.grad.float()).norm(dim=-1).sum()
                                           for value in values if value.grad is not None) / unit
                    values.clear()
        self.branch_sample = dict(zip(samples, torch.stack(list(samples.values())).tolist(), strict=True)) if samples else {}
        super().observe_backward()

    def _divide_under_pressure(self, pressure):
        # 容量固定。控制器只重连、退役和关闭支路。
        return

    def _sprout_candidates(self, salience):
        graph, n = self.graph, self.graph.n_max
        live = [d for d, curve in self.columns.items() if curve.phase != "fade"]
        unit = self.edge_cost(n, 0)
        for _ in range(self.config.sprout_count):
            edges = set(self.edges)
            depth, cycles = graph.graph_geometry(edges, self.columns)
            candidates = []
            for d in (*live, n):
                for s in (*live, n):
                    raw = salience[d][s]
                    if raw <= 0 or (s, d) in edges or not graph.valid_edge(s, d) or not self.permits(s, d):
                        continue
                    new_depth, new_cycles = graph.graph_geometry(edges | {(s, d)}, self.columns)
                    ratio = self.edge_cost(s, d) / unit
                    tax = 1 + .75 * (new_depth - depth) + 3 * len(new_cycles - cycles) + .25 * ratio
                    candidates.append((-raw / (tax * ratio), s, d, raw, tax))
            if not candidates:
                break
            score, s, d, raw, tax = min(candidates)
            self.sprout(s, d, -score)
            self.events[-1].update(raw_salience=raw, silicon_tax=tax)

    def _mature_and_prune(self, edges, columns, ticks, decisions):
        graph = self.graph
        # 复用路径保护、边和整柱维护。整柱效用按当前实际支路代价修正。
        full_cost = [c.macs() + 4 * sum(p.numel() for p in c.parameters()) for c in graph.columns]
        adjusted = [u * cost / c.silicon_cost() for u, cost, c in zip(columns, full_cost, graph.columns)]
        super()._mature_and_prune(edges, adjusted, ticks, decisions)
        for (d, name), (curve, elapsed) in tuple(self.branches.items()):
            if d not in self.columns:
                del self.branches[d, name]
                continue
            col = graph.columns[d]
            cost = col.branch_macs(name) + col.branch_bytes(name)
            utility = self.branch_sample.get((d, name), 0.) * col.silicon_cost() / cost
            curve.observe(utility, ticks, self.config)
            if decisions and curve.phase == "steady" and curve.expired(self.config):
                curve.phase = "fade"
                self.event("branch_fade", slot=d, branch=name, utility=curve.utility_ema, silicon_cost=cost)
            if curve.phase == "fade":
                elapsed += 1
                t = 1. - elapsed / self.config.fade_intervals
                gate = t * t * (3. - 2. * t)
                getattr(col, f"{name}_gate").fill_(gate)
                if elapsed == self.config.fade_intervals:
                    setattr(col, f"{name}_active", False)
                    graph.invalidate()
                    del self.branches[d, name]
                    self.event("branch_death", slot=d, branch=name, gate=gate)
                else:
                    self.branches[d, name] = curve, elapsed
                    self.event("branch_gate", slot=d, branch=name, gate=gate)


class MotorCoreV8(MotorCoreV55):
    def __init__(self):
        nn.Module.__init__(self)
        self.family, self.gaussian = "NeuroGraph", False
        self.core = NeuroGraphV8(MOTOR_WIDTH, MOTOR_INNER, motor=True)
        self.enc = nn.Linear(8, MOTOR_WIDTH)
        self.actor = nn.Linear(MOTOR_WIDTH, 4)
        self.value = nn.Linear(MOTOR_WIDTH, 1)
        if self.actor.weight.device.type != "meta":
            nn.init.orthogonal_(self.actor.weight, gain=.01)
            nn.init.zeros_(self.actor.bias)
            nn.init.orthogonal_(self.value.weight, gain=1.)
            nn.init.zeros_(self.value.bias)

    def features(self, obs, reset, state):
        if obs.size(1) == 1:
            encoded = self.enc(obs[:, 0]).tanh()
            out, state = self.core.step(encoded, state, None if reset is None else reset[:, 0])
            return out[:, None], state
        return self.core(self.enc(obs).tanh(), state, reset)


def export_native(target, graph, motor=None):
    manifest = graph.export_static_dict()
    if motor is not None:
        manifest["motor_encoder_skip"] = False
        for name, tensor in motor.named_parameters():
            if not name.startswith("core."):
                a = tensor.detach().cpu().numpy().astype("<f4")
                manifest["arrays"][f"motor.{name}"] = dict(dtype=a.dtype.str, shape=list(a.shape), values=a.ravel())
    payload = bytearray()
    for entry in manifest["arrays"].values():
        payload.extend(bytes(-len(payload) % 64))
        data = entry.pop("values").tobytes()
        entry.update(offset=len(payload), nbytes=len(data))
        payload.extend(data)
    header = json.dumps(manifest, separators=(",", ":"), allow_nan=False).encode()
    prefix = struct.pack("<8sI", b"NGV4FP32", len(header)) + header
    target.write_bytes(prefix + bytes(-len(prefix) % 64) + payload)
