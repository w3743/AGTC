"""基底残差高速路、四柱双流和固定双柱运动策略。"""
import torch
from torch import nn

from runs.neurograph_v6.model import (
    MotorCoreV55, NeuroGraphBackbone, RUNS, ROOT, SEEDS, SiliconBackbone,
    SiliconCost as SiliconCostV6,
)
from neurograph_v4.neurograph_model import normalized

HERE = RUNS / "neurograph_v7"
CACHE = ROOT / ".cache" / HERE.name


class NeuroGraphV7(SiliconBackbone):
    basal_prenorm_highway = True

    def __init__(self, width, inner, *, motor=False):
        slots = 2 if motor else 4
        NeuroGraphBackbone.__init__(self, width, 4, inner, slots, slots,
                                    feedback=not motor, cross_stream=not motor)
        with torch.no_grad():
            for column in self.columns:
                column.conv.copy_(column.conv.new_tensor((0., 0., 0., 1.)).expand_as(column.conv))
            if motor:
                delta, gru = self.columns
                self.columns[0], self.columns[1] = gru, delta
                self._remove_initial_edge(slots, 1)
                self._remove_initial_edge(0, slots)
                self.set_edge(0, 1, 1., 1.)
                self.apical_scale.requires_grad_(False)
            else:
                self._remove_initial_edge(0, slots)
                self._remove_initial_edge(1, slots)
                self.set_edge(3, 1, 1., 1.)

    def _remove_initial_edge(self, src, dst):
        self.edges[dst][src] = False
        self.edge_admission[dst][src] = 0.
        self.gain[dst, src].zero_()

    def valid_edge(self, src, dst):
        return super().valid_edge(src, dst) and (
            src == self.n_max or src < dst or (src, dst) == (3, 1)
        )

    def set_extra_state(self, state):
        if any(on and not self.valid_edge(src, dst) for dst, row in enumerate(state["edges"])
               for src, on in enumerate(row)):
            raise ValueError("检查点包含超出 v7 路由范围的边")
        super().set_extra_state(state)

    def _column(self, node, u, carry, reset, inputs, spans=None):
        if inputs is not None:
            if not u.requires_grad:
                u.requires_grad_()
            u.retain_grad()
            inputs[node].append(u)
        out, carry[node] = self.columns[node](u, carry[node], reset, spans)
        return out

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
            current_mod, delayed_mod = {}, {}
            for d in nodes:
                for s in apical[d]:
                    if s >= d and s not in delayed_mod:
                        old = previous[:, s:s + 1]
                        delayed_mod[s] = normalized(old if reset is None else old.masked_fill(reset[..., None], 0))
                    elif s < d and s not in current_mod:
                        current_mod[s] = normalized(outputs[s])
                u = self._mix(d, [outputs[s] * scaled[d][s] for s in basal[d]],
                              [(delayed_mod if s >= d else current_mod)[s] * scaled[d][s] for s in apical[d]],
                              source, scale, raw)
                outputs[d] = self._column(d, u, carry, reset, inputs)
        else:
            spans = self._gru_spans(x, reset, groups)
            current_mod, delayed_mod = {}, {}
            for group, cyclic in groups:
                members = set(group)
                external = {}
                for d in group:
                    terms = {s: outputs[s] * scaled[d][s] for s in basal[d] if s not in members}
                    for s in apical[d]:
                        if s in members:
                            continue
                        if s >= d:
                            if s not in delayed_mod:
                                delayed_mod[s] = normalized(self._delay(outputs[s], previous[:, s], reset))
                            value = delayed_mod[s]
                        else:
                            if s not in current_mod:
                                current_mod[s] = normalized(outputs[s])
                            value = current_mod[s]
                        terms[s] = value * scaled[d][s]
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
        return result, tuple(part for slot in carry for part in slot) + (last, generation.expand(len(x), -1))

    def _cyclic(self, group, members, basal, apical, external, scaled, previous, outputs,
                carry, reset, inputs, scale, raw):
        delayed = {s for d in group for s in apical[d] if s >= d and s in members}
        modulated = {s for d in group for s in apical[d] if s in members}
        past = {s: normalized(previous[:, s:s + 1]) for s in delayed}
        reads = {d: [] for d in group}
        internal = {d: {s: value.split(1, dim=1) for s, value in scaled[d].items() if s in members}
                    for d in group}
        external = {d: {s: value.split(1, dim=1) for s, value in external[d].items()} for d in group}
        length = outputs[self.n_max].size(1)
        cuts = (None,) * length if reset is None else reset.split(1, dim=1)
        for t, cut in enumerate(cuts):
            old = past if cut is None else {s: y.masked_fill(cut[..., None], 0) for s, y in past.items()}
            current, current_mod = {}, {}
            for d in group:
                basal_terms = [current[s] * internal[d][s][t] if s in members else external[d][s][t]
                               for s in basal[d]]
                apical_terms = [(old[s] if s >= d else current_mod[s]) * internal[d][s][t]
                                if s in members else external[d][s][t] for s in apical[d]]
                u = self._mix(d, basal_terms, apical_terms, outputs[self.n_max][:, t:t + 1], scale, raw)
                current[d] = self._column(d, u, carry, cut, inputs)
                if d in modulated:
                    current_mod[d] = normalized(current[d])
                reads[d].append(current[d])
            past = {s: current_mod[s] for s in delayed}
        outputs.update({d: torch.cat(reads[d], 1) for d in group})

    def export_static_dict(self):
        return dict(super().export_static_dict(), basal_prenorm_highway=self.basal_prenorm_highway)


class SiliconCost(SiliconCostV6):
    @torch.no_grad()
    def observe_backward(self):
        graph = self.graph
        if not graph.observations:
            return
        n = graph.n_max
        cross = {s: [d for d in range(s + 1, n) if graph.is_modulatory(s, d)] for s in range(n)}
        count = ticks = 0
        pressure = graph.gain.new_zeros(n + 1)
        salience = graph.gain.new_zeros(n + 1, n + 1)
        utility = torch.zeros_like(salience)
        scale = graph.apical_scale.tanh()
        for inputs, outputs, weights, readout, previous, reset, raw in graph.observations:
            count += weights.shape[0] * weights.shape[1]
            ticks += readout.size(1)

            def gradient(tensor):
                return torch.zeros_like(tensor) if tensor.grad is None else tensor.grad

            grads = [torch.cat([gradient(p) for p in parts], dim=1) if parts else torch.zeros_like(outputs[n])
                     for parts in inputs]
            gradients = torch.stack([*grads, gradient(readout)], dim=2).float()
            pressure += gradients.norm(dim=-1).sum(dim=(0, 1))
            apical = torch.stack([
                graph._apical_pullback(torch.cat(raw[d], dim=1) if raw[d] and raw[d][0] is not None else None,
                                       gradients[:, :, d], scale[d]) for d in range(n)
            ], dim=2)
            admission = graph.plan(weights.device)[0]
            for s, y in outputs.items():
                signal = y.detach()
                now = gradients * signal.unsqueeze(2)
                if s < n:
                    mod = normalized(signal)
                    delayed = graph._delay(mod, normalized(previous[:, s].detach()), reset)
                    now[:, :, :s + 1] = apical[:, :, :s + 1] * delayed.unsqueeze(2)
                    if cross[s]:
                        now[:, :, cross[s]] = apical[:, :, cross[s]] * mod.unsqueeze(2)
                salience[:, s] += now.norm(dim=-1).sum(dim=(0, 1))
                now *= graph.gain[:, s] * (weights[..., s].detach() * admission[:, s])[..., None]
                utility[:, s] += now.norm(dim=-1).sum(dim=(0, 1))
        unit = pressure[-1].clamp_min(1e-20)
        self.pending = ((salience.div(count).tolist(), pressure[:n].div(count).tolist(),
                         (utility / unit).tolist(), (utility[:, :n].sum(0) / unit).tolist()), ticks)
        graph.observations.clear()


class MotorCoreV7(MotorCoreV55):
    def __init__(self):
        nn.Module.__init__(self)
        self.family, self.gaussian = "NeuroGraph", False
        self.core = NeuroGraphV7(48, 120, motor=True)
        self.core.capture_safe = True
        self.enc = nn.Linear(8, 48)
        self.actor = nn.Linear(48, 4)
        self.value = nn.Linear(48, 1)
        if self.actor.weight.device.type != "meta":
            nn.init.orthogonal_(self.actor.weight, gain=.01)
            nn.init.zeros_(self.actor.bias)
            nn.init.orthogonal_(self.value.weight, gain=1.)
            nn.init.zeros_(self.value.bias)
