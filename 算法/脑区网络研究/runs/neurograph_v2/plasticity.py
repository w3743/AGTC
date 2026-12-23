"""Training-time topology edits based on gradients and spaced utility."""
from dataclasses import dataclass

import torch

import neurograph_model  # Installs the shared runs package path.
from neurograph_v1.plasticity import (
    MemoryCurve, PlasticityConfig as V1PlasticityConfig, SelfOrganizationController as V1Controller,
)


@dataclass(frozen=True)
class PlasticityConfig(V1PlasticityConfig):
    grace_intervals: int = 6


@torch.no_grad()
def measure(graph, observations):
    """Return mean exact three-factor salience and measured utility per fixed slot."""
    n = graph.n_max
    count = 0
    pressure = graph.gain.new_zeros(n + 1)
    salience = graph.gain.new_zeros(n + 1, n + 1)
    utility = torch.zeros_like(salience)
    scale = graph.apical_scale.tanh()
    for inputs, outputs, weights, readout, previous, reset, raw in observations:
        size = weights.shape[0] * weights.shape[1]
        count += size
        gradients = []
        for d, parts in enumerate(inputs):
            if not parts:
                gradients.append(torch.zeros_like(outputs[n]))
                continue
            gradients.append(torch.cat([torch.zeros_like(p) if p.grad is None else p.grad for p in parts], dim=1))
        gradients.append(torch.zeros_like(readout) if readout.grad is None else readout.grad)
        gradients = torch.stack(gradients, dim=2).float()
        pressure += gradients.norm(dim=-1).sum(dim=(0, 1))
        apical_gradients = torch.stack([
            graph._apical_pullback(torch.cat(raw[d], dim=1) if raw[d] and raw[d][0] is not None else None,
                                   gradients[:, :, d], scale[d])
            for d in range(n)
        ], dim=2)
        admission = graph.plan(weights.device)[0]
        for s, y in outputs.items():
            now = gradients * y.detach().unsqueeze(2)
            if s < n:
                delayed = graph._delay(y.detach(), previous[:, s].detach(), reset)
                old = apical_gradients[:, :, :s + 1] * delayed.unsqueeze(2)
                now = torch.cat((old, now[:, :, s + 1:]), dim=2)
            salience[:, s] += now.norm(dim=-1).sum(dim=(0, 1))
            weighted = now * graph.gain[:, s]
            weighted *= (weights[..., s].detach() * admission[:, s])[..., None]
            utility[:, s] += weighted.norm(dim=-1).sum(dim=(0, 1))
    if count == 0:
        raise RuntimeError("The plasticity observation has no examples")
    unit = pressure[-1].clamp_min(1e-20)
    column_utility = utility[:, :n].sum(0)
    return (salience.div(count).tolist(), pressure[:n].div(count).tolist(),
            (utility / unit).tolist(), (column_utility / unit).tolist())


class SelfOrganizationController(V1Controller):
    def __init__(self, graph, config=None, seed=0, total_steps=None):
        if total_steps is not None and total_steps <= 0:
            raise ValueError("total_steps must be positive")
        self.total_steps = total_steps
        self.growth_stop = None if total_steps is None else (65 * total_steps + 99) // 100
        self.freeze_step = None if total_steps is None else (82 * total_steps + 99) // 100
        super().__init__(graph, config or PlasticityConfig(), seed)

    def phase(self, index):
        if self.total_steps is None or index < self.growth_stop:
            return "plasticity"
        return "consolidation" if index < self.freeze_step else "myelination"

    def record(self):
        return dict(super().record(), total_steps=self.total_steps, growth_stop=self.growth_stop,
                    freeze_step=self.freeze_step)

    def restore(self, state):
        if state["total_steps"] != self.total_steps:
            raise ValueError("The checkpoint uses a different developmental horizon")
        super().restore(state)

    def arm(self):
        next_step = self.index + 1
        self.graph.watch = next_step % self.config.period == 0 and self.phase(next_step) != "myelination"

    def observe_backward(self):
        observations = self.graph.observations
        if observations:
            ticks = sum(sample[3].size(1) for sample in observations)
            self.pending = measure(self.graph, observations), ticks
            observations.clear()

    @torch.no_grad()
    def divide(self, parent, child):
        super().divide(parent, child)
        self.graph.apical_scale[child].copy_(self.graph.apical_scale[parent])
        self._clear_optim(self.graph.apical_scale, child)

    def _mature_and_prune(self, edge_utility, column_utility, ticks, decisions):
        graph, config = self.graph, self.config
        # Finalize zero-mask handoffs before any newborn is admitted.
        for node, curve in tuple(self.columns.items()):
            if curve.phase == "fade" and graph.admission[node] == 0.:
                self.remove_column(node)
        for (src, dst), curve in tuple(self.edges.items()):
            if curve.phase == "fade" and graph.edge_admission[dst][src] == 0.:
                self.remove_edge(src, dst)
        ramping = {src for (src, _), curve in self.edges.items()
                   if src < graph.n_max and curve.phase == "ramp"}
        ramp_incident = {d for edge, curve in self.edges.items() if curve.phase == "ramp" for d in edge}
        for (src, dst), curve in sorted(self.edges.items()):
            location = dict(src=src, dst=dst)
            if curve.phase == "ramp":
                value = min(1., graph.edge_admission[dst][src] + 1 / config.ramp_intervals)
                graph.set_edge(src, dst, value)
                self.event("edge_admission", **location, admission=value, phase="ramp")
                if value >= 1 - 1e-12:
                    graph.set_edge(src, dst, 1.)
                    curve.phase = "steady"
                continue
            utility = edge_utility[dst][src]
            if curve.observe(utility, ticks, config):
                self.event("edge_consolidation", **location, stability=curve.stability)
            if decisions and curve.phase == "steady" and curve.expired(config) and self.has_path((src, dst)):
                curve.phase = "fade"
                self.event("edge_fade", **location, utility=curve.utility_ema, retention=curve.retention,
                           cause="memory_curve")
            if curve.phase == "fade":
                value = max(0., graph.edge_admission[dst][src] - 1 / config.fade_intervals)
                graph.set_edge(src, dst, 0. if value < 1e-12 else value)
                self.event("edge_admission", **location, admission=graph.edge_admission[dst][src], phase="fade")
        for node, curve in sorted(self.columns.items()):
            if node in ramping:
                continue
            if curve.observe(column_utility[node], ticks, config):
                self.event("column_consolidation", slot=node, stability=curve.stability)
            survivors = sum(c.phase != "fade" for c in self.columns.values())
            retiring = {d for d, current in self.columns.items() if current.phase == "fade"} | {node}
            if (decisions and node not in ramp_incident and curve.phase == "steady"
                    and curve.expired(config) and survivors > config.min_alive
                    and self.has_path(skip_column=node)
                    and self.within_budget({e for e in self.edges if retiring.isdisjoint(e)},
                                           tuple(d for d in self.columns if d not in retiring))):
                curve.phase = "fade"
                self.event("column_fade", slot=node, utility=curve.utility_ema, retention=curve.retention,
                           cause="memory_curve")
            if curve.phase == "fade":
                value = max(0., graph.admission[node] - 1 / config.fade_intervals)
                graph.admission[node] = 0. if value < 1e-12 else value
                graph.invalidate()
                self.event("column_admission", slot=node, admission=graph.admission[node], phase="fade")

    @torch.no_grad()
    def advance(self, stats, ticks):
        phase = self.phase(self.index)
        if phase == "myelination":
            return
        salience, pressure, edges, columns = stats
        config = self.config
        event_count = len(self.events)
        decisions = self.index >= config.warmup and self.index % (config.period * config.decision_intervals) == 0
        # An edit must reach its final admission (and remove zero masks)
        # before the first frozen step, including on very short schedules.
        remaining = float("inf") if self.freeze_step is None else (self.freeze_step - self.index - 1) // config.period
        self._mature_and_prune(edges, columns, ticks, decisions and remaining >= config.fade_intervals)
        # Metabolic turnover is proposed after this observation's taper.
        if phase == "plasticity" and remaining >= max(config.ramp_intervals, config.fade_intervals + 1):
            self._divide_under_pressure(pressure)
            if decisions:
                self._sprout_candidates(salience)
        if len(self.events) != event_count:
            self.snapshot()
