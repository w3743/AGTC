"""Training-time topology edits based on gradients and spaced utility."""
from dataclasses import asdict, dataclass
import random

import torch

from neurograph_model import components


@dataclass(frozen=True)
class PlasticityConfig:
    warmup: int = 100
    period: int = 50
    sprout_count: int = 2
    decision_intervals: int = 1
    max_in_degree_per_col: int = 4
    max_total_inter_edges_factor: float = 2.2
    pressure_ema: float = .75
    pressure_ratio: float = 1.15
    pressure_patience: int = 3
    birth_cooldown: int = 100
    min_alive: int = 2
    ramp_intervals: int = 3
    fade_intervals: int = 4
    probation_ticks: int = 2_000
    consolidated_ticks: int = 24_000
    maximum_stability: int = 256_000
    spacing_ticks: int = 640
    confirmations: int = 2
    utility_floor: float = .025
    utility_ema: float = .65
    death_retention: float = .15
    consolidated_death_retention: float = .10
    synaptic_noise: float = 1e-3
    # An attenuated route can be new and valuable. Give it time to be trained.
    grace_intervals: int = 3


@dataclass
class MemoryCurve:
    stability: float
    idle_ticks: int = 0
    utility_ema: float = 0.
    matches: int = 0
    age: int = 0
    phase: str = "steady"

    @property
    def retention(self):
        return self.stability / (self.stability + self.idle_ticks)

    def observe(self, utility, ticks, config):
        self.age += 1
        self.utility_ema = config.utility_ema * self.utility_ema + (1 - config.utility_ema) * utility
        if utility < config.utility_floor:
            self.matches = 0
            self.idle_ticks += ticks
            return False
        self.matches += 1
        if self.matches < config.confirmations:
            self.idle_ticks += ticks
            return False
        spaced = self.idle_ticks >= config.spacing_ticks
        if spaced:
            boost = 1 + 3 * (1 - self.retention) ** 2
            self.stability = min(config.maximum_stability,
                                 max(config.consolidated_ticks, self.stability * boost))
        self.idle_ticks = 0
        return spaced

    def expired(self, config):
        threshold = (config.consolidated_death_retention if self.stability >= config.consolidated_ticks
                     else config.death_retention)
        return (self.age > config.grace_intervals and self.utility_ema < config.utility_floor
                and self.retention < threshold)


@torch.no_grad()
def measure(graph, observations):
    """Return mean exact three-factor salience and measured utility per fixed slot."""
    n = graph.n_max
    count = 0
    pressure = graph.gain.new_zeros(n + 1)
    salience = graph.gain.new_zeros(n + 1, n + 1)
    utility = torch.zeros_like(salience)
    for inputs, outputs, weights, readout, previous, reset in observations:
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
        admission = graph.plan(weights.device)[0]
        for s, y in outputs.items():
            now = gradients * y.detach().unsqueeze(2)
            if s < n:
                delayed = graph._delay(y.detach(), previous[:, s].detach(), reset)
                old = gradients[:, :, :s + 1] * delayed.unsqueeze(2)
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


class SelfOrganizationController:
    """Observe unclipped BPTT adjoints, then edit topology after the optimizer step."""
    def __init__(self, graph, config=None, seed=0):
        self.graph = graph
        self.config = config or PlasticityConfig()
        self.seed = seed
        self.index = self.last_birth = self.last_observation = 0
        self.pressure = [0.] * graph.n_max
        self.persistence = [0] * graph.n_max
        self.events, self.snapshots = [], []
        self.edges = {(s, d): self.new_curve() for d, row in enumerate(graph.edges)
                      for s, on in enumerate(row) if on}
        self.columns = {d: self.new_curve() for d, alive in enumerate(graph.alive) if alive}
        self.optimizer = None
        self.pending = None
        if graph.lifecycle is None:
            self.snapshot()
        else:
            self.restore(graph.lifecycle)
        self.arm()

    def new_curve(self, phase="steady"):
        return MemoryCurve(self.config.probation_ticks, phase=phase)

    def snapshot(self):
        self.snapshots.append({"update": self.index, **self.graph.export_topology()})

    def event(self, kind, **fields):
        self.events.append(dict(update=self.index, kind=kind, **fields))

    def record(self):
        return dict(config=asdict(self.config), seed=self.seed, index=self.index,
                    last_birth=self.last_birth, last_observation=self.last_observation,
                    pressure=self.pressure.copy(), persistence=self.persistence.copy(),
                    events=self.events.copy(), snapshots=self.snapshots.copy(),
                    edges=[[s, d, asdict(c)] for (s, d), c in sorted(self.edges.items())],
                    columns=[[d, asdict(c)] for d, c in sorted(self.columns.items())])

    def restore(self, state):
        if state["config"] != asdict(self.config) or state["seed"] != self.seed:
            raise ValueError("The plasticity checkpoint uses a different configuration")
        for key in ("index", "last_birth", "last_observation", "pressure", "persistence", "events", "snapshots"):
            value = state[key]
            setattr(self, key, value.copy() if isinstance(value, list) else value)
        self.edges = {(s, d): MemoryCurve(**data) for s, d, data in state["edges"]}
        self.columns = {d: MemoryCurve(**data) for d, data in state["columns"]}

    def arm(self):
        self.graph.watch = (self.index + 1) % self.config.period == 0

    def observe_backward(self):
        # The recipe calls this before its gradient clipping. Retained dL/du
        # tensors also stay unclipped if an optimizer pre-hook is used.
        observations = self.graph.observations
        if observations:
            ticks = sum(sample[3].size(1) for sample in observations)
            self.pending = measure(self.graph, observations), ticks
            observations.clear()

    def attach(self, optimizer, hooks=True):
        self.optimizer = optimizer
        if hooks:
            optimizer.register_step_pre_hook(lambda *_: self.observe_backward())
            optimizer.register_step_post_hook(lambda *_: self.after_step())

    @torch.no_grad()
    def after_step(self):
        self.index += 1
        if self.pending is not None:
            stats, ticks = self.pending
            elapsed = self.index - self.last_observation
            self.last_observation = self.index
            self.advance(stats, ticks * elapsed)
            self.pending = None
        self.graph.lifecycle = self.record() if self.index % self.config.period == 0 else dict(
            self.graph.lifecycle or self.record(), index=self.index)
        self.arm()

    @torch.no_grad()
    def _clear_optim(self, parameter, index=None):
        if self.optimizer is None:
            return
        optimizer_state = self.optimizer.state.get(parameter, {})
        if index is None:
            optimizer_state.clear()
        else:
            for value in optimizer_state.values():
                if isinstance(value, torch.Tensor) and value.shape == parameter.shape:
                    value[index].zero_()

    def within_budget(self, edges, nodes):
        """Count reservations, including zero-admission sprouts and fading edges."""
        n = self.graph.n_max
        incoming = tuple(tuple(s for s, dst in edges if dst == d) for d in range(n))
        inter = tuple((s, d) for s, d in edges if s < n and d < n)
        if (any(len(incoming[d]) > self.config.max_in_degree_per_col for d in nodes)
                or len(inter) > round(self.config.max_total_inter_edges_factor * len(nodes))
                or sum(s >= d for s, d in inter) > max(2, len(nodes))):
            return False
        # Retain a fast sequence path outside feedback SCCs, even when the
        # edge-count budget would allow one cycle to span the entire graph.
        groups = components(nodes, incoming)
        cyclic_nodes = sum(len(group) for group in groups
                           if len(group) > 1 or group[0] in incoming[group[0]])
        return (all(len(group) <= 2 for group in groups) and cyclic_nodes < len(nodes))

    def permits(self, src, dst, release=None):
        nodes = tuple(self.columns)
        proposed = self.edges.keys() - ({release} if release is not None else set()) | {(src, dst)}
        if not self.within_budget(proposed, nodes):
            return False
        retiring = {d for d, curve in self.columns.items() if curve.phase == "fade"}
        return not retiring or self.within_budget({edge for edge in proposed if retiring.isdisjoint(edge)},
                                                   tuple(d for d in nodes if d not in retiring))

    @torch.no_grad()
    def sprout(self, src, dst, score, exploration=False):
        graph = self.graph
        n = graph.n_max
        if (not graph.valid_edge(src, dst) or graph.edges[dst][src] or
                (src < n and not graph.alive[src]) or (dst < n and not graph.alive[dst])):
            raise ValueError(f"Cannot sprout {src} -> {dst}")
        if not self.permits(src, dst):
            raise ValueError(f"Synaptic budget exceeded by {src} -> {dst}")
        graph.set_edge(src, dst, 0., 0.)
        self._clear_optim(graph.gain, (dst, src))
        self._clear_optim(graph.keys, (dst, src))
        self.edges[src, dst] = self.new_curve("ramp")
        self.event("sprout", src=src, dst=dst, delay=int(dst <= src < graph.n_max),
                   salience=score, exploration=exploration, admission=0., gain_norm=0.)

    @torch.no_grad()
    def divide(self, parent, child):
        graph = self.graph
        if not graph.alive[parent] or graph.alive[child]:
            raise ValueError("Mitosis requires a live parent and a vacant child")
        if type(graph.columns[parent]) is not type(graph.columns[child]):
            raise ValueError("Mitosis preserves column archetype")
        n = graph.n_max
        graph.columns[child].load_state_dict(graph.columns[parent].state_dict())
        for p in graph.columns[child].parameters():
            self._clear_optim(p)
        graph.alive[child] = True
        graph.generation[child] += 1
        graph.admission[child] = 1.
        self.columns[child] = self.new_curve()
        self.persistence[child] = 0
        self.pressure[child] = 0.
        generator = torch.Generator(device=graph.gain.device).manual_seed(self.seed + 9547 * self.index + child)
        for src in (n, *range(n)):
            if (graph.edges[parent][src] and graph.valid_edge(src, child) and self.permits(src, child)
                    and self.edges[src, parent].phase != "fade"):
                graph.set_edge(src, child, graph.edge_admission[parent][src])
                graph.gain[child, src].copy_(graph.gain[parent, src])
                graph.gain[child, src].add_(torch.randn(graph.width, device=graph.gain.device,
                                                       generator=generator) * self.config.synaptic_noise)
                graph.keys[child, src].copy_(graph.keys[parent, src])
                self._clear_optim(graph.gain, (child, src))
                self._clear_optim(graph.keys, (child, src))
                phase = "ramp" if graph.edge_admission[child][src] < 1. else "steady"
                self.edges[src, child] = self.new_curve(phase)
        if not any(dst == child for _, dst in self.edges):
            self.sprout(n, child, 0.)
        for dst in range(n + 1):
            if (graph.edges[dst][parent] and graph.valid_edge(child, dst) and not graph.edges[dst][child]
                    and self.edges[parent, dst].phase != "fade" and self.permits(child, dst)):
                graph.set_edge(child, dst, 0., 0.)
                graph.keys[dst, child].copy_(graph.keys[dst, parent])
                self._clear_optim(graph.gain, (dst, child))
                self._clear_optim(graph.keys, (dst, child))
                self.edges[child, dst] = self.new_curve("ramp")
        if not graph.edges[n][child]:
            graph.set_edge(child, n, 0., 0.)
            self._clear_optim(graph.gain, (n, child))
            self._clear_optim(graph.keys, (n, child))
            self.edges[child, n] = self.new_curve("ramp")
        graph.invalidate()
        self.last_birth = self.index
        self.event("mitosis", parent=parent, child=child, generation=graph.generation[child],
                   archetype=type(graph.columns[child]).__name__, pressure=self.pressure[parent],
                   outgoing_gain_norm=0., readout_gain_norm=0.)

    def has_path(self, skip_edge=None, skip_column=None):
        """Reserve an IN-to-OUT route after all pending retirements finish."""
        n = self.graph.n_max
        admission = self.graph.effective()
        fading_edges = {edge for edge, curve in self.edges.items() if curve.phase == "fade"}
        fading_columns = {d for d, curve in self.columns.items() if curve.phase == "fade"}
        if skip_edge is not None:
            fading_edges.add(skip_edge)
        if skip_column is not None:
            fading_columns.add(skip_column)
        frontier = {n}
        reached = set()
        for _ in range(n + 1):
            current = {d for d in range(n + 1) for s in frontier
                       if d not in fading_columns and s not in fading_columns
                       and (s, d) not in fading_edges and admission[d][s]}
            if n in current:
                return True
            frontier = current - reached
            reached.update(current)
        return False

    @torch.no_grad()
    def remove_edge(self, src, dst):
        graph = self.graph
        if graph.effective()[dst][src] != 0.:
            raise RuntimeError("An edge must reach zero effective admission before removal")
        graph.edges[dst][src] = False
        graph.edge_admission[dst][src] = 0.
        graph.gain[dst, src].zero_()
        graph.invalidate()
        self.edges.pop((src, dst))
        self.event("edge_apoptosis", src=src, dst=dst, admission=0.)

    @torch.no_grad()
    def remove_column(self, node):
        graph = self.graph
        if graph.admission[node] != 0.:
            raise RuntimeError("A column must reach zero outgoing admission before removal")
        graph.alive[node] = False
        graph.generation[node] += 1
        for src, dst in tuple(self.edges):
            if src == node or dst == node:
                self.remove_edge(src, dst)
        self.columns.pop(node)
        self.pressure[node] = 0.
        self.persistence[node] = 0
        graph.invalidate()
        self.event("column_apoptosis", slot=node, generation=graph.generation[node], admission=0.)

    def _mature_and_prune(self, edge_utility, column_utility, ticks, decisions):
        graph, config = self.graph, self.config
        # Finalize zero-mask handoffs before any newborn is admitted.
        for node, curve in tuple(self.columns.items()):
            if curve.phase == "fade" and graph.admission[node] == 0.:
                self.remove_column(node)
        for (src, dst), curve in tuple(self.edges.items()):
            if curve.phase == "fade" and graph.edge_admission[dst][src] == 0.:
                self.remove_edge(src, dst)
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
            if curve.observe(column_utility[node], ticks, config):
                self.event("column_consolidation", slot=node, stability=curve.stability)
            survivors = sum(c.phase != "fade" for c in self.columns.values())
            retiring = {d for d, current in self.columns.items() if current.phase == "fade"} | {node}
            if (decisions and curve.phase == "steady" and curve.expired(config) and survivors > config.min_alive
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

    def _sprout_candidates(self, salience):
        graph, config = self.graph, self.config
        n = graph.n_max
        available = [d for d, c in self.columns.items() if c.phase != "fade"]
        candidates = [(s, d) for d in available for s in (*available, n)
                      if graph.valid_edge(s, d) and not graph.edges[d][s]]
        ranked = sorted(candidates, key=lambda edge: (-salience[edge[1]][edge[0]], *edge))
        # Explore one eligible shortcut every fifth decision. Rank the other
        # proposals by observed three-factor salience.
        explore = self.index // (config.period * config.decision_intervals) % 5 == 0
        forward = [(s, d) for s, d in ranked if not d <= s < n]
        feedback = [(s, d) for s, d in ranked if d <= s < n]
        if explore:
            random.Random(self.seed + 2039 * self.index).shuffle(forward)

        def promote(src, dst, exploration):
            score = salience[dst][src]
            if score <= 0.:
                return False
            if self.permits(src, dst):
                self.sprout(src, dst, score, exploration=exploration)
                return True
            if not exploration:
                weak = sorted(self.edges.items(), key=lambda item: (item[1].utility_ema, item[0]))
                for (old_src, old_dst), curve in weak:
                    if (old_dst == n or curve.phase != "steady" or curve.age <= config.grace_intervals
                            or curve.utility_ema >= config.utility_floor or salience[old_dst][old_src] >= score
                            or not self.permits(src, dst, release=(old_src, old_dst))
                            or not self.has_path(skip_edge=(old_src, old_dst))):
                        continue
                    curve.phase = "fade"
                    self.event("edge_fade", src=old_src, dst=old_dst, utility=curve.utility_ema,
                               retention=curve.retention, cause="metabolic_turnover", candidate=[src, dst])
                    return True
            return False

        # Give feedforward growth a vote when two proposals are available.
        # The feedback vote always ranks proposals by observed salience.
        promoted = set()
        if config.sprout_count >= 2:
            for options, exploration in ((forward, explore), (feedback, False)):
                winner = next((e for e in options if promote(*e, exploration)), None)
                if winner is not None:
                    promoted.add(winner)
        for src, dst in ranked:
            if len(promoted) >= config.sprout_count:
                break
            if (src, dst) not in promoted and promote(src, dst, explore and not dst <= src < n):
                promoted.add((src, dst))

    def _divide_under_pressure(self, sample):
        graph, config = self.graph, self.config
        for d in self.columns:
            self.pressure[d] = config.pressure_ema * self.pressure[d] + (1 - config.pressure_ema) * sample[d]
        live = [d for d, c in self.columns.items() if c.phase != "fade"]
        mean = sum(self.pressure[d] for d in live) / max(1, len(live))
        for d in self.columns:
            if d in live and self.pressure[d] > 0 and self.pressure[d] >= config.pressure_ratio * mean:
                self.persistence[d] += 1
            else:
                self.persistence[d] = 0
        if (self.index < config.warmup or self.index % (config.period * config.decision_intervals)
                or self.index - self.last_birth < config.birth_cooldown):
            return
        for parent in sorted(live, key=lambda d: (-self.pressure[d], d)):
            if self.persistence[parent] < config.pressure_patience:
                continue
            child = next((i for i, column in enumerate(graph.columns)
                          if not graph.alive[i] and type(column) is type(graph.columns[parent])), None)
            if child is not None:
                self.divide(parent, child)
                self.persistence[parent] = 0
                return

    @torch.no_grad()
    def advance(self, stats, ticks):
        salience, pressure, edges, columns = stats
        event_count = len(self.events)
        decisions = (self.index >= self.config.warmup
                     and self.index % (self.config.period * self.config.decision_intervals) == 0)
        self._mature_and_prune(edges, columns, ticks, decisions)
        self._divide_under_pressure(pressure)
        if decisions:
            self._sprout_candidates(salience)
        if len(self.events) != event_count:
            self.snapshot()
