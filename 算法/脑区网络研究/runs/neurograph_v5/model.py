"""Parent graph, silicon-cost plasticity, and the gated PPO policy."""
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / HERE.name
SEEDS = (0, 1, 2)
sys.path[:0] = [str(RUNS), *(str(RUNS / name) for name in
                           ("axiomnet_v3", "neurograph_v4", "axiomnet_v1"))]

from neurograph_v4.neurograph_model import DeltaColumn, NeuroGraphBackbone, NeuroGraphPolicy, components
from neurograph_v4.plasticity import SelfOrganizationController


class Backbone(NeuroGraphBackbone):
    no_delta_self_loop = True

    def __init__(self, width, inner, *, slots=6, feedback=True):
        super().__init__(width, 4, inner, slots, min(slots, 4), feedback=feedback)
        if slots == 2:
            # Preserve the trained MotorCore's original delayed GRU-to-Delta path.
            self.set_edge(1, 0, 1., 1.)
        else:
            # Separate apical weights keep the initial basal mixture unchanged.
            self.set_edge(1, 2, 1., 0.)

    def valid_edge(self, src, dst):
        return super().valid_edge(src, dst) and (
            src != dst or not isinstance(self.columns[src], DeltaColumn)
        )

    def set_extra_state(self, state):
        if any(row[d] and isinstance(self.columns[d], DeltaColumn) for d, row in enumerate(state["edges"])):
            raise ValueError("Delta delayed self-loop in checkpoint")
        super().set_extra_state(state)

    def graph_geometry(self, edges=None, nodes=None):
        if edges is None:
            _, nodes, incoming, _ = self._structure()
            edges = {(s, d) for d, row in enumerate(incoming) for s in row}
        nodes = sorted(nodes)
        depths = {}
        for d in nodes:
            depths[d] = 1 + max((depths[s] for s in depths if (s, d) in edges), default=0)
        incoming = tuple(tuple(s for s in nodes if (s, d) in edges) for d in range(self.n_max))
        cycles = {frozenset(g) for g in components(nodes, incoming)
                  if len(g) > 1 or (g[0], g[0]) in edges}
        return max(depths.values(), default=0), cycles


class SiliconController(SelfOrganizationController):
    def edge_cost(self, src, dst):
        width = self.graph.width
        delayed = dst <= src < self.graph.n_max
        return (2 + 4 * (3 + delayed)) * width

    def _sprout_candidates(self, salience):
        graph = self.graph
        n = graph.n_max
        live = [d for d, curve in self.columns.items() if curve.phase != "fade"]
        unit = self.edge_cost(n, 0)
        for _ in range(self.config.sprout_count):
            edges = set(self.edges)
            depth, cycles = graph.graph_geometry(edges, self.columns)
            ranked = []
            for d in live:
                for s in (*live, n):
                    raw = salience[d][s]
                    if raw <= 0. or (s, d) in edges or not graph.valid_edge(s, d) or not self.permits(s, d):
                        continue
                    new_depth, new_cycles = graph.graph_geometry(edges | {(s, d)}, self.columns)
                    edge_ratio = self.edge_cost(s, d) / unit
                    tax = 1 + .75 * (new_depth - depth) + 3 * len(new_cycles - cycles) + .25 * edge_ratio
                    ranked.append((raw / (tax * edge_ratio), s, d, raw, tax))
            if not ranked:
                return
            score, s, d, raw, tax = min(ranked, key=lambda row: (-row[0], row[1], row[2]))
            self.sprout(s, d, score)
            self.events[-1].update(raw_salience=raw, silicon_tax=tax)

    def _mature_and_prune(self, edges, columns, ticks, decisions):
        graph = self.graph
        unit = self.edge_cost(graph.n_max, 0)
        column_cost = [column.macs() + 4 * sum(p.numel() for p in column.parameters())
                       for column in graph.columns]
        super()._mature_and_prune(
            [[u * unit / self.edge_cost(s, d) for s, u in enumerate(row)] for d, row in enumerate(edges)],
            [u * min(column_cost) / (cost + sum(self.edge_cost(s, d) for s, d in self.edges if i in (s, d)))
             for i, (u, cost) in enumerate(zip(columns, column_cost, strict=True))],
            ticks, decisions,
        )


class MotorCore(NeuroGraphPolicy):
    def __init__(self):
        super().__init__(8, 4, Backbone(48, 120, slots=2))
        self.core.capture_safe = True
        self.alpha = nn.Parameter(torch.tensor(.25))
        if self.alpha.device.type == "meta":
            return
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, .01 if module is self.actor else 1.)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GRU):
                with torch.no_grad():
                    for name, param in module.named_parameters():
                        if name.startswith("weight"):
                            for gate in param.chunk(3, dim=0):
                                nn.init.orthogonal_(gate)
                        else:
                            param.zero_()

    def features(self, obs, reset, state):
        if obs.size(1) == 1:
            x = self.enc(obs[:, 0]).tanh()
            y, state = self.core.step(x, state, None if reset is None else reset[:, 0])
            x, y = x[:, None], y[:, None]
        else:
            x = self.enc(obs).tanh()
            y, state = self.core(x, state, reset)
        return x + self.alpha * y, state

    def forward(self, obs, reset, state, trace=False):
        x, state = self.features(obs, reset, state)
        return self.actor(x), self.value(x).squeeze(-1), state, None

    def step(self, obs, state=None, reset=None):
        logits, value, state, _ = self(obs[:, None], None if reset is None else reset[:, None], state)
        return logits[:, 0], value[:, 0], state
