"""发育关键期、支路竞争和延迟反馈边退役。"""
from dataclasses import replace

from runs.neurograph_fastcore.graph_runner import FastCoreMixin
from runs.neurograph_v8.model import BRANCHES, EdgeTax, RUNS, ROOT, SiliconCostV8
from runs.neurograph_v85.model import MotorCoreV85, NeuroGraphV85

HERE = RUNS / "neurograph_v9"
CACHE = ROOT / ".cache" / HERE.name
CRITICAL_PERCENT = 35
BRANCH_FLOOR = .14
APICAL_L1 = .004
APICAL_PRUNE_FLOOR = .03


class NeuroGraphV9(FastCoreMixin, NeuroGraphV85):
    """沿用强连通分量调度，长序列可在初始有环图上使用 FastCore。"""

    def __init__(self, width, inner, *, fastcore=False):
        super().__init__(width, inner)
        self.fastcore_enabled = fastcore
        self.initial_edges = tuple(tuple(row) for row in self.edges)

    def _cyclic(self, group, members, basal, apical, external, scaled, previous, outputs,
                carry, reset, inputs, scale, raw):
        # 固定初始执行形状的编译预算。新拓扑和尾批沿用原 CUDA Graph 路径。
        if (self.fastcore_enabled and previous.size(0) == 64
                and tuple(map(tuple, self.edges)) == self.initial_edges
                and all(self.columns[d].gru_active and self.columns[d].delta_active for d in group)):
            return super()._cyclic(group, members, basal, apical, external, scaled, previous, outputs,
                                   carry, reset, inputs, scale, raw)
        return NeuroGraphV85._cyclic(self, group, members, basal, apical, external, scaled, previous,
                                     outputs, carry, reset, inputs, scale, raw)


class MotorCoreV9(MotorCoreV85):
    """固定增益的八代半运动策略。"""


class SiliconCostV9(SiliconCostV8):
    def __init__(self, graph, config=None, seed=0, total_steps=None):
        if total_steps is None or total_steps <= 0:
            raise ValueError("关键期需要正整数计划步数")
        self.critical_step = (CRITICAL_PERCENT * total_steps + 99) // 100
        super().__init__(graph, config, seed, total_steps=total_steps)
        self.branch_config = replace(self.config, utility_floor=BRANCH_FLOOR)

    def _mature_and_prune(self, edges, columns, ticks, decisions):
        graph = self.graph
        mature = self.index >= self.critical_step
        self.apical_strength = graph.apical_scale.detach().tanh().abs().tolist()
        if mature:
            for s, d in self.edges:
                if graph.is_modulatory(s, d) and self.apical_strength[d] < APICAL_PRUNE_FLOOR:
                    edges[d][s] = 0.
        adjusted = [u * (c.macs() + 4 * sum(p.numel() for p in c.parameters())) / c.silicon_cost()
                    for u, c in zip(columns, graph.columns, strict=True)]
        EdgeTax._mature_and_prune(self, edges, adjusted, ticks, decisions and mature)

        config = self.branch_config
        for d, column in enumerate(graph.columns):
            tracked = {name: self.branches[d, name] for name in BRANCHES if (d, name) in self.branches}
            if d not in self.columns:
                for name in tracked:
                    del self.branches[d, name]
                continue
            samples = {name: self.branch_sample.get((d, name), 0.) for name in tracked}
            costs = {name: column.branch_macs(name) + column.branch_bytes(name) for name in tracked}
            total = sum(samples.values()) + 1e-12
            reference_cost = sum(costs.values()) / len(costs) if costs else 0.
            shares = {name: sample / total for name, sample in samples.items()}
            utility = {name: share * reference_cost / costs[name] for name, share in shares.items()}
            survivors = sum(curve.phase != "fade" for curve, _ in tracked.values())
            for name in sorted(tracked, key=lambda branch: (utility[branch], -costs[branch])):
                curve, elapsed = tracked[name]
                curve.observe(utility[name], ticks, config)
                if (decisions and mature and survivors > 1 and curve.phase == "steady"
                        and curve.expired(config)):
                    curve.phase = "fade"
                    survivors -= 1
                    self.event("branch_fade", slot=d, branch=name, share=shares[name],
                               utility=curve.utility_ema, silicon_cost=costs[name])
                if curve.phase != "fade":
                    continue
                elapsed += 1
                t = 1. - elapsed / config.fade_intervals
                gate = t * t * (3. - 2. * t)
                getattr(column, f"{name}_gate").fill_(gate)
                if elapsed == config.fade_intervals:
                    setattr(column, f"{name}_active", False)
                    graph.invalidate()
                    del self.branches[d, name]
                    self.event("branch_death", slot=d, branch=name, gate=gate)
                else:
                    self.branches[d, name] = curve, elapsed
                    self.event("branch_gate", slot=d, branch=name, gate=gate)

    def permits(self, src, dst, release=None):
        if (self.index >= self.critical_step and self.graph.is_modulatory(src, dst)
                and self.apical_strength[dst] < APICAL_PRUNE_FLOOR):
            return False
        return super().permits(src, dst, release)
