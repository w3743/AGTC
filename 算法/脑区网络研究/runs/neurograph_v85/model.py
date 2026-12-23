"""在八代规范柱上训练可停算的支路和反馈边。"""
from dataclasses import replace

import torch

from runs.neurograph_v8.model import (
    BRANCHES, MOTOR_INNER, MOTOR_WIDTH, ROOT, RUNS, SEEDS,
    EdgeTax, MotorCoreV8, NeuroGraphV8, SiliconCostV8,
)

HERE = RUNS / "neurograph_v85"
CACHE = ROOT / ".cache" / HERE.name
BRANCH_FLOOR = .18
APICAL_L1 = .001
APICAL_PRUNE_FLOOR = .01


class NeuroGraphV85(NeuroGraphV8):
    def __init__(self, width, inner):
        super().__init__(width, inner)
        with torch.no_grad():
            self.apical_scale[1].fill_(.15)


class MotorCoreV85(MotorCoreV8):
    def __init__(self):
        super().__init__()
        # 八代父类已把固定链三条边初始化为 1，其他位置为 0。
        self.core.gain.requires_grad_(False)


class SiliconCostV85(SiliconCostV8):
    def _mature_and_prune(self, edges, columns, ticks, decisions):
        graph = self.graph
        self.apical_strength = self.graph.apical_scale.detach().abs().tolist()
        # 反馈边继续经过原有记忆曲线。弱调制不再为反馈边积累效用。
        edges = [[0. if self.apical_strength[d] < APICAL_PRUNE_FLOOR and graph.is_modulatory(s, d) else u
                  for s, u in enumerate(row)] if d < graph.n_max else row for d, row in enumerate(edges)]
        adjusted = [u * (c.macs() + 4 * sum(p.numel() for p in c.parameters())) / c.silicon_cost()
                    for u, c in zip(columns, graph.columns, strict=True)]
        EdgeTax._mature_and_prune(self, edges, adjusted, ticks, decisions)

        config = replace(self.config, utility_floor=BRANCH_FLOOR)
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
                if decisions and survivors > 1 and curve.phase == "steady" and curve.expired(config):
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
        # 目的柱的调制已近零时，避免重新生成同一条无效反馈通路。
        if self.graph.is_modulatory(src, dst) and self.apical_strength[dst] < APICAL_PRUNE_FLOOR:
            return False
        return super().permits(src, dst, release)
