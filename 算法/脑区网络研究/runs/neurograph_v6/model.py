"""四柱监督骨干与固定双柱运动核心。"""
from torch import nn
import torch

from runs.neurograph_v55.model import (
    MotorCoreV55, NeuroGraphBackbone, RUNS, ROOT, SEEDS, SiliconBackbone,
)
from neurograph_v5.model import SiliconController

HERE = RUNS / "neurograph_v6"
CACHE = ROOT / ".cache" / HERE.name


class SiliconCost(SiliconController):
    def within_budget(self, edges, nodes):
        # 四柱容量已由骨干固定。候选边按硅基代价排序，允许环跨越整条调制链。
        return all(self.graph.valid_edge(src, dst) for src, dst in edges)


class NeuroGraphV6(SiliconBackbone):
    def __init__(self, width, inner, *, motor=False):
        slots = 2 if motor else 4
        NeuroGraphBackbone.__init__(self, width, 4, inner, slots, slots, feedback=True)
        with torch.no_grad():
            for column in self.columns:
                column.conv.copy_(column.conv.new_tensor((0., 0., 0., 1.)).expand_as(column.conv))
        if motor:
            self.set_edge(0, 1, 1., 1.)
            self.set_edge(1, 0, 1., 1.)
            with torch.no_grad():
                self.apical_scale[0] = .25
            # NGV4FP32 按列存储原始系数，Python 与运行时均使用 tanh。
            self.apical_scale.requires_grad_(False)
        else:
            for src, dst in ((0, 1), (1, 2), (2, 3), (3, 1)):
                self.set_edge(src, dst, 1., 1.)


class MotorCoreV6(MotorCoreV55):
    def __init__(self):
        # 沿用完整编码残差的前向接口，仅策略头指定正交初始化。
        nn.Module.__init__(self)
        self.family, self.gaussian = "NeuroGraph", False
        self.core = NeuroGraphV6(48, 120, motor=True)
        self.core.capture_safe = True
        self.enc = nn.Linear(8, 48)
        self.actor = nn.Linear(48, 4)
        self.value = nn.Linear(48, 1)
        if self.actor.weight.device.type != "meta":
            nn.init.orthogonal_(self.actor.weight, gain=.01)
            nn.init.zeros_(self.actor.bias)
