"""为存档监督配方增加逐更新预热与反馈调制正则。"""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from runs.neurograph_v85.model import APICAL_L1
from neurograph_v2 import protocol_ng as recipe
from ortho_bench import run_vision_cifar as vision


class WarmupStep(recipe.CudaTrainingStep):
    def __init__(self, graph, update, controller, base_lr):
        super().__init__(graph, update, controller)
        self.base_lr = base_lr
        self.warmup_updates = (controller.total_steps + 19) // 20
        self.rates = None

    def __call__(self, *args, eligible=True):
        if self.rates is None:
            # 等检查点恢复后再绑定。设备上的工作学习率在 CUDA 图之间保持同一个地址。
            self.rates = []
            for group in self.controller.optimizer.param_groups:
                archived = group["lr"]
                active = torch.empty((), dtype=torch.float32, device=args[0].device)
                group["lr"] = active
                self.rates.append((archived, active))
        index = self.controller.index + 1
        for archived, active in self.rates:
            if index <= self.warmup_updates:
                active.fill_(self.base_lr * index / self.warmup_updates)
            elif isinstance(archived, torch.Tensor):
                active.copy_(archived)
            else:
                active.fill_(self.base_lr)
        return super().__call__(*args, eligible=eligible)

    def evidence(self):
        return dict(warmup="linear_per_update", warmup_updates=self.warmup_updates,
                    planned_updates=self.controller.total_steps, apical_l1=APICAL_L1,
                    after_warmup="archived_schedule")


@contextmanager
def training(base_lr, controller_class):
    import train

    stepper = None

    def make_stepper(graph, update, controller=None):
        nonlocal stepper
        stepper = WarmupStep(graph, update, controller, base_lr)
        return stepper

    def regularized(loss):
        def augmented(*args, **kwargs):
            return loss(*args, **kwargs) + APICAL_L1 * stepper.graph.apical_scale.abs().sum()
        return augmented

    # 跟踪配方的逐词元损失随后按掩码求平均，因此该标量也恰好计入一次。
    cross_entropy = SimpleNamespace(cross_entropy=regularized(F.cross_entropy))
    handle = SimpleNamespace(evidence=lambda: stepper.evidence())
    with (patch.multiple(recipe, CudaTrainingStep=make_stepper, SelfOrganizationController=controller_class,
                         F=cross_entropy),
          patch.object(vision, "F", cross_entropy),
          patch.object(train, "objective", regularized(train.objective))):
        yield handle
