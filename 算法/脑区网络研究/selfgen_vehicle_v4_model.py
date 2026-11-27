"""V4 backbone configurations with the existing raw-sensor and native ABI."""

import torch

import selfgen_vehicle_env as env
from selfgen_vehicle_model import FreeTopo
from selfgen_vehicle_v2_model import DevGrow
from selfgen_vehicle_v3_model import MODELS, RoutedFreeTopo, make_model as make_v3


SHAPES = {"A": (32, 96, 5), "B": (16, 128, 3)}


class VehicleFreeTopo(RoutedFreeTopo):
    def __init__(self, seed, develop, shape):
        modules, width, k = SHAPES[shape]
        # Grow-only initialization must be able to give every receiver a white edge.
        kwargs = dict(obs_dim=env.OBS_DIM, group_sizes=env.OBS_GROUPS,
                      modules=modules, width=width, k=k, adjacency_budget=modules * max(k, 4))
        if develop:
            DevGrow.__init__(self, growth_seed=70_513 + seed, **kwargs)
        else:
            FreeTopo.__init__(self, dynamic=False, **kwargs)
        self.develop = develop
        self.shape = shape
        self.register_buffer("ema_usage", torch.full((self.M,), self.k / self.M))
        self.register_buffer("routing_offset", torch.zeros(self.M), persistent=False)
        self.gamma = 0.9

    def _slow_weights(self, wiring):
        if self.develop:
            return super()._slow_weights(wiring)
        return FreeTopo._slow_weights(self, wiring)


def make_model(name, seed, shape):
    if name in MODELS[:2]:
        torch.manual_seed(9301 + seed)
        return VehicleFreeTopo(seed, name == MODELS[0], shape)
    return make_v3(name, seed)
