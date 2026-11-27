"""Operation-ordered scalar FP32 oracle for the exported selective SSM.

The training implementation uses batched Torch reductions and vector math.
This independent reference pins the reduction order and rounds libm calls to
binary32, so it can validate the native recurrent kernel at tight tolerance.
"""
import ctypes

import numpy as np
import torch

from arch_select_v1_model import ORDER, SSM, Model, Step

_libm = ctypes.CDLL("libm.so.6")
for _name in ("expf", "expm1f", "log1pf", "tanhf"):
    _fn = getattr(_libm, _name)
    _fn.argtypes = [ctypes.c_float]
    _fn.restype = ctypes.c_float


def _map(name, x):
    fn = getattr(_libm, name)
    return np.fromiter(map(fn, x.flat), dtype=np.float32, count=x.size).reshape(x.shape)


def _linear(w, x):
    return np.add.accumulate(w*x, axis=-1, dtype=np.float32)[..., -1]


def _softplus(x):
    return np.maximum(x, np.float32(0)) + _map("log1pf", _map("expf", -np.abs(x)))


def _silu(x):
    return x * (np.float32(1)/(np.float32(1) + _map("expf", -x)))


class ScalarMamba(Model):
    """CPU validation only. No dependency from the native runner or GPU training."""
    def __init__(self, trained):
        super().__init__(5)
        self.load_state_dict(trained.state_dict())
        self.eval()
        self.arrays = {name: weight.detach().cpu().numpy() for name, weight in self.w.items()}

    def initial(self, batch):
        if batch != 1:
            raise ValueError("scalar reference expects exactly one stream")
        return np.zeros((SSM, ORDER), "f"), np.zeros(SSM, "f"), np.zeros(SSM, "f")

    def prepare(self):
        return np.float32(.035) + _softplus(self.arrays["pole"])

    def step(self, x, state, prepared, **_):
        w = self.arrays
        memory, previous, earlier = state
        sensor = x.numpy()[0]
        z = _linear(w["select"], sensor) + w["select_bias"]
        u, gate, dt, b, c = np.split(z, [SSM, 2*SSM, 3*SSM, 3*SSM+ORDER])
        drive = _silu(_linear(w["conv"], np.column_stack((u, previous, earlier))))
        delta = _map("expm1f", -_softplus(dt)[:, None] * prepared)
        zoh = -delta/prepared
        memory = (np.float32(1)+delta)*memory + zoh*drive[:, None]*b
        read = (_linear(memory, c) + w["direct"]*drive) * _silu(gate)
        mixed = _map("tanhf", _linear(w["ssm_mix"], read))
        feature = _linear(w["ssm_read"], mixed) + _linear(w["skip"], sensor)
        y = _linear(w["head"], feature) + w["bias"]
        return Step(torch.from_numpy(y[None]), torch.from_numpy(feature[None]), (memory, u, previous))

