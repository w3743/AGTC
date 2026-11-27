"""Check the trained v8 graph against native and recruited FP32 traces."""
from functools import partial

import numpy as np

from diff_routing_v5_tests import F, main
from diff_routing_v7_tests import Mirror as FlooredMirror
import diff_routing_v8_io as io
from diff_routing_v8_model import FLOOR, make


class TanhMirror(FlooredMirror):
    def gated_update(self, state, drive, gain):
        candidate = np.tanh(drive)
        np.clip(state + np.minimum(gain, F(1.)) * (candidate - state), -1., 1., out=state)


if __name__ == "__main__":
    io.require_n1x()
    train = io.read("training_summary")
    activation = train["candidate_activation"]
    assert train["fast_gate_floor_percent"] == FLOOR
    mirror = TanhMirror if activation == "tanh" else FlooredMirror
    main(io=io.Protocol(activation), mirror_type=partial(mirror, floor=FLOOR),
         make_model=partial(make, activation=activation))
