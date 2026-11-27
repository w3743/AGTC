"""Verify v7 in Torch and the independent recruited-column FP32 mirror."""
from functools import partial

from diff_routing_v5_tests import F, main
from diff_routing_v6_tests import Mirror as GateCenteredMirror
import diff_routing_v7_io as io
from diff_routing_v7_model import make


class Mirror(GateCenteredMirror):
    def __init__(self, model, kind, capacity, *, floor):
        super().__init__(model, kind, capacity)
        self.floor = F(floor / 100.)

    def gate_modulation(self, gate, slow):
        return gate if slow else self.floor + (F(1.) - self.floor) * gate


if __name__ == "__main__":
    io.require_n1x()
    floor = io.read("training_summary")["fast_gate_floor_percent"]
    main(io=io.Protocol(floor), mirror_type=partial(Mirror, floor=floor), make_model=partial(make, floor=floor))
