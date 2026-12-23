"""Zero-reserve NeuroGraph and fixed-topology MotorCore."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache" / HERE.name
SEEDS = (0, 1, 2)
sys.path.insert(0, str(RUNS))

from neurograph_v4.neurograph_model import NeuroGraphBackbone, NeuroGraphPolicy
from neurograph_v5.model import Backbone as SiliconBackbone, SiliconController


class NeuroGraphV55(SiliconBackbone):
    """Reuse the native FP32 layout and activate all four slots initially."""

    def __init__(self, width, inner, *, motor=False):
        slots = 2 if motor else 4
        NeuroGraphBackbone.__init__(self, width, 4, inner, slots, slots, feedback=False)
        with torch.no_grad():
            for column in self.columns:
                # Preserve unit DC response while making all four taps live from step zero.
                column.conv.copy_(column.conv.new_tensor((.01, .02, .04, .93)).expand_as(column.conv))
        if motor:
            self.set_edge(0, 1, 1., 1.)
        else:
            self.set_edge(1, 2, 1., .25)

    def set_extra_state(self, state):
        for dst, row in enumerate(state["edges"]):
            if any(on and not self.valid_edge(src, dst) for src, on in enumerate(row)):
                raise ValueError("Checkpoint contains a prohibited graph edge")
        NeuroGraphBackbone.set_extra_state(self, state)


class ZeroReserveController(SiliconController):
    def _divide_under_pressure(self, pressure):
        """Developmental edits rewire and retire slots. Expert growth is external."""


class MotorCoreV55(NeuroGraphPolicy):
    def __init__(self):
        super().__init__(8, 4, NeuroGraphV55(48, 120, motor=True))
        self.core.capture_safe = True

    def features(self, obs, reset, state):
        if obs.size(1) == 1:
            encoded = self.enc(obs[:, 0]).tanh()
            out, state = self.core.step(encoded, state, None if reset is None else reset[:, 0])
            return (encoded + out)[:, None], state
        encoded = self.enc(obs).tanh()
        out, state = self.core(encoded, state, reset)
        return encoded + out, state

    def forward(self, obs, reset, state, trace=False):
        out, state = self.features(obs, reset, state)
        return self.actor(out), self.value(out).squeeze(-1), state, None

    def step(self, obs, state=None, reset=None):
        logits, value, state, _ = self(obs[:, None], None if reset is None else reset[:, None], state)
        return logits[:, 0], value[:, 0], state
