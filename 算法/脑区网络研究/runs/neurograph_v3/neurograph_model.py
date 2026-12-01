"""NeuroGraph v3's dual-stream graph and fixed-capacity FP32 export."""
import json
from functools import lru_cache
from pathlib import Path
import struct
import sys

import numpy as np
import torch


RUNS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUNS))
from neurograph_v2.neurograph_model import (
    DeltaColumn, GRUColumn, NeuroGraphBackbone as V2Backbone, NeuroGraphPolicy,
    components, delta, match_budget, normalized,
)

# The matched N1X probe reduced both LunarLander return and MQAR accuracy.
MACRO_RESIDUAL = False


@lru_cache(maxsize=1)
def macro_residual_decision():
    evidence = Path(__file__).with_name("diagnostic_probe.json")
    check = json.loads(evidence.read_text(encoding="utf-8")).get("macro_residual_check", {})
    if check.get("status") != "complete" or check.get("adopt_macro_residual") is not MACRO_RESIDUAL:
        raise RuntimeError("The locked macro-residual setting must agree with the completed N1X probe")
    return MACRO_RESIDUAL


class NeuroGraphBackbone(V2Backbone):
    def __init__(self, width, heads, inner, n_max=6, n_init=4, feedback=True, homogeneous=False):
        if width <= 0 or width % 8 or heads <= 0 or width % heads or inner < width:
            raise ValueError("Require width aligned to 8 and heads, and inner >= width")
        self.macro_residual = MACRO_RESIDUAL
        super().__init__(width, heads, inner, n_max, n_init, feedback, homogeneous)
        self.heads, self.inner = heads, inner

        # Preserve v2's parameter initialization order. Every active column
        # reads from IN or the preceding column of its own stream.
        with torch.no_grad():
            for dst in range(n_init):
                src = n_max if dst < 2 else dst - 2
                for old_src, present in enumerate(self.edges[dst]):
                    if present and old_src != src:
                        self.edges[dst][old_src] = False
                        self.edge_admission[dst][old_src] = 0.
                        self.gain[dst, old_src].zero_()
                self.set_edge(src, dst, 1., 1.)
            self.invalidate()

    def _execute(self, x, state, reset):
        readout, next_state = super()._execute(x, state, reset)
        return (x + readout if self.macro_residual else readout), next_state

    @torch.no_grad()
    def export_static_dict(self):
        """Return all allocated graph weights and fixed-index topology as flat arrays.

        Arrays are C-order little-endian. Edges are indexed [destination, source].
        The last slot denotes IN as a source and OUT as a destination. Task
        encoders, heads and transient recurrent state live outside this export.
        """
        topology = self.export_topology()
        n = self.n_max
        arrays = {}

        def add(name, values, dtype):
            array = np.asarray(values, dtype=dtype)
            arrays[name] = dict(dtype=array.dtype.str, shape=list(array.shape), values=array.flatten())

        for name, parameter in self.named_parameters():
            add(name, parameter.detach().float().cpu().numpy(), "<f4")
        add("alive", self.alive, "u1")
        add("generation", self.generation, "<i8")
        add("column_admission", self.admission, "<f4")
        add("edge_mask", self.edges, "u1")
        add("edge_admission", self.edge_admission, "<f4")
        add("edge_apical_mask", [[on and d <= s < n for s, on in enumerate(row)]
                                for d, row in enumerate(self.edges)], "u1")
        add("column_kind", [1 if isinstance(c, DeltaColumn) else 2 if isinstance(c, GRUColumn) else 3
                            for c in self.columns], "u1")
        add("carry_offsets", self.offsets, "<i4")
        scheduled = topology["scheduled"]
        add("schedule", [*scheduled, *([-1] * (n - len(scheduled)))], "<i4")
        return dict(format="neurograph-static", version=1, byte_order="little",
                    width=self.width, inner=self.inner, heads=self.heads, capacity=n,
                    in_slot=n, out_slot=n, conv_taps=4, macro_residual=self.macro_residual,
                    allows_feedback=self.allow_feedback, topology=topology, arrays=arrays)

    def export_static_binary(self, path):
        """Write NGV3FP32, a LE uint32 manifest length, JSON, then 32-byte-aligned arrays.

        Manifest offsets are relative to the aligned payload start. All weight
        tensors use their native PyTorch dimension and gate order.
        """
        path = Path(path)
        manifest = self.export_static_dict()
        payload = bytearray()
        for info in manifest["arrays"].values():
            payload.extend(bytes(-len(payload) % 32))
            data = info.pop("values").tobytes()
            info.update(offset=len(payload), nbytes=len(data))
            payload.extend(data)
        header = json.dumps(manifest, separators=(",", ":"), allow_nan=False).encode("utf-8")
        prefix = struct.pack("<8sI", b"NGV3FP32", len(header)) + header
        path.write_bytes(prefix + bytes(-len(prefix) % 32) + payload)
        return path
