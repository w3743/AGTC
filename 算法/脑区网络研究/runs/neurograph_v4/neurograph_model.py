"""Fixed-capacity offline graph with separate synapse compartment and timing."""
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch

RUNS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUNS))
from neurograph_v3.neurograph_model import (
    DeltaColumn, GRUColumn, NeuroGraphBackbone as V3Backbone, NeuroGraphPolicy,
    V2Backbone, components, delta, macro_residual_decision, match_budget, normalized,
)


class NeuroGraphBackbone(V3Backbone):
    def __init__(self, width, heads, inner, n_max=6, n_init=4, feedback=True, homogeneous=False,
                 *, cross_stream=True):
        if inner % 8:
            raise ValueError("FFN width must be divisible by eight")
        self.cross_stream = cross_stream
        super().__init__(width, heads, inner, n_max, n_init, feedback, homogeneous)

    def is_modulatory(self, src, dst):
        n = self.n_max
        if src == n or dst == n:
            return False
        return src >= dst or (
            self.cross_stream and type(self.columns[src]) is not type(self.columns[dst])
        )

    def plan(self, device):
        if device not in self._plan:
            admission, nodes, incoming, groups = self._structure()
            n = self.n_max
            basal = tuple(tuple(s for s in row if not self.is_modulatory(s, d)) for d, row in enumerate(incoming))
            apical = tuple(tuple(s for s in row if self.is_modulatory(s, d)) for d, row in enumerate(incoming))
            with torch.inference_mode(False), torch.no_grad():
                values = torch.tensor(admission, device=device)
                logs = values.clamp_min(1e-30).log()
                generation = torch.tensor(self.generation, dtype=torch.int64, device=device)
                # Routing competitors remain on the simplex even if an exact
                # zero gain allows sparse inference to skip their products.
                basal_mask = torch.tensor([[not self.is_modulatory(s, d) for s in range(n + 1)]
                                           for d in range(n + 1)], device=device)
                basal_enabled = (values > 0) & basal_mask
                apical_rows = [d for d, row in enumerate(admission)
                               if any(a > 0 and self.is_modulatory(s, d) for s, a in enumerate(row))]
                basal_ids = basal_mask.flatten().nonzero().flatten()
                apical_plan = None
                if apical_rows:
                    rows = torch.tensor(apical_rows, device=device)
                    enabled = ((values > 0) & ~basal_mask).index_select(0, rows)
                    pairs = enabled.nonzero()
                    apical_ids = rows[pairs[:, 0]] * (n + 1) + pairs[:, 1]
                    packed_ids = pairs[:, 0] * (n + 1) + pairs[:, 1]
                    apical_plan = rows, enabled, apical_ids, packed_ids
                routing = basal_enabled, basal_ids, apical_plan
                self._plan[device] = values, logs, generation, nodes, incoming, groups, basal, apical, routing
        return self._plan[device]

    def _execute(self, x, state, reset):
        n = self.n_max
        plan = self.plan(x.device)
        admission, _, generation, nodes, edges, groups, basal, apical, _ = plan
        carry, previous = self._old(x, state, plan)
        watching = self.training and self.watch and torch.is_grad_enabled()
        inputs = [[] for _ in range(n)] if watching else None
        raw = [[] for _ in range(n)] if watching else None
        source = normalized(x)
        weights = self._routes(source, plan)
        if self._sparse is not None and x.device.type == "cpu":
            support = weights.detach().ne(0).any(dim=(0, 1)).tolist()
            edges, basal, apical = (tuple(tuple(s for s in row if support[d][s]) for d, row in enumerate(rows))
                                     for rows in (edges, basal, apical))
        scaled = [{s: (weights[:, :, d, s] * admission[d, s])[..., None] * self.gain[d, s]
                   for s in row} for d, row in enumerate(edges)]
        outputs = {n: source}
        scale = {d: self.apical_scale[d].tanh() for d in nodes if apical[d]}
        if x.size(1) == 1:
            old = previous if reset is None or not scale else previous.masked_fill(reset[..., None], 0)
            for d in nodes:
                u = self._mix(d, [outputs[s] * scaled[d][s] for s in basal[d]],
                              [(old[:, s:s + 1] if s >= d else outputs[s]) * scaled[d][s]
                               for s in apical[d]], source, scale, raw)
                outputs[d] = self._column(d, u, carry, reset, inputs)
        else:
            spans = self._gru_spans(x, reset, groups)
            delayed = {}
            for group, cyclic in groups:
                members = set(group)
                external = {}
                for d in group:
                    terms = {}
                    for s in edges[d]:
                        if s in members:
                            continue
                        value = outputs[s]
                        if d <= s < n:
                            if s not in delayed:
                                delayed[s] = self._delay(value, previous[:, s], reset)
                            value = delayed[s]
                        terms[s] = value * scaled[d][s]
                    external[d] = terms
                if not cyclic:
                    d = group[0]
                    u = self._mix(d, [external[d][s] for s in basal[d]], [external[d][s] for s in apical[d]],
                                  source, scale, raw)
                    outputs[d] = self._column(d, u, carry, reset, inputs, spans)
                    continue
                self._cyclic(group, members, basal, apical, external, scaled, previous, outputs,
                             carry, reset, inputs, scale, raw)
        result = self._sum((outputs[s] * scaled[n][s] for s in edges[n]), source)
        last = torch.stack([outputs[d][:, -1] if d in outputs else previous[:, d] for d in range(n)], 1)
        if watching:
            if not result.requires_grad:
                result.requires_grad_()
            result.retain_grad()
            self.observations.append((inputs, outputs, weights, result, previous, reset, raw))
        return result, tuple(part for slot in carry for part in slot) + (last, generation.expand(len(x), -1))

    def _cyclic(self, group, members, basal, apical, external, scaled, previous, outputs,
                carry, reset, inputs, scale, raw):
        past = {d: previous[:, d:d + 1] for d in group}
        reads = {d: [] for d in group}
        internal = {d: {s: value.split(1, dim=1) for s, value in scaled[d].items() if s in members}
                    for d in group}
        external = {d: {s: value.split(1, dim=1) for s, value in external[d].items()} for d in group}
        length = outputs[self.n_max].size(1)
        cuts = (None,) * length if reset is None else reset.split(1, dim=1)
        delayed = {s for d in group for s in apical[d] if d <= s and s in members}
        for t, cut in enumerate(cuts):
            old = past if cut is None else {s: past[s].masked_fill(cut[..., None], 0) for s in delayed}
            current = {}
            for d in group:
                basal_terms = [current[s] * internal[d][s][t] if s in members else external[d][s][t]
                               for s in basal[d]]
                apical_terms = [(old[s] if d <= s else current[s]) * internal[d][s][t]
                                if s in members else external[d][s][t] for s in apical[d]]
                u = self._mix(d, basal_terms, apical_terms, past[d], scale, raw)
                current[d] = self._column(d, u, carry, cut, inputs)
                reads[d].append(current[d])
            past = current
        outputs.update({d: torch.cat(reads[d], 1) for d in group})

    def export_topology(self):
        topology = super().export_topology()
        for edge in topology["edges"]:
            if edge["delay"]:
                edge["compartment"] = "apical_delayed"
            elif self.is_modulatory(edge["src"], edge["dst"]):
                edge["compartment"] = "modulatory_cross_stream"
            else:
                edge["compartment"] = "basal"
        return topology

    def cost(self):
        cost = super().cost()
        admitted, nodes, incoming, _ = self._structure()
        n = self.n_max
        basal_scores = sum(not self.is_modulatory(s, d) for d in range(n + 1) for s in range(n + 1))
        mod_scores = sum(a > 0 and self.is_modulatory(s, d)
                         for d, row in enumerate(admitted) for s, a in enumerate(row))
        old_scores = n * (n + 3) // 2 + 1 + sum(a > 0 for d, row in enumerate(admitted[:n]) for a in row[d:n])
        mod_columns = sum(any(self.is_modulatory(s, d) for s in incoming[d]) for d in nodes)
        delta_macs = 4 * (basal_scores + mod_scores - old_scores)
        cost["routing_macs"] += delta_macs
        cost["macs"] += delta_macs
        cost["active_parameters"] += mod_columns - cost["apical_columns"]
        cost["modulatory_columns"] = mod_columns
        return cost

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
        add("edge_basal_mask", [[on and not self.is_modulatory(s, d) for s, on in enumerate(row)]
                                for d, row in enumerate(self.edges)], "u1")
        add("edge_cross_stream_mask", [[on and self.is_modulatory(s, d) and s < d for s, on in enumerate(row)]
                                       for d, row in enumerate(self.edges)], "u1")
        add("column_kind", [1 if isinstance(c, DeltaColumn) else 2 if isinstance(c, GRUColumn) else 3
                            for c in self.columns], "u1")
        add("carry_offsets", self.offsets, "<i4")
        scheduled = topology["scheduled"]
        add("schedule", [*scheduled, *([-1] * (n - len(scheduled)))], "<i4")
        return dict(format="neurograph-static", version=1, byte_order="little", alignment=64,
                    width=self.width, inner=self.inner, heads=self.heads, capacity=n,
                    in_slot=n, out_slot=n, conv_taps=4, macro_residual=self.macro_residual,
                    allows_feedback=self.allow_feedback, cross_stream_modulation=self.cross_stream,
                    topology=topology, arrays=arrays)

    def export_static_binary(self, path):
        """Write NGV4FP32, a LE uint32 manifest length, JSON, then 64-byte-aligned arrays.

        Manifest offsets are relative to the aligned payload start. All weight
        tensors use their native PyTorch dimension and gate order.
        """
        path = Path(path)
        manifest = self.export_static_dict()
        payload = bytearray()
        for info in manifest["arrays"].values():
            payload.extend(bytes(-len(payload) % 64))
            data = info.pop("values").tobytes()
            info.update(offset=len(payload), nbytes=len(data))
            payload.extend(data)
        header = json.dumps(manifest, separators=(",", ":"), allow_nan=False).encode("utf-8")
        prefix = struct.pack("<8sI", b"NGV4FP32", len(header)) + header
        path.write_bytes(prefix + bytes(-len(prefix) % 64) + payload)
        return path
