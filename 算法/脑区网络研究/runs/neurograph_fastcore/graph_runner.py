"""规范柱图的离线训练接入。"""
import torch

from runs.neurograph_v8.model import CanonicalColumn
from runs.neurograph_v85.model import NeuroGraphV85

from .fused_core import compiled_step, rms, weights


class FastCoreMixin:
    """在 v8 兼容图上加速有环组，沿用原图的状态和检查点格式。"""

    fastcore_enabled = True

    def _cyclic(self, group, members, basal, apical, external, scaled, previous, outputs,
                carry, reset, inputs, scale, raw):
        device = previous.device
        if (not self.fastcore_enabled or inputs is not None or not torch.is_grad_enabled()
                or device.type != "cuda" or previous.dtype != torch.float32
                or any(type(self.columns[d]) is not CanonicalColumn for d in group)):
            return super()._cyclic(group, members, basal, apical, external, scaled, previous,
                                   outputs, carry, reset, inputs, scale, raw)

        order = {d: i for i, d in enumerate(group)}
        rows = tuple(tuple(dict.fromkeys((*basal[d], *apical[d]))) for d in group)
        indices = tuple({s: order[s] if s in order else -1 - i for i, s in enumerate(row)}
                        for row in rows)
        b = tuple(tuple(idx[s] for s in basal[d]) for d, idx in zip(group, indices))
        a = tuple(tuple(idx[s] for s in apical[d]) for d, idx in zip(group, indices))
        geometry = tuple(self.columns[d].clip_inv_sq for d in group)
        signature = (device, previous.shape, reset is not None,
                     torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None,
                     tuple((self.columns[d].gru_active, self.columns[d].delta_active) for d in group))
        step = compiled_step(b, a, geometry, signature)
        state = tuple((carry[d][0], carry[d][1], carry[d][2].transpose(1, 2).contiguous())
                      for d in group)
        length = outputs[self.n_max].size(1)
        parameters, weight_tapes = zip(*(weights(self.columns[d], length, len(previous)) for d in group))
        past = {s: rms(previous[:, group[s]]) for d, row in enumerate(a) for s in row if s >= d}
        tapes = tuple({idx[s]: (scaled[d][s] if s in order else external[d][s])
                       .transpose(0, 1).contiguous().unbind(0) for s in row}
                      for d, idx, row in zip(group, indices, rows))
        cuts = (None,) * length if reset is None else reset.T.contiguous().unbind(0)
        scales = tuple(scale.get(d) for d in group)
        reads = []
        for t, cut in enumerate(cuts):
            routes = tuple({s: tape[t] for s, tape in row.items()} for row in tapes)
            projections = tuple(tuple(tape[t] for tape in row) for row in weight_tapes)
            y, state, past = step(routes, scales, None if cut is None else cut[:, None],
                                  state, past, parameters, projections)
            reads.append(y)
        for d, sequence, (hidden, memory, tail) in zip(group, zip(*reads), state):
            outputs[d] = torch.stack(sequence, 1)
            carry[d] = hidden, memory, tail.transpose(1, 2).contiguous()


class NeuroGraphFastCore(FastCoreMixin, NeuroGraphV85):
    """可以加载 NeuroGraph v8.5 检查点的规范柱图。"""
