"""Canonical little-endian FP32 export and native parity fixture generation."""

import struct
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from freetopo_core_v1_model import CAPACITY, WIDTH, CausalTransformer, FreeTopoCore, MambaSSM


def write_bin(path, magic, header, blocks):
    path = Path(path)
    staged = path.with_name(path.name + '.tmp')
    with staged.open('wb') as file:
        file.write(magic)
        file.write(struct.pack('<' + 'I' * len(header), *header))
        for values, dtype in blocks:
            if torch.is_tensor(values):
                values = values.detach().cpu().numpy()
            file.write(np.asarray(values, dtype=dtype, order='C').tobytes())
    staged.replace(path)


@torch.no_grad()
def export(model, path):
    """Export the evaluated checkpoint. Inactive routes/read slots stay padded."""
    core = isinstance(model, FreeTopoCore)
    stage, columns = (model.stage, model.columns) if core else (0, 0)
    acts = '<f4'
    nums = '<u4'
    blocks = [(model.gate_linear, acts), (model.threshold, acts), (model.fast.poles, acts)]

    def layer(module):
        blocks.extend(((module.weight, acts), (module.bias, acts)))

    for module in (model.fast.p1, model.fast.p2, model.fast.p3):
        layer(module)
    blocks.extend(((model.memory_weight, acts), (model.memory_bias, acts)))
    if core:
        mask = model.mask[:columns].cpu().numpy()
        edge = model.edge.detach().cpu().numpy()[:columns]
        offsets = np.concatenate(([0], np.cumsum(mask.reshape(columns * WIDTH, WIDTH).sum(axis=1))))
        indices = np.where(mask)[-1]
        blocks.extend(((F.normalize(model.proto, dim=-1), acts), (model.group, nums),
                       (model.cross_read(), acts), (model.input_weight[:columns], acts),
                       (model.input_bias[:columns], acts), (offsets, nums), (indices, nums), (edge[mask], acts)))
        if len(indices) > CAPACITY * WIDTH ** 2:
            raise ValueError('edge capacity exceeded')
    elif isinstance(model, MambaSSM):
        layer(model.drive)
        layer(model.output)
        blocks.append((model.log_rate.clamp(-4., 1.).exp(), acts))
    elif isinstance(model, CausalTransformer):
        layer(model.kv)
        blocks.extend(((model.prompt, acts), (model.recency, acts)))
        layer(model.projection)
    else:
        raise TypeError(type(model))
    write_bin(path, b'FTCORE1\x00', (1, model.kind, stage, columns, int(model.fast.fast_skip)), blocks)


@torch.no_grad()
def fixture(model, batch, path):
    """Use the CPU PyTorch FP32 graph as reference, with labels for timing strata."""
    model.eval()
    logits, physical, meta = model(batch.x, batch.query, batch.control)
    write_bin(path, b'FTCASE1\x00', (1, *batch.x.shape[:2], batch.query.size(1)), (
        (batch.x, '<f4'), (batch.query, '<u4'), (batch.control, '<u4'), (logits, '<f4'),
        (physical, '<f4'), (meta['active'], 'u1'), (batch.arrivals >= 0, 'u1'),
    ))
