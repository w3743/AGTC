"""Trainable PredDelta readout over a structured associative Delta-Rule bank."""
from pathlib import Path
import struct

import torch
from torch import nn
from torch.nn import functional as fn

from arch_select_v3_front import AXES

WIDTH = 61
SLOTS = 8
CLASSES = 16
COLS = 24


def shapes():
    return dict(route=(24, 32), drive=(24, WIDTH, 32), shift=(24, WIDTH),
                memory_read=(8, 16, WIDTH), track_read=(24, 6, WIDTH),
                skip=(22, 32), head=(19, 22), bias=(19,), payload=(16, 16),
                gate=(1, 32), threshold=(1,), track=(2, 4))


def exclusive_affine(decay, value):
    """Inclusive affine composition, shifted for read-before-write prediction."""
    before = value
    length = value.shape[1]
    stride = 1
    while stride < length:
        value = torch.cat((value[:, :stride], value[:, stride:] +
                           decay[:, stride:, :, None] * value[:, :-stride]), dim=1)
        decay = torch.cat((decay[:, :stride], decay[:, stride:]*decay[:, :-stride]), dim=1)
        stride *= 2
    return torch.cat((torch.zeros_like(before[:, :1]), value[:, :-1]), dim=1)


class PredDelta(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.ParameterDict()
        for name, shape in shapes().items():
            self.w[name] = nn.Parameter(torch.randn(shape) * (.45 / shape[-1]**.5))
        w = self.w
        with torch.no_grad():
            for name in ("gate", "bias", "threshold", "shift", "track"):
                w[name].zero_()
            w["bias"][18] = -2
            w["skip"].mul_(.17)
            # The payload coordinates have anonymous ordering. Query gradients
            # train the output mapping from the anonymous memory channels.
            w["payload"].copy_(4 * torch.eye(16))
            w["track"][0, 0] = .86
            w["track"][1, 1] = .89

    def forward(self, raw, z, quality, prediction, columns, bias):
        w = self.w
        address = z[..., :8].argmax(-1)
        select = fn.one_hot(address, SLOTS).to(z.dtype)
        adjusted = quality + .10 * fn.linear(z, w["gate"]).squeeze(-1).tanh()
        threshold = 2.79 + .10*w["threshold"][0].tanh()
        floor = torch.where(select.bool(), adjusted[..., None], -100.)
        best = floor.cummax(dim=1).values
        best = torch.cat((torch.full_like(best[:, :1], -100.), best[:, :-1]), dim=1)
        stored = (best*select).sum(-1)
        risk = prediction[..., 4]
        cut = torch.where(stored < -10., .85, (1-risk)*threshold + risk*(stored+.66))
        gate = ((adjusted-cut)*4).clamp(0, 1)
        value = fn.linear(z[..., 8:24], w["payload"]).softmax(-1)
        amount = select * gate[..., None]
        bank = exclusive_affine(1-amount, amount[..., None]*value[..., None, :])
        recall = (bank*select[..., None]).sum(-2)
        scores = fn.linear(z, w["route"][8:columns]) + bias[8:columns]
        wins = scores.topk(2, dim=-1)
        ids = torch.cat((address[..., None], wins.indices+8), dim=-1)
        hidden = (torch.matmul(w["drive"][ids], z[..., None, :, None]).squeeze(-1)
                  + w["shift"][ids]).tanh()
        memory = (w["memory_read"][address] @ hidden[..., :1, :].transpose(-1, -2)).squeeze(-1)
        track = (w["track_read"][ids[..., 1:]] @ hidden[..., 1:, :, None]).squeeze(-1)
        track = (wins.values.softmax(-1)[..., None]*track).sum(-2)
        residual = .12 * (torch.cat((memory, track), dim=-1) + fn.linear(raw, w["skip"])).tanh()
        feature = residual + fn.pad(recall, (0, 6)) + fn.pad(prediction[..., :4], (16, 2))
        output = fn.linear(feature, w["head"], w["bias"])
        return output + fn.pad(fn.linear(feature[..., 16:20], w["track"]), (16, 1))


def export(model, path):
    with Path(path).open("wb") as out:
        out.write(struct.pack("<8sI", b"ARCHSEL3", 3))
        out.write(AXES.astype("<f4", copy=False).tobytes())
        for name in shapes():
            weight = model.w[name].detach().cpu().numpy().astype("<f4", copy=False)
            out.write(weight.tobytes())


def mac_terms(columns):
    from arch_select_v2_model import mac_terms as legacy_terms

    return {
        3: {"calibrated_sensor_projection": 32*32, "coherence_and_predictor": 16+32+16+8,
            "address_cancellation": 64, "router": (columns-8)*32, "active_columns": 3*32*WIDTH,
            "typed_readout": (16+2*6)*WIDTH, "learned_payload": 16*16,
            "gate": 32, "group_delta_rule": 16, "input_skip": 22*32,
            "head": 19*22, "predictive_readout": 8, "tracking_mix": 2*6},
        **{kind: legacy_terms(kind, columns if kind == 0 else 16) for kind in (0, 4, 5, 6, 7)}
    }
