"""FP32 PyTorch training backbone and weights shared with the native stream runner."""
from dataclasses import dataclass
from pathlib import Path
import struct

import torch
from torch import nn
from torch.nn import functional as fn

from arch_select_v1_tasks import INPUT, OUTPUT

NAMES = ("C1_DevGrow_Vector", "C2_PredCode_FreeTopo", "C3_FastWeight_DeltaCols",
         "C4_SynaptoGen_Hybrid", "B1_StaticSparse", "B2_BlindGated_MambaSSM",
         "B3_CausalTransformer")
FEATURE, COLS, WIDTH, TOP, ASSOC = 22, 24, 48, 3, 16
SSM, ORDER, MODEL, WINDOW, FF, HEADS = 44, 10, 28, 32, 44, 2
ONLINE_RATES = (0.075, 0.14, 0.045)


def mac_terms(kind, columns=16):
    """Dot, fused-style linear accumulation, RMS dot and rank-one update terms.

    Scalar multiplications, divisions, transcendental functions, comparisons,
    elementwise copies and sorting are measured in latency, separately from MACs.
    These counts include state updates intrinsic to inference and the common head.
    """
    terms = {"input_skip": INPUT * FEATURE, "common_head": FEATURE * OUTPUT}
    if kind < 5:
        delta, predictive = kind in (2, 3), kind in (1, 3)
        terms.update(router=(INPUT + (3 if predictive else (0 if kind == 4 else 2))) * columns + TOP,
                     active_input=TOP * INPUT * WIDTH,
                     leaky_state_and_rms=TOP * 2 * WIDTH,
                     read_projection=TOP * (24 if delta else WIDTH) * FEATURE,
                     pool=TOP * FEATURE)
        if predictive:
            terms["predictor"] = 3 * INPUT
        if delta:
            terms["delta_recall_and_write"] = TOP * (2 * ASSOC**2 + ASSOC)
        if kind == 3:
            # Three active new destinations with two existing sources each.
            terms["synapse_upper_bound"] = 2 * min(TOP, columns - 16)
    elif kind == 5:
        terms.update(selective_projection=INPUT * (3 * SSM + 2 * ORDER),
                     causal_depthwise=3 * SSM, zoh_state_and_recall=2 * SSM * ORDER,
                     residual=SSM, ssm_output=SSM**2 + SSM * FEATURE)
    else:
        terms.update(embedding=INPUT * MODEL, rms=3 * MODEL, qkv_and_output=4 * MODEL**2,
                     qk_and_av=2 * MODEL * WINDOW, ff=2 * MODEL * FF, feature=MODEL * FEATURE)
    return terms


def weight_shapes(kind):
    weights = {"skip": (FEATURE, INPUT), "head": (OUTPUT, FEATURE), "bias": (OUTPUT,)}
    if kind < 5:
        weights.update(router=(COLS, INPUT), drive=(COLS, WIDTH, INPUT),
                       shift=(COLS, WIDTH), leak=(COLS, WIDTH),
                       read=(COLS, FEATURE, 24 if kind in (2, 3) else WIDTH))
        if kind in (2, 3):
            weights.update(retention=(COLS,), plasticity=(COLS,))
        if kind in (1, 3):
            weights.update(reliability=(INPUT,), predictor=(INPUT,))
    elif kind == 5:
        weights.update(select=(3 * SSM + 2 * ORDER, INPUT), select_bias=(3 * SSM + 2 * ORDER,),
                       pole=(SSM, ORDER), conv=(SSM, 3), direct=(SSM,),
                       ssm_mix=(SSM, SSM), ssm_read=(FEATURE, SSM))
    else:
        weights.update(embed=(MODEL, INPUT), qkv=(3 * MODEL, MODEL), relative=(HEADS, WINDOW),
                       attention_out=(MODEL, MODEL), ff_up=(FF, MODEL), ff_down=(MODEL, FF),
                       tf_read=(FEATURE, MODEL))
    return weights


@dataclass
class Step:
    output: torch.Tensor
    feature: torch.Tensor
    state: tuple
    regularizer: torch.Tensor | None = None
    indices: torch.Tensor | None = None


def rms(x):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-4)


def mv(weights, x):
    return (weights @ x.unsqueeze(-1)).squeeze(-1)


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.sparse = kind < 5
        self.delta = kind in (2, 3)
        self.predictive = kind in (1, 3)
        self.w = nn.ParameterDict()
        for name, shape in weight_shapes(kind).items():
            value = torch.randn(shape) * (0.65 / shape[-1]**0.5)
            self.w[name] = nn.Parameter(value)
        w = self.w
        with torch.no_grad():
            w["bias"].zero_()
            w["bias"][18] = -2.0
            w["skip"].mul_(0.35)
            if self.sparse:
                w["router"].mul_(2)
                w["shift"].zero_()
                # A spectrum of available write/decay time constants per column.
                w["leak"].copy_(torch.linspace(-0.6, 4.5, WIDTH).expand(COLS, -1))
                if self.delta:
                    w["retention"].fill_(6.0)
                    w["plasticity"].fill_(-0.5)
                if self.predictive:
                    w["predictor"].fill_(-2.4)
                    w["reliability"].fill_(1.6)
                if kind == 4:
                    w["router"].requires_grad_(False)
            elif kind == 5:
                w["select_bias"].zero_()
                w["select_bias"][2 * SSM:3 * SSM] = -2.6
                w["conv"].mul_(0.25)
                w["conv"][:, 0] += 1
                w["direct"].fill_(0.8)
                w["pole"].copy_(torch.linspace(-2, 2, ORDER).expand(SSM, -1))
            else:
                w["relative"].copy_(torch.linspace(0, -1, WINDOW).expand(HEADS, -1))

    def initial(self, batch):
        def zeros(*dims):
            return self.w["head"].new_zeros(batch, *dims)

        if self.sparse:
            # (h, S, predictor, score inertia, load average)
            return zeros(COLS, WIDTH), zeros(COLS, ASSOC, ASSOC), zeros(INPUT), zeros(COLS), zeros(COLS)
        if self.kind == 5:
            return zeros(SSM, ORDER), zeros(SSM), zeros(SSM)
        return zeros(WINDOW, MODEL), zeros(WINDOW, MODEL)

    def prepare(self):
        w = self.w
        if self.sparse:
            leak = w["leak"].sigmoid()
            retention = w["retention"].sigmoid() if self.delta else None
            predictor = w["predictor"].sigmoid() if self.predictive else None
            return leak, retention, predictor
        if self.kind == 5:
            return 0.035 + fn.softplus(w["pole"])
        return None

    def step(self, x, state, prepared, columns=16, bias=None, lesion=None, edges=None,
             training_terms=False):
        indices = None
        if self.sparse:
            feature, state, reg, indices = self._columns(
                x, state, prepared, columns, bias, lesion, edges, training_terms)
        elif self.kind == 5:
            feature, state = self._ssm(x, state, prepared)
            reg = None
        else:
            feature, state = self._attention(x, state)
            reg = None
        if not self.sparse:
            feature = feature + fn.linear(x, self.w["skip"])
        return Step(fn.linear(feature, self.w["head"], self.w["bias"]), feature, state, reg, indices)

    def _columns(self, x, state, prepared, columns, bias, lesion, edges, training_terms):
        w = self.w
        h, memory, forecast, previous, load = state
        leak, retention, forecast_rate = prepared
        raw = x
        if self.predictive:
            surprise = torch.tanh((x - forecast) / 1.25)
            confidence = torch.sigmoid(w["reliability"] - 2.8 * surprise.abs())
            raw = forecast + confidence * (x - forecast)
            forecast = forecast + forecast_rate * (confidence * surprise)
            routing_input = raw + 0.20 * surprise
        else:
            routing_input = raw
        score = fn.linear(routing_input, w["router"][:columns])
        if self.predictive:
            score = previous[:, :columns] + 0.55 * (score - previous[:, :columns])
            previous = fn.pad(score, (0, COLS - columns))
        if self.kind != 4:
            score = score - 1.2 * (load[:, :columns] - TOP / columns)
        if bias is not None:
            score = score + bias
        if self.training:
            top_score, indices = score.topk(TOP, dim=-1)
        else:
            indices = torch.argsort(score, descending=True, stable=True)[:, :TOP]
            top_score = score.gather(1, indices)
        alpha = top_score.softmax(dim=-1)
        use = torch.zeros_like(load).scatter(1, indices, 1.0)
        if self.kind != 4:
            load = load + 0.025 * (use - load)
        rows = torch.arange(len(x), device=x.device)[:, None]
        old_h = h[rows, indices]
        drive = mv(w["drive"][indices], raw[:, None, :]) + w["shift"][indices]
        if edges is not None:
            sources, strength = edges
            contribution = (h[rows[:, :, None], sources[indices], 0] * strength[indices]).sum(dim=-1)
            drive = drive + fn.pad(contribution[..., None].expand(-1, -1, 8), (0, WIDTH - 8))
        p = torch.tanh(drive)
        tau = leak[indices]
        next_h = old_h + (1 - tau) * (p - old_h)
        read = rms(next_h)
        if self.delta:
            key = p[..., :ASSOC]
            key = key * (0.82 * torch.rsqrt(key.square().sum(dim=-1, keepdim=True) + 0.05))
            value = p[..., -ASSOC:]
            selected = memory[rows, indices]
            recall = mv(selected, key)
            beta = torch.sigmoid(w["plasticity"][indices] + 3.0 * p[..., ASSOC])
            innovation = beta[..., None] * (value - recall)
            updated = retention[indices][..., None, None] * selected + innovation[..., :, None] * key[..., None, :]
            memory = memory.index_put((rows.expand_as(indices), indices), updated)
            read = torch.cat((read[..., :8], recall), dim=-1)
        projected = mv(w["read"][indices], read)
        if lesion is not None:
            keep = (~lesion[indices])[..., None]
            projected = projected * keep
        h = h.index_put((rows.expand_as(indices), indices), next_h)
        feature = (alpha[..., None] * projected).sum(dim=1) + fn.linear(raw, w["skip"])
        reg = None
        if training_terms and self.kind != 4:
            assignment = score.softmax(dim=-1)
            marginal = assignment.mean(dim=0)
            # Minimize H(column|input)-H(column) for selective, diverse routing.
            reg = (marginal * (marginal + 1e-8).log()).sum()
            reg = reg - (assignment * (assignment + 1e-8).log()).sum(dim=-1).mean()
        return feature, (h, memory, forecast, previous, load), reg, indices

    def _ssm(self, x, state, pole):
        w = self.w
        memory, old1, old2 = state
        u, gate, dt, b, c = fn.linear(x, w["select"], w["select_bias"]).split(
            [SSM, SSM, SSM, ORDER, ORDER], dim=-1)
        drive = fn.silu(w["conv"][:, 0] * u + w["conv"][:, 1] * old1 + w["conv"][:, 2] * old2)
        decay_arg = -fn.softplus(dt)[..., None] * pole
        delta = torch.expm1(decay_arg)
        zoh = -delta / pole
        memory = (1 + delta) * memory + zoh * drive[..., None] * b[:, None, :]
        read = ((memory * c[:, None, :]).sum(dim=-1) + w["direct"] * drive) * fn.silu(gate)
        feature = fn.linear(torch.tanh(fn.linear(read, w["ssm_mix"])), w["ssm_read"])
        return feature, (memory, u, old1)

    def _attention(self, x, state):
        w = self.w
        hidden = fn.linear(x, w["embed"])
        q, k, v = fn.linear(rms(hidden), w["qkv"]).chunk(3, dim=-1)
        keys = torch.cat((k[:, None], state[0][:, :-1]), dim=1)
        values = torch.cat((v[:, None], state[1][:, :-1]), dim=1)
        depth = MODEL // HEADS
        keys_heads = keys.reshape(-1, WINDOW, HEADS, depth).transpose(1, 2)
        values_heads = values.reshape(-1, WINDOW, HEADS, depth).transpose(1, 2)
        query = q.reshape(-1, HEADS, depth, 1)
        logits = (keys_heads @ query).squeeze(-1) * depth**-0.5 + w["relative"]
        attended = (logits.softmax(dim=-1).unsqueeze(-2) @ values_heads).reshape(-1, MODEL)
        hidden = hidden + fn.linear(attended, w["attention_out"])
        hidden = hidden + fn.linear(fn.silu(fn.linear(rms(hidden), w["ff_up"])), w["ff_down"])
        return fn.linear(rms(hidden), w["tf_read"]), (keys, values)

    def forward(self, x, columns=16, bias=None):
        state = self.initial(x.shape[0])
        prepared = self.prepare()
        outputs, penalties = [], []

        for xt in x.unbind(1):
            result = self.step(xt, state, prepared, columns, bias, training_terms=True)
            state = result.state
            outputs.append(result.output)
            if result.regularizer is not None:
                penalties.append(result.regularizer)
        penalty = torch.stack(penalties).mean() if penalties else x.new_zeros(())
        return torch.stack(outputs, dim=1), penalty


def export_ftbin(model, path):
    with Path(path).open("wb") as out:
        out.write(struct.pack("<8sI", b"ARCHSEL1", model.kind))
        for name in weight_shapes(model.kind):
            value = model.w[name].detach().cpu().numpy().astype("<f4", copy=False)
            out.write(value.tobytes(order="C"))

