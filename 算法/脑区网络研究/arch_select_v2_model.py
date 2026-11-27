"""Stage-0 PyTorch models and the shared v2 checkpoint layout."""
from dataclasses import dataclass
from pathlib import Path
import struct

import torch
from torch import nn
from torch.nn import functional as fn

from arch_select_v2_tasks import INPUT, OUTPUT

NAMES = {0: "C1_DevGrow_Vector", 3: "PredDelta_FreeTopo", 4: "B1_StaticSparse",
         5: "B2_BlindGated_MambaSSM", 6: "B3_CausalTransformer", 7: "B3_LongWin_512"}
KINDS, REF = (3, 0, 4, 5, 6), 7
FEATURE, COLS, WIDTH, PWIDTH, TOP, ASSOC = 22, 24, 50, 34, 3, 16
SSM, ORDER, MODEL, WINDOW, LONG_WINDOW, FF, HEADS = 46, 10, 28, 32, 512, 48, 2
ONLINE_RATES = (0.075, 0.14, 0.045)
WRITE_SLOPE = 0.50


def mac_terms(kind, columns=16):
    """MACs for the active inference path, independent of learner overhead."""
    terms = {"input_skip": INPUT * FEATURE, "common_head": FEATURE * OUTPUT}
    if kind < 5:
        width = PWIDTH if kind == 3 else WIDTH
        terms.update(router=(INPUT + (0 if kind == 4 else 2)) * columns + TOP,
                     active_input=TOP * INPUT * width,
                     leaky_state_and_rms=TOP * 2 * width,
                     read_projection=TOP * width * FEATURE,
                     pool=TOP * FEATURE)
        if kind == 3:
            terms.update(predictor=4 * INPUT, sensory_projections=(24 + 1) * INPUT,
                         event_statistics=17, delta_recall_and_write=TOP * (2 * ASSOC**2 + ASSOC),
                         associative_pool=3 * TOP * 16)
    elif kind == 5:
        terms.update(selective_projection=INPUT * (3 * SSM + 2 * ORDER),
                     causal_depthwise=3 * SSM, zoh_state_and_recall=2 * SSM * ORDER,
                     residual=SSM, ssm_output=SSM**2 + SSM * FEATURE)
    else:
        window = LONG_WINDOW if kind == REF else WINDOW
        terms.update(embedding=INPUT * MODEL, rms=3 * MODEL, qkv_and_output=4 * MODEL**2,
                     qk_and_av=2 * MODEL * window, logit_affine=HEADS * window,
                     ff=2 * MODEL * FF, feature=MODEL * FEATURE)
    return terms


def weight_shapes(kind):
    weights = {"skip": (FEATURE, INPUT), "head": (OUTPUT, FEATURE), "bias": (OUTPUT,)}
    if kind < 5:
        width = PWIDTH if kind == 3 else WIDTH
        weights.update(router=(COLS, INPUT), drive=(COLS, width, INPUT),
                       shift=(COLS, width), leak=(COLS, width), read=(COLS, FEATURE, width))
        if kind == 3:
            weights.update(reliability=(INPUT,), predictor=(INPUT,), innovation=(INPUT,),
                           decode=(24, INPUT), decode_bias=(24,), event=(INPUT,), event_coef=(4,),
                           event_threshold=(1,), plasticity=(COLS,), memory_diag=(COLS, 16))
    elif kind == 5:
        weights.update(select=(3 * SSM + 2 * ORDER, INPUT), select_bias=(3 * SSM + 2 * ORDER,),
                       pole=(SSM, ORDER), conv=(SSM, 3), direct=(SSM,),
                       ssm_mix=(SSM, SSM), ssm_read=(FEATURE, SSM))
    else:
        size = LONG_WINDOW if kind == REF else WINDOW
        weights.update(embed=(MODEL, INPUT), qkv=(3 * MODEL, MODEL), relative=(HEADS, size),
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


def descriptor(x, surprise, w):
    raw = x + w["innovation"] * surprise
    key, values = fn.linear(raw, w["decode"], w["decode_bias"]).split((8, 16), dim=-1)
    peaks = values.topk(2, dim=-1).values
    event = (raw * w["event"]).sum(dim=-1)
    event = event + w["event_coef"][0] + w["event_coef"][1] * peaks[..., 0]
    event = event + w["event_coef"][2] * (peaks[..., 0] - peaks[..., 1])
    event = event + w["event_coef"][3] * values.square().sum(dim=-1)
    return key, values, event


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.sparse = kind < 5
        self.predictive = kind == 3
        self.width = PWIDTH if self.predictive else WIDTH
        self.window = LONG_WINDOW if kind == REF else WINDOW
        self.w = nn.ParameterDict()
        for name, shape in weight_shapes(kind).items():
            self.w[name] = nn.Parameter(torch.randn(shape) * (0.65 / shape[-1]**0.5))
        if self.predictive:
            code = [[.25 if (key & bit).bit_count() % 2 == 0 else -.25
                     for bit in range(ASSOC)] for key in range(8)]
            self.register_buffer("key_basis", torch.tensor(code), persistent=False)
            self.register_buffer("association_mix", torch.tensor([.80, .10, .10]),
                                 persistent=False)
        w = self.w
        with torch.no_grad():
            w["bias"].zero_()
            w["bias"][18] = -2.0
            w["skip"].mul_(0.35)
            if self.sparse:
                w["router"].mul_(2)
                w["shift"].zero_()
                w["leak"].copy_(torch.linspace(-0.6, 4.5, self.width).expand(COLS, -1))
                if self.predictive:
                    w["predictor"].fill_(-2.4)
                    w["reliability"].fill_(1.6)
                    w["innovation"].fill_(0.15)
                    w["plasticity"].fill_(1.0)
                    w["memory_diag"].fill_(1.0)
                    w["event_coef"].copy_(torch.tensor([-1.5, 1.0, 0.5, -0.04]))
                    w["event_threshold"].fill_(3.0)
                    w["head"][:16, :16] += 5 * torch.eye(16)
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
                w["relative"].copy_(torch.linspace(0, -1, self.window).expand(HEADS, -1))

    def initial(self, batch):
        def zeros(*dims):
            return self.w["head"].new_zeros(batch, *dims)

        if self.sparse:
            memory = zeros(COLS, ASSOC, ASSOC) if self.predictive else None
            return zeros(COLS, self.width), memory, zeros(INPUT), zeros(COLS), zeros(COLS)
        if self.kind == 5:
            return zeros(SSM, ORDER), zeros(SSM), zeros(SSM)
        return zeros(self.window, MODEL), zeros(self.window, MODEL)

    def prepare(self):
        if self.sparse:
            leak = self.w["leak"].sigmoid()
            if self.predictive:
                return .05 + .90 * leak, self.w["predictor"].sigmoid()
            return leak, None
        if self.kind == 5:
            return 0.035 + fn.softplus(self.w["pole"])
        return None

    def sensors(self, x, forecast, rate):
        """A shared forecast supplies effective input and unsmoothed descriptors."""
        w = self.w
        difference = x - forecast
        surprise = torch.tanh(difference / 1.25)
        confidence = torch.sigmoid(w["reliability"] - 2.8 * surprise.abs())
        effective = forecast + confidence * difference
        forecast = forecast + rate * (confidence * surprise)
        key, values, event = descriptor(x, surprise, w)
        return effective, forecast, surprise, key, values, event

    def step(self, x, state, prepared, columns=16, bias=None, lesion=None, edges=None,
             training_terms=False, route_mask=None, group=0):
        indices = None
        if self.sparse:
            feature, state, reg, indices = self._columns(
                x, state, prepared, columns, bias, lesion, training_terms, route_mask, group)
        elif self.kind == 5:
            feature, state = self._ssm(x, state, prepared)
            reg = None
        else:
            feature, state = self._attention(x, state)
            reg = None
        if not self.sparse:
            feature = feature + fn.linear(x, self.w["skip"])
        return Step(fn.linear(feature, self.w["head"], self.w["bias"]), feature, state, reg, indices)

    def _columns(self, x, state, prepared, columns, bias, lesion, training_terms, route_mask, group):
        w = self.w
        h, memory, forecast, previous, load = state
        leak, rate = prepared
        raw = x
        if self.predictive:
            raw, forecast, surprise, key_logits, value_logits, event = self.sensors(x, forecast, rate)
            key_index = key_logits.argmax(dim=-1)
            key = self.key_basis[key_index]
            value = value_logits.softmax(dim=-1)
            gate = ((event - w["event_threshold"][0]) * WRITE_SLOPE).clamp(0, 1)
            routing_input = raw + 0.20 * surprise
        else:
            routing_input = raw
        score = fn.linear(routing_input, w["router"][:columns])
        if self.kind != 4:
            score = previous[:, :columns] + 0.55 * (score - previous[:, :columns])
            previous = fn.pad(score, (0, COLS - columns))
            visible = columns if route_mask is None else int(route_mask.sum())
            score = score - 1.2 * (load[:, :columns] - TOP / visible)
        if bias is not None:
            score = score + bias
        if route_mask is not None:
            score = score.masked_fill(~route_mask, -torch.inf)
        ranked = score
        if self.predictive:
            # One content-addressed winner supplies a stable location while the other
            # winners, and all mixture weights, remain adaptively routed.
            anchor = key_index if group == 0 else 16 + (group - 1)*4 + key_index % 4
            ranked = score.clone().scatter(1, anchor[:, None], torch.inf)
        if self.training:
            indices = ranked.topk(TOP, dim=-1).indices
        else:
            indices = torch.argsort(ranked, descending=True, stable=True)[:, :TOP]
        alpha = score.gather(1, indices).softmax(dim=-1)
        if self.kind != 4:
            use = torch.zeros_like(load).scatter(1, indices, 1.0)
            delta = 0.025 * (use - load)
            if route_mask is not None:
                delta = delta * fn.pad(route_mask, (0, COLS-columns))
            load = load + delta

        rows = torch.arange(len(x), device=x.device)[:, None]
        old_h = h[rows, indices]
        drive = mv(w["drive"][indices], raw[:, None, :]) + w["shift"][indices]
        next_h = old_h + (1 - leak[indices]) * (torch.tanh(drive) - old_h)
        projected = mv(w["read"][indices], rms(next_h))
        if self.predictive:
            selected = memory[rows, indices]
            recall = mv(selected, key[:, None, :])
            beta = w["plasticity"][indices].clamp(0, 1)
            innovation = (gate[:, None] * beta)[..., None] * (value[:, None, :] - recall)
            updated = selected + innovation[..., :, None] * key[:, None, None, :]
            memory = memory.index_put((rows.expand_as(indices), indices), updated)
            associative = recall * w["memory_diag"][indices] * self.association_mix[None, :, None]
            if lesion is not None:
                associative = associative * (~lesion[indices])[..., None]
            memory_feature = fn.pad(associative.sum(dim=1), (0, FEATURE-16))
        if lesion is not None:
            projected = projected * (~lesion[indices])[..., None]
        h = h.index_put((rows.expand_as(indices), indices), next_h)
        feature = (alpha[..., None] * projected).sum(dim=1) + fn.linear(raw, w["skip"])
        if self.predictive:
            feature = feature + memory_feature
        reg = None
        if training_terms and self.kind != 4:
            assignment = score.softmax(dim=-1)
            marginal = assignment.mean(dim=0)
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
        keys_heads = keys.reshape(-1, self.window, HEADS, depth).transpose(1, 2)
        values_heads = values.reshape(-1, self.window, HEADS, depth).transpose(1, 2)
        query = q.reshape(-1, HEADS, depth, 1)
        logits = (keys_heads @ query).squeeze(-1) * depth**-0.5 + w["relative"]
        attended = (logits.softmax(dim=-1).unsqueeze(-2) @ values_heads).reshape(-1, MODEL)
        hidden = hidden + fn.linear(attended, w["attention_out"])
        hidden = hidden + fn.linear(fn.silu(fn.linear(rms(hidden), w["ff_up"])), w["ff_down"])
        return fn.linear(rms(hidden), w["tf_read"]), (keys, values)

    def _training_attention(self, x):
        # One layer's KV cache depends on the current input embedding only. Using a
        # batched causal band is equivalent to advancing the cache 256 times.
        w = self.w
        hidden = fn.linear(x, w["embed"])
        q, k, v = fn.linear(rms(hidden), w["qkv"]).chunk(3, dim=-1)
        batch, ticks, _ = q.shape
        depth = MODEL // HEADS
        q, k, v = (a.reshape(batch, ticks, HEADS, depth).transpose(1, 2) for a in (q, k, v))
        at = torch.arange(ticks, device=x.device)
        lag = at[:, None] - at
        valid = (lag >= 0) & (lag < self.window)
        relative = w["relative"][:, lag.clamp(0, self.window-1)].masked_fill(~valid, -torch.inf)
        logits = (q @ k.transpose(-2, -1)) * depth**-0.5 + relative
        # All startup cache entries have zero key and value. Sum their softmax mass.
        positions = torch.arange(self.window, device=x.device)
        padded = positions[None, :] > at[:, None]
        pad_weight = (w["relative"].exp()[:, None, :] * padded).sum(dim=-1)
        reference = torch.maximum(logits.amax(dim=-1, keepdim=True),
                                  w["relative"].max(dim=-1).values[None, :, None, None])
        weight = (logits - reference).exp()
        probs = weight / (weight.sum(dim=-1, keepdim=True) +
                          pad_weight[None, :, :, None] * (-reference).exp())
        attended = (probs @ v).transpose(1, 2).reshape(batch, ticks, MODEL)
        hidden = hidden + fn.linear(attended, w["attention_out"])
        hidden = hidden + fn.linear(fn.silu(fn.linear(rms(hidden), w["ff_up"])), w["ff_down"])
        feature = fn.linear(rms(hidden), w["tf_read"]) + fn.linear(x, w["skip"])
        return fn.linear(feature, w["head"], w["bias"]), x.new_zeros(())

    def forward(self, x, columns=16, bias=None):
        if self.kind >= 6:
            return self._training_attention(x)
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
        out.write(struct.pack("<8sI", b"ARCHSEL2", model.kind))
        for name in weight_shapes(model.kind):
            value = model.w[name].detach().cpu().numpy().astype("<f4", copy=False)
            out.write(value.tobytes(order="C"))
