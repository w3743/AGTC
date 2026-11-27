"""Offline optimization and a fixed-layout FP32 serialization contract."""
import math
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import triton as tr
import triton.language as tl

D, H, M, RESERVE, P = 52, 64, 16, 24, 6
STATE, TW, HEADS, WINDOW = 192, 64, 4, 384
MODELS = ("devgrow_online", "static_fixed16", "mamba_stable", "causal_transformer")


@tr.jit
def affine_combine(a, b, c, d):
    return c * a, c * b + d


@tr.jit
def scan_kernel(A, B, S, T: tl.constexpr, C: tl.constexpr, BT: tl.constexpr,
                BC: tl.constexpr, BACKWARD: tl.constexpr):
    t = tl.arange(0, BT)
    j = tl.program_id(0) * BC + tl.arange(0, BC)
    offset = tl.program_id(1) * T * C
    row = t if not BACKWARD else T - 1 - t
    arow = row if not BACKWARD else row + 1
    a = tl.load(A + offset + arow[:, None] * C + j[None, :],
                (t[:, None] < T) & (arow[:, None] < T) & (j[None, :] < C), 0.0)
    b = tl.load(B + offset + row[:, None] * C + j[None, :],
                (t[:, None] < T) & (j[None, :] < C), 0.0)
    _, s = tl.associative_scan((a, b), 0, affine_combine)
    tl.store(S + offset + row[:, None] * C + j[None, :], s,
             (t[:, None] < T) & (j[None, :] < C))


def scan_gpu(a, b, backward):
    batch, ticks, channels = a.shape
    result = torch.empty_like(a)
    block = 16
    scan_kernel[(tr.cdiv(channels, block), batch)](
        a, b, result, ticks, channels, tr.next_power_of_2(ticks), block, backward)
    return result


class AffineScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        a = a.contiguous()
        s = scan_gpu(a, b.contiguous(), False)
        ctx.save_for_backward(a, s)
        return s

    @staticmethod
    def backward(ctx, grad):
        a, s = ctx.saved_tensors
        grad_b = scan_gpu(a, grad.contiguous(), True)
        grad_a = F.pad(s[:, :-1] * grad_b[:, 1:], (0, 0, 1, 0))
        return grad_a, grad_b


def scan(a, b):
    if a.is_cuda:
        return AffineScan.apply(a, b)
    current = torch.zeros_like(a[:, 0])
    states = []
    for i in range(a.shape[1]):
        current = a[:, i] * current + b[:, i]
        states.append(current)
    return torch.stack(states, 1)


def matrix(out_features, in_features, gain=1.):
    return nn.Parameter(gain * torch.randn(out_features, in_features) / math.sqrt(in_features))


def sigmoid8(x):
    p = torch.sigmoid(x)
    square = p * p
    fourth = square * square
    return fourth * fourth


class Columns(nn.Module):
    def __init__(self, growing=True):
        super().__init__()
        self.growing = growing
        self.input = matrix(H, D, 1.4)
        self.scale = nn.Parameter(1 + .16 * torch.randn(M, H))
        self.bias = nn.Parameter(.075 * torch.randn(M, H))
        self.route = matrix(M, D, .55)
        self.gate = matrix(M, D, .65)
        self.gate_bias = nn.Parameter(torch.full((M,), -.25))
        self.alpha = nn.Parameter(torch.logit(torch.linspace(.08, .96, M)[torch.randperm(M)]))
        self.readout = nn.Parameter(.12 * torch.randn(M, P, H) / math.sqrt(H))
        self.direct = matrix(P, H, .1)
        self.edge = nn.Parameter(torch.zeros(2, M, H))
        self.register_buffer("ema", torch.full((M,), 3. / M))
        self.register_buffer("energy", torch.zeros_like(self.edge))
        self.register_buffer("we", torch.randperm(2*M*H).reshape_as(self.edge))
        self.register_buffer("mask", self.we < (256 if growing else 1024))
        indexes = torch.arange(H)
        self.register_buffer("src0", (indexes * 13 + 5) % H)
        self.register_buffer("src1", (indexes * 29 + 11) % H)
        self.lesions = ()

    def forward(self, x):
        batch, ticks, _ = x.shape
        p = torch.tanh(F.linear(x, self.input))
        route = F.linear(x, self.route) - 1.8 * (self.ema - (3. / M))
        prob = route.softmax(-1)
        chosen = route.topk(3, dim=-1).indices
        hard = torch.zeros_like(prob).scatter_(-1, chosen, 1.)
        route_mask = hard + (prob - prob.detach()) if self.training else hard
        if self.lesions:
            route_mask = route_mask.clone()
            route_mask[..., self.lesions] = 0
        if self.training:
            with torch.no_grad():
                self.ema.lerp_(hard.mean((0, 1)), .025)
        marginal = prob.mean((0, 1))
        mi = -(prob * prob.clamp_min(1e-9).log()).sum(-1).mean() + (marginal*marginal.log()).sum()
        edge = self.edge * self.mask
        if self.growing and self.training:
            edge = edge + (self.edge - self.edge.detach()) * (~self.mask)
        cross = p[..., self.src1, None].transpose(-1, -2) * self.scale.roll(1, 0)[:, self.src1]
        inp = (p[..., None, :] * self.scale + self.bias
               + p[..., None, self.src0] * edge[0] + cross * edge[1])
        gate = sigmoid8(F.linear(x, self.gate, self.gate_bias))
        w = (1-self.alpha.sigmoid()) * gate * route_mask
        state = scan((1-w[..., None]).expand_as(inp).reshape(batch,ticks,-1),
                     (w[..., None] * torch.tanh(inp)).reshape(batch,ticks,-1)).reshape_as(inp)
        normed = state * (state.square().mean(-1, keepdim=True) + .001).rsqrt()
        out = F.linear(p, self.direct)
        out = out * out.new_tensor((0, 0, 0, 1, 1, 1))
        out = out + torch.einsum("btmh,mph->btp", normed, self.readout)
        return out, mi, hard

    @torch.no_grad()
    def observe_grad(self):
        if self.growing and self.edge.grad is not None:
            self.energy.lerp_(self.edge.grad.square(), .09)
            self.edge.grad.mul_(self.mask)

    @torch.no_grad()
    def grow(self, budget):
        count = budget - int(self.mask.sum())
        if not count:
            return
        selected = self.energy.masked_fill(self.mask, -1).flatten().topk(count).indices
        self.edge.flatten()[selected] = 0
        self.mask.flatten()[selected] = True


class Mamba(nn.Module):
    """Selective diagonal state-space model with an expanded mixing readout."""
    def __init__(self):
        super().__init__()
        self.input = matrix(STATE,D,1.4)
        self.gate = matrix(STATE,D,.65)
        self.bias = nn.Parameter(torch.full((STATE,),-.25))
        self.alpha = nn.Parameter(torch.logit(torch.linspace(.08,.96,STATE)))
        self.mix = matrix(STATE,STATE,.55)
        self.readout = matrix(P,STATE,.3)
        self.direct = matrix(P,STATE,.10)

    def forward(self,x):
        u = torch.tanh(F.linear(x,self.input))
        rate = (1-self.alpha.sigmoid()) * sigmoid8(F.linear(x,self.gate,self.bias))
        state = scan(1-rate,rate*u)
        state = state*(state.square().mean(-1,keepdim=True)+.001).rsqrt()
        out = F.linear(torch.tanh(F.linear(state,self.mix)+state), self.readout)
        direct = F.linear(u,self.direct) * x.new_tensor((0,0,0,1,1,1))
        return out+direct,x.new_zeros(()),None


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = matrix(TW,D,1.3)
        self.q = matrix(TW,TW,.75)
        self.k = matrix(TW,TW,.75)
        self.v = matrix(TW,TW)
        self.o = matrix(TW,TW)
        self.ff1 = matrix(2*TW,TW)
        self.ff2 = matrix(TW,2*TW,.65)
        self.readout = matrix(P,TW,.28)
        phase = torch.arange(WINDOW)[:,None] * torch.exp(-torch.arange(TW//2)*(.24))
        self.register_buffer("pos", .19 * torch.cat((phase.sin(),phase.cos()),dim=-1))

    def forward(self,x):
        batch,ticks,_ = x.shape
        u = torch.tanh(F.linear(x,self.input)+self.pos[:ticks])
        def split(z):
            return z.reshape(batch,ticks,HEADS,TW//HEADS).transpose(1,2)
        y = F.scaled_dot_product_attention(split(F.linear(u,self.q)),split(F.linear(u,self.k)),
                                          split(F.linear(u,self.v)),is_causal=True)
        r = u+F.linear(y.transpose(1,2).reshape(batch,ticks,TW),self.o)
        return F.linear(r+F.linear(torch.tanh(F.linear(r,self.ff1)),self.ff2),self.readout),x.new_zeros(()),None


def build(model):
    if model < 2:
        return Columns(growing=model==0)
    if model == 2:
        return Mamba()
    return Transformer()


def export(model,index,path):
    def data(tensor):
        return tensor.detach().cpu().numpy().astype("<f4",copy=False)
    if index < 2:
        # Reserve columns start from dormant copies of diverse, unlabeled base columns.
        clone = torch.tensor((*range(M),1,5,9,13,3,7,11,15),device=model.input.device)
        edge = model.edge*model.mask
        layout = (model.input,model.scale[clone],model.bias[clone],model.route[clone],model.gate[clone],
                  model.gate_bias[clone],model.alpha[clone].sigmoid(),model.readout[clone],model.direct,
                  edge[0],edge[1],model.ema,model.mask)
    elif index == 2:
        layout = (model.input,model.gate,model.bias,model.alpha.sigmoid(),model.mix,model.readout,model.direct)
    else:
        layout = (model.input,model.q,model.k,model.v,model.o,model.ff1,model.ff2,model.readout,model.pos)
    with open(path,"wb") as f:
        f.write(struct.pack("<8sI",b"SGVEH7F\0",index))
        for param in layout:
            f.write(data(param).tobytes())
