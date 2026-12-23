"""CUDA execution for the archived selective recurrence at 10× width."""
import torch
from torch.nn import functional as F
import triton as tr
import triton.language as tl

from omni_model import ScaledBaseline
from public_benchmark_models import Policy


@tr.jit
def combine(a_left, v_left, a_right, v_right):
    return a_right * a_left, a_right * v_left + v_right


@tr.jit
def scan_kernel(a_ptr, v_ptr, initial_ptr, out_ptr, lanes: tl.constexpr,
                length: tl.constexpr, times: tl.constexpr, tile: tl.constexpr):
    batch = tl.program_id(0)
    lane = tl.program_id(1) * tile + tl.arange(0, tile)
    t = tl.arange(0, times)
    position = (batch * length + t[:, None]) * lanes + lane[None, :]
    valid = (t[:, None] < length) & (lane[None, :] < lanes)
    a = tl.load(a_ptr + position, valid, other=1.)
    v = tl.load(v_ptr + position, valid, other=0.)
    initial = tl.load(initial_ptr + batch * lanes + lane, lane < lanes, other=0.)
    v = tl.where(t[:, None] == 0, v + a * initial[None, :], v)
    _, h = tl.associative_scan((a, v), 0, combine)
    tl.store(out_ptr + position, h, valid)


@tr.jit
def scan_grad_kernel(a_ptr, h_ptr, initial_ptr, grad_ptr, da_ptr, dv_ptr, di_ptr,
                     lanes: tl.constexpr, length: tl.constexpr, times: tl.constexpr,
                     tile: tl.constexpr):
    batch = tl.program_id(0)
    lane = tl.program_id(1) * tile + tl.arange(0, tile)
    t = length - 1 - tl.arange(0, times)
    position = (batch * length + t[:, None]) * lanes + lane[None, :]
    valid = (t[:, None] >= 0) & (lane[None, :] < lanes)
    grad = tl.load(grad_ptr + position, valid, other=0.)
    a_next = tl.load(a_ptr + position + lanes, valid & (t[:, None] < length - 1), other=0.)
    _, delta = tl.associative_scan((a_next, grad), 0, combine)
    before = tl.load(h_ptr + position - lanes, valid & (t[:, None] > 0), other=0.)
    h0 = tl.load(initial_ptr + batch * lanes + lane, lane < lanes, other=0.)
    before = tl.where(t[:, None] == 0, h0[None, :], before)
    tl.store(da_ptr + position, delta * before, valid)
    tl.store(dv_ptr + position, delta, valid)
    a0 = tl.load(a_ptr + batch * length * lanes + lane, lane < lanes, other=0.)
    tl.store(di_ptr + batch * lanes + lane[None, :] + tl.zeros((times, 1), tl.int32), delta * a0[None, :],
             (t[:, None] == 0) & (lane[None, :] < lanes))


class AffineScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, v, initial):
        a, v, initial = a.contiguous(), v.contiguous(), initial.contiguous()
        batch, length, hidden, state = a.shape
        lanes = hidden * state
        out = torch.empty_like(a)
        scan_kernel[(batch, tr.cdiv(lanes, 32))](
            a, v, initial, out, lanes, length, tr.next_power_of_2(length), 32, enable_fp_fusion=False
        )
        ctx.save_for_backward(a, out, initial)
        return out

    @staticmethod
    def backward(ctx, grad):
        a, out, initial = ctx.saved_tensors
        batch, length, hidden, state = a.shape
        lanes = hidden * state
        da, dv, di = torch.empty_like(a), torch.empty_like(a), torch.empty_like(initial)
        scan_grad_kernel[(batch, tr.cdiv(lanes, 32))](
            a, out, initial, grad.contiguous(), da, dv, di, lanes, length,
            tr.next_power_of_2(length), 32, enable_fp_fusion=False
        )
        return da, dv, di


def scaled_ssm(self, x, reset, state):
    if not x.is_cuda or x.shape[1] == 1:
        return Policy.ssm(self, x, reset, state)
    h, hist = state
    u, gate = self.in_proj(x).chunk(2, -1)
    joined = torch.cat((hist, u), 1)
    segment = F.pad(reset.long().cumsum(1), (3, 0))
    spans = joined.unfold(1, 4, 1)
    same = segment.unfold(1, 4, 1) == segment[:, 3:, None]
    u = F.silu((spans * same[:, :, None, :] * self.conv.weight[:, 0]).sum(-1) + self.conv.bias)
    dt, b, c = self.select(u).split((self.dt.in_features, self.state_size, self.state_size), -1)
    dt = F.softplus(self.dt(dt))
    a = torch.exp(-dt[..., None] * self.log_a.exp()).masked_fill(reset[..., None, None], 0.)
    v = (dt * u)[..., None] * b[:, :, None]
    states = AffineScan.apply(a, v, h)
    out = ((states * c[:, :, None]).sum(-1) + self.d * u) * F.silu(gate)
    last = segment[:, -3:] == segment[:, -1:]
    return out, (states[:, -1], joined[:, -3:].masked_fill(~last[:, :, None], 0.))


def enable():
    ScaledBaseline.ssm = scaled_ssm


if __name__ == "__main__":
    import sys
    from omni_run import main as nominal
    from omni_tour import main as tour

    stage = sys.argv.pop(1)
    enable()
    {"nominal": nominal, "tour": tour}[stage]()
