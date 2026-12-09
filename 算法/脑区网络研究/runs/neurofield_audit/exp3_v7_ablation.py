"""Experiment 3: True component-removal ablation of NeuroField v7.50/v7.60.

6 arms (all unified zero-task-switch config, parameter-matched +/-1% via SwiGLU inner):
  1. full_v750     (CEL + Spin(3) + Woodbury-Delta + SoftStack)
  2. no_softstack  (CEL + Spin(3) + Woodbury-Delta)
  3. no_cel        (Spin(3) + Woodbury-Delta + SoftStack)
  4. no_spin       (CEL + Woodbury-Delta + SoftStack)
  5. no_assoc      (CEL + Spin(3) + SoftStack)
  6. only_assoc    (Woodbury-Delta only + CausalConv + SwiGLU)

Tasks (all 3 seeds: 0, 1, 2):
  - Dev: Parity (163k, L256), A4 (168k, L128), MQAR-256 (300k, L512)
  - Held-out: WikiText-2 (300k, test_bpb), ListOps (300k, test_acc)

Reports paired bootstrap 95% CI (10,000 resamples) vs full_v750 and vs no_softstack.
Strictly read-only with respect to all protected directories.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from itertools import islice
import math
from pathlib import Path
from statistics import mean, stdev
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_write_json, protected_snapshot, setup_n1x
from runs.neurofield_v1 import run_suite as v1  # noqa: E402
from runs.neurofield_v7.backbone import SoftStackBranch, causal_conv_cut_mask  # noqa: E402
from runs.neurofield_v7.cel_core import CELLayer, safe_l2_norm  # noqa: E402
from runs.neurofield_v7.triton_cel import (  # noqa: E402
    pytorch_assoc_evidence_scan,
    pytorch_rotor_frame_scan,
    triton_assoc_evidence_scan,
    triton_assoc_post_gate,
    triton_assoc_prep_w0,
    triton_rmsnorm_causal_conv4,
    triton_rotor_frame_scan,
    triton_rotor_prep,
    triton_rotor_readout,
    triton_swiglu_act,
)
from sequence_data import ListOpsData, SyntheticData, WikiData, generator  # noqa: E402

TRACK = v1.TRACK
OUT = Path(__file__).with_name("exp3_v7_ablation_results.json")
SEEDS = (0, 1, 2)
ARMS = {
    "full_v750": dict(enable_cel=True, enable_spin=True, enable_assoc=True, enable_softstack=True),
    "no_softstack": dict(enable_cel=True, enable_spin=True, enable_assoc=True, enable_softstack=False),
    "no_cel": dict(enable_cel=False, enable_spin=True, enable_assoc=True, enable_softstack=True),
    "no_spin": dict(enable_cel=True, enable_spin=False, enable_assoc=True, enable_softstack=True),
    "no_assoc": dict(enable_cel=True, enable_spin=True, enable_assoc=False, enable_softstack=True),
    "only_assoc": dict(enable_cel=False, enable_spin=False, enable_assoc=True, enable_softstack=False),
}
TASK_SPECS = {
    "Parity": dict(vocab=2, outputs=2, width=48, layers=4, assoc_heads=3, budget=163_000, lr=3e-3, higher_better=True),
    "A4": dict(vocab=12, outputs=12, width=48, layers=4, assoc_heads=3, budget=168_000, lr=3e-3, higher_better=True),
    "MQAR-256": dict(vocab=128, outputs=64, width=64, layers=4, assoc_heads=4, budget=300_000, lr=1e-3, higher_better=True),
    "WikiText-2": dict(vocab=256, outputs=256, width=64, layers=4, assoc_heads=4, budget=300_000, lr=1e-3, higher_better=False),
    "ListOps": dict(vocab=17, outputs=10, width=64, layers=4, assoc_heads=4, budget=300_000, lr=1e-3, higher_better=True),
}


# ------------------------------------------------------------------------------
# AblatedNeuroFieldV7Backbone (no modifications to runs/neurofield_v7/backbone.py)
# ------------------------------------------------------------------------------


class AblatedV7Layer(nn.Module):
    def __init__(
        self,
        width: int,
        inner: int,
        layers: int,
        assoc_heads: int,
        depth: int,
        *,
        enable_cel: bool,
        enable_spin: bool,
        enable_assoc: bool,
        enable_softstack: bool,
    ) -> None:
        super().__init__()
        self.width = width
        self.inner = inner
        self.layers = layers
        self.heads = 1
        self.assoc_heads = assoc_heads
        self.d_h = 16
        self.frame_heads = 4
        self.enable_cel = enable_cel
        self.enable_spin = enable_spin
        self.enable_assoc = enable_assoc
        self.enable_softstack = enable_softstack

        scale = 1.0 / math.sqrt(layers)
        readout_gain = min(1.0, (8.0 * inner / (5.0 * width)) ** 2)
        self.conv_norm = nn.RMSNorm(width, eps=1e-6)
        self.conv_weight = nn.Parameter(torch.empty(width, 4))

        if enable_cel:
            self.cel = CELLayer(
                d_model=width,
                n_heads=1,
                j_slots=8,
                a_lanes=2,
                b_a=4,
                m_a=4,
                k_props=1,
                tau=0.25,
                c_a=4.0,
                mode="S",
                route="K",
                eta_init_bias=-1.5,
                multi_scale_decay=True,
                decay_range=(0.50, 0.999),
                sinkhorn_iters=6,
                init_tau_route=0.75,
                init_tau_gate=1.0,
                slot_compete_write=True,
                use_state_anchor=False,
                learnable_tau=True,
                route_diag_bias=(0.25, 1.0),
                asymmetric_read_bias=True,
                polarize_route=False,
                route_residual_gate=False,
                use_surprise_gate=False,
            )
            with torch.no_grad():
                self.cel.W_O.weight.mul_(0.25 * scale * readout_gain)

        if enable_spin:
            self.frame_in = nn.Linear(width, self.frame_heads * 4, bias=False)
            self.frame_bias = nn.Parameter(torch.zeros(self.frame_heads, 4))
            depth_span = min(1.0, max(1, layers - 1) / 3.0)
            self.rotor_residual_scale = depth_span ** 6
            spin_gain = 0.40 * min(1.0, inner / width)
            gamma_init = torch.full((self.frame_heads,), spin_gain * (0.1 if depth > 0 else 0.5))
            if depth == 0:
                gamma_init[: min(2, self.frame_heads)].fill_(spin_gain)
            self.gamma_frame = nn.Parameter(gamma_init)
            self.rotor_proj = nn.Parameter(torch.empty(self.frame_heads, 16, self.d_h).normal_(std=0.25))
            if self.assoc_heads != self.frame_heads:
                self.rotor_mix = nn.Parameter(torch.zeros(self.frame_heads, self.assoc_heads))
            else:
                self.rotor_mix = None
            self.register_buffer("rotor_eye", torch.eye(4, dtype=torch.float32) * 0.25, persistent=False)
            with torch.no_grad():
                self.frame_bias[:, 0].fill_(2.0 if depth > 0 else 0.25)
                if depth == 0:
                    self.frame_bias[: min(2, self.frame_heads), 0].fill_(0.65)
                if self.rotor_mix is not None:
                    n_direct = min(self.frame_heads, self.assoc_heads)
                    for h in range(n_direct):
                        self.rotor_mix[h, h] = 1.0
                    if self.frame_heads > n_direct:
                        self.rotor_mix[n_direct:, :] = 1.0 / math.sqrt(self.assoc_heads)

        adim = self.assoc_heads * self.d_h
        if enable_assoc:
            self.assoc_qkv = nn.Linear(width, 3 * adim, bias=False)
            self.q_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))
            self.k_bias = nn.Parameter(torch.empty(adim).normal_(std=0.1))
            self.assoc_gates = nn.Linear(width, 2 * self.assoc_heads, bias=True)
            half_lives = (
                torch.tensor([32.0])
                if self.assoc_heads == 1
                else torch.logspace(math.log10(2.0), math.log10(2048.0), self.assoc_heads)
            )
            self.assoc_W0 = nn.Parameter(torch.empty(self.assoc_heads, self.d_h, self.d_h).normal_(std=0.02))
            self.assoc_read_weight = nn.Parameter(torch.ones(self.assoc_heads, self.d_h))
            self.assoc_out_gate = nn.Linear(width, adim, bias=True)
            with torch.no_grad():
                self.assoc_gates.weight[: self.assoc_heads].mul_(0.1)
                self.assoc_gates.bias[: self.assoc_heads].copy_(
                    (-math.log(2.0) / half_lives).exp().clamp(1e-4, 1.0 - 1e-4).logit()
                )
                self.assoc_gates.bias[self.assoc_heads :].fill_(-0.7)
                self.assoc_out_gate.bias.fill_(0.5)

        if enable_assoc or enable_spin:
            self.assoc_out = nn.Linear(adim, width, bias=False)
            with torch.no_grad():
                self.assoc_out.weight.mul_(0.25 * scale * readout_gain)

        self.soft_stack = SoftStackBranch(width, 2) if enable_softstack else None

        self.ffn_norm = nn.RMSNorm(width, eps=1e-6)
        self.w_up = nn.Linear(width, 2 * inner, bias=False)
        self.w_down = nn.Linear(inner, width, bias=False)
        self.layer_scale = nn.Parameter(torch.full((width,), 0.35))

        with torch.no_grad():
            self.conv_weight[:, :3].zero_()
            self.conv_weight[:, 3].fill_(1.0)
            self.w_down.weight.mul_(scale)

    def causal_conv(self, x: torch.Tensor, tail: torch.Tensor, cut_mask: torch.Tensor | None, use_triton: bool):
        if use_triton and x.is_cuda and cut_mask is None and x.shape[1] >= 4:
            return triton_rmsnorm_causal_conv4(x, self.conv_norm.weight, self.conv_weight, tail, eps=1e-6)
        dtype = x.dtype
        xf = x.float()
        norm_x = F.rms_norm(xf, (xf.shape[-1],), self.conv_norm.weight.float(), 1e-6)
        tape = torch.cat((tail.float(), norm_x), dim=1)
        window = tape.unfold(1, 4, 1)
        new_tail = tape[:, -3:]
        if cut_mask is not None:
            window = window.masked_fill(F.pad(cut_mask, (0, 1)).unsqueeze(-2), 0.0)
            new_tail = new_tail.masked_fill(F.pad(cut_mask[:, -1, 1:], (0, 1)).unsqueeze(-1), 0.0)
        local = (window * self.conv_weight.to(window.dtype)).sum(-1)
        return local.to(dtype), norm_x.to(dtype), new_tail

    def forward(
        self,
        x: torch.Tensor,
        C: torch.Tensor | None,
        E: torch.Tensor | None,
        G: torch.Tensor | None,
        M_assoc: torch.Tensor | None,
        tail: torch.Tensor,
        S_stack: torch.Tensor | None,
        reset_f: torch.Tensor,
        cut_mask: torch.Tensor | None,
        reference: bool = False,
    ):
        use_triton = (not reference) and x.is_cuda
        amp = use_triton and self.width >= 64 and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        x = x.to(torch.bfloat16 if amp else torch.float32)
        local, norm_x, new_tail = self.causal_conv(x, tail, cut_mask, use_triton=use_triton)

        new_C, new_E = C, E
        if self.enable_cel:
            with nullcontext() if amp else torch.autocast(x.device.type, enabled=False):
                loc_in = local if amp else local.float()
                delta_cel, (new_C, new_E), _ = self.cel(
                    loc_in, state=(C.float(), E.float()), reset_mask=reset_f,
                    return_aux=False, use_triton=use_triton, return_p_soft=False, compute_aux_stats=False,
                )
            x = x + delta_cel.to(x.dtype)

        new_G, new_M = G, M_assoc
        if self.enable_spin or self.enable_assoc:
            if self.enable_assoc:
                with nullcontext() if amp else torch.autocast(x.device.type, enabled=False):
                    qkv_raw = self.assoc_qkv(local if amp else local.float())
                    out_gate_raw = self.assoc_out_gate(norm_x if amp else norm_x.float())

            with torch.autocast(x.device.type, enabled=False):
                nx_f = norm_x.float()
                rotor_read = None
                if self.enable_spin:
                    if use_triton:
                        dq_raw = self.frame_in(nx_f)
                        dq = triton_rotor_prep(dq_raw, self.frame_bias, n_pol=min(2, self.frame_heads))
                        G_seq, new_G = triton_rotor_frame_scan(dq, G.float(), reset_f)
                        rotor_head = triton_rotor_readout(G_seq, self.rotor_proj, self.gamma_frame, float(self.rotor_residual_scale))
                    else:
                        dq_raw = self.frame_in(nx_f).unflatten(-1, (self.frame_heads, 4))
                        inc = safe_l2_norm(dq_raw + self.frame_bias)
                        n_pol = min(2, self.frame_heads)
                        pol = inc[:, :, :n_pol]
                        sc, ax = pol.split((1, 3), dim=-1)
                        ax_sq = ax.square().sum(dim=-1, keepdim=True)
                        pol = torch.cat((sc.pow(5), ax * (ax_sq * ax_sq)), dim=-1)
                        dq = pol if n_pol == self.frame_heads else torch.cat((pol, inc[:, :, n_pol:]), dim=-2)
                        G_seq, new_G = pytorch_rotor_frame_scan(dq, G.float(), reset_f)
                        rotor_outer = (G_seq.unsqueeze(-1) * G_seq.unsqueeze(-2) - self.rotor_eye).flatten(-2)
                        rotor_head = torch.einsum("bths,hsd->bthd", rotor_outer, self.rotor_proj) * (
                            self.rotor_residual_scale * self.gamma_frame
                        ).view(1, 1, self.frame_heads, 1)
                    rotor_read = rotor_head if self.rotor_mix is None else torch.einsum("bthd,ha->btad", rotor_head, self.rotor_mix)

                if self.enable_assoc:
                    if use_triton:
                        q_hat, k_hat, v_err, y_prior = triton_assoc_prep_w0(qkv_raw, self.q_bias, self.k_bias, self.assoc_W0)
                        a_raw, b_raw = self.assoc_gates(nx_f).chunk(2, dim=-1)
                        alpha = torch.sigmoid(a_raw)
                        beta = 2.0 * torch.sigmoid(b_raw)
                        y_res, new_M = triton_assoc_evidence_scan(k_hat=k_hat, q_hat=q_hat, v_err=v_err, alpha=alpha, beta=beta, M_init=M_assoc.float(), reset=reset_f)
                        combined_flat = triton_assoc_post_gate(y_prior, y_res, self.assoc_read_weight, out_gate_raw, rotor_read)
                    else:
                        adim = self.assoc_heads * self.d_h
                        q_raw, k_raw, v_raw = qkv_raw.float().split((adim, adim, adim), dim=-1)
                        q_hat = safe_l2_norm((q_raw + self.q_bias).unflatten(-1, (self.assoc_heads, self.d_h)))
                        k_hat = safe_l2_norm((k_raw + self.k_bias).unflatten(-1, (self.assoc_heads, self.d_h)))
                        v = v_raw.unflatten(-1, (self.assoc_heads, self.d_h))
                        v_err = v - torch.einsum("hmn,bthn->bthm", self.assoc_W0, k_hat)
                        a_raw, b_raw = self.assoc_gates(nx_f).chunk(2, dim=-1)
                        y_res, new_M = pytorch_assoc_evidence_scan(k_hat, q_hat, v_err, torch.sigmoid(a_raw), 2.0 * torch.sigmoid(b_raw), M_assoc.float(), reset_f)
                        y_assoc = torch.einsum("hmn,bthn->bthm", self.assoc_W0, q_hat) + y_res
                        y_normed = y_assoc * torch.rsqrt(1.0 + y_assoc.square().mean(dim=-1, keepdim=True)) * self.assoc_read_weight
                        out_gate = F.silu(out_gate_raw.float()).unflatten(-1, (self.assoc_heads, self.d_h))
                        combined_flat = (y_normed * out_gate + (0.0 if rotor_read is None else rotor_read)).flatten(-2)
                else:
                    combined_flat = rotor_read.flatten(-2)

            with nullcontext() if amp else torch.autocast(x.device.type, enabled=False):
                delta_assoc = self.assoc_out(combined_flat.to(x.dtype) if amp else combined_flat.float())
            x = x + delta_assoc.to(x.dtype)

        new_S = S_stack
        if self.soft_stack is not None:
            stack_delta, new_S = self.soft_stack(norm_x, S_stack, reset_f, reference=not use_triton)
            x = x + stack_delta.to(x.dtype)

        with torch.autocast(x.device.type, enabled=False):
            norm_ff = F.rms_norm(x, (x.shape[-1],), self.ffn_norm.weight.to(x.dtype), 1e-6)
        with nullcontext() if amp else torch.autocast(x.device.type, enabled=False):
            up_proj = self.w_up(norm_ff)
            if use_triton:
                act_ff = triton_swiglu_act(up_proj)
            else:
                g, v = up_proj.chunk(2, dim=-1)
                act_ff = F.silu(g) * v
            x = x + self.layer_scale.to(x.dtype) * self.w_down(act_ff)

        return x, new_C, new_E, new_G, new_M, new_tail, new_S


class AblatedV7Backbone(nn.Module):
    def __init__(self, width: int, inner: int, layers: int, assoc_heads: int, **flags: bool) -> None:
        super().__init__()
        self.width = width
        self.inner = inner
        self.layers = layers
        self.assoc_heads = assoc_heads
        self.flags = flags
        self.blocks = nn.ModuleList(
            AblatedV7Layer(width, inner, layers, assoc_heads, d, **flags) for d in range(layers)
        )

    def initial(self, batch: int, device: torch.device):
        C = torch.zeros((batch, self.layers, 1, 8, 2, 4, 4), device=device, dtype=torch.float32) if self.flags["enable_cel"] else None
        E = torch.zeros((batch, self.layers, 1, 8, 2, 4, 4), device=device, dtype=torch.float32) if self.flags["enable_cel"] else None
        if self.flags["enable_spin"]:
            G = torch.zeros((batch, self.layers, 4, 4), device=device, dtype=torch.float32)
            G[..., 0] = 1.0
        else:
            G = None
        M = torch.zeros((batch, self.layers, self.assoc_heads, 16, 16), device=device, dtype=torch.float32) if self.flags["enable_assoc"] else None
        tail = torch.zeros((batch, self.layers, 3, self.width), device=device, dtype=torch.float32)
        S = torch.zeros((batch, self.layers, 2, 16, 16), device=device, dtype=torch.float32) if self.flags["enable_softstack"] else None
        return C, E, G, M, tail, S

    def forward(self, x: torch.Tensor, reset: torch.Tensor | None = None, reference: bool = False):
        B, T, _ = x.shape
        C, E, G, M, tail, S = self.initial(B, x.device)
        reset_b = torch.zeros((B, T), device=x.device, dtype=torch.bool) if reset is None else reset.bool()
        cut_mask = None if reset is None else causal_conv_cut_mask(reset_b)
        reset_f = reset_b.float()
        for i, blk in enumerate(self.blocks):
            x, _, _, _, _, _, _ = blk(
                x,
                C[:, i] if C is not None else None,
                E[:, i] if E is not None else None,
                G[:, i] if G is not None else None,
                M[:, i] if M is not None else None,
                tail[:, i],
                S[:, i] if S is not None else None,
                reset_f,
                cut_mask,
                reference=reference,
            )
        with torch.autocast(x.device.type, enabled=False):
            x = x * torch.rsqrt(1.0 + (x / 1024.0).square())
        return x


class AblatedSeqModel(nn.Module):
    def __init__(self, task: str, inner: int, flags: dict[str, bool]) -> None:
        super().__init__()
        spec = TASK_SPECS[task]
        self.input = nn.Embedding(spec["vocab"], spec["width"])
        self.backbone = AblatedV7Backbone(spec["width"], inner, spec["layers"], spec["assoc_heads"], **flags)
        self.norm = nn.RMSNorm(spec["width"], eps=1e-6)
        self.output = nn.Linear(spec["width"], spec["outputs"])

    def forward(self, tokens: torch.Tensor, select=None, reference: bool = False) -> torch.Tensor:
        h = self.backbone(self.input(tokens), reference=reference)
        if select is not None:
            h = h[select]
        return self.output(self.norm(h))


def choose_inner(task: str, arm_name: str) -> dict[str, Any]:
    spec = TASK_SPECS[task]
    flags = ARMS[arm_name]
    with torch.device("meta"):
        p1 = sum(p.numel() for p in AblatedSeqModel(task, 1, flags).parameters())
        p2 = sum(p.numel() for p in AblatedSeqModel(task, 2, flags).parameters())
        stride = p2 - p1
        inner = max(1, 1 + round((spec["budget"] - p1) / stride))
        cnt = sum(p.numel() for p in AblatedSeqModel(task, inner, flags).parameters())
    frac = (cnt - spec["budget"]) / spec["budget"]
    assert abs(frac) <= 0.01, f"{task}/{arm_name}: {cnt} vs {spec['budget']}"
    return {"arm": arm_name, "task": task, "inner": inner, "parameters": cnt, "budget": spec["budget"], "delta_frac": frac}


def verify_all_arms() -> dict[str, float]:
    errs = {}
    for arm_name, flags in ARMS.items():
        torch.manual_seed(2026)
        m = AblatedSeqModel("MQAR-256", 64, flags).cuda()
        x = torch.randint(0, 128, (2, 16), device="cuda")
        y_ref = m(x, reference=True)
        y_tri = m(x, reference=False)
        err = (y_tri - y_ref).abs().max().item()
        assert err < 1e-4 and torch.isfinite(y_tri).all(), f"{arm_name} err={err}"
        (y_tri.square().mean()).backward()
        for n, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{arm_name} bad grad {n}"
        errs[arm_name] = err
    return errs


# ------------------------------------------------------------------------------
# Task Trainers returning per-sample/per-window test vectors for Bootstrap 95% CI
# ------------------------------------------------------------------------------


def eval_tracking_per_sample(model: nn.Module, table: torch.Tensor, length: int) -> tuple[float, list[int]]:
    hx, hy = TRACK.heldout(table, length, 47_000_013 + length)
    preds = []
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for bx in hx.split(128):
            preds.append(model(bx, (slice(None), -1)).argmax(-1))
    correct = (torch.cat(preds) == hy).to(torch.int32).cpu().tolist()
    return sum(correct) / len(correct), correct


def run_tracking_task(task: str, arm: str, seed: int, geom: dict[str, Any]) -> dict[str, Any]:
    spec = TASK_SPECS[task]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = AblatedSeqModel(task, geom["inner"], ARMS[arm]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01, fused=True)
    table = TRACK.multiplication(task, "cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed + 1_500_017)
    val = TRACK.heldout(table, 32, 42_000_017, count=2048)
    positions = torch.arange(32, device="cuda")
    best_val, best_state = -1.0, None
    for step in range(1, TRACK.STEPS + 1):
        model.train()
        x = torch.randint(len(table), (TRACK.BATCH, 32), generator=rng, device="cuda")
        lengths = torch.randint(4, 33, (TRACK.BATCH, 1), generator=rng, device="cuda")
        y = TRACK.products(x, table)
        include = positions < lengths
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            losses = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
            loss = (losses * include).sum() / include.sum()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0 or step == TRACK.STEPS:
            model.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                acc = TRACK.accuracy(model, *val)
            if acc >= best_val:
                best_val = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    target_len = 256 if task == "Parity" else 128
    acc, vec = eval_tracking_per_sample(model, table, target_len)
    elapsed = time.monotonic() - t0
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {"task": task, "arm": arm, "seed": seed, "metric": acc, "per_item": vec, "elapsed_seconds": elapsed}


def run_mqar_task(arm: str, seed: int, geom: dict[str, Any], data: SyntheticData) -> dict[str, Any]:
    spec = TASK_SPECS["MQAR-256"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = AblatedSeqModel("MQAR-256", geom["inner"], ARMS[arm]).cuda()
    weights = [p for p in model.parameters() if p.ndim > 1]
    biases = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": weights}, {"params": biases, "weight_decay": 0.0}], lr=spec["lr"], weight_decay=0.01, fused=True)
    epochs, batch, steps, warmup = 20, 64, 250, 1
    best_val, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        factor = (ep + 1) / warmup if ep < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup - 1)))
        for g in opt.param_groups:
            g["lr"] = spec["lr"] * factor
        rng = generator(8_000_000 * seed + ep)
        for x, y, select in data.batches("train", batch, rng, steps=steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, select).float()
                loss = F.cross_entropy(logits.flatten(0, -2), y.flatten(), ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        # Validate L256
        model.eval()
        vg = generator(32231)
        hits, tot = 0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, y, select in data.batches("valid", batch, vg, length=256):
                pred = model(x, select).argmax(-1)
                hits += int((pred == y).sum().item())
                tot += y.numel()
        vacc = hits / tot
        if vacc >= best_val:
            best_val = vacc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    model.eval()
    tg = generator(43981)
    per_seq = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y, select in data.batches("test", batch, tg, length=512):
            pred = model(x, select).argmax(-1)  # [B, Q]
            seq_acc = (pred == y).float().mean(dim=-1).cpu().tolist()
            per_seq.extend(seq_acc)
    elapsed = time.monotonic() - t0
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {"task": "MQAR-256", "arm": arm, "seed": seed, "metric": mean(per_seq), "per_item": per_seq, "elapsed_seconds": elapsed}


def run_wiki_task(arm: str, seed: int, geom: dict[str, Any], data: WikiData) -> dict[str, Any]:
    spec = TASK_SPECS["WikiText-2"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = AblatedSeqModel("WikiText-2", geom["inner"], ARMS[arm]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01, fused=True)
    epochs, batch, steps, warmup = 12, 64, 250, 1
    best_val, best_state = float("inf"), None

    def eval_split(split: str):
        model.eval()
        g = generator(32231 if split == "valid" else 43981)
        win_nll, win_cnt = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, y, _ in data.batches(split, batch, g):
                logits = model(x).float()
                loss_tok = F.cross_entropy(logits.flatten(0, -2), y.flatten(), reduction="none", ignore_index=-100).view_as(y)
                valid_mask = y != -100
                win_nll.extend(loss_tok.sum(dim=1).cpu().tolist())
                win_cnt.extend(valid_mask.sum(dim=1).cpu().tolist())
        bpb = sum(win_nll) / max(1, sum(win_cnt)) / math.log(2.0)
        return bpb, win_nll, win_cnt

    for ep in range(epochs):
        model.train()
        factor = (ep + 1) / warmup if ep < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup - 1)))
        for g in opt.param_groups:
            g["lr"] = spec["lr"] * factor
        rng = generator(8_000_000 * seed + ep)
        for x, y, _ in islice(data.batches("train", batch, rng, steps=steps), steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
                loss = F.cross_entropy(logits.flatten(0, -2), y.flatten(), ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        vbpb, _, _ = eval_split("valid")
        if vbpb < best_val:
            best_val = vbpb
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    tbpb, win_nll, win_cnt = eval_split("test")
    elapsed = time.monotonic() - t0
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {
        "task": "WikiText-2",
        "arm": arm,
        "seed": seed,
        "metric": tbpb,
        "win_nll": win_nll,
        "win_cnt": win_cnt,
        "elapsed_seconds": elapsed,
    }


def listops_bank(data: ListOpsData, split: str, seed: int):
    rng = generator(seed)
    if split != "train":
        return list(data.batches(split, 32, rng))
    x, y, length = data.splits["train"]
    n = len(y)
    # Length-sorted bucketing with deterministic bucket shuffle (zero-loss ~2x speedup)
    perm = torch.randperm(n, device=x.device, generator=rng)
    lengths_p = length[perm]
    order_within = torch.argsort(lengths_p, stable=True)
    sorted_idx = perm[order_within]
    buckets = []
    for rows in sorted_idx.split(32):
        end = length[rows].long()
        xlen = min(x.shape[1], (int(end.max()) + 127) // 128 * 128)
        buckets.append((x[rows, :xlen].long(), y[rows].long(), (torch.arange(len(rows), device=x.device), end - 1)))
    b_perm = torch.randperm(len(buckets), generator=torch.Generator(device="cpu").manual_seed(seed)).tolist()
    return [buckets[i] for i in b_perm]


def measure_listops_step_ms(geom: dict[str, Any], train_batches: list) -> float:
    model = AblatedSeqModel("ListOps", geom["inner"], ARMS["full_v750"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, fused=True)
    times = []
    stride = max(1, len(train_batches) // 13)
    for i in range(13):
        x, y, select = train_batches[(i * stride) % len(train_batches)]
        torch.cuda.synchronize()
        t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, select).float()
            loss = F.cross_entropy(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        if i >= 3:
            times.append((time.monotonic() - t0) * 1000.0)
    del model, opt
    torch.cuda.empty_cache()
    return sum(times) / len(times)


def run_listops_task(arm: str, seed: int, geom: dict[str, Any], data: ListOpsData, steps_per_seed: int) -> dict[str, Any]:
    spec = TASK_SPECS["ListOps"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    model = AblatedSeqModel("ListOps", geom["inner"], ARMS[arm]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01, fused=True)
    # Build deterministic batch bank across epochs (750 steps/epoch)
    batches = []
    ep = 0
    while len(batches) < steps_per_seed:
        batches.extend(listops_bank(data, "train", 8_000_000 * seed + ep))
        ep += 1
    batches = batches[:steps_per_seed]
    val_batches = listops_bank(data, "valid", 32231)
    test_batches = listops_bank(data, "test", 43981)

    warmup = min(150, max(1, steps_per_seed // 10))
    eval_every = 500 if steps_per_seed >= 1500 else max(250, steps_per_seed // 3)
    best_val, best_state = -1.0, None
    for step, (x, y, select) in enumerate(batches, 1):
        model.train()
        if step <= warmup:
            factor = step / warmup
        else:
            progress = (step - warmup) / max(1, steps_per_seed - warmup)
            factor = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for g in opt.param_groups:
            g["lr"] = spec["lr"] * factor
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, select).float()
            loss = F.cross_entropy(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == steps_per_seed:
            model.eval()
            hits, cnt = 0, 0
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for vx, vy, vsel in val_batches:
                    hits += int((model(vx, vsel).argmax(-1) == vy).sum().item())
                    cnt += vy.numel()
            vacc = hits / cnt
            if vacc >= best_val:
                best_val = vacc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    model.eval()
    per_item = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for tx, ty, tsel in test_batches:
            per_item.extend((model(tx, tsel).argmax(-1) == ty).to(torch.int32).cpu().tolist())
    elapsed = time.monotonic() - t0
    del model, opt, best_state
    torch.cuda.empty_cache()
    return {"task": "ListOps", "arm": arm, "seed": seed, "metric": mean(per_item), "per_item": per_item, "steps": steps_per_seed, "elapsed_seconds": elapsed}


# ------------------------------------------------------------------------------
# Paired Bootstrap 95% CI
# ------------------------------------------------------------------------------


def paired_bootstrap_ci(vec_a: np.ndarray, vec_b: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> dict[str, float]:
    """Paired bootstrap CI for mean(vec_a - vec_b)."""
    diff = vec_a - vec_b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    return {
        "diff_mean": float(diff.mean()),
        "ci95_low": float(np.percentile(boots, 2.5)),
        "ci95_high": float(np.percentile(boots, 97.5)),
        "n_paired_items": int(n),
    }


def paired_bootstrap_bpb_ci(
    nll_a: np.ndarray, cnt_a: np.ndarray, nll_b: np.ndarray, cnt_b: np.ndarray, n_boot: int = 10000, seed: int = 2026
) -> dict[str, float]:
    """Paired bootstrap CI for bpb_a - bpb_b over evaluation windows."""
    assert np.array_equal(cnt_a, cnt_b)
    n = len(nll_a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    tot_c = cnt_a[idx].sum(axis=1)
    bpb_a = nll_a[idx].sum(axis=1) / tot_c / math.log(2.0)
    bpb_b = nll_b[idx].sum(axis=1) / tot_c / math.log(2.0)
    diff = bpb_a - bpb_b
    obs = float(nll_a.sum() / cnt_a.sum() / math.log(2.0) - nll_b.sum() / cnt_b.sum() / math.log(2.0))
    return {
        "diff_mean": obs,
        "ci95_low": float(np.percentile(diff, 2.5)),
        "ci95_high": float(np.percentile(diff, 97.5)),
        "n_paired_items": int(n),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-only", action="store_true")
    parser.add_argument("--listops-steps", type=int, default=1000)
    args = parser.parse_args()

    started = time.monotonic()
    runtime = setup_n1x()
    before_count, before_hash = protected_snapshot()

    report: dict[str, Any] = {
        "experiment": "exp3_v7_ablation",
        "status": "running",
        "runtime": runtime,
        "protected_before": {"count": before_count, "sha256": before_hash},
        "geometries": {},
        "listops_guard": {},
        "summary": {},
        "paired_bootstrap_vs_full": {},
        "paired_bootstrap_vs_no_softstack": {},
    }

    try:
        report["arm_verification"] = verify_all_arms()
        print(f"[Exp3] Arm verification PASS: {report['arm_verification']}", flush=True)

        for task in TASK_SPECS:
            report["geometries"][task] = {}
            for arm in ARMS:
                g = choose_inner(task, arm)
                report["geometries"][task][arm] = g
            print(f"[Exp3] Geometry {task}: " + ", ".join(f"{a}={report['geometries'][task][a]['parameters']}(I={report['geometries'][task][a]['inner']})" for a in ARMS), flush=True)

        lo_data = ListOpsData("cuda")
        lo_ms = measure_listops_step_ms(report["geometries"]["ListOps"]["full_v750"], listops_bank(lo_data, "train", 0))
        est_min_per_run = lo_ms * args.listops_steps / 1000.0 / 60.0
        report["listops_guard"] = {
            "ms_per_step": lo_ms,
            "steps_per_seed": args.listops_steps,
            "est_min_per_run": est_min_per_run,
            "est_total_min_18_runs": est_min_per_run * len(ARMS) * len(SEEDS),
        }
        print(f"[Exp3] ListOps Guard: {lo_ms:.1f} ms/step -> {est_min_per_run:.2f} min/run ({est_min_per_run*18:.1f} min for 18 runs)", flush=True)

        if args.guard_only:
            report["status"] = "guard_only_completed"
            atomic_write_json(OUT, report)
            return

        raw_store: dict[tuple[str, str, int], dict[str, Any]] = {}
        mq_data = SyntheticData("MQAR-256", "cuda")
        wk_data = WikiData("cuda")

        for task in ("Parity", "A4", "MQAR-256", "WikiText-2", "ListOps"):
            for arm in ARMS:
                geom = report["geometries"][task][arm]
                for seed in SEEDS:
                    if task in ("Parity", "A4"):
                        res = run_tracking_task(task, arm, seed, geom)
                    elif task == "MQAR-256":
                        res = run_mqar_task(arm, seed, geom, mq_data)
                    elif task == "WikiText-2":
                        res = run_wiki_task(arm, seed, geom, wk_data)
                    else:
                        res = run_listops_task(arm, seed, geom, lo_data, args.listops_steps)
                    raw_store[(task, arm, seed)] = res
                    print(f"  [Exp3] {task:<10} | {arm:<13} | s{seed} | metric={res['metric']:.4f} | {res['elapsed_seconds']:.1f}s", flush=True)

            # Task summary + paired bootstrap 95% CI (omit raw huge per_item lists from final JSON to stay compact)
            report["summary"][task] = {}
            for arm in ARMS:
                vals = [raw_store[(task, arm, s)]["metric"] for s in SEEDS]
                report["summary"][task][arm] = {
                    "per_seed": vals,
                    "mean": mean(vals),
                    "std": stdev(vals),
                    "mean_elapsed_seconds": mean(raw_store[(task, arm, s)]["elapsed_seconds"] for s in SEEDS),
                }

            for ref_name, out_dict in (("full_v750", report["paired_bootstrap_vs_full"]), ("no_softstack", report["paired_bootstrap_vs_no_softstack"])):
                out_dict[task] = {}
                for arm in ARMS:
                    if arm == ref_name:
                        continue
                    per_seed_diff = [raw_store[(task, arm, s)]["metric"] - raw_store[(task, ref_name, s)]["metric"] for s in SEEDS]
                    if task == "WikiText-2":
                        nll_a = np.concatenate([np.array(raw_store[(task, arm, s)]["win_nll"]) for s in SEEDS])
                        cnt_a = np.concatenate([np.array(raw_store[(task, arm, s)]["win_cnt"]) for s in SEEDS])
                        nll_b = np.concatenate([np.array(raw_store[(task, ref_name, s)]["win_nll"]) for s in SEEDS])
                        cnt_b = np.concatenate([np.array(raw_store[(task, ref_name, s)]["win_cnt"]) for s in SEEDS])
                        boot = paired_bootstrap_bpb_ci(nll_a, cnt_a, nll_b, cnt_b)
                    else:
                        va = np.concatenate([np.array(raw_store[(task, arm, s)]["per_item"], dtype=np.float64) for s in SEEDS])
                        vb = np.concatenate([np.array(raw_store[(task, ref_name, s)]["per_item"], dtype=np.float64) for s in SEEDS])
                        boot = paired_bootstrap_ci(va, vb)
                    out_dict[task][arm] = {
                        **boot,
                        "per_seed_diff": per_seed_diff,
                        "seed_mean_diff": mean(per_seed_diff),
                        "seed_std_diff": stdev(per_seed_diff),
                    }
            atomic_write_json(OUT, report)

        report["status"] = "completed"
    except BaseException as err:
        report["status"] = "failed"
        report["error"] = f"{type(err).__name__}: {err}"
        raise
    finally:
        after_count, after_hash = protected_snapshot()
        report["protected_after"] = {"count": after_count, "sha256": after_hash}
        report["protected_unchanged"] = (before_count == after_count) and (before_hash == after_hash)
        report["total_wall_seconds"] = round(time.monotonic() - started, 3)
        atomic_write_json(OUT, report)
        print(f"[Exp3] DONE status={report['status']} wall={report['total_wall_seconds']}s protected_unchanged={report['protected_unchanged']}", flush=True)
        if not report["protected_unchanged"]:
            raise RuntimeError("Protected files changed!")


if __name__ == "__main__":
    main()
