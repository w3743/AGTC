"""Verification suite for switchless NeuroField v8.

1. FP64 reference parity for triton_gdso_scan & triton_ursm_scan across T in {1, 15, 16, 17, 64}
   + NeuroFieldV8Backbone chunk-streaming equivalence + reset NaN-isolation check.
2. Switchless orthogonal verification using ONE identical default NeuroFieldV8Backbone (ZERO switches):
   - Parity (L=256)
   - A4 (L=128)
   - MQAR-256
   - ListOps (official 1-epoch / 750-step training + valid/test + URSM mode stats)
   - Stage 2B (moving-entity + unseen S5 + counterfactual zero-misedit + URSM mode stats)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
ROOT = HERE.parents[3]
PUBLIC_DIR = RESEARCH / "runs" / "axiomnet_public_suite_v1"
for p in (str(RESEARCH), str(PUBLIC_DIR)):
    if p not in sys.path:
        sys.path.append(p)

from ortho_bench import sota_baselines_v2 as ob_sota  # noqa: E402
from runs.neurofield_v1 import run_suite as v1  # noqa: E402
from runs.neurofield_v2 import run_suite as v2  # noqa: E402
from runs.neurofield_v7.cel_core import safe_l2_norm  # noqa: E402
from runs.neurofield_v7.frontier_v740_bench import choose_inner, lr_factor  # noqa: E402
from runs.neurofield_v7.gate2_models import TokenEmbedder  # noqa: E402
from runs.neurofield_v7.gate2_tasks import (  # noqa: E402
    OP_PERM,
    TASK_NAMES,
    TEST_LENGTHS,
    generate_test_dataset,
    generate_train_dataset,
)
from runs.neurofield_v7.gate2b_run import pack_train_dataset  # noqa: E402
from runs.neurofield_v7.orthobench_suite import PARITY, A4, MQAR, parameter_budgets  # noqa: E402
from sequence_data import ListOpsData  # noqa: E402

from .v8_backbone import NeuroFieldV8Backbone, StateV8, TraceV8  # noqa: E402
from .v8_kernels import pytorch_gdso_scan, pytorch_ursm_scan, triton_gdso_scan, triton_ursm_scan  # noqa: E402

OUT = HERE / "v8_verify_results.json"
PROTECTED_DIRS = ("runs/neurofield_v5", "runs/neurofield_v6", "runs/neurofield_v7", "ortho_bench", "runs/axiomnet_public_suite_v1")


def log(msg: str) -> None:
    print(f"[v8_verify] {msg}", flush=True)


def protected_snapshot() -> dict[str, tuple[int, int, str]]:
    rows = {}
    for folder in PROTECTED_DIRS:
        base = RESEARCH / folder
        for file in sorted(base.rglob("*")):
            if file.is_file():
                st = file.stat()
                with file.open("rb") as f:
                    dig = hashlib.file_digest(f, "sha256").hexdigest()
                rows[file.relative_to(RESEARCH).as_posix()] = (st.st_size, st.st_mtime_ns, dig)
    return rows


def verify_gdso_fp64() -> dict[str, dict[str, float]]:
    log("Testing triton_gdso_scan vs FP64 reference across T in {1, 15, 16, 17, 64}...")
    g = torch.Generator(device="cuda").manual_seed(202612071)
    report = {}
    for T in (1, 15, 16, 17, 64):
        B, H = 3, 4
        k = safe_l2_norm(torch.randn((B, T, H, 16), device="cuda", dtype=torch.float64, generator=g)).requires_grad_()
        q = safe_l2_norm(torch.randn((B, T, H, 16), device="cuda", dtype=torch.float64, generator=g)).requires_grad_()
        v = (torch.randn((B, T, H, 16), device="cuda", dtype=torch.float64, generator=g) * 0.5).requires_grad_()
        u = safe_l2_norm(torch.randn((B, T, H, 4), device="cuda", dtype=torch.float64, generator=g)).requires_grad_()
        al = torch.sigmoid(torch.randn((B, T, H), device="cuda", dtype=torch.float64, generator=g) + 1.5).requires_grad_()
        be = (2.0 * torch.sigmoid(torch.randn((B, T, H), device="cuda", dtype=torch.float64, generator=g))).requires_grad_()
        w0 = (torch.randn((H, 16, 16), device="cuda", dtype=torch.float64, generator=g) * 0.2).requires_grad_()
        m_init = (torch.randn((B, H, 16, 16), device="cuda", dtype=torch.float64, generator=g) * 0.2).requires_grad_()
        rst = (torch.rand((B, T), device="cuda", generator=g) > 0.88).float()
        if T > 1:
            rst[0, 0] = 1.0
            rst[1, T // 2] = 1.0

        y_ref, m_ref = pytorch_gdso_scan(k, q, v, u, al, be, w0, m_init, rst)
        gy = torch.randn_like(y_ref) / math.sqrt(y_ref.numel())
        gm = torch.randn_like(m_ref) / math.sqrt(m_ref.numel())
        args64 = (k, q, v, u, al, be, w0, m_init)
        grads_ref = torch.autograd.grad((y_ref, m_ref), args64, (gy, gm))

        args32 = tuple(t.detach().float().requires_grad_() for t in args64)
        y_tri, m_tri = triton_gdso_scan(*args32, rst)
        grads_tri = torch.autograd.grad((y_tri, m_tri), args32, (gy.float(), gm.float()))

        fwd_err = max(
            (y_tri - y_ref.float()).abs().max().item(),
            (m_tri - m_ref.float()).abs().max().item(),
        )
        grad_err = max((gt - gr.float()).abs().max().item() for gt, gr in zip(grads_tri, grads_ref, strict=True))
        assert fwd_err <= 1e-5, f"GDSO T={T} fwd_err={fwd_err}"
        assert grad_err <= 2e-4, f"GDSO T={T} grad_err={grad_err}"
        report[f"T{T}"] = dict(fwd_max_abs=fwd_err, grad_max_abs=grad_err)
    log(f"GDSO FP64 parity PASS: {report}")
    return report


def verify_ursm_fp64() -> dict[str, dict[str, float]]:
    log("Testing triton_ursm_scan vs FP64 reference across T in {1, 15, 16, 17, 64}...")
    g = torch.Generator(device="cuda").manual_seed(202612072)
    report = {}
    for T in (1, 15, 16, 17, 64):
        B, H = 3, 2
        P_logits = torch.randn((B, T, H, 8, 8), device="cuda", dtype=torch.float64, generator=g)
        log_p = P_logits / 0.75
        for _ in range(6):
            log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
            log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
        P_perm = torch.exp(log_p).requires_grad_()

        mode_base = torch.randn((B, T, H, 4), device="cuda", dtype=torch.float64, generator=g) * 0.5
        lam = torch.sigmoid(torch.randn((B, T, H, 16), device="cuda", dtype=torch.float64, generator=g) + 1.0)
        g_write = torch.sigmoid(torch.randn((B, T, H, 1), device="cuda", dtype=torch.float64, generator=g) - 1.0) * torch.softmax(
            torch.randn((B, T, H, 8), device="cuda", dtype=torch.float64, generator=g), dim=-1
        )
        v_write = torch.randn((B, T, H, 16), device="cuda", dtype=torch.float64, generator=g) * 0.5
        gates = torch.sigmoid(torch.randn((B, T, H, 4), device="cuda", dtype=torch.float64, generator=g))
        push_in = torch.randn((B, T, H, 16), device="cuda", dtype=torch.float64, generator=g) * 0.5
        hold_in = torch.randn((B, T, H, 16), device="cuda", dtype=torch.float64, generator=g) * 0.5
        r_read = torch.softmax(torch.randn((B, T, H, 16), device="cuda", dtype=torch.float64, generator=g), dim=-1)
        drive = torch.cat((mode_base, lam, g_write, v_write, gates, push_in, hold_in, r_read), dim=-1).requires_grad_()

        aw = (torch.randn((H, 4, 16), device="cuda", dtype=torch.float64, generator=g) * 0.25).requires_grad_()
        w1 = (torch.randn((H, 32, 32), device="cuda", dtype=torch.float64, generator=g) / math.sqrt(32)).requires_grad_()
        w2 = (torch.randn((H, 16, 32), device="cuda", dtype=torch.float64, generator=g) / math.sqrt(32)).requires_grad_()
        mu0 = (torch.randn((H, 16, 16), device="cuda", dtype=torch.float64, generator=g) * 0.1).requires_grad_()
        iw = torch.rand((B, H, 16), device="cuda", dtype=torch.float64, generator=g).requires_grad_()
        is_ = (torch.randn((B, H, 16, 16), device="cuda", dtype=torch.float64, generator=g) * 0.25).requires_grad_()
        rst = (torch.rand((B, T), device="cuda", generator=g) > 0.88).float()
        if T > 1:
            rst[0, 0] = 1.0
            rst[1, T // 2] = 1.0

        y_ref, w_ref, s_ref, p_ref = pytorch_ursm_scan(P_perm, drive, aw, w1, w2, mu0, iw, is_, rst, collect_probs=True)
        gy = torch.randn_like(y_ref) / math.sqrt(y_ref.numel())
        gew = torch.randn_like(w_ref) / math.sqrt(w_ref.numel())
        ges = torch.randn_like(s_ref) / math.sqrt(s_ref.numel())
        gp = torch.randn_like(p_ref) / math.sqrt(p_ref.numel())
        args64 = (P_perm, drive, aw, w1, w2, mu0, iw, is_)
        grads_ref = torch.autograd.grad((y_ref, w_ref, s_ref, p_ref), args64, (gy, gew, ges, gp))

        args32 = tuple(t.detach().float().requires_grad_() for t in args64)
        y_tri, w_tri, s_tri, p_tri = triton_ursm_scan(*args32, rst, collect_probs=True)
        grads_tri = torch.autograd.grad((y_tri, w_tri, s_tri, p_tri), args32, (gy.float(), gew.float(), ges.float(), gp.float()))

        fwd_err = max(
            (y_tri - y_ref.float()).abs().max().item(),
            (w_tri - w_ref.float()).abs().max().item(),
            (s_tri - s_ref.float()).abs().max().item(),
            (p_tri - p_ref.float()).abs().max().item(),
        )
        grad_err = max((gt - gr.float()).abs().max().item() for gt, gr in zip(grads_tri, grads_ref, strict=True))
        assert fwd_err <= 1e-5, f"URSM T={T} fwd_err={fwd_err}"
        assert grad_err <= 2e-4, f"URSM T={T} grad_err={grad_err}"
        report[f"T{T}"] = dict(fwd_max_abs=fwd_err, grad_max_abs=grad_err)
    log(f"URSM FP64 parity PASS: {report}")
    return report


def verify_backbone_streaming_and_reset() -> dict[str, float]:
    log("Testing NeuroFieldV8Backbone chunk-streaming parity & reset isolation...")
    torch.manual_seed(202612073)
    core = NeuroFieldV8Backbone(width=64, inner=128, layers=2).cuda()
    with torch.no_grad():
        for block in core.blocks:
            block.conv_weight[:, :3].copy_(block.conv_weight.new_tensor([0.02, -0.03, 0.01]))

    x = torch.randn((3, 19, 64), device="cuda", requires_grad=True)
    reset = torch.zeros((3, 19), device="cuda", dtype=torch.bool)
    reset[0, 18] = True
    reset[1, 17] = True
    reset[2, 0] = True
    init0 = core.initial(3, "cuda")
    initial = StateV8(
        M=(init0.M + 0.1 * torch.randn_like(init0.M)).detach().requires_grad_(),
        S=torch.cat((
            torch.rand_like(init0.S[..., :1]).abs(),
            0.2 * torch.randn_like(init0.S[..., 1:]),
        ), dim=-1).detach().requires_grad_(),
        conv_tail=(0.2 * torch.randn_like(init0.conv_tail)).detach().requires_grad_(),
    )

    y_ref, st_ref, tr_ref = core(x, initial, reset, trace=True, reference=True)
    y_tri, st_tri, tr_tri = core(x, initial, reset, trace=True, reference=False)

    # Chunked streaming: 7 + 5 + 7 = 19
    ys_chunk, probs_chunk = [], []
    cur = initial
    for sl in (slice(0, 7), slice(7, 12), slice(12, 19)):
        yc, cur, tc = core(x[:, sl], cur, reset[:, sl], trace=True, reference=False)
        ys_chunk.append(yc)
        probs_chunk.append(tc.mode_probs)
    y_chk = torch.cat(ys_chunk, dim=1)
    p_chk = torch.cat(probs_chunk, dim=1)

    tri_vs_ref = max(
        (y_tri - y_ref).abs().max().item(),
        *(torch.max((a - b).abs()).item() for a, b in zip(st_tri, st_ref, strict=True)),
        (tr_tri.mode_probs - tr_ref.mode_probs).abs().max().item(),
    )
    chunk_vs_full = max(
        (y_chk - y_tri).abs().max().item(),
        *(torch.max((a - b).abs()).item() for a, b in zip(cur, st_tri, strict=True)),
        (p_chk - tr_tri.mode_probs).abs().max().item(),
    )

    # Gradient parity tri vs ref
    targets = (x, *initial, *core.parameters())
    g_tri = torch.autograd.grad((y_tri.square().mean(), *(t.square().mean() for t in st_tri)), targets, retain_graph=True)
    g_ref = torch.autograd.grad((y_ref.square().mean(), *(t.square().mean() for t in st_ref)), targets, retain_graph=True)
    grad_err = max((gt - gr).abs().max().item() for gt, gr in zip(g_tri, g_ref, strict=True))

    # NaN poison reset isolation
    for row, cut, empty_taps in ((0, 18, 2), (1, 17, 1)):
        assert torch.allclose(st_tri.conv_tail[row, :, :empty_taps], torch.zeros_like(st_tri.conv_tail[row, :, :empty_taps]))
        with torch.no_grad():
            poison_x = x.detach().clone()
            poison_x[row, :cut] = torch.nan
            poison_s = StateV8(*(t.detach().clone() for t in initial))
            for t in poison_s:
                t[row].fill_(torch.nan)
            py, pst, _ = core(poison_x, poison_s, reset, reference=False)
            assert torch.equal(py[row, cut:], y_tri[row, cut:].detach())
            for a, b in zip(pst, st_tri, strict=True):
                assert torch.equal(a[row], b[row].detach())
        loss = y_tri[row, cut:].square().mean() + sum(t[row].square().mean() for t in st_tri)
        gx, *gs = torch.autograd.grad(loss, (x, *initial), retain_graph=(row == 0))
        assert torch.count_nonzero(gx[row, :cut]) == 0
        assert all(torch.count_nonzero(g[row]) == 0 for g in gs)

    assert tri_vs_ref <= 1e-4, f"tri_vs_ref={tri_vs_ref}"
    assert chunk_vs_full <= 1e-4, f"chunk_vs_full={chunk_vs_full}"
    assert grad_err <= 2e-4, f"grad_err={grad_err}"
    out = dict(tri_vs_ref_max_abs=tri_vs_ref, chunk_vs_full_max_abs=chunk_vs_full, grad_max_abs=grad_err)
    log(f"Backbone streaming & reset PASS: {out}")
    return out


class V8StreamAdapter(nn.Module):
    def __init__(self, core: NeuroFieldV8Backbone):
        super().__init__()
        self.core = core
        self.width = core.width

    def forward(self, x: torch.Tensor, state=None, reset=None):
        y, state, _ = self.core(x, state, reset)
        return y, state


def build_v8_for_orthobench(task: str, width: int, inner: int, layers: int) -> nn.Module:
    core = NeuroFieldV8Backbone(width=width, inner=inner, layers=layers)
    model = v2.recipe.v3.public.make_model(v2.recipe.v3.TASKS[task], "AxiomNet", width)
    model.backbone = v1.SequenceAdapter(core)
    return model


def run_orthobench_single_seed(task: str, seed: int = 0) -> dict[str, object]:
    budget = parameter_budgets()[task]
    width = 48 if task in (PARITY, A4) else 64
    layers = 4
    inner, n_params = choose_inner(lambda inn: build_v8_for_orthobench(task, width, inn, layers), budget)
    lr = v2.SETTINGS[task][3]
    out_dir = Path("/tmp/nfv8_verify") / task / f"s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Running {task} s{seed}: width={width} inner={inner} layers={layers} params={n_params:,}/{budget:,} lr={lr}")
    run = v2.Supervised(task, seed, out_dir, lambda: build_v8_for_orthobench(task, width, inner, layers), n_params, lr)
    if task == MQAR:
        res = v1.mqar(run)
    else:
        res = v1.tracking(run)
    key = "L256" if task == PARITY else ("L128" if task == A4 else "mean")
    val = float(res["test"][key]) * (100.0 if task == PARITY else 100.0)
    log(f"Done {task} s{seed}: test={res['test']} | elapsed={res.get('elapsed_seconds', 0):.1f}s")
    return dict(task=task, seed=seed, width=width, inner=inner, layers=layers, parameters=n_params, budget=budget, test=res["test"], score_pct=val)


class ListOpsClassifier(nn.Module):
    def __init__(self, inner: int):
        super().__init__()
        self.input = nn.Embedding(17, 64)
        self.core = NeuroFieldV8Backbone(width=64, inner=inner, layers=4)
        self.norm = nn.RMSNorm(64, eps=1e-6)
        self.output = nn.Linear(64, 10)

    def forward(self, tokens: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
        x = self.input(tokens)
        y, _, _ = self.core(x)
        y = y * torch.rsqrt(1.0 + (y / 1024.0).square())
        h = y.gather(1, ends[:, None, None].expand(-1, 1, 64)).squeeze(1)
        return self.output(self.norm(h)).float()


def list_batches(data: ListOpsData, split: str, seed: int):
    x, y, lengths = data.splits[split]
    order = torch.arange(len(y), device="cuda")
    is_train = split == "train"
    if is_train:
        g = torch.Generator(device="cuda").manual_seed(seed)
        order = torch.randperm(len(y), device="cuda", generator=g)[:24_000]
    order = order[lengths[order].argsort(stable=True)]
    packs = list(order.split(32))
    ends = [lengths[ids].long() - 1 for ids in packs]
    size_choices = (128, 256, 384, 512, 768, 1024, 1536, 2000)
    max_lens = torch.stack([es.max() for es in ends]).cpu().tolist()
    batch_sizes = [next(s for s in size_choices if s > ln) for ln in max_lens]
    batch_order = torch.randperm(len(packs), generator=torch.Generator().manual_seed(seed + 900)).tolist() if is_train else range(len(packs))
    return [(x[packs[i], :batch_sizes[i]].long(), y[packs[i]].long(), ends[i]) for i in batch_order]


@torch.inference_mode()
def eval_listops(model: ListOpsClassifier, batches, collect_modes: bool = False):
    model.eval()
    for b in model.core.blocks:
        b.collect_trace = collect_modes
    correct, count = 0, 0
    layer_modes = [torch.zeros((b.slot_heads, 4), device="cuda") for b in model.core.blocks]
    n_batches = 0
    for x, y, ends in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x, ends).argmax(-1)
        correct += int((pred == y).sum().item())
        count += y.numel()
        if collect_modes:
            for idx, b in enumerate(model.core.blocks):
                if b.last_mode_probs is not None:
                    layer_modes[idx] += b.last_mode_probs
            n_batches += 1
    for b in model.core.blocks:
        b.collect_trace = False
    model.train()
    out = dict(accuracy=correct / count, targets=count)
    if collect_modes and n_batches > 0:
        out["ursm_mode_probs"] = [
            dict(zip(("perm", "hold", "push", "pop"), (m / n_batches).mean(0).tolist(), strict=True))
            for m in layer_modes
        ]
    return out


def run_listops_ep1(seed: int = 0) -> dict[str, object]:
    data = ListOpsData("cuda")
    train_b = list_batches(data, "train", seed)
    valid_b = list_batches(data, "valid", 0)
    test_b = list_batches(data, "test", 0)
    inner, n_params = choose_inner(lambda inn: ListOpsClassifier(inn), 300_000)
    torch.manual_seed(seed)
    model = ListOpsClassifier(inner).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, fused=True)
    log(f"Running ListOps 1-epoch (750 steps): inner={inner} params={n_params:,}")
    t0 = time.monotonic()
    loss_sum = 0.0
    for step, (x, y, ends) in enumerate(train_b, 1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x, ends), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        opt.step()
        loss_sum += float(loss.detach())
        if step % 250 == 0:
            val = eval_listops(model, valid_b)
            log(f"  ListOps step {step}/750: avg_loss={loss_sum/250:.4f} valid={val['accuracy']:.2%}")
            loss_sum = 0.0
    elapsed = time.monotonic() - t0
    val = eval_listops(model, valid_b, collect_modes=True)
    tst = eval_listops(model, test_b, collect_modes=True)
    log(f"Done ListOps ep1: valid={val['accuracy']:.2%} test={tst['accuracy']:.2%} ({elapsed:.1f}s) modes={tst['ursm_mode_probs']}")
    return dict(parameters=n_params, inner=inner, steps=len(train_b), train_seconds=elapsed, valid=val, test=tst)


class V8Stage2Model(nn.Module):
    def __init__(self, d_model: int = 128, inner: int = 256, n_layers: int = 2, num_classes: int = 16):
        super().__init__()
        self.embedder = TokenEmbedder(d_model=d_model)
        self.core = NeuroFieldV8Backbone(width=d_model, inner=inner, layers=n_layers)
        self.norm = nn.RMSNorm(d_model, eps=1e-6)
        self.cls0 = nn.Linear(d_model, num_classes)
        self.cls1 = nn.Linear(d_model, num_classes)

    def forward(self, tokens: torch.Tensor, reset: torch.Tensor | None = None, state=None, trace: bool = False):
        h = self.embedder(tokens)
        out, new_state, tr = self.core(h, state=state, reset=reset, trace=trace)
        normed = self.norm(out)
        return self.cls0(normed), self.cls1(normed), new_state, tr


def eval_stage2b(model: V8Stage2Model, device: torch.device) -> dict[str, object]:
    model.eval()
    main_strata, unseen = generate_test_dataset(seed=20260, n_strat=200)
    strata_scores, moved_hits, cf_misedits, cf_both = [], [], [], []
    perm_modes = []
    with torch.no_grad():
        for task in TASK_NAMES:
            for L in TEST_LENGTHS:
                samples = main_strata[(task, L)]
                N = len(samples)
                toks = torch.from_numpy(np.stack([s["tokens"] for s in samples], axis=0)).to(device)
                rst = torch.zeros((N, L - 1), dtype=torch.float32, device=device)
                rst[:, 0] = 1.0
                _, _, states_prev, tr = model(toks[:, :-1], reset=rst, trace=(task == "extrap"))
                if task == "extrap" and tr is not None:
                    perm_mask = (toks[:, :-1, 0] == OP_PERM)
                    if perm_mask.any():
                        perm_modes.append(tr.mode_probs[perm_mask].mean(dim=(0, 1, 2)))
                rst_1 = torch.zeros((N, 1), dtype=torch.float32, device=device)
                l0, l1, _, _ = model(toks[:, -1:], reset=rst_1, state=states_prev)
                p0 = l0[:, 0].argmax(-1).cpu().numpy()
                p1 = l1[:, 0].argmax(-1).cpu().numpy()
                y0 = np.array([s["y0"] for s in samples], dtype=np.int64)
                y1 = np.array([s["y1"] for s in samples], dtype=np.int64)
                if task == "dual":
                    sc = ((p0 == y0) & (p1 == y1)).astype(np.float64)
                elif task in ("attr_corr", "cf"):
                    u_toks = torch.from_numpy(np.stack([s["meta"]["untouched_token"] for s in samples], axis=0)).unsqueeze(1).to(device)
                    lu, _, _, _ = model(u_toks, reset=rst_1, state=states_prev)
                    pu = lu[:, 0].argmax(-1).cpu().numpy()
                    yu = np.array([s["meta"]["untouched_target"] for s in samples], dtype=np.int64)
                    ed = (p0 == y0).astype(np.float64)
                    un = (pu == yu).astype(np.float64)
                    sc = 0.5 * ed + 0.5 * un
                    if task == "cf":
                        cf_misedits.extend((1.0 - un).tolist())
                        cf_both.extend((ed * un).tolist())
                else:
                    sc = (p0 == y0).astype(np.float64)
                    mm = np.array([bool(s["meta"]["moved"]) for s in samples], dtype=bool)
                    if mm.any():
                        moved_hits.extend(sc[mm].tolist())
                strata_scores.append(sc.tolist())
        unseen_hits = []
        for L in TEST_LENGTHS:
            us = unseen[L]
            toks = torch.from_numpy(np.stack([s["tokens"] for s in us], axis=0)).to(device)
            rst = torch.zeros((len(us), L), dtype=torch.float32, device=device)
            rst[:, 0] = 1.0
            l0, _, _, _ = model(toks, reset=rst)
            pred = l0[:, -1].argmax(-1).cpu().numpy()
            y0 = np.array([s["y0"] for s in us], dtype=np.int64)
            unseen_hits.extend((pred == y0).astype(np.float64).tolist())

    mode_mean = torch.stack(perm_modes).mean(0).tolist() if perm_modes else [0.0] * 4
    model.train()
    return dict(
        overall_acc=float(np.mean(strata_scores)),
        extrap_moved_acc=float(np.mean(moved_hits)),
        unseen_extrap_acc=float(np.mean(unseen_hits)),
        cf_both_acc=float(np.mean(cf_both)),
        cf_misedit_rate=float(np.mean(cf_misedits)),
        ursm_mode_on_perm=dict(zip(("perm", "hold", "push", "pop"), mode_mean, strict=True)),
    )


def run_stage2b_check(seed: int = 0, steps: int = 10_000, batch_size: int = 128) -> dict[str, object]:
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    model = V8Stage2Model(d_model=128, inner=256, n_layers=2).to(dev)
    params = sum(p.numel() for p in model.parameters())
    data1 = pack_train_dataset(generate_train_dataset(seed=seed, stage=1, n_per_task=2000), device=dev, max_len=16)
    data2 = pack_train_dataset(generate_train_dataset(seed=seed, stage=2, n_per_task=25000), device=dev, max_len=16)
    stage1_end = int(0.2 * steps)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    shuf = torch.Generator(device="cpu").manual_seed(5000 + seed)
    o1 = torch.randperm(data1["tokens"].shape[0], generator=shuf).to(dev)
    o2 = torch.randperm(data2["tokens"].shape[0], generator=shuf).to(dev)
    p1, p2 = 0, 0
    log(f"Running Stage 2B ({steps} steps, batch={batch_size}, params={params:,})...")
    t0 = time.monotonic()
    for step in range(steps):
        lr = 1e-3 * (step + 1) / 500.0 if step < 500 else 1e-4 + 9e-4 * 0.5 * (1.0 + math.cos(math.pi * (step - 500) / max(1, steps - 500)))
        for g in opt.param_groups:
            g["lr"] = lr
        if step < stage1_end:
            if p1 + batch_size > o1.numel():
                o1 = torch.randperm(data1["tokens"].shape[0], generator=shuf).to(dev)
                p1 = 0
            idx = o1[p1:p1 + batch_size]
            p1 += batch_size
            src = data1
        else:
            if p2 + batch_size > o2.numel():
                o2 = torch.randperm(data2["tokens"].shape[0], generator=shuf).to(dev)
                p2 = 0
            idx = o2[p2:p2 + batch_size]
            p2 += batch_size
            src = data2

        opt.zero_grad(set_to_none=True)
        l0, l1, _, _ = model(src["tokens"][idx], reset=src["reset_mask"][idx])
        lvec = torch.where(
            src["is_dual"][idx],
            F.cross_entropy(l0[:, -1], src["y0"][idx], reduction="none") + F.cross_entropy(l1[:, -1], src["y1"][idx], reduction="none"),
            F.cross_entropy(l0[:, -1], src["y0"][idx], reduction="none"),
        )
        loss = lvec.mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 2500 == 0:
            log(f"  Stage 2B step {step+1}/{steps}: loss={loss.item():.4f}")
    elapsed = time.monotonic() - t0
    ev = eval_stage2b(model, dev)
    log(f"Done Stage 2B ({elapsed:.1f}s): overall={ev['overall_acc']:.4f} moved={ev['extrap_moved_acc']:.4f} "
        f"unseen={ev['unseen_extrap_acc']:.4f} cf_misedit={ev['cf_misedit_rate']:.4f} modes={ev['ursm_mode_on_perm']}")
    return dict(parameters=params, steps=steps, train_seconds=elapsed, **ev)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parity-only", action="store_true")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    before = protected_snapshot()
    report = dict(status="running", device=torch.cuda.get_device_name(0), protected_count=len(before))

    try:
        report["fp64_gdso_parity"] = verify_gdso_fp64()
        report["fp64_ursm_parity"] = verify_ursm_fp64()
        report["backbone_streaming_reset"] = verify_backbone_streaming_and_reset()

        if not args.parity_only:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            # Keep deterministic off only if needed; v8 kernels use gather/tl.dot cleanly
            report["orthobench"] = {}
            for task in (PARITY, A4, MQAR):
                report["orthobench"][task] = run_orthobench_single_seed(task, seed=0)
            report["listops_ep1"] = run_listops_ep1(seed=0)
            report["stage2b"] = run_stage2b_check(seed=0, steps=10_000, batch_size=128)

        report["status"] = "completed"
    finally:
        after = protected_snapshot()
        report["protected_all_unchanged"] = (before == after)
        OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        log(f"Saved {OUT} | protected_all_unchanged={report['protected_all_unchanged']} | status={report['status']}")


if __name__ == "__main__":
    main()
