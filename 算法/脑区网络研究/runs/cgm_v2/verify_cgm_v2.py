"""Gate 1 verification for CGM v2 (Dual-Channel Fusion):
1. FP64 lab-frame step-by-step reference vs co-moving pullback vs Triton fwd/bwd
   across (H=3: H_mem=1, H_rot=2) and (H=4: H_mem=2, H_rot=2) and T in {1, 7, 8, 9, 16, 32, 64} with random resets.
2. Streaming split equivalence (T=64 split 1+7+15+41 and step-by-step T=1) + zero-grad across reset.
3. Long-sequence (T=512) FP32 perturbation amplification check.
"""

from __future__ import annotations

from pathlib import Path
import sys
import types
from typing import Any

if sys.platform == "win32" and "fcntl" not in sys.modules:
    sys.modules["fcntl"] = types.ModuleType("fcntl")

import torch

from runs.neurofield_audit.common import atomic_write_json, protected_snapshot, setup_gpu  # noqa: E402
from .cgm_v2_model import CGMv2Backbone, split_heads
from .cgm_v2_ops import (
    block_diag_from_4x4,
    make_dual_init_M,
    polarize_quat_blocks,
    pullback_so4,
    pytorch_cgm_v2_lab_reference,
    quat_pair_to_mat4,
    triton_cgm_v2_scan,
)

OUT = Path(__file__).with_name("gate1_cgm_v2_results.json")


def _make_scan_inputs(B: int, T: int, base_H: int, with_reset: bool, seed: int):
    h_mem, h_rot = split_heads(base_H)
    H = h_mem + h_rot
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randn(B, T, H, 16, device="cuda", generator=g, dtype=torch.float64)
    k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-12)
    q = torch.randn(B, T, H, 16, device="cuda", generator=g, dtype=torch.float64)
    q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-12)
    v = torch.randn(B, T, H, 16, device="cuda", generator=g, dtype=torch.float64) * 0.5

    al_mem = torch.sigmoid(torch.randn(B, T, h_mem, device="cuda", generator=g, dtype=torch.float64) + 1.5)
    al_rot = torch.sigmoid(torch.randn(B, T, h_rot, 4, device="cuda", generator=g, dtype=torch.float64) + 1.5)
    beta = 2.0 * torch.sigmoid(torch.randn(B, T, H, device="cuda", generator=g, dtype=torch.float64))

    reset = torch.zeros(B, T, device="cuda", dtype=torch.float64)
    if with_reset and T >= 4:
        reset[0, T // 3] = 1.0
        if B > 1 and T >= 9:
            reset[1, 7] = 1.0
            reset[1, min(T - 1, 8)] = 1.0

    M_init = make_dual_init_M(B, h_mem, h_rot, torch.float64, "cuda")
    M_init = M_init + torch.randn(B, H, 16, 16, device="cuda", generator=g, dtype=torch.float64) * 0.2

    lr = torch.randn(B, T, h_rot, 4, 2, 4, device="cuda", generator=g, dtype=torch.float64) * 0.4
    lr[..., 0] += 1.0
    lr = lr / torch.sqrt(lr.square().sum(-1, keepdim=True) + 1e-12)

    return dict(
        H=H, h_mem=h_mem, h_rot=h_rot,
        k=k, q=q, v=v, al_mem=al_mem, al_rot=al_rot, beta=beta,
        reset=reset, M_init=M_init, lr_raw=lr,
    )


def verify_scan_parity() -> dict[str, Any]:
    results = {}
    configs = [
        ("H3_mem3_rot1", 3),
        ("H4_mem4_rot1", 4),
    ]
    lengths = (1, 7, 8, 9, 16, 32, 64)
    for name, base_H in configs:
        per_len = {}
        for idx, T in enumerate(lengths):
            B = 2
            inp = _make_scan_inputs(B, T, base_H, with_reset=(T >= 8), seed=100 + idx + base_H * 13)
            H, h_mem, h_rot = inp["H"], inp["h_mem"], inp["h_rot"]

            # 1. FP64 lab-frame reference
            k64 = inp["k"].clone().requires_grad_(True)
            q64 = inp["q"].clone().requires_grad_(True)
            v64 = inp["v"].clone().requires_grad_(True)
            alm64 = inp["al_mem"].clone().requires_grad_(True)
            alr64 = inp["al_rot"].clone().requires_grad_(True)
            be64 = inp["beta"].clone().requires_grad_(True)
            Mi64 = inp["M_init"].clone().requires_grad_(True)
            lr64 = inp["lr_raw"].clone().requires_grad_(True)
            req64 = [k64, q64, v64, alm64, alr64, be64, Mi64, lr64]

            av64 = torch.cat(
                (
                    alm64.unsqueeze(-1).expand(-1, -1, -1, 16),
                    alr64.unsqueeze(-1).expand(-1, -1, -1, -1, 4).reshape(B, T, h_rot, 16),
                ),
                dim=2,
            )
            lr64_n = lr64 / torch.sqrt(lr64.square().sum(-1, keepdim=True) + 1e-12)
            lr64_p = polarize_quat_blocks(lr64_n, use_triton=False)
            l64, r64 = lr64_p.unbind(-2)
            Q_step64 = block_diag_from_4x4(quat_pair_to_mat4(l64, r64))

            y_lab, M_lab = pytorch_cgm_v2_lab_reference(
                k64, q64, v64, Q_step64, av64, be64, inp["reset"], Mi64, h_mem=h_mem,
            )

            # 2. FP32 Triton via co-moving pullback
            k32 = inp["k"].float().detach().requires_grad_(True)
            q32 = inp["q"].float().detach().requires_grad_(True)
            v32 = inp["v"].float().detach().requires_grad_(True)
            alm32 = inp["al_mem"].float().detach().requires_grad_(True)
            alr32 = inp["al_rot"].float().detach().requires_grad_(True)
            be32 = inp["beta"].float().detach().requires_grad_(True)
            Mi32 = inp["M_init"].float().detach().requires_grad_(True)
            lr32 = inp["lr_raw"].float().detach().requires_grad_(True)
            req32 = [k32, q32, v32, alm32, alr32, be32, Mi32, lr32]

            av32 = torch.cat(
                (
                    alm32.unsqueeze(-1).expand(-1, -1, -1, 16),
                    alr32.unsqueeze(-1).expand(-1, -1, -1, -1, 4).reshape(B, T, h_rot, 16),
                ),
                dim=2,
            )
            lr32_n = lr32 / torch.sqrt(lr32.square().sum(-1, keepdim=True) + 1e-12)
            lr32_p = polarize_quat_blocks(lr32_n, use_triton=True)
            l32, r32 = lr32_p.unbind(-2)
            rst32 = inp["reset"].float() if T >= 8 else None
            kt_rot32, qt_rot32, Q_end_T_rot32 = pullback_so4(
                k32[:, :, h_mem:], q32[:, :, h_mem:], l32, r32, rst32, 0
            )
            k_scan32 = torch.cat((k32[:, :, :h_mem], kt_rot32), dim=2)
            q_scan32 = torch.cat((q32[:, :, :h_mem], qt_rot32), dim=2)

            y_tri, M_tri = triton_cgm_v2_scan(
                k_scan32, q_scan32, v32, av32, be32, Q_end_T_rot32, rst32, Mi32, 0, h_mem=h_mem,
            )

            fwd_err_y = (y_tri - y_lab.float()).abs().max().item()
            fwd_err_M = (M_tri - M_lab.float()).abs().max().item()
            fwd_err = max(fwd_err_y, fwd_err_M)

            g = torch.Generator(device="cuda").manual_seed(999 + T)
            up_y = torch.randn(B, T, H, 16, device="cuda", generator=g, dtype=torch.float64) * 0.1
            up_M = torch.randn(B, H, 16, 16, device="cuda", generator=g, dtype=torch.float64) * 0.1

            loss64 = (y_lab * up_y).sum() + (M_lab * up_M).sum()
            grads64 = torch.autograd.grad(loss64, req64, allow_unused=True)

            loss32 = (y_tri * up_y.float()).sum() + (M_tri * up_M.float()).sum()
            grads32 = torch.autograd.grad(loss32, req32, allow_unused=True)

            grad_errs = []
            for g32, g64 in zip(grads32, grads64):
                if g32 is None and g64 is None:
                    continue
                if g64 is None:
                    grad_errs.append(g32.abs().max().item())
                elif g32 is None:
                    grad_errs.append(g64.abs().max().item())
                else:
                    grad_errs.append((g32 - g64.float()).abs().max().item())
            grad_err = max(grad_errs)

            assert fwd_err < 1e-5, f"{name} T={T} fwd_err={fwd_err}"
            assert grad_err < 1e-4, f"{name} T={T} grad_err={grad_err}"
            per_len[f"T{T}"] = {"fwd_max_abs": fwd_err, "grad_max_abs": grad_err}
        results[name] = per_len
    return results


def verify_streaming_and_reset() -> dict[str, Any]:
    out = {}
    for name, width, heads in [("CGM-v2_W48_H3", 48, 3), ("CGM-v2_W64_H4", 64, 4), ("CGM-v2_W256_H16", 256, 16)]:
        torch.manual_seed(2026 + heads)
        bb = CGMv2Backbone(width=width, inner=width * 2, layers=2, heads=heads).cuda()
        x = torch.randn(2, 64, width, device="cuda")

        y_full_tri, st_full = bb(x, mode="triton")
        y_full_ref, st_ref = bb(x, mode="lab_ref")
        tri_vs_ref = max((y_full_tri - y_full_ref).abs().max().item(), (st_full.M - st_ref.M).abs().max().item())

        st = bb.initial(2, "cuda")
        parts = []
        pos = 0
        for seg in (1, 7, 15, 41):
            yp, st = bb(x[:, pos : pos + seg], state=st, mode="triton")
            parts.append(yp)
            pos += seg
        y_chunk = torch.cat(parts, dim=1)
        chunk_err = max((y_chunk - y_full_tri).abs().max().item(), (st.M - st_full.M).abs().max().item())

        st1 = bb.initial(2, "cuda")
        parts1 = []
        for t in range(64):
            yp, st1 = bb(x[:, t], state=st1, mode="triton")
            parts1.append(yp)
        y_step1 = torch.stack(parts1, dim=1)
        step1_err = max((y_step1 - y_full_tri).abs().max().item(), (st1.M - st_full.M).abs().max().item())

        xr = x.clone().detach().requires_grad_(True)
        rst = torch.zeros(2, 64, device="cuda")
        rst[:, 20] = 1.0
        yr, _ = bb(xr, reset=rst, mode="triton")
        loss_after = yr[:, 20:].square().sum()
        gx = torch.autograd.grad(loss_after, xr)[0]
        pre_reset_grad = gx[:, :20].abs().max().item()

        assert tri_vs_ref < 1e-5, (name, tri_vs_ref)
        assert chunk_err < 1e-5, (name, chunk_err)
        assert step1_err < 1e-5, (name, step1_err)
        assert pre_reset_grad == 0.0, (name, pre_reset_grad)
        out[name] = {
            "tri_vs_ref_max_abs": tri_vs_ref,
            "chunk_1_7_15_41_max_abs": chunk_err,
            "step1_max_abs": step1_err,
            "pre_reset_grad_max": pre_reset_grad,
        }
    return out


def verify_perturbation_stability() -> dict[str, Any]:
    """T=512 FP32 perturbation amplification check (1e-6 perturbation at t=0)."""
    out = {}
    for name, width, heads in [("CGM-v2_W48_H3", 48, 3), ("CGM-v2_W64_H4", 64, 4), ("CGM-v2_W256_H16", 256, 16)]:
        torch.manual_seed(77 + heads)
        bb = CGMv2Backbone(width=width, inner=width * 2, layers=4, heads=heads).cuda()
        bb.eval()
        with torch.inference_mode():
            x0 = torch.randn(2, 512, width, device="cuda")
            x1 = x0.clone()
            x1[:, 0, :] += 1e-6
            y0, s0 = bb(x0, mode="triton")
            y1, s1 = bb(x1, mode="triton")
            out_amp = (y1[:, -1] - y0[:, -1]).abs().max().item() / 1e-6
            state_amp = (s1.M - s0.M).abs().max().item() / 1e-6

            st_p = bb.initial(2, "cuda")
            st_p = st_p._replace(M=st_p.M + 1e-6 * torch.randn_like(st_p.M))
            _, s0_i = bb(x0, mode="triton")
            _, s1_i = bb(x0, state=st_p, mode="triton")
            init_amp = (s1_i.M - s0_i.M).abs().max().item() / 1e-6
        assert torch.isfinite(y0).all() and out_amp < 10.0 and state_amp < 10.0 and init_amp < 10.0, (
            name, out_amp, state_amp, init_amp
        )
        out[name] = {
            "t512_input_out_amp": out_amp,
            "t512_input_state_amp": state_amp,
            "t512_init_state_amp": init_amp,
        }
    return out


def main() -> None:
    rt = setup_gpu("5070")
    cnt_b, sha_b = protected_snapshot()
    scan_parity = verify_scan_parity()
    streaming = verify_streaming_and_reset()
    stability = verify_perturbation_stability()
    cnt_a, sha_a = protected_snapshot()
    assert cnt_b == cnt_a and sha_b == sha_a, "Protected files modified!"

    payload = {
        "experiment": "gate1_cgm_v2",
        "status": "completed",
        "runtime": rt,
        "protected_before": {"count": cnt_b, "sha256": sha_b},
        "scan_parity_vs_fp64_lab": scan_parity,
        "streaming_and_reset": streaming,
        "fp32_perturbation_t512": stability,
        "protected_after": {"count": cnt_a, "sha256": sha_a},
        "protected_unchanged": True,
    }
    atomic_write_json(OUT, payload)
    print("GATE 1 PASS:", OUT)
    for k, v in streaming.items():
        print(" ", k, v)
    for k, v in stability.items():
        print(" ", k, v)


if __name__ == "__main__":
    main()
