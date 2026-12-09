"""Gate 1 verification for CGM v1:
1. FP64 lab-frame step-by-step reference vs co-moving pullback vs Triton fwd/bwd
   across CGM-SO4, CGM-SO4-noObs, CGM-SO8 and T in {1, 7, 8, 9, 16, 32, 64} with random resets.
2. Streaming split equivalence (T=64 split 1+7+15+41 and step-by-step T=1) + zero-grad across reset.
3. Long-sequence (T=512) FP32 perturbation amplification check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from runs.neurofield_audit.common import atomic_write_json, protected_snapshot, setup_n1x  # noqa: E402
from .cgm_model import CGMBackbone
from .cgm_ops import (
    block_diag_from_4x4,
    block_diag_from_8x8,
    cayley_so8,
    pullback_so4,
    pullback_so8,
    pytorch_cgm_comoving_reference,
    pytorch_cgm_lab_reference,
    quat_pair_to_mat4,
    triton_cgm_scan,
)

OUT = Path(__file__).with_name("gate1_cgm_results.json")


def _make_scan_inputs(B: int, T: int, H: int, gauge_dim: int, enable_observer: bool, with_reset: bool, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randn(B, T, H, 16, device="cuda", generator=g, dtype=torch.float64)
    k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-12)
    q = torch.randn(B, T, H, 16, device="cuda", generator=g, dtype=torch.float64)
    q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-12)
    v = torch.randn(B, T, H, 16, device="cuda", generator=g, dtype=torch.float64) * 0.5
    n_blocks = 16 // gauge_dim
    al_grp = torch.sigmoid(torch.randn(B, T, H, n_blocks, device="cuda", generator=g, dtype=torch.float64) + 1.5)
    beta = 2.0 * torch.sigmoid(torch.randn(B, T, H, device="cuda", generator=g, dtype=torch.float64))

    reset = torch.zeros(B, T, device="cuda", dtype=torch.float64)
    if with_reset and T >= 4:
        reset[0, T // 3] = 1.0
        if B > 1 and T >= 9:
            reset[1, 7] = 1.0
            reset[1, min(T - 1, 8)] = 1.0

    M_init = torch.randn(B, H, 16, 16, device="cuda", generator=g, dtype=torch.float64) * 0.2
    h_init = torch.randn(B, H, 16, device="cuda", generator=g, dtype=torch.float64) * 0.3
    ys_init = torch.randn(B, H, 16, device="cuda", generator=g, dtype=torch.float64) * 0.2
    es_init = torch.randn(B, H, 16, device="cuda", generator=g, dtype=torch.float64) * 0.2
    cnt_init = torch.zeros(B, device="cuda", dtype=torch.float64)

    if gauge_dim == 4:
        lr = torch.randn(B, T, H, 4, 2, 4, device="cuda", generator=g, dtype=torch.float64) * 0.4
        lr[..., 0] += 1.5
        lr = lr / torch.sqrt(lr.square().sum(-1, keepdim=True) + 1e-12)
        frame_raw = lr
    else:
        skew = torch.randn(B, T, H, 2, 28, device="cuda", generator=g, dtype=torch.float64) * 0.15
        frame_raw = skew

    z_all = torch.sigmoid(torch.randn(B, T, H, 16, device="cuda", generator=g, dtype=torch.float64))
    r_all = torch.tanh(torch.randn(B, T, H, 16, device="cuda", generator=g, dtype=torch.float64))
    W_h = torch.randn(H, 16, 16, device="cuda", generator=g, dtype=torch.float64) * 0.2
    U_y = torch.randn(H, 16, 16, device="cuda", generator=g, dtype=torch.float64) * 0.2
    U_e = torch.randn(H, 16, 16, device="cuda", generator=g, dtype=torch.float64) * 0.2
    obs_rms = torch.ones(H, 16, device="cuda", dtype=torch.float64) + 0.1 * torch.randn(H, 16, device="cuda", generator=g, dtype=torch.float64)
    W_obs_l = torch.randn(H, 4, 3, 16, device="cuda", generator=g, dtype=torch.float64) * 0.15
    W_obs_r = torch.randn(H, 4, 3, 16, device="cuda", generator=g, dtype=torch.float64) * 0.15
    gamma_h = torch.randn(H, 16, device="cuda", generator=g, dtype=torch.float64) * 0.25

    return dict(
        k=k, q=q, v=v, al_grp=al_grp, beta=beta, reset=reset,
        M_init=M_init, h_init=h_init, ys_init=ys_init, es_init=es_init, cnt_init=cnt_init,
        frame_raw=frame_raw, z_all=z_all, r_all=r_all,
        W_h=W_h, U_y=U_y, U_e=U_e, obs_rms=obs_rms, W_obs_l=W_obs_l, W_obs_r=W_obs_r, gamma_h=gamma_h,
    )


def verify_scan_parity() -> dict[str, Any]:
    results = {}
    configs = [
        ("CGM-SO4", 4, True),
        ("CGM-SO4-noObs", 4, False),
        ("CGM-SO8", 8, True),
    ]
    lengths = (1, 7, 8, 9, 16, 32, 64)
    tri_idx = torch.triu_indices(8, 8, offset=1, device="cuda")
    for name, gauge_dim, enable_obs in configs:
        per_len = {}
        for idx, T in enumerate(lengths):
            B, H = 2, 3
            inp = _make_scan_inputs(B, T, H, gauge_dim, enable_obs, with_reset=(T >= 8), seed=100 + idx + gauge_dim)
            req64 = [
                inp["k"].clone().requires_grad_(True),
                inp["q"].clone().requires_grad_(True),
                inp["v"].clone().requires_grad_(True),
                inp["al_grp"].clone().requires_grad_(True),
                inp["beta"].clone().requires_grad_(True),
                inp["M_init"].clone().requires_grad_(True),
                inp["h_init"].clone().requires_grad_(True),
                inp["frame_raw"].clone().requires_grad_(True),
            ]
            if enable_obs:
                req64.extend([
                    inp["W_h"].clone().requires_grad_(True),
                    inp["U_y"].clone().requires_grad_(True),
                    inp["U_e"].clone().requires_grad_(True),
                    inp["obs_rms"].clone().requires_grad_(True),
                    inp["W_obs_l"].clone().requires_grad_(True),
                    inp["W_obs_r"].clone().requires_grad_(True),
                    inp["gamma_h"].clone().requires_grad_(True),
                    inp["z_all"].clone().requires_grad_(True),
                    inp["r_all"].clone().requires_grad_(True),
                ])

            av64 = req64[3].unsqueeze(-1).expand(-1, -1, -1, -1, gauge_dim).reshape(B, T, H, 16)
            if gauge_dim == 4:
                fr64_n = req64[7] / torch.sqrt(req64[7].square().sum(-1, keepdim=True) + 1e-12)
                l64, r64 = fr64_n.unbind(-2)
                Q_step64 = block_diag_from_4x4(quat_pair_to_mat4(l64, r64))
            else:
                Q_step64 = block_diag_from_8x8(cayley_so8(req64[7], tri_idx[0], tri_idx[1]))

            y_lab, M_lab, h_lab, *_ = pytorch_cgm_lab_reference(
                req64[0], req64[1], req64[2], Q_step64, av64, req64[4], inp["reset"],
                req64[5], req64[6], inp["ys_init"], inp["es_init"], inp["cnt_init"], 0, enable_obs,
                req64[14] if enable_obs else None,
                req64[15] if enable_obs else inp["z_all"],
                req64[16] if enable_obs else inp["r_all"],
                req64[8] if enable_obs else None, req64[9] if enable_obs else None, req64[10] if enable_obs else None,
                req64[11] if enable_obs else None, req64[12] if enable_obs else None, req64[13] if enable_obs else None,
            )

            # 2. FP32 Triton via co-moving pullback
            k32 = inp["k"].float().detach().requires_grad_(True)
            q32 = inp["q"].float().detach().requires_grad_(True)
            v32 = inp["v"].float().detach().requires_grad_(True)
            al32 = inp["al_grp"].float().detach().requires_grad_(True)
            be32 = inp["beta"].float().detach().requires_grad_(True)
            Mi32 = inp["M_init"].float().detach().requires_grad_(True)
            hi32 = inp["h_init"].float().detach().requires_grad_(True)
            fr32 = inp["frame_raw"].float().detach().requires_grad_(True)
            req32 = [k32, q32, v32, al32, be32, Mi32, hi32, fr32]
            if enable_obs:
                Wh32 = inp["W_h"].float().detach().requires_grad_(True)
                Uy32 = inp["U_y"].float().detach().requires_grad_(True)
                Ue32 = inp["U_e"].float().detach().requires_grad_(True)
                rms32 = inp["obs_rms"].float().detach().requires_grad_(True)
                Wol32 = inp["W_obs_l"].float().detach().requires_grad_(True)
                Wor32 = inp["W_obs_r"].float().detach().requires_grad_(True)
                gam32 = inp["gamma_h"].float().detach().requires_grad_(True)
                z32 = inp["z_all"].float().detach().requires_grad_(True)
                r32 = inp["r_all"].float().detach().requires_grad_(True)
                req32.extend([Wh32, Uy32, Ue32, rms32, Wol32, Wor32, gam32, z32, r32])
            else:
                Wh32 = Uy32 = Ue32 = inp["W_h"].float()
                rms32 = gam32 = inp["obs_rms"].float()
                Wol32 = Wor32 = inp["W_obs_l"].float()
                z32 = inp["z_all"].float()
                r32 = inp["r_all"].float()

            av32 = al32.unsqueeze(-1).expand(-1, -1, -1, -1, gauge_dim).reshape(B, T, H, 16)
            if gauge_dim == 4:
                fr32_n = fr32 / torch.sqrt(fr32.square().sum(-1, keepdim=True) + 1e-12)
                l32, r32_f = fr32_n.unbind(-2)
                kt32, qt32, Q_end_T32 = pullback_so4(k32, q32, l32, r32_f, inp["reset"].float(), 0)
            else:
                Q_blocks32 = cayley_so8(fr32, tri_idx[0], tri_idx[1])
                kt32, qt32, Q_end_T32 = pullback_so8(k32, q32, Q_blocks32, inp["reset"].float(), 0)

            b_idx = [min(T, 8 * (c + 1)) - 1 for c in range((T + 7) // 8)]
            zc32 = z32[:, b_idx]
            rc32 = r32[:, b_idx]

            y_tri, M_tri, h_tri, *_ = triton_cgm_scan(
                kt32, qt32, v32, av32, be32, Q_end_T32, inp["reset"].float(),
                Mi32, hi32, inp["ys_init"].float(), inp["es_init"].float(), inp["cnt_init"].float(),
                zc32, rc32, Wh32, Uy32, Ue32, rms32, Wol32, Wor32, gam32,
                0, enable_obs,
            )

            fwd_err_y = (y_tri - y_lab.float()).abs().max().item()
            fwd_err_M = (M_tri - M_lab.float()).abs().max().item()
            fwd_err_h = (h_tri - h_lab.float()).abs().max().item()
            fwd_err = max(fwd_err_y, fwd_err_M, fwd_err_h)

            g = torch.Generator(device="cuda").manual_seed(999 + T)
            up_y = torch.randn(B, T, H, 16, device="cuda", generator=g, dtype=torch.float64) * 0.1
            up_M = torch.randn(B, H, 16, 16, device="cuda", generator=g, dtype=torch.float64) * 0.1
            up_h = torch.randn(B, H, 16, device="cuda", generator=g, dtype=torch.float64) * 0.1

            loss64 = (y_lab * up_y).sum() + (M_lab * up_M).sum() + (h_lab * up_h).sum()
            grads64 = torch.autograd.grad(loss64, req64, allow_unused=True)

            loss32 = (y_tri * up_y.float()).sum() + (M_tri * up_M.float()).sum() + (h_tri * up_h.float()).sum()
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
    for name, gauge_dim, enable_obs in [("CGM-SO4", 4, True), ("CGM-SO4-noObs", 4, False), ("CGM-SO8", 8, True)]:
        torch.manual_seed(2026 + gauge_dim)
        bb = CGMBackbone(width=64, inner=128, layers=2, heads=4, gauge_dim=gauge_dim, enable_observer=enable_obs).cuda()
        x = torch.randn(2, 64, 64, device="cuda")

        # Full forward (triton vs lab_ref)
        y_full_tri, st_full = bb(x, mode="triton")
        y_full_ref, st_ref = bb(x, mode="lab_ref")
        tri_vs_ref = max((y_full_tri - y_full_ref).abs().max().item(), (st_full.M - st_ref.M).abs().max().item())

        # Streaming split 1 + 7 + 15 + 41
        st = bb.initial(2, "cuda")
        parts = []
        pos = 0
        for seg in (1, 7, 15, 41):
            yp, st = bb(x[:, pos : pos + seg], state=st, mode="triton")
            parts.append(yp)
            pos += seg
        y_chunk = torch.cat(parts, dim=1)
        chunk_err = max((y_chunk - y_full_tri).abs().max().item(), (st.M - st_full.M).abs().max().item())

        # Step-by-step T=1 streaming
        st1 = bb.initial(2, "cuda")
        parts1 = []
        for t in range(64):
            yp, st1 = bb(x[:, t], state=st1, mode="triton")
            parts1.append(yp)
        y_step1 = torch.stack(parts1, dim=1)
        step1_err = max((y_step1 - y_full_tri).abs().max().item(), (st1.M - st_full.M).abs().max().item())

        # Reset boundary zero-gradient check (reset at t=20)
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
    for name, gauge_dim, enable_obs in [("CGM-SO4", 4, True), ("CGM-SO4-noObs", 4, False), ("CGM-SO8", 8, True)]:
        torch.manual_seed(77 + gauge_dim)
        bb = CGMBackbone(width=64, inner=128, layers=4, heads=4, gauge_dim=gauge_dim, enable_observer=enable_obs).cuda()
        bb.eval()
        with torch.inference_mode():
            x0 = torch.randn(2, 512, 64, device="cuda")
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
    rt = setup_n1x()
    cnt_b, sha_b = protected_snapshot()
    scan_parity = verify_scan_parity()
    streaming = verify_streaming_and_reset()
    stability = verify_perturbation_stability()
    cnt_a, sha_a = protected_snapshot()
    assert cnt_b == cnt_a and sha_b == sha_a, "Protected files modified!"

    payload = {
        "experiment": "gate1_cgm_v1",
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
