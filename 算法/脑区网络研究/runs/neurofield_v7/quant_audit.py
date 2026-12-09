"""Phase 2 Step 2: Save 1-seed v7.20 checkpoints and run progressive INT8 pseudo-quantization audit."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RESEARCH_ROOT = HERE.parents[1]
REPO_ROOT = HERE.parents[3]
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))

from runs.neurofield_v7 import orthobench_suite as obs  # noqa: E402
from runs.axiomnet_v1 import control  # noqa: E402

v1, v2, train = obs.v1, obs.v2, obs.train
PARITY, A4, ETT, LUNAR = obs.PARITY, obs.A4, obs.ETT, obs.LUNAR
AUDIT_TASKS = (PARITY, A4, ETT, LUNAR)
CKPT_CACHE = REPO_ROOT / ".cache" / "neurofield_v7" / "phase2_ckpts"

PROFILES = (
    "fp32_baseline",
    "int8_swiglu",
    "int8_swiglu_woodbury",
    "int8_swiglu_woodbury_cel",
    "int8_all_linear",
)


def sym_quant_dequant_per_channel(w: torch.Tensor) -> torch.Tensor:
    scale = w.detach().abs().amax(dim=tuple(range(1, w.ndim)), keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    return q * scale


def sym_quant_dequant_per_token(x: torch.Tensor) -> torch.Tensor:
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0)
    return q * scale


def _layer_in_profile(name: str, profile: str) -> bool:
    if profile == "fp32_baseline":
        return False
    is_swiglu = name.endswith(".w_up") or name.endswith(".w_down")
    is_woodbury = any(
        name.endswith(s) for s in (".assoc_qkv", ".assoc_gates", ".assoc_out_gate", ".assoc_out")
    )
    is_cel = name.endswith(".cel.W_in") or name.endswith(".cel.W_O")
    is_rotor = name.endswith(".frame_in")
    if profile == "int8_swiglu":
        return is_swiglu
    if profile == "int8_swiglu_woodbury":
        return is_swiglu or is_woodbury
    if profile == "int8_swiglu_woodbury_cel":
        return is_swiglu or is_woodbury or is_cel
    if profile == "int8_all_linear":
        return is_swiglu or is_woodbury or is_cel or is_rotor
    raise ValueError(f"Unknown profile={profile}")


@contextmanager
def apply_fake_quant(core: nn.Module, profile: str, mode: str):
    """Temporarily wrap matching Linear modules (and rotor_proj for int8_all_linear) with fake INT8."""
    assert mode in ("W8A8", "W8A32")
    if profile == "fp32_baseline":
        yield
        return

    originals: list[tuple[nn.Linear, Any]] = []
    saved_rotor: list[tuple[Any, torch.Tensor]] = []
    for mod_name, mod in core.named_modules():
        if isinstance(mod, nn.Linear) and _layer_in_profile(mod_name, profile):
            orig_fwd = mod.forward
            originals.append((mod, orig_fwd))

            def wrapped_fwd(x: torch.Tensor, _m: nn.Linear = mod) -> torch.Tensor:
                wq = sym_quant_dequant_per_channel(_m.weight).to(x.dtype)
                xq = sym_quant_dequant_per_token(x) if mode == "W8A8" else x
                bq = None if _m.bias is None else _m.bias.to(x.dtype)
                return F.linear(xq, wq, bq)

            mod.forward = wrapped_fwd

    if profile == "int8_all_linear":
        for blk in core.blocks:
            saved_rotor.append((blk, blk.rotor_proj.data.clone()))
            # rotor_proj shape [H, 16, d_h] -> per-(H, d_h) channel quantize along 16
            rp = blk.rotor_proj.data
            s = rp.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            blk.rotor_proj.data.copy_(torch.clamp(torch.round(rp / s), -127.0, 127.0) * s)

    try:
        yield
    finally:
        for mod, orig_fwd in originals:
            mod.forward = orig_fwd
        for blk, orig_rp in saved_rotor:
            blk.rotor_proj.data.copy_(orig_rp)


def ensure_checkpoints(seed: int = 0) -> None:
    host, stamp = obs.runtime(), obs.source_stamp()
    with patch.object(obs, "CACHE", CKPT_CACHE):
        for task in AUDIT_TASKS:
            ckpt = CKPT_CACHE / "full" / task / f"s{seed}" / ("checkpoint.pt" if task == LUNAR else "selected.bin")
            res = CKPT_CACHE / "full" / task / f"s{seed}" / "result.json"
            if ckpt.exists() and res.exists():
                print(f"[Cache HIT] {task} s{seed}: {ckpt}", flush=True)
                continue
            obs.trial(task, seed, host, stamp, keep_checkpoints=True)


def load_task_model(task: str, seed: int = 0, device: str = "cuda"):
    model = obs.make(task)
    path = CKPT_CACHE / "full" / task / f"s{seed}"
    if task == LUNAR:
        payload = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(payload["weights"])
        model = model.to(device).eval()
        core = model.core
    else:
        state = torch.load(path / "selected.bin", map_location="cpu", weights_only=False)
        model.load_state_dict(state)
        model = model.to(device).eval()
        core = model.backbone.core
    return model, core


@torch.inference_mode()
def evaluate_task(task: str, model: nn.Module, seed: int = 0) -> dict[str, float]:
    if task in (PARITY, A4):
        table = v1.TRACK.multiplication(task, "cuda")
        lengths = v1.TRACK.LENGTHS[task]

        def predict(x, select):
            with v1.mixed_precision():
                return model(x, select)

        return {
            f"L{L}": float(v1.TRACK.accuracy(predict, *v1.TRACK.heldout(table, L, 47_000_013 + L)))
            for L in lengths
        }
    if task == ETT:
        data = v2.forecast_data()
        sched = train.schedule(ETT, "full")
        orig_predict = train.predict

        def predict(m, name, x, select):
            with v1.mixed_precision():
                return orig_predict(m, name, x, select)

        with patch.object(train, "predict", predict):
            detail = train.final_metrics(model, data, ETT, sched.batch)
        return {k: float(v["mse"]) for k, v in detail.items()}
    if task == LUNAR:
        import argparse as _ap
        args = _ap.Namespace(task="lunar", family=obs.FAMILY, seed=seed, episodes=16, device="cpu", cache=CKPT_CACHE, graph=False)
        out = {}
        for reg in control.REGIMES["lunar"]:
            res, _, _ = control.evaluate(args, model.cpu(), reg, episodes=16)
            out[reg] = float(res["mean"])
        return out
    raise ValueError(task)


def run_audit(seed: int = 0) -> dict:
    ensure_checkpoints(seed=seed)
    report: dict[str, Any] = {"seed": seed, "profiles": list(PROFILES), "modes": ["W8A32", "W8A8"], "tasks": {}}
    for task in AUDIT_TASKS:
        dev = "cpu" if task == LUNAR else "cuda"
        model, core = load_task_model(task, seed=seed, device=dev)
        task_rows: dict[str, Any] = {}
        for mode in ("W8A32", "W8A8"):
            mode_rows = {}
            for prof in PROFILES:
                if mode == "W8A8" and prof == "fp32_baseline":
                    continue
                with apply_fake_quant(core, prof, mode):
                    raw = evaluate_task(task, model, seed=seed)
                score = obs.score_task(task, raw)
                mode_rows[prof] = {"score": round(score, 4), "metrics": {k: round(v, 5) for k, v in raw.items()}}
                print(f"[{task:<14}] {mode:<5} {prof:<26} | score={score:6.2f} | {mode_rows[prof]['metrics']}", flush=True)
            task_rows[mode] = mode_rows
        report["tasks"][task] = task_rows

    out_path = HERE / "quant_audit_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE:", out_path, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("highest")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    run_audit(seed=args.seed)


if __name__ == "__main__":
    main()
