"""~3.5-min 6-probe surgical diagnosis for CGM-v3 on exp3 MQAR-256 (RTX 5070 Ti).

Probes:
  P0: FastGDNNegEig (exp4 block, lr=1e-3)
  P1: FastGDNNegEig (exp4 block, lr=3e-3)
  P2: CGM-v3.0 (lr=3e-3)
  P3: CGM-v3.0 (lr=3e-3, beta_init_bias=-1.0)
  P4: CGM-v3.0 (lr=3e-3, beta_init_bias=-1.0, linear_v=True, min_hl=32.0)
  P5: CGM-v3.0 (lr=1e-3, beta_init_bias=-1.0, out_scale=0.30, min_hl=32.0)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import types
from typing import Any

if sys.platform == "win32" and "fcntl" not in sys.modules:
    sys.modules["fcntl"] = types.ModuleType("fcntl")

import torch
from torch import nn
from torch.nn import functional as F

from runs.cgm_v2.run_cgm_v2_fastscreen import TASK_SPECS, SyntheticData, generator  # noqa: E402
from runs.neurofield_audit.common import atomic_write_json, protected_snapshot, setup_gpu  # noqa: E402
from runs.neurofield_audit.exp3_supplement import make_adamw  # noqa: E402
from runs.neurofield_audit.exp4_enwik8_fair_scaling import FastGDNNegEigAdapter  # noqa: E402
from runs.neurofield_v7.realworld_bench import Config  # noqa: E402
from .cgm_v3_model import CGMv3SeqModel

OUT = Path(__file__).with_name("cgm_v3_mqar_probe_results.json")


class GDNSeqModel(nn.Module):
    def __init__(self, vocab: int, outputs: int, width: int, inner: int, layers: int, heads: int) -> None:
        super().__init__()
        self.input = nn.Embedding(vocab, width)
        self.backbone = FastGDNNegEigAdapter(Config(width, layers, inner, heads))
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.output = nn.Linear(width, outputs)

    def forward(self, tokens: torch.Tensor, select=None) -> torch.Tensor:
        h, _ = self.backbone(self.input(tokens))
        if select is not None:
            h = h[select]
        return self.output(self.norm(h))


def pick_inner(build_fn, budget: int) -> tuple[int, int]:
    with torch.device("meta"):
        p1 = sum(p.numel() for p in build_fn(1).parameters())
        p2 = sum(p.numel() for p in build_fn(2).parameters())
        inner = max(1, 1 + round((budget - p1) / (p2 - p1)))
        cnt = sum(p.numel() for p in build_fn(inner).parameters())
    return inner, cnt


def run_probe(name: str, kind: str, lr: float, epochs: int = 8, **layer_kwargs: Any) -> dict[str, Any]:
    sp = TASK_SPECS["MQAR-256"]
    if kind == "gdn":
        fn = lambda inn: GDNSeqModel(sp["vocab"], sp["outputs"], sp["width"], inn, sp["layers"], sp["assoc_heads"])
    else:
        fn = lambda inn: CGMv3SeqModel(sp["vocab"], sp["outputs"], sp["width"], inn, sp["layers"], sp["assoc_heads"], **layer_kwargs)
    inner, cnt = pick_inner(fn, sp["budget"])

    syn = SyntheticData("MQAR-256", "cuda")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    t0 = time.monotonic()
    model = fn(inner).cuda()
    weights = [p for p in model.parameters() if p.ndim >= 2]
    biases = [p for p in model.parameters() if p.ndim < 2]
    opt = make_adamw([{"params": weights}, {"params": biases, "weight_decay": 0.0}], lr=lr, weight_decay=0.01)

    batch, steps, warmup = 64, 250, 1
    rng = generator(10000)
    curve = []
    for ep in range(epochs):
        factor = (ep + 1) / warmup if ep < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup - 1)))
        for g in opt.param_groups:
            g["lr"] = lr * factor
        model.train()
        for x, y, select in syn.batches("train", batch, rng, steps=steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, select).float()
                loss = F.cross_entropy(logits.flatten(0, -2), y.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        vg = generator(20000)
        tot, hit = 0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, y, select in syn.batches("valid", batch, vg, length=256):
                pred = model(x, select).argmax(-1)
                hit += int((pred == y).sum().item())
                tot += y.numel()
        vacc = hit / tot
        if (ep + 1) % 2 == 0:
            curve.append({"epoch": ep + 1, "valid_acc": vacc})
            print(f"  [{name:<10} ep {ep+1}/{epochs}] valid_acc={vacc:.4f}", flush=True)

    wall = time.monotonic() - t0
    del model, opt
    torch.cuda.empty_cache()
    return {
        "name": name,
        "kind": kind,
        "lr": lr,
        "layer_kwargs": layer_kwargs,
        "inner": inner,
        "params": cnt,
        "curve": curve,
        "final_valid_acc": curve[-1]["valid_acc"],
        "wall_s": wall,
    }


def main() -> None:
    t0 = time.monotonic()
    rt = setup_gpu("5070")
    cnt_b, sha_b = protected_snapshot()

    probes = [
        ("P0_gdn_1e3", "gdn", 1e-3, {}),
        ("P1_gdn_3e3", "gdn", 3e-3, {}),
        ("P2_v30_3e3", "v3", 3e-3, {}),
        ("P3_v30_b1", "v3", 3e-3, {"beta_init_bias": -1.0}),
        ("P4_v30_lv", "v3", 3e-3, {"beta_init_bias": -1.0, "linear_v": True, "min_hl": 32.0}),
        ("P5_v30_os", "v3", 1e-3, {"beta_init_bias": -1.0, "out_scale": 0.30, "min_hl": 32.0}),
    ]
    rows = []
    for name, kind, lr, kw in probes:
        print(f"\n=== Probe {name} (lr={lr}, kw={kw}) ===", flush=True)
        rows.append(run_probe(name, kind, lr, epochs=8, **kw))

    cnt_a, sha_a = protected_snapshot()
    assert cnt_b == cnt_a and sha_b == sha_a
    payload = {
        "experiment": "cgm_v3_mqar_surgical_probes",
        "runtime": rt,
        "protected_unchanged": True,
        "probes": rows,
        "total_wall_seconds": time.monotonic() - t0,
    }
    atomic_write_json(OUT, payload)
    print(f"\n[DONE] Saved to {OUT} in {payload['total_wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
