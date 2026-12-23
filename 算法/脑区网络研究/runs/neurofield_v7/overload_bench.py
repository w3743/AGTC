"""Overload stress test: N in {8, 16, 32} entities compressed into J=8 physical slots (b_a=2 vs b_a=4).

Breaks the 1-entity-per-slot regime cleanly by testing 2x (N=16) and 4x (N=32) entity overload
inside a uniform J=8 slot budget (16 KB recurrent state per layer across all 4 architectures),
each wrapped in an identical CausalConv(k=4) + SwiGLU block.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .cel_core import CELLayer
from .gate2_models import GatedDeltaNetLayer, RMSNorm, TokenEmbedder
from .gate2_tasks import ARG_PAD, ATTR_PAD, OP_BIND, OP_INTERF, OP_QUERY, VAL_PAD


def _make_tok(op: int, arg0: int = ARG_PAD, val0: int = VAL_PAD) -> list[int]:
    return [op, arg0, 0 if op != OP_INTERF else ATTR_PAD, val0, ARG_PAD, ATTR_PAD, VAL_PAD]


def generate_overload_batch(
    rng: np.random.Generator,
    n_samples: int,
    n_entities: int,
    n_interf: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate (tokens [B, L, 7], targets [B]) with N_entities distinct bindings over J=8 slots."""
    L = n_entities + n_interf + 1
    toks = np.zeros((n_samples, L, 7), dtype=np.int64)
    ys = np.zeros((n_samples,), dtype=np.int64)
    bind_pos_all = n_entities + n_interf
    for i in range(n_samples):
        ents = rng.permutation(n_entities)
        vals = rng.integers(0, 16, size=n_entities)
        interf_slots = set(rng.choice(bind_pos_all, size=n_interf, replace=False).tolist())
        b_idx = 0
        for t in range(bind_pos_all):
            if t in interf_slots:
                toks[i, t] = _make_tok(OP_INTERF, int(rng.integers(0, 64)), int(rng.integers(0, 16)))
            else:
                toks[i, t] = _make_tok(OP_BIND, int(ents[b_idx]), int(vals[b_idx]))
                b_idx += 1
        q_idx = int(rng.integers(0, n_entities))
        toks[i, -1] = _make_tok(OP_QUERY, int(ents[q_idx]), VAL_PAD)
        ys[i] = int(vals[q_idx])
    return torch.from_numpy(toks), torch.from_numpy(ys)


class CausalConvBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(width, width, kernel_size=4, groups=width, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, 3].fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x.transpose(1, 2), (3, 0))
        return self.conv(xp).transpose(1, 2)


class SwiGLU(nn.Module):
    def __init__(self, width: int, inner: int) -> None:
        super().__init__()
        self.up = nn.Linear(width, 2 * inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, v = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * v)


class OverloadModel(nn.Module):
    """Equal-state (16 KB/layer) benchmark wrapper with identical CausalConv + SwiGLU across all models."""

    def __init__(self, model_name: str, d_model: int = 128, n_layers: int = 2, num_classes: int = 16) -> None:
        super().__init__()
        self.model_name = model_name
        self.embed = TokenEmbedder(d_model=d_model)
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.convs = nn.ModuleList([CausalConvBlock(d_model) for _ in range(n_layers)])
        self.ffn_norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.ffns = nn.ModuleList([SwiGLU(d_model, d_model * 2) for _ in range(n_layers)])
        self.layers = nn.ModuleList([self._build_core(model_name, d_model) for _ in range(n_layers)])
        self.is_cel = model_name in ("cel_ba2", "cel_ba4", "fixed_slot_adapter")
        self.out_norm = RMSNorm(d_model)
        self.cls = nn.Linear(d_model, num_classes)

    @staticmethod
    def _build_core(model_name: str, d_model: int) -> nn.Module:
        if model_name == "cel_ba2":
            return CELLayer(
                d_model=d_model, n_heads=8, j_slots=8, a_lanes=4, b_a=2, m_a=6, k_props=2,
                mode="S", route="K", eta_init_bias=-0.5, multi_scale_decay=True, sinkhorn_iters=10,
                init_tau_route=0.35, init_tau_gate=0.35,
            )
        if model_name == "cel_ba4":
            return CELLayer(
                d_model=d_model, n_heads=8, j_slots=8, a_lanes=2, b_a=4, m_a=4, k_props=2,
                mode="S", route="K", eta_init_bias=-0.5, multi_scale_decay=True, sinkhorn_iters=10,
                init_tau_route=0.35, init_tau_gate=0.35,
            )
        if model_name == "fixed_slot_adapter":
            return CELLayer(
                d_model=d_model, n_heads=8, j_slots=8, a_lanes=4, b_a=2, m_a=6, k_props=2,
                mode="S", route="none", eta_init_bias=-0.5, multi_scale_decay=True, sinkhorn_iters=10,
                init_tau_route=0.35, init_tau_gate=0.35,
            )
        if model_name == "gated_deltanet":
            return GatedDeltaNetLayer(d_model=d_model)
        raise ValueError(f"Unknown overload model={model_name}")

    def state_bytes_per_layer(self) -> int:
        if self.model_name == "cel_ba2" or self.model_name == "fixed_slot_adapter":
            return 8 * 8 * 4 * (4 + 12) * 4  # 16,384 B (excl G for fair tensor byte compare; 16,448 w/ G)
        if self.model_name == "cel_ba4":
            return 8 * 8 * 2 * (16 + 16) * 4  # 16,384 B exact
        return 16384

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.embed(tokens)
        B, T, _ = h.shape
        rst = torch.zeros((B, T), dtype=torch.float32, device=h.device)
        rst[:, 0] = 1.0
        reg_acc = None
        for ln, cv, core, fn, ffn in zip(self.norms, self.convs, self.layers, self.ffn_norms, self.ffns):
            x_in = cv(ln(h))
            if self.is_cel:
                d, _, aux = core(x_in, reset_mask=rst, return_aux=False)
                if "s_hit_soft_mean" in aux:
                    reg_acc = aux["s_hit_soft_mean"] if reg_acc is None else (reg_acc + aux["s_hit_soft_mean"])
            else:
                d, _, _ = core(x_in, reset_mask=rst)
            h = h + d
            h = h + ffn(fn(h))
        logits = self.cls(self.out_norm(h))
        reg = None if reg_acc is None else (reg_acc / float(len(self.layers)))
        return logits, reg


def run_one(
    model_name: str,
    n_entities: int,
    seed: int,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = OverloadModel(model_name).to(device)
    rng_tr = np.random.default_rng(1000 * seed + n_entities)
    rng_ev = np.random.default_rng(9000 + 100 * seed + n_entities)

    tr_toks, tr_y = generate_overload_batch(rng_tr, 65536, n_entities=n_entities)
    ev_toks, ev_y = generate_overload_batch(rng_ev, 1024, n_entities=n_entities)
    tr_toks, tr_y = tr_toks.to(device), tr_y.to(device)
    ev_toks, ev_y = ev_toks.to(device), ev_y.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    gen = torch.Generator(device="cpu").manual_seed(7000 + seed)
    order = torch.randperm(tr_toks.shape[0], generator=gen).to(device)
    ptr = 0

    t0 = time.time()
    model.train()
    for step in range(steps):
        if ptr + batch_size > order.numel():
            order = torch.randperm(tr_toks.shape[0], generator=gen).to(device)
            ptr = 0
        idx = order[ptr : ptr + batch_size]
        ptr += batch_size
        logits, reg = model(tr_toks[idx])
        loss = F.cross_entropy(logits[:, -1], tr_y[idx])
        if reg is not None:
            beta = 0.05 * min(1.0, float(step) / max(1.0, 0.5 * steps))
            loss = loss + beta * reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        preds = []
        for s0 in range(0, ev_toks.shape[0], 128):
            lg, _ = model(ev_toks[s0 : s0 + 128])
            preds.append(lg[:, -1].argmax(dim=-1))
        acc = float((torch.cat(preds, dim=0) == ev_y).float().mean().item())
    elapsed = round(time.time() - t0, 2)
    return {
        "model": model_name,
        "n_entities": n_entities,
        "seed": seed,
        "state_bytes_per_layer": model.state_bytes_per_layer(),
        "n_params": sum(p.numel() for p in model.parameters()),
        "test_acc": acc,
        "elapsed_sec": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="cel_ba2,cel_ba4,gated_deltanet,fixed_slot_adapter")
    parser.add_argument("--entities", default="8,16,32")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("runs/neurofield_v7/overload_results.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    entities = [int(x.strip()) for x in args.entities.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    results = []
    for n_ent in entities:
        for m in models:
            accs = []
            for s in seeds:
                r = run_one(m, n_ent, s, steps=args.steps, batch_size=args.batch_size, device=device)
                results.append(r)
                accs.append(r["test_acc"])
                print(
                    f"[Overload N={n_ent:2d}] {m:20s} s={s} acc={r['test_acc']:.4f} state={r['state_bytes_per_layer']}B ({r['elapsed_sec']}s)",
                    flush=True,
                )
            print(f"  => N={n_ent:2d} {m:20s} mean={sum(accs)/len(accs):.4f} min={min(accs):.4f} max={max(accs):.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
