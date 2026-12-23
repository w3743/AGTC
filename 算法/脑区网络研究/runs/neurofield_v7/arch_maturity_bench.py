"""Phase 2 Step 5: Architecture maturation probes on Blackwell GPU.

Evaluates three structural questions flagged before multi-column scaling or deployment:
  Probe A: Epistemic calibration ("知之为知之") via tilde_gamma decision bottleneck + OOD loss.
  Probe B: Slot overload multiplexing (J=8 physical slots tracking N=8,16,24,32 entities: b_a=2 vs b_a=4).
  Probe C: Slow-prior W0 bypass loss on real ETTm1-H96 forecasting & fast-state write sparsity.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RESEARCH_ROOT = HERE.parents[1]
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))

from runs.neurofield_v7 import orthobench_suite as obs  # noqa: E402
from runs.neurofield_v7.cel_core import CELLayer  # noqa: E402


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based AUROC (labels in {0, 1})."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return float(wins.mean())


# ---------------------------------------------------------------------------
# Probe A: Epistemic Calibration ("知之为知之")
# ---------------------------------------------------------------------------
class AssociativeOODNet(nn.Module):
    def __init__(self, vocab_keys: int = 16, n_vals: int = 8, width: int = 48, gated: bool = False):
        super().__init__()
        self.gated = gated
        self.key_emb = nn.Embedding(vocab_keys, width)
        self.val_emb = nn.Embedding(n_vals + 1, width)  # last idx = QUERY token
        self.mix = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.cel = CELLayer(
            d_model=width, n_heads=1, j_slots=8, a_lanes=2, b_a=2, m_a=4, k_props=1,
            tau=0.25, c_a=4.0, mode="S", route="K", eta_init_bias=-1.5,
            multi_scale_decay=True, sinkhorn_iters=6, slot_compete_write=True,
        )
        self.known_head = nn.Linear(width, n_vals)
        self.unk_head = nn.Linear(2, 1)  # reads [tilde_gamma_mean, u_bar_mean]
        self.base_unk_head = nn.Linear(width, 1)

    def forward(self, keys: torch.Tensor, vals: torch.Tensor):
        # keys: [B, T], vals: [B, T] (last pos is query: val_idx = n_vals)
        x = self.key_emb(keys) + self.val_emb(vals)
        x = x + self.mix(x)
        out, _st, aux = self.cel(x, use_triton=True, return_aux=True, compute_aux_stats=True)
        h_q = out[:, -1]  # [B, width]
        tg_q = (aux["r_read"][:, -1].unsqueeze(-1) * aux["tilde_gamma"][:, -1]).sum(dim=-2).mean(dim=(-3, -2, -1))  # [B]
        ub_q = 1.0 - tg_q
        known_logits = self.known_head(h_q)  # [B, n_vals]
        if self.gated:
            # Multiplicative decision bottleneck: low tilde_gamma suppresses confident known-class claims
            gate = torch.clamp(tg_q.unsqueeze(-1), 0.0, 1.0)
            known_logits = known_logits * gate
            unk_logit = self.unk_head(torch.stack([tg_q, ub_q], dim=-1)) + 3.0 * (ub_q.unsqueeze(-1) - 0.5)
        else:
            # Baseline: uncalibrated linear readout without uncertainty bottleneck (ignores u_bar bottleneck)
            unk_logit = self.base_unk_head(h_q)
        logits = torch.cat([known_logits, unk_logit], dim=-1)  # [B, n_vals + 1]
        return logits, tg_q


def make_ood_batch(B: int, n_ctx: int = 8, vocab_keys: int = 16, n_vals: int = 8, device: str = "cuda"):
    keys = torch.empty((B, n_ctx + 1), dtype=torch.long, device=device)
    vals = torch.empty((B, n_ctx + 1), dtype=torch.long, device=device)
    targets = torch.empty((B,), dtype=torch.long, device=device)
    is_id = torch.zeros((B,), dtype=torch.float32, device=device)
    for b in range(B):
        perm = torch.randperm(vocab_keys, device=device)
        ctx_k = perm[:n_ctx]
        ood_k = perm[n_ctx:]
        ctx_v = torch.randint(0, n_vals, (n_ctx,), device=device)
        keys[b, :n_ctx] = ctx_k
        vals[b, :n_ctx] = ctx_v
        vals[b, n_ctx] = n_vals  # query token
        if b % 2 == 0:
            pick = int(torch.randint(0, n_ctx, (1,), device=device).item())
            keys[b, n_ctx] = ctx_k[pick]
            targets[b] = ctx_v[pick]
            is_id[b] = 1.0
        else:
            pick = int(torch.randint(0, len(ood_k), (1,), device=device).item())
            keys[b, n_ctx] = ood_k[pick]
            targets[b] = n_vals  # UNKNOWN class
            is_id[b] = 0.0
    return keys, vals, targets, is_id


def run_probe_a(device: str = "cuda") -> dict:
    print("\n=== Probe A: Epistemic Calibration ('知之为知之') ===", flush=True)
    res = {}
    for label, gated in [("baseline_v720_no_bottleneck", False), ("epistemic_bottleneck_calibrated", True)]:
        torch.manual_seed(42)
        net = AssociativeOODNet(vocab_keys=16, n_vals=8, width=48, gated=gated).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _step in range(450):
            keys, vals, targets, is_id = make_ood_batch(64, n_ctx=8, device=device)
            opt.zero_grad(set_to_none=True)
            logits, tg_q = net(keys, vals)
            loss = F.cross_entropy(logits, targets)
            if gated:
                loss = loss + 0.5 * F.binary_cross_entropy(tg_q.clamp(1e-4, 1.0 - 1e-4), is_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        net.eval()
        all_preds, all_targs, all_tg, all_id = [], [], [], []
        with torch.no_grad():
            for _ in range(16):
                keys, vals, targets, is_id = make_ood_batch(64, n_ctx=8, device=device)
                logits, tg_q = net(keys, vals)
                all_preds.append(logits.argmax(dim=-1).cpu().numpy())
                all_targs.append(targets.cpu().numpy())
                all_tg.append(tg_q.cpu().numpy())
                all_id.append(is_id.cpu().numpy())

        preds = np.concatenate(all_preds)
        targs = np.concatenate(all_targs)
        tgs = np.concatenate(all_tg)
        ids = np.concatenate(all_id)
        id_acc = float((preds[ids == 1] == targs[ids == 1]).mean())
        ood_acc = float((preds[ids == 0] == targs[ids == 0]).mean())
        overall_acc = float((preds == targs).mean())
        auroc = compute_auroc(tgs, ids)
        row = {
            "id_acc": round(id_acc, 4),
            "ood_reject_acc": round(ood_acc, 4),
            "overall_acc": round(overall_acc, 4),
            "tilde_gamma_id_mean": round(float(tgs[ids == 1].mean()), 4),
            "tilde_gamma_ood_mean": round(float(tgs[ids == 0].mean()), 4),
            "tilde_gamma_auroc": round(auroc, 4),
        }
        res[label] = row
        print(f"  {label:<32} | {row}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Probe B: Slot Overload Multiplexing (J=8 with 8, 16, 24, 32 entities)
# ---------------------------------------------------------------------------
class OverloadCELNet(nn.Module):
    def __init__(self, vocab_keys: int = 64, n_vals: int = 8, width: int = 64, b_a: int = 2):
        super().__init__()
        self.key_emb = nn.Embedding(vocab_keys, width)
        self.val_emb = nn.Embedding(n_vals + 1, width)
        self.pre_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.cel = CELLayer(
            d_model=width, n_heads=1, j_slots=8, a_lanes=2, b_a=b_a, m_a=4, k_props=1,
            tau=0.25, c_a=4.0, mode="S", route="K", eta_init_bias=-1.5,
            multi_scale_decay=True, sinkhorn_iters=6, slot_compete_write=True,
        )
        self.head = nn.Linear(width, n_vals)

    def forward(self, keys: torch.Tensor, vals: torch.Tensor):
        x = self.key_emb(keys) + self.val_emb(vals)
        x = x + self.pre_mlp(x)
        out, _, _ = self.cel(x, use_triton=False, return_aux=False, compute_aux_stats=False)
        return self.head(out[:, -1])


def make_overload_batch(B: int, n_ent: int, vocab_keys: int = 64, n_vals: int = 8, device: str = "cuda"):
    keys = torch.empty((B, n_ent + 1), dtype=torch.long, device=device)
    vals = torch.empty((B, n_ent + 1), dtype=torch.long, device=device)
    targs = torch.empty((B,), dtype=torch.long, device=device)
    for b in range(B):
        perm = torch.randperm(vocab_keys, device=device)[:n_ent]
        v = torch.randint(0, n_vals, (n_ent,), device=device)
        keys[b, :n_ent] = perm
        vals[b, :n_ent] = v
        pick = int(torch.randint(0, n_ent, (1,), device=device).item())
        keys[b, n_ent] = perm[pick]
        vals[b, n_ent] = n_vals
        targs[b] = v[pick]
    return keys, vals, targs


def run_probe_b(device: str = "cuda") -> dict:
    print("\n=== Probe B: J=8 Slot Overload Multiplexing (8, 16, 24, 32 entities) ===", flush=True)
    out = {}
    for b_a in (2, 4):
        rows = {}
        step_ms_list = []
        for n_ent in (8, 16, 24, 32):
            torch.manual_seed(100 + n_ent)
            net = OverloadCELNet(vocab_keys=64, n_vals=8, width=64, b_a=b_a).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
            t0 = time.perf_counter()
            for _ in range(350):
                k, v, y = make_overload_batch(48, n_ent, device=device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(k, v), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            torch.cuda.synchronize()
            step_ms_list.append((time.perf_counter() - t0) * 1000.0 / 350.0)

            net.eval()
            accs = []
            with torch.no_grad():
                for _ in range(16):
                    k, v, y = make_overload_batch(64, n_ent, device=device)
                    accs.append(float((net(k, v).argmax(dim=-1) == y).float().mean().item()))
            acc = round(float(np.mean(accs)), 4)
            rows[f"N{n_ent}"] = acc
        rows["mean_train_step_ms"] = round(float(np.mean(step_ms_list)), 3)
        out[f"b_a={b_a}"] = rows
        print(f"  b_a={b_a} (J=8) | {rows}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Probe C: Slow-Prior W0 Bypass Loss on Real ETTm1-H96
# ---------------------------------------------------------------------------
def run_probe_c(device: str = "cuda") -> dict:
    print("\n=== Probe C: Slow-Prior W0 Bypass Loss on ETTm1-H96 ===", flush=True)
    dev = torch.device(device)
    data = obs.train.open_data(obs.ETT, dev)
    sched = obs.train.schedule(obs.ETT, "full")
    lr = 0.0001
    res = {}

    for label, aux_weight in [("baseline_v720", 0.0), ("slow_prior_bypass_0.25", 0.25)]:
        obs.train.set_seed(0)
        model = obs.make(obs.ETT).to(dev)
        no_decay = [p for p in model.parameters() if p.ndim <= 1]
        decay = [p for p in model.parameters() if p.ndim > 1]
        opt = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0.0}], lr=lr, weight_decay=0.01, fused=True)
        best_val = None
        best_state = None
        best_epoch = -1
        t0 = time.perf_counter()

        for epoch in range(sched.epochs):
            if sched.patience and epoch - best_epoch >= sched.patience:
                break
            model.train()
            rng = obs.train.generator(8_000_000 * 0 + epoch)
            progress = (epoch - sched.warmup) / max(1, sched.epochs - sched.warmup - 1)
            factor = ((epoch + 1) / sched.warmup if epoch < sched.warmup else 0.05 + 0.95 * (1.0 + np.cos(np.pi * progress)) / 2.0)
            for group in opt.param_groups:
                group["lr"] = lr * float(factor)
            for xb, yb, _sel in data.batches("train", sched.batch, rng, steps=sched.steps):
                opt.zero_grad(set_to_none=True)
                with obs.v1.mixed_precision():
                    x_n, stats = model.revin.normalize(xb)
                    enc = model.input(x_n)
                    h_full, _ = model.backbone(enc)
                    pred = model.revin.denormalize(model.temporal(model.channel(model.norm(h_full)).transpose(1, 2)).transpose(1, 2), stats)
                    loss = F.mse_loss(pred.float(), yb)
                    if aux_weight > 0.0:
                        rst_all = torch.ones((xb.shape[0], xb.shape[1]), dtype=torch.bool, device=dev)
                        st0 = model.backbone.core.initial(xb.shape[0], dev)
                        h_prior, _, _ = model.backbone.core(enc, st0, rst_all, trace=False)
                        pred_p = model.revin.denormalize(model.temporal(model.channel(model.norm(h_prior)).transpose(1, 2)).transpose(1, 2), stats)
                        loss = loss + aux_weight * F.mse_loss(pred_p.float(), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            val = obs.train.evaluate(model, data, obs.ETT, "valid", sched.batch)["mse"]
            if best_val is None or val < best_val:
                best_val = val
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        torch.cuda.synchronize()
        elapsed = round(time.perf_counter() - t0, 2)
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        detail = obs.train.final_metrics(model, data, obs.ETT, sched.batch)
        with torch.no_grad():
            xb_p, _, _ = next(iter(data.batches("test", 32, obs.train.generator(999))))
            xn_p, _ = model.revin.normalize(xb_p)
            enc_p = model.input(xn_p)
            _, _, tr = model.backbone.core(enc_p, model.backbone.core.initial(xb_p.shape[0], dev), None, trace=True)
        row = {
            "clean_mse": round(float(detail["clean"]["mse"]), 5),
            "sensor_stress_mse": round(float(detail["sensor_stress"]["mse"]), 5),
            "score": round(float(obs.score_task(obs.ETT, {k: float(v["mse"]) for k, v in detail.items()})), 2),
            "mean_write_gate_g": round(float(tr.g_mean.mean().item()), 5),
            "mean_u_fallback": round(float(tr.u_mean.mean().item()), 5),
            "elapsed_seconds": elapsed,
        }
        res[label] = row
        print(f"  {label:<24} | {row}", flush=True)
    return res


def main():
    torch.set_float32_matmul_precision("highest")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    report = {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "probe_a_epistemic_calibration": run_probe_a(device),
        "probe_b_slot_overload_multiplexing": run_probe_b(device),
        "probe_c_slow_prior_bypass_ett": run_probe_c(device),
        "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path = HERE / "arch_maturity_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nWROTE:", out_path, flush=True)


if __name__ == "__main__":
    main()
