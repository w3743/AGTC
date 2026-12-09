"""Real-world public benchmark comparison (WikiText-2 & ListOps) at matched ~300k parameter budgets.

Evaluates NeuroField v7.20 against NeuroField v6 and GatedDeltaNet using frozen
data loaders from runs/axiomnet_public_suite_v1/sequence_data.py on Local N1X.
"""

from __future__ import annotations

import argparse
from itertools import islice
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RESEARCH_ROOT = HERE.parents[1]
REPO_ROOT = HERE.parents[3]
PUBLIC_DIR = RESEARCH_ROOT / "runs" / "axiomnet_public_suite_v1"
if str(PUBLIC_DIR) not in sys.path:
    sys.path.append(str(PUBLIC_DIR))

from sequence_data import ListOpsData, WikiData, generator  # noqa: E402
from ortho_bench.sota_baselines_v2 import Config, SequenceAdapter as SotaAdapter  # noqa: E402
from runs.neurofield_v1 import run_suite as v1  # noqa: E402
from runs.neurofield_v6.model import NeuroFieldV6  # noqa: E402
from runs.neurofield_v7.backbone import NeuroFieldV7Backbone  # noqa: E402


TARGET_PARAMS = 300_000
WIDTH = 64
LAYERS = 4
HEADS = 4

TASK_SPECS = {
    "WikiText-2": dict(vocab=256, outputs=256, context=256, epochs=12, batch=64, steps=250, warmup=1, lr=1e-3, metric="bpb", higher_better=False),
    "ListOps": dict(vocab=17, outputs=10, context=2000, epochs=4, batch=32, steps=750, warmup=1, lr=1e-3, metric="accuracy", higher_better=True),
}


class StreamAdapter(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core
        self.width = core.width

    def forward(self, x: torch.Tensor, state=None, reset=None):
        y, state, _ = self.core(x, state, reset)
        return y, state


class SeqClassifierLM(nn.Module):
    def __init__(self, backbone: nn.Module, vocab: int, outputs: int):
        super().__init__()
        self.input = nn.Embedding(vocab, backbone.width)
        self.backbone = backbone
        self.norm = nn.RMSNorm(backbone.width, eps=1e-6)
        self.output = nn.Linear(backbone.width, outputs)

    def forward(self, x: torch.Tensor, select=None) -> torch.Tensor:
        h, _ = self.backbone(self.input(x))
        if select is not None:
            h = h[select]
        return self.output(self.norm(h))


def _build_backbone(family: str, inner: int, context: int) -> nn.Module:
    if family == "NeuroField v7.20":
        core = NeuroFieldV7Backbone(
            width=WIDTH,
            inner=inner,
            layers=LAYERS,
            heads=1,
            assoc_heads=4,
            d_h=16,
            a_lanes=2,
            b_a=2,
            m_a=4,
            k_props=1,
            route="K",
            mode="S",
            tau=0.25,
            c_a=4.0,
            tau_route=0.75,
            tau_gate=1.0,
            sinkhorn_iters=6,
            eta_init_bias=-1.5,
        )
        return StreamAdapter(core)
    if family == "NeuroField v6":
        return StreamAdapter(NeuroFieldV6(WIDTH, inner, layers=LAYERS, columns=4, heads=HEADS))
    if family == "RoPE-Transformer":
        return SotaAdapter("RoPE-Transformer", Config(WIDTH, LAYERS, inner, HEADS), context)
    raise ValueError(f"Unknown family: {family}")


def choose_inner(task: str, family: str) -> tuple[int, int]:
    spec = TASK_SPECS[task]
    best = None
    with torch.device("meta"):
        for inner in range(16, 420):
            model = SeqClassifierLM(_build_backbone(family, inner, spec["context"]), spec["vocab"], spec["outputs"])
            n_params = sum(p.numel() for p in model.parameters())
            err = abs(n_params - TARGET_PARAMS)
            if best is None or err < best[0]:
                best = (err, inner, n_params)
    _, inner, n_params = best
    if abs(n_params - TARGET_PARAMS) > 0.05 * TARGET_PARAMS:
        raise ValueError(f"{task} / {family}: {n_params:,} outside +/-5% of {TARGET_PARAMS:,}")
    return inner, n_params


def gpu_identity() -> dict:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,pci.bus_id,driver_version", "--format=csv,noheader"],
        encoding="utf-8",
    ).splitlines()[0]
    name, uuid, bus, drv = (p.strip() for p in out.split(","))
    return dict(name=name, uuid=uuid, pci_bus_id=bus, driver_version=drv)


@torch.inference_mode()
def evaluate(model: nn.Module, data, task: str, split: str, batch: int) -> dict[str, float]:
    model.eval()
    g = generator(32231 if split == "valid" else 43981)
    totals = torch.zeros(2, dtype=torch.float64, device="cuda")
    for x, y, select in data.batches(split, batch, g):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, select).float()
        if task == "WikiText-2":
            totals[0] += F.cross_entropy(logits.flatten(0, -2), y.flatten(), reduction="sum", ignore_index=-100)
            totals[1] += (y != -100).sum()
        else:
            totals[0] += (logits.argmax(-1) == y).sum()
            totals[1] += y.numel()
    num, den = totals.tolist()
    if task == "WikiText-2":
        return {"bpb": float(num / max(1.0, den) / math.log(2.0)), "targets": int(den)}
    return {"accuracy": float(num / max(1.0, den)), "targets": int(den)}


def run_trial(task: str, family: str, seed: int, data) -> dict:
    spec = TASK_SPECS[task]
    inner, n_params = choose_inner(task, family)
    v1.seed_all(seed) if hasattr(v1, "seed_all") else torch.manual_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()

    model = SeqClassifierLM(_build_backbone(family, inner, spec["context"]), spec["vocab"], spec["outputs"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01)

    best_score = -float("inf") if spec["higher_better"] else float("inf")
    best_state = None
    best_epoch = 0
    history = []
    started = time.monotonic()

    for epoch in range(spec["epochs"]):
        model.train()
        if epoch < spec["warmup"]:
            factor = (epoch + 1) / spec["warmup"]
        else:
            progress = (epoch - spec["warmup"]) / max(1, spec["epochs"] - spec["warmup"] - 1)
            factor = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for pg in opt.param_groups:
            pg["lr"] = spec["lr"] * factor

        rng = generator(8_000_000 * seed + epoch)
        loss_sum = 0.0
        steps = 0
        batch_iter = data.batches("train", spec["batch"], rng, steps=spec["steps"])
        if spec["steps"] is not None:
            batch_iter = islice(batch_iter, spec["steps"])
        for x, y, select in batch_iter:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, select).float()
                if task == "WikiText-2":
                    loss = F.cross_entropy(logits.flatten(0, -2), y.flatten(), ignore_index=-100)
                else:
                    loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach())
            steps += 1
            if not math.isfinite(loss_sum):
                raise FloatingPointError(f"{task} {family} s{seed}: non-finite training loss")

        val_metrics = evaluate(model, data, task, "valid", spec["batch"])
        score = val_metrics[spec["metric"]]
        improved = (score > best_score) if spec["higher_better"] else (score < best_score)
        if improved or best_state is None:
            best_score = score
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        row_h = dict(epoch=epoch + 1, steps=steps, train_loss=loss_sum / max(1, steps), valid=val_metrics)
        history.append(row_h)
        print(
            f"{task:<10} | {family:<16} | s{seed} | ep {epoch+1:>2}/{spec['epochs']} | loss={row_h['train_loss']:.4f} | valid={score:.4f}",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    test_metrics = evaluate(model, data, task, "test", spec["batch"])
    elapsed = time.monotonic() - started
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    print(
        f"DONE {task:<10} | {family:<16} | s{seed} | valid={best_score:.4f} (ep {best_epoch}) | test={test_metrics} | {elapsed:.1f}s | {peak_mib:.1f} MiB",
        flush=True,
    )
    return dict(
        task=task,
        family=family,
        seed=seed,
        width=WIDTH,
        inner=inner,
        layers=LAYERS,
        parameters=n_params,
        selected_epoch=best_epoch,
        valid_best=best_score,
        test=test_metrics,
        elapsed_seconds=elapsed,
        peak_cuda_allocated_mib=peak_mib,
        history=history,
    )


def summarize(records: list[dict]) -> dict:
    grouped = {}
    for rec in records:
        key = (rec["task"], rec["family"])
        grouped.setdefault(key, []).append(rec)
    out = {}
    for (task, family), items in grouped.items():
        mkey = TASK_SPECS[task]["metric"]
        vals = [float(x["test"][mkey]) for x in items]
        out.setdefault(task, {})[family] = dict(
            n=len(vals),
            parameters=items[0]["parameters"],
            inner=items[0]["inner"],
            metric=mkey,
            per_seed=vals,
            mean=mean(vals),
            stdev=stdev(vals) if len(vals) > 1 else 0.0,
            mean_elapsed_seconds=mean(float(x["elapsed_seconds"]) for x in items),
            max_peak_mib=max(float(x["peak_cuda_allocated_mib"]) for x in items),
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=list(TASK_SPECS), default=["WikiText-2", "ListOps"])
    parser.add_argument(
        "--families",
        nargs="+",
        choices=["NeuroField v7.20", "NeuroField v6", "RoPE-Transformer"],
        default=["NeuroField v7.20", "NeuroField v6", "RoPE-Transformer"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--out", type=Path, default=HERE / "realworld_results.json")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("highest")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)

    gid = gpu_identity()
    existing = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    records = existing.get("runs", [])
    done = {(r["task"], r["family"], int(r["seed"])) for r in records}

    for task in args.tasks:
        data = WikiData("cuda") if task == "WikiText-2" else ListOpsData("cuda")
        for family in args.families:
            inner, n_params = choose_inner(task, family)
            print(f"Config {task} | {family}: W={WIDTH} L={LAYERS} I={inner} params={n_params:,}", flush=True)
            for seed in args.seeds:
                if (task, family, seed) in done:
                    print(f"SKIP {task} | {family} | s{seed} (already cached)", flush=True)
                    continue
                rec = run_trial(task, family, seed, data)
                records.append(rec)
                done.add((task, family, seed))
                payload = dict(
                    gpu_identity=gid,
                    target_params=TARGET_PARAMS,
                    summary=summarize(records),
                    runs=records,
                )
                tmp = args.out.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                tmp.replace(args.out)

    print("Saved real-world summary to", args.out, flush=True)


if __name__ == "__main__":
    main()
