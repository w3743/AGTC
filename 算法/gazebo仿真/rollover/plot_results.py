"""Generate publication-grade training curves and evaluation plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RL_METHODS = ["asym_ppo", "asym_ppo_lag", "fa_saferl_cbf", "fa_saferl_cbf_nopatch"]
LABELS = {
    "PurePursuit": "PurePursuit",
    "TiltRule": "TiltRule",
    "PurePursuit+FA-CBF": "PP+FA-CBF",
    "asym_ppo": "Asym-PPO",
    "asym_ppo_lag": "Asym-PPO-Lag",
    "fa_saferl_cbf": "FA-SafeRL-CBF",
    "fa_saferl_cbf_nopatch": "FA-SafeRL-CBF (no-patch)",
}
COLORS = {
    "PurePursuit": "#7f7f7f",
    "TiltRule": "#8c564b",
    "PurePursuit+FA-CBF": "#1f77b4",
    "asym_ppo": "#ff7f0e",
    "asym_ppo_lag": "#2ca02c",
    "fa_saferl_cbf": "#d62728",
    "fa_saferl_cbf_nopatch": "#9467bd",
}
FAMILIES = [
    "cross_slope",
    "steep_crest",
    "asymmetric_moguls",
    "boulder_steps",
    "diagonal_ridge",
    "split_mu_slip",
]
FAMILY_SHORT = ["Cross\nSlope", "Steep\nCrest", "Asym\nMoguls", "Boulder\nSteps", "Diag\nRidge", "Split-Mu\nSlip"]


def smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    if len(x) < k:
        return x
    out = np.empty_like(x, dtype=np.float64)
    for i in range(len(x)):
        lo = max(0, i - k + 1)
        out[i] = float(np.mean(x[lo : i + 1]))
    return out


def plot_training_curves(runs_root: Path, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    for m in RL_METHODS:
        seed_rows: List[List[Dict]] = []
        for s in [0, 1, 2]:
            p = runs_root / m / f"seed_{s}" / "train_log.jsonl"
            if p.exists():
                rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
                seed_rows.append(rows)
        if not seed_rows:
            continue
        T = min(len(r) for r in seed_rows)
        iters = np.array([seed_rows[0][t]["iter"] for t in range(1, T)])
        succ = np.array([smooth(np.array([row["succ_rate"] * 100.0 for row in rows[:T]]))[1:] for rows in seed_rows])
        flip = np.array([smooth(np.array([row["flip_rate"] * 100.0 for row in rows[:T]]))[1:] for rows in seed_rows])
        rew = np.array([smooth(np.array([row["ep_rew"] for row in rows[:T]]))[1:] for rows in seed_rows])
        lam = np.array([[rows[t]["lambda"] for t in range(1, T)] for rows in seed_rows])

        c = COLORS[m]
        lbl = LABELS[m]
        for ax, mat in [
            (axes[0, 0], succ),
            (axes[0, 1], flip),
            (axes[1, 0], rew),
            (axes[1, 1], lam),
        ]:
            mu = np.mean(mat, axis=0)
            sd = np.std(mat, axis=0)
            ax.plot(iters, mu, color=c, lw=2.0, label=lbl)
            ax.fill_between(iters, mu - sd, mu + sd, color=c, alpha=0.16)

        # Held-out validation checkpoints
        val_iters = [r["iter"] for r in seed_rows[0][:T] if "val_arrived" in r]
        if val_iters:
            v_succ = np.mean([[r["val_arrived"] * 100.0 for r in rows[:T] if "val_arrived" in r] for rows in seed_rows], axis=0)
            v_flip = np.mean([[r["val_flip"] * 100.0 for r in rows[:T] if "val_arrived" in r] for rows in seed_rows], axis=0)
            axes[0, 0].scatter(val_iters, v_succ, color=c, marker="o", s=38, edgecolors="k", zorder=5)
            axes[0, 1].scatter(val_iters, v_flip, color=c, marker="o", s=38, edgecolors="k", zorder=5)

    axes[0, 0].set_title("A. Training Safe Arrival Rate (circles = 48-ep Val)")
    axes[0, 0].set_ylabel("Arrival Rate (%)")
    axes[0, 0].set_ylim(45, 102)

    axes[0, 1].set_title("B. Training Rollover Rate (circles = 48-ep Val)")
    axes[0, 1].set_ylabel("Rollover Rate (%)")
    axes[0, 1].set_ylim(0, 32)

    axes[1, 0].set_title("C. Episode Return (5-iter moving mean)")
    axes[1, 0].set_xlabel("PPO Iteration")
    axes[1, 0].set_ylabel("Episode Return")

    axes[1, 1].set_title("D. Dual Lagrangian Safety Multiplier")
    axes[1, 1].set_xlabel("PPO Iteration")
    axes[1, 1].set_ylabel("Lambda")

    axes[0, 0].legend(loc="lower left", fontsize=9, framealpha=0.9)
    fig.suptitle("AGTC Anti-Rollover Training Dynamics (3 Seeds Mean +/- Std, 218k Steps/Seed)", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_pareto_and_breakdown(eval_json: Path, out_path: Path) -> None:
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)

    methods_all = [
        "PurePursuit",
        "TiltRule",
        "PurePursuit+FA-CBF",
        "asym_ppo",
        "asym_ppo_lag",
        "fa_saferl_cbf",
        "fa_saferl_cbf_nopatch",
    ]
    markers = {
        "PurePursuit": "s",
        "TiltRule": "^",
        "PurePursuit+FA-CBF": "D",
        "asym_ppo": "P",
        "asym_ppo_lag": "*",
        "fa_saferl_cbf": "o",
        "fa_saferl_cbf_nopatch": "X",
    }

    for ax, split, title in [
        (axes[0, 0], "heldout", "A. Held-Out Terrain (120 Paired Eps): Safety vs Arrival"),
        (axes[0, 1], "ood", "B. OOD Extreme (60 Eps: 45kg, +9cm CoG, Low Mu)"),
    ]:
        for m in methods_all:
            ps = data[split][m]["per_seed"]
            succ = [x["succ_rate"] * 100.0 for x in ps]
            flip = [x["flip_rate"] * 100.0 for x in ps]
            spd = float(np.mean([x["mean_speed"] for x in ps]))
            sx, sx_err = float(np.mean(succ)), float(np.std(succ))
            fy, fy_err = float(np.mean(flip)), float(np.std(flip))
            sz = 180 if m == "asym_ppo_lag" else 110
            ax.errorbar(
                sx,
                fy,
                xerr=sx_err if len(ps) > 1 else None,
                yerr=fy_err if len(ps) > 1 else None,
                fmt=markers[m],
                color=COLORS[m],
                markersize=9 if m != "asym_ppo_lag" else 12,
                capsize=4,
                lw=1.5,
                label=f"{LABELS[m]} ({spd:.2f} m/s)",
            )
            _ = sz
        ax.set_xlabel("Safe Arrival Rate (%)  [higher is better ->]")
        ax.set_ylabel("Rollover Rate (%)  [<- lower is better]")
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8.2, framealpha=0.9)

    bar_methods = ["PurePursuit", "TiltRule", "PurePursuit+FA-CBF", "asym_ppo_lag", "fa_saferl_cbf"]
    x = np.arange(len(FAMILIES))
    w = 0.16

    for ax, metric_key, title, ylabel, ylim in [
        (axes[1, 0], "flip_rate", "C. Held-Out Rollover Rate by Terrain Family", "Rollover Rate (%)", (0, 62)),
        (axes[1, 1], "succ_rate", "D. Held-Out Safe Arrival Rate by Terrain Family", "Arrival Rate (%)", (0, 122)),
    ]:
        for i, m in enumerate(bar_methods):
            ps = data["heldout"][m]["per_seed"]
            vals = [float(np.mean([s["by_family"][fam][metric_key] * 100.0 for s in ps])) for fam in FAMILIES]
            ax.bar(x + (i - 2) * w, vals, width=w, color=COLORS[m], label=LABELS[m], edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(FAMILY_SHORT, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.legend(loc="upper center", ncol=3, fontsize=7.8, framealpha=0.92)

    fig.suptitle("AGTC Benchmark Evaluation: MuJoCo Held-Out (120 ep) & OOD Extreme (60 ep)", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs" / "rollover_sota_v1",
    )
    args = parser.parse_args()
    plot_training_curves(args.runs_root, args.runs_root / "training_curves.png")
    plot_pareto_and_breakdown(args.runs_root / "eval_results.json", args.runs_root / "pareto_and_breakdown.png")
    print("Generated plots under:", args.runs_root)


if __name__ == "__main__":
    main()
