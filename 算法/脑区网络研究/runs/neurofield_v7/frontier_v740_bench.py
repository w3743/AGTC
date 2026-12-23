"""Reproducible NeuroField v7.40 Sprint 2 benchmarks for local N1X WSL."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import fcntl
from hashlib import sha256
from itertools import islice
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import time
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import arch_closure_bench as closure
from . import orthobench_suite as obs
from . import realworld_bench as rwb
from .backbone import NeuroFieldV7Backbone
from sequence_data import ListOpsData, SyntheticData, WikiData, generator


HERE = Path(__file__).resolve().parent
OUT = HERE / "frontier_v740_results.json"
LPC = "v7.40_lpc_surp"
ROPE = "RoPE-Transformer"
LIST_MODELS = {
    "v7.30_ba4_rk": (1, "K"),
    "v7.40_ba4_ks": (2, "KS"),
    "v7.40_ba4_stack": (2, "S"),
}
OVERLOAD_MODELS = ("H1_J8_ba4", "H4_J8_ba4_sparse")
OVERLOAD_COUNTS = (8, 16, 32, 64)
ORTHO_CASES = ((obs.A4, 0), (obs.MQAR, 0), (obs.PARITY, 0), (obs.PARITY, 1), (obs.PARITY, 2))
SCALES = ((300_000, 64, 4, 2, 4), (1_500_000, 128, 6, 2, 8), (5_000_000, 224, 8, 4, 14))
LPC_WEIGHT = 0.02


def param_count(model):
    return sum(p.numel() for p in model.parameters())


def gpu_setup():
    if "microsoft" not in platform.release().lower():
        raise RuntimeError("This suite requires the local N1X WSL runtime")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose only the local N1X GPU")
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    if "N1X" not in name or capability != (12, 1):
        raise RuntimeError(f"Expected N1X sm_121, got {name} {capability}")
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)
    return dict(
        **rwb.gpu_identity(), capability=list(capability), torch=torch.__version__,
        cuda=torch.version.cuda, platform=platform.release(),
    )


def make_core(width, layers, heads, assoc_heads, inner, route="K", lpc=False):
    core = NeuroFieldV7Backbone(
        width=width, inner=inner, layers=layers, heads=heads, assoc_heads=assoc_heads,
        d_h=16, a_lanes=2, b_a=4, m_a=4, k_props=1, route=route, mode="S",
        tau=0.25, c_a=4.0, tau_route=0.75, tau_gate=1.0, sinkhorn_iters=6,
        eta_init_bias=-1.5, use_surprise_gate=lpc, surprise_mode="relative",
    )
    core.set_local_w0_loss(lpc)
    return core


def make_sequence(spec, family, width, layers, heads, assoc_heads, inner, route, lpc):
    if family == ROPE:
        adapter = rwb.SotaAdapter(ROPE, rwb.Config(width, layers, inner, assoc_heads), spec["context"])
    else:
        adapter = rwb.StreamAdapter(make_core(width, layers, heads, assoc_heads, inner, route, lpc))
    return rwb.SeqClassifierLM(adapter, spec["vocab"], spec["outputs"])


def choose_inner(factory, target):
    # With fixed geometry the SwiGLU expansion is the sole inner-dependent count.
    with torch.device("meta"):
        first, second = (param_count(factory(i)) for i in (1, 2))
        stride = second - first
        inner = max(1, 1 + round((target - first) / stride))
        count = param_count(factory(inner))
    if count != first + stride * (inner - 1):
        raise ValueError("Parameter count is not affine in inner")
    return inner, count


def sequence_config(task, family, width, layers, heads, assoc_heads, target, route="K", lpc=False):
    spec = rwb.TASK_SPECS[task] if task != "S5" else dict(vocab=120, outputs=120, context=128)
    build = lambda inner: make_sequence(spec, family, width, layers, heads, assoc_heads, inner, route, lpc)
    inner, count = choose_inner(build, target)
    return build, dict(
        family=family, width=width, layers=layers, inner=inner,
        h_cel=None if family == ROPE else heads, h_assoc=None if family == ROPE else assoc_heads,
        h_attention=assoc_heads if family == ROPE else None,
        route=None if family == ROPE else route, lpc=lpc, parameters=count,
        target_params=target, target_error_fraction=(count - target) / target,
    )


def lr_factor(epoch, epochs, warmup):
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, epochs - warmup - 1)
    return 0.05 + 0.95 * (1.0 + math.cos(math.pi * progress)) / 2.0


def set_lr(opt, lr):
    for group in opt.param_groups:
        group["lr"] = lr


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def attention_backend(model):
    return sdpa_kernel(SDPBackend.FLASH_ATTENTION) if isinstance(model.backbone, rwb.SotaAdapter) else nullcontext()


def state_bytes(model):
    if isinstance(model.backbone, rwb.SotaAdapter):
        state = model.backbone.initial(1, "meta", torch.bfloat16)
        return sum(t.numel() * t.element_size() for t in state)
    core = model.backbone.core
    return core.layers * core.state_bytes_per_layer()


def cpu_state(model):
    return {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}


def peak_mib():
    return torch.cuda.max_memory_allocated() / (1024.0 ** 2)


def log(message):
    print(message, flush=True)


def run_sequence(task, label, data, build, cfg, micro_batch=None):
    spec = rwb.TASK_SPECS[task]
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    model = build(cfg["inner"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01)
    loss_task = nn.CrossEntropyLoss()
    micro_batch = micro_batch or spec["batch"]
    is_lm = task == "WikiText-2"
    best, best_state, best_epoch = None, None, None
    history = []
    train_seconds = 0.0
    started = time.perf_counter()
    with attention_backend(model):
        for epoch in range(spec["epochs"]):
            model.train()
            set_lr(opt, spec["lr"] * lr_factor(epoch, spec["epochs"], spec["warmup"]))
            source = data.batches("train", spec["batch"], generator(epoch), steps=spec["steps"])
            total_loss = torch.zeros((), device="cuda")
            torch.cuda.synchronize()
            epoch_start = time.perf_counter()
            steps = 0
            for x, y, select in islice(source, spec["steps"]):
                opt.zero_grad(set_to_none=True)
                for xx, yy in zip(x.split(micro_batch), y.split(micro_batch), strict=True):
                    with autocast():
                        logits = model(xx, select).float()
                        if is_lm:
                            loss = loss_task(logits.flatten(0, -2), yy.flatten())
                        else:
                            loss = loss_task(logits, yy)
                        if cfg["lpc"]:
                            loss = loss + LPC_WEIGHT * model.backbone.core.collect_local_w0_loss()
                        loss = loss * (xx.shape[0] / x.shape[0])
                    loss.backward()
                    total_loss += loss.detach()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                steps += 1
                if steps % 250 == 0 and spec["steps"] > 250:
                    log(f"{label} | {task} | ep {epoch+1}/{spec['epochs']} step {steps}/{spec['steps']}")
            torch.cuda.synchronize()
            train_seconds += time.perf_counter() - epoch_start
            loss_value = total_loss.item() / steps
            if steps != spec["steps"] or not math.isfinite(loss_value):
                raise ValueError(f"{label} epoch {epoch + 1}: steps={steps}, loss={loss_value}")
            valid = rwb.evaluate(model, data, task, "valid", micro_batch)
            metric = valid[spec["metric"]]
            if best is None or (metric > best if spec["higher_better"] else metric < best):
                best, best_state, best_epoch = metric, cpu_state(model), epoch + 1
            history.append(dict(epoch=epoch + 1, steps=steps, train_loss=loss_value, valid=valid))
            log(f"{label} | {task} | {epoch+1}/{spec['epochs']} | loss={loss_value:.4f} valid={metric:.4f}")
        model.load_state_dict(best_state)
        test = rwb.evaluate(model, data, task, "test", micro_batch)
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    steps = sum(item["steps"] for item in history)
    row = dict(
        cfg, task=task, seed=0, protocol=spec, micro_batch=micro_batch, valid_best=best,
        selected_epoch=best_epoch, test=test, history=history, elapsed_seconds=seconds,
        ms_per_step=1000 * train_seconds / steps, total_state_bytes=state_bytes(model), peak_mib=peak_mib(),
    )
    if is_lm:
        row.update(params=cfg["parameters"], valid_best_bpb=best, test_bpb=test["bpb"])
    return row


def atomic_json(path, payload):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def commit_trial(report, section, key, run, path):
    trials = report.setdefault(section, {})
    if key in trials:
        log(f"SKIP {section} / {key} (completed)")
        return
    log(f"START {section} / {key}")
    trials[key] = run()
    atomic_json(path, report)
    log(f"DONE {section} / {key} → {path}")


def run_exp1(report, path):
    task = "ListOps"
    data = None
    for name, (heads, route) in LIST_MODELS.items():
        build, cfg = sequence_config(task, name, 64, 4, heads, 4, rwb.TARGET_PARAMS, route)
        if abs(cfg["target_error_fraction"]) > 0.05:
            raise ValueError(f"{name}: cannot match ListOps parameter target: {cfg}")
        def run():
            nonlocal data
            if data is None:
                data = ListOpsData("cuda")
            return run_sequence(task, name, data, build, cfg)
        commit_trial(report, "exp1_listops", name, run, path)


class OverloadNet(closure.OverloadCELNet):
    def __init__(self, heads):
        super().__init__(b_a=4, use_surprise_gate=False, n_heads=heads)
        self.head_router = nn.Linear(self.key_emb.embedding_dim, heads) if heads > 1 else None

    def write_scales(self, key_features):
        key_features = key_features[:, :-1]
        if self.head_router is None:
            weights = torch.ones_like(key_features[..., :1])
        else:
            probs = self.head_router(key_features).softmax(-1)
            hard = torch.zeros_like(probs).scatter_(-1, probs.topk(2).indices, 1.0)
            weights = hard + (2.0 * probs - 2.0 * probs.detach())
        return F.pad(weights, (0, 0, 0, 1))

    def forward(self, keys, vals):
        key_features = self.key_emb(keys)
        x = key_features + self.val_emb(vals)
        out, _, _ = self.cel(
            x + self.pre_mlp(x), use_triton=True, compute_aux_stats=False,
            head_write_scale=self.write_scales(key_features),
        )
        return self.head(out[:, -1])


def audit_write_scale():
    torch.manual_seed(417)
    model = OverloadNet(4).cuda()
    cel = model.cel
    x = torch.randn(2, 17, cel.d_model, device="cuda")
    shape = (2, 17, cel.H)
    mask = torch.ones(shape, device="cuda")
    with torch.no_grad():
        y0, state0, _ = cel(x)
        y1, state1, _ = cel(x, head_write_scale=mask)
        torch.testing.assert_close(y0, y1, rtol=2e-5, atol=2e-6)
        for before, after in zip(state0, state1, strict=True):
            torch.testing.assert_close(before, after, rtol=2e-5, atol=2e-6)
        mask[..., 2:] = 0
        _, state_masked, _ = cel(x, head_write_scale=mask)
        for state in state_masked:
            assert torch.count_nonzero(state[:, 2:]) == 0
        assert all(torch.count_nonzero(state[:, :2]) > 0 for state in state_masked)
        k, _, _ = closure.make_overload_batch(4, 8)
        ste = model.write_scales(model.key_emb(k))
        torch.testing.assert_close(ste[:, :-1].sum(-1), torch.full_like(ste[:, :-1, 0], 2.0))
        assert torch.count_nonzero(ste[:, -1]) == 0
    return dict(unit_scale_matches_native=True, inactive_heads_have_zero_evidence=True, top2_writes=True)


def run_overload(heads, n_ent):
    seed = 100 + n_ent
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = OverloadNet(heads).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=500)
    torch.manual_seed(seed)
    started = time.perf_counter()
    measured_start = None
    grad_norm = None
    for step in range(500):
        if step == 5:
            torch.cuda.synchronize()
            measured_start = time.perf_counter()
        k, v, y = closure.make_overload_batch(48, n_ent)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(k, v), y)
        loss.backward()
        if step == 0 and net.head_router is not None:
            grad_norm = net.head_router.weight.grad.norm().item()
            if not math.isfinite(grad_norm) or grad_norm <= 0:
                raise FloatingPointError(f"No valid gradient to the head router at N={n_ent}")
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 100 == 0:
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Overload H={heads}, N={n_ent}, step={step+1}")
            log(f"Overload H={heads} N={n_ent} | {step+1}/500 | loss={loss_value:.4f}")
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - measured_start
    net.eval()
    torch.manual_seed(43981 + n_ent)
    correct = []
    test_head_writes = torch.zeros(heads, dtype=torch.int64, device="cuda")
    with torch.inference_mode():
        for _ in range(16):
            k, v, y = closure.make_overload_batch(64, n_ent)
            correct.extend((net(k, v).argmax(-1) == y).tolist())
            weights = net.write_scales(net.key_emb(k))
            test_head_writes += weights[:, :-1].bool().sum(dim=(0, 1))
    hits = sum(correct)
    return dict(
        seed=seed, heads=heads, entities=n_ent, train_steps=500, batch=48, lr=3e-3,
        test_accuracy=hits / 1024, test_correct=hits, test_targets=1024,
        test_correctness="".join("1" if hit else "0" for hit in correct),
        test_head_writes=test_head_writes.tolist(), router_first_step_grad_norm=grad_norm,
        mean_triton_step_ms=1000 * train_seconds / 495,
        total_state_bytes=heads * 8 * 2 * (4 * 4 + 4 * 4) * 4,
        parameters=param_count(net), elapsed_seconds=time.perf_counter() - started, peak_mib=peak_mib(),
    )


def run_exp2(report, path):
    if "overload_write_scale_audit" not in report:
        report["overload_write_scale_audit"] = audit_write_scale()
        atomic_json(path, report)
    for heads, name in zip((1, 4), OVERLOAD_MODELS, strict=True):
        for n_ent in OVERLOAD_COUNTS:
            commit_trial(report, "exp2_overload", f"{name}/N{n_ent}", lambda: run_overload(heads, n_ent), path)
    comparison = {}
    for n_ent in OVERLOAD_COUNTS:
        first, second = (report["exp2_overload"][f"{name}/N{n_ent}"] for name in OVERLOAD_MODELS)
        paired = list(zip(first["test_correctness"], second["test_correctness"], strict=True))
        wins, losses = paired.count(("0", "1")), paired.count(("1", "0"))
        discordant = wins + losses
        p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / (1 << discordant))
        comparison[str(n_ent)] = dict(
            h4_only_correct=wins, h1_only_correct=losses,
            accuracy_delta=second["test_accuracy"] - first["test_accuracy"], mcnemar_exact_p=p,
        )
    step_down = 0.0
    for i, row in enumerate(sorted(comparison.values(), key=lambda entry: entry["mcnemar_exact_p"])):
        step_down = max(step_down, min(1.0, (len(comparison) - i) * row["mcnemar_exact_p"]))
        row["mcnemar_holm_p"] = step_down
    report["exp2_paired_comparison"] = comparison
    atomic_json(path, report)


LPC_SPEC = dict(b_a=4, use_surprise_gate=True, w0_bypass=0.0, local_w0=LPC_WEIGHT, geom=closure.GEOM_BA4)


class LPCSupervised(obs.v2.Supervised):
    """The existing A4/Parity and MQAR CUDA-graph update, with the local loss."""

    def update(self, x, y, *extras):
        self.opt.zero_grad(set_to_none=True)
        with obs.v1.mixed_precision():
            if self.task == obs.MQAR:
                pred = obs.train.predict(self.model, self.task, x, extras)
                loss = obs.train.objective(self.task, pred, y)
            else:
                losses = F.cross_entropy(self.model(x).transpose(1, 2), y, reduction="none")
                (include,) = extras
                loss = (losses * include).sum() / include.sum()
            loss = loss + LPC_WEIGHT * self.model.backbone.core.collect_local_w0_loss()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        return loss.detach()


def closure_model(task, *_geometry):
    return closure._make_task_model(task, LPC_SPEC)


def run_ortho(task, seed):
    stamp = obs.source_stamp()
    stamp["sprint2_lpc_protocol"] = sha256(Path(__file__).read_bytes()).hexdigest()
    stamp["sprint2_closure_source"] = sha256(Path(closure.__file__).read_bytes()).hexdigest()
    obs.geometry.cache_clear()
    try:
        with patch.multiple(
            obs, CACHE=Path("/tmp/nfv740_exp3_cache"), GEOMETRY=closure.GEOM_BA4, task_model=closure_model,
        ), patch.object(obs.v2, "Supervised", LPCSupervised):
            row = obs.trial(task, seed, obs.runtime(), stamp)
    finally:
        obs.geometry.cache_clear()
    return row | dict(score=obs.score_task(task, row["test"]))


def run_exp3(report, path):
    if "closure_baselines" not in report:
        archived = json.loads(closure.OUT_PATH.read_text(encoding="utf-8"))
        names = ("v7.30_ba4", "v7.30_ba4_surp_w0")
        report["closure_baselines"] = {
            key: {name: archived[key][name] for name in names}
            for key in ("part2_ettm1_s0", "part2_cifar_s0", "part3_wikitext2_s0", "part4_algorithmic")
        }
        atomic_json(path, report)
    for task, run in ((obs.ETT, closure.bench_ettm1), (obs.VISION, closure.bench_cifar)):
        commit_trial(report, "exp3_lpc_surp", f"{task}/s0", lambda: run(torch.device("cuda"), [(LPC, LPC_SPEC)])[LPC], path)
    task = "WikiText-2"
    build, cfg = sequence_config(task, LPC, 64, 4, 1, 4, rwb.TARGET_PARAMS, lpc=True)
    commit_trial(report, "exp3_lpc_surp", f"{task}/s0", lambda: run_sequence(task, LPC, WikiData("cuda"), build, cfg), path)
    for task, seed in ORTHO_CASES:
        commit_trial(report, "exp3_lpc_surp", f"{task}/s{seed}", lambda: run_ortho(task, seed), path)


def choose_exp4(report):
    if len(report.get("exp1_listops", {})) != 3 or len(report.get("exp3_lpc_surp", {})) != 8:
        raise ValueError("Complete experiments 1 and 3 before selecting experiment 4's configuration")
    listops, lpc = report["exp1_listops"], report["exp3_lpc_surp"]
    baseline = report["closure_baselines"]
    clean, old = "v7.30_ba4", "v7.30_ba4_surp_w0"
    ks, rk = listops["v7.40_ba4_ks"], listops["v7.30_ba4_rk"]
    ks_gain = ks["valid_best"] - rk["valid_best"]
    ks_test_delta = ks["test"]["accuracy"] - rk["test"]["accuracy"]
    p_scores = [lpc[f"{obs.PARITY}/s{seed}"]["score"] for seed in (0, 1, 2)]
    cutoff = baseline["part4_algorithmic"][clean]
    lpc_checks = dict(
        ett_clean=lpc[f"{obs.ETT}/s0"]["clean_mse"] <= baseline["part2_ettm1_s0"][clean]["clean_mse"],
        ett_stress=lpc[f"{obs.ETT}/s0"]["sensor_stress_mse"] <= baseline["part2_ettm1_s0"][clean]["sensor_stress_mse"],
        cifar=lpc[f"{obs.VISION}/s0"]["top1"] >= baseline["part2_cifar_s0"][clean]["top1"],
        wiki=lpc["WikiText-2/s0"]["valid_best_bpb"] <= baseline["part3_wikitext2_s0"][clean]["valid_best_bpb"],
        wiki_test=lpc["WikiText-2/s0"]["test_bpb"] <= baseline["part3_wikitext2_s0"][clean]["test_bpb"],
        parity=round(sum(p_scores) / len(p_scores), 2) >= cutoff["Parity_mean"],
        parity_seeds=all(round(got, 2) >= old_score for got, old_score in zip(p_scores, cutoff["Parity_s012"], strict=True)),
        a4=round(lpc[f"{obs.A4}/s0"]["score"], 2) >= cutoff["A4_s0"],
        mqar=round(lpc[f"{obs.MQAR}/s0"]["score"], 2) >= cutoff["MQAR_s0"],
        improves_wiki_vs_old=lpc["WikiText-2/s0"]["valid_best_bpb"] < baseline["part3_wikitext2_s0"][old]["valid_best_bpb"],
    )
    # Prefer a verified relative-surprise configuration without introducing an
    # untested interaction between LPC and the mixed stack route.
    use_lpc = all(lpc_checks.values())
    route = "KS" if ks_gain > 0 and ks_test_delta >= 0 and not use_lpc else "K"
    return dict(
        b_a=4, route=route, lpc=use_lpc, ks_listops_valid_gain=ks_gain,
        ks_listops_test_delta=ks_test_delta, lpc_checks=lpc_checks,
    )


@torch.inference_mode()
def evaluate_s5(model, data, length, split="test"):
    model.eval()
    counts = torch.zeros(2, dtype=torch.long, device="cuda")
    examples = 0
    rng = generator(32231 if split == "valid" else 43981)
    for x, y, _ in data.batches(split, 64, rng, length=length):
        with autocast():
            correct = model(x).argmax(-1) == y
        counts += torch.stack((correct.sum(), correct[:, -1].sum()))
        examples += x.shape[0]
    prefix, final = counts.tolist()
    return dict(prefix_accuracy=prefix / (examples * length), final_accuracy=final / examples,
                prefix_correct=prefix, final_correct=final, sequences=examples)


def run_s5(build, cfg):
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    model = build(cfg["inner"]).cuda()
    data = SyntheticData("S5", "cuda")
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=2e-3, weight_decay=0.01, fused=True)
    started = time.perf_counter()
    history, train_seconds = [], 0.0
    best_accuracy, best_state, best_epoch = -1.0, None, None
    with attention_backend(model):
        for epoch in range(8):
            model.train()
            set_lr(opt, 2e-3 * lr_factor(epoch, 8, 1))
            losses = torch.zeros((), device="cuda")
            torch.cuda.synchronize()
            epoch_start = time.perf_counter()
            for x, y, select in data.batches("train", 64, generator(epoch), steps=250):
                opt.zero_grad(set_to_none=True)
                with autocast():
                    pred = model(x, select).float()
                    loss = F.cross_entropy(pred.flatten(0, 1), y.flatten())
                    if cfg["lpc"]:
                        loss = loss + LPC_WEIGHT * model.backbone.core.collect_local_w0_loss()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses += loss.detach()
            torch.cuda.synchronize()
            train_seconds += time.perf_counter() - epoch_start
            value = losses.item() / 250
            if not math.isfinite(value):
                raise FloatingPointError(f"S5 {cfg['family']} epoch {epoch + 1}: {value}")
            valid = evaluate_s5(model, data, 32, "valid")
            accuracy = valid["final_accuracy"]
            if accuracy > best_accuracy:
                best_accuracy, best_state, best_epoch = accuracy, cpu_state(model), epoch + 1
            history.append(dict(epoch=epoch + 1, steps=250, loss=value, valid=valid))
            log(f"S5 {cfg['family']} | {epoch+1}/8 | loss={value:.4f} valid={accuracy:.4f}")
        model.load_state_dict(best_state)
        test = {str(length): evaluate_s5(model, data, length) for length in (32, 64, 128)}
    return dict(
        cfg, seed=0, test=test, total_state_bytes=state_bytes(model), history=history,
        valid_best=best_accuracy, selected_epoch=best_epoch,
        train_steps=2000, batch=64, lr=2e-3, ms_per_step=train_seconds / 2,
        elapsed_seconds=time.perf_counter() - started, peak_mib=peak_mib(),
    )


def run_exp4(report, path):
    if "exp4_config" not in report:
        report["exp4_config"] = choose_exp4(report)
        atomic_json(path, report)
    choice = report["exp4_config"]
    families = ("NeuroField v7.40", ROPE)
    wiki = None
    for target, width, layers, heads, assoc_heads in SCALES:
        for family in families:
            build, cfg = sequence_config(
                "WikiText-2", family, width, layers, heads, assoc_heads, target,
                choice["route"], choice["lpc"] and family != ROPE,
            )
            if abs(cfg["target_error_fraction"]) > 0.05:
                raise ValueError(f"Cannot match scaling budget: {cfg}")
            key = f"{target}/{family}"
            def run():
                nonlocal wiki
                if wiki is None:
                    wiki = WikiData("cuda")
                try:
                    return run_sequence("WikiText-2", key, wiki, build, cfg)
                except torch.OutOfMemoryError:
                    if target != 5_000_000:
                        raise
                torch.cuda.empty_cache()
                return run_sequence("WikiText-2", key, wiki, build, cfg, micro_batch=32)
            commit_trial(report, "exp4_scaling", key, run, path)
    for family in families:
        build, cfg = sequence_config(
            "S5", family, 64, 4, 2, 4, 300_000, choice["route"], choice["lpc"] and family != ROPE,
        )
        commit_trial(report, "exp4_s5", family, lambda: run_s5(build, cfg), path)


def verify_results(report):
    expected = {
        "exp1_listops": set(LIST_MODELS),
        "exp2_overload": {f"{family}/N{n}" for family in OVERLOAD_MODELS for n in OVERLOAD_COUNTS},
        "exp2_paired_comparison": {str(n) for n in OVERLOAD_COUNTS},
        "exp3_lpc_surp": {
            f"{obs.ETT}/s0", f"{obs.VISION}/s0", "WikiText-2/s0",
            *(f"{task}/s{seed}" for task, seed in ORTHO_CASES),
        },
        "exp4_scaling": {
            f"{target}/{family}" for target, *_ in SCALES for family in ("NeuroField v7.40", ROPE)
        },
        "exp4_s5": {"NeuroField v7.40", ROPE},
    }
    json.dumps(report, allow_nan=False)
    for section, keys in expected.items():
        actual = set(report.get(section, {}))
        if actual != keys:
            raise ValueError(f"{section}: missing {sorted(keys - actual)}, unexpected {sorted(actual - keys)}")
    sequence_results = (
        (report["exp1_listops"], 4, 750),
        ({"WikiText-2/s0": report["exp3_lpc_surp"]["WikiText-2/s0"]}, 12, 250),
        (report["exp4_scaling"], 12, 250),
    )
    for sequence, epochs, steps in sequence_results:
        for key, row in sequence.items():
            if [epoch["steps"] for epoch in row["history"]] != [steps] * epochs or not row["test"]["targets"]:
                raise ValueError(f"{key}: incomplete training or test")
    for key, row in report["exp2_overload"].items():
        if row["train_steps"] != 500 or len(row["test_correctness"]) != row["test_targets"] or row["test_targets"] != 1024:
            raise ValueError(f"{key}: incomplete overload run")
    for key, row in report["exp4_s5"].items():
        if row["train_steps"] != 2000 or set(row["test"]) != {"32", "64", "128"}:
            raise ValueError(f"{key}: incomplete S5 run")
        if [epoch["steps"] for epoch in row["history"]] != [250] * 8:
            raise ValueError(f"{key}: incomplete S5 schedule")
        if any(length["sequences"] != 2048 for length in row["test"].values()):
            raise ValueError(f"{key}: incomplete S5 test")
    continuous = report["exp3_lpc_surp"]
    cifar = continuous[f"{obs.VISION}/s0"]["history"]
    if [row["epoch"] for row in cifar] != list(range(1, obs.vision.EPOCHS + 1)):
        raise ValueError("Incomplete Patch-CIFAR-10 schedule")
    ett = continuous[f"{obs.ETT}/s0"]
    sched = obs.train.schedule(obs.ETT, "full")
    ett_epochs = min(sched.epochs, ett["selected_epoch"] + sched.patience) if sched.patience else sched.epochs
    if [row["epoch"] for row in ett["history"]] != list(range(1, ett_epochs + 1)):
        raise ValueError("Incomplete ETTm1 schedule or early stopping")
    for task, seed in ORTHO_CASES:
        row = continuous[f"{task}/s{seed}"]
        if task == obs.MQAR:
            sched = obs.train.schedule(task, "full")
            expected_steps = sched.epochs * sched.steps
        else:
            expected_steps = obs.v1.TRACK.STEPS
        if row["gradient_steps"] != expected_steps:
            raise ValueError(f"{task}/s{seed}: incomplete OrthoBench schedule")
    log("Verified all 27 trained trials, four paired comparisons, and finite JSON")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", type=int, choices=(1, 2, 3, 4), default=(1, 2, 3, 4))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--plan", action="store_true", help="Print parameter counts without training")
    parser.add_argument("--verify-results", action="store_true", help="Validate the complete results JSON")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    host = gpu_setup()
    if args.plan:
        for target, width, layers, heads, assoc_heads in SCALES:
            for family in ("NeuroField v7.40", ROPE):
                _, cfg = sequence_config("WikiText-2", family, width, layers, heads, assoc_heads, target)
                log(json.dumps(cfg))
        return
    lock_digest = sha256(os.fsencode(args.out.resolve())).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"nfv740_{lock_digest}.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else dict(
            protocol_version=1, device=host,
            listops_public_baselines={"RoPE-Transformer": 0.3730, "NeuroField v6": 0.2093, "NeuroField v7.20": 0.2045},
        )
        if report["protocol_version"] != 1 or report["device"] != host:
            raise ValueError("Use a separate --out for this incompatible benchmark output")
        if args.verify_results:
            verify_results(report)
            return
        experiments = {1: run_exp1, 2: run_exp2, 3: run_exp3, 4: run_exp4}
        for number in args.experiments:
            experiments[number](report, args.out)


if __name__ == "__main__":
    main()
