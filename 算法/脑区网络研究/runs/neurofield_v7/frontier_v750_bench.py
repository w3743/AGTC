"""Run the NeuroField v7.50 Step A3 suite on the local N1X in WSL."""

from __future__ import annotations

import argparse
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile
import time
from unittest.mock import patch

import torch

from . import backbone, frontier_v740_bench as v740

obs, rwb = v740.obs, v740.rwb
HERE = Path(__file__).resolve().parent
OUT = HERE / "frontier_v750_results.json"
PYTHON = "/root/.cache/agtc-neurofield-v2/venv/bin/python"
GPU = "NVIDIA RTX Spark N1X"
FAMILY = "v7.50_soft_stack"
WIKI = "WikiText-2"
PILOT_DIR = Path(
    "/mnt/c/Users/S3743/.gemini/antigravity/brain/"
    "ca30f48e-98b2-425a-b840-66019d604b79/scratch"
)
LOCKED = dict(
    use_soft_stack=True, stack_heads=2, cel_decay_range=(0.50, 0.999),
    assoc_max_half_life=2048.0, b_a=4, m_a=4, k_props=1, a_lanes=2, d_h=16,
    route="K", mode="S", tau=0.25, c_a=4.0, tau_route=0.75, tau_gate=1.0,
    sinkhorn_iters=6, eta_init_bias=-1.5, use_surprise_gate=False,
)
LISTOPS_BASELINES = {
    "v7.30_ba4_rk": 0.2085, "v7.40_ba4_ks": 0.2105,
    "v7.40_ba4_stack": 0.2215, "RoPE-Transformer": 0.3730,
}
ORTHO_BASELINE = dict(A4_s0=100.00, MQAR_s0=99.56, Parity_mean=90.83, Parity_s012=[98.61, 79.44, 94.43])
S5_LENGTHS = ("32", "64", "128", "256")
ACTIONS = ("HOLD", "PUSH", "POP")
REQUESTED_LISTOPS_BYTES_PER_LAYER = 9_024


def gpu_setup():
    if sys.executable != PYTHON:
        raise RuntimeError(f"Run via local.sh with {PYTHON}; got {sys.executable}")
    host = v740.gpu_setup()
    if torch.cuda.get_device_name(0) != GPU and not torch.cuda.get_device_name(0).startswith(GPU + " ("):
        raise RuntimeError(f"Expected {GPU}, got {host['name']}")
    return host | {"python": sys.executable}


def make_core(width, inner, layers, heads, assoc_heads):
    return backbone.NeuroFieldV7Backbone(
        width=width, inner=inner, layers=layers, heads=heads, assoc_heads=assoc_heads, **LOCKED,
    )


def matched_inner(build, target):
    inner, count = v740.choose_inner(build, target)
    if abs(count - target) > 0.01 * target:
        raise ValueError(f"{count:,} parameters outside 1% of {target:,}")
    return inner, count


def sequence_config(task):
    spec = rwb.TASK_SPECS[task]
    heads = 2 if task == "ListOps" else 1

    def build(inner):
        core = make_core(64, inner, 4, heads, 4)
        return rwb.SeqClassifierLM(rwb.StreamAdapter(core), spec["vocab"], spec["outputs"])

    target = rwb.TARGET_PARAMS
    inner, count = matched_inner(build, target)
    config = dict(
        family=FAMILY, width=64, layers=4, h_cel=heads, h_assoc=4, h_stack=2, inner=inner,
        route=LOCKED["route"], lpc=False, parameters=count, target_params=target,
        target_error_fraction=(count - target) / target,
    )
    return build, config


def sequence_state_size(build, inner):
    with torch.device("meta"):
        core = build(inner).backbone.core
        state = core.initial(1, "meta")
    total = sum(t.numel() * t.element_size() for t in state)
    return total, core.state_bytes_per_layer()


def ortho_model(task, width, inner, layers, heads, assoc_heads, a_lanes, m_a, k_props):
    if (a_lanes, m_a, k_props) != (LOCKED["a_lanes"], LOCKED["m_a"], LOCKED["k_props"]):
        raise ValueError("Unexpected OrthoBench geometry")
    core = make_core(width, inner, layers, heads, assoc_heads)
    public = obs.v2.recipe.v3
    model = public.public.make_model(public.TASKS[task], "AxiomNet", width)
    model.backbone = obs.v1.SequenceAdapter(core)
    return model


def ortho_configs():
    geometries, counts = {}, {}
    for task in dict.fromkeys(task for task, _ in v740.ORTHO_CASES):
        width, _, *shape = obs.GEOMETRY[task]
        target = obs.parameter_budgets()[task]
        inner, count = matched_inner(lambda i: ortho_model(task, width, i, *shape), target)
        geometries[task] = (width, inner, *shape)
        counts[task] = count
    return geometries, counts


@torch.inference_mode()
def stack_actions(model, data, batch):
    """Measure action probabilities, argmax counts and entropy on real test tokens."""
    core = model.backbone.core
    model.eval()
    scan = backbone.triton_soft_stack_scan
    sums = torch.zeros((core.layers, core.stack_heads, 3), device="cuda", dtype=torch.float64)
    hard_counts = torch.zeros_like(sums)
    entropy = torch.zeros_like(sums[..., 0])
    sequences = tokens = 0
    probabilities = []

    def capture(*args, **kwargs):
        result = scan(*args, **kwargs)
        probabilities.append(result[2])
        return result

    core.set_stack_action_summary(True)
    try:
        with patch.object(backbone, "triton_soft_stack_scan", capture):
            for x, y, select in data.batches("test", batch, v740.generator(43981)):
                probabilities.clear()
                with v740.autocast():
                    model(x, select)
                summary = core.stack_action_summary()
                if summary is None or len(probabilities) != core.layers:
                    raise ValueError("Missing per-layer SoftStack action data")
                # The backbone helper averages over padded timesteps, so remove
                # their contribution before accumulating over the whole split.
                real = torch.arange(x.shape[1], device=x.device) <= select[1][:, None]
                for layer, raw in enumerate(probabilities):
                    padded = raw[~real].sum(dim=0, dtype=torch.float64)
                    sums[layer] += summary[layer].double() * x.numel() - padded
                    probs = raw[real]
                    argmax = probs.argmax(dim=-1)
                    hard_counts[layer] += torch.stack([(argmax == i).sum(0) for i in range(len(ACTIONS))], dim=-1)
                    entropy[layer] -= torch.special.xlogy(probs, probs).sum(dim=(0, 2), dtype=torch.float64)
                sequences += y.numel()
                tokens += int(real.sum())
    finally:
        core.set_stack_action_summary(False)
    return dict(
        split="test", checkpoint="best_valid", sequences=sequences, nonpadding_tokens=tokens,
        action_order=list(ACTIONS), mean_probability=(sums / tokens).tolist(),
        hard_argmax_frequency=(hard_counts / tokens).tolist(), entropy_nats=(entropy / tokens).tolist(),
    )


def run_sequence(task):
    build, cfg = sequence_config(task)
    data = v740.ListOpsData("cuda") if task == "ListOps" else v740.WikiData("cuda")
    model = None

    def retain_model(inner):
        nonlocal model
        model = build(inner)
        return model

    row = v740.run_sequence(task, FAMILY, data, retain_model, cfg)
    core = model.backbone.core
    row["state_bytes_per_layer"] = core.state_bytes_per_layer()
    if task == "ListOps":
        requested = REQUESTED_LISTOPS_BYTES_PER_LAYER
        row["requested_state_bytes_per_layer"] = requested
        row["requested_total_state_bytes"] = requested * core.layers
        row["matches_requested_state_bytes"] = row["state_bytes_per_layer"] == requested
        for epoch in row["history"]:
            epoch["valid_acc"] = epoch["valid"]["accuracy"]
        start = time.perf_counter()
        row["soft_stack_actions"] = stack_actions(model, data, row["micro_batch"])
        row["soft_stack_actions"]["elapsed_seconds"] = time.perf_counter() - start
    return row


def run_ortho(task, seed, cache, geometries, stamp):
    obs.geometry.cache_clear()
    try:
        with patch.multiple(
            obs, CACHE=cache, GEOMETRY=geometries, task_model=ortho_model, FAMILY=FAMILY,
        ):
            row = obs.trial(task, seed, obs.runtime(), stamp)
    finally:
        obs.geometry.cache_clear()
    return row | {"score": obs.score_task(task, row["test"])}


def read_json(path):
    return json.loads(path.read_bytes())


def archived_baselines():
    closure = read_json(v740.closure.OUT_PATH)["part3_wikitext2_s0"]["v7.30_ba4"]
    scaling = read_json(v740.OUT)["exp4_scaling"]
    wiki = {}
    for name, row, heads, reference in (
        ("v7.30_ba4", closure, 1, 2.0784),
        ("v7.40 0.3M", scaling["300000/NeuroField v7.40"], 2, 2.0995),
        ("RoPE", scaling["300000/RoPE-Transformer"], None, 2.0995),
    ):
        wiki[name] = {
            key: row[key] for key in ("valid_best_bpb", "test_bpb", "ms_per_step", "peak_mib", "total_state_bytes")
        } | {"h_cel": heads, "test_bpb_rounded_reference": reference}
    return dict(
        listops=LISTOPS_BASELINES, wikitext2=wiki, ortho={"v7.30_ba4": ORTHO_BASELINE},
    )


def s5_pilot_boundary():
    pilots, sources = [], []
    for name in ("pilot_v750_results.json", "pilot_v750_bis_results.json"):
        path = PILOT_DIR / name
        raw = path.read_bytes()
        data = json.loads(raw)
        device = data["device"]
        if not device["name"].startswith(GPU) or device["capability"] != [12, 1] or "WSL2" not in device["kernel"]:
            raise ValueError(f"{name}: unexpected pilot device")
        sources.append(dict(path=str(path), sha256=sha256(raw).hexdigest(), status=data["status"], device=device))
        pilots.append(data)

    def arm(row, steps, *, per_position=False):
        if row["steps"] != steps or set(row["test"]) != set(S5_LENGTHS):
            raise ValueError("Incomplete S5 pilot arm")
        test = row["test"]
        for length in S5_LENGTHS:
            result = test[length]
            counts = result["position_correct"]
            n = result["sequences"]
            if n != 2048 or len(counts) != int(length) or counts[-1] != result["final_correct"]:
                raise ValueError("Incomplete S5 test counts")
            if sum(counts) != result["prefix_correct"]:
                raise ValueError("Inconsistent S5 test counts")
            if per_position and result["accuracy_t0_to_t5"] != [correct / n for correct in counts[:6]]:
                raise ValueError("Inconsistent S5 t=0..5 accuracies")
        return {key: row[key] for key in ("steps", "parameters", "ms_per_step", "test")}

    a1, bis = pilots
    if a1["status"] != "completed":
        raise ValueError("A1 pilot did not complete")
    fixed_and_curriculum = {
        stage: {name: arm(a1["s5"][stage][name], steps) for name in ("o4_dq", "o4_hh4", "o4_cayley", "rope")}
        for stage, steps in (("fixed", 2000), ("curriculum", 4000))
    }
    bis_arms = {}
    for stage, steps, names in (
        ("test_1a", 4000, {"o4_dq": "Pure O4-DQ", "o5_givens": "Pure O(5)"}),
        ("test_1b", 6000, {"neurofield_direct": "Direct-frame NeuroField O4-DQ", "rope": "RoPE-Transformer"}),
    ):
        run = bis[stage]
        if not run["complete"] or not run["matched"] or run["requested_steps"] != steps:
            raise ValueError(f"A1-bis {stage} is incomplete")
        bis_arms[stage] = {
            label: arm(run["arms"][key], steps, per_position=True) for key, label in names.items()
        }
    return dict(
        sources=sources, random_accuracy=a1["s5"]["random_accuracy"], test_lengths=[int(x) for x in S5_LENGTHS],
        a1=fixed_and_curriculum, a1_bis=bis_arms,
    )


def atomic_json(path, payload):
    # Stage on the same filesystem so replacement is atomic.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def commit_trial(report, section, key, run):
    group = report if key is None else report.setdefault(section, {})
    entry = section if key is None else key
    label = section if key is None else f"{section} / {key}"
    if entry in group:
        v740.log(f"SKIP {label} (completed)")
        return
    v740.log(f"START {label}")
    group[entry] = run()
    atomic_json(OUT, report)
    v740.log(f"DONE {label}")


def verify_results(report, geometries, counts):
    json.dumps(report, allow_nan=False)
    gen = report["exp2_generalization"]
    if set(report["exp1_listops"]) != {FAMILY} or set(gen) != {
        f"{WIKI}/s0", *(f"{task}/s{seed}" for task, seed in v740.ORTHO_CASES),
    }:
        raise ValueError("Missing or unexpected trained trials")
    listops = report["exp1_listops"][FAMILY]
    for task, row, epochs, steps in (
        ("ListOps", listops, 4, 750), (WIKI, gen[f"{WIKI}/s0"], 12, 250),
    ):
        build, config = sequence_config(task)
        spec = rwb.TASK_SPECS[task]
        history = row["history"]
        if any(row[key] != value for key, value in config.items()) or row["protocol"] != spec or row["seed"] != 0:
            raise ValueError(f"{task}: incorrect training configuration")
        if [(item["epoch"], item["steps"]) for item in history] != [(i + 1, steps) for i in range(epochs)]:
            raise ValueError(f"{task}: incomplete training schedule")
        metric = spec["metric"]
        best = (max if spec["higher_better"] else min)(history, key=lambda item: item["valid"][metric])
        if row["selected_epoch"] != best["epoch"] or row["valid_best"] != best["valid"][metric]:
            raise ValueError(f"{task}: incorrect validation checkpoint")
        if row["micro_batch"] != spec["batch"] or row["test"]["targets"] <= 0:
            raise ValueError(f"{task}: incorrect batch size or incomplete test")
        if min(row[key] for key in ("elapsed_seconds", "ms_per_step", "peak_mib")) <= 0:
            raise ValueError(f"{task}: invalid performance metrics")
        state_bytes, per_layer = sequence_state_size(build, row["inner"])
        if (row["total_state_bytes"], row["state_bytes_per_layer"]) != (state_bytes, per_layer):
            raise ValueError(f"{task}: inconsistent state size")
    if listops["test"]["targets"] != 2000:
        raise ValueError("Incorrect ListOps test coverage")
    requested = REQUESTED_LISTOPS_BYTES_PER_LAYER
    if (listops["requested_state_bytes_per_layer"], listops["requested_total_state_bytes"]) != (requested, requested * 4):
        raise ValueError("Incorrect ListOps requested state budget")
    if listops["matches_requested_state_bytes"] != (listops["state_bytes_per_layer"] == requested):
        raise ValueError("Incorrect ListOps state budget comparison")
    for epoch in listops["history"]:
        if epoch["valid_acc"] != epoch["valid"]["accuracy"]:
            raise ValueError("Inconsistent ListOps validation accuracy")
    actions = listops["soft_stack_actions"]
    if (actions["split"], actions["checkpoint"], actions["action_order"]) != ("test", "best_valid", list(ACTIONS)):
        raise ValueError("Incorrect SoftStack telemetry protocol")
    if actions["sequences"] != listops["test"]["targets"] or actions["nonpadding_tokens"] <= actions["sequences"]:
        raise ValueError("Incomplete SoftStack test telemetry")
    for key in ("mean_probability", "hard_argmax_frequency"):
        values = actions[key]
        if len(values) != 4 or any(len(layer) != 2 for layer in values):
            raise ValueError(f"Incorrect SoftStack {key} shape")
        for layer in values:
            for head in layer:
                if len(head) != 3 or not math.isclose(sum(head), 1, abs_tol=2e-6) or not all(-1e-7 <= p <= 1 + 1e-7 for p in head):
                    raise ValueError(f"Invalid SoftStack {key}: {head}")
    entropy = actions["entropy_nats"]
    if len(entropy) != 4 or any(len(layer) != 2 or not all(0 <= h <= math.log(3) for h in layer) for layer in entropy):
        raise ValueError("Invalid SoftStack entropy")

    for task, seed in v740.ORTHO_CASES:
        key = f"{task}/s{seed}"
        row = gen[key]
        target = obs.parameter_budgets()[task]
        if task == obs.MQAR:
            sched = obs.train.schedule(task, "full")
            expected_steps = sched.epochs * sched.steps
        else:
            expected_steps = obs.v1.TRACK.STEPS
        if (row["task"], row["seed"], row["family"], row["parameters"], row["budget"]) != (
            task, seed, FAMILY, counts[task], target,
        ):
            raise ValueError(f"{key}: incorrect budget or trial identity")
        if row["gradient_steps"] != expected_steps or row["inner"] != geometries[task][1]:
            raise ValueError(f"{key}: incorrect schedule or geometry")
        if row["score"] != obs.score_task(task, row["test"]):
            raise ValueError(f"{key}: inconsistent score")
    if report["s5_pilot_boundary"] != s5_pilot_boundary():
        raise ValueError("S5 boundary data or source checksums changed")
    v740.log("Verified seven trained trials, ListOps telemetry, S5 boundary data and finite JSON")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Print matched configurations without training")
    mode.add_argument("--verify-results", action="store_true", help="Validate the complete results JSON")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    host = gpu_setup()
    geometries, counts = ortho_configs()
    if args.plan:
        plan = {}
        for task in ("ListOps", WIKI):
            build, config = sequence_config(task)
            total, per_layer = sequence_state_size(build, config["inner"])
            plan[task] = config | dict(total_state_bytes=total, state_bytes_per_layer=per_layer)
        for task, shape in geometries.items():
            plan[task] = dict(geometry=shape, parameters=counts[task], budget=obs.parameter_budgets()[task])
        print(json.dumps(dict(device=host, backbone=LOCKED, configurations=plan), indent=2))
        return

    sources = obs.source_stamp() | {
        path.name: sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__), Path(v740.__file__), Path(rwb.__file__), Path(v740.ListOpsData.pack.__code__.co_filename))
    }
    header = dict(protocol_version=1, device=host, backbone=LOCKED, baselines=archived_baselines(), sources=sources)
    header = json.loads(json.dumps(header))
    tag = sha256(os.fsencode(OUT.resolve())).hexdigest()[:16]
    scratch = Path(tempfile.gettempdir()) / f"nfv750_{tag}"
    scratch.mkdir(exist_ok=True)
    with (scratch / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.verify_results and not OUT.is_file():
            raise ValueError(f"Missing benchmark results: {OUT}")
        report = read_json(OUT) if OUT.is_file() else header.copy()
        if any(report.get(key) != value for key, value in header.items()):
            raise ValueError("Results belong to a different benchmark configuration or source revision")
        if args.verify_results:
            verify_results(report, geometries, counts)
            return
        for exp in args.experiments:
            if exp == 1:
                commit_trial(report, "exp1_listops", FAMILY, lambda: run_sequence("ListOps"))
            elif exp == 2:
                section = "exp2_generalization"
                commit_trial(report, section, f"{WIKI}/s0", lambda: run_sequence(WIKI))
                for task, seed in v740.ORTHO_CASES:
                    commit_trial(
                        report, section, f"{task}/s{seed}",
                        lambda: run_ortho(task, seed, scratch / "ortho", geometries, sources),
                    )
            else:
                commit_trial(report, "s5_pilot_boundary", None, s5_pilot_boundary)


if __name__ == "__main__":
    main()
