"""Run reproducible functional, lesion, timing, and adaptation audits."""
from __future__ import annotations
import argparse
import html
import json
import math
import os
import platform
import shutil
import statistics
import struct
import subprocess
import time
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from baselines import CausalTransformer, DenseGRU, FixedRandomSparseCAN, MambaSSM, parameter_count
from freetopo_can import FreeTopoCAN
from micro_agtc import MODALITY_DIMS, MicroAGTC, drive_losses, flatten_observation, stack_transitions
from train_compare import resolve_device, rollout

CAPS = ["avoidance", "gimbal_scan", "occluded_memory", "low_bat_charge"]
MODEL_TYPES = {
    "freetopo": FreeTopoCAN, "dense_gru": DenseGRU, "fixed_sparse": FixedRandomSparseCAN,
    "mamba_ssm": MambaSSM, "causal_transformer": CausalTransformer,
}
BENCH_STEPS = 256
BENCH_WARMUPS = 10


def json_write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def discover(run_dir):
    found=[]
    for ckpt in sorted(run_dir.glob("**/checkpoint.pt")):
        meta_path=ckpt.parent/"meta.json"
        if not meta_path.exists():
            continue
        meta=json.loads(meta_path.read_text(encoding="utf-8"))
        name=meta.get("model", ckpt.parent.name.split("_seed")[0])
        if name in MODEL_TYPES:
            found.append((name, int(meta.get("seed", 0)), ckpt, meta))
    if not found:
        raise FileNotFoundError(f"No model checkpoint.pt + meta.json found under {run_dir}")
    return found


def load_model(name, checkpoint, device="cpu"):
    payload=torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"]
    kwargs = dict(payload.get("meta", {}).get("model_kwargs", {}))
    if name == "dense_gru":
        kwargs["hidden_size"] = state["gru.weight_hh"].shape[1]
    elif name == "mamba_ssm":
        kwargs["d_model"] = state["in_embed.weight"].shape[0]
    elif name == "causal_transformer":
        kwargs["d_model"] = state["in_embed.weight"].shape[0]
        kwargs["mlp_hidden"] = state["blocks.0.down_proj.weight"].shape[1]
    model = MODEL_TYPES[name](**kwargs)
    model.load_state_dict(state)
    model.eval()
    return model.to(device)


def set_font():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    preferred = ("Noto Sans CJK SC", "Noto Serif CJK SC", "Microsoft YaHei", "SimHei")
    plt.rcParams["font.sans-serif"] = [name for name in preferred if name in installed] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"]=False


def model_env(model):
    weight = model.action_head.weight
    return MicroAGTC(device=weight.device, dtype=weight.dtype)


def make_batch(env, capability, n, seed):
    gen=torch.Generator(device=env.device).manual_seed(seed)
    scene, world = env.reset(n, generator=gen, evaluation=True,
                             low_battery=capability == "low_bat_charge")
    if capability=="avoidance":
        # Concentrate the six real obstacles near the initial forward corridor.
        x = torch.linspace(0.8, 2.8, 6, device=env.device, dtype=env.dtype)
        scene = scene._replace(obstacles=world.position[:, None] + torch.stack((x, torch.zeros_like(x)), dim=-1),
                               radii=torch.full_like(scene.radii, 0.42))
    elif capability=="gimbal_scan":
        # Keep the sampled geometry intact and rotate it around the spawn point.
        offsets = scene.objects - world.position[:, None]
        active = offsets.gather(1, scene.rule[:, None, None].expand(-1, 1, 2)).squeeze(1)
        bearing = torch.atan2(active[:, 1], active[:, 0])
        jitter = torch.rand(n, generator=gen, device=env.device, dtype=env.dtype) - 0.5
        rotation = world.theta + math.pi + jitter - bearing
        cos, sin = rotation.cos()[:, None], rotation.sin()[:, None]

        def rotate(points):
            x, y = (points - world.position[:, None]).unbind(-1)
            return world.position[:, None] + torch.stack((cos * x - sin * y, sin * x + cos * y), dim=-1)

        scene = scene._replace(objects=rotate(scene.objects), obstacles=rotate(scene.obstacles))
    return scene, world


def capability_outcomes(env, model, cap, episodes, seed, lesion=None, horizon=96,
                        *, lock_gimbal=False, route_indices=None):
    scene, world=make_batch(env,cap,episodes,seed)
    initial=world.battery.clone()
    state=model.initial_state(episodes)
    obs=env.observe(scene,world)
    mask=None
    if lesion is not None:
        mask=torch.zeros(model.M,dtype=torch.bool,device=env.device); mask[lesion]=True
    collided=torch.zeros_like(initial,dtype=torch.bool)
    charged=torch.zeros_like(collided)
    scanned=torch.zeros_like(collided)
    occluded_seen=torch.zeros_like(collided)
    post_occlusion_reached=torch.zeros_like(collided)
    if cap == "gimbal_scan":
        horizon = min(horizon, 20)
    route_kwargs = {} if route_indices is None else {"route_indices": route_indices}
    with torch.no_grad():
        for _ in range(horizon):
            out=model.step(obs,state,lesion_mask=mask, **route_kwargs)
            state=out.state
            action = out.action
            if lock_gimbal:
                action = torch.cat((action[:, :2], torch.zeros_like(action[:, 2:])), dim=-1)
            world,obs,tr=env.step(scene,world,action,out.awake.float().mean(-1))
            collided |= tr.collided
            charged |= tr.charged
            scanned |= (tr.goal_signal > 0.25) & (world.time < scene.occ_start)
            occluded_seen |= tr.occluded
            post_occlusion_reached |= (tr.goal_distance<0.55) & (world.time >= scene.occ_end)
    if cap=="avoidance": success=~collided
    elif cap=="gimbal_scan": success=scanned
    elif cap=="occluded_memory": success=post_occlusion_reached & occluded_seen
    else: success=charged & (initial<0.45)
    eligible=torch.ones_like(success) if cap!="low_bat_charge" else initial<0.45
    return success[eligible]


def capability_score(env, model, cap, episodes, seed, lesion=None, horizon=96):
    outcomes = capability_outcomes(env, model, cap, episodes, seed, lesion, horizon)
    return float(outcomes.sum() / max(len(outcomes), 1))


def gimbal_comparison(model, episodes, seed):
    env = model_env(model)
    free = capability_outcomes(env, model, "gimbal_scan", episodes, seed)
    locked = capability_outcomes(env, model, "gimbal_scan", episodes, seed, lock_gimbal=True)
    free_only = int((free & ~locked).sum())
    locked_only = int((locked & ~free).sum())
    discordant = free_only + locked_only
    p_value = sum(math.comb(discordant, k) / (2 ** discordant)
                  for k in range(free_only, discordant + 1))
    return {"episodes": episodes, "seed": seed, "horizon": 20,
            "active": float(free.float().mean()), "locked": float(locked.float().mean()),
            "active_only": free_only, "locked_only": locked_only,
            "paired_one_sided_p": p_value,
            "active_significantly_better": free_only > locked_only and p_value < 0.05}


@torch.no_grad()
def counterfactual_routing_audit(model, episodes, seed):
    """Force the most-used normal-battery modules on paired capability trials."""
    if not isinstance(model, FreeTopoCAN):
        raise TypeError("CFR-Audit requires FreeTopoCAN")
    if episodes < 1:
        raise ValueError("CFR-Audit requires at least one episode")
    env = model_env(model)
    gen = torch.Generator(device=env.device).manual_seed(seed)
    scene, world = env.reset(episodes, generator=gen, evaluation=True, low_battery=True)
    # Use the reset's sampled battery quantile in the normal range [0.68, 0.95].
    world = world._replace(battery=0.68 + 0.27 * ((world.battery - 0.18) / 0.10))
    horizon = 96
    was_training = model.training
    model.eval()
    try:
        state = model.initial_state(episodes)
        obs = env.observe(scene, world)
        awake_counts = torch.zeros(model.M, device=env.device, dtype=torch.int64)
        for _ in range(horizon):
            out = model.step(obs, state)
            state = out.state
            awake_counts += out.awake.sum(0)
            world, obs, _ = env.step(scene, world, out.action, out.awake.float().mean(-1))
        mean_awake = awake_counts / (episodes * horizon)
        indices = awake_counts.argsort(descending=True, stable=True)[:model.K]
        mask = torch.zeros_like(awake_counts, dtype=torch.bool).scatter_(0, indices, True)
        probes = {}
        for offset, cap in enumerate(("low_bat_charge", "occluded_memory"), start=1):
            probe_seed = seed + offset
            baseline = capability_outcomes(env, model, cap, episodes, probe_seed, horizon=horizon)
            fixed = capability_outcomes(env, model, cap, episodes, probe_seed, horizon=horizon,
                                        route_indices=indices)
            baseline_rate = float(baseline.sum() / max(len(baseline), 1))
            fixed_rate = float(fixed.sum() / max(len(fixed), 1))
            probes[cap] = {"seed": probe_seed, "eligible_episodes": len(baseline),
                           "baseline": baseline_rate, "fixed_route": fixed_rate,
                           "drop": baseline_rate - fixed_rate}
        return {"episodes": episodes, "seed": seed, "horizon": horizon,
                "normal_battery_mean_awake": mean_awake.tolist(),
                "fixed_route_indices": indices.tolist(), "fixed_route_mask": mask.tolist(),
                "probes": probes}
    finally:
        model.train(was_training)


def lesion_audit(models, episodes, seed):
    out={}
    for name,model in models.items():
        env=model_env(model)
        scores=np.zeros((model.M,len(CAPS)),dtype=float)
        base=np.array([capability_score(env,model,c,episodes,seed+100*i) for i,c in enumerate(CAPS)])
        for m in range(model.M):
            for j,cap in enumerate(CAPS):
                scores[m,j]=capability_score(env,model,cap,episodes,seed+100*j,lesion=m)
        drop=np.maximum(base[None,:]-scores,0.0)
        # Per capability best lesion's target-vs-other capability selectivity.
        selects=[]
        for j in range(4):
            i=int(np.argmax(drop[:,j])); others=np.delete(drop[i],j)
            selects.append(float(drop[i,j]-others.mean()))
        row_sums=drop.sum(axis=1)
        if row_sums.sum()>0:
            p=row_sums/row_sums.sum(); gini=float((np.abs(p[:,None]-p[None,:]).sum())/(2*model.M))
        else: gini=0.0
        out[name]={"baseline":dict(zip(CAPS,base.tolist())),"lesion_scores":scores.tolist(),"drop_matrix":drop.tolist(),
                   "selectivity_by_capability":dict(zip(CAPS,selects)),"specialization_index":float(np.mean(selects)),"row_gini":gini}
    return out


def atlas(model, episodes, seed):
    env=model_env(model); M=model.M
    E=model.E.detach().cpu().numpy().tolist() if isinstance(model,FreeTopoCAN) else None
    A=model.A.detach().cpu().numpy().tolist() if isinstance(model,FreeTopoCAN) else None
    R=model.R.detach().cpu().numpy().tolist() if isinstance(model,FreeTopoCAN) else None
    tau=(1/model.alpha.detach()).cpu().numpy().tolist() if isinstance(model,FreeTopoCAN) else None
    usage=np.zeros((M,len(CAPS)),dtype=float)
    for j,cap in enumerate(CAPS):
        scene,world=make_batch(env,cap,episodes,seed+17*j); state=model.initial_state(episodes); obs=env.observe(scene,world); hist=[]
        with torch.no_grad():
            for _ in range(96):
                out=model.step(obs,state); state=out.state
                hist.append(out.awake.float().mean(0))
                world,obs,_=env.step(scene,world,out.action,out.awake.float().mean(-1))
        usage[:,j]=torch.stack(hist).mean(0).cpu().numpy()
    graph={}
    if A is not None:
        a=np.abs(np.asarray(A)); binary=a>np.median(a[a>0]) if np.any(a>0) else a>0
        deg=binary.sum(0)
        # Undirected projection clustering and characteristic path length.
        adj=(binary|binary.T).astype(float); np.fill_diagonal(adj,0)
        triangles=np.trace(adj@adj@adj)/6; triples=sum(d*(d-1)/2 for d in adj.sum(0)); clustering=float(triangles/triples) if triples else 0.0
        dist=np.where(adj>0,1,np.inf); np.fill_diagonal(dist,0)
        for k in range(M): dist=np.minimum(dist,dist[:,k,None]+dist[None,k,:])
        finite=dist[np.isfinite(dist)&(dist>0)]; path=float(finite.mean()) if len(finite) else None
        density=float(binary.sum()/max(M*(M-1),1))
        mean_degree=float(adj.sum(0).mean())
        random_clustering=density
        random_path=(math.log(M)/math.log(mean_degree)) if mean_degree>1 else None
        gamma=clustering/random_clustering if random_clustering else None
        lam=path/random_path if path is not None and random_path else None
        sigma=(gamma/lam) if gamma is not None and lam else None
        graph={"density":density,"in_degree":binary.sum(0).astype(int).tolist(),"out_degree":binary.sum(1).astype(int).tolist(),"clustering_coefficient":clustering,"mean_path_length":path,
               "random_reference_clustering":random_clustering,"random_reference_path_length":random_path,"small_world_sigma":sigma}
    return {"E":E,"A":A,"R":R,"tau_m":tau,"A_graph_stats":graph,"awake_heatmap":usage.tolist(),
            "signed_graph": isinstance(model, FreeTopoCAN) and model.use_signed_graph}


def benchmark_setup(model, env, scene, world, obs):
    if isinstance(model,FreeTopoCAN):
        checks, disagreement_steps = {}, {}
        deterministic_disagreements = {}
        active_total = 0
        with torch.no_grad():
            for lesion_enabled in (False, True):
                ref = model.initial_state(1)
                sp = model.initial_state(1)
                current_world, current_obs = world, obs
                lesion = None
                peak = 0.0
                disagreements = 0
                deterministic_mismatches = 0
                for i in range(160):
                    if lesion_enabled and i == 16:
                        lesion = F.one_hot(ref_awake[0].nonzero()[0, 0], model.M).bool()
                    x = model.step(current_obs, ref, lesion_mask=lesion)
                    y = model.step_sparse_cpu(current_obs, sp, lesion_mask=lesion)
                    if model.use_adaptive_k and not lesion_enabled:
                        active_total += int(y.awake.sum())
                    disagreements += int(not torch.equal(x.awake, y.awake))
                    deterministic_mismatches += int(
                        not (torch.equal(x.hard_det, x.awake) and torch.equal(y.hard_det, y.awake)))
                    pairs = (*zip(x.state, y.state), (x.action, y.action),
                             (x.world_pred, y.world_pred), (x.wake_probs, y.wake_probs))
                    peak = max(peak, *(float((a - b).abs().max()) for a, b in pairs if a is not None))
                    ref, sp, ref_awake = x.state, y.state, x.awake
                    current_world, current_obs, _ = env.step(
                        scene, current_world, x.action, x.awake.float().mean(-1))
                    if i + 1 in (32, 160):
                        key = f"{i + 1}_{'lesion' if lesion_enabled else 'intact'}"
                        checks[key] = peak
                        disagreement_steps[key] = disagreements
                        deterministic_disagreements[key] = deterministic_mismatches
        funcs = {"step_sparse_cpu": model.step_sparse_cpu, "step": model.step}
        # Count matrix products in the recurrent core, excluding encoders, heads
        # and the router. Even sleeping columns supply keys for frozen messages.
        per_receiver = (4 * model.mod_dim * model.d + 4 * model.d * model.r
                        + 6 * model.d**2 + 2 * model.M * model.r)
        if model.use_block_fwp:
            f = model.fwp_dim
            # Input/output projections, two matrix-vector products and the gated rank-one update.
            per_receiver += 2 * model.d * (3 * f + 2) + model.d * f + 3 * f**2
        sender_keys = model.M * model.r**2
        actual_mean_k = active_total / 160 if model.use_adaptive_k else model.K
        core_macs = {"step_sparse_cpu": actual_mean_k * per_receiver + sender_keys,
                     "step": model.M * per_receiver + sender_keys}
        result = {"max_abs_diff": max(checks.values()), "equivalence": checks,
                  "route_disagreement_steps": disagreement_steps,
                  "deterministic_route_disagreement_steps": deterministic_disagreements,
                  "passed": (max(checks.values()) < 1e-5 and not any(disagreement_steps.values())
                             and not any(deterministic_disagreements.values())),
                  "sparse_kernel": "linear_block_views" if model.d >= 96 else "indexed_bmm",
                  "M": model.M, "d": model.d, "K": model.K}
        if model.use_adaptive_k:
            result["mean_awake_k"] = actual_mean_k
    elif isinstance(model, MambaSSM):
        funcs = {"MambaSSM.step": model.step}
        result = {"d_model": model.d_model, "d_inner": model.d_inner, "n_layers": model.n_layers}
        core_macs = {"MambaSSM.step": model.core_macs_per_step()}
    elif isinstance(model, CausalTransformer):
        funcs = {"CausalTransformer.step": model.step}
        result = {"d_model": model.d_model, "mlp_hidden": model.mlp_hidden, "n_layers": model.n_layers}
        core_macs = {"CausalTransformer.step": model.core_macs_per_step(BENCH_STEPS)}
    else:
        funcs={"DenseGRU.step":model.step}; result={"hidden_size": model.hidden_size}
        core_macs = {"DenseGRU.step": 3 * model.hidden_size * (
            model.gru.input_size + model.hidden_size)}
    result["threads"] = torch.get_num_threads()
    result["batch_size"] = 1
    result["parameter_count"] = parameter_count(model)
    result["recurrent_core_macs_per_step"] = core_macs
    return result, funcs


@torch.no_grad()
def benchmark(models, repeats, seed):
    torch.set_num_threads(1)
    env = MicroAGTC()
    scene, world = env.reset(1, generator=torch.Generator().manual_seed(seed), evaluation=True)
    obs = env.observe(scene, world)
    sequence = benchmark_inputs(seed).split(1)
    results, paths = {}, []
    for name, checkpoint in models.items():
        model = deepcopy(checkpoint).cpu().eval()
        result, funcs = benchmark_setup(model, env, scene, world, obs)
        result["timings"] = {}
        results[name] = result
        paths.extend((name, path, fn, model.initial_state(1), []) for path, fn in funcs.items())

    # Rotate the order of the paths across samples to reduce timing bias
    # from thermal, frequency and scheduling changes during the benchmark.
    for repeat in range(BENCH_WARMUPS + repeats):
        start = repeat % len(paths)
        for _, _, fn, initial, samples in paths[start:] + paths[:start]:
            state = initial
            t = time.perf_counter()
            for x in sequence:
                state = fn(x, state).state
            elapsed = time.perf_counter() - t
            if repeat >= BENCH_WARMUPS:
                samples.append(elapsed * 1000 / len(sequence))
    for name, path, _, _, samples in paths:
        results[name]["timings"][path] = {
            "median_ms_per_step": statistics.median(samples),
            "p95_ms_per_step": float(np.percentile(samples, 95)),
            "samples": len(samples), "steps_per_sample": len(sequence), "warmup_rounds": BENCH_WARMUPS,
            "raw_ms_per_step": samples,
        }
    return results


def benchmark_inputs(seed):
    env = MicroAGTC()
    scene, world = env.reset(BENCH_STEPS, generator=torch.Generator(device=env.device).manual_seed(seed),
                             evaluation=True)
    return env.observe(scene, world, flat=True).contiguous()


def scaling_models(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        free = FreeTopoCAN(M=16, d=192, K=5)
        dense = DenseGRU(target_params=parameter_count(free), M=free.M, mod_dim=free.mod_dim)
    return {"freetopo": free, "dense_gru": dense}


@torch.no_grad()
def export_native_input(path, model, inputs):
    """Write AGTCBN03 dimensions and extensions, float message scale, weights, and observations."""
    if inputs.shape != (BENCH_STEPS, sum(MODALITY_DIMS.values())):
        raise ValueError("expected 256 flat observations for the native benchmark")
    free = isinstance(model, FreeTopoCAN)
    mod_dim = model.encoder.encoders[next(iter(MODALITY_DIMS))][0].out_features
    dims = (0, mod_dim, model.M, model.d, model.K, model.r) if free else (
        1, mod_dim, 0, model.hidden_size, 0, 0)
    extensions = (model.use_input_ema, model.use_block_fwp, model.use_pred_err,
                  model.use_signed_graph, model.fwp_dim, model.use_adaptive_k,
                  model.k_min, model.k_max, model.use_global_mod) if free else (0,) * 9
    common = [model.encoder.encoders[name][0] for name in MODALITY_DIMS]
    common += [model.action_head, model.world_head]
    weights = [value for layer in common for value in (layer.weight, layer.bias)]
    if free:
        weights.extend(value for layer in (model.router[0], model.router[2])
                       for value in (layer.weight, layer.bias))
        weights.extend(getattr(model, name) for name in (
            "E", "A", "R", "alpha", "P", "W_q", "W_k", "U", "W_cell", "b_cell", "V"))
        if model.use_input_ema:
            weights.extend((model.ema_logits, model.ema_mix))
        if model.use_block_fwp:
            weights.extend((model.W_fwp_in, model.b_fwp_in, model.W_fwp_out))
        if model.use_pred_err:
            weights.extend(value for layer in (model.err_router, model.err_proj)
                           for value in (layer.weight, layer.bias))
        if model.use_adaptive_k:
            weights.append(model.route_threshold)
        if model.use_global_mod:
            weights.extend((model.global_mod.weight, model.global_mod.bias))
    else:
        weights.extend(getattr(model.gru, name) for name in (
            "weight_ih", "bias_ih", "weight_hh", "bias_hh"))
    with path.open("wb") as stream:
        scale = model.message_scale if free else 0.0
        stream.write(struct.pack("<8s15If", b"AGTCBN03", *dims, *extensions, scale))
        for tensor in (*weights, inputs):
            stream.write(tensor.detach().cpu().numpy().astype("<f4", copy=False).tobytes(order="C"))


@torch.no_grad()
def validate_native_trace(model, inputs, trace):
    state = model.initial_state(1)
    free = isinstance(model, FreeTopoCAN)
    reference = []
    for x in inputs.split(1):
        out = model.step(x, state)
        state = out.state
        recurrent = (state.h, state.m, out.awake, out.wake_probs) if free else (state,)
        reference.append(torch.cat([v.flatten() for v in (out.action, out.world_pred, *recurrent)]))
    expected = torch.stack(reference).numpy()
    actual = np.fromfile(trace, dtype="<f4")
    if actual.size != expected.size:
        return {"max_abs_diff": None, "passed": False}
    actual = actual.reshape(expected.shape)
    diff = float(np.max(np.abs(actual - expected)))
    routes_match = not free or np.array_equal(
        actual[:, -2 * model.M:-model.M], expected[:, -2 * model.M:-model.M])
    return {"max_abs_diff": diff if math.isfinite(diff) else None,
            "passed": routes_match and math.isfinite(diff) and diff < 1e-4}


def native_benchmark(output, groups, repeats, seed):
    torch.set_num_threads(1)
    compiler = shutil.which("g++")
    if compiler is None:
        return {"available": False, "reason": "g++ not found"}
    flags = ["-O3", "-march=native", "-std=c++17"]
    inputs = benchmark_inputs(seed)
    results = {}
    source = Path(__file__).with_name("bench_native_cpu.cpp")
    with TemporaryDirectory(prefix="native_bench_", dir=output) as temp:
        work = Path(temp)
        exe = work / ("bench_native_cpu.exe" if platform.system() == "Windows" else "bench_native_cpu")
        subprocess.run([compiler, *flags, os.path.relpath(source, work), "-o", exe.name],
                       cwd=work, check=True)
        for width, models in groups.items():
            results[width] = {}
            for name, checkpoint in models.items():
                model = deepcopy(checkpoint).cpu().eval()
                data, trace = work / "input.bin", work / "trace.bin"
                export_native_input(data, model, inputs)
                run = subprocess.run([str(exe), data.name, trace.name, "--repeats", str(repeats)],
                                     cwd=work, check=True, capture_output=True, text=True)
                results[width][name] = {
                    **json.loads(run.stdout), **validate_native_trace(model, inputs, trace)}
    passed = all(model["passed"] for group in results.values() for model in group.values())
    return {"available": True, "compiler": compiler, "flags": flags, "threads": 1,
            "batch_size": 1, "passed": passed, "groups": results}


def gradient_probe(model, seed):
    """Compare task gradients at the checkpoint on one reproducible 96-step rollout."""
    model.train()
    params = {"action_head": model.action_head.weight}
    if type(model) is FreeTopoCAN:
        params["router"] = model.router[-1].weight
    torch.manual_seed(seed + 2)
    env = model_env(model)
    try:
        _, stats = rollout(env, model, 32, torch.Generator(device=env.device).manual_seed(seed),
                           noise_rng=torch.Generator(device=env.device).manual_seed(seed + 1))
        losses = ["goal_loss", "battery_loss", "collision_loss", "world_loss"]
        if "router" in params:
            losses.append("routing_loss")
        result = {}
        for i, name in enumerate(losses):
            grads = torch.autograd.grad(stats[name], tuple(params.values()),
                                        retain_graph=i + 1 < len(losses), allow_unused=True)
            result[name] = {group: None if grad is None else float(grad.norm())
                            for group, grad in zip(params, grads)}
            if grads[0] is not None:
                result[name]["action_head_rows"] = grads[0].norm(dim=1).tolist()
        return {"scene_seed": seed, "noise_seed": seed + 1, "routing_seed": seed + 2,
                "batch_size": 32, "steps": 96, "unweighted_gradient_l2": result}
    finally:
        model.eval()


def eval_task(env,model,episodes,seed,swapped=False,drag=1.0):
    gen=torch.Generator(device=env.device).manual_seed(seed)
    scene,world=env.reset(episodes,generator=gen,evaluation=True,low_battery=not swapped,left_drag=drag)
    if swapped: scene=scene._replace(rule=1-scene.rule)
    state=model.initial_state(episodes); obs=env.observe(scene,world); reached=torch.zeros_like(world.battery,dtype=torch.bool); charged=torch.zeros_like(reached); collided=torch.zeros_like(reached)
    with torch.no_grad():
        for _ in range(96):
            out=model.step(obs,state); state=out.state
            world,obs,tr=env.step(scene,world,out.action,out.awake.float().mean(-1))
            reached |= tr.goal_distance<0.55; charged |= tr.charged; collided |= tr.collided
    return float(reached.float().mean()), float(charged.float().mean()), float((~collided).float().mean())


def adapt(model, name, steps, seed, episodes=8):
    model=deepcopy(model)
    env=model_env(model); before_new,_,_=eval_task(env,model,episodes,seed+300,swapped=True,drag=.55); before_old,before_charge,before_avoid=eval_task(env,model,episodes,seed+400,swapped=False)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,fused=env.device.type == "cuda")
    torch.manual_seed(seed + 501)
    model.train(); gen=torch.Generator(device=env.device).manual_seed(seed+500)
    for i in range(steps):
        swapped=(i%2==0)
        scene,world=env.reset(8,generator=gen,evaluation=False,low_battery=not swapped,left_drag=.55)
        if swapped: scene=scene._replace(rule=1-scene.rule)
        state=model.initial_state(8); obs=env.observe(scene,world); transitions=[]
        for _ in range(48):
            out=model.step(obs,state); state=out.state
            world,obs,tr=env.step(scene,world,out.action,out.awake.float().mean(-1))
            transitions.append(tr)
        # Task loss plus the same physical safety and battery terms used in the project.
        trace = stack_transitions(transitions)
        terms = drive_losses(trace, trace.goal_distance.new_zeros(()))
        loss = trace.goal_distance.mean() + 5 * terms["collision_loss"] + 0.5 * terms["battery_loss"]
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step()
    model.eval()
    after_new,_,_=eval_task(env,model,episodes,seed+300,swapped=True,drag=.55); after_old,after_charge,after_avoid=eval_task(env,model,episodes,seed+400,swapped=False)
    return {"steps":steps,"new_rule_recovery_before":before_new,"new_rule_recovery_after":after_new,"new_rule_recovery_gain":after_new-before_new,
            "old_rule_goal_retention":after_old,"old_rule_goal_before":before_old,"low_battery_charge_retention":after_charge,"low_battery_charge_before":before_charge,
            "avoidance_retention":after_avoid,"avoidance_before":before_avoid,
            "old_skill_retention":float((after_avoid+after_charge)/2)}


@torch.no_grad()
def _audit_episode(model, env, episodes, seed, *, low_battery, swapped=False,
                   drag=1.0, fast_w_base=None, record_steps=0):
    if not 0 <= record_steps <= 96:
        raise ValueError("record_steps must be in [0, 96]")
    gen = torch.Generator(device=env.device).manual_seed(seed)
    scene, world = env.reset(episodes, generator=gen, evaluation=True,
                             low_battery=low_battery, left_drag=drag)
    if swapped:
        scene = scene._replace(rule=1 - scene.rule)
    state = model.initial_state(episodes, fast_w_base=fast_w_base)
    obs = env.observe(scene, world)
    reached = torch.zeros_like(world.battery, dtype=torch.bool)
    charged = torch.zeros_like(reached)
    wake = torch.zeros(model.M, device=env.device, dtype=torch.int64)
    ref_obs, ref_actions = [], []
    for t in range(96):
        out = model.step(obs, state)
        if t < record_steps:
            ref_obs.append(flatten_observation(obs))
            ref_actions.append(out.action)
        state = out.state
        wake += out.hard_det.sum(0)
        world, obs, tr = env.step(scene, world, out.action, out.awake.float().mean(-1))
        reached |= tr.goal_distance < 0.55
        charged |= tr.charged
    profile = wake / (96 * episodes), state.fast_w, float(reached.float().mean()), float(charged.float().mean())
    if record_steps:
        return (*profile, torch.stack(ref_obs), torch.stack(ref_actions))
    return profile


def _module_axes(name, param, modules):
    if name == "A_logits":
        return (0, 1)
    if name == "E_logits":
        return (1,)
    if name.startswith("router.2.") or ("." not in name and param.ndim and param.shape[0] == modules
                                       and not name.startswith(("ema_", "err_"))
                                       and name not in ("log_std", "route_threshold")):
        return (0,)
    return ()


def _module_mask(values, ndim, axis):
    shape = [1] * ndim
    shape[axis] = values.numel()
    return values.reshape(shape)


def _adapt_importance(name, param, importance, width):
    if name == "action_head.weight":
        return importance.repeat_interleave(width).unsqueeze(0)
    if name.startswith("router."):
        return None
    axes = _module_axes(name, param, importance.numel())
    if not axes:
        return None
    weight = _module_mask(importance, param.ndim, axes[0])
    for axis in axes[1:]:
        weight = torch.maximum(weight, _module_mask(importance, param.ndim, axis))
    return weight


def _low_battery_replay_loss(model, ref_obs, ref_actions, iteration):
    start = (iteration * 4) % 16
    batch_idx = slice(start, start + 4)
    state = model.initial_state(4)
    actions = []
    for obs in ref_obs[:, batch_idx]:
        out = model.step(obs, state)
        actions.append(out.action)
        state = out.state
    return F.mse_loss(torch.stack(actions), ref_actions[:, batch_idx])


def protected_adapt(model, name, steps, seed, episodes=8, *, floor=0.25, distill_w=4.0, lr=3e-4):
    """Adapt a copy with gated optimizer updates and recurrent low-battery action replay."""
    if not isinstance(model, FreeTopoCAN):
        return {**adapt(model, name, steps, seed, episodes), "mean_specialist_protection": 0.0}
    if not 0 <= floor <= 1 or distill_w < 0 or lr <= 0:
        raise ValueError("expected floor in [0, 1], nonnegative distill_w and positive lr")
    model = deepcopy(model, {id(model.pre_action): None}).eval()
    env = model_env(model)
    wake_low, _, _, _, *replay = _audit_episode(model, env, 16, seed + 200, low_battery=True, record_steps=48)
    specialists = wake_low >= 0.25
    importance = (wake_low / 0.25).clamp(0.0, 1.0)
    protection = (1.0 - floor) * importance
    mean_protection = float(protection[specialists].mean() if specialists.any() else protection.max())
    before_new, _, _ = eval_task(env, model, episodes, seed + 300, swapped=True, drag=.55)
    before_old, before_charge, before_avoid = eval_task(env, model, episodes, seed + 400)

    adapt_params = {}
    delta_masks = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        weight = _adapt_importance(name, p, importance, model.d)
        if weight is None:
            p.requires_grad_(False)
            continue
        adapt_params[name] = p
        delta_masks[name] = 1.0 - (1.0 - floor) * weight.to(p)

    optimizer = torch.optim.AdamW(
        adapt_params.values(), lr=lr, weight_decay=0.0, fused=env.device.type == "cuda")
    gen = torch.Generator(device=env.device).manual_seed(seed + 500)
    devices = [env.device] if env.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed + 501)
        if devices:
            with torch.cuda.device(env.device):
                torch.cuda.manual_seed(seed + 501)
        model.train()
        for i in range(steps):
            swapped = i % 2 == 0
            scene, world = env.reset(8, generator=gen, evaluation=False,
                                     low_battery=not swapped, left_drag=.55)
            if swapped:
                scene = scene._replace(rule=1 - scene.rule)
            state, obs = model.initial_state(8), env.observe(scene, world)
            transitions = []
            for _ in range(48):
                out = model.step(obs, state)
                state = out.state
                world, obs, tr = env.step(scene, world, out.action, out.awake.float().mean(-1))
                transitions.append(tr)

            trace = stack_transitions(transitions)
            terms = drive_losses(trace, trace.goal_distance.new_zeros(()))
            loss = trace.goal_distance.mean() + 5 * terms["collision_loss"] + 0.5 * terms["battery_loss"]
            if replay and distill_w:
                # Match the teacher's deterministic routing while retaining student gradients.
                model.eval()
                loss = loss + distill_w * _low_battery_replay_loss(model, *replay, i)
                model.train()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapt_params.values(), 1.0)
            with torch.no_grad():
                before_step = {name: p.clone() for name, p in adapt_params.items()}
                optimizer.step()
                for name, p in adapt_params.items():
                    before = before_step[name]
                    p.sub_(before).mul_(delta_masks[name]).add_(before)

    model.eval()
    after_new, _, _ = eval_task(env, model, episodes, seed + 300, swapped=True, drag=.55)
    after_old, after_charge, after_avoid = eval_task(env, model, episodes, seed + 400)
    return {"steps": steps, "new_rule_recovery_before": before_new,
            "new_rule_recovery_after": after_new, "new_rule_recovery_gain": after_new - before_new,
            "old_rule_goal_retention": after_old, "old_rule_goal_before": before_old,
            "low_battery_charge_retention": after_charge, "low_battery_charge_before": before_charge,
            "avoidance_retention": after_avoid, "avoidance_before": before_avoid,
            "old_skill_retention": (after_avoid + after_charge) / 2,
            "mean_specialist_protection": mean_protection}


@torch.no_grad()
def online_fwp_probe(model, episodes=16, rounds=5, seed=0):
    """Repeat paired scenarios while carrying only the consolidated fast-weight state."""
    if not isinstance(model, FreeTopoCAN) or not model.use_block_fwp:
        raise ValueError("online_fwp_probe requires FreeTopoCAN with block fast weights")
    if min(episodes, rounds) < 1:
        raise ValueError("episodes and rounds must be positive")
    env = model_env(model)
    was_training, pre_action = model.training, model.pre_action
    model.eval()
    base, history = None, []
    try:
        for i in range(1, rounds + 1):
            _, last_fast_w, goal, charge = _audit_episode(
                model, env, episodes, seed, low_battery=True, swapped=True, drag=.55,
                fast_w_base=base)
            base = model.consolidate_fast_weights(base, last_fast_w)
            history.append({"round": i, "goal": goal, "charge": charge})
    finally:
        model.train(was_training)
        model.pre_action = pre_action
    first, final = history[0], history[-1]
    return {"round_1_goal": first["goal"], f"round_{rounds}_goal": final["goal"],
            "goal_gain": final["goal"] - first["goal"], "round_1_charge": first["charge"],
            f"round_{rounds}_charge": final["charge"], "history": history}


def timing_rows(benches, scaling, native):
    native_paths = {"freetopo": "step_sparse_cpu", "dense_gru": "DenseGRU.step"}
    for width, models in (("d48", benches), ("d192", scaling)):
        native_group = native.get("groups", {}).get(width, {})
        for name, model in models.items():
            if name not in MODEL_TYPES:
                continue
            for path, timing in model["timings"].items():
                peer = native_group.get(name) if path == native_paths.get(name) else None
                yield f"{width} · {name} · {path}", timing, peer


def save_cpu_figure(output, benches, scaling, native):
    rows = list(timing_rows(benches, scaling, native))
    fig, ax = plt.subplots(figsize=(11, max(5, len(rows) * 0.52)), constrained_layout=True)
    positions = np.arange(len(rows))
    for i, (field, color, label) in enumerate((
            (1, "#2878b5", "PyTorch Eager"), (2, "#da7828", "C++ -O3"))):
        indices = [j for j, row in enumerate(rows) if row[field] is not None]
        if indices:
            median = [rows[j][field]["median_ms_per_step"] for j in indices]
            p95 = [rows[j][field]["p95_ms_per_step"] for j in indices]
            y = positions[indices] + (-0.17 if i == 0 else 0.17)
            ax.barh(y, median, 0.30, color=color, label=label)
            ax.scatter(p95, y, color="#182334", marker="|", zorder=3)
    ax.set_yticks(positions, [row[0] for row in rows])
    ax.invert_yaxis()
    ax.set_xlabel("单步耗时 (ms)")
    ax.set_title("单线程 CPU 耗时 · 柱为中位数，竖线为 P95")
    ax.legend()
    path = output / "cpu_benchmark.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path.name


def save_figures(output, atlases, lesions, benches, scaling, native, adaptations):
    set_font(); paths=[]
    # Representative atlas for every model.
    for name,data in atlases.items():
        if data["E"] is not None:
            fig,ax=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
            columns = range(len(data["R"]))
            im=ax[0,0].imshow(data["E"],aspect="auto",vmin=0,vmax=1,cmap="viridis"); ax[0,0].set_title("模态亲和度 E"); fig.colorbar(im,ax=ax[0,0])
            signed = data["signed_graph"]
            im = ax[0,1].imshow(data["A"], vmin=-1 if signed else 0, vmax=1,
                                cmap="coolwarm" if signed else "magma")
            ax[0,1].set_title("白质连接权重 A")
            fig.colorbar(im, ax=ax[0,1])
            ax[1,0].bar(columns,data["R"]); ax[1,0].set_title("读出亲和度 R"); ax[1,0].set_xlabel("微柱")
            im=ax[1,1].imshow(data["awake_heatmap"],aspect="auto",vmin=0,vmax=1,cmap="YlOrRd"); ax[1,1].set_title("行为期平均唤醒热力图"); ax[1,1].set_xticks(range(4),CAPS,rotation=20); ax[1,1].set_yticks(columns); fig.colorbar(im,ax=ax[1,1])
            p=output/f"atlas_{name}.png"; fig.savefig(p,dpi=180); plt.close(fig); paths.append(p.name)
    fig,axes=plt.subplots(1,len(lesions),figsize=(5*len(lesions),5),squeeze=False,constrained_layout=True)
    for ax,(name,item) in zip(axes[0],lesions.items()):
        im=ax.imshow(item["drop_matrix"],aspect="auto",cmap="Blues"); ax.set_title(f"{name} 损毁掉分"); ax.set_xticks(range(4),CAPS,rotation=25); ax.set_yticks(range(len(item["drop_matrix"]))); ax.set_xlabel("能力探针"); ax.set_ylabel("静默微柱/神经元块"); fig.colorbar(im,ax=ax)
    p=output/"lesion_drop_matrix.png"; fig.savefig(p,dpi=180); plt.close(fig); paths.append(p.name)
    paths.append(save_cpu_figure(output, benches, scaling, native))
    if adaptations:
        fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
        labels=list(adaptations); x=np.arange(len(labels)); before=[adaptations[n]["new_rule_recovery_before"] for n in labels]; after=[adaptations[n]["new_rule_recovery_after"] for n in labels]
        ax.bar(x-.18,before,.36,label="微调前新规则恢复率"); ax.bar(x+.18,after,.36,label="微调后新规则恢复率"); ax.set_xticks(x,labels); ax.set_ylim(0,1); ax.legend(); ax.set_title("规则反转与不对称阻力适应")
        p=output/"adaptation.png"; fig.savefig(p,dpi=180); plt.close(fig); paths.append(p.name)
    return paths


def report_html(summary):
    files=summary["figures"]
    imgs="".join(f'<section><img src="{html.escape(f)}" alt="{html.escape(f)}"><p>{html.escape(f)}</p></section>' for f in files)
    rows="".join(f'<tr><td>{html.escape(name)}</td><td>{item["specialization_index"]:.4f}</td><td>{item["row_gini"]:.4f}</td></tr>' for name,item in summary.get("lesion_audit", {}).items())
    bench = ""
    for label, eager, native in timing_rows(summary["benchmarks"], summary["synthetic_scaling"],
                                           summary["native_cpp"]):
        eager_cells = f'<td>{eager["median_ms_per_step"]:.6f}</td><td>{eager["p95_ms_per_step"]:.6f}</td>'
        native_cells = "<td>—</td><td>—</td><td>—</td>"
        if native is not None:
            diff = native["max_abs_diff"]
            error = f"{diff:.3g}" if diff is not None else "非有限值"
            verdict = "通过" if native["passed"] else "未通过"
            native_cells = (f'<td>{native["median_ms_per_step"]:.6f}</td>'
                            f'<td>{native["p95_ms_per_step"]:.6f}</td><td>{error}（{verdict}）</td>')
        bench += f"<tr><td>{html.escape(label)}</td>{eager_cells}{native_cells}</tr>"
    native_note = "" if summary["native_cpp"]["available"] else "<p>未找到 g++，本次跳过原生测速。</p>"
    adapt="".join(f'<tr><td>{html.escape(n)}</td><td>{v["new_rule_recovery_before"]:.3f}</td><td>{v["new_rule_recovery_after"]:.3f}</td><td>{v["old_skill_retention"]:.3f}</td></tr>' for n,v in summary.get("adaptation", {}).items())
    sparse_errors = {n: v["max_abs_diff"] for n, v in summary["benchmarks"].items() if "max_abs_diff" in v}
    lesion_section = (f'<h2>双分离损毁统计</h2><table><tr><th>模型</th><th>专精指数</th>'
                      f'<th>行基尼系数</th></tr>{rows}</table>') if rows else ""
    cfr_rows = "".join(
        f'<tr><td>{html.escape(name)}</td><td>{html.escape(cap)}</td>'
        f'<td>{html.escape(str(item["fixed_route_indices"]))}</td>'
        f'<td>{probe["baseline"]:.1%}</td><td>{probe["fixed_route"]:.1%}</td>'
        f'<td>{100 * probe["drop"]:+.1f}</td></tr>'
        for name, item in summary.get("cfr_audit", {}).items()
        for cap, probe in item["probes"].items()
    )
    cfr_section = ('<h2>反事实路由干预（CFR-Audit）</h2>'
                   '<p>固定路由使用正常电量回合中平均唤醒率最高的 K 个微柱。</p>'
                   '<table><tr><th>模型</th><th>能力探针</th><th>固定微柱索引</th>'
                   '<th>基线成功率</th><th>固定路由成功率</th><th>下降（百分点）</th>'
                   f'</tr>{cfr_rows}</table>') if cfr_rows else ""
    adapt_section = (f'<h2>持续适应与技能保留</h2><table><tr><th>模型/种子</th><th>微调前新规则</th>'
                     f'<th>微调后新规则</th><th>旧技能保留</th></tr>{adapt}</table>') if adapt else ""
    protected_rows = "".join(
        f'<tr><td>{html.escape(name)}</td><td>{v["new_rule_recovery_before"]:.1%}</td>'
        f'<td>{v["new_rule_recovery_after"]:.1%}</td><td>{v["low_battery_charge_retention"]:.1%}</td>'
        f'<td>{v["avoidance_retention"]:.1%}</td><td>{v["old_skill_retention"]:.1%}</td>'
        f'<td>{v["mean_specialist_protection"]:.1%}</td></tr>'
        for name, v in summary.get("protected_adaptation", {}).items()
    )
    protected_section = (
        '<h2>休眠保护可塑性</h2><table><tr><th>模型/种子</th><th>微调前新规则</th>'
        '<th>微调后新规则</th><th>低电回充</th><th>避障</th><th>旧技能保留</th>'
        f'<th>平均专精保护</th></tr>{protected_rows}</table>'
    ) if protected_rows else ""
    online_rows = "".join(
        f'<tr><td>{html.escape(name)}</td><td>{row["round"]}</td>'
        f'<td>{row["goal"]:.1%}</td><td>{row["charge"]:.1%}</td></tr>'
        for name, v in summary.get("online_fwp", {}).items() for row in v["history"]
    )
    online_section = (
        '<h2>跨回合快权重延续</h2><table><tr><th>模型/种子</th><th>轮次</th>'
        f'<th>目标抵达率</th><th>回充率</th></tr>{online_rows}</table>'
    ) if online_rows else ""
    source = summary.get("benchmark_checkpoints", {}).get("d48_dense_gru")
    match_note = "<p>d48 DenseGRU 使用合成的参数匹配权重。</p>" if source == "synthetic_parameter_match" else ""
    return f'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>脑区网络审计报告</title>
<style>
body{{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;max-width:1200px;margin:30px auto;padding:0 22px;color:#172033;background:#f5f7fb}}
h1,h2{{color:#17365d}} section{{margin:18px 0;background:white;padding:10px}}
img{{max-width:100%}} table{{border-collapse:collapse;width:100%;background:white}}
td,th{{padding:9px;border:1px solid #ccd;text-align:left;vertical-align:top}}
.timings{{overflow-x:auto}}
</style>
<h1>FreeTopo-RNN 脑区功能与适应审计</h1>
<p>评估目录 {html.escape(summary["run_dir"])}。在 {html.escape(summary["device"])} 上重跑 {summary["checkpoint_count"]} 个检查点。</p>
{lesion_section}
{cfr_section}
<h2>耗时与等价验收</h2>
<p>CPU 架构 {html.escape(summary["benchmark_host"]["architecture"])}。每轮以零状态运行 256 步，热身 10 轮。d192 使用合成权重。</p>
{match_note}{native_note}
<p>PyTorch 稀疏与完整推理的最大绝对误差 <code>{html.escape(json.dumps(sparse_errors))}</code>。</p>
<div class="timings"><table><tr><th>宽度与模型</th><th>PyTorch Eager 中位数 (ms)</th>
<th>PyTorch Eager P95 (ms)</th><th>原生 C++ -O3 中位数 (ms)</th><th>原生 C++ -O3 P95 (ms)</th>
<th>C++ 最大绝对误差</th></tr>{bench}</table></div>
{adapt_section}
{protected_section}
{online_section}
<h2>图表</h2>{imgs}
<p>完整数据见 <code>summary.json</code>。</p></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=Path(__file__).parent/"runs"/"smoke_stage1")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--eval-episodes",type=int,default=64)
    parser.add_argument("--bench-repeats",type=int,default=50)
    parser.add_argument("--preflight", action="store_true",
                        help="audit seed 0 convergence and return exit 1 on a failed gate")
    parser.add_argument("--adapt-steps",type=int,default=60)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args=parser.parse_args()
    device = resolve_device(parser, args.device)
    if min(args.eval_episodes,args.bench_repeats,args.adapt_steps)<1: parser.error("all count arguments must be positive")
    base=Path(__file__).resolve().parent; run=args.run_dir.resolve(); output=(args.output or run).resolve()
    if not run.is_relative_to(base) or not output.is_relative_to(base): parser.error("--run-dir and --output must remain inside the brain-network research directory")
    output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1)
    records=discover(run)
    if args.preflight:
        required = {("dense_gru", 0), ("freetopo", 0)}
        records = [record for record in records
                   if record[:2] in required and record[2].parent.parent == run]
        available = {(name, seed) for name, seed, _, _ in records}
        if missing := required - available:
            parser.error(f"--preflight requires both seed 0 checkpoints, missing {sorted(missing)}")
        if any(meta["eval_episodes"] < 128 for _, _, _, meta in records):
            parser.error("--preflight requires at least 128 evaluation episodes per checkpoint")
    loaded=[]
    for name,seed,ckpt,meta in records:
        loaded.append((name,seed,load_model(name,ckpt,device),meta))
    # Lesion and benchmark comparisons use a representative checkpoint per model; atlas/adaptation retain all seeds.
    representative={}
    for name,seed,model,_ in loaded:
        representative.setdefault(name,model)
    print(f"Loaded {len(loaded)} checkpoints; models={','.join(representative)}",flush=True)
    seed0=min(seed for _,seed,_,_ in loaded)+7_000_000
    gimbal = {name: gimbal_comparison(model, args.eval_episodes, seed0 + 100)
              for name, model in representative.items()}
    cfr = {name: counterfactual_routing_audit(model, args.eval_episodes, seed0 + 500)
           for name, model in representative.items() if isinstance(model, FreeTopoCAN)}
    benchmark_seed = seed0 + 2000
    trained = dict(representative)
    if "freetopo" in trained and "dense_gru" not in trained:
        free = trained["freetopo"]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(benchmark_seed)
            trained["dense_gru"] = DenseGRU(target_params=parameter_count(free), M=free.M,
                                           mod_dim=free.mod_dim)
    synthetic = scaling_models(benchmark_seed)
    benches = benchmark(trained, args.bench_repeats, benchmark_seed)
    scaling = benchmark(synthetic, args.bench_repeats, benchmark_seed)
    free, dense = synthetic["freetopo"], synthetic["dense_gru"]
    free_count = parameter_count(free)
    scaling.update(M=free.M, d=free.d, K=free.K, dense_hidden_size=dense.hidden_size,
                   parameter_match_error=abs(parameter_count(dense) - free_count) / free_count)
    native_cpp = native_benchmark(output, {
        "d48": {name: trained[name] for name in ("freetopo", "dense_gru") if name in trained},
        "d192": synthetic,
    }, args.bench_repeats, benchmark_seed)
    benchmark_host = {"architecture": platform.machine(), "processor": platform.processor(),
                      "torch_version": str(torch.__version__), "input_seed": benchmark_seed}
    if args.preflight:
        gates = {}
        for (name, seed, model, meta), (_, _, checkpoint, _) in zip(loaded, records):
            torch.set_num_threads(meta["threads"])
            try:
                with torch.no_grad():
                    _, stats = rollout(model_env(model), model, meta["eval_episodes"],
                                       torch.Generator(device=device).manual_seed(meta["evaluation_seed"]),
                                       evaluation=True, loss_weights=meta["loss_weights"])
            finally:
                torch.set_num_threads(1)
            ev = {key: float(value) for key, value in stats.items()}
            checkpoint_device = torch.device(meta.get("device", "cpu")).type
            same_backend = checkpoint_device == device.type
            if same_backend:
                for key, value in meta["evaluation"].items():
                    if not math.isclose(ev[key], value, rel_tol=1e-5, abs_tol=1e-6):
                        raise AssertionError(f"{name} seed {seed} evaluation changed for {key}")
            checks = {"reached_goal": ev["reached_goal"] > 0.60,
                      "avoided_collision": ev["avoided_collision"] > 0.80,
                      "low_bat_charge_rate": ev["low_bat_charge_rate"] > 0.35}
            if name == "freetopo":
                checks["routing_usage"] = ev["min_usage"] >= 0.05 and ev["max_usage"] <= 0.80
            history = json.loads(checkpoint.with_name("history.json").read_text(encoding="utf-8"))
            gates[f"{name}_seed{seed}"] = {
                "passed": all(checks.values()), "checks": checks, "evaluation": ev,
                "checkpoint_eval_backend_matches": same_backend,
                "training": {**{key: meta[key] for key in (
                    "batch_size", "steps", "threads", "training_seconds", "lr", "min_lr",
                    "loss_weights", "train_horizon", "eval_horizon", "parameter_count",
                    "eval_episodes", "evaluation_seed", "scene_seed", "noise_seed")},
                    "train_heading_curriculum": meta.get("train_heading_curriculum", False),
                    "curriculum_frac": meta.get("curriculum_frac")},
                "first_training_step": history[0], "final_training_step": history[-1],
            }
        convergence_passed = all(item["passed"] for item in gates.values())
        equivalence_passed = benches["freetopo"]["passed"] and scaling["freetopo"]["passed"]
        summary = {"run_dir": str(run), "checkpoint_count": len(records), "gates": gates,
                   "passed": convergence_passed and equivalence_passed and native_cpp.get("passed", True),
                   "convergence_passed": convergence_passed,
                   "benchmark_host": benchmark_host, "device": str(device),
                   "sparse_equivalence_passed": equivalence_passed,
                   "eval_routing": "deterministic routing without route noise",
                   "gimbal_scan": gimbal, "cfr_audit": cfr, "benchmarks": benches, "synthetic_scaling": scaling,
                   "native_cpp": native_cpp,
                   "gradient_probe": {name: gradient_probe(model, seed0 + 3000)
                                      for name, model in representative.items()}}
        set_font()
        summary["figures"] = [save_cpu_figure(output, benches, scaling, native_cpp)]
        json_write(output / "summary.json", summary)
        (output / "report-cn.html").write_text(report_html(summary), encoding="utf-8")
        print(json.dumps({"summary": str(output / "summary.json"), "passed": summary["passed"],
                          "checks": {name: result["checks"] for name, result in gates.items()},
                          "sparse_equivalence_passed": equivalence_passed,
                          "gimbal_scan": gimbal, "native_cpp": native_cpp}, ensure_ascii=False, indent=2), flush=True)
        return int(not summary["passed"])
    atlases={}
    for name,model in representative.items(): atlases[name]=atlas(model,args.eval_episodes,seed0)
    lesions=lesion_audit(representative,args.eval_episodes,seed0+1000)
    adaptations, protected, online = {}, {}, {}
    for name, seed, model, _ in loaded:
        key = f"{name}_seed{seed}"
        adapt_seed = seed0 + 3000 + seed
        adaptations[key] = adapt(model, name, args.adapt_steps, adapt_seed)
        if isinstance(model, FreeTopoCAN):
            protected[key] = protected_adapt(model, name, args.adapt_steps, adapt_seed)
            if model.use_block_fwp:
                online[key] = online_fwp_probe(model, seed=seed0 + 4000 + seed)
        else:
            protected[key] = {**adaptations[key], "mean_specialist_protection": 0.0}
    summary={"run_dir":str(run),"output_dir":str(output),"checkpoint_count":len(loaded),"evaluation_seed_base":seed0,
             "eval_episodes":args.eval_episodes,"bench_repeats":args.bench_repeats,"adapt_steps":args.adapt_steps,
             "checkpoints":[{"model":n,"seed":s,"path":str(record[2]),"parameter_count":parameter_count(m)}
                           for (n,s,m,_),record in zip(loaded,records)],
             "gimbal_scan":gimbal,"cfr_audit":cfr,"native_cpp":native_cpp,"functional_atlas":atlases,"lesion_audit":lesions,"benchmarks":benches,
             "synthetic_scaling":scaling,"adaptation":adaptations,
             "protected_adaptation":protected,"online_fwp":online,
             "device":str(device),"benchmark_host":benchmark_host,
             "benchmark_checkpoints":{"d48_dense_gru":"checkpoint" if "dense_gru" in representative
                                      else "synthetic_parameter_match" if "dense_gru" in trained else None}}
    summary["figures"]=save_figures(output,atlases,lesions,benches,scaling,native_cpp,adaptations)
    json_write(output/"summary.json",summary)
    (output/"report-cn.html").write_text(report_html(summary),encoding="utf-8")
    print(json.dumps({"summary":str(output/"summary.json"),"report":str(output/"report-cn.html"),"figures":summary["figures"],"max_abs_diff":{n:v.get("max_abs_diff") for n,v in benches.items()}},ensure_ascii=False,indent=2),flush=True)
    return int(not native_cpp.get("passed", True))

if __name__ == "__main__":
    raise SystemExit(main())


