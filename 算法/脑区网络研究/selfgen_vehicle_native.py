"""Export and verify single-thread native SelfGen vehicle inference on a frozen trace."""

import argparse
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import tempfile

import numpy as np
import torch

import selfgen_vehicle_env as env
from selfgen_vehicle_model import CausalTransformer, DenseGRU, FreeTopo, StableMamba


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "selfgen_vehicle_v1"
DEPTHS = (160, 256, 384)
KINDS = {"freetopo": FreeTopo, "mamba": StableMamba, "gru": DenseGRU, "transformer": CausalTransformer}
STUDY_CHECKPOINTS = {"freetopo": "selfgen_freetopo", "mamba": "mamba_stable", "transformer": "causal_transformer"}
POLICY_OUTPUTS = ("embedding", "action", "risk", "pred_obs")
FLAGS = ("-std=c++20", "-O3", "-march=native", "-Wall", "-Wextra", "-Wpedantic")
EPS = 1e-4


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hardware_sensors(cpu):
    cpu_root = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq")
    frequency = cpu_root / "scaling_cur_freq"
    temperatures = sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp"))
    temperatures += sorted(Path("/sys/class/hwmon").glob("hwmon*/temp*_input"))
    return {
        "cpu_frequency_khz": int(frequency.read_text()) if frequency.exists() else None,
        "temperature_millicelsius": {str(path): int(path.read_text()) for path in temperatures},
        "linux_loadavg": os.getloadavg(),
    }


def write_tensors(path, tensors):
    with path.open("wb") as output:
        output.write(struct.pack("<II", 0x53475631, len(tensors)))
        for name, value in tensors.items():
            data = torch.as_tensor(value).detach().cpu().numpy().astype("<f4", copy=False)
            key = name.encode("ascii")
            output.write(struct.pack("<I", len(key)))
            output.write(key)
            output.write(struct.pack(f"<{1 + data.ndim}I", data.ndim, *data.shape))
            output.write(data.tobytes(order="C"))


@torch.inference_mode()
def teacher_trace(seed, steps, split):
    scenario = env.sample_scenario(1, steps, split=split, seed=seed)
    state = env.reset(scenario)
    observations = []
    for t in range(steps):
        observations.append(env.observe(state, scenario, t)[0].clone())
        action = env.teacher_action(state, scenario, t)
        state = env.step(state, action, scenario, t)
    events = {key: getattr(scenario, key).item() for key in
              ("layout", "low_battery", "has_fault", "fault_step", "blackout_start", "blackout_end")}
    return torch.stack(observations), events


def build(kind, checkpoint, init_seed, dims, freetopo_modules=None, freetopo_width=None):
    torch.manual_seed(init_seed)
    model_class = KINDS[kind]
    options = {"group_sizes": env.OBS_GROUPS} if kind == "freetopo" else {}
    if kind == "freetopo":
        if freetopo_modules is not None:
            options["modules"] = freetopo_modules
        if freetopo_width is not None:
            options["width"] = freetopo_width
    saved = None
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        params = saved.get("model", saved)
        options.update(
            embedding_dim=params["embedding.weight"].shape[0],
            action_dim=params["action.weight"].shape[0],
            risk_dim=params["risk.weight"].shape[0],
        )
        if kind == "freetopo":
            modules, width, _ = params["w_in"].shape
            options.update(modules=modules, width=width, rank=params["q.weight"].shape[0],
                           hidden_budget=int(params["hidden_mask"].sum()),
                           adjacency_budget=int(params["adjacency_mask"].sum()))
    model = model_class(dims, **options).eval()
    if saved is None:
        provenance = {"initialized_seed": init_seed}
    else:
        model.load_state_dict(params)
        config = {key: val for key, val in (saved.get("config") or {}).items()
                  if key not in ("initial_structure", "final_structure")}
        provenance = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                      "update": saved.get("update"), "config": config}
    return model, provenance


@torch.inference_mode()
def export_weights(filename, model):
    weights = dict(model.state_dict())
    if isinstance(model, FreeTopo):
        _, adjacency = model._slow_weights(None)
        weights.update(_recurrent_mask=model.hidden_mask, _adjacency=adjacency, _groups=model.obs_group,
                       _budget=model.k, _block=model.block_size)
    if isinstance(model, CausalTransformer):
        weights.update(_heads=model.heads, _context=model.context)
    write_tensors(filename, weights)


def numpy_flat(x):
    return x.detach().cpu().float().reshape(-1).numpy()


def tensor_tree_bytes(state):
    if isinstance(state, torch.Tensor):
        return state.numel() * state.element_size()
    return sum(tensor_tree_bytes(child) for child in state)


@torch.inference_mode()
def reference_trace(model, observations, checkpoints):
    state = model.initial_state(1)
    rows, final_cache = [], {}
    for t, observation in enumerate(observations, start=1):
        outputs, state = model.step(observation[None], state)
        row = {key: numpy_flat(outputs[key]) for key in POLICY_OUTPUTS}
        if isinstance(model, FreeTopo):
            row.update(h=numpy_flat(state[0]), fwp=numpy_flat(state[1]), route=numpy_flat(outputs["route"]))
        elif isinstance(model, DenseGRU):
            row["h"] = numpy_flat(state[0])
        elif isinstance(model, StableMamba):
            for i, (history, ssm) in enumerate(state[1:]):
                row.update({f"ssm_{i}": numpy_flat(ssm), f"conv_{i}": numpy_flat(history)})
        else:
            row["position"] = numpy_flat(state[0])
            for i, (key, value) in enumerate(state[1:]):
                row.update({f"key_{i}": numpy_flat(key[:, :, -1]), f"value_{i}": numpy_flat(value[:, :, -1])})
            if t in checkpoints:
                final_cache[t] = {
                    f"final_{name}_{i}": numpy_flat(cache[:, :, -min(t, model.context):])
                    for i, caches in enumerate(state[1:])
                    for name, cache in zip(("key", "value"), caches, strict=True)
                }
        rows.append(row)
    return rows, final_cache


def parity_check(path, rows, final):
    values = np.fromfile(path, dtype="<f4")
    counts = {name: row.shape[0] for name, row in rows[0].items()}
    length = len(rows)
    width = sum(counts.values())
    if values.size != width * length + sum(array.size for array in final.values()):
        raise ValueError(f"{path} has an unexpected parity output size")
    actual = values[:width * length].reshape(length, width)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains nonfinite C++ outputs")
    results = {}
    offset = 0
    for name, count in counts.items():
        expected = np.stack([row[name] for row in rows])
        maximum = float(np.max(np.abs(expected - actual[:, offset:offset + count])))
        results[name] = maximum
        offset += count
    offset = width * length
    for name, expected in final.items():
        results[name] = float(np.max(np.abs(expected - values[offset:offset + expected.size])))
        offset += expected.size
    if any(not np.isfinite(error) or error >= EPS for error in results.values()):
        raise ValueError(f"FP32 absolute error gate {EPS} failed: {results}")
    return results


def head_macs(model):
    return sum(layer.weight.numel() for layer in (model.embedding, model.action, model.risk, model.predict))


def freetopo_macs(model, graph):
    """Return fixed costs, receiver costs and bit-packed neighbor supports."""
    modules, width, dims = model.w_in.shape
    k, groups, rank, block = model.k, model.groups, model.rank, model.block_size
    key = rank * width
    edge = rank + width
    fixed = (head_macs(model) + modules * (width + dims)
             + k * (groups * width + width * dims + 2 * width * block + 7 * width + key))
    internal = model.hidden_mask.sum((1, 2)).tolist()
    row_costs = [count + edge * int(row.sum()) for count, row in zip(internal, graph, strict=True)]
    supports = [sum(1 << j for j, active in enumerate(row) if active) for row in graph]
    return fixed, key, row_costs, supports


def maximum_sparse_macs(model):
    fixed, key, costs, supports = freetopo_macs(model, model.adjacency_mask.numpy())
    m, k = len(costs), model.k
    degree_bound = sum(sorted((mask.bit_count() for mask in supports), reverse=True)[:k])
    bound = fixed + sum(sorted(costs, reverse=True)[:k]) + key * min(m, degree_bound)
    result = {"structural_mac_upper_bound": bound, "structural_mac_enumerated_sets": 0}
    sets = math.comb(m, k)
    if sets <= 1_000_000:
        highest = 0
        for selected in combinations(range(m), k):
            union = cost = 0
            for i in selected:
                union |= supports[i]
                cost += costs[i]
            highest = max(highest, cost + key * union.bit_count())
        result.update(structural_mac_exact_mask_max=fixed + highest, structural_mac_enumerated_sets=sets)
    return result


def macs(model, reference):
    """Count linear, dot and vector multiply-accumulate terms in the model step."""
    block_macs = head_macs(model)
    if isinstance(model, FreeTopo):
        _, adjacency = model._slow_weights(None)
        fixed, key, costs, supports = freetopo_macs(model, adjacency.detach().numpy() != 0)
        for row in reference:
            union = cost = 0
            for i in np.flatnonzero(row["route"]):
                union |= supports[i]
                cost += costs[i]
            yield fixed + cost + key * union.bit_count()
    elif isinstance(model, DenseGRU):
        count = block_macs + model.gru.weight_ih.numel() + model.gru.weight_hh.numel() + 2 * model.width
        yield from (count for _ in reference)
    elif isinstance(model, StableMamba):
        count = block_macs + model.input_proj.weight.numel()
        for block in model.blocks:
            count += sum(layer.weight.numel() for layer in (block.in_proj, block.x_proj, block.dt_proj, block.out_proj))
            count += block.inner * (block.kernel + 2 * block.state_size)
        yield from (count for _ in reference)
    else:
        count = block_macs + model.input_proj.weight.numel()
        for block in model.blocks:
            count += sum(layer.weight.numel() for layer in (block.qkv, block.proj, block.ff_in, block.ff_out))
        for t in range(1, len(reference) + 1):
            yield count + 2 * len(model.blocks) * model.width * min(t, model.context)


def run_experiment(args, directory):
    root = ROOT
    binary, trace = (directory / name for name in ("bench", "observations.bin"))
    source = root / "selfgen_vehicle_bench.cpp"
    subprocess.run([args.cxx, *FLAGS, str(source), "-o", str(binary)], check=True)
    observations, events = teacher_trace(args.trace_seed, max(args.steps), args.split)
    write_tensors(trace, {"observations": observations})
    compiler = subprocess.check_output([args.cxx, "--version"], text=True).splitlines()[0]
    report = {
        "machine": platform.machine(), "platform": platform.platform(), "affinity_cpu": args.cpu,
        "cpu": subprocess.check_output(["lscpu"], text=True),
        "compiler": compiler, "compiler_flags": FLAGS, "torch_reference": str(torch.__version__),
        "sensors_before": hardware_sensors(args.cpu),
        "fp32_abs_tolerance_exclusive": EPS, "native_source_sha256": sha256(source),
        "model_source_sha256": sha256(root / "selfgen_vehicle_model.py"),
        "environment_source_sha256": sha256(root / "selfgen_vehicle_env.py"),
        "trace": {"kind": "teacher-driven frozen observations", "seed": args.trace_seed,
                  "split": args.split, "sha256": sha256(trace), "shape": list(observations.shape), "events": events},
        "latency_scope": "B=1 model step, all four policy outputs, clock sampling included, state reset outside timing",
        "mac_scope": "Linear projections, sparse route/readout/message, FWP and recurrent update MAC terms. "
                     "Standalone elementwise products, normalization, activations and transcendental functions excluded.",
        "models": {},
    }
    for kind in args.models:
        model, provenance = build(kind, getattr(args, f"{kind}_checkpoint"), args.init_seed, observations.shape[1],
                                  args.freetopo_modules, args.freetopo_width)
        if "checkpoint" in provenance and args.require_update is not None and provenance["update"] != args.require_update:
            raise ValueError(f"{kind} checkpoint must have {args.require_update} updates: {provenance}")
        weights = directory / f"{kind}_weights.bin"
        result_file = directory / f"{kind}_parity.f32"
        export_weights(weights, model)
        reference, caches = reference_trace(model, observations, set(args.steps))
        all_macs = tuple(macs(model, reference))
        entry = {"weights": provenance, "tensor_export_sha256": sha256(weights),
                 "parameters": sum(p.numel() for p in model.parameters()),
                 "model_state_bytes_b1": tensor_tree_bytes(model.initial_state(1)),
                 "results": []}
        if isinstance(model, FreeTopo):
            masked = int((~model.hidden_mask).sum() + (~model.adjacency_mask).sum())
            entry.update(modules=model.w_in.shape[0], module_width=model.width, active_modules=model.k,
                         direct_parameters_on_current_mask=entry["parameters"] - masked)
            entry.update(maximum_sparse_macs(model))
        if isinstance(model, CausalTransformer):
            entry["sliding_cache_tokens"] = model.context
        for length in args.steps:
            command = ["taskset", "-c", str(args.cpu), str(binary), kind, str(weights), str(length),
                       str(args.warmups), str(args.repeats), str(result_file), str(trace)]
            measurements = json.loads(subprocess.check_output(command, text=True))
            errors = parity_check(result_file, reference[:length], caches.get(length, {}))
            throughput = all_macs[:length]
            measurements.update(
                mac_mean_per_step=sum(throughput) / length, mac_min_per_step=min(throughput),
                mac_max_per_step=max(throughput), mac_final_step=throughput[-1],
                measured_step_samples=length * args.repeats,
                parity_max_abs=max(errors.values()), parity_max_abs_per_tensor=errors,
            )
            print(kind, length, f"{measurements['p50_step_us']:.3f} us p50, {max(errors.values()):.2e} error", flush=True)
            entry["results"].append(measurements)
        report["models"][kind] = entry
    report["sensors_after"] = hardware_sensors(args.cpu)
    if args.study_seed is not None:
        configs = [entry["weights"]["config"] for kind, entry in report["models"].items()
                   if kind in STUDY_CHECKPOINTS]
        for field in ("seed", "corpus_sha256", "sample_sha256"):
            if configs and (not all(field in config for config in configs)
                            or len({config[field] for config in configs}) != 1):
                raise ValueError(f"study checkpoints disagree on {field}")
        if configs and configs[0]["seed"] != args.study_seed:
            raise ValueError("study checkpoint seed does not match --study-seed")
        if len({config.get("recovery_sha256") for config in configs}) > 1:
            raise ValueError("study checkpoints disagree on recovery_sha256")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, nargs="+", default=DEPTHS)
    parser.add_argument("--models", choices=KINDS, nargs="+", default=list(KINDS))
    for name in KINDS:
        parser.add_argument(f"--{name}-checkpoint", type=Path)
    parser.add_argument("--study-seed", type=int, help="load the corresponding study's checkpoints")
    parser.add_argument("--study-suffix", default="_formal")
    parser.add_argument("--freetopo-modules", type=int)
    parser.add_argument("--freetopo-width", type=int)
    parser.add_argument("--require-update", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--trace-seed", type=int, default=64028)
    parser.add_argument("--init-seed", type=int, default=9301)
    parser.add_argument("--split", choices=("seen", "unseen"), default="unseen")
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    args = parser.parse_args()
    if args.study_seed is not None:
        for kind, name in STUDY_CHECKPOINTS.items():
            field = f"{kind}_checkpoint"
            if kind in args.models and getattr(args, field) is None:
                filename = f"selfgen_vehicle_{name}_s{args.study_seed}{args.study_suffix}.pt"
                setattr(args, field, RUN / filename)
        args.init_seed += args.study_seed
    if args.output is None:
        suffix = "" if args.study_seed is None else f"_s{args.study_seed}{args.study_suffix}"
        args.output = RUN / f"selfgen_vehicle_native{suffix}.json"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory(prefix="selfgen_vehicle_native_") as temporary:
        report = run_experiment(args, Path(temporary))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_suffix(".tmp")
    temporary_output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary_output.replace(args.output)


if __name__ == "__main__":
    main()
