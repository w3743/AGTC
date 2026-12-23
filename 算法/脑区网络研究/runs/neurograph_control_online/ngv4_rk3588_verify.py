"""Direct NGV4FP32 replay and zero-allocation ARM64 C++20 audit."""
import argparse
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch

from motor_core import ARMS, CACHE, HERE, PROBE, ROOT, RUNS, control, load_core, read, sha, trial
from ngv4_a4_diagnostic import diagnose
from neurograph_v4.neurograph_model import NeuroGraphBackbone

EDGE = RUNS / "neurograph_rk3588_edge"
PILOT = ROOT / ".cache" / "neurograph_v4" / "pilot"
V4_SUMMARY = RUNS / "neurograph_v4" / "benchmark_summary.json"
OUT = HERE / "rk3588_v4_closure.json"
LOCATION = CACHE / "rk3588"
LIMIT = 1e-5
TICKS = 256
RESETS = (0, 1, 19, 57, 105, 146, 147, 228)
FLAGS = ("-std=c++20", "-O3", "-mcpu=cortex-a76", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror")
WRAPS = "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=aligned_alloc,--wrap=posix_memalign"


def command(*args):
    result = subprocess.run([str(arg) for arg in args], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{args[0]} {args[1:3]}: {result.stderr}")
    return result.stdout.strip()


def build(source):
    location = LOCATION / source.stem
    cmd = ["g++", *FLAGS, source, WRAPS, "-o", location]
    command(*cmd)
    return location, dict(compiler=command("g++", "--version").splitlines()[0],
                          command=[str(p) for p in cmd], executable_sha256=sha(location))


def environment(cpu):
    def value(path):
        try:
            return Path(path).read_text().strip()
        except OSError:
            return None

    freq = f"/sys/devices/system/cpu/cpu{cpu}/cpufreq"
    return dict(uname=" ".join(platform.uname()), lscpu=command("lscpu"), cpu=cpu,
                cpu_affinity=sorted(os.sched_getaffinity(0)), torch=str(torch.__version__), numpy=np.__version__,
                scaling_governor=value(freq + "/scaling_governor"),
                scaling_cur_freq_khz=value(freq + "/scaling_cur_freq"),
                temperature={str(z.parent): value(z) for z in Path("/sys/class/thermal").glob("thermal_zone*/temp")})


def archived_checkpoints():
    summary = read(V4_SUMMARY)
    for name in ("Parity", "A4", "MQAR-256", "SpeechCommands-v2", "ETTm1-H96"):
        spec = summary["tasks"][name]
        rate = spec["selection"]["lr"]
        path = PILOT / name / "NeuroGraphV4-SelfOrg" / "full" / f"s0-{rate:g}" / "best.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        prefix, = [key.removesuffix("query.weight") for key in saved if key.endswith("query.weight")]
        params = {key.removeprefix(prefix): value for key, value in saved.items() if key.startswith(prefix)}
        width, inner = (spec["allocation"][key] for key in ("width", "inner"))
        n = params["apical_scale"].numel()
        graph = NeuroGraphBackbone(width, 4, inner, n, n, cross_stream=True).eval()
        graph.load_state_dict(params)
        yield name, graph, None, path


def unpack(blob):
    magic, length = struct.unpack_from("<8sI", blob)
    if magic != b"NGV4FP32":
        raise ValueError("Expected a direct NGV4FP32 export")
    return json.loads(blob[12:12 + length]), blob[(12 + length + 63) & ~63:]


def pack(manifest, payload):
    header = json.dumps(manifest, separators=(",", ":"), allow_nan=False).encode()
    prefix = struct.pack("<8sI", b"NGV4FP32", len(header)) + header
    return prefix + bytes(-len(prefix) % 64) + payload


def export(path, graph, motor):
    graph.export_static_binary(path)
    manifest, payload = unpack(path.read_bytes())
    if motor is not None:
        manifest["motor_encoder_skip"] = motor.arm == ARMS[1]
        payload = bytearray(payload)
        for key, tensor in motor.named_parameters():
            if key.startswith("core."):
                continue
            array = tensor.detach().numpy().astype("<f4")
            payload.extend(bytes(-len(payload) % 64))
            manifest["arrays"]["motor." + key] = dict(dtype="<f4", shape=list(array.shape),
                                                       offset=len(payload), nbytes=array.nbytes)
            payload.extend(array.tobytes())
        path.write_bytes(pack(manifest, payload))
    return manifest


def replay_inputs(width, seed):
    x = torch.randn((TICKS, width), generator=torch.Generator().manual_seed(seed))
    x[18:22] = 0
    x[74:77] *= .05
    x[146] *= 20
    reset = torch.zeros(TICKS, dtype=torch.bool)
    reset[list(RESETS)] = True
    return x, reset


def motor_inputs(seed):
    arena = control.Arena("lunar")
    rng = np.random.default_rng(seed)
    try:
        first = True
        (obs, _, _) = arena.reset(seed)
        rows, cuts = [], []
        for t in range(512):
            rows.append(obs)
            cuts.append(first)
            (obs, _, _), _, terminal, truncated, _ = arena.step(int(rng.integers(4)))
            first = terminal or truncated
            if first:
                obs, _, _ = arena.reset(seed + t + 1)
    finally:
        arena.close()
    return torch.tensor(np.stack(rows)), torch.tensor(cuts)


@torch.inference_mode()
def replay(case, fn, execute, x, resets):
    source = case.with_suffix(".input")
    expected = case.with_suffix(".torch-f32")
    actual = case.with_suffix(".cpp-f32")
    output = []
    with source.open("wb") as stream:
        stream.write(struct.pack("<I", len(x)))
        state = None
        for tick, reset in zip(x, resets, strict=True):
            stream.write(bytes([int(reset)]))
            stream.write(tick.numpy().astype("<f4").tobytes())
            y, state = fn(tick[None], state, reset[None])
            output.append(y[0].numpy())
    reference = np.stack(output).astype("<f4")
    reference.tofile(expected)
    execute(source, actual)
    observed = np.fromfile(actual, dtype="<f4").reshape(reference.shape)
    diff = np.abs(observed - reference)
    where = tuple(int(i) for i in np.unravel_index(diff.argmax(), diff.shape))
    finite = bool(np.isfinite(diff).all())
    peak = float(diff.max()) if finite else None
    return dict(ticks=len(x), reset_ticks=resets.nonzero().flatten().tolist(),
                max_abs_diff=peak, location=where,
                torch_at_max=float(reference[where]) if finite else None,
                cpp_at_max=float(observed[where]) if finite else None,
                rms_diff=float(np.sqrt(np.mean(diff.astype("f8") ** 2))) if finite else None,
                max_abs_diff_by_channel=diff.max(0).tolist() if finite else None,
                passes=finite and peak < LIMIT,
                artifacts={p.suffix[1:]: dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p))
                           for p in (source, expected, actual)})


def zero_allocations(row):
    return row["ticks_per_api"] == 200_000 and row["step_new"] == row["step_c"] == 0


def measure(bin_path, cpu, name, graph, motor, checkpoint):
    folder = LOCATION / name
    folder.mkdir(exist_ok=True)
    path = folder / "model.ngv4"
    manifest = export(path, graph, motor)
    dims = (graph.n_max, graph.width, graph.inner)
    graph.freeze_sparse_inference()

    def run(mode, *args, model=path):
        return command(bin_path, mode, model, *dims, cpu, *args)

    stress = replay(folder / "features", lambda x, s, r: graph.step(x, s, r),
                    lambda i, o: run("replay", i, o), *replay_inputs(graph.width, 543))
    positive = json.loads(run("heap"))
    if positive["positive_new"] != 3 or positive["positive_c"] != 5:
        raise AssertionError("Allocation probes did not work")

    def timing(mode):
        samples = folder / f"{mode}.timing-ns"
        row = json.loads(run(mode, samples))
        if row["ticks"] != 10_000 or samples.stat().st_size != 80_000 or row["cpu"] != cpu:
            raise AssertionError("Unexpected timing protocol")
        return dict(row, static_kib=row["sizeof_bytes"] / 1024,
                    raw_samples=samples.relative_to(ROOT).as_posix(), raw_samples_sha256=sha(samples))

    result = dict(
        name=name, geometry=dict(capacity=dims[0], width=dims[1], inner=dims[2], heads=graph.heads),
        checkpoint=checkpoint.relative_to(ROOT).as_posix(), checkpoint_sha256=sha(checkpoint),
        export=path.relative_to(ROOT).as_posix(), export_sha256=sha(path), export_bytes=path.stat().st_size,
        topology=manifest["topology"], parity=stress, latency=timing("timing"), allocation=positive,
        passes=stress["passes"] and zero_allocations(positive),
    )
    if name == "Parity":
        result["malformed_exports_rejected"] = {}
        blob = path.read_bytes()
        meta, payload = unpack(blob)
        meta["arrays"]["query.weight"]["offset"] += 32
        for label, bad in {
            "wrong_magic": b"BADINPUT" + blob[8:],
            "truncated_payload": blob[:-8],
            "misaligned_array": pack(meta, payload),
            "invalid_mask": corrupt_cross_mask(blob),
        }.items():
            target = folder / f"reject-{label}.bin"
            target.write_bytes(bad)
            run("reject", model=target)
            result["malformed_exports_rejected"][label] = True
    if name == "A4" and not stress["passes"]:
        result["drift_diagnostic"] = diagnose(graph, checkpoint, folder, result,
                                              lambda i, o: run("replay", i, o),
                                              replay, replay_inputs, command, FLAGS, EDGE, sha)
    if motor is not None:
        def full(x, state, reset):
            logits, value, state = motor.step(x, state, reset)
            return torch.cat((logits, value[:, None]), -1), state

        actual = replay(folder / "motor-box2d", full, lambda i, o: run("motor-replay", i, o),
                        *motor_inputs(78_000_000))
        synthetic = replay(folder / "motor-synthetic", full, lambda i, o: run("motor-replay", i, o),
                           *replay_inputs(8, 543))
        alloc = json.loads(run("motor-heap"))
        speed = timing("motor-timing")
        fits = speed["static_kib"] < 512
        result["full_policy"] = dict(readout=motor.arm, output_order=["action0", "action1", "action2", "action3",
                                                                      "critic_scaled_value"],
                                     box2d_parity=actual, synthetic_parity=synthetic, latency=speed,
                                     allocation=alloc, below_512_kib=fits)
        result["passes"] &= actual["passes"] and synthetic["passes"] and zero_allocations(alloc) and fits
    print(name, stress["max_abs_diff"], result["latency"]["p50_us"], result["passes"], flush=True)
    return result


def corrupt_cross_mask(blob):
    manifest, payload = unpack(blob)
    payload = bytearray(payload)
    offset = manifest["arrays"]["edge_cross_stream_mask"]["offset"]
    payload[offset] = 2
    return pack(manifest, payload)


def legacy(cpu):
    # Run the archived regression helpers with all their writable destinations rebound.
    sys.path.insert(0, str(EDGE))
    original_env = os.environ.copy()
    import rk3588_verify as old
    os.environ.update(original_env)
    binary, build_info = build(EDGE / "rk3588_bench.cpp")
    old.BIN = binary
    folder = LOCATION / "ngv3"
    folder.mkdir(exist_ok=True)
    geometries = old.GEOMETRIES
    rows = []
    for task, dims in geometries.items():
        for mode in old.MODES:
            for arm in ("dense", "sparse"):
                name = f"{task}-{mode}-{arm}"
                graph = old.fixture(dims, mode, arm, 5203)
                rows.append(old.replay(graph, name, folder, dims, cpu, 3812, benchmark=binary))
    for name, graph, dims, record in old.archived_models():
        if graph is not None:
            rows.append(dict(old.replay(graph, name + "-trained", folder, dims, cpu, 543, benchmark=binary), **record))
    dims = (8, 96, 224)
    graph = old.fixture(dims, "modulatory_cross_stream", "dense", 712)
    rows.append(old.replay(graph, "max-capacity", folder, dims, cpu, 5113, benchmark=binary))
    dims = geometries["LunarLander"]
    life_path = folder / "lifecycle.bin"
    old.lifecycle_model().export_static_binary(life_path)
    life = json.loads(command(binary, "lifecycle", life_path, *dims, cpu))
    heap = json.loads(command(binary, "heap", folder / "LunarLander-modulatory_cross_stream-sparse.bin", *dims, cpu))
    for kind, blob in {
        "wrong_magic": b"AAAAAAAA" + life_path.read_bytes()[8:],
        "truncated": life_path.read_bytes()[:-40],
        "version": life_path.read_bytes().replace(b'"version":1,', b'"version":2,', 1),
    }.items():
        path = folder / f"invalid-{kind}.bin"
        path.write_bytes(blob)
        command(binary, "reject", path, *dims, cpu)
    gates = (all(row["passes"] for row in rows) and zero_allocations(heap)
             and heap["step_and_learn_new"] == heap["step_and_learn_c"] == 0
             and all(life[key] == 0 for key in ("birth_jump", "automatic_birth_jump", "automatic_next_jump",
                                                "edge_death_jump", "edge_next_jump", "column_death_jump",
                                                "column_next_jump"))
             and life["online_mse"] < life["fixed_mse"] and life["rare_present"]
             and not life["rare_without_spacing_present"])
    print("NGV3FP32 regression", len(rows), gates, flush=True)
    return dict(passes=gates, parity=rows, allocation=heap, lifecycle=life, build=build_info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--archived-only", action="store_true")
    args = parser.parse_args()
    if platform.machine() != "aarch64" or "microsoft" not in platform.release().lower():
        raise SystemExit("The audit requires local native ARM64 WSL2")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    affinity = os.sched_getaffinity(0)
    cpu = args.cpu if args.cpu is not None else 5 if 5 in affinity else min(affinity)
    if cpu not in affinity:
        raise SystemExit("Requested CPU not in process affinity")
    LOCATION.mkdir(parents=True, exist_ok=True)
    sources = (Path(__file__), HERE / "ngv4_rk3588_bench.cpp", HERE / "ngv4_a4_diagnostic.py", HERE / "motor_core.py",
               EDGE / "rk3588_runtime.hpp", EDGE / "rk3588_bench.cpp",
               RUNS / "neurograph_v4" / "neurograph_model.py", V4_SUMMARY)
    hashes = {p.name: sha(p) for p in sources}
    binary, build_info = build(HERE / "ngv4_rk3588_bench.cpp")
    info = dict(status="in_progress", rk3588_board_acceptance="pending", git_head=command("git", "rev-parse", "HEAD"),
                parity_limit_strict=LIMIT, environment=environment(cpu), source_sha256=hashes,
                build=build_info, cases={}, legacy_ngv3=None,
                latency_protocol="10,000 ticks after 1,024 warmups. Nearest rank, timer overhead included.",
                scope="v4 graph feature input and readout. MotorCore additionally replays full policy.")
    if OUT.exists():
        prior = read(OUT)
        if prior["source_sha256"] == hashes and prior["environment"]["cpu"] == cpu:
            info["cases"] = prior["cases"]
            info["legacy_ngv3"] = prior["legacy_ngv3"]
    cases = list(archived_checkpoints())
    if not args.archived_only:
        arm = read(PROBE)["winner"]
        motor = load_core(arm, 0)
        cases.append(("MotorCore", motor.core, motor, trial(arm, 0) / "checkpoint.pt"))
    for name, graph, motor, checkpoint in cases:
        prior = info["cases"].get(name, {})
        if not prior.get("passes") or prior.get("checkpoint_sha256") != sha(checkpoint):
            info["cases"][name] = measure(binary, cpu, name, graph, motor, checkpoint)
            control.cache_write(OUT, info)
    if info["legacy_ngv3"] is None:
        info["legacy_ngv3"] = legacy(cpu)
    all_passed = all(result["passes"] for result in info["cases"].values()) and info["legacy_ngv3"]["passes"]
    info["status"] = "passed" if all_passed and "MotorCore" in info["cases"] else (
        "archived_complete_motor_pending" if all_passed else "gate_failures")
    control.cache_write(OUT, info)
    return int(not all_passed)


if __name__ == "__main__":
    sys.exit(main())
