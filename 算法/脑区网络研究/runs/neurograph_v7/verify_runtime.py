"""新路由、旧格式和历史回放的 ARM64 验证。"""
import argparse
from functools import lru_cache
import json
import os
import platform
import struct
import sys
from unittest.mock import patch

import torch

from runs.neurograph_v7.model import CACHE, HERE, ROOT, RUNS, MotorCoreV7, NeuroGraphV7
from runs.neurograph_v55.run_native import export, replay
from neurograph_v5.native import FLAGS, WRAPS, command, digest
from neurograph_v5.run_stage1 import read, write

HARNESS = RUNS / "neurograph_v55" / "native.cpp"
EDGE = RUNS / "neurograph_rk3588_edge"
LIMIT = 1e-6


@lru_cache(maxsize=None)
def build(capacity, width, inner):
    folder = CACHE / "native" / "build"
    folder.mkdir(parents=True, exist_ok=True)
    executable = folder / f"audit-{capacity}-{width}-{inner}"
    command("env", "TMPDIR=/tmp", "g++", *FLAGS, f"-DNG_CAPACITY={capacity}", f"-DNG_WIDTH={width}",
            f"-DNG_INNER={inner}", HARNESS, WRAPS, "-o", executable)
    return executable


def policy_step(model):
    def step(x, state, reset):
        logits, value, state = model.step(x, state, reset)
        return torch.cat((logits, value[:, None]), dim=-1), state
    return step


def pin():
    if platform.machine() != "aarch64" or "wsl2" not in platform.release().lower():
        raise RuntimeError("需要 ARM64 WSL2")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cpu = max(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    return cpu


def identity():
    files = (HERE / "verify_runtime.py", HERE / "model.py", HARNESS,
             EDGE / "rk3588_bench.cpp", EDGE / "rk3588_runtime.hpp")
    return {p.relative_to(RUNS).as_posix(): digest(p) for p in files}


@torch.inference_mode()
def preflight(cpu):
    torch.manual_seed(117)
    motor = MotorCoreV7().eval()
    graph = NeuroGraphV7(56, 128).eval()
    for backbone, expected in ((motor.core, {(2, 0), (0, 1), (1, 2)}),
                               (graph, {(4, 0), (0, 2), (2, 4), (4, 1), (1, 3), (3, 4), (3, 1)})):
        topology = backbone.export_topology()
        assert {(edge["src"], edge["dst"]) for edge in topology["edges"]} == expected
        assert backbone.n_init == backbone.n_max and all(topology["alive"])
    assert motor.core.export_topology()["kinds"] == ["GRUColumn", "DeltaColumn"]
    assert not motor.core.allow_feedback and not graph.valid_edge(0, 0) and not graph.valid_edge(2, 2)
    # 额外加入同拍跨流边，确保三种路由同时参与逐拍检查。
    graph.set_edge(0, 1, 1., .5)
    graph.set_edge(1, 2, .5, .25)
    rows = {}
    for name, backbone, policy in (("双流含跨流调制", graph, None), ("运动全链路", motor.core, motor)):
        folder = CACHE / "preflight" / ("graph" if policy is None else "motor")
        folder.mkdir(parents=True, exist_ok=True)
        blob = folder / "model.ngv4"
        export(blob, backbone, policy)
        binary = build(backbone.n_max, backbone.width, backbone.inner)
        backbone.freeze_sparse_inference()
        fn = backbone.step if policy is None else policy_step(policy)
        x = torch.randn(96, backbone.width if policy is None else 8)
        x[18:22] = 0
        x[66] *= 10
        reset = torch.zeros(len(x), dtype=torch.bool)
        reset[[0, 1, 19, 57, 66, 81]] = True

        def run(mode, tape, out):
            return command(binary, mode, blob, cpu, tape, out)

        _, row = replay(folder, "reset_and_modulation", fn, x, reset, run)
        if policy is None:
            batch = backbone(x[None], reset=reset[None])[0][0]
            state, steps = None, []
            for t in range(len(x)):
                y, state = backbone.step(x[t:t + 1], state, reset[t:t + 1])
                steps.append(y[0])
            row["batch_step_max_abs_diff"] = float((batch - torch.stack(steps)).abs().max())
        row["passes"] = (row["max_abs_diff"] is not None and row["max_abs_diff"] < LIMIT
                         and row.get("batch_step_max_abs_diff", 0.) < LIMIT)
        rows[name] = row
    return dict(passes=all(row["passes"] for row in rows.values()), limit=LIMIT, cpu=cpu,
                environment=dict(machine=platform.machine(), kernel=platform.release(), flags=FLAGS,
                                 compiler=command("g++", "--version").splitlines()[0]),
                sources=identity(), cases=rows)


def legacy(cpu):
    directory = RUNS / "neurograph_control_online"
    sys.path.insert(0, str(directory))
    import ngv4_rk3588_verify as archive
    folder = CACHE / "compatibility"
    folder.mkdir(parents=True, exist_ok=True)
    with patch.object(archive, "LOCATION", folder):
        result = archive.legacy(cpu)
    result["passes"] = result["passes"] and len(result["parity"]) == 21
    return result


def archived_ngv4(cpu):
    folder = CACHE / "compatibility" / "ngv4"
    folder.mkdir(parents=True, exist_ok=True)
    v4 = folder / "ngv4-v4"
    command("env", "TMPDIR=/tmp", "g++", *FLAGS,
            RUNS / "neurograph_control_online" / "ngv4_rk3588_bench.cpp", WRAPS, "-o", v4)
    sources = ROOT / ".cache"
    labels = {
        "四代": sources / "neurograph_control_online" / "rk3588",
        "五代": sources / "neurograph_v5" / "A4",
        "五代半": sources / "neurograph_v55" / "native",
        "六代": sources / "neurograph_v6" / "native",
    }
    counts = {"四代": 6, "五代": 3, "五代半": 6, "六代": 6}
    rows = []
    for family, source in labels.items():
        models = sorted(source.glob("*/native/model.ngv4" if family == "五代" else "*/model.ngv4"))
        if len(models) != counts[family]:
            raise ValueError(f"{family}导出缓存缺少证据，期望 {counts[family]} 组，实际 {len(models)} 组")
        for model in models:
            blob = model.read_bytes()
            magic, length = struct.unpack_from("<8sI", blob)
            manifest = json.loads(blob[12:12 + length])
            if magic != b"NGV4FP32" or manifest.get("basal_prenorm_highway", False):
                raise ValueError(f"历史导出清单异常 {model}")
            dimensions = tuple(manifest[key] for key in ("capacity", "width", "inner"))
            binary = v4 if family == "四代" else build(*dimensions)
            tapes = sorted(model.parent.glob("*.input"))
            if not tapes:
                raise ValueError(f"历史导出缺少回放 {model}")
            for tape in tapes:
                expected = tape.with_suffix(".cpp-f32")
                output = folder / f"{len(rows):03d}.cpp-f32"
                if family == "四代":
                    mode = "motor-replay" if tape.stem.startswith("motor-") else "replay"
                    command(binary, mode, model, *dimensions, cpu, tape, output)
                else:
                    command(binary, "replay", model, cpu, tape, output)
                checksum = digest(output)
                reference = digest(expected)
                rows.append(dict(family=family, model=model.relative_to(ROOT).as_posix(),
                                 input=tape.relative_to(ROOT).as_posix(), input_sha256=digest(tape),
                                 cpp_before_sha256=reference, cpp_after_sha256=checksum,
                                 reference=expected.relative_to(ROOT).as_posix(),
                                 executable_sha256=digest(binary), passes=checksum == reference))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true", help="追加 21 组历史格式及生命周期回归")
    args = parser.parse_args()
    cpu = pin()
    path = HERE / "runtime_preflight.json"
    result = read(path) if path.exists() else {}
    if not result.get("passes") or result.get("sources") != identity() or result.get("cpu") != cpu:
        result = preflight(cpu)
        write(path, result)
    print("逐拍最大绝对误差", {key: row["max_abs_diff"] for key, row in result["cases"].items()}, flush=True)
    if not result["passes"]:
        raise SystemExit("v7 逐拍等价门禁未通过")
    if args.legacy:
        path = HERE / "runtime_compatibility.json"
        previous = read(path) if path.exists() else {}
        fingerprint = identity()
        if previous.get("sources") != fingerprint or previous.get("cpu") != cpu:
            previous = dict(sources=fingerprint, cpu=cpu, status="partial")
        if not previous.get("legacy_ngv3", {}).get("passes"):
            previous["legacy_ngv3"] = legacy(cpu)
            write(path, previous)
        rows = archived_ngv4(cpu)
        previous.update(historical_ngv4=rows, status="complete",
                        passes=previous["legacy_ngv3"]["passes"] and all(row["passes"] for row in rows))
        write(path, previous)
        print("历史 NGV4FP32 逐位一致", f"{sum(row['passes'] for row in rows)}/{len(rows)}", flush=True)
        if not previous["passes"]:
            raise SystemExit("历史格式回归门禁未通过")


if __name__ == "__main__":
    main()
