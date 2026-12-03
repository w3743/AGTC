"""绑定 ARM64 单核，验证规范柱逐拍和历史二进制兼容性。"""
from argparse import ArgumentParser
from functools import lru_cache
import platform
from unittest.mock import patch

import torch

from runs.neurograph_v8.model import CACHE, HERE, RUNS, MotorCoreV8, NeuroGraphV8, export_native
from runs.neurograph_v55.run_native import replay
from runs.neurograph_v7 import verify_runtime as archived
from runs.neurograph_v7.verify_runtime import EDGE, LIMIT, pin, policy_step
from neurograph_v5.native import FLAGS, WRAPS, command, digest
from neurograph_v5.run_stage1 import read, write

HARNESS = HERE / "native.cpp"


@lru_cache(maxsize=None)
def build(capacity, width, inner):
    folder = CACHE / "native" / "build_v8"
    folder.mkdir(parents=True, exist_ok=True)
    executable = folder / f"audit-{capacity}-{width}-{inner}"
    command("env", "TMPDIR=/tmp", "g++", *FLAGS, f"-DNG_CAPACITY={capacity}", f"-DNG_WIDTH={width}",
            f"-DNG_INNER={inner}", HARNESS, WRAPS, "-o", executable)
    return executable


def identity():
    files = (HERE / "verify_runtime.py", HERE / "model.py", HARNESS,
             EDGE / "rk3588_bench.cpp", EDGE / "rk3588_runtime.hpp",
             RUNS / "neurograph_v7" / "verify_runtime.py", archived.HARNESS)
    return {p.relative_to(RUNS).as_posix(): digest(p) for p in files}


@torch.inference_mode()
def preflight(cpu):
    fingerprint = identity()
    torch.manual_seed(117)
    motor = MotorCoreV8().eval()
    graph = NeuroGraphV8(48, 96).eval()
    for core, expected in ((motor.core, {(2, 0), (0, 1), (1, 2)}),
                           (graph, {(4, 0), (0, 1), (1, 2), (2, 3), (3, 4), (3, 1)})):
        topology = core.export_topology()
        assert {(edge["src"], edge["dst"]) for edge in topology["edges"]} == expected
        assert core.n_init == core.n_max and all(topology["alive"])
        assert topology["kinds"] == ["CanonicalColumn"] * core.n_max
        assert topology["active_branches"] == dict(gru=core.n_max, delta=core.n_max)
        assert all(torch.equal(c.conv[:, -1], torch.ones(core.width)) and not c.conv[:, :-1].any()
                   and c.gates.bias[::2].gt(0).all() and c.mem_scale.eq(.25).all() for c in core.columns)
    assert not motor.core.allow_feedback and not motor.core.final_out_norm and graph.final_out_norm
    assert graph.apical_scale[1].item() == torch.tensor(.05).item()
    rows = {}
    for name, backbone, policy in (("规范柱含反馈和支路跳过", graph, None), ("运动全链路", motor.core, motor)):
        folder = CACHE / "preflight_v8" / ("graph" if policy is None else "motor")
        folder.mkdir(parents=True, exist_ok=True)
        if policy is None:
            # 同一反馈环分别覆盖单支路跳过、双支路跳过和两个支路均活跃。
            for col, branch in ((graph.columns[0], "gru"), (graph.columns[1], "delta"),
                                (graph.columns[2], "gru"), (graph.columns[2], "delta")):
                setattr(col, f"{branch}_active", False)
                getattr(col, f"{branch}_gate").zero_()
            graph.columns[3].delta_gate.fill_(.625)
            graph.columns[3].mem_scale.copy_(torch.linspace(.125, .375, graph.width))
            graph.out_norm.weight.copy_(torch.linspace(.9, 1.1, graph.width))
        blob = folder / "model.ngv4"
        export_native(blob, backbone, policy)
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
            for tick in range(len(x)):
                y, state = backbone.step(x[tick:tick + 1], state, reset[tick:tick + 1])
                steps.append(y[0])
            row["batch_step_max_abs_diff"] = float((batch - torch.stack(steps)).abs().max())
        row["passes"] = (row["max_abs_diff"] is not None and row["max_abs_diff"] < LIMIT
                         and row.get("batch_step_max_abs_diff", 0.) < LIMIT)
        rows[name] = row
    with patch.object(archived, "CACHE", CACHE / "dual_stream"):
        dual = archived.preflight(cpu)["cases"]
        rows.update({f"历史{key}": row for key, row in dual.items()})
    return dict(passes=all(row["passes"] for row in rows.values()), limit=LIMIT, cpu=cpu,
                environment=dict(machine=platform.machine(), kernel=platform.release(), flags=FLAGS,
                                 compiler=command("g++", "--version").splitlines()[0]),
                sources=fingerprint, cases=rows)


def compatibility(cpu):
    path = HERE / "runtime_compatibility.json"
    result = read(path) if path.exists() else {}
    fingerprint = {name: value for name, value in identity().items() if not name.startswith("neurograph_v8/")}
    matches = all(result.get("sources", {}).get(name) == value for name, value in fingerprint.items())
    if not matches or result.get("cpu") != cpu:
        result = dict(sources=fingerprint, cpu=cpu, status="partial")
    with patch.object(archived, "CACHE", CACHE):
        if not result.get("legacy_ngv3", {}).get("passes"):
            result["legacy_ngv3"] = archived.legacy(cpu)
            write(path, result)
        if not result.get("passes"):
            rows = archived.archived_ngv4(cpu)
            result.update(historical_ngv4=rows, status="complete", passes=
                          result["legacy_ngv3"]["passes"] and len(rows) == 62 and all(r["passes"] for r in rows))
            write(path, result)
    rows = result["historical_ngv4"]
    old = result["legacy_ngv3"]["parity"]
    print(f"历史 NGV3FP32 共 {len(old)} 组，通过 {sum(row['passes'] for row in old)} 组。"
          f"历史 NGV4FP32 逐位一致 {sum(row['passes'] for row in rows)}/{len(rows)}。", flush=True)
    if not result["passes"]:
        raise SystemExit("历史格式回归门禁未通过")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true", help="同时运行全部历史格式回归")
    args = parser.parse_args()
    cpu = pin()
    path = HERE / "runtime_preflight.json"
    result = read(path) if path.exists() else {}
    if not result.get("passes") or result.get("sources") != identity() or result.get("cpu") != cpu:
        result = preflight(cpu)
        write(path, result)
    print("逐拍最大绝对误差", {key: row["max_abs_diff"] for key, row in result["cases"].items()}, flush=True)
    if not result["passes"]:
        raise SystemExit("v8 逐拍等价门禁未通过")
    if args.legacy:
        compatibility(cpu)


if __name__ == "__main__":
    main()
