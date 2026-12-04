"""复用八代半回放，在本机 ARM64 单核比较三代检查点。"""
import argparse
from unittest.mock import patch

from . import run_full as train
from .verify_model import verify
from runs.neurograph_v85 import run_full as archive, run_native as replay


def paired_v85(task, cpu, row):
    cell = archive.get_cell(task, 0)
    source = archive.checkpoint(cell)
    if not source.is_file():
        return dict(measured=False, reason="missing_local_v85_checkpoint")
    fingerprint = replay.digest(source)
    archived = train.previous.read(archive.HERE / f"{task}.json")["records"][0]
    if archived["checkpoint_sha256"] != fingerprint:
        raise ValueError(f"八代半检查点与存档不一致：{task}")
    original = archive.load(cell).eval().float()
    graph = train.recipe.graph_of(original)
    folder = train.CACHE / "native" / task
    blob = folder / "v85-paired.ngv4"
    raw = folder / "v85-paired-timing-ns.u64"
    tape = train.ROOT / row["timing_input"]["path"]
    binary = replay.build(graph.n_max, graph.width, graph.inner)
    replay.export_native(blob, graph, original if task == train.MOTOR else None)
    latency = replay.audit.measure_timing(binary, blob, cpu, tape, raw)
    return dict(measured=True, checkpoint_sha256=fingerprint, topology=graph.export_topology(),
                export=replay.audit.artifact(blob), timing_raw=replay.audit.artifact(raw),
                latency=latency, after=replay.audit.telemetry(cpu))


def paired_gpu(task, row):
    """测定同批量、同输入和同设备的骨干训练步开销。"""
    from runs.neurograph_fastcore.bench_and_verify import measure

    baseline = row["v85_paired"]
    if not baseline["measured"]:
        return dict(measured=False, reason=baseline["reason"])
    torch = train.torch
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    batch, length = (256, 64) if task == train.VISION else (64, 96)
    old = archive.load(archive.get_cell(task, 0))
    with train.bindings(task):
        new = train.load(train.get_cell(task, 0))
    cores = [train.recipe.graph_of(model) for model in (old, new)]
    rng = torch.Generator(device="cuda").manual_seed(921)
    features = torch.randn(batch, length, cores[0].width, generator=rng, device="cuda")
    before = train.gpu_sample()
    timings = []
    for graph in cores:
        graph.watch = False
        timings.append(measure(graph.cuda().train(), features, amp=True, samples=12, capture=True))
        graph.cpu()
        torch.cuda.empty_cache()
    return dict(measured=True, input_shape=list(features.shape), seed=921, cuda_graph=True, bf16=True,
                cycle_columns=sum(len(g["slots"]) for g in row["topology"]["components"] if g["cyclic"]),
                v85=timings[0], v9=timings[1], speedup=timings[0]["median_ms"] / timings[1]["median_ms"],
                gpu_before=before, gpu_after=train.gpu_sample())


def pruning_evidence():
    cases = {}
    for task in train.TASKS:
        if task == train.MOTOR:
            continue
        cases[task] = {}
        for seed in (0,) if task == train.PARITY else train.SEEDS:
            folder = train.get_cell(task, seed).path
            if not (folder / "result.json").exists():
                continue
            path = folder / "plasticity.json"
            state = train.previous.read(path)
            row = train.previous.read(folder / "result.json")
            capacity = row["selected_topology"]["capacity"]
            events = [e for e in state["events"] if e["kind"] in ("branch_fade", "branch_death")
                      or (e["kind"] in ("edge_fade", "edge_apoptosis") and e["dst"] < e["src"] < capacity)]
            if any(e["update"] * 100 < train.CRITICAL_PERCENT * state["total_steps"] for e in events):
                raise ValueError(f"关键期剪枝证据异常：{task} s{seed}")
            with train.bindings(task):
                cell = train.get_cell(task, seed)
                if replay.digest(train.checkpoint(cell)) != row["checkpoint_sha256"]:
                    raise ValueError(f"计分检查点与剪枝记录不一致：{task} s{seed}")
                graph = train.recipe.graph_of(train.load(cell))
            anchor_curve = next((curve for s, d, curve in state["edges"] if (s, d) == (3, 1)), None)
            cases[task][str(seed)] = dict(planned_updates=state["total_steps"], events=events,
                                          last_observation_update=state["last_observation"],
                                          selected_apical_strength=graph.apical_scale.detach().tanh().abs().tolist(),
                                          terminal_initial_feedback_curve=anchor_curve,
                                          lifecycle=replay.audit.artifact(path),
                                          checkpoint_sha256=row["checkpoint_sha256"])
    complete = all(len(rows) == (1 if task == train.PARITY else len(train.SEEDS)) for task, rows in cases.items())
    train.write_evidence(train.HERE / "pruning.json", dict(status="complete" if complete else "partial",
                                                           mechanism_check=verify(), cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", metavar="任务")
    args = parser.parse_args()
    tasks = replay.audit.TASKS
    if invalid := set(args.tasks) - set(tasks):
        parser.error(f"未知任务 {sorted(invalid)}")
    path = train.HERE / "arm64.json"
    sources = (train.HERE / "run_native.py", train.HERE / "model.py", archive.HERE / "run_native.py",
               replay.v8.HERE / "run_native.py", replay.v8.HERE / "model.py",
               replay.HARNESS, replay.EDGE / "rk3588_runtime.hpp", replay.EDGE / "rk3588_bench.cpp")
    identity = {p.relative_to(train.RUNS).as_posix(): replay.digest(p) for p in sources}
    with train.trial_lock(train.ROOT / ".cache" / "ortho_bench" / "gpu"):
        train.require_n1x()
        cpu = replay.pin()
        pruning_evidence()
        result = (train.previous.read(path) if path.exists() else
                  dict(status="partial", cases={}, rk3588_board_acceptance="pending",
                       gpu_identity=train.gpu_identity()))
        if result["gpu_identity"] != train.gpu_identity():
            raise ValueError("回放与训练硬件需要同源")
        with patch.multiple(replay, CACHE=train.CACHE, get_cell=train.get_cell, load=train.load):
            for task in args.tasks or tasks:
                row = result["cases"].get(task)
                cell = train.get_cell(task, 0)
                finished = train.previous.read(cell.path / "result.json")
                if finished["gpu_identity"] != result["gpu_identity"]:
                    raise ValueError(f"训练硬件与回放记录不一致：{task}")
                if (row is None or row.get("sources") != identity or row["environment"]["cpu"] != cpu
                        or row["checkpoint_sha256"] != replay.digest(train.checkpoint(cell))):
                    with train.bindings(task):
                        row = dict(replay.run_task(task, cpu), sources=identity)
                    row["v85_paired"] = paired_v85(task, cpu, row)
                    if task in (train.ETT, train.VISION):
                        row["gpu_training_pair"] = paired_gpu(task, row)
                    result["cases"][task] = row
                result["status"] = "complete" if set(result["cases"]) == set(tasks) else "partial"
                train.write_evidence(path, result)
                print(f"{task} 回放门禁 {row['passes']}，中位延迟 {row['latency']['p50_us']} 微秒", flush=True)


if __name__ == "__main__":
    main()
