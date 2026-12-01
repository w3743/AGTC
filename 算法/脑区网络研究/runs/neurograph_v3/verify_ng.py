"""Run the 14 N1X gates against the v3 graph, archived recipes and FP32 export."""
import argparse
import copy
import json
import os
from pathlib import Path
import platform
import resource
import struct
import subprocess
import sys
import tempfile
from time import perf_counter_ns
import traceback
from unittest.mock import patch

import numpy as np
import torch

import protocol_ng as ng
from neurograph_model import DeltaColumn, GRUColumn, NeuroGraphBackbone, V2Backbone
from neurograph_v2 import verify_ng as gates
from plasticity import PlasticityConfig, SelfOrganizationController


def handoffs(device):
    def handoff_config(**kwargs):
        if "max_total_inter_edges_factor" in kwargs:
            # The three-column dual-stream fixture starts with one inter-column
            # edge. Saturate at one edge so the stronger candidate must wait
            # for the incumbent to taper and release its reservation.
            kwargs["max_total_inter_edges_factor"] = 1 / 3
        return PlasticityConfig(**kwargs)

    with patch.object(gates, "PlasticityConfig", handoff_config):
        return gates.exact_handoffs(device)


def timing_cpu():
    torch.manual_seed(15151)
    task = ng.v3.LUNAR
    width, inner, _ = ng.configuration(task)
    base_width, base_inner, _ = ng.v3.configuration(task, ng.UNIFIED)
    base = ng.v3.make_model(task, ng.UNIFIED, base_width, base_inner).eval()
    dag = ng.make_model(task, ng.SELF, width, inner).eval()
    hybrid = copy.deepcopy(dag)
    hybrid.core.set_edge(0, 1, 1., .45)
    hybrid.core.set_edge(1, 0, 1., -.45)
    disconnected = copy.deepcopy(hybrid)
    # The fourth Lunar slot is GRU and the third slot is already seeded.
    SelfOrganizationController(disconnected.core).divide(1, 3)
    sparse = copy.deepcopy(disconnected)
    sparse.core.freeze_sparse_inference()
    arms = dict(axiom_v3_unified=base, neurograph_dag=dag, neurograph_scc=hybrid,
                neurograph_scc_with_dormant_output=disconnected, neurograph_scc_block_skip=sparse)
    rng = torch.Generator().manual_seed(92)
    inputs = torch.randn(700, 1, 1, 8, generator=rng)
    reset = torch.rand(700, 1, 1, generator=rng) < .03
    samples = {name: [] for name in arms}
    previous = torch.get_num_threads()
    affinity = os.sched_getaffinity(0)
    cpu = min(affinity)
    torch.set_num_threads(1)
    os.sched_setaffinity(0, {cpu})
    try:
        with torch.inference_mode():
            logits = [model(inputs[0], reset[0], None)[0] for model in (disconnected, sparse)]
            gates.check(torch.equal(*logits), "Sparse inference altered the output at zero outgoing mass")
            for sweep, names in enumerate((tuple(arms), tuple(reversed(arms)))):
                for name in names:
                    model = arms[name]
                    state = model.initial(1, "cpu")
                    for tick in range(350):
                        i = sweep * 350 + tick
                        start = perf_counter_ns()
                        _, _, state, _ = model(inputs[i], reset[i], state)
                        elapsed = (perf_counter_ns() - start) / 1e6
                        if tick >= 50:
                            samples[name].append(elapsed)
    finally:
        os.sched_setaffinity(0, affinity)
        torch.set_num_threads(previous)
    gates.raw["cpu_ms"] = samples
    result = {name: dict(**gates.stats(samples[name]), macs=model.macs(),
                         active_columns=len(model.core.blocks) if name == "axiom_v3_unified"
                         else model.core.cost()["active_blocks"]) for name, model in arms.items()}
    return dict(batch=1, intraop_threads=1, pinned_vcpu=cpu, warmups_per_sweep=50, units="milliseconds", arms=result)


def integration():
    import control
    from train import generator, open_data, predict
    from sequence_data import mqar

    data_digests = {task: ng.task_data(task) for task in ng.TASKS}
    audio = open_data("SpeechCommands-v2", "cuda")
    forecast = open_data(ng.v3.FORECAST, "cuda")
    rng = generator(41)
    audio_x, _, audio_index = next(audio.batches("valid", 2, rng))
    mq_x, _, mq_index = mqar(2, 256, rng, "cuda")
    arena = control.Arena("lunar")
    try:
        observation, _, _ = arena.reset(41)
    finally:
        arena.close()
    obs = torch.as_tensor(observation, device="cuda")[None, None]
    tracking_input = torch.zeros(2, 32, dtype=torch.long, device="cuda")
    samples = {
        "Parity": (tracking_input, None), "A4": (tracking_input, None),
        "MQAR-256": (mq_x, mq_index), "SpeechCommands-v2": (audio.normalize(audio_x), audio_index),
        ng.v3.FORECAST: (next(forecast.batches("valid", 2, rng))[0], None),
    }
    tasks = {}
    for task in ng.TASKS:
        width, inner, total = ng.configuration(task)
        config = ng.v3.TASKS[task]
        target = config.target
        baselines = {family: ng.v3.configuration(task, family)[-1] for family in (ng.CLEAN, ng.UNIFIED)}
        ratios = {family: max(value, total) / min(value, total) for family, value in baselines.items()}
        gates.check(width % 8 == 0 and width % config.heads == 0 and inner >= width
                    and max(ratios.values()) <= 1.10 and max(target, total) / min(target, total) <= 1.10,
                    f"Width alignment, FFN width or allocated budget mismatch for {task}")
        capacity, initial = (4, 3) if target <= 80_000 else (6, 3) if target <= 250_000 else (6, 4)
        expected = {(capacity if d < 2 else d - 2, d, 0) for d in range(initial)}
        expected.update((d, capacity, 0) for d in range(initial))
        variants = {}
        reference = None
        for family in ng.FAMILIES:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                model = ng.make_model(task, family, width, inner).eval()
            weights = tuple(p.detach() for p in model.parameters())
            if reference is None:
                reference = weights
            else:
                gates.check(all(torch.equal(a, b) for a, b in zip(reference, weights, strict=True)),
                            f"Variant seed weights differ for {task}/{family}")
            graph = ng.graph_of(model)
            topology = graph.export_topology()
            actual = {(e["src"], e["dst"], e["delay"]) for e in topology["edges"]}
            gates.check(graph.n_max == capacity and graph.n_init == initial and actual == expected
                        and all(e["admission"] == 1 for e in topology["edges"]),
                        f"Wrong dual-stream capacity or seed edges for {task}/{family}")
            gates.check((graph.gain[capacity, :initial] == 1.).all() and (graph.apical_scale == .5).all(),
                        "Incorrect seed OUT gain or apical scale")
            for slot, column in enumerate(graph.columns):
                gates.check(isinstance(column, DeltaColumn if slot % 2 == 0 else GRUColumn)
                            and column.conv.size(-1) == 4, "The two streams require four causal taps per column")
            cost = graph.cost()
            gates.check(sum(p.numel() for p in weights) == total and cost["dense_parameter_fraction"] > .90,
                        f"Allocated budget mismatch for {task}/{family}")
            model.cuda()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                if task == ng.v3.LUNAR:
                    reset = torch.ones_like(obs[..., 0], dtype=torch.bool)
                    logits, value, _, _ = model(obs, reset, model.initial(len(obs), "cuda"))
                    gates.check(torch.isfinite(value).all(), "Nonfinite LunarLander value")
                elif task in ng.v3.TRACKING:
                    logits = model(samples[task][0])
                else:
                    logits = predict(model, task, *samples[task])
            gates.check(torch.isfinite(logits).all(), f"Nonfinite {task}/{family} forward")
            variants[family] = dict(output_shape=list(logits.shape), allows_feedback=graph.allow_feedback, **cost)
        tasks[task] = dict(target=target, parameters=total, width=width, inner=inner,
                           baselines=baselines, max_pair_ratios=ratios, variants=variants, seed_topology=topology)
    return dict(tasks=tasks, archived_inputs=data_digests, static_export=static_export())


def static_export():
    graph = NeuroGraphBackbone(24, 4, 32).eval()
    graph.set_edge(3, 1, .75, -.4)
    graph.set_edge(1, 2, .5, 0.)
    snapshot = graph.export_static_dict()
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        data = graph.export_static_binary(directory / "fixture.bin").read_bytes()
        plasticity = directory / "plasticity.json"
        ng.write_archived_artifact(plasticity, {"edges": [[1, 2, {"utility_ema": float("inf")}]]})
        evidence = ng.v3.read(plasticity)
        gates.check(evidence["edges"][0][2]["utility_ema"] is None
                    and evidence["nonfinite_diagnostics"] == [{"path": ["edges", 0, 2, "utility_ema"], "value": "inf"}],
                    "Plasticity evidence lost the nonfinite diagnostic or its position")
    magic, length = struct.unpack_from("<8sI", data)
    manifest = json.loads(data[12:12 + length])
    start = (12 + length + 31) // 32 * 32
    gates.check(magic == b"NGV3FP32" and manifest["topology"] == snapshot["topology"], "Static topology changed")
    for name, info in manifest["arrays"].items():
        offset = start + info["offset"]
        values = np.frombuffer(data[offset:offset + info["nbytes"]], dtype=info["dtype"])
        gates.check(offset % 32 == 0 and info["shape"] == snapshot["arrays"][name]["shape"]
                    and np.array_equal(values, snapshot["arrays"][name]["values"]), f"Static export mismatch for {name}")
    gates.check(snapshot["arrays"]["edge_apical_mask"]["values"].reshape(7, 7)[1, 3] == 1,
                "Export omitted the one-tick edge")
    x = torch.randn(2, 9, 24)
    with torch.no_grad():
        readout, state = V2Backbone._execute(graph, x, None, None)
        output, actual_state = graph(x)
    expected = x + readout if snapshot["macro_residual"] else readout
    gates.check(torch.equal(output, expected) and all(torch.equal(a, b) for a, b in zip(state, actual_state, strict=True)),
                "Residual policy changed the recurrent state or disagrees with the probe")
    return dict(bytes=len(data), arrays=len(snapshot["arrays"]), macro_residual=snapshot["macro_residual"],
                nonfinite_plasticity_diagnostics_preserved=True)


def maturation_and_critical_period():
    graph = NeuroGraphBackbone(24, 4, 32)
    config = PlasticityConfig(warmup=0, period=1, sprout_count=0, pressure_patience=200,
                              probation_ticks=1, spacing_ticks=100)
    controller = SelfOrganizationController(graph, config, total_steps=100)
    controller.divide(0, 4)
    child = controller.columns[4]
    out = controller.edges[4, graph.n_max]
    size = graph.n_max + 1
    scores = [[0.] * size for _ in range(size)]
    pressure = [0.] * graph.n_max
    utility = [[1.] * size for _ in range(size)]
    utility[graph.n_max][4] = 0.
    columns = [1.] * graph.n_max
    columns[4] = 0.
    sample = (scores, pressure, utility, columns)
    ages = []
    for step in range(1, 82):
        controller.pending = (sample, 100)
        controller.after_step()
        if step <= config.ramp_intervals + config.grace_intervals + 1:
            ages.append(dict(step=step, column_age=child.age, column_idle_ticks=child.idle_ticks,
                             column_phase=child.phase, outgoing_age=out.age, outgoing_idle_ticks=out.idle_ticks))
        if step <= config.ramp_intervals:
            gates.check(child.age == out.age == child.idle_ticks == out.idle_ticks == 0,
                        "A ramping edge or source accumulated expiration time")
        if step <= config.ramp_intervals + config.grace_intervals:
            gates.check(child.phase == "steady" and out.phase != "fade", "Newborn retired during grace")
        if step == config.ramp_intervals + config.grace_intervals + 1:
            gates.check(child.phase == "fade", "The expired newborn never began retirement after grace")
    gates.check(all(curve.phase == "steady" for curve in (*controller.columns.values(), *controller.edges.values())),
                "A ramp or fade remained at freeze")
    version, topology, events = graph.topology_version, graph.export_topology(), len(controller.events)
    for _ in range(82, 101):
        gates.check(not graph.watch, "Myelination scheduled an eager observation")
        controller.pending = (sample, 100)
        controller.after_step()
    gates.check((graph.topology_version, graph.export_topology(), len(controller.events)) == (version, topology, events),
                "Myelination changed topology or invalidated capture")
    gates.check([controller.phase(i) for i in (64, 65, 81, 82, 100)] ==
                ["plasticity", "consolidation", "consolidation", "myelination", "myelination"],
                "Critical-period boundaries changed")

    fresh = NeuroGraphBackbone(24, 4, 32)
    growth = SelfOrganizationController(fresh, PlasticityConfig(warmup=0, period=1, sprout_count=1,
                                                                pressure_patience=200), total_steps=100)
    # IN -> G1 is a seed edge in v3. Use the unseeded IN -> D2 shortcut.
    scores[2][fresh.n_max] = 1.
    growth.index = 64
    growth.advance(sample, 100)
    gates.check((fresh.n_max, 2) in growth.edges, "Last plasticity update did not sprout an unseeded shortcut")
    scores[2][fresh.n_max], scores[3][fresh.n_max] = 0., 1.
    for step in range(65, 82):
        growth.index = step
        growth.advance(sample, 100)
    gates.check((fresh.n_max, 3) not in growth.edges and growth.edges[fresh.n_max, 2].phase == "steady",
                "Consolidation allowed growth or failed to finish a ramp")
    continual = SelfOrganizationController(NeuroGraphBackbone(24, 4, 32), total_steps=None)
    gates.check(continual.phase(1_000_000) == "plasticity", "Open-ended plasticity closed")
    return dict(growth_stop=65, freeze_step=82, frozen_updates=19, age_trace=ages,
                late_version_changes=graph.topology_version - version,
                last_plasticity_sprout=64, consolidation_completed_ramp=True, continual_open=True)


def command(*args):
    return subprocess.check_output(args, cwd=ng.ROOT, encoding="utf-8", errors="replace").strip()


def main():
    def on_devices(gate):
        return lambda: {device: gate(device) for device in ("cpu", "cuda")}

    checks = dict(parity=on_devices(gates.parity), delta_backward=gates.delta_gradient,
                  handoffs=on_devices(handoffs), basal_isolation=on_devices(gates.basal_isolation),
                  maturation_and_critical_period=maturation_and_critical_period, memory_curve=gates.memory_curve,
                  salience=on_devices(gates.salience_probe), routing=on_devices(gates.routing_probe),
                  integration=integration, checkpoint_resume=gates.checkpoint_resume, cpu_timing=timing_cpu,
                  gpu_timing=gates.timing_gpu, parity_smoke=lambda: gates.smoke("Parity"),
                  mqar_smoke=lambda: gates.smoke("MQAR-256"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=checks, nargs="+")
    args = parser.parse_args()
    host = ng.hardware()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = dict(status="running", environment=dict(
        scope="Offline WSL2 N1X. RK3588 measurements and acceptance are pending.", hardware=host,
        branch=command("git", "branch", "--show-current"), head=command("git", "rev-parse", "HEAD"),
        source_sha256=ng.verification_hashes(), python=sys.version, platform=platform.platform(),
        gpu_before=ng.gpu_sample(), start_utc=ng.utc(), argv=sys.argv), gates={})
    output = ng.HERE / "verification.json" if args.only is None else ng.CACHE / "verification_partial.json"
    ng.write_json(output, report)
    for name in args.only or checks:
        print(f"Running {name}", flush=True)
        try:
            report["gates"][name] = dict(status="passed", results=checks[name]())
        except Exception:
            report["gates"][name] = dict(status="failed", error=traceback.format_exc())
            print(report["gates"][name]["error"], flush=True)
        ng.write_json(output, report)
    report["environment"].update(peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                 gpu_after=ng.gpu_sample(), end_utc=ng.utc())
    passed = all(row["status"] == "passed" for row in report["gates"].values())
    report["status"] = "passed" if passed else "failed"
    ng.write_json(output, report)
    if args.only is None:
        ng.write_json(ng.CACHE / "verification_raw.json", gates.raw)
    return int(not passed)


if __name__ == "__main__":
    sys.exit(main())
