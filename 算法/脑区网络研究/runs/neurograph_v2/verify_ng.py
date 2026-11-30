"""Run the offline NeuroGraph v2 verification gates on the WSL2 RTX Spark N1X."""
import argparse
from collections import Counter
import copy
from dataclasses import asdict
import io
import os
from pathlib import Path
import platform
import resource
import shutil
import statistics
import subprocess
import sys
from time import perf_counter_ns
import traceback

import numpy as np
import torch
from torch.nn import functional as F
import triton

from neurograph_model import NeuroGraphBackbone, delta, normalized
from plasticity import MemoryCurve, PlasticityConfig, SelfOrganizationController, measure
import protocol_ng as ng
from protocol_ng import v3
from models_v3 import CLEAN, UNIFIED
from sequence_data import mqar

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "verification.json"
RAW = ng.CACHE / "verification_raw.json"
raw = {}


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def difference(a, b):
    if a.dtype == torch.bool or not a.is_floating_point():
        return float((a != b).any())
    return float((a.detach() - b.detach()).abs().max())


def inputs(device, batch=3, length=41, width=24):
    g = torch.Generator(device=device).manual_seed(6127)
    x = torch.randn(batch, length, width, generator=g, device=device)
    reset = torch.rand(batch, length, generator=g, device=device) < .12
    reset[:, 0] = False
    reset[0, 3] = True
    return x, reset


def mixed_feedback(core):
    # 1 <-> 3 is a cyclic SCC, 0 and 2 are sequence-fused singletons.
    with torch.no_grad():
        core.edge_admission[3][2] = 0.
        core.set_edge(3, 1, 1., -.45)
        core.set_edge(1, 1, 1., .2)


def parity(device):
    torch.manual_seed(3137)
    x, reset = inputs(device)
    graph = NeuroGraphBackbone(24, 4, 48).to(device).eval()
    with torch.inference_mode():
        graph.columns[1].conv[:, :3] = torch.tensor([.13, -.24, .31], device=device)
        _, initial = graph(x[:, :4])
        result = {}
        for scenario in ("dag", "delayed_singletons", "hybrid_scc", "homogeneous"):
            if scenario == "delayed_singletons":
                graph.set_edge(3, 2, 1., -.7)
                graph.set_edge(2, 3, 0.)
            elif scenario == "hybrid_scc":
                graph.set_edge(3, 2, 0.)
                mixed_feedback(graph)
            elif scenario == "homogeneous":
                graph = NeuroGraphBackbone(24, 4, 48, homogeneous=True).to(device).eval()
                mixed_feedback(graph)
                _, initial = graph(x[:, :4])
            visits = []
            handles = [c.register_forward_pre_hook(lambda _c, args, i=i: visits.append((i, args[0].shape[1])))
                       for i, c in enumerate(graph.columns)]
            try:
                y, carry = graph(x, initial, reset)
                seq_visits = visits.copy()
                visits.clear()
                old = initial
                ticks = []
                for token, cut in zip(x.unbind(1), reset.unbind(1)):
                    value, old = graph.step(token, old, cut)
                    ticks.append(value)
                stream_visits = visits.copy()
            finally:
                for handle in handles:
                    handle.remove()
            graph_info = graph.export_topology()
            active = graph_info["scheduled"]
            check(stream_visits == [(d, 1) for d in active] * x.size(1), "stream visit order/count changed")
            check(Counter({node: sum(t for d, t in seq_visits if d == node) for node in active})
                  == Counter({node: x.size(1) for node in active}), "sequence column ran more or less than once per tick")
            expected_visits = []
            for component in graph_info["components"]:
                group = component["slots"]
                expected_visits.extend([(d, 1) for d in group] * x.size(1) if component["cyclic"]
                                       else [(group[0], x.size(1))])
            check(seq_visits == expected_visits, "sequence SCC visit order changed")
            abs_diff = difference(y, torch.stack(ticks, 1))
            state_diff = max(difference(a, b) for a, b in zip(carry, old, strict=True))
            repeat_diff = difference(y, graph(x, initial, reset)[0])
            _, chunk = graph(x[:, :13], initial, reset[:, :13])
            chunk_diff = difference(y[:, 13:], graph(x[:, 13:], chunk, reset[:, 13:])[0])
            fresh = graph(x[:1, 3:], None, reset[:1, 3:])[0]
            reset_diff = difference(y[:1, 3:], fresh)
            check(max(abs_diff, state_diff, chunk_diff, reset_diff) < 1e-4,
                  f"{device}/{scenario} sequence/step parity: {abs_diff}, {state_diff}, {chunk_diff}, {reset_diff}")
            check(repeat_diff == 0., f"{device}/{scenario} execution is nondeterministic")
            result[scenario] = dict(output_max_abs=abs_diff, state_max_abs=state_diff, repeat_max_abs=repeat_diff,
                                    chunk_max_abs=chunk_diff, reset_isolation_max_abs=reset_diff,
                                    components=graph_info["components"], sequence_invocations=len(seq_visits),
                                    step_invocations=len(stream_visits), resets=int(reset.sum()))
    return result


def delta_gradient():
    g = torch.Generator(device="cuda").manual_seed(1297)
    lengths = (1, 17)
    audit = {}
    for length in lengths:
        shape = (3, length, 4, 11)
        def rand(*dims):
            return torch.randn(dims, generator=g, device="cuda")
        values = [F.normalize(rand(*shape), dim=-1), F.normalize(rand(*shape), dim=-1),
                  rand(*shape) * 3, rand(3, length, 4, 2), rand(3, 4, 11, 11) * .2]
        cuts = rand(3, length) > 1.
        dy, dm = rand(*shape), rand(3, 4, 11, 11)
        trials = []
        for fused in (False, True):
            args = [v.detach().clone().requires_grad_() for v in values]
            y, state = delta(*args, cuts, .20, fused)
            ((y * dy).sum() + (state * dm).sum()).backward()
            trials.append((y, state, *(x.grad for x in args)))
        scores = {name: difference(x, y) for name, x, y in zip(
            ("read", "memory", "q_grad", "k_grad", "v_grad", "logit_grad", "carry_grad"),
            *trials, strict=True)}
        check(max(scores.values()) < 1e-4, f"Triton/torch clipped delta mismatch: {scores}")
        audit[length] = scores
    return audit


def exact_handoffs(device):
    torch.manual_seed(989)
    graph = NeuroGraphBackbone(24, 4, 48).to(device).eval()
    graph.edges[2][1] = False
    graph.edge_admission[2][1] = 0.
    controller = SelfOrganizationController(graph)
    x, reset = inputs(device, length=13)
    with torch.inference_mode():
        _, warm = graph(x[:, :7])

    @torch.inference_mode()
    def compare(edit):
        before = graph(x, warm, reset)[0]
        first = graph.step(x[:, 0], warm, reset[:, 0])[0]
        edit()
        after = graph(x, warm, reset)[0]
        next_tick = graph.step(x[:, 0], warm, reset[:, 0])[0]
        diffs = dict(sequence=difference(before, after), stream=difference(first, next_tick))
        check(max(diffs.values()) == 0., f"Topology handoff jumped: {diffs}")
        return diffs

    forward = compare(lambda: controller.sprout(1, 2, 1.))
    feedback = compare(lambda: controller.sprout(1, 0, 1.))
    check(graph.gain[2, 1].count_nonzero() == graph.gain[0, 1].count_nonzero() == 0,
          "New edge gain was nonzero")
    graph.set_edge(1, 0, 1., -.35)
    graph.set_edge(1, 2, 1., .25)
    birth = compare(lambda: controller.divide(1, 5))
    check(graph.gain[:, 5].count_nonzero() == 0, "Mitosis outgoing or readout gain was nonzero")

    for _ in range(controller.config.ramp_intervals):
        controller._mature_and_prune([[1.] * (graph.n_max + 1)] * (graph.n_max + 1),
                                     [1.] * graph.n_max, 32, False)
    config = PlasticityConfig(warmup=0, sprout_count=0, fade_intervals=4,
                              probation_ticks=1, grace_intervals=0, min_alive=4)
    controller.config = config
    controller.edges[1, 0] = controller.new_curve()
    controller.columns[5] = controller.new_curve()
    graph.set_edge(5, graph.n_max, 1., .25)
    controller.edges[5, graph.n_max].phase = "steady"
    graph.set_edge(5, 0, 1., -.175)
    controller.edges[5, 0] = controller.new_curve()
    size = graph.n_max + 1
    edge_use = [[1.] * size for _ in range(size)]
    edge_use[0][1] = 0.
    column_use = [1.] * graph.n_max
    column_use[5] = 0.
    taper = []
    for _ in range(config.fade_intervals):
        controller.index += 1
        controller._mature_and_prune(edge_use, column_use, 32, True)
        taper.append([graph.edge_admission[0][1], graph.admission[5]])
    check(taper == [[.75, .75], [.50, .50], [.25, .25], [0., 0.]], f"Wrong taper: {taper}")
    edge_death = compare(lambda: controller.remove_edge(1, 0))
    column_death = compare(lambda: controller.remove_column(5))
    reuse = compare(lambda: controller.divide(1, 5))

    # A recycled slot must ignore prior-generation state even without a reset.
    graph.set_edge(5, graph.n_max, .9, .7)
    contaminated = [t.clone() for t in warm]
    for offset in range(graph.offsets[5], graph.offsets[6]):
        contaminated[offset].fill_(20)
    contaminated[-2][:, 5].fill_(20)
    with torch.inference_mode():
        stale_diff = difference(graph(x, warm, reset)[0], graph(x, tuple(contaminated), reset)[0])
    check(stale_diff == 0., "Recycled slot accepted stale state")
    capped = NeuroGraphBackbone(24, 4, 48, n_max=6, n_init=3).to(device)
    capped.edges[2][1] = False
    capped.edge_admission[2][1] = 0.
    budget = PlasticityConfig(max_total_inter_edges_factor=.67, sprout_count=1, grace_intervals=0, fade_intervals=2)
    turnover = SelfOrganizationController(capped, budget)
    turnover.index = 100
    turnover.edges[0, 2].age = 1
    scores = [[0.] * 7 for _ in range(7)]
    scores[2][1] = 1.
    turnover._sprout_candidates(scores)
    check(turnover.edges[0, 2].phase == "fade" and (1, 2) not in turnover.edges,
          "Replacement sprouted before the old edge released its budget")
    for _ in range(3):
        turnover._mature_and_prune(scores, [1.] * 6, 32, False)
    turnover._sprout_candidates(scores)
    check((0, 2) not in turnover.edges and (1, 2) in turnover.edges,
          "Released synapse budget did not permit the stronger edge")
    return dict(forward_sprout=forward, feedback_sprout=feedback, mitosis=birth, edge_apoptosis=edge_death,
                column_apoptosis=column_death, reuse_mitosis=reuse, stale_state_max_abs=stale_diff,
                taper=taper, events=controller.events, metabolic_turnover=turnover.events)


def memory_curve():
    config = PlasticityConfig(probation_ticks=16, consolidated_ticks=128, maximum_stability=4096,
                              spacing_ticks=24, grace_intervals=0)
    rare, weak = MemoryCurve(16), MemoryCurve(16)
    confirmations = []
    for utility in (0., 0., 0., 1., 0., 1., 1.):
        confirmations.append(rare.observe(utility, 12, config))
        weak.observe(0., 12, config)
    rare_confirmed = asdict(rare)
    for _ in range(10):
        rare.observe(0., 12, config)
        weak.observe(0., 12, config)
    check(confirmations == [False] * 6 + [True], "Spacing confirmation accepted a glitch")
    check(rare.stability >= 128 and not rare.expired(config) and weak.expired(config),
          "Spaced revival did not protect the confirmed rare route")
    return dict(confirmed=rare_confirmed, spaced_retention=rare.retention, weak_retention=weak.retention)


def salience_probe(device):
    torch.manual_seed(990)
    graph = NeuroGraphBackbone(24, 4, 32).to(device)
    x, cut = inputs(device, batch=3, length=11)
    graph.edges[2][1] = False
    graph.edge_admission[2][1] = 0.
    graph.set_edge(1, 1, 1., .7)
    graph.watch = True
    y, state = graph(x[:, :3])
    graph.observations.clear()
    core, _ = graph(x, state, cut)
    core.square().mean().backward()
    observation = graph.observations.pop()
    nodes, outputs, _, _, prev, reset, raw_apical = observation
    observed, _, _, _ = measure(graph, (observation,))
    grads = {i: torch.cat([u.grad for u in nodes[i]], 1) for i in range(graph.n_init)}
    references = {}
    for src, dst in ((1, 2), (3, 0), (0, 0), (3, 1)):
        adjoint = grads[dst]
        if src >= dst:
            raw = (torch.cat(raw_apical[dst], dim=1) if raw_apical[dst][0] is not None
                   else torch.zeros_like(adjoint)).requires_grad_()
            modulation = graph.apical_scale[dst].tanh() * raw * (1 + raw.square().mean(-1, keepdim=True)).rsqrt()
            adjoint, = torch.autograd.grad(modulation, raw, adjoint.detach())
        parts = []
        for b in range(x.size(0)):
            for t in range(x.size(1)):
                if src < dst:
                    feature = outputs[src][b, t]
                elif reset[b, t]:
                    feature = torch.zeros_like(prev[b, src])
                elif t == 0:
                    feature = prev[b, src]
                else:
                    feature = outputs[src][b, t - 1]
                parts.append(adjoint[b, t].mul(feature).norm())
        reference = float(torch.stack(parts).mean().detach())
        error = abs(reference - observed[dst][src])
        check(reference > 0 and error <= reference * 1e-6, f"wrong salience {src}->{dst}")
        references[f"{src}->{dst}"] = dict(measured=observed[dst][src], reference=reference, abs_diff=error)
    return references


def routing_probe(device):
    graph = NeuroGraphBackbone(24, 4, 32, feedback=False).to(device).eval()
    d, n = 1, graph.n_max
    with torch.no_grad():
        graph.keys.zero_()
        graph.query.weight.zero_()
        graph.query.weight[0, 0] = 1.
        graph.keys[d, 0, 0] = 1.
        graph.keys[d, n, 0] = -1.
        graph.set_edge(0, d, 1., -1.)
        graph.set_edge(n, d, 1., 1.)
        x = torch.zeros(2, 3, graph.width, device=device)
        x[0, :, 0] = 1.
        x[1, :, 0] = -1.
        p = graph._routes(normalized(x), graph.plan(x.device))
        check((p[0, :, d, 0] == 1).all() and (p[0, :, d, n] == 0).all()
              and (p[1, :, d, 0] == 0).all() and (p[1, :, d, n] == 1).all(),
              "Admitted routes did not achieve exact, context-dependent inhibition")
        before = graph(x[:1])[0]
        graph.freeze_sparse_inference()
        skipped = graph(x[:1])[0]
        graph.set_edge(0, d, 1., 1.)
        excitatory = graph(x[:1])[0]
        diff = difference(before, skipped)
        sign_effect = difference(before, excitatory)
        check(diff == 0. and sign_effect > 0., "Edge skipping or signed efficacy changed semantics")
        check(not graph.valid_edge(3, 1) and not graph.valid_edge(1, 1),
              "NoFeedback allows a delayed edge")
        return dict(inhibited_weights=[p[0, 0, d, n].item(), p[1, 0, d, 0].item()],
                    sparse_max_abs=diff, signed_gain_change_max_abs=sign_effect)


def integration():
    import control
    import data
    from media import AudioData
    from sequence_data import ForecastData
    from train import generator, predict

    data_inputs = {}
    archives = v3.read(v3.PUBLIC / "data_provenance.json")
    for name in ("ETTm1.csv", "speech_commands_v0.02.tar.gz"):
        sha = v3.digest(data.DATA / name)
        check(sha == archives[name]["sha256"], f"Archived dataset digest differs for {name}")
        data_inputs[name] = sha
    feature_dir = data.DATA / "speech_v2_logmel"
    prior = v3.read(v3.ROOT / ".cache" / "axiomnet_v2" / "data_audit.json")
    for split, count in (("train", 84843), ("valid", 9981), ("test", 11005), ("test-noise", 11005)):
        path = feature_dir / f"{split}.npy"
        name = str(path.relative_to(data.DATA))
        sha = v3.digest(path)
        features = np.load(path, mmap_mode="r")
        check(sha == prior[name]["sha256"] and features.shape == (count, 101, 64),
              f"Archived speech cache differs for {name}")
        data_inputs[name] = sha
        if split != "test-noise":
            label_file = feature_dir / f"{split}-labels.npy"
            label_array = np.load(label_file, mmap_mode="r")
            check(label_array.shape == (count,) and 0 <= label_array.min() <= label_array.max() < 35,
                  f"Invalid archived speech labels for {split}")
            data_inputs[str(label_file.relative_to(data.DATA))] = v3.digest(label_file)
    labels = feature_dir / "labels.txt"
    check(len(labels.read_text(encoding="utf-8").splitlines()) == 35, "Expected 35 speech labels")
    data_inputs[str(labels.relative_to(data.DATA))] = v3.digest(labels)
    arena = control.Arena("lunar")
    try:
        obs, _, _ = arena.reset(41)
        obs = torch.as_tensor(obs, device="cuda")[None, None]
        gpu_gen = generator(41)
        synthetic = mqar(2, 256, gpu_gen, "cuda")
        audio = AudioData("cuda")
        forecast = ForecastData("ETTm1", 96, "cuda")
        sound = next(audio.batches("valid", 2, gpu_gen))
        samples = {
            "Parity": (torch.zeros(2, 32, dtype=torch.long, device="cuda"), None),
            "A4": (torch.zeros(2, 32, dtype=torch.long, device="cuda"), None),
            "MQAR-256": (synthetic[0], synthetic[2]),
            "SpeechCommands-v2": (audio.normalize(sound[0]), sound[2]),
            v3.FORECAST: (next(forecast.batches("valid", 2, gpu_gen))[0], None),
        }
        rows = {}
        for task in ng.TASKS:
            goal = v3.TASKS[task].target
            width, inner, total = ng.configuration(task)
            baselines = {family: v3.configuration(task, family)[-1] for family in (CLEAN, UNIFIED)}
            ratios = {family: max(value, total) / min(value, total) for family, value in baselines.items()}
            check(task != v3.LUNAR or (width >= 32 and width // v3.TASKS[task].heads >= 8),
                  "LunarLander did not meet the column width or head-dimension floor")
            check(abs(total / goal - 1) <= .10 and max(ratios.values()) <= 1.10 and inner >= width,
                  f"Budget or FFN width mismatch for {task}")
            families = {}
            reference = None
            for family in ng.FAMILIES:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(0)
                    model = ng.make_model(task, family, width, inner)
                initialized = tuple(p.detach().clone() for p in model.parameters())
                if reference is None:
                    reference = initialized
                else:
                    check(all(torch.equal(a, b) for a, b in zip(reference, initialized, strict=True)),
                          f"Seed-0 initial weights differ for {task}/{family}")
                model.cuda().eval()
                core = ng.graph_of(model)
                check(task not in ("MQAR-256", "SpeechCommands-v2") or 64 <= width <= 72,
                      f"{task} did not receive the planned dense column width")
                cost = core.cost()
                check(sum(p.numel() for p in model.parameters()) == total and cost["dense_parameter_fraction"] > .90,
                      f"Allocated budget mismatch for {task}/{family}")
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    if task == v3.LUNAR:
                        state = model.initial(len(obs), "cuda")
                        pred, value, _, _ = model(obs, torch.ones_like(obs[..., 0], dtype=torch.bool), state)
                        check(torch.isfinite(value).all(), "Nonfinite value.")
                    elif task in v3.TRACKING:
                        pred = model(samples[task][0])
                    else:
                        pred = predict(model, task, *samples[task])
                check(torch.isfinite(pred).all(), f"Nonfinite {task}/{family} forward")
                families[family] = dict(output_shape=list(pred.shape), parameters=total,
                                        allows_feedback=core.allow_feedback, **cost)
            rows[task] = dict(target=goal, parameters=total, width=width, inner=inner, baselines=baselines,
                              max_pair_ratios=ratios, target_signed_percent=100 * (total / goal - 1),
                              variants=families)
        return dict(tasks=rows, archived_inputs=data_inputs)
    finally:
        arena.close()


def stats(values):
    return dict(n=len(values), p50_ms=statistics.median(values), p99_ms=float(np.quantile(values, .99)),
                min_ms=min(values), max_ms=max(values))


def checkpoint_resume():
    torch.manual_seed(118)
    model = ng.make_model("Parity", ng.FAMILIES[0], 16, 24)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    config = PlasticityConfig(warmup=2, period=2, birth_cooldown=4, pressure_ratio=1.,
                              pressure_patience=1, sprout_count=5)
    ctrl = ng.install_controller(model, opt, seed=7, config=config, total_steps=100)
    data = torch.randint(2, (6, 4, 7), generator=torch.Generator().manual_seed(8937))
    table = v3.tracking.multiplication("Parity", "cpu")

    def update(current, optimizer, x):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(current(x).transpose(1, 2), v3.tracking.products(x, table))
        loss.backward()
        optimizer.step()

    for row in data[:5]:
        update(model, opt, row)
    saved = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, saved)
    saved.seek(0)
    payload = torch.load(saved, weights_only=True)
    restored = ng.make_model("Parity", ng.FAMILIES[0], 16, 24)
    retained_opt = torch.optim.AdamW(restored.parameters(), lr=.001)
    restored_controller = ng.install_controller(restored, retained_opt, seed=7, config=config, total_steps=100)
    restored.load_state_dict(payload["model"])
    retained_opt.load_state_dict(payload["optimizer"])
    update(model, opt, data[5])
    update(restored, retained_opt, data[5])
    error = max(difference(a, b) for a, b in zip(model.parameters(), restored.parameters(), strict=True))
    check(error == 0. and ctrl.record() == restored_controller.record(), "Resume changed the optimizer or lifecycle")
    check(len(ctrl.events) > 0, "The resume fixture never evolved its topology")
    return dict(parameter_max_abs=error, exact_lifecycle=True, update=ctrl.index, events=len(ctrl.events))


def timing_cpu():
    torch.manual_seed(15151)
    task = v3.LUNAR
    width, inner, _ = ng.configuration(task)
    dw, df, _ = v3.configuration(task, UNIFIED)
    base = v3.make_model(task, UNIFIED, dw, df).eval()
    dag = ng.make_model(task, ng.FAMILIES[0], width, inner).eval()
    hybrid = copy.deepcopy(dag)
    hybrid.core.set_edge(1, 0, 1., -.45)
    disconnected = copy.deepcopy(hybrid)
    SelfOrganizationController(disconnected.core).divide(0, 2)
    sparse = copy.deepcopy(disconnected)
    sparse.core.freeze_sparse_inference()
    arms = {"axiom_v3_unified": base, "neurograph_dag": dag, "neurograph_scc": hybrid,
            "neurograph_scc_with_dormant_output": disconnected, "neurograph_scc_block_skip": sparse}
    rng = torch.Generator().manual_seed(92)
    x = torch.randn(700, 1, 1, 8, generator=rng)
    cut = torch.rand(700, 1, 1, generator=rng) < .03
    samples = {name: [] for name in arms}
    previous = torch.get_num_threads()
    affinity = os.sched_getaffinity(0)
    cpu = min(affinity)
    torch.set_num_threads(1)
    os.sched_setaffinity(0, {cpu})
    try:
        with torch.inference_mode():
            y, yc = sparse(x[0], cut[0], None)[0], disconnected(x[0], cut[0], None)[0]
            check(difference(y, yc) == 0., "Sparse inference altered the output at zero outgoing mass")
            for sweep in range(2):
                names = tuple(arms) if sweep == 0 else tuple(reversed(arms))
                for name in names:
                    model = arms[name]
                    current = model.initial(1, "cpu")
                    for t in range(350):
                        i = sweep * 350 + t
                        start = perf_counter_ns()
                        _, _, current, _ = model(x[i], cut[i], current)
                        elapsed = (perf_counter_ns() - start) / 1e6
                        if t >= 50:
                            samples[name].append(elapsed)
    finally:
        os.sched_setaffinity(0, affinity)
        torch.set_num_threads(previous)
    raw["cpu_ms"] = samples
    result = {name: dict(**stats(samples[name]), macs=m.macs(),
                         active_columns=m.core.cost()["active_blocks"] if name != "axiom_v3_unified" else len(m.core.blocks))
              for name, m in arms.items()}
    return dict(batch=1, intraop_threads=1, pinned_vcpu=cpu, warmups_per_sweep=50, units="milliseconds", arms=result)


def cached_step_parity():
    reports = {}
    for precision in (torch.float32, torch.bfloat16):
        torch.manual_seed(614)
        task = "Parity"
        model = ng.make_model(task, ng.FAMILIES[0], 24, 32).cuda()
        eager = copy.deepcopy(model)
        models = (model, eager)
        opts = tuple(torch.optim.AdamW(m.parameters(), lr=.001, fused=True, capturable=True) for m in models)

        def update(m, opt, x, y):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == torch.bfloat16):
                loss = F.cross_entropy(m(x).transpose(1, 2).float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
            opt.step()
            return loss.detach()

        stepper = ng.CudaTrainingStep(ng.graph_of(model), lambda x, y: update(model, opts[0], x, y))
        losses, parameters, optimizer_state, versions = [], [], [], []
        tolerance = 2e-6 if precision == torch.float32 else 2e-5
        for i in range(13):
            if i == 6:
                for m in models:
                    ng.graph_of(m).set_edge(1, 0, 1., .1)
            for m in models:
                ng.graph_of(m).watch = i in (5, 11)
            x = torch.randint(2, (4, 32), device="cuda")
            y = torch.randint(2, (4, 32), device="cuda")
            versions.append(ng.graph_of(model).topology_version)
            loss = stepper(x, y)
            ref = update(eager, opts[1], x, y)
            losses.append(difference(loss, ref))
            parameters.append(max(difference(a, b) for a, b in zip(model.parameters(), eager.parameters(), strict=True)))
            optimizer_state.append(max(difference(value, right[key])
                                       for left, right in zip(opts[0].state.values(), opts[1].state.values(), strict=True)
                                       for key, value in left.items()))
            if ng.graph_of(model).watch:
                check(len(ng.graph_of(model).observations) == 1, "Eager watch failed to retain adjoints")
                for m in models:
                    ng.graph_of(m).observations.clear()
        check(stepper.counts == dict(eager=4, watch=2, captures=2, replays=7) and versions[6] > versions[5],
              f"Unexpected CUDA graph dispatch: {stepper.counts}")
        check(max(*losses, *parameters, *optimizer_state) <= tolerance,
              f"Cached/eager drift for {precision}: {losses}, {parameters}, {optimizer_state}")
        reports[str(precision)] = dict(max_loss_abs=max(losses), max_parameter_abs=max(parameters),
                                       max_optimizer_state_abs=max(optimizer_state), tolerance=tolerance,
                                       topology_versions=versions, **stepper.counts)
    return reports


@torch.inference_mode()
def cached_eval_parity():
    from train import predict

    name = "MQAR-256"
    model = ng.make_model(name, ng.FAMILIES[0], 32, 32).cuda().eval()
    cached = ng.PublicEvaluation(predict, batch=4)
    g = torch.Generator(device="cuda").manual_seed(921)
    drift = []
    for iteration in range(4):
        if iteration == 1:
            next(model.parameters()).add_(.5)
        if iteration == 2:
            ng.graph_of(model).set_edge(1, 0, 1., .1)
        x, _, select = mqar(4, 128, g, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            actual = cached(model, name, x, select)
            expected = predict(model, name, x, select)
        drift.append(difference(actual, expected))
    check(max(drift) <= 2e-5, f"Held-out predictions changed with CUDA Graph replay: {drift}")
    return dict(max_abs=max(drift), tolerance=2e-5, batches=len(drift))


def timing_gpu():
    step_parity = cached_step_parity()
    eval_parity = cached_eval_parity()
    torch.manual_seed(15152)
    task = "MQAR-256"
    width, inner, _ = ng.configuration(task)
    dw, df, _ = v3.configuration(task, UNIFIED)
    batch = 8
    trials = {}
    samples = {}
    for length in (32, 161, 256):
        x = torch.randint(128, (batch, length), device="cuda")
        target = torch.randint(64, (batch, length), device="cuda")
        dag = ng.make_model(task, ng.FAMILIES[0], width, inner).cuda()
        hybrid = copy.deepcopy(dag)
        mixed_feedback(ng.graph_of(hybrid))
        base = v3.make_model(task, UNIFIED, dw, df).cuda()
        arms = dict(axiom_v3_unified=base, neurograph_dag=dag, neurograph_scc=hybrid)
        trials[length], samples[length] = {}, {}
        for name, model in arms.items():
            opt = torch.optim.AdamW(model.parameters(), lr=.001, fused=True, capturable=True)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())

            def update():
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(x).transpose(1, 2).float(), target)
                loss.backward()
                opt.step()
                return loss.detach()

            # The autograd accumulation nodes and cuDNN handles are warmed
            # on the same stream used for capture.
            with torch.cuda.stream(stream):
                for _ in range(3):
                    loss = update()
                check(torch.isfinite(loss), f"Nonfinite timing loss {name} T={length}")
                del loss
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                eager = []
                for _ in range(7):
                    start = perf_counter_ns()
                    update()
                    torch.cuda.synchronize()
                    eager.append((perf_counter_ns() - start) / 1e6)
            trials[length][name] = dict(eager=stats(eager), peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
            samples[length][name] = dict(eager=eager)
            print(f"GPU T={length} {name}: eager p50={statistics.median(eager):.3f} ms", flush=True)
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=stream):
                captured_loss = update()
            capture.replay()
            torch.cuda.synchronize()
            check(torch.isfinite(captured_loss), f"Nonfinite replay loss {name} T={length}")
            captured = []
            for _ in range(12):
                start = perf_counter_ns()
                capture.replay()
                torch.cuda.synchronize()
                captured.append((perf_counter_ns() - start) / 1e6)
            trials[length][name]["cuda_graph"] = stats(captured)
            samples[length][name]["cuda_graph"] = captured
            print(f"GPU T={length} {name}: CUDA replay p50={statistics.median(captured):.3f} ms", flush=True)
            del capture, captured_loss
    raw["gpu_ms"] = samples
    return dict(batch=batch, precision="BF16 autocast, FP32 GRU and Delta state", warmups=3,
                cached_step_parity=step_parity, cached_eval_parity=eval_parity,
                scope="forward, cross entropy, backward, fused AdamW, device synchronization", lengths=trials)


def smoke(task, device="cuda"):
    seed = 0
    torch.manual_seed(seed)
    model = ng.make_model(task, ng.FAMILIES[0], *ng.configuration(task)[:2]).to(device)
    graph = ng.graph_of(model)
    # A low-admission, nonzero-gain edge gives MemoryCurve a weak candidate.
    # The training loop still decides if it fades from measured gradients.
    graph.set_edge(1, 2, 1e-4, .05)
    config = PlasticityConfig(warmup=14, period=7, pressure_ratio=1.03,
                              pressure_patience=2, birth_cooldown=42, probation_ticks=35,
                              consolidated_ticks=1200, spacing_ticks=750, fade_intervals=3,
                              grace_intervals=2, min_alive=3, utility_floor=.012)
    controller = SelfOrganizationController(graph, config, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.003 if task == "Parity" else .002,
                            weight_decay=.01, fused=device == "cuda")
    controller.attach(opt)
    rng = torch.Generator(device=device).manual_seed(88297)
    evaluation = torch.Generator(device=device).manual_seed(9341)
    parity_task = task == "Parity"
    table = v3.tracking.multiplication("Parity", device) if parity_task else None
    batch, steps = (48, 105) if parity_task else (16, 70)

    def sample(size, generator):
        if not parity_task:
            return mqar(size, 256, generator, device)
        tokens = torch.randint(2, (size, 32), device=device, generator=generator)
        lengths = torch.randint(4, 33, (size, 1), device=device, generator=generator)
        return tokens, v3.tracking.products(tokens, table), torch.arange(32, device=device) < lengths

    def loss_for(sampled):
        x, labels, select = sampled
        if parity_task:
            losses = F.cross_entropy(model(x).transpose(1, 2).float(), labels, reduction="none")
            return (losses * select).sum() / select.sum()
        return F.cross_entropy(model(x, select).transpose(1, 2).float(), labels)

    heldout = sample(128 if parity_task else 48, evaluation)
    def validation():
        model.eval()
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            val = float(loss_for(heldout))
        model.train()
        return val

    first = validation()
    losses = []
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = loss_for(sample(batch, rng))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        losses.append(float(loss.detach()))
        if step % 14 == 0:
            print(f"{device} smoke {task} update={step} loss={losses[-1]:.5f}", flush=True)
    last = validation()
    events = controller.events
    forward = sum(e["kind"] == "sprout" and not e["delay"] for e in events)
    feedback = sum(e["kind"] == "sprout" and e["delay"] for e in events)
    kinds = Counter(e["kind"] for e in events)
    for snapshot in controller.snapshots:
        live = tuple(i for i, alive in enumerate(snapshot["alive"]) if alive)
        check(controller.within_budget({(e["src"], e["dst"]) for e in snapshot["edges"]}, live),
              f"Metabolic or SCC limit violated after {task} update {snapshot['update']}")
    check(any(e["kind"] == "edge_apoptosis" and (e["src"], e["dst"]) == (1, 2) for e in events),
          f"{task} smoke did not remove its weak edge")
    raw[f"{task}_smoke_train_loss"] = losses
    print(f"{device} smoke {task}: heldout {first:.7f} -> {last:.7f}, forward={forward}, "
          f"feedback={feedback}, lifecycle={dict(kinds)}", flush=True)
    check(np.isfinite(losses).all() and last < first, f"{task} smoke held-out loss did not drop")
    check(forward and feedback and kinds["mitosis"] and kinds["edge_apoptosis"],
          f"{task} did not exercise both edge directions, mitosis and edge pruning")
    return dict(seed=seed, batch=batch, steps=steps, first_heldout_loss=first, last_heldout_loss=last,
                forward_sprouts=forward, feedback_sprouts=feedback, **dict(kinds),
                measured_weak_edge_pruned=any(e["kind"] == "edge_apoptosis" and (e["src"], e["dst"]) == (1, 2)
                                              for e in events),
                config=asdict(config), event_history=events, topology_history=controller.snapshots)


def basal_isolation(device):
    torch.manual_seed(7221)
    x, reset = inputs(device, width=24)
    graph = NeuroGraphBackbone(24, 4, 32).to(device)
    n = graph.n_max
    with torch.no_grad():
        before = graph._routes(normalized(x), graph.plan(x.device))
        check(graph.plan(x.device)[-1][-1] is None, "Empty apical plan schedules work")
        graph.set_edge(3, 2, 0., 0.)
        sprout = graph._routes(normalized(x), graph.plan(x.device))
        check(torch.equal(before, sprout), "Zero-admission sprout altered routes")
        graph.set_edge(3, 2, 1., 0.)
        graph.set_edge(1, 0, .75, -.6)
        graph.set_edge(1, 1, 1., .3)
        graph.keys[2, 3].fill_(100.)
        active = graph._routes(normalized(x), graph.plan(x.device))
        basal = torch.tensor([[s < d or s == n for s in range(n + 1)] for d in range(n + 1)],
                             device=device)
        error = difference(before[..., basal], active[..., basal])
        check(error == 0., "An admitted apical edge changed basal routing")
        check((active[..., 2, 3] == 1).all() and (active[..., 0, 1] == 1).all(),
              "The apical simplex did not activate")
        check((active[..., 0, n] == 1).all(), "Primary sensory route lost basal mass")

    graph(x, reset=reset)[0].square().mean().backward()
    grad = graph.gain.grad[2, 3].norm().item()
    check(grad > 0., "Admitted zero-gain apical edge received no exact gradient")
    return dict(basal_max_abs=error, sprout_max_abs=difference(before, sprout),
                admitted_zero_gain_apical_gradient_norm=grad, empty_apical_plan=True,
                proof="Basal logits use fixed basal-only keys and admissions; the apical simplex "
                      "writes only to the disjoint delayed-source positions.")


def maturation_and_critical_period():
    graph = NeuroGraphBackbone(24, 4, 32)
    config = PlasticityConfig(warmup=0, period=1, sprout_count=0, pressure_patience=200,
                              probation_ticks=1, spacing_ticks=100, grace_intervals=6)
    controller = SelfOrganizationController(graph, config, total_steps=100)
    controller.divide(0, 4)
    child = controller.columns[4]
    out = controller.edges[4, graph.n_max]
    size = graph.n_max + 1
    utility = [[1.] * size for _ in range(size)]
    utility[graph.n_max][4] = 0.
    columns = [1.] * graph.n_max
    columns[4] = 0.
    sample = ([[0.] * size for _ in range(size)], [0.] * graph.n_max, utility, columns)
    ages = []
    for step in range(1, config.ramp_intervals + config.grace_intervals + 2):
        controller.pending = (sample, 100)
        controller.after_step()
        ages.append(dict(step=step, column_age=child.age, column_idle_ticks=child.idle_ticks,
                         column_phase=child.phase, outgoing_age=out.age, outgoing_idle_ticks=out.idle_ticks))
        if step <= config.ramp_intervals:
            check(child.age == out.age == child.idle_ticks == out.idle_ticks == 0,
                  "A ramping edge or its source accumulated expiration time")
        if step <= config.ramp_intervals + config.grace_intervals:
            check(child.phase == "steady" and out.phase != "fade", "Newborn retired during grace")
    check(child.phase == "fade", "The expired newborn never began retirement after grace")

    for step in range(controller.index + 1, 82):
        controller.pending = (sample, 100)
        controller.after_step()
    check(all(c.phase == "steady" for c in (*controller.columns.values(), *controller.edges.values())),
          "A ramp or fade remained at the freeze boundary")
    version, topology, events = graph.topology_version, graph.export_topology(), len(controller.events)
    for _ in range(82, 101):
        check(not graph.watch, "Myelination scheduled an eager observation")
        controller.pending = (sample, 100)
        controller.after_step()
    check(graph.topology_version == version and graph.export_topology() == topology
          and len(controller.events) == events, "Myelination changed topology or invalidated capture")
    check([controller.phase(i) for i in (64, 65, 81, 82, 100)] ==
          ["plasticity", "consolidation", "consolidation", "myelination", "myelination"],
          "Critical-period boundaries changed")
    # Exercise the actual growth path, including the last active decision.
    fresh = NeuroGraphBackbone(24, 4, 32)
    growth_cfg = PlasticityConfig(warmup=0, period=1, sprout_count=1, pressure_patience=200)
    bounded = SelfOrganizationController(fresh, growth_cfg, total_steps=100)
    candidate = [[0.] * size for _ in range(size)]
    candidate[1][fresh.n_max] = 1.
    bounded.index = 64
    bounded.advance((candidate, sample[1], [[1.] * size for _ in range(size)], [1.] * fresh.n_max), 100)
    check((fresh.n_max, 1) in bounded.edges, "Sensory-first seeding blocked a raw GRU shortcut")
    candidate[1][fresh.n_max], candidate[3][fresh.n_max] = 0., 1.
    for step in range(65, 82):
        bounded.index = step
        bounded.advance((candidate, sample[1], [[1.] * size for _ in range(size)], [1.] * fresh.n_max), 100)
    check((fresh.n_max, 3) not in bounded.edges and bounded.edges[fresh.n_max, 1].phase == "steady",
          "Consolidation allowed growth or failed to finish a ramp")
    open_ended = SelfOrganizationController(NeuroGraphBackbone(24, 4, 32))
    check(open_ended.phase(1_000_000) == "plasticity", "Continual learning plasticity closed")
    return dict(growth_stop=65, freeze_step=82, frozen_updates=19, age_trace=ages,
                late_version_changes=graph.topology_version - version,
                last_plasticity_sprout=64, consolidation_completed_ramp=True, continual_open=True)


def command(*args):
    if args[0] == "git":
        # This is a Windows worktree mounted in WSL. Use its owning Git so
        # stat and LFS filters see the same filesystem as the checkout.
        git = shutil.which("git.exe") or "git"
        args = (git, "--no-optional-locks", *args[1:])
    return subprocess.check_output(args, cwd=v3.ROOT, encoding="utf-8", errors="replace").strip()


def gpu_status():
    return command("nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,temperature.gpu,clocks.sm,power.draw",
                   "--format=csv").splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=("parity", "delta_backward", "handoffs", "memory_curve",
                                                       "salience", "routing", "integration", "checkpoint_resume", "cpu_timing", "gpu_timing",
                                                       "parity_smoke", "mqar_smoke", "basal_isolation",
                                                       "maturation_and_critical_period"))
    args = parser.parse_args()
    v3.require_n1x()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    verifications = dict(
        parity=lambda: {d: parity(d) for d in ("cpu", "cuda")},
        delta_backward=delta_gradient,
        handoffs=lambda: {d: exact_handoffs(d) for d in ("cpu", "cuda")},
        memory_curve=memory_curve,
        salience=lambda: {d: salience_probe(d) for d in ("cpu", "cuda")},
        routing=lambda: {d: routing_probe(d) for d in ("cpu", "cuda")},
        integration=integration,
        checkpoint_resume=checkpoint_resume,
        cpu_timing=timing_cpu,
        gpu_timing=timing_gpu,
        parity_smoke=lambda: smoke("Parity"),
        mqar_smoke=lambda: smoke("MQAR-256"),
        basal_isolation=lambda: {d: basal_isolation(d) for d in ("cpu", "cuda")},
        maturation_and_critical_period=maturation_and_critical_period,
    )
    report = dict(environment=dict(scope="Offline research on WSL2. RK3588 acceptance pending.",
                                  branch=command("git", "branch", "--show-current"),
                                  head=command("git", "rev-parse", "HEAD"),
                                  baseline=command("git", "rev-parse", "brain/exp-axiomnet-v3"),
                                  git_status=command("git", "-c", "core.quotepath=false", "status", "--short"),
                                  source_sha256=ng.source_hashes(), python=sys.version, torch=str(torch.__version__),
                                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), triton=triton.__version__,
                                  platform=platform.platform(), argv=sys.argv,
                                  command="bash 算法/脑区网络研究/runs/neurograph_v2/local.sh verify_ng",
                                  gpu_before=gpu_status()), gates={})
    for name, gate in verifications.items():
        if args.only is not None and name not in args.only:
            continue
        print(f"Running {name}", flush=True)
        try:
            report["gates"][name] = dict(status="passed", results=gate())
        except Exception:
            report["gates"][name] = dict(status="failed", error=traceback.format_exc())
            print(report["gates"][name]["error"], flush=True)
    report["environment"].update(peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                 gpu_after=gpu_status())
    ok = all(row["status"] == "passed" for row in report["gates"].values())
    report["status"] = "passed" if ok else "failed"
    if args.only is None:
        ng.write_json(OUTPUT, report)
        ng.write_json(RAW, raw)
    else:
        ng.write_json(ng.CACHE / ("partial_" + "_".join(args.only) + ".json"), report)
    print(f"NeuroGraph verification {report['status']}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
