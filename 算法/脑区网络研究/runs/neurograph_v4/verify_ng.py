"""Verify the locked offline v4 design on WSL2 N1X."""
import argparse
import json
from pathlib import Path
import platform
import resource
import struct
import sys
import tempfile
import traceback
from unittest.mock import patch

import numpy as np
import torch

import protocol_ng as ng
from common import trial_lock
from neurograph_model import NeuroGraphBackbone, normalized
from neurograph_v2 import verify_ng as gates
from neurograph_v3 import verify_ng as archive
from plasticity import SelfOrganizationController, measure


command = archive.command


def fixture(*args, **kwargs):
    return NeuroGraphBackbone(*args, **kwargs, cross_stream=ng.decision()["cross_stream"])


def integration():
    with patch.object(archive, "static_export", static_export):
        result = archive.integration()
    for task, allocation in result["tasks"].items():
        gates.check(allocation["inner"] % 8 == 0 and (
            allocation["width"], allocation["inner"], allocation["parameters"]
        ) == ng.configuration(task), f"{task} failed the locked allocation check")
    return result


def static_export():
    graph = fixture(24, 4, 32).eval()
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
    start = (12 + length + 63) // 64 * 64
    gates.check(magic == b"NGV4FP32" and manifest["topology"] == snapshot["topology"], "Static topology changed")
    gates.check(manifest["byte_order"] == "little" and not any(data[12 + length:start])
                and manifest["arrays"].keys() == snapshot["arrays"].keys(),
                "Static export header, array inventory or padding changed")
    end = start
    for name, info in manifest["arrays"].items():
        expected = snapshot["arrays"][name]
        offset = start + info["offset"]
        payload = expected["values"].tobytes()
        gates.check(offset == (end + 63) // 64 * 64 and not any(data[end:offset])
                    and info["dtype"] == expected["dtype"] and info["shape"] == expected["shape"]
                    and info["nbytes"] == len(payload) and data[offset:offset + len(payload)] == payload,
                    f"Static export bytes, shape or alignment mismatch for {name}")
        end = offset + len(payload)
    gates.check(end == len(data), "Unexpected bytes after the static export payload")
    gates.check(snapshot["arrays"]["edge_apical_mask"]["values"].reshape(7, 7)[1, 3] == 1,
                "Export omitted the one-tick edge")
    arrays = snapshot["arrays"]
    basal, cross, delayed, present = (arrays[name]["values"].reshape(7, 7) for name in (
        "edge_basal_mask", "edge_cross_stream_mask", "edge_apical_mask", "edge_mask"))
    gates.check(np.array_equal(present, basal + cross + delayed)
                and cross[2, 1] == graph.cross_stream and basal[2, 1] == (not graph.cross_stream),
                "Export did not encode disjoint edge compartments")
    gates.check(manifest["alignment"] == 64 and manifest["width"] == 24 and manifest["inner"] == 32
                and tuple(arrays["column_kind"]["values"]) == (1, 2, 1, 2, 1, 2)
                and tuple(arrays["schedule"]["values"]) == (0, 1, 2, 3, -1, -1),
                "Export is missing the fixed column-kind or execution schedule")
    gates.check(snapshot["macro_residual"] == ng.macro_residual_decision(),
                "Residual policy disagrees with the N1X macro-residual probe")
    return dict(bytes=len(data), arrays=len(snapshot["arrays"]), magic=magic.decode("ascii"),
                alignment=64, payload_offset=start, byte_exact=True, macro_residual=snapshot["macro_residual"],
                nonfinite_plasticity_diagnostics_preserved=True)


def salience_probe(device):
    torch.manual_seed(990)
    graph = fixture(24, 4, 32).to(device)
    x, cut = gates.inputs(device, batch=3, length=11)
    graph.set_edge(1, 1, 1., .7)
    graph.set_edge(1, 2, 1., -.4)
    graph.watch = True
    _, state = graph(x[:, :3])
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
        if graph.is_modulatory(src, dst):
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
        gates.check(reference > 0 and error <= reference * 1e-6, f"wrong salience {src}->{dst}")
        references[f"{src}->{dst}"] = dict(measured=observed[dst][src], reference=reference, abs_diff=error)
    return references


def routing_probe(device):
    graph = fixture(24, 4, 32, feedback=False).to(device).eval()
    d, n = 2, graph.n_max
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
        gates.check((p[0, :, d, 0] == 1).all() and (p[0, :, d, n] == 0).all()
                    and (p[1, :, d, 0] == 0).all() and (p[1, :, d, n] == 1).all(),
                    "Admitted routes did not achieve exact, context-dependent inhibition")
        before = graph(x[:1])[0]
        graph.freeze_sparse_inference()
        skipped = graph(x[:1])[0]
        graph.set_edge(0, d, 1., 1.)
        excitatory = graph(x[:1])[0]
        diff = gates.difference(before, skipped)
        sign_effect = gates.difference(before, excitatory)
        gates.check(diff == 0. and sign_effect > 0., "Edge skipping or signed efficacy changed semantics")
        gates.check(not graph.valid_edge(3, 1) and not graph.valid_edge(1, 1),
                    "NoFeedback allows a delayed edge")
        return dict(inhibited_weights=[p[0, 0, d, n].item(), p[1, 0, d, 0].item()],
                    sparse_max_abs=diff, signed_gain_change_max_abs=sign_effect)


def cross_stream_isolation(device):
    x, reset = gates.inputs(device, batch=2, length=13)
    src, dst = 1, 2
    results = {}
    for cross in (False, True):
        torch.manual_seed(7221)
        graph = NeuroGraphBackbone(24, 4, 48, feedback=False, cross_stream=cross).to(device)
        n = graph.n_max
        controller = SelfOrganizationController(graph)
        with torch.no_grad():
            graph.keys.zero_()
            graph.set_edge(n, dst, 1., .5)
            before = graph._routes(normalized(x), graph.plan(x.device))[..., dst, (0, n)]
            controller.sprout(src, dst, 1.)
            newborn = graph._routes(normalized(x), graph.plan(x.device))[..., dst, (0, n)]
            graph.set_edge(src, dst, 1., .7)  # Exercise the fully admitted endpoint.
            weights = graph._routes(normalized(x), graph.plan(x.device))
            after = weights[..., dst, (0, n)]
        gates.check(torch.equal(before, newborn), "A zero-admission sprout moved basal mass")
        difference = gates.difference(before, after)
        gates.check(difference == 0. if cross else difference > 0., "Basal isolation control failed")
        topology = graph.export_topology()
        bridge = next(e for e in topology["edges"] if (e["src"], e["dst"]) == (src, dst))
        gates.check(bridge["delay"] == 0 and all(not g["cyclic"] for g in topology["components"]),
                    "Forward bridge changed dependency timing or formed a cycle")
        if not cross:
            results["legacy_basal_max_abs"] = difference
            continue

        seen = {}
        visits = []

        def remember_input(_module, args):
            visits.append(args[0].size(1))
            seen["dst_input"] = args[0]

        def remember_source(_module, _args, pair):
            seen["src_out"] = normalized(pair[0])

        def remember_basal(_module, _args, pair):
            seen["basal_out"] = normalized(pair[0])

        handles = (graph.columns[dst].register_forward_pre_hook(remember_input),
                   graph.columns[src].register_forward_hook(remember_source),
                   graph.columns[0].register_forward_hook(remember_basal))
        try:
            with torch.no_grad(), patch.object(graph, "_cyclic", side_effect=AssertionError("Tick loop entered")):
                output, _ = graph(x, reset=reset)
        finally:
            for handle in handles:
                handle.remove()
        basal = seen["basal_out"] * weights[..., dst, 0, None] * graph.gain[dst, 0]
        basal = basal + normalized(x) * weights[..., dst, n, None] * graph.gain[dst, n]
        raw = seen["src_out"] * weights[..., dst, src, None] * graph.gain[dst, src]
        bridge_term = graph.apical_scale[dst].tanh() * (raw * (1 + raw.square().mean(-1, keepdim=True)).rsqrt())
        input_error = gates.difference(seen["dst_input"], basal + bridge_term)
        gates.check(input_error == 0. and float(bridge_term[reset].detach().abs().max()) > 0.,
                    "A reset cut erased the same-tick bridge or altered bounded modulation")
        gates.check(bridge["compartment"] == "modulatory_cross_stream" and visits == [x.size(1)]
                    and graph.cost()["feedback_scc_blocks"] == 0 and torch.isfinite(output).all(),
                    "Forward bridge did not execute as one sequence call")
        results.update(basal_max_abs=difference, same_tick_input_max_abs=input_error,
                       sequence_column_invocations=len(visits), sequence_ticks=x.size(1),
                       feedback_scc_blocks=0, edge=bridge, reset_count=int(reset.sum()))
    feedback_graph = NeuroGraphBackbone(24, 4, 48).to(device).eval()
    feedback_graph.load_state_dict(graph.state_dict())
    feedback_graph.set_edge(dst, src, 1., -.4)
    with torch.inference_mode():
        topology = feedback_graph.export_topology()
        gates.check(any(g["cyclic"] and g["slots"] == [src, dst] for g in topology["components"]),
                    "Return edge failed to form the fixture SCC")
        batch, _ = feedback_graph(x, reset=reset)
        parts, state = [], None
        for token, cut in zip(x.unbind(1), reset.unbind(1), strict=True):
            step, state = feedback_graph.step(token, state, cut)
            parts.append(step)
        parity = gates.difference(batch, torch.stack(parts, dim=1))
        gates.check(parity < 1e-4, "Same-tick bridge inside a feedback SCC broke step parity")
    results.update(scc_sequence_step_max_abs=parity, locked_routing_uses_h1=ng.decision()["cross_stream"])
    return results


def verify():
    def on_devices(gate):
        return lambda: {device: gate(device) for device in ("cpu", "cuda")}

    checks = dict(parity=on_devices(gates.parity), delta_backward=gates.delta_gradient,
                  handoffs=on_devices(archive.handoffs), basal_isolation=on_devices(gates.basal_isolation),
                  maturation_and_critical_period=archive.maturation_and_critical_period, memory_curve=gates.memory_curve,
                  salience=on_devices(salience_probe), routing=on_devices(routing_probe),
                  integration=integration, checkpoint_resume=gates.checkpoint_resume, cpu_timing=archive.timing_cpu,
                  gpu_timing=gates.timing_gpu, parity_smoke=lambda: gates.smoke("Parity"),
                  mqar_smoke=lambda: gates.smoke("MQAR-256"),
                  cross_stream_isolation=on_devices(cross_stream_isolation))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=checks, nargs="+")
    args = parser.parse_args()
    selected = ng.decision()
    host = ng.hardware()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = dict(status="running", locked_configuration=selected, environment=dict(
        scope="Offline WSL2 N1X. RK3588 measurements and acceptance are pending.", hardware=host,
        gpu_identity=ng.gpu_identity(),
        branch=command("git", "branch", "--show-current"), head=command("git", "rev-parse", "HEAD"),
        source_sha256=ng.verification_hashes(), python=sys.version, platform=platform.platform(),
        gpu_before=ng.gpu_sample(), start_utc=ng.utc(), argv=sys.argv), gates={})
    output = ng.HERE / "verification.json" if args.only is None else ng.CACHE / "verification_partial.json"
    ng.write_json(output, report)
    for name in args.only or checks:
        print(f"Running {name}", flush=True)
        try:
            with (patch.object(gates, "NeuroGraphBackbone", fixture),
                  patch.object(archive, "NeuroGraphBackbone", fixture)):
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


def main():
    with trial_lock(ng.CACHE / "gpu_cell"):
        return verify()


if __name__ == "__main__":
    sys.exit(main())
