"""Test the macro residual with the unchanged Stage A model and recipes."""
import fcntl
from pathlib import Path
from unittest.mock import patch

import diagnose_v2_factors as stage_a
import triton


ng = stage_a.ng
CACHE = stage_a.CACHE.parent / "macro_residual" / stage_a.V3.digest(Path(__file__))[:16]
PROBES = (stage_a.L_STD, stage_a.M_DUAL)
execute = ng.NeuroGraphBackbone._execute


def with_residual(graph, x, state, reset):
    # Match Stage A's seed OUT gains of 1.0 in both arms.
    readout, next_state = execute(graph, x, state, reset)
    return x + readout, next_state


def run(probe, report, provenance, hardware):
    path = CACHE / probe.name
    result_file = path / "result.json"
    stamp = path / "sources.json"
    control = report["probes"][probe.name]
    if control["status"] != "complete" or control["probe"]["width"] != probe.width:
        raise RuntimeError(f"Missing matched Stage A control for {probe.name}")
    control_path = stage_a.ROOT / control["artifacts"]["result.json"]
    expected = dict(provenance=provenance, hardware=hardware, control=probe.name,
                    control_sha256=stage_a.V3.digest(control_path), macro_residual=True, out_gain=1.0)
    if stamp.exists() and stage_a.read(stamp) != expected:
        raise RuntimeError(f"Stale macro-residual checkpoint at {path}")
    ng.write_json(stamp, expected)
    if result_file.exists():
        result = stage_a.read(result_file)
        if any(result.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"Stale macro-residual result at {path}")
        return result
    started = stage_a.archived.utc()
    print(f"{started} START macro residual {probe.task}", flush=True)
    before = stage_a.archived.gpu_sample()
    cell = stage_a.DiagnosticCell(probe.task, probe.family, 0, probe.lr, "full", path, probe=probe)
    recipe = ng.run_lunar if probe.task == stage_a.LUNAR else ng.run_public
    with (patch.object(ng, "SelfOrganizationController", stage_a.controller_class(probe)),
          patch.object(ng.NeuroGraphBackbone, "_execute", with_residual)):
        result = recipe(cell)
    result.update(expected, task=probe.task, family=probe.family, seed=0, lr=probe.lr,
                  start_utc=started, end_utc=stage_a.archived.utc(), gpu_before=before,
                  gpu_after=stage_a.archived.gpu_sample())
    ng.write_json(result_file, result)
    return result


def main():
    report = stage_a.read(stage_a.REPORT)
    provenance = dict(stage_a.identity())
    provenance["source_sha256"] = dict(provenance["source_sha256"])
    script = Path(__file__)
    for path in (script, script.with_name("benchmark_local.sh")):
        provenance["source_sha256"][stage_a.relative(path)] = stage_a.V3.digest(path)
    hardware = dict(gpu_name=provenance["gpu"], os=provenance["platform"],
                    torch=provenance["torch"], triton=triton.__version__)
    stage_a.torch.backends.cudnn.allow_tf32 = True
    trials = {}
    with (stage_a.CACHE / "serial.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage_a.wait_for_gpu()
        for probe in PROBES:
            result = run(probe, report, provenance, hardware)
            regime = stage_a.REGIME[probe.task]
            metric = "return" if probe.task == stage_a.LUNAR else "accuracy"
            control = report["probes"][probe.name]
            old = control["test"][regime][metric]
            new = result["test"][regime][metric]
            trials[probe.task] = dict(regime=regime, metric=metric, control=control["probe"],
                                      residual_off=old, residual_on=new, delta=new - old,
                                      control_result=control["artifacts"]["result.json"],
                                      residual_result=stage_a.relative(CACHE / probe.name / "result.json"))
            print(f"{probe.task} {regime} {metric}: {old:.8f} -> {new:.8f}", flush=True)
            report["macro_residual_check"] = dict(status="running", seed=0, out_gain=1.0,
                                                  hardware=hardware, trials=trials)
            ng.write_json(stage_a.REPORT, report)
        mqar_min = .95
        adopt = trials[stage_a.LUNAR]["delta"] > 0 and trials[stage_a.MQAR]["residual_on"] >= mqar_min
        report["macro_residual_check"].update(status="complete", adopt_macro_residual=adopt,
                                             rule="Improve Lunar nominal mean return and reach MQAR L256 accuracy >= 0.95",
                                             mqar_accuracy_min=mqar_min)
        ng.write_json(stage_a.REPORT, report)
        print(f"Macro residual selected: {adopt}", flush=True)


if __name__ == "__main__":
    main()
