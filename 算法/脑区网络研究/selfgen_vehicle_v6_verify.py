"""Check the final deliverable matrix independently of scientific acceptance targets."""
import json
import platform
import subprocess

from PIL import Image

from selfgen_vehicle_v5_study import sha256
from selfgen_vehicle_v6_models import MODELS
from selfgen_vehicle_v6_study import A_CASES, B_CASES, RUN, SEEDS, file, save

ROOT=RUN.parent.parent
REGIMES=("nominal","rule","fault")
STAGES=("phase1","rule","fault","sequential_rule_then_fault")


def load(filename):
    return json.loads((RUN/filename).read_text(encoding="utf-8"))


def verify():
    manifest={
        "scope":"WSL2 N1X offline training and ARM64 native model-step benchmark",
        "platform":platform.platform(),
        "sources":{p.name:sha256(p) for p in sorted(ROOT.glob("selfgen_vehicle_v6_*")) if p.is_file()},
        "reference_sources":{name:sha256(ROOT/name) for name in (
            "selfgen_vehicle_v5_env.py","selfgen_vehicle_v5_models.py","selfgen_vehicle_v5_control.py",
            "selfgen_vehicle_v5_study.py","selfgen_vehicle_model.py","selfgen_vehicle_bench.cpp")},
        "gpu":subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version",
                                       "--format=csv"],text=True).strip(),
        "checkpoints":{},
    }
    errors=[]
    gates={name:load(f"{name}_gate.json")["passed"] for name in ("unit","geometry","smoke")}
    if not all(gates.values()):
        errors.append(f"Prerequisite gate failure {gates}")
    topology=load("topology_audit.json")
    if {(v["suite"],v["seed"]) for v in topology}!={(s,i) for s in ("a","b") for i in SEEDS}:
        errors.append("Missing topology audit")
    native=load("native_sequential_rule_then_fault.json")
    if native["source_sha256"]!=sha256(ROOT/"selfgen_vehicle_v6_bench.cpp"):
        errors.append("Native source hash")
    parity=[]
    latency=[]
    for suite,cases in (("a",A_CASES),("b",B_CASES)):
        for name in MODELS:
            for seed in SEEDS:
                key=f"{suite}_{name}_s{seed}"
                ckpt=file(suite,name,seed)
                nominal=load(f"{key}_phase1.json")
                if set(nominal["cases"])!=set(cases) or nominal["sha256"]!=sha256(ckpt):
                    errors.append(f"{key} nominal inventory")
                for case in nominal["cases"].values():
                    if case["counts"]["n"]!=512 or len(case["safe"])!=512:
                        errors.append(f"{key} nominal sample count")
                adapt=load(f"{key}_adaptation.json")
                for stage in STAGES:
                    for regime in REGIMES:
                        if adapt[stage][regime]["counts"]["n"]!=256:
                            errors.append(f"{key} {stage} {regime} count")
                    if stage!="phase1":
                        entry=adapt[stage]["training"]
                        if entry["updates"]!=24 or entry["old_replay_batches"]!=0:
                            errors.append(f"{key} {stage} replay / update count")
                        expected = file(suite,name,seed,"rule" if stage==STAGES[-1] else "phase1")
                        if entry["source_sha256"]!=sha256(expected):
                            errors.append(f"{key} {stage} checkpoint lineage")
                sequential=file(suite,name,seed,STAGES[-1])
                candidate=sha256(sequential)
                manifest["checkpoints"][key]={"nominal":nominal["sha256"],"sequential":candidate}
                if candidate!=adapt[STAGES[-1]]["checkpoint_sha256"]:
                    errors.append(f"{key} sequential hash")
                if key not in native["models"]:
                    errors.append(f"{key} missing native result")
                    continue
                benchmark=native["models"][key]
                if benchmark["checkpoint_sha256"]!=candidate or set(benchmark["rows"])!=set(REGIMES):
                    errors.append(f"{key} native lineage")
                exported=RUN/"native"/f"{key}_sequential_rule_then_fault"
                if benchmark["weights_sha256"]!=sha256(exported/"weights.bin"):
                    errors.append(f"{key} native export hash")
                for regime,value in benchmark["rows"].items():
                    if value["input_sha256"]!=sha256(exported/f"{regime}_observations.bin"):
                        errors.append(f"{key} {regime} native trace hash")
                    if not value["parity_pass"]:
                        parity.append({"model":key,"regime":regime,"max_abs_error":value["max_abs_error"]})
                    if value["p50_step_us"]>10.5 and name==MODELS[0]:
                        latency.append({"model":key,"regime":regime,"p50_us":value["p50_step_us"]})
    for artifact in ("README.md","selfgen_vehicle_v6_final_results.png","diagnosis_v5_fault.json"):
        if not (RUN/artifact).is_file() or (RUN/artifact).stat().st_size==0:
            errors.append(f"Missing {artifact}")
    summary_figure=RUN/"selfgen_vehicle_v6_final_results.png"
    if summary_figure.exists():
        with Image.open(summary_figure) as image:
            if image.width<1800 or image.height<1000:
                errors.append(f"Unexpected summary figure size {image.size}")
            image.verify()
    manifest["inventory_pass"]=not errors
    save(RUN/"manifest.json",manifest)
    save(RUN/"verification.json",dict(inventory_pass=not errors,gate_results=gates,errors=errors,
                                       strict_fp32_failures=parity,latency_target_failures=latency))
    print("Inventory", "PASS" if not errors else "FAIL", "strict parity failures",len(parity),
          "DevGrow latency failures",len(latency),flush=True)
    return not errors


if __name__=="__main__" and not verify():
    raise SystemExit(2)

