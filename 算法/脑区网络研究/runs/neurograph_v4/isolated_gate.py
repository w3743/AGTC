"""Compare the v3 routing and budget controls against the candidate changes on N1X."""
import argparse
import subprocess
import sys

import protocol_ng as ng
from common import trial_lock


H1 = (("H1_a4_s0", "A4", ng.SELF, 0, .003),
      ("H1_mqar_nofb_s0", "MQAR-256", ng.NO_FEEDBACK, 0, .001),
      ("H1_mqar_selforg_s1", "MQAR-256", ng.SELF, 1, .001),
      ("H1_lunar_selforg_s0", ng.v3.LUNAR, ng.SELF, 0, .0003))
H2 = (("A4", .003), (ng.v3.LUNAR, .0003), ("MQAR-256", .001))
H2_RULES = ("min_1p5", "min_1p25", "fallback_1p1")
CRITERIA = {
    "H1": {name: -.02 if task == "A4" else 0.0 for name, task, *_ in H1},
    "H2": {
        "minimum_A4_gain_with_H1": .05,
        "maximum_MQAR_loss_with_H1_when_control_is_finite": .02,
        "require_finite_scores_on_all_three_treatments": True,
        "ranking": ("Prefer candidates that improve all three matched legacy baselines. "
                    "Then maximize the smallest joint gain, treating 100 Lunar return points as "
                    "one accuracy fraction. Break ties by mean normalized gain, then listed rule order."),
        "lunar_return_scale": 100.0,
        "rule_order": H2_RULES,
    },
}


def matrix():
    return {task: {rule: ng.allocation(task, rule) for rule in ng.RULES} for task in ng.TASKS}


def cell(task, family, seed, lr, rule, cross, allocations):
    shape = allocations[task][rule]
    arm = f"w{shape[0]}-i{shape[1]}-{'modulatory' if cross else 'v3'}"
    path = ng.CACHE / "isolation" / task / family / f"s{seed}-{lr:g}" / arm
    return ng.Cell(task, family, seed, lr, "full", path, override=shape,
                   cross_stream=cross, probe=arm, legacy=not cross)


def metric(row):
    task = row["task"]
    if task == ng.v3.LUNAR:
        return row["test"]["nominal"]["return"]
    return row["test"]["L128" if task == "A4" else "L256"]["accuracy"]


def evidence(row, path):
    result = path / "result.json"
    return dict(row, status="complete", primary_score=metric(row),
                raw_result=result.relative_to(ng.ROOT).as_posix(), raw_result_sha256=ng.v3.digest(result))


def numerical_failure(arm):
    path = arm.path / "numerical_failure.json"
    if not path.is_file():
        return None
    row = ng.v3.read(path)
    expected = ng.spec(arm)
    expected.pop("source_sha256")
    if (row["status"] != "numerical_failure" or row["primary_score"] is not None
            or not ng.compatible_isolation_sources(row["source_sha256"])
            or row["hardware"] != ng.hardware()
            or any(row.get(key) != value for key, value in expected.items())
            or row["checkpoint_sha256"] != ng.v3.digest(arm.path / "resume.pt")):
        raise RuntimeError(f"Invalid numerical failure evidence for {arm.path}")
    for evidence in row["logs"]:
        if evidence["sha256"] != ng.v3.digest(ng.ROOT / evidence["path"]):
            raise RuntimeError(f"Numerical failure log changed for {arm.path}")
    return dict(row, raw_result=path.relative_to(ng.ROOT).as_posix(), raw_result_sha256=ng.v3.digest(path))


def run_pair(report, group, name, control, treatment, *, cached_only=False):
    comparisons = report[group]
    entry = {}
    for label, arm in (("control", control), ("treatment", treatment)):
        row = ng.record(arm)
        failure = numerical_failure(arm) if row is None else None
        if failure is not None:
            entry[label] = failure
        elif row is None and not cached_only:
            arm.path.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-u", __file__, "--worker", arm.task, arm.family, str(arm.seed),
                       str(arm.lr), *(str(value) for value in arm.override), str(int(arm.cross_stream))]
            with (arm.path / "terminal.log").open("a", encoding="utf-8", buffering=1) as log:
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      encoding="utf-8", errors="replace", bufsize=1) as worker:
                    for line in worker.stdout:
                        log.write(line)
                        print(line, end="", flush=True)
                    if worker.wait():
                        raise RuntimeError(f"Isolated cell failed: {arm.path}")
            row = ng.record(arm)
            if row is None:
                raise RuntimeError(f"Isolated cell did not record a result: {arm.path}")
        if row is not None:
            entry[label] = evidence(row, arm.path)
        if entry:
            comparisons[name] = entry
        if not cached_only:
            ng.write_json(ng.GATE, report)
    if len(entry) == 2:
        if entry["control"]["hardware"] != entry["treatment"]["hardware"]:
            raise RuntimeError(f"Matched device provenance differs for {name}")
        scores = [entry[arm]["primary_score"] for arm in ("control", "treatment")]
        entry["effect"] = None if None in scores else scores[1] - scores[0]
        if not cached_only:
            ng.write_json(ng.GATE, report)
    return entry.get("effect")


def run_h2(report, rule, cross, allocations, *, cached_only=False):
    pairs = {}
    for task, lr in H2:
        control = cell(task, ng.SELF, 0, lr, "v3", cross, allocations)
        treatment = cell(task, ng.SELF, 0, lr, rule, cross, allocations)
        key = f"{rule}/{task}/cross={cross}"
        run_pair(report, "H2", key, control, treatment, cached_only=cached_only)
        pairs[task] = report["H2"].get(key)
    return pairs


def evaluate_h2(pairs, legacy):
    effects = {task: pair["effect"] for task, pair in pairs.items()}
    scores = {task: pair["treatment"]["primary_score"] for task, pair in pairs.items()}
    joint = {task: None if None in (score, legacy[task]) else score - legacy[task]
             for task, score in scores.items()}
    mqar = effects["MQAR-256"]
    checks = {
        "all_treatments_completed": all(score is not None for score in scores.values()),
        "A4_gain_with_H1": effects["A4"] is not None and effects["A4"] >= CRITERIA["H2"]["minimum_A4_gain_with_H1"],
        "MQAR_loss_with_H1": None if mqar is None else mqar >= -CRITERIA["H2"]["maximum_MQAR_loss_with_H1_when_control_is_finite"],
    }
    # An unavailable H1 control cannot measure an H2-only effect. Keep it
    # null and rank stable combinations using the matched legacy control.
    comparable = all(effect is not None for effect in joint.values())
    normalized = [effect / (CRITERIA["H2"]["lunar_return_scale"] if task == ng.v3.LUNAR else 1)
                  for task, effect in joint.items()] if comparable else []
    return dict(effects=effects, treatment_scores=scores, joint_effect_vs_legacy=joint,
                improvement_on_all_legacy_controls=comparable and all(effect > 0 for effect in joint.values()),
                smallest_normalized_joint_gain=min(normalized) if normalized else None,
                mean_normalized_joint_gain=sum(normalized) / len(normalized) if normalized else None,
                criteria_passed=checks,
                eligible=comparable and all(value is not False for value in checks.values()))


def study(allocations):
    report = dict(status="running", H1={}, H2={}, criteria=CRITERIA, allocation_matrix=allocations,
                  source_sha256=ng.isolation_hashes(), hardware=ng.hardware(),
                  gpu_identity=ng.gpu_identity(),
                  primary_metrics={"A4": "L128 accuracy", "MQAR-256": "L256 accuracy",
                                   ng.v3.LUNAR: "nominal mean return"},
                  scope="Matched offline full-budget Seed 0 probes and an N1X MQAR Seed 1 replication.",
                  start_utc=ng.utc())
    if ng.GATE.is_file():
        saved = ng.v3.read(ng.GATE)
        if not ng.compatible_isolation_sources(saved["source_sha256"]):
            raise RuntimeError("Isolated evidence has different sources")
        if saved["status"] == "complete":
            ng.decision()
            return
    try:
        for rule, cross in (("min_1p5", False), *((rule, True) for rule in H2_RULES)):
            run_h2(report, rule, cross, allocations, cached_only=True)
        effects = {}
        for name, task, family, seed, lr in H1:
            control = cell(task, family, seed, lr, "v3", False, allocations)
            treatment = cell(task, family, seed, lr, "v3", True, allocations)
            effects[name] = run_pair(report, "H1", name, control, treatment)
        h1_checks = {
            name: effect is not None and (effect >= CRITERIA["H1"][name] if name == "H1_a4_s0" else effect > 0)
            for name, effect in effects.items()
        }
        adopt = all(h1_checks.values())
        report["H1_decision"] = dict(adopt=adopt, criteria_passed=h1_checks, effects=effects)
        ng.write_json(ng.GATE, report)
        if not adopt:
            raise RuntimeError("The matched H1 probes failed the routing adoption criteria")

        # Finish the previously started legacy comparison and use its
        # seed-matched controls for the joint H1+H2 effects.
        legacy_pairs = run_h2(report, "min_1p5", False, allocations)
        legacy = {task: pair["control"]["primary_score"] for task, pair in legacy_pairs.items()}
        candidates = {}
        for rule in H2_RULES:
            candidates[rule] = evaluate_h2(run_h2(report, rule, True, allocations), legacy)
            report["H2_decision"] = dict(candidates=candidates, legacy_primary_scores=legacy)
            ng.write_json(ng.GATE, report)
        eligible = [rule for rule in H2_RULES if candidates[rule]["eligible"]]
        if not eligible:
            raise RuntimeError("No complete universal H1+H2 configuration satisfies the recorded criteria")
        selected = max(eligible, key=lambda rule: (candidates[rule]["improvement_on_all_legacy_controls"],
                                                  candidates[rule]["smallest_normalized_joint_gain"],
                                                  candidates[rule]["mean_normalized_joint_gain"]))
        report["H2_decision"]["selected"] = selected
        report["decision"] = dict(cross_stream=True, allocation_rule=selected,
                                  allocations={task: choices[selected] for task, choices in allocations.items()})
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", end_utc=ng.utc())
        ng.write_json(ng.GATE, report)
        raise
    report.update(status="complete", end_utc=ng.utc())
    ng.write_json(ng.GATE, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocations-only", action="store_true")
    parser.add_argument("--worker", nargs=8, help=argparse.SUPPRESS)
    args = parser.parse_args()
    ng.environment()
    if args.worker:
        task, family, seed, lr, width, inner, parameters, cross = args.worker
        shape = tuple(map(int, (width, inner, parameters)))
        worker = cell(task, family, int(seed), float(lr), "worker", bool(int(cross)),
                      {task: {"worker": shape}})
        ng.run(worker)
        return
    allocations = matrix()
    for task, choices in allocations.items():
        print(f"{task}: {choices}", flush=True)
    if not args.allocations_only:
        with trial_lock(ng.CACHE / "isolated-gate"):
            study(allocations)


if __name__ == "__main__":
    main()
