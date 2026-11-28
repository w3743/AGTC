"""Run formal paired scoring and the held-out identity audit."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import public_benchmark as public
from clean_evaluate import check_scores, trajectory
from clean_run import configure
from v2_evaluate import REFERENCE_PROBES, guard, probe
from v2_report import compact_training
from v25_eval import Evaluator, flight
from v25_run import BUDGETS, EPISODES, FIXED, RAW, SEEDS, V2, case_path, load, sha, verify_reference


def case(task, seed, family):
    dest = case_path(task, seed, family)
    output = dest / "evaluation.json"
    if output.exists():
        return
    model, saved = load(task, seed, family)
    assert saved["updates"] == BUDGETS[task] and saved["seed"] == seed
    row = dict(seed=seed, updates=saved["updates"], cost=model.cost(),
               checkpoint_sha256=sha(dest / "checkpoint.pt"), events=saved["events"],
               training=saved["curves"])
    if task == "lunar":
        evaluator = Evaluator(model)
        row["nominal"] = flight(model, seed, evaluator=evaluator, episodes=EPISODES)
        row["held_out_policy_macs"] = evaluator.cost()
    else:
        row["nominal"] = public.evaluate(task, model, seed, EPISODES)
    if family == V2 and task in ("lunar", "cart"):
        row["fault"] = public.evaluate(task, model, seed, EPISODES, corrupt=True)
        for corrupt, key in ((False, "guard_nominal"), (True, "guard_fault")):
            row[key] = public.evaluate(task, model, seed, EPISODES, corrupt=corrupt,
                                       evaluator=Evaluator(model, guard=guard(task)))
        if task == "lunar":
            assert row["nominal"]["returns"] == row["guard_nominal"]["returns"]
    metrics = ("nominal", "fault", "guard_nominal", "guard_fault")
    for key in metrics:
        if key in row:
            check_scores(row[key], seed)
    compact_training(row)
    public.write_json(output, row)
    print(task, family, seed, {k: round(row[k]["mean"], 4) for k in metrics if k in row}, flush=True)


def audit(task):
    env = public.make_env(task)
    encoding = public.Observation(env.observation_space)
    try:
        random = [(s, trajectory(env, encoding, s, random_offset=11)) for s in REFERENCE_PROBES]
        nominal = []
        for seed in SEEDS:
            model, _ = load(task, seed)
            start = 90_000_000 + 10_000 * seed
            tracks = [(s, trajectory(env, encoding, s, model)) for s in range(start, start + EPISODES)]
            nominal.append(probe(task, tracks, faults=False))
    finally:
        env.close()
    public.write_json(RAW / f"sensor-{task}.json", dict(reference_probe=probe(task, random),
                      held_out_nominal=nominal))


def job(params):
    fn, *args = params
    fn(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    configure()
    verify_reference()
    jobs = [(case, task, seed, V2) for task in public.TASKS for seed in SEEDS]
    jobs += [(case, "lunar", seed, FIXED) for seed in SEEDS]
    jobs += [(audit, task) for task in ("lunar", "cart")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(job, jobs))


if __name__ == "__main__":
    main()
