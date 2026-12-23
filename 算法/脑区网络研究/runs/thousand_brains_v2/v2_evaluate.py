"""Run paired scoring and clean/fault sensor probes for TBNet-v2."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import public_benchmark as public
from clean_evaluate import calibration as saved_guard, check_scores, load_policy, trajectory
from clean_guard import DROPOUT, HOLD, NONFINITE, SPIKE
from clean_run import CLEAN, configure
from clean_tour import Evaluator as SavedEvaluator
from v2_eval import Evaluator
from v2_guard import BypassGuard, fit_continuity
from v2_run import BUDGETS, EPISODES, FIXED, RAW, SEEDS, V2, case_path, load, read, require_pilots, sha, verify_reference


MAMBA, TRANSFORMER = "MambaSSM", "CausalTransformer"
GUARDED = (V2, CLEAN, MAMBA, TRANSFORMER)
SENSORS = ("cart", "lunar")
EXPLORATION = range(94_000_000, 94_000_256)
REFERENCE_PROBES = range(92_000_000, 92_000_016)


def guard(task):
    data = read(RAW / f"guard-{task}.json")
    return BypassGuard(saved_guard(task), data["continuity"])


def calibrate(task):
    info = dict(continuity=None, seeds=[])
    if task == "lunar":
        env = public.make_env(task)
        encoding = public.Observation(env.observation_space)
        try:
            tracks = [trajectory(env, encoding, s, random_offset=29) for s in EXPLORATION]
        finally:
            env.close()
        info = dict(continuity=fit_continuity(tracks, saved_guard(task)), seeds=list(EXPLORATION))
    public.write_json(RAW / f"guard-{task}.json", info)


def case(task, seed, family):
    dest = case_path(task, seed, family)
    if (dest / "evaluation.json").exists():
        return
    if family in (V2, FIXED):
        model, saved = load(task, seed, family)
        assert saved["updates"] == BUDGETS[task] and saved["seed"] == seed
        result = dict(seed=seed, updates=saved["updates"], cost=model.cost(),
                      checkpoint_sha256=sha(dest / "checkpoint.pt"),
                      nominal=public.evaluate(task, model, seed, EPISODES), events=saved["events"],
                      training=[{k: r[k] for k in ("update", "steps", "mean", "columns", "edges", "edge_fraction",
                                                    "routed_columns", "effective_macs", "value_mse")}
                                for r in saved["curves"]])
        if task in SENSORS and family == V2:
            result["fault"] = public.evaluate(task, model, seed, EPISODES, corrupt=True)
    else:
        model = load_policy(task, seed, family)
        source = (public.path_for(task, family, seed) if family != CLEAN
                  else RAW.parent / "thousand_brains_clean_v1" / f"{task}-{family}-s{seed}")
        result = dict(seed=seed, checkpoint_sha256=sha(source / "checkpoint.pt"))
    if task in SENSORS and family in GUARDED:
        evaluator = Evaluator if family == V2 else SavedEvaluator
        for flag, key in ((False, "guard_nominal"), (True, "guard_fault")):
            result[key] = public.evaluate(task, model, seed, EPISODES, corrupt=flag,
                                          evaluator=evaluator(model, guard=guard(task)))
    for name in ("nominal", "fault", "guard_nominal", "guard_fault"):
        if name in result:
            check_scores(result[name], seed)
    public.write_json(dest / "evaluation.json", result)
    print(task, family, seed, {key: round(result[key]["mean"], 4) for key in
                               ("nominal", "fault", "guard_nominal", "guard_fault") if key in result}, flush=True)


def probe(task, tracks, faults=True):
    sample = tracks[0][1][0]
    env = public.make_env(task)
    encoding = public.Observation(env.observation_space)
    env.close()
    total = 0
    distortion = np.zeros((3, len(sample)))
    bits = np.zeros(len(sample), dtype=np.int64)
    flags = np.zeros((2, 4, len(sample)), dtype=np.int64)
    for seed, track in tracks:
        clean, corrupt = guard(task), guard(task)
        fault = public.Faults(task, encoding, seed + 7)
        for j, x in enumerate(track):
            reset = np.array([j == 0])
            untouched, changed = clean.step(x[None], reset)
            noisy = fault(x) if faults else x
            repaired, evidence = corrupt.step(noisy[None], reset)
            distortion += (np.stack((untouched[0], noisy, repaired[0])).astype(np.float64) - x)**2
            bits += untouched[0].view(np.uint32) != x.view(np.uint32)
            for k, mask in enumerate((NONFINITE, SPIKE, DROPOUT, HOLD)):
                flags[0, k] += (changed[0] & mask) != 0
                flags[1, k] += (evidence[0] & mask) != 0
            total += 1
    return dict(episodes=len(tracks), samples=total, channel_rmse=np.sqrt(distortion / total).tolist(),
                overall_rmse=np.sqrt(distortion.mean(1) / total).tolist(), bit_changes=bits.tolist(),
                nominal_flags=flags[0].tolist(), fault_flags=flags[1].tolist(),
                labels=["guard_nominal", "raw_fault", "guard_fault"])


def audit(task, reference_only=False):
    env = public.make_env(task)
    encoding = public.Observation(env.observation_space)
    try:
        random = [(s, trajectory(env, encoding, s, random_offset=11)) for s in REFERENCE_PROBES]
        cases = {}
        if not reference_only:
            for family in (V2, CLEAN):
                cases[family] = []
                for seed in SEEDS:
                    model = load(task, seed)[0] if family == V2 else load_policy(task, seed, family)
                    tracks = [(s, trajectory(env, encoding, s, model)) for s in
                              range(90_000_000 + 10_000 * seed, 90_000_000 + 10_000 * seed + EPISODES)]
                    cases[family].append(probe(task, tracks, faults=False))
    finally:
        env.close()
    public.write_json(RAW / f"sensor-{task}.json", dict(reference_probe=probe(task, random), held_out_nominal=cases))


def job(params):
    fn, *args = params
    fn(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    configure()
    verify_reference()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(job, [(calibrate, task) for task in SENSORS]))
        if args.reference_only:
            list(pool.map(job, [(audit, task, True) for task in SENSORS]))
            return
        require_pilots()
        jobs = [(case, task, s, V2) for task in public.TASKS for s in SEEDS]
        jobs += [(case, "lunar", s, FIXED) for s in SEEDS]
        jobs += [(case, task, s, family) for task in SENSORS for family in GUARDED[1:] for s in SEEDS]
        jobs += [(audit, task) for task in SENSORS]
        list(pool.map(job, jobs))


if __name__ == "__main__":
    main()
