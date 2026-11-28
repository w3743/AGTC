"""Held-out raw and common-guard scoring, plus paired sensor-only input probes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import torch

import public_benchmark as public
from clean_guard import BypassGuard, Calibration, DROPOUT, HOLD, NONFINITE, SPIKE, fit
from clean_run import (BUDGETS, CLEAN, EPISODES, FIXED, RAW, SEEDS, case_path, configure,
                       load, sha, verify_reference)
from clean_tour import Evaluator


GUARDED = (CLEAN, "CausalTransformer", "MambaSSM")
SENSOR_TASKS = ("cart", "lunar")
CALIBRATION_EPISODES = 3
CALIBRATION_BASE = 93_000_000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def calibration(task):
    return Calibration.restore(read(RAW / f"guard-{task}.json")["calibration"])


def load_policy(task, seed, family):
    if family in (CLEAN, FIXED):
        return load(task, seed, family)[0]
    check = read(public.ROOT / "benchmark_summary.json")["tasks"][task]["models"][family]["trials"][seed]
    assert check["seed"] == seed
    assert sha(public.path_for(task, family, seed) / "checkpoint.pt") == check["checkpoint_sha256"]
    return public.load(task, family, seed)[0]


@torch.inference_mode()
def trajectory(env, encoding, seed, policy=None, random_offset=131071):
    rng = np.random.default_rng(seed + random_offset)
    if policy is not None:
        uniforms = rng.random(1001, dtype=np.float32)
        state = policy.initial(1, "cpu")
    obs, _ = env.reset(seed=seed)
    result = []
    for step in range(1001):
        raw = encoding(obs)
        result.append(raw.copy())
        if policy is None:
            action = int(rng.integers(env.action_space.n))
        else:
            logits, _, state = policy(torch.from_numpy(raw)[None, None], torch.tensor([[step == 0]]), state)
            p = logits[0, 0].softmax(-1).numpy().cumsum()
            action = min(int((uniforms[step] > p).sum()), len(p) - 1)
        obs, _, terminal, truncated, _ = env.step(action)
        if terminal or truncated:
            return np.stack(result)
    raise RuntimeError("Episode exceeded the reference evaluator horizon")


def calibrate(task):
    env = public.make_env(task)
    encoding = public.Observation(env.observation_space)
    collected, metadata = [], []
    try:
        for family in GUARDED:
            for seed in SEEDS:
                policy = load_policy(task, seed, family)
                for episode in range(CALIBRATION_EPISODES):
                    pilot = CALIBRATION_BASE + 10_000 * seed + episode
                    track = trajectory(env, encoding, pilot, policy)
                    collected.append(track)
                    metadata.append(dict(family=family, policy_seed=seed, env_seed=pilot, steps=len(track)))
    finally:
        env.close()
    result = fit(collected, encoding.continuous)
    public.write_json(RAW / f"guard-{task}.json", dict(calibration=result.export(), pilot=metadata))
    return result


def check_scores(score, seed):
    ids = [90_000_000 + 10_000 * seed + e for e in range(EPISODES)]
    assert score["seeds"] == ids and len(score["returns"]) == len(ids)


def case(task, seed, family):
    policy = load_policy(task, seed, family)
    dest = case_path(task, seed, family)
    dest.mkdir(parents=True, exist_ok=True)
    if family in (CLEAN, FIXED):
        policy, saved = load(task, seed, family)
        assert saved["updates"] == BUDGETS[task] and saved["seed"] == seed
        result = dict(seed=seed, updates=saved["updates"], cost=policy.cost(),
                      checkpoint_sha256=sha(dest / "checkpoint.pt"),
                      nominal=public.evaluate(task, policy, seed, EPISODES))
        if task in SENSOR_TASKS:
            result["fault"] = public.evaluate(task, policy, seed, EPISODES, corrupt=True)
    else:
        result = dict(seed=seed, checkpoint_sha256=sha(public.path_for(task, family, seed) / "checkpoint.pt"))
    if task in SENSOR_TASKS and family in GUARDED:
        frozen = calibration(task)
        if family == CLEAN:
            result["guard_nominal"] = public.evaluate(task, policy, seed, EPISODES,
                                                      evaluator=Evaluator(policy, guard=BypassGuard(frozen)))
        result["guard_fault"] = public.evaluate(task, policy, seed, EPISODES, corrupt=True,
                                                evaluator=Evaluator(policy, guard=BypassGuard(frozen)))
    for name in ("nominal", "fault", "guard_nominal", "guard_fault"):
        if name in result:
            check_scores(result[name], seed)
    public.write_json(dest / "evaluation.json", result)
    print(task, family, seed, {name: round(result[name]["mean"], 4) for name in result if name in
                              ("nominal", "fault", "guard_nominal", "guard_fault")}, flush=True)


def probe(task, tracks, frozen, fault_enabled=True):
    env = public.make_env(task)
    encoding = public.Observation(env.observation_space)
    env.close()
    count = 0
    distortion = np.zeros((3, len(frozen.continuous)), dtype=np.float64)
    bits = np.zeros_like(frozen.continuous, dtype=np.int64)
    nominal_flags, fault_flags = (np.zeros((4, len(bits)), dtype=np.int64) for _ in range(2))
    for seed, track in tracks:
        guard, repair = BypassGuard(frozen), BypassGuard(frozen)
        faults = public.Faults(task, encoding, seed + 7)
        for step, raw in enumerate(track):
            reset = np.array([step == 0])
            bypass, reason = guard.step(raw[None], reset)
            noisy = faults(raw) if fault_enabled else raw
            repaired, evidence = repair.step(noisy[None], reset)
            values = np.stack((bypass[0], noisy, repaired[0])).astype(np.float64)
            distortion += (values - raw) ** 2
            bits += bypass[0].view(np.uint32) != raw.view(np.uint32)
            for i, flag in enumerate((NONFINITE, SPIKE, DROPOUT, HOLD)):
                nominal_flags[i] += (reason[0] & flag) != 0
                fault_flags[i] += (evidence[0] & flag) != 0
            count += 1
    return dict(samples=count, channel_rmse=np.sqrt(distortion / count).tolist(),
                overall_rmse=np.sqrt(distortion.mean(1) / count).tolist(),
                labels=["guard_nominal", "raw_fault", "guard_fault"],
                bit_changes=bits.tolist(), nominal_flags=nominal_flags.tolist(),
                fault_flags=fault_flags.tolist())


def audit(task):
    frozen = calibration(task)
    env = public.make_env(task)
    encoding = public.Observation(env.observation_space)
    try:
        random = [(s, trajectory(env, encoding, s, random_offset=11))
                  for s in range(92_000_000, 92_000_016)]
        on_policy = []
        for seed in SEEDS:
            policy = load_policy(task, seed, CLEAN)
            tracks = [(s, trajectory(env, encoding, s, policy))
                      for s in range(90_000_000 + 10_000 * seed, 90_000_000 + 10_000 * seed + EPISODES)]
            on_policy.append(probe(task, tracks, frozen, fault_enabled=False))
    finally:
        env.close()
    public.write_json(RAW / f"sensor-{task}.json", dict(reference_probe=probe(task, random, frozen),
                      held_out_nominal=on_policy))


def run_job(args):
    kind, *parts = args
    {"calibration": calibrate, "evaluation": case, "audit": audit}[kind](*parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    configure()
    verify_reference()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_job, [("calibration", t) for t in SENSOR_TASKS]))
        jobs = [("evaluation", t, s, CLEAN) for t in public.TASKS for s in SEEDS]
        jobs += [("evaluation", "lunar", s, FIXED) for s in SEEDS]
        jobs += [("evaluation", t, s, f) for t in SENSOR_TASKS for s in SEEDS for f in GUARDED[1:]]
        jobs += [("audit", t) for t in SENSOR_TASKS]
        list(pool.map(run_job, jobs))


if __name__ == "__main__":
    main()
