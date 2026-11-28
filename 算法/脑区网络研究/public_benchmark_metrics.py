"""Score the frozen public benchmark checkpoints and export compact evidence."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time

import numpy as np
import torch

from public_benchmark import (CARDS_EXTENDED_UPDATES, ROOT, TASKS, TRAIN, UPDATES, Faults, Observation,
                              evaluate, load, make_env, path_for, write_json)
from public_benchmark_models import MODELS, predcode
from public_benchmark_tour import TOUR_UPDATES


SEEDS = [0, 1, 2]
EPISODES = 32


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def sensor_audit(task):
    """Paired observation-only check, independent of policy or training rewards."""
    env = make_env(task)
    encoding = Observation(env.observation_space)
    channels = torch.tensor(encoding.continuous)
    errors = np.zeros((3, len(channels)), np.float64)
    count = 0
    for seed in range(16):
        seed += 92_000_000
        faults = Faults(task, encoding, seed + 7)
        rng = np.random.default_rng(seed + 11)
        obs = env.reset(seed=seed)[0]
        states = [(torch.zeros(1, len(channels)),) * 5 for _ in range(2)]
        k = 0
        while True:
            clean = encoding(obs)
            noisy = faults(clean)
            reset = torch.tensor([k == 0])
            filtered = []
            for i, x in enumerate((clean, noisy)):
                y, states[i] = predcode(torch.from_numpy(x)[None], reset, states[i], channels)
                filtered.append(y[0].numpy())
            errors += np.stack((filtered[0] - clean, noisy - clean, filtered[1] - clean)) ** 2
            count += 1
            obs, _, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
            k += 1
            if term or trunc:
                break
    env.close()
    return dict(samples=count, labels=["clean_filtered", "fault_raw", "fault_filtered"],
                channel_rmse=np.sqrt(errors / count).tolist(),
                overall_rmse=np.sqrt(errors.mean(1) / count).tolist())


@torch.inference_mode()
def latency(task, model, steps=1000):
    env = make_env(task)
    encoding = Observation(env.observation_space)
    observations = []
    for seed in range(4):
        obs, _ = env.reset(seed=910_000 + seed)
        rng = np.random.default_rng(seed)
        for k in range(100):
            observations.append((torch.from_numpy(encoding(obs))[None, None],
                                 torch.tensor([[k == 0]])))
            obs, _, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
            if term or trunc:
                break
    env.close()
    state = model.initial(1, "cpu")
    elapsed = []
    for i in range(200 + steps):
        obs, reset = observations[i % len(observations)]
        start = time.perf_counter_ns()
        _, _, state = model(obs, reset, state)
        stop = time.perf_counter_ns()
        if i >= 200:
            elapsed.append((stop - start) / 1000)
    return dict(p50_us=float(np.median(elapsed)), p95_us=float(np.quantile(elapsed, .95)),
                p99_us=float(np.quantile(elapsed, .99)), samples=steps)


def summarize(phase="all", tasks=None):
    tasks = list(TASKS) if tasks is None else tasks
    budgets = dict(UPDATES, cards=CARDS_EXTENDED_UPDATES) if phase == "all" else UPDATES
    data = dict(tasks={}, seeds=SEEDS, evaluation_episodes=EPISODES, trainer=TRAIN, budgets=budgets)
    for task in tasks:
        task_data = dict(env_id=TASKS[task], random=[], models={})
        data["tasks"][task] = task_data
        env = make_env(task)
        ood = bool(len(Observation(env.observation_space).indices))
        env.close()
        for seed in SEEDS:
            task_data["random"].append(evaluate(task, None, seed, EPISODES))
        for family in MODELS:
            trials = []
            for seed in SEEDS:
                policy, checkpoint = load(task, family, seed)
                assert checkpoint["updates"] == budgets[task]
                assert checkpoint["seed"] == seed
                trial = dict(seed=seed, nominal=evaluate(task, policy, seed, EPISODES),
                             ood=evaluate(task, policy, seed, EPISODES, corrupt=True) if ood else None,
                             checkpoint_sha256=digest(path_for(task, family, seed) / "checkpoint.pt"),
                             curve=checkpoint["curves"], elapsed=checkpoint["elapsed"])
                if task == "cards" and phase == "all":
                    initial_path = path_for(task, family, seed) / "checkpoint-initial.pt"
                    initial = torch.load(initial_path, weights_only=True, map_location="cpu")
                    assert initial["updates"] == UPDATES["cards"]
                    policy.load_state_dict(initial["model"])
                    trial["initial"] = evaluate(task, policy, seed, EPISODES)
                    trial["initial_sha256"] = digest(initial_path)
                if task == "lunar" and phase == "all":
                    filename = path_for(task, family, seed) / "tour.json"
                    trial["tour"] = json.loads(filename.read_text(encoding="utf-8"))
                    assert trial["tour"]["updates"] == TOUR_UPDATES
                    trial["tour_sha256"] = digest(filename.with_name("tour.pt"))
                if task == "lunar":
                    trial["latency"] = latency(task, policy)
                trials.append(trial)
                print(task, family, seed, "nominal", round(trial["nominal"]["mean"], 4),
                      "OOD", round(trial["ood"]["mean"], 4) if ood else "n/a", flush=True)
            task_data["models"][family] = dict(cost=policy.cost(), trials=trials)
        counts = [x["cost"]["parameters"] for x in task_data["models"].values()]
        assert 50_000 <= min(counts) <= max(counts) <= 65_000
        assert max(counts) / min(counts) <= 1.10
    data["platform"] = {
        "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "packages": {p: importlib.metadata.version(p) for p in (
            "numpy", "gymnasium", "box2d-py", "popgym", "pygame", "imageio", "matplotlib", "pillow")},
    }
    if phase == "all":
        data["sensor_audit"] = {task: sensor_audit(task) for task in ("cart", "lunar")}
    # Training curves remain compact after binning 16 PPO updates, with episode weighting.
    for task_data in data["tasks"].values():
        for model in task_data["models"].values():
            for trial in model["trials"]:
                curve = trial["curve"]
                trial["curve"] = []
                for start in range(0, len(curve), 16):
                    chunk = curve[start:start + 16]
                    count = sum(r["episodes"] for r in chunk)
                    mean = sum((r["mean"] or 0.) * r["episodes"] for r in chunk) / max(1, count)
                    trial["curve"].append(dict(steps=chunk[-1]["steps"], episodes=count,
                                               mean=mean if count else None))
    path = ROOT / "benchmark_summary.json" if phase == "all" else (
        ROOT / "raw" / ("nominal-" + "-".join(tasks) + ".json")
    )
    write_json(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "nominal"), default="all")
    parser.add_argument("--task", choices=TASKS, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    summarize(args.phase, args.task)
