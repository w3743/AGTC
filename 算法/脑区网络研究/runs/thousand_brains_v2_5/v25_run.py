"""Train TBNet-v2.5 on the saved paired PPO schedule."""

import argparse
import json
import os
from pathlib import Path
import time

import torch

import public_benchmark as public
from clean_run import (BUDGETS, EPISODES, SEEDS, TRAIN, Trainer as CleanTrainer,
                       atomic_save, configure, progress, sha, streams)
from v25_model import CAPACITY, Economy, Policy


HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / ".cache" / HERE.name
if os.environ.get("V2_PROFILE"):
    raise ValueError("TBNet-v2.5 uses the archived v2 architecture profile")

V2, FIXED = "TBNet-v2.5", "TBNet-v2.5-FixedDense"
PILOT_EVALUATION_STREAM = 500  # Starts at 95,000,000; formal starts at 90,000,000.
PILOT_GATES = {"lunar": 165., "repeat": .88}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def case_path(task, seed, family=V2):
    return RAW / f"{task}-{family}-s{seed}"


def make_policy(task, family=V2, capacity=CAPACITY):
    env = public.make_env(task)
    try:
        channels = public.Observation(env.observation_space).continuous
        return Policy(len(channels), int(env.action_space.n), family == FIXED, capacity)
    finally:
        env.close()


def load(task, seed, family=V2, filename="checkpoint.pt"):
    data = torch.load(case_path(task, seed, family) / filename, map_location="cpu", weights_only=True)
    model = make_policy(task, family, len(data["model"]["alive"]))
    model.load_state_dict(data["model"])
    model.refresh()
    return model.eval(), data


class Trainer(CleanTrainer):
    @torch.no_grad()
    def clear_moments(self, columns=(), edges=()):
        for name in self.model.column_names:
            parameter = getattr(self.model, name)
            for value in self.optimizer.state.get(parameter, {}).values():
                if value.shape != parameter.shape:
                    continue
                if len(columns):
                    value[columns] = 0.
                if edges and name == "edge_weight":
                    value[tuple(zip(*edges))] = 0.

    def freeze_shared(self):
        self.updater.invalidate()
        for model in (self.model, self.inference):
            model.stem.requires_grad_(False)
            model.anchor.requires_grad_(False)


def verify_reference():
    saved = read(public.ROOT / "benchmark_summary.json")
    clean = read(HERE.parent / "thousand_brains_clean_v1" / "benchmark_summary.json")
    v1 = read(HERE.parent / "thousand_brains_v1" / "benchmark_summary.json")
    assert saved["trainer"] == TRAIN and saved["budgets"] == BUDGETS
    assert saved["seeds"] == list(SEEDS) and saved["evaluation_episodes"] == EPISODES
    for task, entry in saved["tasks"].items():
        assert entry["env_id"] == public.TASKS[task]
        count = make_policy(task).cost()["parameters"]
        assert 53_000 <= count <= 64_000, (task, count)
        assert all(.90 <= count / row["cost"]["parameters"] <= 1.10
                   for row in entry["models"].values()), (task, count)
    return saved, clean, v1


def train(task, seed, family, device, graph, smoke=None):
    start = time.perf_counter()
    dest = case_path(task, seed, family)
    if smoke is not None:
        dest = dest / f"smoke-{smoke}"
    dest.mkdir(parents=True, exist_ok=True)
    checkpoint = dest / "checkpoint.pt"
    if checkpoint.exists():
        return
    torch.manual_seed(seed)
    trainer = Trainer(make_policy(task, family), device, graph)
    economy = Economy(CAPACITY, seed)
    curves = []
    nominal = public.UPDATES[task] if smoke is None else smoke
    phases = [(0, nominal, 0)]
    if task == "cards" and smoke is None:
        phases.append((nominal, BUDGETS[task], 50))
    initial_checkpoint = dest / "checkpoint-initial.pt"
    if initial_checkpoint.exists() and len(phases) == 2:
        saved = torch.load(initial_checkpoint, map_location="cpu", weights_only=False)
        trainer.inference.load_state_dict(saved["model"])
        trainer.inference.refresh()
        trainer.sync()
        trainer.optimizer.load_state_dict(saved["optimizer"])
        if device == "cuda":
            trainer.optimizer.param_groups[0]["lr"] = trainer.lr
        economy, curves, trainer.headroom = saved["economy"], saved["curves"], saved["headroom"]
        phases = phases[1:]
    for begin, end, offset in phases:
        rollout = public.Rollout(task, trainer.inference, seed + offset)
        rngs = streams(seed + offset, 21, 41)
        try:
            for k in range(begin, end):
                row = trainer.step(rollout, rngs, (k - begin) / (end - begin), k + 1,
                                   economy, plastic=family != FIXED)
                curves.append(row)
                if k == begin or (k + 1) % 16 == 0 or k + 1 == end:
                    progress(f"{task} {family} s{seed}", curves, end, start)
                    public.write_json(dest / "progress.json", dict(curves=curves, events=economy.events))
        finally:
            rollout.close()
        saved = dict(model=trainer.inference.state_dict(), curves=curves, updates=end, seed=seed,
                     usage=economy.usage.tolist(), events=economy.events,
                     elapsed=time.perf_counter() - start)
        if end == phases[-1][1]:
            atomic_save(saved, checkpoint)
        else:
            saved.update(optimizer=trainer.optimizer.state_dict(), economy=economy, headroom=trainer.headroom)
            atomic_save(saved, initial_checkpoint)


def pilot(task, device, graph, family):
    train(task, 0, family, device, graph)
    model, saved = load(task, 0, family)
    assert saved["updates"] == BUDGETS[task]
    result = public.evaluate(task, model, PILOT_EVALUATION_STREAM, EPISODES)
    public.write_json(case_path(task, 0, family) / "pilot.json", dict(
        seed=0, family=family, updates=saved["updates"], target=PILOT_GATES[task], score=result,
        cost=model.cost(), effective_macs=public_policy_cost(task, model),
        passed=result["mean"] >= PILOT_GATES[task],
        checkpoint_sha256=sha(case_path(task, 0, family) / "checkpoint.pt")))
    print(f"PILOT {task} mean={result['mean']:.4f} target={PILOT_GATES[task]}", flush=True)


def public_policy_cost(task, model):
    if task != "lunar":
        return None
    from v25_eval import rollout_cost
    return rollout_cost(task, model, PILOT_EVALUATION_STREAM, EPISODES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(public.TASKS))
    parser.add_argument("seed", choices=SEEDS, type=int)
    parser.add_argument("family", choices=(V2, FIXED), nargs="?", default=V2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-graph", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", type=int)
    mode.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    configure(args.device, not args.no_graph)
    verify_reference()
    if args.pilot:
        if args.seed != 0 or args.task not in PILOT_GATES or (args.family == FIXED and args.task != "lunar"):
            parser.error("The pilot is seed 0 of lunar or repeat using TBNet-v2.5")
        pilot(args.task, args.device, not args.no_graph, args.family)
    else:
        train(args.task, args.seed, args.family, args.device, not args.no_graph, args.smoke)


if __name__ == "__main__":
    main()
