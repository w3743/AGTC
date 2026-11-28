"""Run the archived paired PPO schedule, with a checkpoint-bound Seed 0 gate."""
import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch

import public_benchmark as public
from clean_run import BUDGETS, EPISODES, SEEDS, atomic_save, configure, sha, streams
from omni_model import OmniTopo, ScaledBaseline, parameters


HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / ".cache" / HERE.name
OMNI = "OmniTopo"
CONTROLS = ("CausalTransformer", "MambaSSM", "GRU")
GATES = {"lunar": 200., "repeat": .90, "cart": .88}
PILOT_STREAM = 500
TRAIN = public.TRAIN


def dest(task, family, scale, seed):
    return RAW / f"{task}-{family}-{scale}x-s{seed}"


def make_policy(task, family, scale):
    env = public.make_env(task)
    try:
        encoding = public.Observation(env.observation_space)
        args = len(encoding.continuous), int(env.action_space.n)
        if family == OMNI:
            return OmniTopo(*args, scale)
        if scale == 1:
            return public.model_for(family, task, env, encoding)
        return ScaledBaseline(family, *args, encoding.continuous)
    finally:
        env.close()


class Trainer:
    def __init__(self, inference, device, graph, optimizer_state=None):
        self.inference = inference.eval()
        self.device = device
        self.model = copy.deepcopy(inference).to(device).train()
        self.lr = torch.tensor(TRAIN["lr"], device=device) if device == "cuda" else None
        self.optimizer = torch.optim.Adam(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=self.lr if self.lr is not None else TRAIN["lr"], eps=1e-5,
            fused=device == "cuda", capturable=device == "cuda"
        )
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)
            if self.lr is not None:
                self.optimizer.param_groups[0]["lr"] = self.lr
        self.updater = public.PPOUpdater(self.model, self.optimizer, device, graph)

    def step(self, rollout, rngs, fraction, route=None):
        minibatches, actions = rngs
        batch, initial, finished = rollout.collect(actions, TRAIN["horizon"], route)
        lr = TRAIN["lr"] * (1 - .85 * fraction)
        if self.lr is None:
            self.optimizer.param_groups[0]["lr"] = lr
        else:
            self.lr.fill_(lr)
        public.update_policy(self.updater, batch, initial, minibatches, self.device)
        self.inference.load_state_dict(self.model.state_dict())
        return finished


def data_signature():
    return {name: sha(HERE / name) for name in ("omni_model.py", "omni_run.py")}


def read_json(path):
    import json
    return json.loads(path.read_text(encoding="utf8"))


def train(task, family, scale, seed, device, graph, smoke=None):
    folder = dest(task, family, scale, seed)
    if smoke:
        folder = folder / f"smoke-{smoke}"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / "checkpoint.pt"
    signature = data_signature()
    if final.exists():
        saved = torch.load(final, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise RuntimeError(f"Stale checkpoint {final}. Archive this case before starting a changed pilot.")
        return final
    torch.manual_seed(seed)
    model = make_policy(task, family, scale)
    limit = (53_000, 64_000) if scale == 1 else (550_000, 620_000)
    count = parameters(model)
    if not limit[0] <= count <= limit[1]:
        raise ValueError(f"{task}, {family}, {scale}x has {count:,} parameters outside {limit}")
    phases = [(0, smoke or public.UPDATES[task], 0)]
    if task == "cards" and not smoke:
        phases.append((public.UPDATES[task], BUDGETS[task], 50))
    checkpoint = folder / "initial.pt"
    rows, optimizer = [], None
    if len(phases) == 2 and checkpoint.exists():
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["signature"] != signature:
            raise RuntimeError(f"Stale phase checkpoint {checkpoint}")
        model.load_state_dict(data["model"])
        rows, optimizer, phases = data["curves"], data["optimizer"], phases[1:]
    trainer = Trainer(model, device, graph, optimizer)
    start = time.perf_counter()
    for begin, end, offset in phases:
        rollout = public.Rollout(task, model, seed + offset)
        rngs = streams(seed + offset, 21, 41)
        try:
            for i in range(begin, end):
                returns = trainer.step(rollout, rngs, (i - begin) / (end - begin))
                steps = (i + 1) * TRAIN["envs"] * TRAIN["horizon"]
                rows.append(dict(steps=steps, episodes=len(returns),
                                 mean=float(np.mean(returns)) if returns else None))
                if i == begin or (i + 1) % 16 == 0 or i + 1 == end:
                    recent = [r["mean"] for r in rows[-8:] if r["mean"] is not None]
                    rate = steps / max(time.perf_counter() - start, .001)
                    print(f"{task} {family}-{scale}x s{seed} {i+1}/{end} "
                          f"R={np.mean(recent) if recent else float('nan'):.4f} {rate:,.0f} steps/s", flush=True)
                    public.write_json(folder / "progress.json", rows)
        finally:
            rollout.close()
        output = final if end == phases[-1][1] else checkpoint
        atomic_save(dict(model=model.state_dict(), optimizer=trainer.optimizer.state_dict(),
                         curves=rows, updates=end, seed=seed, signature=signature,
                         elapsed=time.perf_counter() - start), output)
    return final


def load(task, family, scale, seed, checkpoint=None):
    if scale == 1 and family in CONTROLS and checkpoint is None:
        return public.load(task, family, seed)
    path = checkpoint or dest(task, family, scale, seed) / "checkpoint.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = make_policy(task, family, scale)
    model.load_state_dict(data["model"])
    return model.eval(), data


def run_pilot(task, device, graph):
    checkpoint = train(task, OMNI, 1, 0, device, graph)
    model, data = load(task, OMNI, 1, 0, checkpoint)
    if data["updates"] != BUDGETS[task]:
        raise ValueError("Pilot checkpoint has the wrong step budget")
    score = public.evaluate(task, model, PILOT_STREAM, EPISODES)
    public.write_json(checkpoint.parent / "pilot.json", dict(
        task=task, train_seed=0, score=score, target=GATES[task], cost=model.cost(),
        updates=data["updates"], passed=score["mean"] >= GATES[task],
        checkpoint_sha256=sha(checkpoint), signature=data["signature"]
    ))
    print(f"PILOT {task} {score['mean']:.4f} / {GATES[task]:.4f}", flush=True)


def require_pilot():
    for task, target in GATES.items():
        folder = dest(task, OMNI, 1, 0)
        path = folder / "pilot.json"
        if not path.is_file():
            raise RuntimeError(f"Missing pilot result: {task}")
        row = read_json(path)
        if (row["signature"] != data_signature() or row["updates"] != BUDGETS[task]
                or row["score"]["seeds"] != list(range(95_000_000, 95_000_000 + EPISODES))
                or row["checkpoint_sha256"] != sha(folder / "checkpoint.pt")
                or row["score"]["mean"] < target):
            raise RuntimeError(f"Pilot failed or changed: {task} ({row['score']['mean']:.4f} / {target})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "train", "gate", "smoke"))
    parser.add_argument("task", choices=public.TASKS, nargs="?")
    parser.add_argument("family", choices=(OMNI, *CONTROLS), nargs="?", default=OMNI)
    parser.add_argument("scale", type=int, choices=(1, 10), nargs="?", default=1)
    parser.add_argument("seed", type=int, choices=SEEDS, nargs="?", default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--no-graph", action="store_true")
    args = parser.parse_args()
    if args.mode == "gate":
        require_pilot()
        return
    graph = not args.no_graph
    configure(args.device, graph)
    if args.mode == "pilot":
        run_pilot(args.task, args.device, graph)
        return
    if args.mode == "train":
        require_pilot()
    train(args.task, args.family, args.scale, args.seed, args.device, graph,
          smoke=2 if args.mode == "smoke" else None)


if __name__ == "__main__":
    main()
