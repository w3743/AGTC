"""Run paired four-arm FreeTopo studies on the original two-cue task."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
from shutil import copy2
import sys
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from optdigits_k_schedule_study import build_optdigits_freetopo

ROOT = Path(__file__).resolve().parent
OLD_EXPERIMENTS = ROOT.parent / "rnn研究" / "experiments"
sys.path.insert(0, str(OLD_EXPERIMENTS))
from evolving_rnn_two_cues import TRAIN_GAPS, DEV_GAPS, TEST_GAPS, cue_groups, data_sets

ARMS = ("dense", "fixed", "random", "gradient")
SEEDS = (0, 1, 2)
SHUFFLE_SEEDS = (81001, 81002, 81003)
PRIMARY_GAPS = (64, 128, 256, 512)


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(x, device):
    # Original groups have two queries on each of three identical-prefix variants.
    prefix = F.one_hot(x[:, :, 0, :-1].flatten(0, 1).T, 12).to(device, dtype=torch.float32)
    query = F.one_hot(x[:, :, :, -1].flatten(), 12).to(device, dtype=torch.float32)
    first_channel = x[:, :, 0, 1].flatten().to(device) - 10
    return prefix, query, first_channel


def read_queries(model, decoder, prefix, query):
    state = model.initial_state(prefix.shape[1])
    decoded = []
    wakes, probabilities = [], []
    for t, patch in enumerate(prefix):
        out = model.step({"patch": patch}, state)
        state = out.state
        wakes.append(out.hard_det)
        probabilities.append(out.wake_probs)
        if t in (2, 4, len(prefix) - 1):
            features = (state.h * model.R[None, :, None]).flatten(1)
            decoded.append(decoder(features).reshape(-1, 2, 4))
    # The original task branches into two single-token queries after this state.
    branch = type(state)(*(None if item is None else item.repeat_interleave(2, dim=0)
                           for item in state))
    out = model.step({"patch": query}, branch)
    route_loss = model.routing_regularizer(torch.stack(wakes), torch.stack(probabilities))
    return model.pre_action, torch.stack(decoded, dim=1), route_loss


def dataset(partition, gaps, groups, device):
    return [(gap, prepare(x, device), y.to(device))
            for gap, x, y in data_sets(partition, gaps, groups)]


@torch.inference_mode()
def evaluate(model, decoder, cases, raw=False):
    model.eval()
    rows = []
    for gap, inputs, targets in cases:
        with parametrize.cached():
            logits, decoded, _ = read_queries(model, decoder, *inputs[:2])
        probs = logits.reshape(*targets.shape, 4).softmax(dim=-1)
        hits = probs.argmax(-1) == targets
        prefix_hits = decoded.reshape(*targets.shape[:2], 3, 2, 4).argmax(-1) == targets.unsqueeze(2)
        first_mask = F.one_hot(inputs[2], 2).bool().reshape(*targets.shape)
        row = {
            "gap": gap, "groups": len(targets), "joint": hits.flatten(1).all(1).float().mean().item(),
            "both_original": hits[:, 0].all(1).float().mean().item(),
            "per_query": hits.float().mean().item(),
            "per_cue": hits.all(1).float().mean(0).tolist(),
            "query_by_cue": hits.float().mean((0, 1)).tolist(),
            "first_write": prefix_hits[:, :, 0][first_mask].float().mean().item(),
            "second_write_both": prefix_hits[:, :, 1].all(-1).float().mean().item(),
            "prefix_both": prefix_hits[:, :, 2].all(-1).float().mean().item(),
        }
        if raw:
            row.update(targets=targets.tolist(), probabilities=probs.tolist(),
                       prefix_predictions=decoded.reshape(*targets.shape[:2], 3, 2, 4).argmax(-1).tolist())
        rows.append(row)
    return rows


def backward(model, decoder, prefix, query, first_channel, targets):
    first = F.one_hot(first_channel, 2).bool()
    write_mask = torch.cat((first[:, None], torch.ones_like(first[:, None]).expand(-1, 2, -1)), dim=1)
    aux_targets = targets[:, None].expand(-1, 3, -1)
    logits, decoded, route_loss = read_queries(model, decoder, prefix, query)
    # Fixed masks avoid variable-sized boolean indexing during the CUDA training step.
    aux_loss = F.cross_entropy(decoded.flatten(0, 2), aux_targets.flatten(), reduction="none")
    aux_loss = (aux_loss * write_mask.flatten()).sum() / (5 * len(targets))
    loss = F.cross_entropy(logits, targets.flatten()) + 0.5 * aux_loss + 0.1 * route_loss
    loss.backward()
    return loss.detach()


class BackwardGraph:
    """Replay the same training step with new examples and live weights for one length."""

    def __init__(self, model, decoder, inputs, parameters, optimizer):
        self.inputs = tuple(t.clone() for t in inputs)
        start_rng = torch.cuda.get_rng_state()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                with parametrize.cached():
                    backward(model, decoder, *self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.set_rng_state(start_rng)
        self.graph = torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph), parametrize.cached():
            self.loss = backward(model, decoder, *self.inputs)
        self.gradients = tuple(p.grad for p in parameters)

    def replay(self, inputs, parameters):
        for static, live in zip(self.inputs, inputs, strict=True):
            static.copy_(live)
        self.graph.replay()
        for parameter, gradient in zip(parameters, self.gradients, strict=True):
            parameter.grad = gradient
        return self.loss


def fit(args, arm, seed, checkpoints, dev):
    torch.manual_seed(seed)
    # Same fixed K5, state dimensions and feature options as the sequence study.
    model = build_optdigits_freetopo(5, 4, 12).to(args.device)
    decoder = nn.Linear(model.M * model.d, 8).to(args.device)
    ctl = None
    if not args.pilot:
        from internal_rewire import attach_rewire
        ctl = attach_rewire(model, arm=arm, seed=seed, degree=4)
    initial_mask = None if ctl is None or ctl.mask is None else ctl.mask.detach().cpu().clone()
    parameters = [*model.parameters(), *decoder.parameters()]
    opt = torch.optim.AdamW(parameters, lr=args.lr, fused=args.device == "cuda")
    rng = torch.Generator().manual_seed(seed + 49719)
    data_hash = sha256()
    history, rewires = [], []
    graphs = {}
    evaluation_seconds = 0.0
    start = perf_counter()
    for step in range(1, args.steps + 1):
        gaps = (0,) if step <= args.steps // 8 else (0, 4) if step <= args.steps * 3 // 8 else TRAIN_GAPS
        gap = gaps[(step + seed) % len(gaps)]
        x, y = cue_groups(gap, args.batch_groups, rng)
        data_hash.update(x.numpy().tobytes())
        data_hash.update(y.numpy().tobytes())
        targets = y.to(args.device).flatten(0, 1)
        inputs = (*prepare(x, args.device), targets)
        model.train()
        opt.zero_grad(set_to_none=True)
        interval = args.steps // 12 if step < args.steps else args.steps + 1
        needs_probe = arm == "gradient" and step in checkpoints
        if args.cuda_graphs and not needs_probe:
            if gap not in graphs:
                graphs[gap] = BackwardGraph(model, decoder, inputs, parameters, opt)
            loss = graphs[gap].replay(inputs, parameters)
        else:
            capture = nullcontext() if ctl is None else ctl.capture_gradients(step, interval)
            with capture:
                loss = backward(model, decoder, *inputs)
        nn.utils.clip_grad_norm_(parameters, 1.0)
        opt.step()
        if arm in ("random", "gradient") and step in checkpoints:
            before = ctl.mask.clone()
            count = ctl.maybe_rewire(opt, step, interval)
            if count:
                removed = (before & ~ctl.mask).nonzero().tolist()
                added = (~before & ctl.mask).nonzero().tolist()
                assert len(removed) == len(added) == count
                rewires.append(dict(step=step, count=count, removed=removed, added=added))
        if step in {args.steps // 8, args.steps // 4, args.steps * 3 // 8,
                    args.steps // 2, args.steps * 3 // 4, args.steps}:
            tick = perf_counter()
            scores = evaluate(model, decoder, dev)
            evaluation_seconds += perf_counter() - tick
            history.append(dict(step=step, loss=loss.item(), development=scores))
            print(arm, seed, step, f"{perf_counter() - start:.1f}s",
                  [(r["gap"], round(r["joint"], 3), round(r["per_query"], 3)) for r in scores], flush=True)
    seconds = perf_counter() - start - evaluation_seconds
    run_path = args.out / f"{arm}_seed{seed}.pt"
    torch.save(dict(model=model.state_dict(), decoder=decoder.state_dict(), initial_mask=initial_mask), run_path)
    row = dict(arm=arm, seed=seed, train_sha256=data_hash.hexdigest(), steps=args.steps,
               training_seconds=seconds, development_seconds=evaluation_seconds,
               weights_sha256=digest(run_path), history=history, rewires=rewires)
    if ctl is not None:
        row["active"] = model.M * model.d * model.d if ctl.mask is None else int(ctl.mask.sum())
    write(args.out / f"{arm}_seed{seed}.json", row)
    return row


def seal_test(args, rows):
    from internal_rewire import attach_rewire
    sealed = dataset("test", TEST_GAPS, args.test_groups, args.device)
    for row in rows:
        arm, seed = row["arm"], row["seed"]
        result_path = args.out / f"{arm}_seed{seed}.test.json"
        if result_path.exists():
            continue
        run_path = args.out / f"{arm}_seed{seed}.pt"
        assert digest(run_path) == row["weights_sha256"]
        model = build_optdigits_freetopo(5, 4, 12).to(args.device)
        decoder = nn.Linear(model.M * model.d, 8).to(args.device)
        ctl = attach_rewire(model, arm=arm, seed=seed, degree=4)
        weights = torch.load(run_path, map_location=args.device, weights_only=True)
        model.load_state_dict(weights["model"])
        decoder.load_state_dict(weights["decoder"])
        baseline = evaluate(model, decoder, sealed, raw=True)
        controls = []
        if arm != "dense":
            original_mask = ctl.mask.detach().clone()
            for shuffle_seed in SHUFFLE_SEEDS:
                with ctl.shuffled(seed=shuffle_seed):
                    assert bool((ctl.mask.sum(-1) == 4).all())
                    changed = int((original_mask & ~ctl.mask).sum())
                    controls.append(dict(seed=shuffle_seed, changed=changed,
                                         scores=evaluate(model, decoder, sealed, raw=True)))
                assert torch.equal(ctl.mask, original_mask)
        write(result_path, dict(baseline=baseline, controls=controls))
        print("test", arm, seed, [(r["gap"], round(r["joint"], 3)) for r in baseline], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "internal_rewire_twocue_v1")
    parser.add_argument("--steps", type=int, default=960)
    parser.add_argument("--batch-groups", type=int, default=8)
    parser.add_argument("--dev-groups", type=int, default=64)
    parser.add_argument("--test-groups", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.steps % 24 != 0:
        parser.error("steps must be divisible by 24 for the curriculum and rewire intervals")
    if args.cuda_graphs and args.device != "cuda":
        parser.error("--cuda-graphs requires --device cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if args.pilot:
        arms, seeds = ("dense",), (91273,)
    else:
        arms, seeds = ARMS, SEEDS
    checkpoints = set(range(args.steps // 12, args.steps, args.steps // 12))
    protocol = vars(args) | {
        "out": str(args.out), "arms": arms, "seeds": seeds, "shuffle_seeds": SHUFFLE_SEEDS,
        "model": "16x12 K5 FreeTopo, original local gate, no message self-edges, no additional direct connection",
        "train_gaps": TRAIN_GAPS, "dev_gaps": DEV_GAPS, "test_gaps": TEST_GAPS,
        "primary_gaps": PRIMARY_GAPS, "primary_metric": "mean six-query group accuracy over primary_gaps",
        "curriculum_endpoints": [args.steps // 8, args.steps * 3 // 8, args.steps],
        "rewire_steps": sorted(checkpoints), "aux_loss_weight": 0.5, "route_loss_weight": 0.1,
        "torch": torch.__version__, "cuda": torch.version.cuda, "host": platform.platform(),
        "device_name": torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
        "source_sha256": digest(Path(__file__)),
        "original_task_sha256": digest(OLD_EXPERIMENTS / "evolving_rnn_two_cues.py"),
    }
    if not args.pilot:
        protocol["rewire_core_sha256"] = digest(ROOT / "internal_rewire.py")
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != json.loads(json.dumps(protocol)):
            parser.error("existing run has a different protocol or source")
    else:
        snapshot = args.out / "source_snapshot"
        snapshot.mkdir(exist_ok=True)
        sources = [Path(__file__), OLD_EXPERIMENTS / "evolving_rnn_two_cues.py",
                   ROOT / "freetopo_can.py", ROOT / "optdigits_k_schedule_study.py",
                   ROOT / "public_sequence_bench.py"]
        if not args.pilot:
            sources.append(ROOT / "internal_rewire.py")
        for source in sources:
            copy2(source, snapshot / source.name)
        write(protocol_path, protocol)
    dev = dataset("dev", DEV_GAPS, args.dev_groups, args.device)
    rows = []
    for arm, seed in product(arms, seeds):
        result_path = args.out / f"{arm}_seed{seed}.json"
        if result_path.exists():
            row = json.loads(result_path.read_text(encoding="utf-8"))
            if digest(args.out / f"{arm}_seed{seed}.pt") != row["weights_sha256"]:
                raise ValueError(f"Invalid checkpoint for {arm} seed {seed}")
        else:
            row = fit(args, arm, seed, checkpoints, dev)
        rows.append(row)
    for seed in seeds:
        assert len({r["train_sha256"] for r in rows if r["seed"] == seed}) == 1
    write(args.out / "training_index.json", rows)
    if not args.pilot:
        seal_test(args, rows)


if __name__ == "__main__":
    main()
