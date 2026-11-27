"""Paired Optdigits read-path comparison using the original fixed-K FreeTopo core."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from optdigits_k_schedule_study import build_optdigits_freetopo, make_batch_schedule, timer
from public_sequence_bench import ARCHIVES, BATCH, LR, SPLIT_SEED, load_data, parameter_count


ARMS = ("old", "direct", "learned")


def shared_init_digest(core):
    digest = hashlib.sha256()
    for name, value in core.state_dict().items():
        digest.update(name.encode("utf-8") + b"\x00")
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ReadPathModel(nn.Module):
    def __init__(self, arm, classes, patch_size):
        super().__init__()
        self.core = build_optdigits_freetopo(5, classes, patch_size)
        self.arm = arm
        groups, width = 4, self.core.mod_dim
        if arm != "old":
            # Exactly zero initial logits, with a non-zero gradient to this projection.
            self.read_weight = nn.Parameter(torch.zeros(classes, groups * width))
        if arm == "learned":
            self.gate_logits = nn.Parameter(torch.zeros(self.core.M, groups))

    def module_gains(self):
        return 2 * self.gate_logits.sigmoid()

    def scan(self, x, *, reset_history=False):
        """The extra path only reads the raw patch encoding and the actual active set."""
        core = self.core
        state = core.initial_state(len(x))
        logits, predictions, actual, deterministic, probabilities = [], [], [], [], []
        for patch in x.unbind(1):
            if reset_history:
                state = core.initial_state(len(x))
            out = core.step({"patch": patch}, state)
            state = out.state
            logits.append(core.pre_action)
            actual.append(out.awake)
            if self.training:
                predictions.append(out.world_pred)
                deterministic.append(out.hard_det)
                probabilities.append(out.wake_probs)
        base = torch.stack(logits).mean(0)
        masks = torch.stack(actual, dim=1)
        aux = None
        if self.training:
            next_loss = F.mse_loss(torch.stack(predictions[:-1], dim=1), x[:, 1:])
            regularizer = core.routing_regularizer(torch.stack(deterministic), torch.stack(probabilities))
            aux = (next_loss, regularizer)
        if self.arm == "old":
            return base, base, masks, aux

        # PatchEncoder is time-local. Vectorization does not introduce future information.
        encoded = core.encoder({"patch": x.flatten(0, 1)}).reshape(*x.shape[:2], 4, core.mod_dim)
        if self.arm == "learned":
            weights = masks.to(x.dtype)
            if self.training:
                soft = (torch.stack(probabilities, dim=1) * core.K).clamp(max=1)
                weights = weights + (soft - soft.detach())
            # Center around 1: identical direct and learned forward paths at initialization.
            group_gain = 1 + weights @ (self.module_gains() - 1) / core.K
            encoded = encoded * group_gain.unsqueeze(-1)
        scores = base + F.linear(encoded.flatten(2), self.read_weight).mean(1)
        return scores, base, masks, aux


@torch.no_grad()
def evaluate_path(model, dataset, full=False):
    model.eval()
    x, y = dataset
    normal, disabled, reset, reset_disabled, base_rows = [], [], [], [], []
    active_count = torch.zeros(model.core.M, device=x.device)
    for chunk in x.split(64):
        scores, base, masks, _ = model.scan(chunk)
        normal.append(scores.argmax(1))
        if full:
            disabled.append(base.argmax(1))
            active_count += masks.sum(dim=(0, 1))
            if model.arm == "learned":
                base_rows.append(base)
            fresh, base_fresh, _, _ = model.scan(chunk, reset_history=True)
            reset.append(fresh.argmax(1))
            reset_disabled.append(base_fresh.argmax(1))
    original = torch.cat(normal)
    correct = int((original == y).sum())
    result = {"normal": correct / len(y), "val_correct": correct, "val_count": len(y)}
    if not full:
        return result
    for label, values in (("no_direct", disabled), ("reset_history", reset),
                          ("reset_no_direct", reset_disabled)):
        result[label] = float((torch.cat(values) == y).sum()) / len(y)
    result["usage"] = (active_count / (x.shape[0] * x.shape[1])).tolist()
    if model.arm == "learned":
        gains = model.module_gains()
        # Hold the mean direct contribution per feature group fixed; remove module identity.
        replacement = (active_count / active_count.sum()) @ gains
        encoded = model.core.encoder({"patch": x.flatten(0, 1)}).reshape(*x.shape[:2], 4, -1)
        delta = F.linear((encoded * replacement[:, None]).flatten(2), model.read_weight).mean(1)
        replaced = (torch.cat(base_rows) + delta).argmax(1)
        result.update(gate_mean_replacement=float((replaced == y).sum()) / len(y),
                      gate_mean_prediction_change=float((replaced != original).sum()) / len(y),
                      module_gains=gains.tolist(), gate_group_std=gains.std(0, unbiased=False).tolist(),
                      gate_replacement_gain=replacement.tolist())
    return result


def run_arm(args, arm, seed, data, classes, schedule, digest):
    x, y = data[0]
    torch.manual_seed(seed)
    model = ReadPathModel(arm, classes, x.shape[-1])
    init_digest = shared_init_digest(model.core)
    core_parameters = parameter_count(model.core)
    parameters = parameter_count(model)
    if parameters / core_parameters >= 1.01:
        raise ValueError("Read path exceeds the 1% parameter budget")
    model.to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    curve, diagnostics = [], {}
    elapsed, previous = 0.0, 0
    checkpoints = set(range(args.eval_every, args.steps + 1, args.eval_every)) | {args.steps}
    if args.steps >= 60:
        checkpoints.add(60)
    for end in sorted(checkpoints):
        model.train()
        start = timer(x.device)
        for step in range(previous, end):
            ids = schedule[step]
            scores, _, _, (next_loss, route_loss) = model.scan(x[ids])
            loss = F.cross_entropy(scores, y[ids]) + 0.1 * next_loss + 0.1 * route_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        elapsed += timer(x.device) - start
        previous = end
        full = end in (60, 480, args.steps)
        metrics = evaluate_path(model, data[1], full=full)
        curve.append(dict(step=end, val_acc=metrics["normal"], train_seconds=elapsed,
                          val_correct=metrics["val_correct"], val_count=metrics["val_count"]))
        if full:
            diagnostics[str(end)] = metrics
        print(f"{arm} seed={seed} step={end} val={metrics['normal']:.4f} train_s={elapsed:.2f}",
              flush=True)
    final = evaluate_path(model, data[2])
    return dict(arm=arm, seed=seed, parameters=parameters, core_parameters=core_parameters,
                shared_init_sha256=init_digest, batch_schedule_sha256=digest,
                curve=curve, diagnostics=diagnostics, final_test=final["normal"],
                test_correct=final["val_correct"], test_count=final["val_count"])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "agtc-ucr")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.batch_size, args.threads) < 1 or not (0 < args.lr < float("inf")):
        parser.error("Training settings must be positive and finite")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("Seeds and arms must be unique")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    data, classes = load_data("Optdigits", args.cache)
    data = [(x.to(device), y.to(device)) for x, y in data]
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    config = dict(device=str(device), hardware=hardware, torch_version=str(torch.__version__),
                  steps=args.steps, batch_size=args.batch_size, lr=args.lr, threads=args.threads,
                  eval_every=args.eval_every, split_seed=SPLIT_SEED, readout="mean",
                  split_sizes=[len(y) for _, y in data], archive_sha256=ARCHIVES["Optdigits"])
    source_names = (Path(__file__).name, "optdigits_k_schedule_study.py", "public_sequence_bench.py",
                    "freetopo_can.py", "baselines.py", "micro_agtc.py")
    root = Path(__file__).resolve().parent
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in source_names}
    args.out.mkdir(parents=True, exist_ok=True)
    # Exercise the first backward pass and CUDA kernels before any timed training window.
    from optdigits_k_schedule_study import warm_device
    warm_device(data, classes, args, device)
    for i, seed in enumerate(args.seeds):
        schedule, digest = make_batch_schedule(seed, len(data[0][1]), args.steps, args.batch_size)
        schedule = schedule.to(device)
        offset = i % len(args.arms)
        for arm in args.arms[offset:] + args.arms[:offset]:
            record = run_arm(args, arm, seed, data, classes, schedule, digest)
            record.update(config=config, source_sha256=hashes)
            path = args.out / f"{arm}_seed{seed}.json"
            temp = path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
            temp.replace(path)
            print(f"saved {path} test={record['final_test']:.4f}", flush=True)


if __name__ == "__main__":
    main()
