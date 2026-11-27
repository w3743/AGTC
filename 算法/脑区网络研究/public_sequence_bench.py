"""Parameter-matched UCR and UCI benchmarks using the repository's causal sequence cores."""
import argparse
import copy
import hashlib
import io
import json
import os
import platform
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baselines import CausalTransformer, MambaSSM, parameter_count
from freetopo_can import FreeTopoCAN


ARCHIVES = {
    "ECG200": "755937ea37849346ea20033666b19d17345bb039971e8fa33458b16b62c09380",
    "GunPoint": "d7513cfe222418fabfdb5a6434ffb21ac3de4923e637971e9388ebc857816803",
    "SyntheticControl": "cebfae7548078e1de26292fd3b12222a3f63812e03a88cdf48ff5e7cca3511e5",
    "Optdigits": "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
}
MODELS = ("adaptive", "fixed", "mamba", "transformer")
PATCH = 6
MOD_DIM = 4
SPLIT_SEED = 731202
STEPS = 96
BATCH = 32
LR = 0.001


def load_data(name, cache):
    path = cache / (name + ".zip")
    if not path.exists():
        url = ("https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
               if name == "Optdigits" else f"https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip")
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != ARCHIVES[name]:
            raise ValueError(f"Unexpected archive from {url}")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVES[name]:
        raise ValueError(f"Archive checksum mismatch: {path}")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if name == "Optdigits":
            # UCI stores the label last. Preserve the original writer-disjoint files.
            train, test = [np.roll(np.loadtxt(io.BytesIO(archive.read(f"optdigits.{part}")),
                                              delimiter=",", dtype=np.float32), 1, axis=1)
                           for part in ("tra", "tes")]
        else:
            train, test = [np.loadtxt(io.BytesIO(archive.read(f"{name}_{part}.txt")), dtype=np.float32)
                           for part in ("TRAIN", "TEST")]
    patch_size = 8 if name == "Optdigits" else PATCH
    labels = np.unique(train[:, 0])
    rng = np.random.default_rng(SPLIT_SEED)
    val, fit = [], []
    for label in labels:
        indices = rng.permutation(np.flatnonzero(train[:, 0] == label))
        count = max(1, round(0.2 * len(indices)))
        val.extend(indices[:count])
        fit.extend(indices[count:])
    mean, std = train[fit, 1:].mean(), train[fit, 1:].std()

    def tensors(rows):
        x = (rows[:, 1:] - mean) / max(std, 1e-8)
        if x.shape[1] % patch_size or not np.isin(rows[:, 0], labels).all():
            raise ValueError("Unexpected sequence length or class")
        return (torch.from_numpy(x.copy()).reshape(len(x), -1, patch_size),
                torch.from_numpy(np.searchsorted(labels, rows[:, 0]).astype(np.int64)))

    return [tensors(train[fit]), tensors(train[val]), tensors(test)], len(labels)


class PatchEncoder(nn.Module):
    def __init__(self, patch_size):
        super().__init__()
        self.linear = nn.Linear(patch_size, 4 * MOD_DIM)

    def forward(self, obs):
        return self.linear(obs["patch"]).relu().reshape(-1, 4, MOD_DIM)


class SequenceFreeTopo(FreeTopoCAN):
    @staticmethod
    def observation_target(obs):
        return obs["patch"]


def attach_heads(model, classes, patch_size):
    features = model.action_head.in_features
    model.encoder = PatchEncoder(patch_size)
    model.action_head = nn.Linear(features, classes)
    model.world_head = nn.Linear(features, patch_size)
    del model.log_std  # The benchmark uses deterministic classification logits.
    return model


def freetopo(adaptive, classes, patch_size):
    model = SequenceFreeTopo(M=16, d=12, r=4, K=4, mod_dim=MOD_DIM, fwp_dim=4,
                             use_input_ema=True, use_pred_err=True, use_block_fwp=True,
                             use_signed_graph=True, use_adaptive_k=adaptive,
                             k_min=2, k_max=8, k_target=4)
    model.err_router = nn.Linear(patch_size, model.M)
    model.err_proj = nn.Linear(patch_size, 4 * MOD_DIM)
    nn.init.zeros_(model.err_router.weight)
    nn.init.zeros_(model.err_router.bias)
    nn.init.normal_(model.err_proj.weight, std=0.02)
    nn.init.zeros_(model.err_proj.bias)
    return attach_heads(model, classes, patch_size)


def baseline(name, classes, target, patch_size):
    def build(width, hidden):
        if name == "transformer":
            core = CausalTransformer(M=1, mod_dim=MOD_DIM, n_heads=4, n_layers=2,
                                     d_model=width, mlp_hidden=hidden)
        else:
            core = MambaSSM(M=1, mod_dim=MOD_DIM, n_layers=2, d_state=8,
                            dt_rank=4, d_model=width)
        return attach_heads(core, classes, patch_size)

    # Match the actual classifier sizes, including both heads. Size selection uses no data.
    with torch.random.fork_rng(devices=[]):
        if name == "transformer":
            widths = range(8, 81, 8)
            width = min(widths, key=lambda w: abs(parameter_count(build(w, round(8*w/3))) - target))
            one = parameter_count(build(width, 1))
            hidden = max(1, round(1 + (target - one) / (6 * width)))
        else:
            width = min(range(8, 81), key=lambda w: abs(parameter_count(build(w, 0)) - target))
            hidden = 0
    return build(width, hidden)


def forward(model, x, readout="mean"):
    state = model.initial_state(x.shape[0])
    logits, predictions, wakes, probs = [], [], [], []
    for patch in x.unbind(1):
        out = model.step({"patch": patch}, state)
        state = out.state
        logits.append(model.pre_action)
        predictions.append(out.world_pred)
        if isinstance(model, FreeTopoCAN):
            wakes.append(out.hard_det)
            probs.append(out.wake_probs)
    scores = torch.stack(logits).mean(0)
    if readout == "mean_last":
        scores = 0.5 * (scores + logits[-1])
    elif readout != "mean":
        raise ValueError(f"Unknown readout: {readout}")
    next_loss = F.mse_loss(torch.stack(predictions[:-1], dim=1), x[:, 1:])
    if wakes:
        hard = torch.stack(wakes)
        route_loss = model.routing_regularizer(hard, torch.stack(probs))
        mean_k = hard.float().sum(-1).mean()
    else:
        route_loss = scores.new_zeros(())
        mean_k = None
    return scores, next_loss, route_loss, mean_k


@torch.no_grad()
def evaluate(model, dataset, readout="mean", *, return_predictions=False):
    model.eval()
    x, y = dataset
    preds, k_sum = [], 0.0
    for chunk in x.split(64):
        logits, _, _, k = forward(model, chunk, readout)
        preds.append(logits.argmax(1))
        if k is not None:
            k_sum += float(k) * len(chunk)
    pred = torch.cat(preds)
    confusion = torch.bincount(y * model.action_head.out_features + pred,
                               minlength=model.action_head.out_features**2)
    metrics = dict(correct=int((pred == y).sum()), count=len(y), accuracy=float((pred == y).float().mean()),
                   confusion=confusion.reshape(model.action_head.out_features, -1).tolist(),
                   mean_k=k_sum / len(y) if isinstance(model, FreeTopoCAN) else None)
    return (metrics, pred) if return_predictions else metrics


def train(name, arch, seed, data, classes, device):
    torch.manual_seed(seed)
    patch_size = data[0][0].shape[-1]
    steps = 240 if name == "Optdigits" else STEPS
    with torch.random.fork_rng(devices=[]):
        target = parameter_count(freetopo(True, classes, patch_size))
    model = (freetopo(arch == "adaptive", classes, patch_size) if arch in ("fixed", "adaptive")
             else baseline(arch, classes, target, patch_size)).to(device)
    num_params = parameter_count(model)
    if abs(num_params / target - 1) > 0.05:
        raise ValueError(f"Parameter mismatch: {num_params} vs {target}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    x, y = data[0]
    batches = torch.Generator().manual_seed(10000 + seed)
    history, best_score = [], -1
    start = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        ids = torch.randint(len(x), (BATCH,), generator=batches).to(device)
        logits, next_loss, route_loss, _ = forward(model, x[ids])
        loss = F.cross_entropy(logits, y[ids]) + 0.1 * next_loss + 0.1 * route_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % (steps // 4) == 0:
            val = evaluate(model, data[1])
            history.append(dict(step=step, val=val, train_batch_loss=float(loss.detach())))
            if val["correct"] > best_score:
                best_score, best_step = val["correct"], step
                best = copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    test = evaluate(model, data[2])
    return dict(dataset=name, model=arch, seed=seed, parameters=num_params, steps=steps,
                train_size=len(y), batch=BATCH, lr=LR, split_seed=SPLIT_SEED,
                best_step=best_step, validation=history, test=test, seconds=time.perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home()/".cache"/"agtc-ucr")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=ARCHIVES, default=list(ARCHIVES))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    directory = Path(__file__).resolve().parent
    sources = {f: hashlib.sha256((directory/f).read_bytes()).hexdigest() for f in
               (Path(__file__).name, "baselines.py", "freetopo_can.py", "micro_agtc.py")}
    for name in args.datasets:
        data, classes = load_data(name, args.cache)
        data = [(x.to(args.device), y.to(args.device)) for x,y in data]
        for seed in args.seeds:
            for arch in args.models:
                result = train(name, arch, seed, data, classes, args.device)
                result.update(source_sha256=sources, archive_sha256=ARCHIVES[name],
                              device=args.device, machine=platform.machine(), torch=str(torch.__version__),
                              threads=args.threads, patch_size=data[0][0].shape[-1])
                path = args.out/f"{name}_{arch}_{seed}.json"
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
                os.replace(tmp, path)
                print(name, seed, arch, result["test"]["correct"], "/", result["test"]["count"],
                      f'{result["seconds"]:.1f}s', flush=True)


if __name__ == "__main__":
    main()
