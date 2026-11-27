"""No-replay closed-loop adaptation to newly impaired tracks or a revised work order."""

import argparse
import hashlib

import torch
from torch import nn

import selfgen_vehicle_v5_env as env
from selfgen_vehicle_v5_models import H, MODELS
from selfgen_vehicle_v5_study import (
    HORIZON, RUN, TrainGraph, checkpoint_path, evaluate, load, objective, require_gate,
    save_json, sha256, train_scenario,
)


def parameter_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class Extension(nn.Module):
    """Freeze the old computation and recruit a separate 4-column plastic pool."""

    def __init__(self, base, palette):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        usage, indegree = base.ema, base.long_mask.sum(1).float()
        importance = usage / usage.mean() + indegree / indegree.mean()
        self.reserve = importance.argsort()[:4].tolist()
        self.protected = importance.argsort(descending=True)[:8].tolist()
        self.register_buffer("palette", palette)
        self.route = nn.Linear(env.OBS_DIM * 2 + 4, 4)
        self.input = nn.Linear(env.OBS_DIM * 2 + 4, 4 * H)
        self.rec = nn.Parameter(torch.randn(4, H, H) * .04)
        self.register_buffer("mask", torch.zeros(4, H, H, dtype=torch.bool))
        self.register_buffer("priority", torch.zeros_like(self.rec), persistent=False)
        self.budget = 4 * H * 16
        with torch.no_grad():
            mask = base.local_mask[self.reserve].to("cpu")
            weights = base.local[self.reserve].detach().to("cpu")
            rng = torch.Generator().manual_seed(61730 + base.seed)
            indices = torch.rand(mask.shape, generator=rng).masked_fill(~mask, -1.).flatten().topk(
                self.budget // 4).indices
            self.mask.flatten()[indices] = True
            self.rec.copy_(weights * self.mask)
        self.goal = nn.Linear(4 * H, 4)
        self.aux = nn.Linear(4 * H, 2)
        self.motor = nn.Linear(H, 2)
        for head in (self.goal, self.aux, self.motor):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def initial(self, x):
        return (self.base.initial(x), x.new_zeros((len(x), 4, H)), x.new_zeros((len(x), 2)))

    def novelty_flags(self, state):
        return state[-1] > .40

    def prepare(self):
        rec = self.rec * self.mask
        if self.training:
            rec = rec + (self.rec - self.rec.detach()) * ~self.mask
        return self.base.prepare(), rec

    def forward(self, x, state, prepared):
        old, plastic, novelty = state
        legacy, rec = prepared
        output, new_old = self.base(x, old, legacy)
        left, right, _, omega = x[:, 40:44].unbind(-1)
        slip = ((.955 * right - env.TRACK_GAUGE * omega) / left.clamp_min(.38))
        drag_shift = (left > .46) & (right > .35) & (slip < .54)
        color = x[:, :24].unflatten(-1, (6, 4))
        rgb = color[..., :3]
        residual = (rgb[:, :, None, :] - self.palette).square().sum(-1).amin(-1)
        new_order = ((color[..., 3] > 0) & (residual > .12)).any(-1)
        events = torch.stack((drag_shift, new_order), -1)
        novelty = torch.maximum(novelty * .9998, events.to(novelty.dtype))
        enabled = (novelty > .40).any(-1, keepdim=True).float()
        # Reuse the frozen work-order representation, even after the camera
        # loses the two signs. This permits remapping without re-learning them.
        features = torch.cat((x, (x - old[1]).abs(), output.goal.tanh()), -1)
        scores = self.route(features)
        picks = torch.zeros_like(scores).scatter(1, scores.topk(2, dim=-1).indices, 1.)
        if self.training:
            soft = 2 * scores.softmax(-1)
            picks = picks + .32 * (soft - soft.detach())
        norm = plastic * (plastic.square().mean(-1, keepdim=True) + .12).rsqrt()
        rec = torch.bmm(norm.transpose(0, 1), rec.transpose(1, 2)).transpose(0, 1)
        proposal = (self.input(features).unflatten(-1, (4, H)) + rec).tanh()
        plastic = plastic + .28 * (enabled * picks)[..., None] * (proposal - plastic)
        pooled = (plastic * picks[..., None]).sum(1) * .5
        # A novel work-order panel authorizes a larger correction to categorical
        # logits. The isolated drag branch has only the normal readout gain.
        gain = 1. + 4. * (novelty[:, 1:] > .40).float()
        result = output._replace(goal=output.goal + (enabled * gain) * self.goal(plastic.flatten(1)),
                                 aux=output.aux + enabled * self.aux(plastic.flatten(1)),
                                 residual=(output.residual + enabled * self.motor(pooled)).clamp(-1, 1))
        return result, (new_old, plastic, novelty)

    @torch.no_grad()
    def collect(self):
        self.priority.addcmul_(self.rec.grad, self.rec.grad)
        self.rec.grad.masked_fill_(~self.mask, 0.)

    @torch.no_grad()
    def grow(self, optimizer, event):
        size = round(self.budget * (.25 + .75 * event / 4))
        chosen = self.priority.masked_fill(self.mask, -torch.inf).flatten().topk(size - int(self.mask.sum())).indices
        self.mask.flatten()[chosen] = True
        self.rec.flatten()[chosen] = 0.
        for key in ("exp_avg", "exp_avg_sq"):
            optimizer.state[self.rec][key].flatten()[chosen] = 0.
        self.priority.zero_()
        return size


@torch.inference_mode()
def calibrate_palette(seed):
    # Unlabelled, old RGBD snapshot before adaptation. Keep only prototypes.
    scene = env.sample(256, seed)
    x = env.observe(env.reset(scene), scene, 0)[:, :24].reshape(-1, 4)
    entries = x[x[:, 3] > 0, :3].unique(dim=0)
    if len(entries) != 6:
        raise RuntimeError(f"Expected six observed old color prototypes, got {len(entries)}")
    return entries.detach().clone()


def finish_metrics(model, old_scene, new_scene, device):
    def one(s):
        e = evaluate(model, s, graph=device == "cuda", details=True)
        return {key: e[key] for key in ("counts", "metrics", "safe", "charged", "novelty_rate") if key in e}
    model.eval()
    return {"old": one(old_scene), "new": one(new_scene)}


def adaptation_branch(label, name, seed, shift, device, updates, batch, lr):
    path = checkpoint_path(name, seed, label)
    baseline, _ = load(path, device)
    baseline_digest = parameter_digest(baseline)
    adaptive = name == MODELS[0]
    if adaptive:
        palette = calibrate_palette(11_603 + seed).to(device)
        # The prototype tensor must be ordinary storage for CUDA backward.
        model = Extension(baseline, palette.clone()).to(device)
    else:
        model = baseline
    rng = 81_203_219 + 3_900_007 * seed
    old_eval = env.sample(256, rng + 98_201, device, "unseen", duration=256)
    new_eval = env.sample(256, rng + 99_721, device, "unseen", duration=256, shift=shift)
    points = [dict(update=0, **finish_metrics(model, old_eval, new_eval, device))]
    model.train()
    if adaptive:
        model.base.eval()
    tuned = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(tuned, lr=lr, weight_decay=.001, fused=device == "cuda")
    train = TrainGraph(model, train_scenario(batch, rng, device, shift), optimizer, HORIZON) if device == "cuda" else None
    growth = []
    steps = {max(1, round(updates / 2 * j / 4)): j for j in range(1, 5)}
    for step in range(1, updates + 1):
        scene = train_scenario(batch, rng + step * 137, device, shift)
        if (scene.drag, scene.rule) != ((.45, False) if shift == "fault" else (.67, True)):
            raise RuntimeError("Replay invariant violated")
        if train is None:
            optimizer.zero_grad(set_to_none=True)
            stats, _ = objective(model, scene)
            stats[0].backward()
        else:
            stats, _ = train(scene)
        if adaptive:
            model.collect()
        torch.nn.utils.clip_grad_norm_(tuned, 1., error_if_nonfinite=True)
        optimizer.step()
        if adaptive and step in steps:
            growth.append({"step": step, "edges": model.grow(optimizer, steps[step])})
        if step == updates or step in (updates // 4, updates // 2):
            points.append(dict(update=step, loss=float(stats[0].detach()),
                               **finish_metrics(model, old_eval, new_eval, device)))
            model.train()
            if adaptive:
                model.base.eval()
        if adaptive and parameter_digest(model.base) != baseline_digest:
            raise RuntimeError("Old network parameter changed during protected adaptation")
    print(f"{name} s{seed} {shift}: "
          f"{points[0]['new']['metrics']['safe_arrival']:.1%} -> "
          f"{points[-1]['new']['metrics']['safe_arrival']:.1%}", flush=True)
    return {"model": name, "seed": seed, "shift": shift, "checkpoint": sha256(path),
            "old_replay_batches": 0, "updates": updates, "lr": lr, "points": points, "growth": growth,
            "protected_digest": baseline_digest if adaptive else None,
            "reserve_columns": model.reserve if adaptive else None,
            "protected_columns": model.protected if adaptive else None}


def run(label, device, updates, batch, lr):
    import json
    require_gate(label)
    entries = []
    for shift in ("fault", "rule"):
        for seed in range(3):
            for name in (MODELS[0], MODELS[2], MODELS[3]):
                path = RUN / f"selfgen_vehicle_v5_{label}_adapt_{shift}_{name}_s{seed}.json"
                if path.exists():
                    result = json.loads(path.read_text(encoding="utf-8"))
                    if (result["lr"], result["updates"]) != (lr, updates):
                        raise ValueError(f"Adaptation settings differ for {path.name}")
                else:
                    result = adaptation_branch(label, name, seed, shift, device, updates, batch, lr)
                    save_json(path, result)
                entries.append(result)
    save_json(RUN / f"selfgen_vehicle_v5_{label}_adapt.json", entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="final")
    p.add_argument("--device", default="cuda")
    p.add_argument("--updates", type=int, default=24)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--lr", type=float, default=.0015)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.label, args.device, args.updates, args.batch, args.lr)
