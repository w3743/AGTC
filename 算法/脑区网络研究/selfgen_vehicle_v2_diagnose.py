"""Locate failure phases on the seed-0 development set."""

import argparse
from dataclasses import fields
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import selfgen_vehicle_env as env
import selfgen_vehicle_study as v1
from selfgen_vehicle_v2_study import DEVELOPMENT_SEED, RUN, collect, load_model, write


PROBE_HOLDOUTS = (2_040_713, 2_101_341)


def audit_progress(model, scene):
    trace = {}
    _, metrics, _ = collect(
        model, scene, 256, seed=6059, mode="teacher" if model is None else "policy",
        near_weight=0, graph=True, trace=trace,
    )
    state = trace["final"]
    values = {
        field.name: torch.cat((history, getattr(state, field.name)[None]))
        for field, history in zip(fields(env.State), trace["history"], strict=True)
    }
    x, y, collisions = (values[key] for key in ("x", "y", "collisions"))
    grid = torch.arange(x.shape[0], device=x.device)[:, None]
    first_hit = (collisions > 0).to(torch.int32).argmax(0)
    hit_x = x.gather(0, first_hit[None]).squeeze(0)
    candidate = torch.hypot(x[:, :, None] - scene.targets[..., 0], y[:, :, None] - scene.targets[..., 1])
    qualifying = (candidate < 0.43) & (values["v"].abs()[:, :, None] < 0.42)
    reached_either = qualifying.any((0, 2))
    first_wall_time = ((x >= 4.5) * grid.gt(0)).to(torch.int32).argmax(0)
    stages = {
        "entered_row": (x >= 4.5).any(0), "exited_row": (x >= 10.31).any(0), "reached_either": reached_either,
        "first_hit_before_row": (first_hit > 0) & (hit_x <= 4.5),
        "first_hit_in_row": (first_hit > 0) & (hit_x > 4.5) & (hit_x < 10),
        "first_hit_after_row": (first_hit > 0) & (hit_x >= 10),
        "first_hit_in_first_aisle_half": (first_hit > 0) & (hit_x > 4.5) & (hit_x < 7.25),
        "first_hit_in_second_aisle_half": (first_hit > 0) & (hit_x >= 7.25) & (hit_x < 10),
        "passed_nominal_target_x": (x >= scene.targets[..., 0].amin(-1)).any(0),
        "reached_expected": state.success,
        "collision_free": state.collisions == 0,
        "charged": state.charged,
        "departed": state.depart,
        "safe_reached": (state.collisions == 0) & state.success,
    }
    groups = {
        "all": torch.ones_like(scene.has_fault), "low": scene.low_battery, "normal": ~scene.low_battery,
        "fault": scene.has_fault, "layout2": scene.layout == 2, "layout3": scene.layout == 3,
    }
    breakdown = {}
    for key, mask in groups.items():
        count = int(mask.sum())
        counts = {stage: int((values & mask).sum()) for stage, values in stages.items()}
        move = x[-1, mask] - x[0, mask]
        entering = mask & stages["entered_row"]
        breakdown[key] = {
            "n": count, "counts": counts, "mean_final_dx": float(move.mean()) if count else None,
            "entered_median_step": float(first_wall_time[entering].float().quantile(.5)) if entering.any() else None,
        }
    return {"metrics": metrics, "failure_phases": breakdown}


def cue_probe(device):
    """Decode the requested target side from raw sensor windows on teacher traces."""
    def corpus(batch, split, seed):
        scene = v1.one_scenario(batch, 160, split, device, seed)
        data, _, _ = collect(None, scene, 160, seed=seed + 1, mode="teacher", near_weight=0, graph=True)
        return data[0], (scene.query ^ scene.cue_swap).long()

    train, target = corpus(4096, "train", 2_572_069)
    unseen = [corpus(1024, "unseen", seed) for seed in (2_728_383, 2_834_033)]
    rng = torch.Generator(device=device).manual_seed(48963)
    torch.manual_seed(48962)
    result = {"sample_train": len(target), "sample_per_holdout": 1024, "models": {}}
    for name, begin, end in (("early_raw", 0, 16), ("blackout_control", 34, 47)):
        def matrix(x):
            return x[:, begin:end].flatten(1)

        features = matrix(train)
        mean, scale = features.mean(0), features.std(0).clamp_min(0.035)
        x = (features - mean) / scale
        model = nn.Sequential(nn.Linear(x.shape[1], 128), nn.GELU(), nn.Linear(128, 96),
                              nn.GELU(), nn.Linear(96, 2)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, fused=x.is_cuda)
        for _ in range(360):
            rows = torch.randint(len(x), (192,), device=device, generator=rng)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[rows]), target[rows])
            loss.backward()
            optimizer.step()
        scores = []
        with torch.inference_mode():
            for raw, labels in unseen:
                output = model((matrix(raw) - mean) / scale)
                scores.append({"correct": int((output.argmax(1) == labels).sum()), "n": len(labels)})
        result["models"][name] = {"start": begin, "end_exclusive": end, "holdouts": scores}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--holdouts", action="store_true")
    parser.add_argument("--cue-probe", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.cue_probe:
        result = cue_probe(args.device)
        write(RUN / "selfgen_vehicle_v2_cue_probe.json", result)
        return
    if args.checkpoint is None:
        parser.error("Supply a checkpoint or choose --cue-probe")
    model = load_model(args.checkpoint, args.device)
    scene = v1.one_scenario(384, 256, "unseen", args.device, DEVELOPMENT_SEED)
    result = audit_progress(model, scene)
    if args.holdouts:
        result["exploratory_holdouts"] = {}
        for key in PROBE_HOLDOUTS:
            test = v1.one_scenario(512, 256, "unseen", args.device, key)
            result["exploratory_holdouts"][str(key)] = audit_progress(model, test)["metrics"]
    output = args.checkpoint.with_name(args.checkpoint.stem + "_diagnose.json")
    write(output, result)


if __name__ == "__main__":
    main()
