"""Teacher and raw-sensor geometry validation, separate from learned models."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

import selfgen_vehicle_v5_control as control
import selfgen_vehicle_v5_env as env


@torch.inference_mode()
def diagnose(batch, device, split, seed, duration=None, mode="teacher", shift=None, trace=False):
    s = env.sample(batch, seed, device, split, duration=duration, shift=shift)
    q = env.reset(s)
    obs = env.observe(q, s, 0)
    servo = control.reset(obs)
    cues = torch.zeros_like(s.cues, dtype=torch.bool)
    known = torch.zeros_like(cues)
    rule = torch.zeros_like(s.low)
    entered_error = torch.full_like(s.row, torch.nan)
    first_hit_x = entered_error.clone()
    impact_after_fault = entered_error.clone()
    fault_tick = torch.full_like(s.duration, -1)
    entry_center_error = entered_error.clone()
    blank = torch.zeros_like(s.duration)
    visited_pre = torch.zeros_like(s.low)
    trace_rows = []
    for t in range((duration or 160) * 2 + 100):
        if mode == "teacher":
            act = env.teacher(q, s)
        else:
            red, green, blue, _ = obs[:, :24].unflatten(-1, (6, 4)).unbind(-1)
            red_panel = (red > .89) & (green < .23) & (blue < .23)
            blue_panel = (red < .2) & (green < .30) & (blue > .89)
            green_panel = (red < .2) & (green > .84) & (blue < .35)
            yellow_panel = (red > .90) & (green > .72) & (blue < .25)
            scan = torch.stack((blue_panel.any(-1), yellow_panel.any(-1)), -1)
            seen = torch.stack(((red_panel | blue_panel).any(-1),
                                (green_panel | yellow_panel).any(-1)), -1)
            known |= seen
            cues = torch.where(seen, scan, cues)
            rule |= ((red > .4) & (red < .52) & (blue > .87)).any(-1)
            selected = (cues[:, 0] ^ rule).long() * 2 + cues[:, 1].long()
            if mode == "servo_oracle_bits":
                selected = env.target_class(s)
            logits = F.one_hot(selected, 4).float() * 12
            act, servo = control.action(obs, servo, logits, obs[:, :2] * 0)
        step = env.advance(q, act, s, t)
        fault_on = s.fault & (q.x > env.ENTRY + (s.exit - env.ENTRY) * s.fault_fraction)
        fault_tick = torch.where(fault_on & (fault_tick < 0), t, fault_tick)
        entered_error = torch.where(~q.entered & step.entered, (step.y - s.row).abs(), entered_error)
        pre = (q.x > env.ENTRY - .7) & ~visited_pre
        entry_center_error = torch.where(pre, (servo.center - servo.y - (s.row - q.y)).abs(),
                                         entry_center_error)
        visited_pre |= pre
        first_hit_x = torch.where(~q.hit & step.hit, step.x, first_hit_x)
        impact_after_fault = torch.where(~q.hit & step.hit & (fault_tick >= 0),
                                         (t - fault_tick).float(), impact_after_fault)
        blank += env.camera_blackout(q, s, t)
        q = step
        obs = env.observe(q, s, t + 1)
        if trace and t % 4 == 0:
            trace_rows.append([t, *[round(float(x[0]), 3) for x in
                (q.x, q.y, q.heading, q.soc, servo.center, servo.x, servo.y, servo.dock_x,
                 servo.dock_y, servo.exit_mark, servo.left_gain, q.first_stop, q.hit)]])
    results = env.outcomes(q, s)
    metrics = {name: int(mask.sum()) for name, mask in results.items()}
    def finite(value):
        n = float(value)
        return n if math.isfinite(n) else None

    metrics.update(n=batch, mode=mode, split=split, seed=seed, blackout=duration,
                   shift=shift, both_visual_cues=int(known.all(-1).sum()),
                   entry_lateral_median=finite(entered_error.nanmedian()),
                   pre_entry_center_error_median=finite(entry_center_error.nanmedian()),
                   entry_hits=int((first_hit_x < 5.5).sum()),
                   hit_x_median=finite(first_hit_x.nanmedian()),
                   collision_within_4_steps_of_fault=int((impact_after_fault <= 4).sum()),
                   fault_to_collision_steps_median=finite(impact_after_fault.nanmedian()),
                   min_gap_median=float(q.min_gap.median()),
                   effective_blackout_min=int(blank[q.exited].min()) if q.exited.any() else None,
                   means=[float(item.mean()) for item in (q.x, q.y, q.soc, servo.exit_mark)])
    if trace:
        metrics["trace"] = trace_rows
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--device", default="cpu")
    p.add_argument("--split", default="unseen")
    p.add_argument("--seed", type=int, default=880109)
    p.add_argument("--duration", type=int)
    p.add_argument("--shift", choices=("rule", "fault"))
    p.add_argument("--trace", action="store_true")
    p.add_argument("--mode", choices=("teacher", "servo_oracle_bits", "raw_servo", "all"), default="all")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    modes = ("teacher", "servo_oracle_bits", "raw_servo") if args.mode == "all" else (args.mode,)
    results = [diagnose(args.batch, args.device, args.split, args.seed, args.duration, mode,
                        args.shift, args.trace) for mode in modes]
    print(json.dumps(results, indent=2))
    if args.output:
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
