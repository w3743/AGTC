"""Instrument original v5 checkpoints on the original paired severe-fault scenes."""
from pathlib import Path
import torch
import selfgen_vehicle_v5_env as env
import selfgen_vehicle_v5_control as control
from selfgen_vehicle_v5_study import (checkpoint_path, load, clone_state, copy_state,
                                     save_json, sha256)
from selfgen_vehicle_v5_models import Columns, MODELS

RUN = Path(__file__).parent / "runs/selfgen_vehicle_v6"


@torch.inference_mode()
def probe(model, scene, zero_residual=False, hold_route=False):
    q = clone_state(env.reset(scene))
    x = env.observe(q, scene, 0)
    p, state = clone_state(control.reset(x)), clone_state(model.initial(x))
    w = model.prepare()
    tick = torch.zeros((), device=x.device, dtype=torch.long)
    onset = torch.full_like(scene.duration, -1)
    impact = onset.clone()
    last_route = x.new_zeros((len(x), 16))
    onset_route = last_route.clone()
    trace = x.new_zeros((len(x), 5, 11))
    samples = torch.zeros_like(trace[..., 0], dtype=torch.bool)

    def step():
        x = env.observe(q, scene, tick)
        fault = scene.fault & (q.x > env.ENTRY + (scene.exit-env.ENTRY)*scene.fault_fraction)
        now = fault & (onset < 0)
        onset.copy_(torch.where(now, tick, onset))
        onset_route.copy_(torch.where(now[:, None], last_route, onset_route))
        age = tick-onset
        if hold_route:
            frozen = (onset >= 0) & (age <= 4)
            # Per-episode intervention applied to v5's score with a forward prehook.
            model.routing_offset = 100 * onset_route * frozen[:, None]
        y, next_state = model(x, state, w)
        residual = y.residual * (not zero_residual)
        act, nxt_p = control.action(x, p, y.goal, residual)
        nxt = env.advance(q, act, scene, tick)
        collision = nxt.hit & ~q.hit
        impact.copy_(torch.where(collision, tick, impact))
        ideal = env.teacher(q, scene)
        turn = act[:, 1]-act[:, 0]
        ideal_turn = ideal[:, 1]-ideal[:, 0]
        if isinstance(model, Columns):
            changed = (y.route != last_route).any(-1).float()
            overlap = (y.route * onset_route).sum(-1)
            last_route.copy_(y.route)
        else:
            changed = overlap = torch.zeros_like(turn)
        row = torch.stack((residual[:, 1], nxt_p.left_gain, turn, ideal_turn,
                           (turn-ideal_turn).abs(), x[:, 43], q.heading, nxt.min_gap,
                           changed, overlap, collision.float()), -1)
        for dt in range(5):
            eligible = (age == dt) & (onset >= 0) & ~q.hit
            samples[:, dt].logical_or_(eligible)
            trace[:, dt].copy_(torch.where(eligible[:, None], row, trace[:, dt]))
        copy_state(q, nxt)
        copy_state(p, nxt_p)
        copy_state(state, next_state)
        tick.add_(1)

    aux = torch.cuda.Stream()
    aux.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(aux):
        step()
    torch.cuda.current_stream().wait_stream(aux)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for dst, src in ((q, env.reset(scene)), (p, control.reset(x)), (state, model.initial(x))):
        copy_state(dst, src)
    tick.zero_()
    for tensor in (last_route, onset_route, trace, samples):
        tensor.zero_()
    onset.fill_(-1)
    impact.fill_(-1)
    for _ in range(632):
        graph.replay()
    if hold_route:
        model.routing_offset = model.routing_offset.new_zeros(16)
    o = env.outcomes(q, scene)
    crash_ages = (impact-onset)[(impact >= onset) & (onset >= 0)]
    return dict(n=len(x), safe=int(o["safe_arrival"].sum()), collision=int(o["collision"].sum()),
                median_fault_to_collision=int(crash_ages.median()) if len(crash_ages) else None,
                crash_age_0_to_4=[int((crash_ages == i).sum()) for i in range(5)],
                reached_fault=int((onset >= 0).sum()), onset_mean=[
        dict(tick=i, n=int(samples[:,i].sum()),
             diagnostics=trace[samples[:, i], i].mean(0).tolist() if samples[:,i].any() else None)
        for i in range(5)])


def main():
    RUN.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    results = []
    for seed in range(3):
        scene_seed = 81_203_219 + 3_900_007 * seed + 99_721
        scene = env.sample(256, scene_seed, "cuda", "unseen", duration=256, shift="fault")
        for name in (MODELS[0], MODELS[2], MODELS[3]):
            path = checkpoint_path(name, seed, "final")
            model, _ = load(path, "cuda")
            row = dict(model=name, seed=seed, scene_seed=scene_seed, checkpoint_sha256=sha256(path),
                       original=probe(model, scene), zero_motor_residual=probe(model, scene, zero_residual=True))
            if isinstance(model, Columns):
                row["hold_prefault_route_through_tick_four"] = probe(model, scene, hold_route=True)
            results.append(row)
            print(seed, name, row["original"]["safe"], row["original"]["collision"], flush=True)
    save_json(RUN / "diagnosis_v5_fault.json", dict(rows=results, diagnostics=[
        "learned yaw residual [-1,1]", "shared servo estimated left gain", "track command R-L",
        "teacher track command R-L", "absolute R-L error", "available yaw rate", "pre-action heading",
        "swept minimum gap", "fraction with any routing switch", "overlap with prefault top 3",
        "collision at tick"], onset_definition="t=0 is the first action affected by the fault; its sensor effect arrives at t=1",
        v5_yaw_authority_rad_s=.085, v5_speed_authority_m_s=.035,
        v5_adaptation="Extension freezes baseline, trains four low-use columns and hard-coded event gates"))


if __name__ == "__main__":
    main()

