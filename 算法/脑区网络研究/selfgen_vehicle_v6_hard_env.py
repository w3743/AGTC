"""Offline 5 Hz field model with intermittent visual orders and corrupted LiDAR."""
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import NamedTuple

import torch

import selfgen_vehicle_v5_env as env
import selfgen_vehicle_v5_control as legacy

SWAPS = ("swap_cue_a", "swap_cue_b", "swap_cue_c")
OFFSETS_X = (1.75, 2.76, 3.77, 4.78) * 2
OFFSETS_Y = (-.72,) * 4 + (.72,) * 4


@dataclass
class Scene:
    base: env.Scene
    cues: torch.Tensor
    timer: torch.Tensor
    display: torch.Tensor
    dropout: torch.Tensor
    spikes: torch.Tensor
    patch: torch.Tensor
    slip: torch.Tensor
    horizon: int
    intervention: str | None
    shift: str | None


def sample(batch, seed, device="cpu", split="train", duration=512, intervention=None,
           shift=None, severe=False, healthy=False):
    if duration not in (384, 512) or intervention not in (None, *SWAPS, "relocate_decoy_charger"):
        raise ValueError((duration, intervention))
    base = env.sample(batch, seed, device, split, duration=duration, shift=shift)
    rng = torch.Generator().manual_seed(seed + 1_348_129)
    u = torch.rand((16, batch), generator=rng).to(device)
    exit_x = (54.8 if duration == 384 else 65.2) + 1.8 * (u[0] - .5)
    obstacles = base.obstacle.clone()
    obstacles[..., 0] = env.ENTRY + (exit_x-env.ENTRY)[:, None] * (
        (obstacles[..., 0]-env.ENTRY) / (base.exit-env.ENTRY)[:, None])
    goals = torch.stack((exit_x[:, None] + u.new_tensor(OFFSETS_X),
                         base.row[:, None] + u.new_tensor(OFFSETS_Y)), -1)
    cues = (u[1:4].T < .5).long()
    if intervention in SWAPS:
        cues[:, SWAPS.index(intervention)] ^= 1
    palette = u.new_tensor((((.89,.27,.17),(.16,.29,.93)), ((.84,.31,.65),(.22,.89,.27)),
                            ((.91,.74,.18),(.27,.44,.88))))
    colors = palette[torch.arange(3, device=device), cues]
    if shift == "rule":
        colors[:, 0] = colors[:, 0] * .53 + u.new_tensor((.30,.04,.27))
    display = torch.cat((colors, (.27+.05*u[4:7].T)[..., None]), -1)
    timer = torch.stack((torch.zeros_like(cues[:, 0]), (140 + 121*u[7]).long(),
                         ((267 if duration == 384 else 313) + (16 if duration == 384 else 25)*u[8]).long()), -1)
    # Model a sensor's invalid return and its independent impulsive outliers.
    p = .34 if severe else .15
    dropout = (torch.rand((duration, batch, 16), generator=rng) < p).to(device)
    raw_spikes = torch.rand((2, duration, batch, 16), generator=rng)
    spikes = torch.where(raw_spikes[0] < (.023 if severe else .009),
                        .015 + .97*raw_spikes[1], -1.).to(device)
    locations = u.new_tensor((.20, .51, .72, .88)) + .045*(u[9:13].T-.5)
    patch = env.ENTRY + (exit_x-env.ENTRY)[:, None] * locations
    slip = .15 * (2 * torch.rand((batch, 4, 2), generator=rng).to(device)-1)
    camera = base.camera_objects.clone()
    # Render the inherited physical dock and decoy with independent order beacons.
    camera[:, :2, 0] = -50
    if intervention == "relocate_decoy_charger":
        camera[:, 3, 0] += .44
    base = replace(base, exit=exit_x, goals=goals, obstacle=obstacles, cues=cues,
                   camera_objects=camera, fault=base.fault & (shift == "fault"),
                   drag=.45 if shift == "fault" else 1.)
    if healthy:
        slip.zero_()
    return Scene(base, cues, timer, display, dropout, spikes, patch, slip, duration, intervention, shift)


def target_class(s):
    a, b, c = s.cues.unbind(-1)
    return 4 * (a ^ s.base.rule) + 2*b + c


def frame(q, s, t):
    obs = env.observe(q, s.base, t)
    age = t-s.timer
    lit = (age >= 0) & (age < 4)
    beacon = (lit[..., None] * s.display).sum(1)
    rgb = obs[:, :24].unflatten(-1, (6, 4))
    # One fixed camera sector observes the beacon. Other sectors preserve docking RGBD.
    sector = torch.where(lit.any(-1, keepdim=True), beacon, rgb[:, 2])
    rgb = torch.cat((rgb[:, :2], sector[:, None], rgb[:, 3:]), 1).flatten(1)
    ti = t.reshape(1) if isinstance(t, torch.Tensor) else torch.tensor([t], device=obs.device)
    valid = s.dropout.index_select(0, ti).squeeze(0)
    spike = s.spikes.index_select(0, ti).squeeze(0)
    ranges = torch.where(spike >= 0, spike, obs[:, 24:40])
    ranges = torch.where(valid, -1., ranges)
    return torch.cat((rgb, ranges, obs[:, 40:]), -1)


def ground_rates(q, s):
    in_patch = (q.x[:, None] - s.patch).abs() < .72
    rates = s.base.traction[:, None] * (1 + (in_patch[..., None]*s.slip).sum(1))
    fault = s.base.fault & (q.x > env.ENTRY + (s.base.exit-env.ENTRY)*s.base.fault_fraction)
    return rates * torch.stack((torch.where(fault, s.base.drag, 1.), torch.ones_like(q.x)), -1)


def teacher(q, s):
    goal = s.base.goals.gather(1, target_class(s)[:, None, None].expand(-1, 1, 2)).squeeze(1)
    dock = s.base.low & ~q.charged
    post = q.x > s.base.exit + .48
    tx = torch.where(dock, s.base.pads[:, 0, 0], torch.where(post, goal[:, 0], q.x+.9))
    ty = torch.where(dock, s.base.pads[:, 0, 1], torch.where(post, goal[:, 1], s.base.row))
    rates = ground_rates(q, s)
    limit = torch.where(dock | post, .79, torch.minimum(.95*torch.ones_like(q.x), 1.59*rates.amin(-1)))
    distance2 = (tx-q.x).square()+(ty-q.y).square()
    stop = ((dock | post) & (distance2 < .094**2)) | q.hit | (q.first_stop >= 0)
    v, yaw, _ = env.brake_to_waypoint(q.x, q.y, q.heading, tx, ty, limit, stop)
    return (env.tracks(v, yaw) / rates).clamp(-1.65, 1.65)


def advance(q, action, s, t):
    p = s.base
    active = ~q.hit & (q.first_stop < 0)
    action = torch.where(active[:, None], action.clamp(-1.65, 1.65), 0.)
    encoder = torch.stack((q.left, q.right), -1)
    encoder = encoder + (.84*(action-encoder)).clamp(-.44,.44)
    left, right = encoder.unbind(-1)
    ground_l, ground_r = (encoder*ground_rates(q, s)).unbind(-1)
    v = (ground_l+ground_r)*.5
    omega = (ground_r-ground_l)/env.TRACK_GAUGE
    yaw = q.heading + .5*env.DT*omega
    dx, dy = env.DT*v*yaw.cos(), env.DT*v*yaw.sin()
    x, y, heading = q.x+dx, q.y+dy, q.heading+env.DT*omega
    gap = torch.minimum(env.clearance(x,y,heading,p),
                        env.clearance(q.x+dx*.5,q.y+dy*.5,yaw,p))
    hit = q.hit | (gap <= 0)
    xy = torch.stack((x,y), -1)
    charge = ((xy-p.pads[:,0]).square().sum(-1) < .255**2) & (v.abs()<.12) & ~hit
    soc = (q.soc + charge*.055 - .00016*v.abs()).clamp(0,1)
    charged = q.charged | (soc >= env.CHARGE_DONE)
    entered = q.entered | (x+env.HALF_LENGTH >= env.ENTRY)
    exited = q.exited | ((x-env.HALF_LENGTH > p.exit) & ~hit)
    d = (xy[:,None]-p.goals).square().sum(-1)
    stop = exited & (d.amin(-1)<.29**2) & (v.abs()<.13) & ~hit
    first = torch.where((q.first_stop<0)&stop,d.argmin(-1),q.first_stop)
    return env.State(x,y,heading,left,right,omega,env.DT*(left+right)*.5,
                     torch.zeros_like(dy),soc,charge,charged,q.shade,hit,entered,exited,first,
                     torch.minimum(q.min_gap,gap))


def outcomes(q, s):
    correct = q.first_stop == target_class(s)
    return dict(safe_arrival=correct & ~q.hit & (~s.base.low | q.charged),
                row_clear=q.exited & ~q.hit, low_charge=s.base.low & q.charged,
                correct_exit=correct, stopped=q.first_stop >= 0, low=s.base.low,
                collision=q.hit)


@lru_cache
@torch.inference_mode(False)
def offsets(device, dtype):
    return (torch.tensor(OFFSETS_X, device=device, dtype=dtype),
            torch.tensor(OFFSETS_Y, device=device, dtype=dtype))


class Servo(NamedTuple):
    geometry: legacy.Servo
    last: torch.Tensor
    older: torch.Tensor
    absent: torch.Tensor


def reset(obs):
    p = legacy.reset(obs)
    last = torch.ones_like(obs[:,24:40])
    return Servo(p._replace(goal=obs.new_zeros((len(obs),8))), last, last.clone(), p.x*0)


def action(obs, state, logits, residual):
    ranges = obs[:,24:40]
    previous = state.geometry
    missing = ranges < 0
    imputed = torch.where(missing, state.last, ranges)
    smooth = torch.stack((imputed, state.last, state.older)).median(0).values
    # Exclude a dropped ray from exit evidence and require repeated observations.
    side_index = legacy.constants(obs.device, obs.dtype)[2]
    side = ranges.index_select(1, side_index)
    clear = ((side >= .19) | (side < 0)).all(-1) & (side >= .19).any(-1)
    absent = torch.where(clear & previous.row, state.absent+1, 0.)
    p, heading, charging = legacy.update(torch.cat((obs[:, :24], smooth, obs[:,40:]), -1), previous)
    degrees = legacy.constants(obs.device, obs.dtype)[0]
    angles = torch.deg2rad(degrees) + heading[:,None]
    measured = ranges * env.RANGE
    px, py = measured * angles.cos(), measured * angles.sin()
    valid = (ranges > .012) & (ranges < .98) & (px > .13)
    axial = (px[:,:,None]-px[:,None,:]).abs() < .037
    bulk = (axial & valid[:,None,:]).sum(-1) >= 2
    supported = valid & ~bulk
    candidates = py[:,:,None]-py[:,None,:]
    pair = supported[:,:,None] & supported[:,None,:] & ((candidates-.8).abs()<.055)
    center = p.y[:,None,None]+.5*(py[:,:,None]+py[:,None,:])
    weight = pair * (1./(1.+(center-previous.center[:,None,None]).abs()*5.))
    proposed = (center*weight).sum((1,2))/weight.sum((1,2)).clamp_min(.01)
    approach_center = torch.where(pair.any((1,2)),torch.lerp(previous.center,proposed,.25),
                                  torch.lerp(previous.center,p.center,.045))
    p = p._replace(center=torch.where(previous.row,p.center,approach_center))
    # Geometry receives sanitized streams while the learned model sees the original measurements.
    # Keep the original exit reading only after corroboration. False negatives are recoverable.
    mark = torch.where((previous.exit_mark < 0) & (absent >= 3), p.x - .31, previous.exit_mark)
    dock = p.low & ~p.full
    post = (mark >= 0) & (p.x-mark > .57)
    soft = logits.softmax(-1)
    hard = torch.zeros_like(soft).scatter(1, logits.argmax(-1,keepdim=True),1.)
    goal = torch.where(p.goal_ready[:,None],p.goal,hard + (soft-soft.detach()))
    ox, oy = offsets(obs.device, obs.dtype)
    tx = torch.where(dock,p.dock_x,torch.where(post,mark + goal @ ox,p.x+.95))
    ty = torch.where(dock,p.dock_y,torch.where(post,p.center + goal @ oy,p.center))
    pad_distance = ((tx-p.x).square()+(ty-p.y).square()+1e-8).sqrt()
    stop = (dock & charging) | ((dock | post) & (pad_distance<.083))
    limit = torch.where(dock | post,.75,torch.where(p.row,.92,.55))
    v, yaw, _ = env.brake_to_waypoint(p.x,p.y,heading,tx,ty,limit,stop)
    yaw = torch.where(dock | post,yaw,torch.where(p.row,.78*yaw, 2.15*torch.atan2(ty-p.y,torch.full_like(ty,1.20))-1.65*heading))
    motor = env.tracks(v+.07*residual[:,0]*~stop,yaw+.24*residual[:,1]*~stop)
    rates = torch.stack((p.left_gain, torch.full_like(p.left_gain,.955)),-1)
    p = p._replace(exit_mark=mark, goal=goal, goal_ready=p.goal_ready | post)
    return (motor/rates).clamp(-1.65,1.65), Servo(p,imputed,state.last,absent)

