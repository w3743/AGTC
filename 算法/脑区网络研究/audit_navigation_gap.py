"""Paired navigation interventions for the Micro-AGTC policy checkpoints."""
import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from baselines import CausalTransformer, FixedRandomSparseCAN, MambaSSM
from freetopo_can import FreeTopoCAN
from micro_agtc import LAYOUT_SPLITS, MicroAGTC, swap_decoy_charger_objects


SEEDS = (731219, 731223)
N = 128


def goal_indices(scene):
    return torch.arange(scene.rule.numel(), device=scene.rule.device), scene.rule


def observe_counts(scene, world, obs):
    rows, rule = goal_indices(scene)
    distances = torch.linalg.vector_norm(scene.objects[:, :2] - world.position[:, None], dim=-1)
    signal = obs["gimbal_cam"].reshape(-1, 8, 4)[:, :, 1:3].amax(1)
    return distances[rows, rule], distances[rows, 1-rule], signal[rows, rule]


def intsum(x):
    return int(x.sum())


def replay(env, model, seed, case):
    scene, world = env.reset(N, generator=torch.Generator(device=env.device).manual_seed(seed), evaluation=True)
    rows, rule = goal_indices(scene)
    high = world.battery >= 0.45
    if case in ("no_occlusion","mute_fast_no_occlusion"):
        scene = scene._replace(occ_end=scene.occ_start)
    visual_scene = None
    if case in ("swap_decoy_charger","swap_cues_only","swap_charge_only"):
        swapped = scene._replace(objects=swap_decoy_charger_objects(scene))
        if case == "swap_cues_only":
            visual_scene = swapped
        elif case == "swap_charge_only":
            visual_scene,scene = scene,swapped
        else:
            scene = swapped
    if case == "face_goal":
        delta = scene.objects[rows, rule] - world.position
        world = world._replace(theta=torch.atan2(delta[:, 1], delta[:, 0]))
    obs = env.observe(scene, world)
    state = model.initial_state(N)
    ds, wrong, signals = [], [], []
    travelled = world.position.new_zeros(N)
    collided = torch.zeros_like(high)
    for step in range(env.T_eval + 1):
        d, w, signal = observe_counts(scene, world, obs)
        ds.append(d)
        wrong.append(w)
        signals.append(signal)
        if step == env.T_eval:
            break
        if visual_scene is not None:
            obs = env.observe(visual_scene,world)
        if case in ("hide_goal","hide_charger","goal_only"):
            cam = obs["gimbal_cam"].reshape(N,8,4).clone()
            if case == "hide_goal":
                cam[rows,:,1+rule]=0
            if case == "goal_only":
                cam[rows,:,2-rule]=0
            if case in ("goal_only","hide_charger"):
                cam[:,:,3]=0
            context = obs["context"].clone()
            context[:,3]=cam[:,:,1:3].amax((1,2))
            obs = {**obs,"gimbal_cam":cam.flatten(1),"context":context}
        if case == "flip_instruction":
            ctx = obs["context"][:, [0, 2, 1, 3]]
            obs = {**obs, "context":ctx}
        out = model.step(obs, state)
        state = out.state
        previous = world.position
        world, obs, trace = env.step(scene, world, out.action, 5/16)
        travelled += torch.linalg.vector_norm(world.position - previous, dim=-1)
        collided |= trace.collided
    ds = torch.stack(ds)
    seen = torch.stack(signals).amax(0) > .25
    ever = ds.amin(0) < .55
    late = ds[-10:].amin(0) < .55
    return dict(n=intsum(high), scanned=intsum(seen & high), ever=intsum(ever & high),
                late=intsum(late & high), safe_late=intsum(late & ~collided & high),
                wrong_late=intsum((torch.stack(wrong)[-10:].amin(0)<.55) & high),
                path_sum=float(travelled[high].sum()), collided=intsum(collided & high))


def handoff(env, policies, seed, leader="Full0"):
    scene, world = env.reset(N, generator=torch.Generator(device=env.device).manual_seed(seed), evaluation=True)
    high = world.battery >= .45
    obs = env.observe(scene, world)
    states = {k:m.initial_state(N) for k,m in policies.items()}
    for _ in range(120):
        outputs = {k:m.step(obs,states[k]) for k,m in policies.items()}
        states = {k:r.state for k,r in outputs.items()}
        world, obs, _ = env.step(scene, world, outputs[leader].action, 5/16)
    start_dist = observe_counts(scene,world,obs)[0]
    near = high & (start_dist < .55)
    result = {}
    for name,model in policies.items():
        state, current, sensors = states[name], world, obs
        remained = near.clone()
        path = world.position.new_zeros(N)
        distance = []
        for _ in range(40):
            out = model.step(sensors,state)
            state = out.state
            previous = current.position
            current,sensors,_ = env.step(scene,current,out.action,5/16)
            path += torch.linalg.vector_norm(current.position-previous,dim=-1)
            d = observe_counts(scene,current,sensors)[0]
            distance.append(d)
            remained &= d < .55
        result[name] = dict(n=intsum(near),stayed=intsum(remained),
                            late=intsum(near & (torch.stack(distance[-10:]).amin(0)<.55)),
                            start_dist_sum=float(start_dist[near].sum()),path_sum=float(path[near].sum()))
    return result


def load(cls, p):
    payload = torch.load(p, map_location="cpu", weights_only=True)
    state = payload["model_state_dict"]
    kw = dict(payload.get("meta",{}).get("model_kwargs",{}))
    if cls in (CausalTransformer,MambaSSM):
        kw["d_model"] = state["in_embed.weight"].shape[0]
    if cls is CausalTransformer:
        kw["mlp_hidden"] = state["blocks.0.down_proj.weight"].shape[1]
    m=cls(**kw).eval()
    m.load_state_dict(state)
    return m


def checkpoint_entry(spec):
    classes = {"freetopo": FreeTopoCAN, "fixed_sparse": FixedRandomSparseCAN,
               "mamba_ssm": MambaSSM, "causal_transformer": CausalTransformer}
    name, equals, rest = spec.partition("=")
    cls, colon, path = rest.partition(":")
    if not (name and equals and cls in classes and colon and path) or name in ("protocol", "handoff"):
        raise argparse.ArgumentTypeError("expected name=model_cls:path with a unique policy name")
    return name, (classes[cls], Path(path))


def combined(records):
    return {k:sum(r[k] for r in records) for k in records[0]}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path)
    parser.add_argument("--layout-split", choices=LAYOUT_SPLITS, default="legacy")
    parser.add_argument("--checkpoint-map", action="append", type=checkpoint_entry,
                        metavar="NAME=MODEL_CLS:PATH",
                        help="Audit only these checkpoints. Full0 or the first entry leads the handoff.")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cues",action="store_true",help="Run sensory vs physical landmark interventions.")
    parser.add_argument("--memory",action="store_true",help="Silence fast reads with scheduled occlusion disabled.")
    args=parser.parse_args()
    torch.set_num_threads(3)
    if args.checkpoint_map:
        entries = dict(args.checkpoint_map)
        if len(entries) != len(args.checkpoint_map):
            parser.error("checkpoint names must be unique")
    else:
        if args.baselines is None:
            parser.error("--baselines is required when --checkpoint-map is omitted")
        runs=Path(__file__).resolve().parent/"runs"
        if not runs.is_dir() and runs.parent.name == "staged_proto1":
            runs = runs.parent.parent / "runs"
        entries = {"Full0":(FreeTopoCAN,runs/"ablation_v1/full/freetopo_seed0/checkpoint.pt"),
                   "Full1":(FreeTopoCAN,runs/"ablation_v1/full/freetopo_seed1/checkpoint.pt"),
                   "Base0":(FreeTopoCAN,runs/"pilot_v1/freetopo_seed0/checkpoint.pt"),
                   "FixedRandom0":(FixedRandomSparseCAN,runs/"pilot_v1/fixed_sparse_seed0/checkpoint.pt"),
                   "CT":(CausalTransformer,args.baselines/"causal_transformer_seed0.pt"),
                   "Mamba":(MambaSSM,args.baselines/"mamba_ssm_seed0.pt")}
    policies={k:load(cls,p) for k,(cls,p) in entries.items()}
    env=MicroAGTC(layout_split=args.layout_split)
    result={}
    for name,m in policies.items():
        cases = ["standard","no_occlusion","face_goal","flip_instruction","swap_decoy_charger"]
        audit_fast = type(m) is FreeTopoCAN if args.checkpoint_map else name.startswith("Full")
        if audit_fast:
            cases.append("mute_fast_read")
        if not args.checkpoint_map and name=="FixedRandom0":
            cases=["standard"]
        if args.cues:
            if not args.checkpoint_map and name not in ("Full0","Full1","CT"):
                continue
            cases=["swap_cues_only","swap_charge_only","hide_goal","hide_charger","goal_only"]
        if args.memory:
            if not audit_fast:
                continue
            cases=["mute_fast_no_occlusion"]
        result[name]={}
        for case in cases:
            if case in ("mute_fast_read","mute_fast_no_occlusion"):
                original=m._fast_weight_step
                def silenced(*args,**kwargs):
                    updated,context=original(*args,**kwargs)
                    return updated,torch.zeros_like(context)
                override=patch.object(m,"_fast_weight_step",silenced)
            else:
                override=nullcontext()
            with override:
                result[name][case]=combined([replay(env,m,s,case) for s in SEEDS])
        print(name, result[name],flush=True)
    if not (args.cues or args.memory):
        team = policies if args.checkpoint_map else {k: policies[k] for k in ("Full0","Full1","Base0","CT","Mamba")}
        leader = "Full0" if "Full0" in team else next(iter(team))
        handoffs = [handoff(env, team, s, leader) for s in SEEDS]
        result["handoff"]={k:combined([h[k] for h in handoffs]) for k in handoffs[0]}
    result["protocol"]=dict(layout_split=args.layout_split, scene_seeds=SEEDS,batch=N,step_count=160,compute_fraction=5/16,
        handoff_step=120,torch=str(torch.__version__),
        checkpoints={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,(cls,p) in entries.items()})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    if not (args.cues or args.memory):
        print("handoff",result["handoff"],flush=True)


if __name__=="__main__":
    main()
