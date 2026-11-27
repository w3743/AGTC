"""Replay-free experiments and one blind checkpoint after consecutive shifts."""
import argparse
import fcntl
import gc
import json

import torch
from torch.nn import functional as F
import selfgen_vehicle_v5_control as control_a

import selfgen_vehicle_v5_env as a
import selfgen_vehicle_v5_study as legacy
import selfgen_vehicle_v6_hard_env as b
from selfgen_vehicle_v6_models import MODELS, Reflex
from selfgen_vehicle_v6_fault_b import FaultUpdateB
from selfgen_vehicle_v6_study import (
    DEVICE, RUN, SEEDS, GraphUpdate, collect_teacher, evaluate, file, fit_prototypes,
    capture_step, read, save, scene_seed, sequence_loss, setup, transfer_scene, write_model,
)

REGIMES=("nominal","rule","fault")
UPDATES=24


def scenario(suite,n,rng,shift):
    if suite=="a":
        return legacy.train_scenario(n,rng,DEVICE,shift)
    return b.sample(n,rng,DEVICE,"train",384,shift=shift)


def dataset(suite,seed,shift):
    rng=scene_seed(suite,seed)+137
    return collect_teacher(suite,scenario(suite,160,rng,shift),rng+152)


@torch.no_grad()
def parameter_digests(model, names):
    import hashlib

    return {name:hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest()
            for name,p in model.named_parameters() if name in names}


def closed_fault_a(model, scene):
    q=a.reset(scene)
    x=a.observe(q,scene,0)
    servo=control_a.reset(x)
    state=model.initial(x)
    weights=model.prepare()
    total=[]
    for tick in range(170):
        x=x.detach()+.06*(x-x.detach())
        out,state=model(x,state,weights)
        action,servo=control_a.action(x,servo,out.goal,out.residual)
        state=model.after_action(x,action,state)
        with torch.no_grad():
            teacher=a.teacher(q,scene)
            weight=(~q.hit & (q.first_stop<0))*state.gate[:,0]
        nxt=a.advance(q,action,scene,tick)
        error=F.smooth_l1_loss(action,teacher,reduction="none",beta=.12).mean(-1)
        gap=a.clearance(nxt.x,nxt.y,nxt.heading,scene)
        risk=((.088-gap).relu()/.088).clamp_max(4.).square()
        total.append(torch.stack(((error*weight).sum(),(risk*weight).sum(),weight.sum())))
        q=nxt
        x=a.observe(q,scene,tick+1)
    action,risk,mass=torch.stack(total).sum(0)
    action,risk=action/mass.clamp_min(1),risk/mass.clamp_min(1)
    loss=action+1.05*risk
    return torch.stack((loss,action,risk,mass))


class FaultUpdateA:
    def __init__(self,model,scene):
        self.scene=scene

        def step():
            for p in model.parameters():
                p.grad=None
            self.stats=closed_fault_a(model,self.scene)
            self.stats[0].backward()
        self.graph=capture_step(step)

    def __call__(self,scene):
        legacy.copy_scene(self.scene,scene)
        self.graph.replay()
        return self.stats

def tune(suite,name,seed,start,stage,shift,data):
    checkpoint=file(suite,name,seed,stage)
    if checkpoint.exists():
        return read(checkpoint)
    model,_=read(start)
    protected={}
    if isinstance(model,Reflex):
        prefixes=("order_goal.","order_aux.") if shift=="rule" else ("adapter.",)
        for key,p in model.named_parameters():
            p.requires_grad_(key.startswith(prefixes))
        protected=parameter_digests(model,{key for key,p in model.named_parameters() if not p.requires_grad})
        if shift=="rule":
            fit_prototypes(model,suite,seed,True)
    tuned=[p for p in model.parameters() if p.requires_grad]
    closed=shift=="fault" and isinstance(model,Reflex)
    legacy_closed=suite=="a" and not isinstance(model,Reflex)
    lr=(.0022 if closed else .009) if isinstance(model,Reflex) else .0015
    opt=torch.optim.AdamW(tuned,lr=lr,fused=True,weight_decay=.001)
    # Reflex weights, routing and EMA stay in their deployment mode while its selected head learns.
    model.train(not isinstance(model,Reflex))
    history=[]
    graph=None
    rng=torch.Generator(device=DEVICE).manual_seed(scene_seed(suite,seed)+137+(1 if shift=="rule" else 2))
    if legacy_closed:
        graph=legacy.TrainGraph(model,legacy.train_scenario(12,scene_seed(suite,seed),DEVICE,shift),opt,160)
    for step in range(1,UPDATES+1):
        if legacy_closed:
            sampled=legacy.train_scenario(12,scene_seed(suite,seed)+step*137,DEVICE,shift)
            stats,_=graph(sampled)
        elif closed and suite=="b":
            shifted=b.sample(12,scene_seed(suite,seed)+step*137,DEVICE,"train",384,shift="fault")
            if graph is None:
                initial=b.sample(12,scene_seed(suite,seed),DEVICE,"train",384,shift="fault")
                graph=FaultUpdateB(model,opt,initial)
            stats=graph(shifted)
        elif closed:
            sampled=a.sample(12,scene_seed(suite,seed)+step*137,DEVICE,
                             "train",80,shift="fault")
            if graph is None:
                graph=FaultUpdateA(model,a.sample(12,scene_seed(suite,seed),DEVICE,
                                                 "train",80,shift="fault"))
            stats=graph(sampled)
        else:
            items=torch.randint(len(data[0]),(12,),device=DEVICE,generator=rng)
            mini=tuple(x[items] for x in data)
            if graph is None:
                graph=GraphUpdate(model,lambda m,d: sequence_loss(m,d,shift),mini)
            stats,_=graph(mini)
        torch.nn.utils.clip_grad_norm_(tuned,1.,error_if_nonfinite=True)
        opt.step()
        if step in (1,6,12,24):
            history.append(dict(update=step,stats=stats.detach().tolist()))
    del graph,opt
    gc.collect()
    torch.cuda.empty_cache()
    if protected and parameter_digests(model,protected)!=protected:
        raise RuntimeError("Frozen parameter changed during adaptation")
    info=dict(suite=suite,model=name,seed=seed,stage=stage,shift=shift,
              source_sha256=legacy.sha256(start),updates=UPDATES,history=history,
              old_replay_batches=0,lr=lr,protected_parameters=protected,closed_loop=closed or legacy_closed,legacy_v5_objective=legacy_closed,
              trainable_parameter_count=sum(p.numel() for p in tuned))
    model.eval()
    write_model(model,checkpoint,info)
    return model,info


def run_seed(suite, seed, names):
    data={}
    scenes={r:transfer_scene(suite,seed,r) for r in REGIMES}
    for name in names:
        path=RUN/f"{suite}_{name}_s{seed}_adaptation.json"
        if path.exists():
            previous=json.loads(path.read_text(encoding="utf-8"))
            if name in MODELS[:2] and "gate_mean" not in previous["phase1"]["nominal"]["metrics"]:
                for stage in ("phase1","rule","fault","sequential_rule_then_fault"):
                    prior,_=read(file(suite,name,seed,stage))
                    previous[stage].update({r:evaluate(prior,suite,s) for r,s in scenes.items()})
                save(path,previous)
            continue
        base=file(suite,name,seed)
        if not base.exists():
            continue
        if not data:
            data={regime:dataset(suite,seed,regime) for regime in REGIMES[1:]}
        model,_=read(base)
        result={"phase1":{r:evaluate(model,suite,s) for r,s in scenes.items()}}
        for stage,shift in (("rule","rule"),("fault","fault"),("sequential_rule_then_fault","fault")):
            start=file(suite,name,seed,"rule") if stage=="sequential_rule_then_fault" else base
            model,info=tune(suite,name,seed,start,stage,shift,data[shift])
            result[stage]={r:evaluate(model,suite,s) for r,s in scenes.items()}
            result[stage]["training"]=info
            result[stage]["checkpoint_sha256"]=legacy.sha256(file(suite,name,seed,stage))
            print(suite,name,seed,stage,{r:round(result[stage][r]["metrics"]["safe_arrival"],4)
                                        for r in REGIMES},flush=True)
        save(path,result)

def run(suites, seeds, names):
    for suite in suites:
        for seed in seeds:
            # Sibling runs can process different seeds. Serialize checkpoint writes for a shared seed.
            with (RUN/f".adapt_{suite}_s{seed}.lock").open("a") as guard:
                fcntl.flock(guard,fcntl.LOCK_EX)
                run_seed(suite,seed,names)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--suites",nargs="+",choices=("a","b"),default=("a","b"))
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    args=p.parse_args()
    setup()
    run(args.suites,args.seeds,args.models)

