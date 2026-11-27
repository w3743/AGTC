"""Training and paired closed-loop evaluations for the two vehicle suites."""
import argparse
import gc
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

import selfgen_vehicle_v5_control as control_a
import selfgen_vehicle_v5_env as a
import selfgen_vehicle_v5_study as legacy
import selfgen_vehicle_v6_hard_env as b
from selfgen_vehicle_model import CausalTransformer
from selfgen_vehicle_v6_models import (CONTEXT_WINDOW, FAST, H, K, M, MODELS, PROTOTYPES,
                                       Reflex, Transformer, make)

RUN = Path(__file__).resolve().parent / "runs/selfgen_vehicle_v6"
DEVICE = "cuda"
SEEDS = (0, 1, 2)
A_CASES = ("seen_256","unseen_256","unseen_384",*legacy.INTERVENTIONS)
B_CASES = ("seen_384","unseen_512","unseen_512_severe_sensor_drop",*b.SWAPS)
SMOKE_LIMITS = {"a": (.85, .87), "b": (.35, .80)}  # safe arrival and decoded order
save = legacy.save_json


def setup():
    torch.set_num_threads(1)
    RUN.mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("The requested CUDA device is unavailable")


def file(suite,name,seed,stage="phase1"):
    return RUN/f"{suite}_{name}_s{seed}_{stage}.pt"


def read(path, device=DEVICE):
    info = torch.load(path, map_location=device, weights_only=True)
    model = make(info["model"],info["seed"],4 if info["suite"]=="a" else 8).to(device)
    weights=info.pop("weights")

    model.load_state_dict(weights)
    return model.eval(), info


def write_model(model, path, info):
    temp=path.with_suffix(".pt.part")
    torch.save({**info,"weights":model.state_dict()},temp)
    temp.replace(path)


def capture_step(fn):
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    cg=torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        fn()
    return cg


def case(suite,name,seed,n=None):
    if suite=="a":
        split = "seen" if name=="seen_256" else "unseen"
        duration=384 if name=="unseen_384" else 256
        rng=12_749_863+1_826_871*seed+duration*11
        return a.sample(n or 512,rng,DEVICE,split,duration,
                        intervention=name if name in legacy.INTERVENTIONS else None)
    duration=384 if name=="seen_384" else 512
    return b.sample(n or 512,54_095_371+1_826_871*seed+duration*11,DEVICE,
                    "seen" if duration==384 else "unseen",duration,
                    intervention=name if name in b.SWAPS else None,
                    severe=name=="unseen_512_severe_sensor_drop")


def scene_seed(suite,seed):
    return (81_203_219 if suite=="a" else 96_203_329)+3_900_007*seed


def transfer_scene(suite, seed, regime, n=256):
    rng=scene_seed(suite,seed)+(98_201 if regime=="nominal" else 99_721)
    shift=None if regime=="nominal" else regime
    if suite=="a":
        return a.sample(n,rng,DEVICE,"unseen",256,shift=shift)
    return b.sample(n,rng,DEVICE,"unseen",512,shift=shift)


def interface(suite,scene):
    if suite=="a":
        ticks=math.ceil(int(scene.duration.max())*1.86)+105 if scene.drag>=.50 else int(scene.duration.max())*2+120
        return a, a.observe, control_a, scene, ticks
    return b,b.frame,b,scene.base,scene.horizon


@torch.inference_mode()
def evaluate(model, suite, scene):
    dyn, observe, ctrl, geometry, ticks = interface(suite,scene)
    q=legacy.clone_state(a.reset(geometry))
    x=observe(q,scene,0)
    p,h=legacy.clone_state(ctrl.reset(x)),legacy.clone_state(model.initial(x))
    t=torch.zeros((),device=x.device,dtype=torch.long)
    prepared=model.prepare() if model else None
    target=dyn.target_class(scene)
    n=len(x)
    classes=4 if suite=="a" else 8
    is_reflex=isinstance(model,Reflex)
    route=x.new_zeros((n,5,M))
    last=x.new_zeros((n,classes))
    aux=x.new_zeros((n,int(math.log2(classes))))
    active=x.new_zeros(n)
    fault_gate=x.new_zeros(n)
    event_steps=x.new_zeros(n)
    first_gate=torch.full_like(target,-1)
    first_fault=torch.full_like(target,-1)
    first_impact=torch.full_like(target,-1)
    commit_tick=torch.full_like(target,-1)
    commit_class=torch.full_like(target,-1)
    clearance=x.new_zeros(n)
    gate_max=x.new_zeros(n)
    gate_total=x.new_zeros(n)
    gate_time=x.new_zeros(n)
    novelty=x.new_zeros(n)
    bits=torch.arange(aux.shape[-1]-1,-1,-1,device=x.device)

    def step():
        x=observe(q,scene,t)
        output,h_next=model(x,h,prepared)
        action,p_next=ctrl.action(x,p,output.goal,output.residual)
        valid=~q.hit & (q.first_stop<0)
        servo_next=p_next if suite=="a" else p_next.geometry
        committed=servo_next.goal_ready & (commit_tick<0) & valid
        commit_tick.copy_(torch.where(committed,t,commit_tick))
        commit_class.copy_(torch.where(committed,servo_next.goal.argmax(-1),commit_class))
        on=geometry.fault & (q.x > a.ENTRY+(geometry.exit-a.ENTRY)*geometry.fault_fraction) & (geometry.drag<.50)
        first_fault.copy_(torch.where(on & (first_fault<0),t,first_fault))
        active.add_(valid)
        event_steps.add_(on & valid)
        if is_reflex:
            h_next=model.after_action(x,action,h_next)
            recent=h_next.gate[:,0]
            gate_max.copy_(torch.maximum(gate_max,recent*valid))
            fault_gate.add_(recent*on*valid)
            gate_total.add_(recent*valid)
            gate_time.add_((recent>.1)*valid)
            first_gate.copy_(torch.where((recent>.10)&(first_gate<0)&valid,t,first_gate))
            novelty.copy_(h_next.novelty[:,0])
            if suite=="a":
                phase=torch.where(t<5,0,torch.where(q.shade<0,1,torch.where(a.camera_blackout(q,scene,t),2,4)))
            else:
                ages=t-scene.timer
                lit=(ages>=0)&(ages<4)
                phase=torch.where(lit[:,0],0,torch.where(lit[:,1],1,torch.where(lit[:,2],2,
                                  torch.where((t<scene.timer[:,2]),3,4))))
            route.scatter_add_(1,phase[:,None,None].expand(-1,1,M),output.route[:,None]*valid[:,None,None])
        nxt=dyn.advance(q,action,scene,t)
        first_impact.copy_(torch.where(nxt.hit&~q.hit,t,first_impact))
        last.copy_(torch.where(valid[:,None],output.goal,last))
        aux.copy_(torch.where(valid[:,None],output.aux,aux))
        clearance.copy_(nxt.min_gap)
        legacy.copy_state(q,nxt)
        legacy.copy_state(p,p_next)
        legacy.copy_state(h,h_next)
        t.add_(1)

    graph=capture_step(step)
    for dst,src in ((q,a.reset(geometry)),(p,ctrl.reset(x)),(h,model.initial(x))):
        legacy.copy_state(dst,src)
    for tensor in (t,route,last,aux,active,fault_gate,event_steps,gate_max,gate_total,gate_time,novelty,clearance):
        tensor.zero_()
    for tensor in (first_gate,first_fault,first_impact,commit_tick,commit_class):
        tensor.fill_(-1)
    for _ in range(ticks):
        graph.replay()
    masks=dyn.outcomes(q,scene)
    counts={k:int(v.sum()) for k,v in masks.items()}
    counts["n"]=n
    metrics={k:v/max(1,counts["low"] if k=="low_charge" else n) for k,v in counts.items() if k!="n"}
    chosen=last.argmax(1)
    correct=(chosen[:,None].bitwise_right_shift(bits)&1)==(target[:,None].bitwise_right_shift(bits)&1)
    metrics["decoded_order"]=float((chosen==target).float().mean())
    metrics["commit_rate"]=float((commit_tick>=0).float().mean())
    metrics["commit_correct"]=float((commit_class==target).float().mean())
    metrics["commit_before_final_cue"]=float(((commit_tick>=0)&(commit_tick<scene.timer[:,2]+4)).float().mean()) if suite=="b" else None
    metrics["novel_context_rate"]=float(novelty.mean()) if is_reflex else None
    metrics["fraction_gate_open"]=float((gate_max>.1).float().mean()) if is_reflex else None
    metrics["fault_gate_average"]=float(fault_gate.sum()/event_steps.sum().clamp_min(1)) if is_reflex else None
    metrics["gate_mean"]=float(gate_total.sum()/active.sum().clamp_min(1)) if is_reflex else None
    metrics["gate_active_tick_fraction"]=float(gate_time.sum()/active.sum().clamp_min(1)) if is_reflex else None
    return dict(counts=counts,metrics=metrics,ticks=ticks,safe=masks["safe_arrival"].tolist(),
                row_clear=masks["row_clear"].tolist(),collision=masks["collision"].tolist(),
                min_gap=clearance.tolist(),target=target.tolist(),stop=q.first_stop.tolist(),
                choices=chosen.tolist(),correct_bits=correct.tolist(),aux_correct=((aux>0)==
                    ((target[:,None].bitwise_right_shift(bits)&1)>0)).tolist(),
                fault_onset=first_fault.tolist(),first_gate=first_gate.tolist(),
                first_impact=first_impact.tolist(),commit_tick=commit_tick.tolist(),commit_class=commit_class.tolist(),gate_max=gate_max.tolist() if is_reflex else None,
                route_by_phase=route.tolist() if is_reflex else None)


@torch.no_grad()
def collect_teacher(suite, scene, explore_seed=None, servo_mix=0.):
    """Shared teacher-only rollouts. Perturb actual motor actions after recording targets."""
    dyn, observe, ctrl, base, ticks=interface(suite,scene)
    if suite=="a":
        ticks=min(ticks,295)
    q=a.reset(base)
    x=observe(q,scene,0)
    p=ctrl.reset(x)
    columns=[]
    goals=4 if suite=="a" else 8
    target=dyn.target_class(scene)
    label=F.one_hot(target,goals).float()*8
    noise=None
    if explore_seed is not None:
        rng=torch.Generator(device=DEVICE).manual_seed(explore_seed)
        noise=torch.randn((ticks,len(x),2),device=DEVICE,generator=rng)*.045
    for t in range(ticks):
        x=observe(q,scene,t)
        teacher=dyn.teacher(q,scene)
        prior=~q.hit & (q.first_stop<0)
        if suite=="b":
            # The expert commits only after clearing the row. Censor goal supervision
            # before task-directed steering can disclose the destination through odometry.
            before_turn=q.x<scene.base.exit
            available=(t>=scene.timer+3)&before_turn[:,None]
            servo_act,p=ctrl.action(x,p,label,teacher*0)
            left_gain=p.geometry.left_gain
            residual_scale=(.07,.24)
        else:
            available=(torch.arange(2,device=x.device)[None]<2).expand(len(x),-1)&(t>=2)
            servo_act,p=ctrl.action(x,p,label,teacher*0)
            left_gain=p.left_gain
            residual_scale=(.035,.085)
        track_diff=(teacher-servo_act)*torch.stack((left_gain,torch.full_like(left_gain,.955)),-1)
        correction=torch.stack((track_diff.mean(-1)/residual_scale[0],
                    (track_diff[:,1]-track_diff[:,0])/(a.TRACK_GAUGE*residual_scale[1])),-1)
        executed=torch.lerp(teacher,servo_act,servo_mix)
        if noise is not None:
            executed=executed+noise[t]*prior[:,None]
        next_q=dyn.advance(q,executed,scene,t)
        row=(x,teacher,correction.clamp(-7.5,7.5),prior,available)
        columns.append(row)
        q=next_q
    seq=tuple(torch.stack(col,1) for col in zip(*columns,strict=True))
    return (*seq,target)


class GraphUpdate:
    def __init__(self, model, objective, batch):
        self.inputs=tuple(x.clone() for x in batch)

        def step():
            for p in model.parameters():
                p.grad=None
            self.stats,self.usage=objective(model,self.inputs)
            self.stats[0].backward()
        self.capture=capture_step(step)
        self.gradients=tuple((p,p.grad) for p in model.parameters())

    def __call__(self, batch):
        for d,s in zip(self.inputs,batch,strict=True):
            d.copy_(s)
        for p, gradient in self.gradients:
            p.grad=gradient
        self.capture.replay()
        return self.stats,self.usage


def sequence_loss(model, batch, adaptation=None):
    frames,actions,correction,valid,known,target=batch
    steps=frames.shape[1]
    bits=(target[:,None].bitwise_right_shift(torch.arange(known.shape[-1]-1,-1,-1,
                                                          device=target.device))&1).float()
    if isinstance(model,Transformer):
        raw,_=CausalTransformer.forward(model,frames)
        goal,res,aux,pred=(raw[k] for k in ("embedding","action","risk","pred_obs"))
        probs,route=None,None
        gates=None
    else:
        columns=[]
        state=model.initial(frames[:,0])
        prep=model.prepare()
        for t in range(steps):
            x=frames[:,t]
            y,state=model(x,state,prep)
            if isinstance(model,Reflex):
                state=model.after_action(x,actions[:,t],state)
                columns.append((*y,state.gate[:,0]))
            else:
                columns.append((*y,x[:,0]*0))
        goal,res,aux,pred,route,probs,gates=(torch.stack(col,1) for col in zip(*columns,strict=True))
    active=valid.float()
    useful=active*known.all(-1)
    full=target[:,None].expand(-1,steps)
    classification=(F.cross_entropy(goal.transpose(1,2),full,reduction="none")*useful).sum()/useful.sum().clamp_min(1)
    bit_weight=known*active[:,:,None]
    bit_loss=(F.binary_cross_entropy_with_logits(aux,bits[:,None].expand_as(aux),reduction="none")
              *bit_weight).sum()/bit_weight.sum().clamp_min(1)
    # Regression of a motor correction expressed in the common decoder's units.
    correction=correction.clamp(-1,1) if adaptation!="fault" or not isinstance(model,Reflex) else correction
    strength=active
    if adaptation=="fault" and isinstance(model,Reflex):
        strength=strength*gates.detach()
    motor=((F.smooth_l1_loss(res,correction,reduction="none",beta=.20).mean(-1))*strength).sum()/strength.sum().clamp_min(1)
    forecasting=F.smooth_l1_loss(pred[:,:-1],frames[:,1:],beta=.15)
    mi=classification.new_zeros(())
    usage=classification.new_zeros(M)
    if isinstance(model,Reflex):
        average=probs.mean((0,1))
        mi=(probs*probs.clamp_min(1e-9).log()).sum(-1).mean()-(average*average.clamp_min(1e-9).log()).sum()
        usage=route.mean((0,1))
    loss=classification+.42*bit_loss+.46*motor+.05*forecasting-.025*mi
    if adaptation=="rule" and isinstance(model,Reflex):
        loss=classification+.45*bit_loss
    elif adaptation=="fault" and isinstance(model,Reflex):
        loss=motor
    accuracy=((goal.argmax(-1)==full)*useful).sum()/useful.sum().clamp_min(1)
    return torch.stack((loss,classification,bit_loss,motor,forecasting,accuracy,mi)),usage


def phase1_predictor(model,suite,seed):
    """Fit and calibrate from physically healthy transitions only."""
    if suite=="a":
        scene=a.sample(144,7_802_733+seed,DEVICE,"seen",80)
        scene.fault.zero_()
    else:
        scene=b.sample(144,7_802_733+seed,DEVICE,"seen",384,healthy=True)
    x,actions,_,valid,_,_=collect_teacher(suite,scene,1_571+seed)
    target=x[:,1:].index_select(-1,model.kin_index)[valid[:,:-1]]
    body=x[:,:-1,40:][valid[:,:-1]]
    actions=actions[:,:-1][valid[:,:-1]]
    # Fit observed transitions, including the actual exploration actions.
    rng=torch.Generator(device=DEVICE).manual_seed(1_571+seed)
    # Noise in collect_teacher was masked by valid. Recover it before filtering.
    noise=torch.randn((x.shape[1],x.shape[0],2),device=DEVICE,generator=rng)*.045
    actions=(actions+noise[:-1].transpose(0,1)[valid[:,:-1]]).clamp(-1.65,1.65)
    parameters=[*model.kin_in.parameters(),*model.kin_out.parameters()]
    opt=torch.optim.AdamW(parameters,lr=.004)
    train,cal=torch.arange(len(body),device=DEVICE).tensor_split([int(.78*len(body))])
    for _ in range(450):
        indices=train[torch.randint(len(train),(768,),device=DEVICE,generator=rng)]
        opt.zero_grad(set_to_none=True)
        pred=model.kinematic(body[indices],actions[indices])
        loss=F.smooth_l1_loss(pred,target[indices],beta=.08)
        loss.backward()
        opt.step()
    with torch.no_grad():
        error=(model.kinematic(body[cal],actions[cal])-target[cal]).norm(dim=1)
        model.kin_mean.copy_(error.mean())
        model.kin_std.copy_(error.std().clamp_min(1e-5))
        model.kin_floor.copy_(torch.maximum((torch.maximum(2.7*error.quantile(.99),error.new_tensor(.62))-error.mean())/model.kin_std,
                                            error.new_tensor(3.)))
        model.kin_ready.fill_(1.)
    return dict(healthy_only=True,n_train=len(train),n_calibration=len(cal),loss=float(loss.detach()),
                mean=float(model.kin_mean),std=float(model.kin_std),floor=float(model.kin_floor),
                q99=float(error.quantile(.99)))


@torch.no_grad()
def fit_prototypes(model,suite,seed,novel):
    rng=88_927_129+seed*791
    shift="rule" if novel else None
    scene=a.sample(128,rng,DEVICE,shift=shift) if suite=="a" else b.sample(128,rng,DEVICE,shift=shift)
    dyn,observe,ctrl,base,_=interface(suite,scene)
    q=a.reset(base)
    vectors=[]
    for t in range(CONTEXT_WINDOW):
        x=observe(q,scene,t)
        raw=x[:,:24].reshape(-1,4)
        vectors.append(model.embed(raw[raw[:,3]>0,:3]))
        q=dyn.advance(q,dyn.teacher(q,scene),scene,t)
    features=torch.cat(vectors)
    keys=[features[0]]
    distance=(features-keys[0]).square().sum(-1)
    for _ in range(1,PROTOTYPES):
        keys.append(features[distance.argmax()])
        distance=torch.minimum(distance,(features-keys[-1]).square().sum(-1))
    centers=torch.stack(keys)
    for _ in range(18):
        label=torch.cdist(features,centers).argmin(-1)
        for center in range(PROTOTYPES):
            matched=features[label==center]
            if len(matched):
                centers[center]=matched.mean(0)
    (model.new_proto if novel else model.old_proto).copy_(centers)
    if novel:
        model.proto_ready.fill_(1.)
    return len(features)


def check_preflight():
    for label in ("unit","geometry"):
        gate=RUN/f"{label}_gate.json"
        if not gate.is_file() or not json.loads(gate.read_text())["passed"]:
            raise RuntimeError(f"Failed or missing {label} gate")


def growth_check(model, optimizer, event):
    x=torch.randn(5,50,device=DEVICE)
    h=model.initial(x)._replace(cortex=torch.randn(5,M,H,device=DEVICE)*.15,
                                fast=torch.randn(5,FAST,device=DEVICE)*.1)
    with torch.no_grad():
        a,s=model(x,h,model.prepare())
        budget=model.grow(optimizer,event)
        y,v=model(x,h,model.prepare())
        jump=max(float((l-r).abs().max()) for l,r in zip((*a,*s),(*y,*v),strict=True))
    if jump!=0:
        raise RuntimeError(f"Nonzero growth jump {jump}")
    return dict(event=event,edges=budget,forward_jump=jump)


def fit(suite,name,seed,updates=144,teacher_cache=None):
    path=file(suite,name,seed)
    if path.exists():
        return read(path)
    started=time.monotonic()
    model=make(name,seed,4 if suite=="a" else 8).to(DEVICE).train()
    info=dict(suite=suite,model=name,seed=seed,growth=[],history=[],updates=updates)
    if suite=="b":
        updates+=48
        info["updates"]=updates
    if suite=="a" and name in MODELS[2:]:
        source=legacy.checkpoint_path(name,seed,"final")
        original, prior=legacy.load(source,DEVICE)
        if prior["updates"]==updates and prior["batch"]==16 and prior["horizon"]==160:
            model.load_state_dict(original.state_dict())
            model.eval()
            info["reused_v5_nominal_checkpoint"]=legacy.sha256(source)
            info["history"]=prior["history"]
            write_model(model,path,info)
            return model,info
    if isinstance(model,Reflex):
        model.phase1_training=True
    opt=torch.optim.AdamW(model.parameters(),lr=.004 if suite=="a" else .0035,weight_decay=.002,fused=True)
    rng=3_130_971+400_009*seed
    if suite=="a":
        batch=16
        graph=legacy.TrainGraph(model,legacy.train_scenario(batch,rng,DEVICE),opt,160)
    else:
        batch=20
        datasets={} if teacher_cache is None else teacher_cache
        if not datasets:
            for horizon in (384,512):
                scene=b.sample(704,rng+horizon,DEVICE,"train",horizon)
                datasets[horizon]=collect_teacher("b",scene,rng+horizon+81,servo_mix=.23)
        graphs={}
        random=torch.Generator(device=DEVICE).manual_seed(rng)
    events={round(updates//2*event/8):event for event in range(1,9)}
    for step in range(1,updates+1):
        if suite=="a":
            stats,usage=graph(legacy.train_scenario(batch,rng+step*293,DEVICE))
        else:
            horizon=384 if step%2 else 512
            data=datasets[horizon]
            index=torch.randint(len(data[0]),(batch,),generator=random,device=DEVICE)
            shard=tuple(v[index] for v in data)
            if horizon not in graphs:
                graphs[horizon]=GraphUpdate(model,sequence_loss,shard)
            stats,usage=graphs[horizon](shard)
        if isinstance(model,Reflex):
            model.collect()
            if step<=updates//2:
                model.ema.lerp_(usage.detach(),.095)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if isinstance(model,Reflex) and model.develop and step in events:
            info["growth"].append(growth_check(model,opt,events[step]))
        if isinstance(model,Reflex) and step==updates//2:
            model.growing=False
        if step==1 or step%16==0 or step==updates:
            row=dict(step=step,stats=stats.detach().tolist(),grad_norm=float(norm),seconds=time.monotonic()-started)
            info["history"].append(row)
            print(suite,name,seed,"train",step,updates,row["stats"],flush=True)
    if suite=="a":
        del graph
    else:
        del graphs,datasets
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    if isinstance(model,Reflex):
        model.phase1_training=False
        model.reserve_unused()
        info["kinematic_calibration"]=phase1_predictor(model,suite,seed)
        info["nominal_prototype_samples"]=fit_prototypes(model,suite,seed,False)
        info["macs"]=model.macs()
    model.eval()
    write_model(model,path,info)
    return model,info


def smoke(updates):
    result={}
    teacher_cache={}
    for suite in ("a","b"):
        for name in (MODELS[0],MODELS[2]):
            model,_=fit(suite,name,0,updates,teacher_cache)
            trial=case(suite,"unseen_256" if suite=="a" else "unseen_512",29,192)
            metrics=evaluate(model,suite,trial)["metrics"]
            key=f"{suite}_{name}"
            safe,order=SMOKE_LIMITS[suite]
            result[key]=dict(metrics=metrics,passed=metrics["safe_arrival"]>=safe and metrics["decoded_order"]>=order)
            print("smoke",key,metrics,flush=True)
    passed=all(x["passed"] for x in result.values())
    save(RUN/"smoke_gate.json",dict(passed=passed,limits=SMOKE_LIMITS,cases=result))
    return passed


def formal(updates,suites=("a","b")):
    gate=RUN/"smoke_gate.json"
    if not gate.is_file() or not json.loads(gate.read_text())["passed"]:
        raise RuntimeError("Suite A and B seed-zero smoke gate must pass first")
    for suite in suites:
        cases=A_CASES if suite=="a" else B_CASES
        for seed in SEEDS:
            teacher_cache={}
            for name in MODELS:
                out=file(suite,name,seed).with_suffix(".json")
                if out.exists():
                    continue
                model,info=fit(suite,name,seed,updates,teacher_cache)
                result={}
                for key in cases:
                    result[key]=evaluate(model,suite,case(suite,key,seed))
                    print(suite,name,seed,key,result[key]["metrics"],flush=True)
                save(out,dict(training=info,cases=result,sha256=legacy.sha256(file(suite,name,seed))))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("smoke","formal"))
    parser.add_argument("--updates",type=int,default=144)
    parser.add_argument("--suites",nargs="+",choices=("a","b"),default=("a","b"))
    opts=parser.parse_args()
    setup()
    check_preflight()
    if opts.stage=="smoke":
        if not smoke(opts.updates):
            raise SystemExit(2)
    else:
        formal(opts.updates,opts.suites)


if __name__=="__main__":
    main()

