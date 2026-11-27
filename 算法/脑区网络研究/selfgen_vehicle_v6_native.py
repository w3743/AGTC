"""Export every available checkpoint and benchmark its native ARM64 model step."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch

import selfgen_vehicle_v5_env as a
import selfgen_vehicle_v6_hard_env as b
from selfgen_vehicle_native import FLAGS, hardware_sensors, numpy_flat, write_tensors
from selfgen_vehicle_v5_native import reference as baseline_reference
from selfgen_vehicle_v5_study import sha256
from selfgen_vehicle_v6_models import MODELS, Mamba, Reflex, Transformer
from selfgen_vehicle_v6_study import RUN, SEEDS, file, read, save

LIMIT=1e-5


@torch.inference_mode()
def trace(suite, seed, regime):
    rng=21_313_651+seed*67669
    shift=None if regime=="nominal" else regime
    if suite=="a":
        scene=a.sample(1,rng,"cpu","unseen",duration=256,shift=shift)
        dyn,obs,base,ticks=a,a.observe,scene,632
    else:
        scene=b.sample(1,rng,"cpu","unseen",512,shift=shift)
        dyn,obs,base,ticks=b,b.frame,scene.base,512
    q=a.reset(base)
    current=[]
    for t in range(ticks):
        frame=obs(q,scene,t)
        action=dyn.teacher(q,scene)
        current.append(torch.cat((frame,action),1)[0])
        q=dyn.advance(q,action,scene,t)
    return torch.stack(current)


@torch.inference_mode()
def reference(model, frames):
    if not isinstance(model,Reflex):
        return baseline_reference(model,frames[:,:50])
    state=model.initial(frames[:1,:50])
    weight=model.prepare()
    rows=[]
    for frame in frames:
        x=frame[None,:50]
        output,state=model(x,state,weight)
        state=model.after_action(x,frame[None,50:],state)
        row={name:numpy_flat(getattr(output,name)) for name in ("goal","residual","aux","predict","route")}
        row.update(cortex=numpy_flat(state.cortex),fast=numpy_flat(state.fast),kin=numpy_flat(state.kinematics),
                   gate=numpy_flat(state.gate),context=numpy_flat(state.novelty))
        rows.append(row)
    return rows,{}


def errors(path, rows, final):
    actual=np.fromfile(path,dtype="<f4")
    step_width=sum(r.size for r in rows[0].values())
    head=len(rows)*step_width
    if actual.size!=head+sum(r.size for r in final.values()) or not np.isfinite(actual).all():
        raise RuntimeError("Native parity dump size or finiteness check failed")
    steps=actual[:head].reshape(len(rows),step_width)
    stats={}
    offset=0
    for name, row in rows[0].items():
        gt=np.stack([x[name] for x in rows])
        delta=np.abs(gt-steps[:,offset:offset+row.size])
        stats[name]=float(delta.max())
        offset+=row.size
    for name,gt in final.items():
        stats[name]=float(np.max(np.abs(gt-actual[head:head+gt.size])))
        head+=gt.size
    goals=np.stack([row["goal"] for row in rows])
    agreement=float((goals.argmax(1)==steps[:,:goals.shape[1]].argmax(1)).mean())
    return stats,agreement


def run(repeats, stage, suites, seeds, names, only_suite=None):
    if platform.machine() not in ("aarch64","arm64"):
        raise RuntimeError("Requested native benchmark requires ARM64")
    torch.set_num_threads(1)
    directory=RUN/"native"
    directory.mkdir(exist_ok=True)
    cpu=min(os.sched_getaffinity(0))
    source=Path(__file__).parent/"selfgen_vehicle_v6_bench.cpp"
    binary=directory/"selfgen_vehicle_v6_bench"
    subprocess.run(["g++",*FLAGS,str(source),"-o",str(binary)],check=True)
    paths=[(s,name,seed,file(s,name,seed,stage))
           for s in suites for seed in seeds for name in names if file(s,name,seed,stage).exists()]
    if not paths:
        raise RuntimeError("No eligible trained checkpoints for native benchmark")
    report=dict(scope="Offline WSL2 ARM64 FP32 batch-one model step. Shared sensor/servo and simulation excluded.",
                platform=platform.platform(),cpu=cpu,flags=FLAGS,gate=LIMIT,stage=stage,
                compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                cpu_info=subprocess.check_output(["lscpu"],text=True),torch=str(torch.__version__),
                hardware_before=hardware_sensors(cpu),source_sha256=sha256(source),models={})
    for suite,name,seed,checkpoint in paths:
        model,_=read(checkpoint,"cpu")
        is_reflex=isinstance(model,Reflex)
        kind="reflex" if is_reflex else "transformer" if isinstance(model,Transformer) else "mamba"
        folder=directory/f"{suite}_{name}_s{seed}_{stage}"
        folder.mkdir(exist_ok=True)
        weights=folder/"weights.bin"
        params=dict(model.state_dict())
        if kind=="transformer":
            params.update(_heads=model.heads,_context=model.context)
        write_tensors(weights,params)
        rows={}
        for regime in ("nominal","rule","fault"):
            frames=trace(suite,seed,regime)
            inputs=folder/f"{regime}_observations.bin"
            parity=folder/f"{regime}_parity.f32"
            write_tensors(inputs,{"observations":frames if is_reflex else frames[:,:50]})
            expected,final=reference(model,frames)
            cmd=["taskset","-c",str(cpu),str(binary),kind,str(weights),str(len(frames)),
                 "5",str(repeats),str(parity),str(inputs)]
            result=json.loads(subprocess.check_output(cmd,text=True))
            error,agreement=errors(parity,expected,final)
            maximum=max(error.values())
            rows[regime]={**result,"max_abs_error":maximum,"errors":error,"parity_pass":maximum<LIMIT,
                          "goal_argmax_agreement":agreement,
                          "samples":repeats*len(frames),"input_sha256":sha256(inputs)}
            print(suite,name,seed,regime,"latency",result["p50_step_us"],"error",maximum,flush=True)
        key=f"{suite}_{name}_s{seed}"
        macs=model.macs()
        if suite=="b" and isinstance(model,Mamba):
            macs+=5*384
        elif suite=="b" and isinstance(model,Transformer):
            macs+=5*96
        report["models"][key]=dict(macs=macs,parameters=sum(p.numel() for p in model.parameters()),
                                   checkpoint_sha256=sha256(checkpoint),weights_sha256=sha256(weights),rows=rows)
        report["hardware_after"]=hardware_sensors(cpu)
        tag="" if only_suite is None else f"_{only_suite}"
        save(RUN/f"native_{stage}{tag}.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--repeats",type=int,default=30)
    p.add_argument("--stage",default="sequential_rule_then_fault")
    p.add_argument("--suites",nargs="+",default=("a","b"))
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--models",nargs="+",default=MODELS)
    cli=p.parse_args()
    run(cli.repeats,cli.stage,cli.suites,cli.seeds,cli.models,
        cli.suites[0] if len(cli.suites)==1 else None)

