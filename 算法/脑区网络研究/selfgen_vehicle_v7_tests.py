"""Pretraining gates and final-checkpoint C++/Python parity checks."""
import argparse
import json
import subprocess

import numpy as np
import torch

from selfgen_vehicle_v7_env import RUN, corpus
from selfgen_vehicle_v7_model import MODELS, build, export, scan
from selfgen_vehicle_v7_reference import Reference

BENCH = RUN / "selfgen_vehicle_v7_bench"


def geometry():
    result={}
    for fault,name in enumerate(("glare","mud","freeze"),1):
        x,_,info,teacher = corpus(256,927031,384,fault,.34,policy=3)
        swap,_,edited,_=corpus(256,927031,384,fault,.34,2,3)
        _,_,_,raw=corpus(256,927031,384,fault,.34,policy=1)
        _,_,_,oracle_servo=corpus(256,927031,384,fault,.34,policy=2)
        camera=x[:,:,:24]
        interval=(np.arange(384)[None]>=info[:,5,None])&(np.arange(384)[None]<info[:,6,None])
        pwr=np.square(camera).sum(2)
        assert (pwr[interval]>0).all()
        assert (info[:,3]>=info[:,5]).all() and (info[:,3]+6<info[:,6]).all()
        assert np.array_equal(camera,swap[:,:,:24])
        assert np.array_equal(info[:,8]^2,edited[:,8])
        assert not np.array_equal(x[:,:,40],swap[:,:,40])
        assert np.array_equal(x[:,205],swap[:,205])
        if fault==3:
            assert ((info[:,6]-info[:,5]>=80)&(info[:,6]-info[:,5]<=256)).all()
            rows=np.arange(len(x))
            oldest=camera[rows,info[:,5]-1]
            assert np.array_equal((camera-oldest[:,None])[interval],np.zeros((interval.sum(),24)))
        # A camera-only ridge classifier sees the whole episode. A single-frame
        # classifier sees all modalities after the beacon pulse.
        def chance(view):
            fit=view[:128].astype(np.float64)
            beta=np.linalg.solve(fit.T@fit+np.eye(fit.shape[1])*.3,fit.T@(2*info[:128,1]-1))
            guess=(view[128:]@beta>=0).astype(int)
            return float(np.mean(guess==info[128:,1])), float(np.mean(np.r_[guess==info[128:,1],guess==edited[128:,1]]))
        camera_features=np.concatenate((camera.mean(1),camera.max(1),camera[:,8],camera[:,84]),axis=1)
        result[name]={"n":len(x),"teacher":float(teacher[:,0].mean()),"raw_servo":float(raw[:,0].mean()),
                      "oracle_order_servo":float(oracle_servo[:,0].mean()),
                      "camera_power_min":float(pwr[interval].min()),"camera_only_B":chance(camera_features),
                      "single_frame_B":chance(x[:,205]),"mid_event_count":len(x)}
        assert teacher[:,0].mean()>=.98 and raw[:,0].mean()<.40, result
    return result


def fixtures():
    x,_,metadata,_=corpus(3,128220,384,-1,.18,policy=3)
    x[1,6:12,2]=.32
    x[1,6:12,41]=-.29
    x[2,156:240,44]+=1.1
    label=np.full((3,384,1),-1,dtype=np.float32)
    label[1,280,0]=metadata[1,8]^4
    label[1,298,0]=metadata[1,8]^4
    rows=np.concatenate((x,label),axis=-1).reshape(-1,53)
    path=RUN/"selfgen_vehicle_v7_parity_input.bin"
    rows.tofile(path)
    return rows,path


def parity(weights, index, rows, fixture, identifier):
    result={}
    for online in (False, True):
        reference=Reference(weights,index)
        ref=[]
        for t,row in enumerate(rows):
            if t%384==0:
                reference.reset()
            ref.append(reference.step(row[:52],int(row[52]),online))
        ref=np.stack(ref)
        dest=RUN/f"selfgen_vehicle_v7_trace_{identifier}_{int(online)}.bin"
        subprocess.run([BENCH,"trace",weights,fixture,dest,str(int(online))],check=True)
        actual=np.fromfile(dest,dtype="<f4").reshape(ref.shape)
        error=np.abs(actual-ref)
        record={"n":len(actual),"outputs":float(error[:,:6].max()),"trim":float(error[:,6].max()),
                "state":float(error[:,7:9].max()),"plastic_weights":float(error[:,9:].max()),
                "population":sorted(set(actual[:,8].astype(int).tolist()))}
        record["max_abs_error"]=float(error.max())
        result["step_and_learn" if online else "step"]=record
        if index==0 and online:
            assert record["population"]==[16,20,24],record
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--trained",action="store_true")
    args=parser.parse_args()
    output=RUN/("selfgen_vehicle_v7_final_parity.json" if args.trained else "selfgen_vehicle_v7_pretraining_gate.json")
    record={"parity":{},"mac":{},"growth":{}}
    if not args.trained:
        record["geometry"]=geometry()
        generator=torch.Generator().manual_seed(88)
        a=torch.rand(2,37,19,generator=generator).mul(.91).add(.08).requires_grad_()
        b=torch.rand(2,37,19,generator=generator).mul(.04).requires_grad_()
        s=scan(a,b)
        s.square().sum().backward()
        ac,bc=[x.detach().cuda().requires_grad_() for x in (a,b)]
        sc=scan(ac,bc)
        sc.square().sum().backward()
        record["scan_cpu_cuda"]=[float((p.cpu()-q.cpu()).abs().max().detach()) for p,q in
                                 ((s,sc),(a.grad,ac.grad),(b.grad,bc.grad))]
        assert max(record["scan_cpu_cuda"])<1e-5,record["scan_cpu_cuda"]
    rows,fixture=fixtures()
    for seed in range(3):
        for index,name in enumerate(MODELS):
            label=f"{name}_s{seed}"
            if args.trained:
                path=RUN/f"{label}.ftbin"
            else:
                torch.manual_seed(seed)
                model=build(index).eval()
                path=RUN/f"selfgen_vehicle_v7_init_{label}.ftbin"
                if index==0:
                    jumps=[]
                    x=torch.from_numpy(rows[None,:59,:52].copy())
                    with torch.no_grad():
                        for budget in (384,512,704,896,1024):
                            base=model(x)[0]
                            model.grow(budget)
                            jumps.append(float((base-model(x)[0]).abs().max()))
                    record["growth"][label]=jumps
                    assert max(jumps)==0.,jumps
                export(model,index,path)
            record["parity"][label]=parity(path,index,rows,fixture,("trained_" if args.trained else "initial_")+label)
            dest=RUN/f"selfgen_vehicle_v7_mac_probe_{label}.json"
            subprocess.run([BENCH,"smoke",path,dest,"0",str(seed)],check=True)
            record["mac"][label]=json.loads(dest.read_text())["mac_bound"]
        sparse=record["mac"][f"devgrow_online_s{seed}"]
        mamba=record["mac"][f"mamba_stable_s{seed}"]
        assert sparse<55000 and sparse<=.5*mamba
    record["pass"]=all(r["max_abs_error"]<1e-5 for m in record["parity"].values() for r in m.values())
    output.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2),flush=True)
    if not record["pass"]:
        raise SystemExit("FP32 parity gate failed")


if __name__=="__main__":
    main()
