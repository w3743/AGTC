"""Compare derivatives on identical trajectories with/without the sensory feedback path."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from audit_navigation_gap import load
from baselines import CausalTransformer, MambaSSM
from freetopo_can import FreeTopoCAN
from micro_agtc import MicroAGTC
from train_compare import rollout


def gradient(model, weights, horizon, seed, cut, device):
    env = MicroAGTC(device)
    env.T_train = horizon
    model.zero_grad(set_to_none=True)
    torch.manual_seed(100000 + seed)
    step = model.step
    def observed_step(obs, state, **kw):
        inputs = {k:v.detach() for k,v in obs.items()} if cut else obs
        return step(inputs, state, **kw)
    with patch.object(model, "step", observed_step):
        loss, stats = rollout(env, model, 32, torch.Generator(device=device).manual_seed(seed),
                              noise_rng=torch.Generator(device=device).manual_seed(seed + 500),
                              curriculum=1.0, loss_weights=weights)
        loss.backward()
    grads = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                       for p in model.parameters() if p.requires_grad])
    return grads.double(), {k:float(stats[k].detach()) for k in
                            ("total_loss","goal_loss","world_loss","action_reg")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(3)
    result={}
    for name,cls in [("Full0",FreeTopoCAN),("CT",CausalTransformer),("Mamba",MambaSSM)]:
        path=args.checkpoints/(name+".pt")
        meta=torch.load(path,map_location="cpu",weights_only=True)["meta"]
        model=load(cls,path).train().to(args.device)
        rows=[]
        for horizon in (24,48,96):
            for seed in (731231,731232,731233,731234,731235):
                g1,s1=gradient(model,meta["loss_weights"],horizon,seed,False,args.device)
                g2,s2=gradient(model,meta["loss_weights"],horizon,seed,True,args.device)
                if max(abs(s1[k]-s2[k]) for k in s1)>1e-6:
                    raise ValueError(f"Unmatched forward pass: {s1} vs {s2}")
                rows.append(dict(horizon=horizon,seed=seed,batch=32,full=float(g1.norm()),
                                 cut=float(g2.norm()),cosine=float(torch.nn.functional.cosine_similarity(g1,g2,dim=0)),
                                 forward_stats=s1))
        result[name]=rows
        print(name,[(h, sorted(v["full"] for v in rows if v["horizon"]==h)[2],
                     sorted(v["cut"] for v in rows if v["horizon"]==h)[2]) for h in (24,48,96)],flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
