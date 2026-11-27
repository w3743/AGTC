"""Compare a closed-loop Suite B fault adapter against one-step imitation."""
import torch
from torch.nn import functional as F

import selfgen_vehicle_v5_env as a
import selfgen_vehicle_v5_study as legacy
import selfgen_vehicle_v6_hard_env as b
from selfgen_vehicle_v6_models import MODELS
from selfgen_vehicle_v6_study import (DEVICE,RUN,capture_step,evaluate,file,read,save,scene_seed,
                                      setup,transfer_scene,write_model)


def objective(model,scene,times):
    q=a.reset(scene.base)
    x=b.frame(q,scene,times[0])
    servo=b.reset(x)
    state=model.initial(x)
    weights=model.prepare()
    totals=[]
    for t in range(len(times)-1):
        x=x.detach()+.035*(x-x.detach())
        output,state=model(x,state,weights)
        action,servo=b.action(x,servo,output.goal,output.residual)
        state=model.after_action(x,action,state)
        with torch.no_grad():
            expert=b.teacher(q,scene)
            mask=(~q.hit & (q.first_stop<0))*state.gate[:,0]
        next_q=b.advance(q,action,scene,t)
        action_loss=F.smooth_l1_loss(action,expert,reduction="none",beta=.12).mean(-1)
        gap=a.clearance(next_q.x,next_q.y,next_q.heading,scene.base)
        safety=((.093-gap).relu()/.093).clamp_max(4.).square()
        totals.append(torch.stack(((action_loss*mask).sum(),(safety*mask).sum(),mask.sum())))
        q=next_q
        x=b.frame(q,scene,times[t+1])
    action,risk,weight=torch.stack(totals).sum(0)
    action,risk=action/weight.clamp_min(1),risk/weight.clamp_min(1)
    return torch.stack((action+1.2*risk,action,risk,weight))


class FaultUpdateB:
    """Train only the gated head on fresh, shifted closed-loop scenes."""

    def __init__(self,model,optimizer,specimen):
        self.scene=specimen
        self.times=torch.arange(236,device=DEVICE)

        def run():
            optimizer.zero_grad(set_to_none=True)
            self.stats=objective(model,self.scene,self.times)
            self.stats[0].backward()

        self.graph=capture_step(run)

    def __call__(self,scene):
        legacy.copy_scene(self.scene.base,scene.base)
        for label in ("cues","timer","display","dropout","spikes","patch","slip"):
            getattr(self.scene,label).copy_(getattr(scene,label))
        self.graph.replay()
        return self.stats

def train(seed=0):
    setup()
    suite,name="b",MODELS[0]
    original=file(suite,name,seed,"rule")
    model,_=read(original)
    for key,param in model.named_parameters():
        param.requires_grad_(key.startswith("adapter."))
    tuned=list(model.adapter.parameters())
    opt=torch.optim.AdamW(tuned,lr=.0022,weight_decay=.001,fused=True)
    rng=scene_seed(suite,seed)
    batch=12

    def scene(index):
        return b.sample(batch,rng+137*index,DEVICE,"train",384,shift="fault")

    graph=FaultUpdateB(model,opt,scene(0))
    changes=[]
    for update in range(1,25):
        stats=graph(scene(update))
        grad=torch.nn.utils.clip_grad_norm_(tuned,1.,error_if_nonfinite=True)
        opt.step()
        if update in (1,6,12,24):
            row=dict(update=update,losses=stats.detach().tolist(),grad=float(grad))
            changes.append(row)
            print(row,flush=True)
    del graph
    result={}
    for regime in ("nominal","rule","fault"):
        result[regime]=evaluate(model,suite,transfer_scene(suite,43,regime))
        print(regime,result[regime]["metrics"],flush=True)
    result["history"]=changes
    result["evaluation_seed"]=43
    result["source_sha256"]=legacy.sha256(original)
    write_model(model,file(suite,name,seed,"closed_fault_development_probe"),
                dict(suite=suite,model=name,seed=seed,history=changes,scope="development probe"))
    save(RUN/"b_closed_fault_development_probe.json",result)


if __name__=="__main__":
    train()

