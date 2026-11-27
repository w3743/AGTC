"""Structural, causal, and environment gates to run before training."""
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

import selfgen_vehicle_v6_hard_env as b
from selfgen_vehicle_v5_study import save_json
from selfgen_vehicle_v6_models import (ADAPTER_LIMIT, D, FAST, H, K, M, PROTOTYPES, SLOW, MODELS,
                                       LOCAL_EDGES, LONG_EDGES, make)

RUN = Path(__file__).parent / "runs/selfgen_vehicle_v6"


class Tests(unittest.TestCase):
    def test_growth_has_exact_zero_forward_jump(self):
        m = make(MODELS[0], 0, 8)
        opt = torch.optim.AdamW(m.parameters())
        x = torch.randn(11, D)
        s = m.initial(x)._replace(cortex=torch.randn(11,M,H)*.17,
                                 prediction=torch.randn_like(x), fast=torch.randn(11,FAST))
        for event in range(1,9):
            m.local_score.uniform_()
            m.long_score.uniform_()
            previous = m.local_mask.clone(), m.long_mask.clone()
            a, state_a = m(x,s,m.prepare())
            m.grow(opt,event)
            y, state_y = m(x,s,m.prepare())
            for before, after in zip((*a,*state_a),(*y,*state_y),strict=True):
                self.assertEqual(float((before-after).abs().max().detach()),0.)
            self.assertTrue((m.local_mask | previous[0]).equal(m.local_mask))
            self.assertTrue((m.long_mask | previous[1]).equal(m.long_mask))
        self.assertEqual(int(m.local_mask.sum()),LOCAL_EDGES)
        self.assertEqual(int(m.long_mask.sum()),LONG_EDGES)

    def test_zero_adapters_even_with_open_gates(self):
        m = make(MODELS[0],0)
        x = torch.randn(8,D)
        s = m.initial(x)._replace(tick=torch.tensor(6.),
                                 kinematics=torch.full((8,3),20.),novelty=torch.ones(8,1))
        m.kin_ready.fill_(1.)
        a, new = m(x,s,m.prepare())
        self.assertTrue((new.gate == 1).all())
        m.kin_ready.zero_()
        y, _ = m(x,s,m.prepare())
        self.assertTrue(torch.equal(a.residual,y.residual))
        a, _ = m(x,s._replace(novelty=torch.zeros(8,1)),m.prepare())
        # With the cortical state held fixed the zero-init classifier has exactly zero effect.
        self.assertEqual(float(m.order_goal(torch.randn(8,M*SLOW)).abs().max().detach()),0.)

    def test_reflex_correction_is_bounded_and_exactly_zero_at_gate_zero(self):
        m=make(MODELS[0],0).eval()
        m.kin_ready.fill_(1.)
        m.kin_floor.fill_(3.)
        with torch.no_grad():
            m.adapter.weight.normal_()
            m.adapter.bias.normal_()
            x=torch.randn(8,D)
            substrate=x.index_select(1,m.kin_index)
            perturb=torch.linspace(0,5,8)[:,None]
            s=m.initial(x)._replace(tick=torch.tensor(1.),kinematics=substrate+perturb)
            on,updated=m(x,s,m.prepare())
            m.kin_ready.zero_()
            off,_=m(x,s,m.prepare())
            self.assertEqual(float(updated.gate[0,0]),0.)
            self.assertTrue(torch.equal(on.residual[0],off.residual[0]))
            self.assertTrue(((on.residual-off.residual).abs()<=ADAPTER_LIMIT*updated.gate+1e-6).all())

    def test_nominal_training_short_path_matches_policy_bitwise(self):
        m=make(MODELS[0],0)
        s=m.initial(torch.zeros(8,D))
        for _ in range(4):
            x=torch.randn(8,D)
            m.phase1_training=False
            normal,baseline=m(x,s,m.prepare())
            m.phase1_training=True
            optimized,s=m(x,s,m.prepare())
            for before,after in zip((*normal,*baseline[:-1]),(*optimized,*s[:-1]),strict=True):
                self.assertTrue(torch.equal(before,after))
    def test_cue_and_decoy_counterfactual(self):
        a = b.sample(96,94719)
        q = b.env.reset(a.base)
        for index, swap in enumerate(b.SWAPS):
            s = b.sample(96,94719,intervention=swap)
            self.assertTrue(torch.equal(b.target_class(a)^b.target_class(s),
                                        torch.full((96,),1<<(2-index))))
            for key in ("timer","dropout","spikes","patch","slip"):
                self.assertTrue(torch.equal(getattr(a,key),getattr(s,key)),key)
            for key in ("initial","row","exit","obstacle","pads","goals","camera_objects","traction"):
                self.assertTrue(torch.equal(getattr(a.base,key),getattr(s.base,key)),key)
            for t in (0,53,139,140,199,261,270,320,350,511):
                x,y=b.frame(q,a,t),b.frame(q,s,t)
                local=(t-a.timer[:,index]>=0)&(t-a.timer[:,index]<4)
                self.assertTrue(torch.equal((x!=y).any(-1),local))
                self.assertTrue(torch.equal(x[:,:8],y[:,:8]))
                self.assertTrue(torch.equal(x[:,12:],y[:,12:]))
        s=b.sample(96,94719,intervention="relocate_decoy_charger")
        self.assertTrue(torch.equal(b.target_class(a),b.target_class(s)))
        self.assertTrue(torch.equal(a.base.pads,s.base.pads))
        self.assertTrue(torch.equal(a.base.camera_objects[:,:3],s.base.camera_objects[:,:3]))
        self.assertTrue((s.base.camera_objects[:,3,0]>a.base.camera_objects[:,3,0]).all())

    def test_sparse_operation_bound(self):
        for name in MODELS[:2]:
            m=make(name,1,8).eval()
            if m.develop:
                opt=torch.optim.AdamW(m.parameters())
                # Concentrate growth in the first receiver to test a worst-skewed graph.
                for event in range(1,9):
                    m.local_score.uniform_()
                    m.local_score[0].add_(2.)
                    m.long_score.uniform_()
                    m.long_score[0].add_(2.)
                    m.grow(opt,event)
            receivers=sorted(range(M),key=lambda p: int(m.local_mask[p].sum()+H*m.long_mask[p].sum()))[-K:]
            linear=sum(layer.weight.numel() for layer in m.modules() if isinstance(layer,torch.nn.Linear))
            sparse=sum(H*D+int(m.local_mask[p].nonzero().shape[0])
                       +H*int(m.long_mask[p].nonzero().shape[0]) for p in receivers)
            other=6*3*M+6*2*PROTOTYPES*M+M*H+24+3
            self.assertEqual(m.macs(),linear+sparse+other)
            self.assertLess(m.macs(),68_000)
            self.assertLess(m.macs(),.60*make(MODELS[2],0).macs())


@torch.inference_mode()
def geometry(n=384):
    cases={}
    for horizon in (384,512):
        for mode in ("teacher","raw_servo","oracle_bits_servo"):
            s=b.sample(n,839102+horizon,"cuda","unseen",horizon)
            q=b.env.reset(s.base)
            p=b.reset(b.frame(q,s,0))
            label=F.one_hot(b.target_class(s),8).float()
            decision=torch.full_like(s.base.duration,-1)
            for t in range(horizon):
                x=b.frame(q,s,t)
                if mode=="teacher":
                    action=b.teacher(q,s)
                else:
                    logits=label if mode=="oracle_bits_servo" else torch.zeros_like(label)
                    action,p=b.action(x,p,logits,x[:,:2]*0)
                committed=(q.x>s.base.exit+.48) if mode=="teacher" else p.geometry.goal_ready
                decision=torch.where(committed&(decision<0),t,decision)
                q=b.advance(q,action,s,t)
            counts={k:int(v.sum()) for k,v in b.outcomes(q,s).items()}
            early=(decision>=0)&(decision<s.timer[:,2]+4)
            cases[f"{horizon}_{mode}"]=dict(n=n,counts=counts,
                                             decision_before_cue_c_end=int(early.sum()),
                                             min_gap_median=float(q.min_gap.median()))
            print(horizon,mode,counts,flush=True)
    passed=all(cases[f"{d}_teacher"]["counts"]["safe_arrival"]/n>=.98 and
               cases[f"{d}_raw_servo"]["counts"]["safe_arrival"]/n<.45 and cases[f"{d}_teacher"]["decision_before_cue_c_end"]==0 and cases[f"{d}_oracle_bits_servo"]["decision_before_cue_c_end"]==0 for d in (384,512))
    save_json(RUN/"geometry_gate.json",dict(cases=cases,passed=passed))
    return passed


if __name__=="__main__":
    torch.set_num_threads(1)
    RUN.mkdir(exist_ok=True)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    save_json(RUN/"unit_gate.json",dict(passed=result.wasSuccessful(),count=result.testsRun,
                                      failures=len(result.failures),errors=len(result.errors)))
    if not result.wasSuccessful() or not geometry():
        raise SystemExit(2)

