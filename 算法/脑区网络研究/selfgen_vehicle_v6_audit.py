"""Edge-matched growth nulls and held-out behavioral interventions."""
import argparse
from copy import deepcopy
import math

import numpy as np

from selfgen_vehicle_v5_audit import entropy, gini, holm, paired, shuffled
from selfgen_vehicle_v5_study import sha256
from selfgen_vehicle_v6_models import MODELS, make
from selfgen_vehicle_v6_study import RUN, SEEDS, case, evaluate, file, read, save, setup, transfer_scene


def null(model, seed, n=4096):
    initial=make(MODELS[0],seed,model.goals)
    rng=np.random.default_rng(660_451+seed*676+model.goals)
    results={}
    for label,before,after,allowed in (
        ("intra_by_column",initial.local_mask,model.local_mask,~initial.local_mask),
        ("inter_indegree",initial.long_mask,model.long_mask,initial.allowed_long&~initial.long_mask),
        ("inter_outdegree",initial.long_mask.T,model.long_mask.T,initial.allowed_long.T&~initial.long_mask.T),
    ):
        start=before.flatten(1).sum(-1).numpy()
        free=allowed.flatten(1).sum(-1).numpy()
        final=after.cpu().flatten(1).sum(-1).numpy()
        samples=rng.multivariate_hypergeometric(free,int(final.sum()-start.sum()),size=n,method="marginals")
        values=gini(start+samples)
        observed=float(gini(final))
        results[label]=dict(n=n,observed=observed,p_upper=float((1+(values>=observed).sum())/(n+1)),
                            null_mean=float(values.mean()),null_p95=float(np.quantile(values,.95)),
                            initial_degree=start.tolist(),final_degree=final.tolist(),
                            edges=int(final.sum()))
    return results


def mutual(table):
    total=table.sum()
    if total<=0:
        return 0.
    return entropy(table.sum(0))-sum(row.sum()*entropy(row) for row in table)/total


def specialization(baseline,suite):
    route=np.asarray(baseline["route_by_phase"])
    target=np.asarray(baseline["target"])
    nbits=2 if suite=="a" else 3
    table=route.sum(0)
    cue=[]
    for bit in range(nbits):
        labels=(target>>(nbits-1-bit))&1
        phase=0 if suite=="a" else bit
        counts=np.stack([route[labels==label,phase].sum(0) for label in range(2)])
        cue.append(dict(phase=phase,mi_bits=mutual(counts),counts=counts.tolist()))
    return dict(phase_mi_bits=mutual(table),hard_route_information_bits=entropy(table.sum(0))-math.log2(3),
                phase_counts=table.tolist(),cue_mi=cue)


def correctness(payload):
    return np.asarray(payload["correct_bits"]).all(1).astype(float)


def navigation(payload):
    return np.asarray(payload["row_clear"],dtype=float)


def compact(payload):
    return {key:payload[key] for key in ("metrics","counts","correct_bits","safe","row_clear","min_gap")}


def audit(suite,seed):
    stage="phase1" if suite=="a" else "sequential_rule_then_fault"
    path=file(suite,MODELS[0],seed,stage)
    model,_=read(path)
    select=case(suite,"unseen_256" if suite=="a" else "unseen_512",60+seed,128)
    select_fault=transfer_scene(suite,60+seed,"fault",128)
    nominal=case(suite,"unseen_256" if suite=="a" else "unseen_512",seed,512)
    fault=transfer_scene(suite,seed,"fault",512)
    nbase=evaluate(model,suite,nominal)
    fbase=evaluate(model,suite,fault)
    selected_nominal=evaluate(model,suite,select)
    selected_fault=evaluate(model,suite,select_fault)
    order=np.argsort(-model.long_mask.sum(1).cpu().numpy(),kind="stable")
    ordinary=int(order[len(order)//2])
    highest=int(order[0])
    candidates=[]
    for col in order[:4]:
        model.lesion[int(col)]=0
        mm=(correctness(selected_nominal)-correctness(evaluate(model,suite,select))).mean()
        nr=(navigation(selected_fault)-navigation(evaluate(model,suite,select_fault))).mean()
        candidates.append((mm-nr,int(col),float(mm),float(nr)))
        model.lesion[int(col)]=1
    memory=max(candidates)[1]
    interventions={}
    for col in sorted({memory,highest,ordinary}):
        model.lesion[col]=0
        interventions[f"column_{col}"]=dict(nominal=compact(evaluate(model,suite,nominal)),
                                         fault=compact(evaluate(model,suite,fault)))
        model.lesion[col]=1
    model.fast_lesion.zero_()
    interventions["fast_path"]=dict(nominal=compact(evaluate(model,suite,nominal)),
                                    fault=compact(evaluate(model,suite,fault)))
    model.fast_lesion.fill_(1.)
    rewired,swaps=shuffled(model,87_535+seed)
    interventions["degree_preserving_rewire"]=dict(nominal=compact(evaluate(rewired,suite,nominal)),
                                                   fault=compact(evaluate(rewired,suite,fault)))
    rng=np.random.default_rng(53_189+seed)
    effects={}
    for label,item in interventions.items():
        mem=correctness(nbase)-correctness(item["nominal"])
        nav=navigation(fbase)-navigation(item["fault"])
        mem_drop,nav_drop=paired(mem,rng),paired(nav,rng)
        # Different scenarios in each endpoint. Bootstrap their contrasts independently.
        mem_draw=mem[rng.integers(0,len(mem),(4096,len(mem)))].mean(-1)
        nav_draw=nav[rng.integers(0,len(nav),(4096,len(nav)))].mean(-1)
        effects[label]=dict(memory=mem_drop,fault_navigation=nav_drop,
                           memory_minus_navigation_ci95=np.quantile(mem_draw-nav_draw,[.025,.975]).tolist())
    memory_effect=effects[f"column_{memory}"]
    reflex_effect=effects["fast_path"]
    strict=(memory_effect["memory"]["ci95"][0]>0 and
            memory_effect["memory_minus_navigation_ci95"][0]>0 and
            reflex_effect["fault_navigation"]["ci95"][0]>0 and
            reflex_effect["memory_minus_navigation_ci95"][1]<0)
    return dict(suite=suite,seed=seed,checkpoint_stage=stage,checkpoint_sha256=sha256(path),
                growth_null=null(model,seed),specialization=specialization(nbase,suite),
                calibration_candidates=candidates,highest_degree=highest,ordinary=ordinary,memory_hub=memory,
                swaps=swaps,interventions=interventions,effects=effects,strict_double_dissociation=strict,
                baselines=dict(nominal=compact(nbase),fault=compact(fbase)))


def run(suites,seeds):
    import json

    for suite in suites:
        for seed in seeds:
            source=file(suite,MODELS[0],seed,"phase1" if suite=="a" else "sequential_rule_then_fault")
            if not source.exists():
                continue
            path=RUN/f"{suite}_topology_s{seed}.json"
            if path.exists():
                report=json.loads(path.read_text())
            else:
                report=audit(suite,seed)
                save(path,report)
            report.setdefault("checkpoint_stage","phase1" if suite=="a" else "sequential_rule_then_fault")
            print(suite,seed,"dissociation",report["strict_double_dissociation"],flush=True)
    reports=[]
    for suite in ("a","b"):
        for seed in SEEDS:
            path=RUN/f"{suite}_topology_s{seed}.json"
            if path.exists():
                report=json.loads(path.read_text())
                report.setdefault("checkpoint_stage","phase1" if suite=="a" else "sequential_rule_then_fault")
                reports.append(report)
    holm([row for report in reports for row in report["growth_null"].values()])
    save(RUN/"topology_audit.json",reports)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--suites",nargs="+",default=("a","b"))
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    q=p.parse_args()
    setup()
    run(q.suites,q.seeds)

