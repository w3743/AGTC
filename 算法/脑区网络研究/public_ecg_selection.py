"""ECG200 pilot: fixed training budget, balanced loss and balanced checkpoint selection."""
import argparse
import copy
import json
from pathlib import Path
import os
import torch
from torch.nn import functional as F
from public_sequence_bench import BATCH, LR, evaluate, forward, freetopo, load_data

def balanced(cm):
    return sum(row[i] / sum(row) for i, row in enumerate(cm)) / len(cm)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_cache = (Path(os.environ["LOCALAPPDATA"]) / "AGTC" / "ucr"
                     if "LOCALAPPDATA" in os.environ else Path.home() / ".cache" / "agtc-ucr")
    parser.add_argument("--cache", type=Path, default=default_cache)
    parser.add_argument("--out", type=Path, default=Path("runs/public_readout_v1"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    data, classes = load_data("ECG200", args.cache)
    x, y = data[0]
    vx, vy = data[1]
    history, candidates = {}, {}
    for arm in ("plain", "weighted"):
        history[arm] = {}
        for seed in range(3):
            torch.manual_seed(seed)
            model = freetopo(True, classes, x.shape[-1])
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
            batches = torch.Generator().manual_seed(10000 + seed)
            weight = len(y) / (classes * y.bincount().float()) if arm == "weighted" else None
            old_best, best = -1, (-1, float("-inf"))
            trace = []
            for step in range(1, 97):
                model.train()
                ids = torch.randint(len(x), (BATCH,), generator=batches)
                logits, aux, route, _ = forward(model, x[ids])
                loss = F.cross_entropy(logits, y[ids], weight=weight) + 0.1 * (aux + route)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                if step % 24 == 0:
                    val = evaluate(model, data[1])
                    with torch.no_grad():
                        ce = float(F.cross_entropy(forward(model, vx)[0], vy))
                    criterion = balanced(val["confusion"]), -ce
                    trace.append(dict(step=step, val=val, ce=ce))
                    if criterion > best:
                        best = criterion
                        candidates[arm,seed] = (copy.deepcopy(model),criterion,step)
                    if arm == "plain" and val["correct"] > old_best:
                        old_best = val["correct"]
                        candidates["original", seed] = (copy.deepcopy(model),None,step)
            history[arm][seed] = trace
    selected = max(("plain","weighted"),key=lambda a:sum(candidates[a,s][1][0] for s in range(3)))
    results={}
    for arm in ("original",selected):
        results[arm]=[]
        for seed in range(3):
            model, _, step = candidates[arm,seed]
            test=evaluate(model,data[2])
            results[arm].append(dict(seed=seed,step=step,test=test,balanced=balanced(test["confusion"])))
    result=dict(dataset="ECG200", selected=selected, validation=history, test=results)
    out=args.out
    out.mkdir(parents=True, exist_ok=True)
    (out/"ECG200.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(selected,[(a,[(v["step"],v["test"]["correct"],round(v["balanced"],3)) for v in rows]) for a,rows in results.items()])

if __name__=="__main__":
    main()
