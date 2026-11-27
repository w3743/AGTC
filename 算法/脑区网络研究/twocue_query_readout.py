"""Compare query readouts on frozen, pre-query FreeTopo states."""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from internal_degree_twocue import make_cases, prior_model
from internal_rewire_twocue import ROOT, SEEDS, TEST_GAPS, TRAIN_GAPS, digest, write


GATED_ARMS = ("fixed", "query_only", "query_state")
ARMS = (*GATED_ARMS, "query_linear", "query_low_rank")
DATA_SEEDS = {"train": 330211000, "dev": 330222000, "test": 330244000}
DEV_GAPS = (64, 128)
PRIMARY_GAPS = (256, 512)


class Readout(nn.Module):
    def __init__(self, arm, prototype):
        super().__init__()
        modules, width = prototype.shape
        self.arm = arm
        self.register_buffer("prototype", prototype)
        if arm == "query_low_rank":
            self.linear = nn.Sequential(nn.Linear(modules * width, 5, bias=False), nn.Linear(5, 8))
            return
        if arm == "query_linear":
            self.linear = nn.Linear(modules * width, 8)
            return
        size = 8
        self.value = nn.Parameter(torch.empty(modules, 4, width).normal_(std=0.25))
        self.module_key = nn.Parameter(torch.empty(modules, size).normal_(std=0.05))
        self.query = nn.Parameter(torch.empty(2, size).normal_(std=0.15))
        self.key = nn.Linear(width, size, bias=False)
        self.bias = nn.Parameter(torch.zeros(2, 4))

    def components(self, hidden):
        keys = self.key(hidden if self.arm == "query_state" else self.prototype)
        keys = keys + self.module_key
        query = self.query
        if self.arm == "fixed":
            query = query.mean(dim=0, keepdim=True).expand_as(query)
        gates = torch.einsum("qh,...mh->...qm", query, keys) / query.shape[-1] ** 0.5
        gates = gates.softmax(dim=-1).expand(len(hidden), 2, -1)
        values = torch.einsum("bmd,mcd->bmc", hidden, self.value)
        return gates.unsqueeze(-1) * values.unsqueeze(1), gates, values

    def forward(self, hidden):
        if self.arm not in GATED_ARMS:
            return self.linear(hidden.flatten(1)).reshape(-1, 2, 4)
        contributions, _, _ = self.components(hidden)
        return contributions.sum(2) + self.bias


@torch.no_grad()
def encode_cases(model, cases, original_readout=False):
    """Both questions reuse a single state, extracted before either is seen."""
    model.eval()
    result = []
    for gap, (prefix, query, _), labels in cases:
        hidden, original = [], []
        with parametrize.cached():
            for start in range(0, prefix.shape[1], 384):
                observations = prefix[:, start:start + 384]
                state = model.initial_state(observations.shape[1])
                for row in observations:
                    state = model.step({"patch": row}, state).state
                hidden.append(state.h * model.R[None, :, None])
                if original_readout:
                    both_queries = type(state)(*(
                        None if item is None else item.repeat_interleave(2, dim=0) for item in state
                    ))
                    end = 2 * (start + observations.shape[1])
                    model.step({"patch": query[2 * start:end]}, both_queries)
                    original.append(model.pre_action.reshape(-1, 2, 4))
        result.append((gap, torch.cat(hidden), labels, torch.cat(original) if original else None))
    return result


def score_metrics(logits, labels):
    predictions = logits.argmax(-1).reshape_as(labels)
    hits = predictions.eq(labels)
    return dict(groups=len(labels), joint_correct=int(hits.flatten(1).all(1).sum()),
                joint=hits.flatten(1).all(1).float().mean().item(),
                per_cue=hits.float().mean((0, 1)).tolist())


@torch.no_grad()
def evaluate(head, cases, diagnostics=False, raw=False):
    rows = []
    for gap, hidden, labels, original in cases:
        logits = original if head is None else head(hidden)
        metrics = dict(gap=gap, **score_metrics(logits, labels))
        if raw:
            metrics.update(predictions=logits.argmax(-1).reshape_as(labels).tolist(), labels=labels.tolist())
        if diagnostics and head is not None and head.arm in GATED_ARMS:
            contributions, gates, values = head.components(hidden)
            swapped = (gates.flip(1).unsqueeze(-1) * values.unsqueeze(1)).sum(2) + head.bias
            masked = (logits.unsqueeze(2) - contributions).argmax(-1)
            good = masked.eq(labels.flatten(0, 1).unsqueeze(-1))
            per_module = good.float().mean(0).transpose(0, 1)
            joint = good.reshape(len(labels), 6, -1).all(1).float().mean(0)
            metrics.update(swap=score_metrics(swapped, labels),
                           swap_labels_changed=int((swapped.argmax(-1) != logits.argmax(-1)).sum()),
                           beta_per_cue=per_module.tolist(), beta_joint=joint.tolist(),
                           route_total_variation=(gates[:, 0] - gates[:, 1]).abs().sum(-1).mean().item() / 2,
                           highest_gate_changed=(gates[:, 0].argmax(-1) != gates[:, 1].argmax(-1)).float().mean().item())
        rows.append(metrics)
    return rows


def mean_joint(rows, gaps):
    return sum(row["joint"] for row in rows if row["gap"] in gaps) / len(gaps)


def fit_head(arm, seed, train, dev, steps):
    torch.manual_seed(seed + 87916)
    hidden = torch.cat([features for _, features, _, _ in train])
    labels = torch.cat([answer.flatten(0, 1) for _, _, answer, _ in train])
    head = Readout(arm, hidden.mean(0).cpu()).to(hidden.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.004, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed + 330314)
    minibatches = torch.randint(len(hidden), (steps, 128), generator=rng).to(hidden.device)
    highest, best_state, best_step = -1, None, None
    history = []
    for step, indices in enumerate(minibatches, 1):
        loss = F.cross_entropy(head(hidden[indices]).flatten(0, 1), labels[indices].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == steps:
            scores = evaluate(head, dev)
            history.append(dict(step=step, loss=loss.item(), validation=scores))
            metric = mean_joint(scores, DEV_GAPS)
            if metric > highest:
                highest, best_state, best_step = metric, copy.deepcopy(head.state_dict()), step
    head.load_state_dict(best_state)
    return head, best_step, history


def specialization_modules(dev_scores):
    # Maximize the selective damage to one cue relative to the other on development data.
    baseline = torch.tensor([row["per_cue"] for row in dev_scores]).mean(0)
    drop = baseline - torch.tensor([row["beta_per_cue"] for row in dev_scores]).mean(0)
    difference = drop[:, 0] - drop[:, 1]
    return [int(difference.argmax()), int(difference.argmin())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=ROOT / "runs/internal_rewire_twocue_v1")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/twocue_query_readout_v2")
    parser.add_argument("--backbone", choices=("fixed", "dense"), default="fixed")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--train-groups", type=int, default=512)
    parser.add_argument("--eval-groups", type=int, default=256)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if min(args.steps, args.train_groups, args.eval_groups) < 1:
        parser.error("All training and sample counts must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    params = dict(arms=ARMS, seeds=SEEDS, data_seeds=DATA_SEEDS, train_gaps=TRAIN_GAPS,
                  dev_gaps=DEV_GAPS, test_gaps=TEST_GAPS, primary_gaps=PRIMARY_GAPS,
                  backbone=args.backbone, steps=args.steps, train_groups_per_gap=args.train_groups,
                  eval_groups_per_gap=args.eval_groups, batch_histories=128, lr=0.004,
                  device=args.device, torch=str(torch.__version__),
                  hardware=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                  checkpoint_sha256={seed: digest(args.prior / f"{args.backbone}_seed{seed}.pt") for seed in SEEDS},
                  sources={path.name: digest(path) for path in (
                      Path(__file__), ROOT / "freetopo_can.py", ROOT / "optdigits_k_schedule_study.py",
                      ROOT / "public_sequence_bench.py", ROOT / "internal_rewire.py",
                      ROOT / "internal_degree_twocue.py", ROOT / "internal_rewire_twocue.py",
                      ROOT.parent / "rnn研究/experiments/evolving_rnn_two_cues.py")})
    protocol = args.out / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text(encoding="utf-8")) != json.loads(json.dumps(params)):
        raise ValueError("This output directory contains a different protocol")
    write(protocol, params)
    summary = []
    for seed in SEEDS:
        path = args.out / f"seed{seed}.json"
        if path.exists():
            summary.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        model, _, _ = prior_model(args, args.backbone, seed)
        train = encode_cases(model, make_cases(DATA_SEEDS["train"], TRAIN_GAPS, args.train_groups, args.device))
        dev = encode_cases(model, make_cases(DATA_SEEDS["dev"], DEV_GAPS, args.eval_groups, args.device))
        trained = {arm: fit_head(arm, seed, train, dev, args.steps) for arm in ARMS}
        test = encode_cases(model, make_cases(DATA_SEEDS["test"], TEST_GAPS, args.eval_groups, args.device),
                            original_readout=True)
        records = dict(seed=seed, original=evaluate(None, test, raw=True), readouts={})
        weights = {}
        for arm, (head, step, history) in trained.items():
            dev_diagnostics = evaluate(head, dev, diagnostics=True)
            test_diagnostics = evaluate(head, test, diagnostics=True, raw=True)
            records["readouts"][arm] = dict(best_step=step, curve=history,
                                            parameters=sum(p.numel() for p in head.parameters()),
                                            development=dev_diagnostics, test=test_diagnostics)
            if arm in GATED_ARMS:
                records["readouts"][arm]["specialization_modules"] = specialization_modules(dev_diagnostics)
            weights[arm] = head.cpu().state_dict()
        weight_path = args.out / f"seed{seed}_readouts.pt"
        temporary = weight_path.with_suffix(".pt.tmp")
        torch.save(weights, temporary)
        temporary.replace(weight_path)
        records["weights_sha256"] = digest(weight_path)
        write(path, records)
        summary.append(records)
        compact = {arm: round(mean_joint(row["test"], PRIMARY_GAPS), 4)
                   for arm, row in records["readouts"].items()}
        print(f"seed {seed}: full query update {mean_joint(records['original'], PRIMARY_GAPS):.4f}; {compact}", flush=True)
    write(args.out / "summary.json", [dict(seed=row["seed"],
                                          original=mean_joint(row["original"], PRIMARY_GAPS),
                                          readouts={arm: mean_joint(record["test"], PRIMARY_GAPS)
                                                    for arm, record in row["readouts"].items()}) for row in summary])


if __name__ == "__main__":
    main()
