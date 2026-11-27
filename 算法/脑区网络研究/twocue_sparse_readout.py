"""Learn a readout with the same number of microcolumns per query."""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from internal_degree_twocue import make_cases, prior_model
from internal_rewire_twocue import ROOT, SEEDS, TRAIN_GAPS, digest, write
from twocue_query_readout import Readout, encode_cases, score_metrics


WIDTHS = (2, 4, 8)
RANK_DELAYS = (16, 32, 64, 128)
DEV_DELAYS = (64, 128)
GAPS = (0, 4, 16, 32, 64, 128, 256, 512)
DATA_SEEDS = dict(train=330211000, rank=330250000, dev=330251000, test=330255000)


def collect(cases):
    return torch.cat([features for _, features, _, _ in cases]), torch.cat(
        [labels.flatten(0, 1) for _, _, labels, _ in cases]
    )


def components(head, hidden):
    first, second = head.linear
    features = torch.einsum("bmd,rmd->bmr", hidden, first.weight.reshape(5, 16, 12))
    return torch.einsum("bmr,qcr->bqmc", features, second.weight.reshape(2, 4, 5))


def apply_mask(head, values, mask):
    return (values * mask[:, :, None]).sum(dim=2) + head.linear[1].bias.reshape(2, 4)


@torch.no_grad()
def select_support(head, hidden, labels, shared):
    values = components(head, hidden)
    mask = torch.ones((2, 16), dtype=torch.bool, device=hidden.device)
    choices = {}
    for width in reversed(range(min(WIDTHS), 16)):
        # Candidate i removes just column i from the current sum.
        candidates = apply_mask(head, values, mask).unsqueeze(2) - values
        targets = labels[:, :, None, None].expand(-1, -1, values.shape[2], 1)
        losses = (candidates.logsumexp(-1) - candidates.gather(-1, targets).squeeze(-1)).mean(0)
        losses.masked_fill_(~mask, torch.inf)
        selected = losses.mean(0).argmin().repeat(2) if shared else losses.argmin(-1)
        mask.scatter_(1, selected[:, None], False)
        if width in WIDTHS:
            choices[width] = mask.clone()
    return choices


def random_support(draw, seed, device):
    rng = torch.Generator().manual_seed(781939 + seed * 194 + draw)
    order = torch.rand(2, 16, generator=rng).argsort(-1).to(device)
    return {width: torch.zeros_like(order, dtype=torch.bool).scatter_(1, order[:, :width], True)
            for width in WIDTHS}


@torch.no_grad()
def evaluate(head, mask, cases, raw=False):
    results = []
    for gap, hidden, labels, _ in cases:
        values = components(head, hidden)
        logits = apply_mask(head, values, mask)
        result = dict(gap=gap, **score_metrics(logits, labels))
        if raw:
            swap = apply_mask(head, values, mask.flip(0))
            result.update(swapped=score_metrics(swap, labels),
                          changed=int((logits.argmax(-1) != swap.argmax(-1)).sum()),
                          predictions=logits.argmax(-1).reshape_as(labels).tolist(),
                          predictions_swapped=swap.argmax(-1).reshape_as(labels).tolist())
        results.append(result)
    return results


def fit(reference, mask, train, dev, schedule):
    head = copy.deepcopy(reference)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.01)
    hidden, labels = train
    best, best_step, saved, trajectory = -1, 0, None, []
    for step in range(len(schedule) + 1):
        if step:
            ids = schedule[step - 1]
            logits = apply_mask(head, components(head, hidden[ids]), mask)
            loss = F.cross_entropy(logits.flatten(0, 1), labels[ids].flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if step % 50 == 0 or step == len(schedule):
            rows = evaluate(head, mask, dev)
            score = sum(row["joint_correct"] for row in rows)
            trajectory.append(dict(step=step, joint_correct=score))
            if score > best:
                best, best_step, saved = score, step, copy.deepcopy(head.state_dict())
    head.load_state_dict(saved)
    return head, best_step, trajectory


def run_seed(args, seed, config, raw_protocol):
    model, _, _ = prior_model(args, "fixed", seed)
    cases = {partition: encode_cases(model, make_cases(DATA_SEEDS[partition], gaps,
                                                       count, args.device))
             for partition, gaps, count in (
                 ("train", TRAIN_GAPS, args.train_groups),
                 ("rank", RANK_DELAYS, args.eval_groups),
                 ("dev", DEV_DELAYS, args.eval_groups),
                 ("test", GAPS, args.eval_groups),
             )}
    train = collect(cases["train"])
    readout_path = args.reference / f"seed{seed}_readouts.pt"
    saved = torch.load(readout_path, weights_only=True, map_location=args.device)["query_low_rank"]
    reference = Readout("query_low_rank", saved["prototype"]).to(args.device)
    reference.load_state_dict(saved)
    all_modules = torch.ones((2, 16), dtype=torch.bool, device=args.device)
    with torch.no_grad():
        probes = train[0][:128]
        torch.testing.assert_close(apply_mask(reference, components(reference, probes), all_modules),
                                   reference(probes), atol=2e-5, rtol=1e-5)
    search = collect(cases["rank"])
    choices = {"shared": select_support(reference, *search, shared=True),
               "query": select_support(reference, *search, shared=False)}
    choices.update({f"random{draw}": random_support(draw, seed, args.device) for draw in range(3)})
    rng = torch.Generator().manual_seed(57112 + seed)
    schedule = torch.randint(len(train[0]), (args.steps, 128), generator=rng).to(args.device)
    models = [("all", 16, all_modules)]
    models.extend((arm, width, mask) for arm, sizes in choices.items() for width, mask in sizes.items())
    labels = {gap: answers.tolist() for gap, _, answers, _ in cases["test"]}
    records, snapshots = [], {}
    for arm, width, mask in models:
        if not bool((mask.sum(-1) == width).all()):
            raise ValueError("Read budget is inconsistent")
        before = evaluate(reference, mask, cases["test"])
        head, step, curve = fit(reference, mask, train, cases["dev"], schedule)
        if arm == "all":
            torch.testing.assert_close(apply_mask(head, components(head, probes), all_modules),
                                       head(probes), atol=2e-5, rtol=1e-5)
        after = evaluate(head, mask, cases["test"], raw=True)
        record = dict(arm=arm, width=width, best_step=step, dev_curve=curve,
                      kept=[row.nonzero().flatten().tolist() for row in mask],
                      union_count=int(mask.any(0).sum()), baseline=before, test=after)
        records.append(record)
        snapshots[f"{arm}_{width}"] = dict(head=head.cpu().state_dict(), mask=mask.cpu())
        print(seed, arm, width, step,
              [round(result["joint"], 4) for result in after[-2:]], flush=True)
    filename = args.out / f"seed{seed}.pt"
    pending = filename.with_suffix(".pt.tmp")
    torch.save(snapshots, pending)
    pending.replace(filename)
    result = dict(seed=seed, labels=labels, records=records, weights_sha256=digest(filename),
                  backbone_sha256=config["backbone_sha256"][seed],
                  reference_sha256=raw_protocol["checkpoint_sha256"][str(seed)],
                  trained_readout_sha256=digest(readout_path))
    write(filename.with_suffix(".json"), result)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/twocue_sparse_readout_v1")
    parser.add_argument("--prior", type=Path, default=ROOT / "runs/internal_rewire_twocue_v1")
    parser.add_argument("--reference", type=Path, default=ROOT / "runs/twocue_query_readout_v2")
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--train-groups", type=int, default=512)
    parser.add_argument("--eval-groups", type=int, default=256)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if min(args.steps, args.train_groups, args.eval_groups) < 1:
        parser.error("Training steps and split sizes must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    proto_ref = args.reference / "protocol.json"
    raw_protocol = json.loads(proto_ref.read_text(encoding="utf-8"))
    if raw_protocol["backbone"] != "fixed":
        raise ValueError("Expected the fixed four-edge backbone")
    config = dict(
        width_options=WIDTHS, seeds=SEEDS, rank_delays=RANK_DELAYS, dev_delays=DEV_DELAYS,
        test_delays=GAPS, primary_delays=(256, 512), dataset_seeds=DATA_SEEDS, steps=args.steps,
        train_groups_per_delay=args.train_groups, eval_groups_per_delay=args.eval_groups,
        learning_rate=.002, optimizer="AdamW", device=args.device,
        hardware=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        torch=str(torch.__version__), previous_protocol_sha256=digest(proto_ref),
        backbone_sha256={seed: digest(args.prior / f"fixed_seed{seed}.pt") for seed in SEEDS},
        source_sha256={path.name: digest(path) for path in (
            Path(__file__), ROOT / "twocue_query_readout.py", ROOT / "internal_degree_twocue.py",
            ROOT / "freetopo_can.py", ROOT / "internal_rewire_twocue.py",
            ROOT / "internal_rewire.py", ROOT / "optdigits_k_schedule_study.py",
            ROOT / "public_sequence_bench.py",
            ROOT.parent / "rnn研究/experiments/evolving_rnn_two_cues.py")})
    if config["backbone_sha256"] != {int(k): v for k, v in raw_protocol["checkpoint_sha256"].items()}:
        raise ValueError("The starting readout was trained on different backbone weights")
    out_proto = args.out / "protocol.json"
    if out_proto.exists() and json.loads(out_proto.read_text(encoding="utf-8")) != json.loads(json.dumps(config)):
        raise ValueError("Existing output directory belongs to another run configuration")
    write(out_proto, config)
    summaries = []
    for seed in SEEDS:
        readout = args.reference / f"seed{seed}_readouts.pt"
        expected = json.loads((args.reference / f"seed{seed}.json").read_text(encoding="utf-8"))
        if digest(readout) != expected["weights_sha256"]:
            raise ValueError("Starting readout checkpoint digest differs")
        path = args.out / f"seed{seed}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["weights_sha256"] != digest(args.out / f"seed{seed}.pt"):
                raise ValueError("Output checkpoint digest differs")
            records = saved["records"]
        else:
            records = run_seed(args, seed, config, raw_protocol)
        summaries.extend(dict(seed=seed, arm=row["arm"], width=row["width"], kept=row["kept"],
                              best_step=row["best_step"], union_count=row["union_count"],
                              test=[{key: item[key] for key in ("gap", "joint", "swapped", "changed")}
                                    for item in row["test"]]) for row in records)
    write(args.out / "summary.json", summaries)


if __name__ == "__main__":
    main()
