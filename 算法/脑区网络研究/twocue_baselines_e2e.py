"""Paired 512-delay two-cue baselines and end-to-end query readout."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from baselines import CausalTransformer, MambaSSM, TransformerState
from internal_rewire import attach_rewire
from internal_rewire_twocue import DEV_GAPS, TEST_GAPS, TRAIN_GAPS, build_optdigits_freetopo, cue_groups
from optdigits_structure_study import model_config
from p1p2_serial_cuda import BackwardReplay, clock, sha, write_json
from public_sequence_bench import MOD_DIM, SequenceFreeTopo, attach_heads


A_ARMS = ("freetopo_dense", "freetopo_hetero", "causal_transformer", "mamba_ssm")
B_ARMS = ("e2e_all", "e2e_shared_2", "e2e_query_2", "e2e_shared_4", "e2e_query_4")
TEST_A_SEED, TEST_B_SEED, DEV_SEED = 202699000, 330255000, 108513
LONG = (256, 512)
OUTSIDE = (64, 128, 256, 512)
TARGET = 37_500


class FeatureTap:
    def _outputs(self, feat, *args, **kwargs):
        self.features = feat
        return super()._outputs(feat, *args, **kwargs)


class Transformer(FeatureTap, CausalTransformer):
    pass


class Mamba(FeatureTap, MambaSSM):
    pass


class QueryReadout(nn.Module):
    """A rank-five additive reader supporting hard, query-identity-specific masks."""

    def __init__(self, modules, width, budget, conditioned):
        super().__init__()
        self.modules, self.width, self.budget = modules, width, budget
        self.projection = nn.Linear(modules * width, 5, bias=False)
        self.answers = nn.Linear(5, 8)
        if budget == modules:
            self.register_parameter("scores", None)
        else:
            self.scores = nn.Parameter(torch.empty(2 if conditioned else 1, modules))
            nn.init.normal_(self.scores, std=.04)

    def mask(self):
        if self.scores is None:
            return self.answers.weight.new_ones(2, self.modules)
        selected = self.scores.topk(self.budget, dim=-1).indices
        hard = torch.zeros_like(self.scores).scatter(-1, selected, 1)
        if self.training:
            soft = self.scores.softmax(-1) * self.budget
            hard = hard + (soft - soft.detach())
        return hard.expand(2, -1)

    def components(self, state):
        projection = self.projection.weight.reshape(5, self.modules, self.width)
        values = torch.einsum("bmd,rmd->bmr", state, projection)
        return torch.einsum("bmr,qcr->bqmc", values, self.answers.weight.reshape(2, 4, 5))

    def forward(self, state):
        return (self.components(state) * self.mask()[..., None]).sum(2) + self.answers.bias.reshape(2, 4)


class QueryFreeTopo(SequenceFreeTopo):
    def install_readout(self, arm):
        budget = self.M if arm == "e2e_all" else int(arm[-1])
        self.reader = QueryReadout(self.M, self.d, budget, "query" in arm)
        self.action_head = nn.Identity()


def baseline_for(arm):
    if arm == "causal_transformer":
        return attach_heads(Transformer(M=1, mod_dim=MOD_DIM, n_heads=4, n_layers=2,
                                        d_model=40, mlp_hidden=96), 4, 12)
    return attach_heads(Mamba(M=1, mod_dim=MOD_DIM, n_layers=2, d_state=8, dt_rank=4,
                             d_model=48, stable_discretization=True), 4, 12)


@torch.no_grad()
def hetero_support(model, seed):
    """Reuse the historical random-four allocation with matched initial weights."""
    raw = model.W_cell.detach().clone()
    ctl = attach_rewire(model, arm="fixed", seed=seed, degree=4)
    wide = torch.randperm(model.M, generator=torch.Generator().manual_seed(seed + 11471))[:4]
    degrees = torch.full((model.M,), 4, dtype=torch.long)
    degrees[wide] = 8
    choices = torch.rand(ctl.mask.shape, generator=torch.Generator().manual_seed(seed)).argsort(-1)
    keep = (torch.arange(model.d) < degrees[:, None, None]).expand_as(choices)
    mask = torch.zeros_like(choices, dtype=torch.bool).scatter_(-1, choices, keep)
    if int(mask.sum()) != 960 or not bool((mask | ~ctl.mask.cpu()).all()):
        raise RuntimeError("The historical common support was not preserved")
    ctl.mask.copy_(mask)
    raw[..., -model.d:].masked_fill_(~ctl.mask.repeat(1, 2, 1), 0)
    model.parametrizations.W_cell.original.copy_(raw)
    return ctl, wide.tolist()


def build(arm, seed):
    torch.manual_seed(seed)
    ctl, wide = None, None
    if arm in ("causal_transformer", "mamba_ssm"):
        model = baseline_for(arm)
        decoder = nn.Linear(model.d_model, 8)
    else:
        cls = QueryFreeTopo if arm in B_ARMS else SequenceFreeTopo
        model = build_optdigits_freetopo(5, 4, 12, model_class=cls)
        decoder = nn.Linear(model.M * model.d, 8)
        if arm in B_ARMS:
            ctl = attach_rewire(model, arm="fixed", seed=seed, degree=4)
            model.install_readout(arm)
        elif arm == "freetopo_hetero":
            ctl, wide = hetero_support(model, seed)
    return model, decoder, ctl, wide


def curriculum(step, seed, steps=960):
    gaps = (0,) if step <= steps // 8 else (0, 4) if step <= steps * 3 // 8 else TRAIN_GAPS
    return gaps[(step + seed) % len(gaps)]


def prepare(tokens, targets, device):
    prefix = F.one_hot(tokens[:, :, 0, :-1].flatten(0, 1).T, 12).to(device, dtype=torch.float32)
    query = F.one_hot(tokens[:, :, :, -1].flatten(), 12).to(device, dtype=torch.float32)
    first = tokens[:, :, 0, 1].flatten().to(device) - 10
    return prefix, query, first, targets.to(device).flatten(0, 1)


def branch_state(state):
    if isinstance(state, TransformerState):
        return state._replace(k_cache=state.k_cache.repeat_interleave(2, dim=1),
                              v_cache=state.v_cache.repeat_interleave(2, dim=1))
    if isinstance(state, torch.Tensor):
        return state.repeat_interleave(2, dim=0)
    return type(state)(*(None if item is None else item.repeat_interleave(2, dim=0) for item in state))


def response(model, decoder, prefix, query, *, routing=False):
    is_can = isinstance(model, SequenceFreeTopo)
    state = model.initial_state(prefix.shape[1])
    decoded, wakes, probs = [], [], []
    for step, patch in enumerate(prefix):
        out = model.step({"patch": patch}, state)
        state = out.state
        if routing and is_can:
            wakes.append(out.hard_det)
            probs.append(out.wake_probs)
        if step in (2, 4, len(prefix) - 1):
            features = (state.h * model.R[None, :, None]).flatten(1) if is_can else model.features
            decoded.append(decoder(features).reshape(-1, 2, 4))
    if isinstance(model, QueryFreeTopo):
        logits = model.reader(state.h * model.R[None, :, None])
    else:
        model.step({"patch": query}, branch_state(state))
        logits = model.pre_action.reshape(-1, 2, 4)
    route_loss = model.routing_regularizer(torch.stack(wakes), torch.stack(probs)) if wakes else 0
    return logits, torch.stack(decoded, dim=1), route_loss, state


def objective(model, decoder, prefix, query, first, targets):
    with parametrize.cached():
        logits, decoded, route, _ = response(model, decoder, prefix, query, routing=True)
    first_mask = F.one_hot(first, num_classes=2).bool()[:, None]
    valid = torch.cat((first_mask, torch.ones_like(first_mask).expand(-1, 2, -1)), dim=1)
    aux_targets = targets[:, None].expand(-1, 3, -1)
    losses = F.cross_entropy(decoded.flatten(0, 2), aux_targets.flatten(), reduction="none")
    auxiliary = (losses * valid.flatten()).sum() / (5 * len(targets))
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten()) + .5 * auxiliary + .1 * route


def metrics(logits, targets):
    labels = targets.reshape(-1, 3, 2)
    hits = logits.argmax(-1).reshape_as(labels).eq(labels)
    joint = int(hits.flatten(1).all(1).sum())
    return dict(groups=len(labels), joint_correct=joint, joint=joint / len(labels),
                per_cue=hits.float().mean((0, 1)).tolist(),
                per_cue_joint=hits.all(1).float().mean(0).tolist())


def diagnose(contributions, mask, bias, targets):
    """Alter only the final reader. Leave the underlying prefix state fixed."""
    original = (contributions * mask[..., None]).sum(2) + bias
    swapped = (contributions * mask.flip(0)[..., None]).sum(2) + bias
    knocked = original.unsqueeze(2) - contributions * mask[..., None]
    labels = targets.reshape(-1, 3, 2)
    hits = knocked.argmax(-1).reshape(len(labels), 3, 2, -1).eq(labels[..., None])
    base = metrics(original, targets)
    after = hits.all(1).float().mean(0)
    drops = torch.tensor(base["per_cue_joint"], device=after.device)[:, None] - after
    return dict(**base, swapped=metrics(swapped, targets), module_drops=drops.T.tolist())


def case_stream(seed, gaps, count):
    for gap in gaps:
        tokens, targets = cue_groups(gap, count, torch.Generator().manual_seed(seed + gap))
        yield gap, tokens, targets


@torch.inference_mode()
def evaluate(model, decoder, cases, device, audit=False):
    model.eval()
    rows = []
    for gap, tokens, answers in cases:
        logits, targets, aux, parts = [], [], [], []
        with parametrize.cached():
            for x, y in zip(tokens.split(128), answers.split(128), strict=True):
                prefix, query, _, truth = prepare(x, y, device)
                predicted, decoded, _, state = response(model, decoder, prefix, query)
                logits.append(predicted)
                targets.append(truth)
                aux.append(decoded[:, -1].argmax(-1).eq(truth).all(-1))
                if audit:
                    parts.append(model.reader.components(state.h * model.R[None, :, None]))
        truth = torch.cat(targets)
        row = diagnose(torch.cat(parts), model.reader.mask(), model.reader.answers.bias.reshape(2, 4),
                       truth) if audit else metrics(torch.cat(logits), truth)
        rows.append(dict(gap=gap, prefix_both=float(torch.cat(aux).float().mean()), **row))
    return rows


def mean_drops(rows):
    return [[mean(row["module_drops"][m][q] for row in rows) for q in range(2)] for m in range(16)]


def dissociation(dev, test):
    """Select distinct A/B columns using dev only, then report held-out effects."""
    dev_drops, test_drops = mean_drops(dev), mean_drops(test)
    def strength(a, b, drops):
        return min(drops[a][0], drops[b][1], drops[a][0] - abs(drops[a][1]),
                   drops[b][1] - abs(drops[b][0]))
    a, b = max(((a, b) for a in range(16) for b in range(16) if a != b),
               key=lambda pair: strength(*pair, dev_drops))
    return dict(modules=[a, b], dev_strength=strength(a, b, dev_drops),
                test_strength=strength(a, b, test_drops), test_drops=[test_drops[a], test_drops[b]])


def fit(arm, seed, args, device):
    model, decoder, ctl, wide = build(arm, seed)
    model.to(device)
    decoder.to(device)
    parameters = (*model.parameters(), *decoder.parameters())
    count = sum(p.numel() for p in parameters)
    if abs(count / TARGET - 1) > .05:
        raise RuntimeError(f"{arm} parameter count {count} is outside the matching budget")
    lr = .002 if isinstance(model, SequenceFreeTopo) else .001
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=.01, fused=device.type == "cuda")
    rng = torch.Generator().manual_seed(seed + 49719)
    data_hash = hashlib.sha256()
    graphs, history = {}, []
    elapsed = 0.
    checkpoints = {args.steps * n // 8 for n in (1, 2, 3, 4, 6, 8)}
    for step in range(1, args.steps + 1):
        gap = curriculum(step, seed, args.steps)
        tokens, targets = cue_groups(gap, args.groups, rng)
        data_hash.update(tokens.numpy().tobytes())
        data_hash.update(targets.numpy().tobytes())
        batch = prepare(tokens, targets, device)
        model.train()
        if device.type == "cuda" and not args.eager and gap not in graphs:
            graphs[gap] = BackwardReplay(lambda *inputs: objective(model, decoder, *inputs),
                                         batch, parameters, optimizer)
        tick = clock(device)
        optimizer.zero_grad(set_to_none=True)
        if gap in graphs:
            loss = graphs[gap].run(batch)
        else:
            loss = objective(model, decoder, *batch)
            loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.)
        optimizer.step()
        elapsed += clock(device) - tick
        if step in checkpoints:
            loss_value = float(loss.detach())
            if not torch.isfinite(torch.tensor(loss_value)):
                raise FloatingPointError(f"{arm} seed {seed} step {step}: {loss_value}")
            dev = evaluate(model, decoder, case_stream(DEV_SEED, DEV_GAPS, args.dev_groups), device)
            history.append(dict(step=step, loss=loss_value, training_seconds=elapsed, development=dev))
            print(f"P2 {arm} seed={seed} step={step} loss={loss_value:.3f} train={elapsed:.1f}s "
                  f"dev={[round(row['joint'], 3) for row in dev]}", flush=True)
    graphs.clear()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    row = dict(arm=arm, seed=seed, parameters=count, model=model_config(model), lr=lr,
               train_sha256=data_hash.hexdigest(), training_seconds=elapsed, history=history,
               active_edges=int(ctl.mask.sum()) if ctl is not None else
               (model.M * model.d**2 if isinstance(model, SequenceFreeTopo) else None),
               expanded_modules=wide)
    is_sparse_reader = arm in B_ARMS
    test_seed = TEST_B_SEED if is_sparse_reader else TEST_A_SEED
    test_gaps = TEST_GAPS
    n = args.test_b_groups if is_sparse_reader else args.test_a_groups
    row["test"] = evaluate(model, decoder, case_stream(test_seed, test_gaps, n), device,
                           audit=is_sparse_reader)
    if is_sparse_reader:
        mask = model.reader.mask().bool()
        row["support"] = [which.nonzero().flatten().tolist() for which in mask]
        row["union"] = int(mask.any(0).sum())
        audited_dev = evaluate(model, decoder, case_stream(DEV_SEED, (64, 128), args.dev_groups),
                               device, audit=True)
        row["dissociation"] = dissociation(audited_dev, [r for r in row["test"] if r["gap"] in LONG])
        row["dissociation_dev"] = audited_dev
    saved = args.out / f"{arm}_seed{seed}.pt"
    pending = saved.with_suffix(".pt.tmp")
    torch.save(dict(model=model.state_dict(), decoder=decoder.state_dict()), pending)
    pending.replace(saved)
    row["weights_sha256"] = sha(saved)
    return row


def frozen_audit(args, seed, device):
    """Replay the already archived frozen reader on the same examples and lesion measure."""
    from twocue_query_readout import Readout, encode_cases
    from twocue_sparse_readout import components

    model, _, _, _ = build("freetopo_dense", seed)
    attach_rewire(model, arm="fixed", seed=seed, degree=4)
    backbone_path = args.frozen / f"fixed_seed{seed}.pt"
    reader_path = args.frozen / f"seed{seed}.pt"
    model.load_state_dict(torch.load(backbone_path, map_location="cpu", weights_only=True)["model"])
    model.to(device)
    snapshots = torch.load(reader_path, map_location=device, weights_only=True)
    sets = {}
    for name, data_seed, gaps, count in (("dev", DEV_SEED, (64, 128), args.dev_groups),
                                          ("test", TEST_B_SEED, LONG, args.test_b_groups)):
        raw = ((gap, prepare(x, y, device)[:3], y.to(device))
               for gap, x, y in case_stream(data_seed, gaps, count))
        sets[name] = encode_cases(model, raw)
    rows = {}
    for slot in ("all_16", "shared_2", "query_2", "shared_4", "query_4"):
        saved = snapshots[slot]
        head = Readout("query_low_rank", saved["head"]["prototype"]).to(device)
        head.load_state_dict(saved["head"])
        audited = {}
        with torch.inference_mode():
            for partition, cases in sets.items():
                audited[partition] = [dict(gap=gap, **diagnose(components(head, hidden), saved["mask"],
                                           head.linear[1].bias.reshape(2, 4), labels))
                                      for gap, hidden, labels, _ in cases]
        rows[slot] = dict(**audited, dissociation=dissociation(audited["dev"], audited["test"]))
    return dict(seed=seed, arms=rows, backbone_sha256=sha(backbone_path), head_sha256=sha(reader_path))


def joint(rows, gaps, *, swapped=False):
    return mean((row["swapped"] if swapped else row)["joint"] for row in rows if row["gap"] in gaps)


def summary(runs, frozen):
    arms = {}
    for arm in A_ARMS + B_ARMS:
        items = [r for r in runs if r["arm"] == arm]
        if not items:
            continue
        curves = {str(gap): mean(joint(row["test"], (gap,)) for row in items)
                  for gap in TEST_GAPS}
        rows = [dict(seed=row["seed"], outside=joint(row["test"], OUTSIDE),
                     long=joint(row["test"], LONG), at512=joint(row["test"], (512,))) for row in items]
        arms[arm] = dict(curve=curves, per_seed=rows, parameters=items[0]["parameters"],
                         outside=mean(r["outside"] for r in rows), long=mean(r["long"] for r in rows))
        if arm in B_ARMS:
            for out, row in zip(rows, items, strict=True):
                out.update(swapped=joint(row["test"], LONG, swapped=True),
                           dissociation=row["dissociation"]["test_strength"], union=row["union"])
            for metric in ("swapped", "dissociation", "union"):
                arms[arm][metric] = mean(r[metric] for r in rows)
    references = {}
    if frozen:
        for slot in frozen[0]["arms"]:
            rows = [dict(seed=r["seed"], long=joint(r["arms"][slot]["test"], LONG),
                         at512=joint(r["arms"][slot]["test"], (512,)),
                         swapped=joint(r["arms"][slot]["test"], LONG, swapped=True),
                         dissociation=r["arms"][slot]["dissociation"]["test_strength"]) for r in frozen]
            references[slot] = dict(per_seed=rows, **{key: mean(r[key] for r in rows)
                                     for key in ("long", "at512", "swapped", "dissociation")})
    return dict(arms=arms, frozen=references)


def render(out, results):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    arms, frozen = results["arms"], results["frozen"]
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(12.6, 5.3), layout="constrained")
    for arm in A_ARMS:
        if arm in arms:
            values = [arms[arm]["curve"][str(gap)] for gap in TEST_GAPS]
            line, = ax.plot(range(len(TEST_GAPS)), values, marker="o", label=arm)
            ax.scatter([7] * len(arms[arm]["per_seed"]), [r["at512"] for r in arms[arm]["per_seed"]],
                       color=line.get_color(), s=17, alpha=.4)
    ax.axvline(3.5, ls=":", color="0.5", lw=1)
    ax.set(xticks=range(len(TEST_GAPS)), xticklabels=TEST_GAPS, xlabel="Delay", ylabel="All six correct")
    if any(arm in arms for arm in A_ARMS):
        ax.legend(fontsize=8)
    slots = ("all_16", "shared_2", "query_2", "shared_4", "query_4")
    selected = [(arm, slot) for arm, slot in zip(B_ARMS, slots, strict=True) if arm in arms]
    if selected:
        xs = list(range(len(selected)))
        bar.bar([i - .23 for i in xs], [arms[a]["long"] for a, _ in selected], .22, label="End-to-end")
        bar.bar(xs, [arms[a]["swapped"] for a, _ in selected], .22, label="Swapped support")
        if frozen:
            bar.bar([i + .23 for i in xs], [frozen[s]["long"] for _, s in selected], .22, label="Frozen")
        bar.set(xticks=xs, xticklabels=[s.replace("_", " ") for _, s in selected], xlabel="Readout")
        bar.legend(fontsize=8)
    bar.set(ylabel="All six correct, mean of delays 256 and 512")
    for axis in (ax, bar):
        axis.set_ylim(0, 1.03)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    fig.suptitle("Two-cue extrapolation and end-to-end query readout")
    fig.savefig(out / "twocue_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--steps", default=960, type=int)
    parser.add_argument("--groups", default=8, type=int)
    parser.add_argument("--dev-groups", default=64, type=int)
    parser.add_argument("--test-a-groups", default=128, type=int)
    parser.add_argument("--test-b-groups", default=256, type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--arms", nargs="+", choices=A_ARMS + B_ARMS, default=A_ARMS + B_ARMS)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    import evolving_rnn_two_cues

    root = Path(__file__).resolve().parent
    source_files = ("twocue_baselines_e2e.py", "p1p2_serial_cuda.py", "optdigits_structure_study.py",
                    "optdigits_k_schedule_study.py", "public_sequence_bench.py", "freetopo_can.py",
                    "baselines.py", "micro_agtc.py", "internal_rewire.py", "internal_rewire_twocue.py",
                    "internal_degree_twocue.py", "twocue_sparse_readout.py", "twocue_query_readout.py")
    protocol = dict(config={k: v for k, v in vars(args).items() if k not in ("out", "frozen")},
                    source_sha256={**{name: sha(root / name) for name in source_files},
                                   "evolving_rnn_two_cues.py": sha(evolving_rnn_two_cues.__file__)},
                    hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    torch=torch.__version__, cuda=torch.version.cuda, target_parameters=TARGET,
                    dataset_seeds=dict(dev=DEV_SEED, part_a=TEST_A_SEED, part_b=TEST_B_SEED),
                    scope="Offline desktop GPU research", compare_frozen=args.frozen is not None)
    protocol = json.loads(json.dumps(protocol))
    path = args.out / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise RuntimeError("Existing output protocol differs")
    write_json(path, protocol)
    runs, frozen = [], []
    for arm in args.arms:
        for seed in args.seeds:
            path = args.out / f"{arm}_seed{seed}.json"
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
            else:
                row = fit(arm, seed, args, device)
                write_json(path, row)
            runs.append(row)
            print(f"P2 finished {arm} seed={seed} joint512={row['test'][-1]['joint']:.4f}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    for seed in args.seeds:
        if len({row["train_sha256"] for row in runs if row["seed"] == seed}) != 1:
            raise RuntimeError(f"Unpaired training examples for seed {seed}")
        if args.frozen:
            path = args.out / f"frozen_seed{seed}.json"
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
            else:
                row = frozen_audit(args, seed, device)
                write_json(path, row)
            frozen.append(row)
            print(f"P2 evaluated frozen seed={seed}", flush=True)
    results = summary(runs, frozen)
    write_json(args.out / "summary.json", dict(protocol=protocol, **results, runs=runs, frozen_runs=frozen))
    render(args.out, results)


if __name__ == "__main__":
    main()
