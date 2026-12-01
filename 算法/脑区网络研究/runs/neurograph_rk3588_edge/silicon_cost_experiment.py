"""Serial RTX 5070 Ti experiment and explicit NGV3FP32 modulation reference."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "算法" / "脑区网络研究" / "runs").is_dir())
RUNS = ROOT / "算法" / "脑区网络研究" / "runs"
CACHE = ROOT / ".cache" / "neurograph_rk3588_edge"
sys.dont_write_bytecode = True
sys.path.insert(0, str(RUNS))

import numpy as np
import torch
from torch.nn import functional as F

from neurograph_v3.neurograph_model import DeltaColumn, NeuroGraphBackbone, components, normalized

TASKS = {
    "Parity": (48, 96, 6, 3, .003, 32),
    "A4": (48, 96, 6, 3, .003, 32),
    "MQAR-256": (72, 80, 6, 4, .001, 16),
    "SpeechCommands-v2": (96, 96, 6, 4, .001, 24),
    "ETTm1-H96": (56, 72, 6, 3, .0005, 24),
}
ARMS = ("UniformSelfOrg", "SiliconCostSelfOrg")
MODES = ("v3", "modulatory_cross_stream")
LAMBDA_DEPTH, LAMBDA_SCC, LAMBDA_EDGE = .75, 3., .25


class ModeGraph(NeuroGraphBackbone):
    """v3 arithmetic with manifest-directed, one-tick cross-stream modulation."""

    def __init__(self, *args, modulatory=False, no_delta_self_loop=False, **kwargs):
        self.modulatory = modulatory
        self.no_delta_self_loop = no_delta_self_loop
        super().__init__(*args, **kwargs)

    def valid_edge(self, src, dst):
        return super().valid_edge(src, dst) and not (
            self.no_delta_self_loop and src == dst and isinstance(self.columns[dst], DeltaColumn))

    def apical(self, s, d):
        n = self.n_max
        return s < n and d < n and (s >= d or (self.modulatory and s % 2 != d % 2))

    def export_static_dict(self):
        record = super().export_static_dict()
        record["modulatory_cross_stream"] = self.modulatory
        if self.no_delta_self_loop:
            record["no_delta_self_loop"] = True
        record["arrays"]["edge_apical_mask"]["values"] = np.array(
            [[on and self.apical(s, d) for s, on in enumerate(row)]
             for d, row in enumerate(self.edges)], dtype="u1").flatten()
        return record

    def export_topology(self):
        record = super().export_topology()
        for edge in record["edges"]:
            edge["delay"] = int(self.apical(edge["src"], edge["dst"]))
        return record

    def plan(self, device):
        if not self.modulatory:
            return super().plan(device)
        if device not in self._plan:
            admission, nodes, incoming, groups = self._structure()
            n = self.n_max
            basal = tuple(tuple(s for s in row if not self.apical(s, d))
                          for d, row in enumerate(incoming))
            apical = tuple(tuple(s for s in row if self.apical(s, d))
                           for d, row in enumerate(incoming))
            with torch.inference_mode(False), torch.no_grad():
                values = torch.tensor(admission, device=device)
                logs = values.clamp_min(1e-30).log()
                generation = torch.tensor(self.generation, dtype=torch.int64, device=device)
                basal_mask = torch.tensor([[not self.apical(s, d) for s in range(n + 1)]
                                           for d in range(n + 1)], device=device)
                basal_enabled = (values > 0) & basal_mask
                basal_ids = basal_mask.flatten().nonzero().flatten()
                apical_rows = [d for d in range(n) if any(
                    self.apical(s, d) and admission[d][s] for s in range(n))]
                apical_plan = None
                if apical_rows:
                    rows = torch.tensor(apical_rows, device=device)
                    enabled = ((values > 0) & ~basal_mask).index_select(0, rows)
                    pairs = enabled.nonzero()
                    apical_plan = (rows, enabled, rows[pairs[:, 0]] * (n + 1) + pairs[:, 1],
                                   pairs[:, 0] * (n + 1) + pairs[:, 1])
                routing = basal_enabled, basal_ids, apical_plan
            self._plan[device] = values, logs, generation, nodes, incoming, groups, basal, apical, routing
        return self._plan[device]

    def _execute(self, x, state, reset):
        # The inherited streaming path dispatches on the basal/apical lists.
        if not self.modulatory or x.size(1) == 1:
            return super()._execute(x, state, reset)
        n = self.n_max
        plan = self.plan(x.device)
        admission, _, generation, nodes, edges, groups, basal, apical, _ = plan
        carry, previous = self._old(x, state, plan)
        watching = self.training and self.watch and torch.is_grad_enabled()
        if watching:
            inputs, raw = ([[] for _ in range(n)] for _ in range(2))
        else:
            inputs = raw = None
        source = normalized(x)
        weights = self._routes(source, plan)
        if self._sparse is not None and x.device.type == "cpu":
            support = weights.detach().ne(0).any(dim=(0, 1)).tolist()
            edges, basal, apical = (tuple(tuple(s for s in row if support[d][s])
                                         for d, row in enumerate(rows)) for rows in (edges, basal, apical))
        scaled = [{s: (weights[:, :, d, s] * admission[d, s])[..., None] * self.gain[d, s]
                   for s in row} for d, row in enumerate(edges)]
        outputs = {n: source}
        scale = {d: self.apical_scale[d].tanh() for d in nodes if apical[d]}
        spans = self._gru_spans(x, reset, groups)
        delayed = {}
        for group, cyclic in groups:
            members = set(group)
            external = {}
            for d in group:
                terms = {}
                for s in edges[d]:
                    if s in members:
                        continue
                    value = outputs[s]
                    if self.apical(s, d):
                        if s not in delayed:
                            delayed[s] = self._delay(value, previous[:, s], reset)
                        value = delayed[s]
                    terms[s] = value * scaled[d][s]
                external[d] = terms
            if cyclic:
                self._cyclic(group, members, basal, apical, external, scaled, previous,
                             outputs, carry, reset, inputs, scale, raw)
            else:
                d = group[0]
                u = self._mix(d, [external[d][s] for s in basal[d]],
                              [external[d][s] for s in apical[d]], source, scale, raw)
                outputs[d] = self._column(d, u, carry, reset, inputs, spans)
        result = self._sum((outputs[s] * scaled[n][s] for s in edges[n]), source)
        last = torch.stack([outputs[d][:, -1] if d in outputs else previous[:, d] for d in range(n)], 1)
        if watching:
            if not result.requires_grad:
                result.requires_grad_()
            result.retain_grad()
            self.observations.append((inputs, outputs, weights, result, previous, reset, raw))
        if self.macro_residual:
            result = x + result
        return result, tuple(part for slot in carry for part in slot) + (last, generation.expand(len(x), -1))


def structure(graph, edges, nodes):
    """Count the instantaneous DAG and cyclic SCCs of the complete causal graph."""
    nodes = sorted(nodes)
    n = graph.n_max
    depth = {}
    for d in nodes:
        depth[d] = 1 + max((depth[s] for s in nodes if (s, d) in edges
                            and not graph.apical(s, d)), default=0)
    incoming = tuple(tuple(s for s in nodes if (s, d) in edges) for d in range(n))
    cyclic = tuple(frozenset(g) for g in components(nodes, incoming)
                   if len(g) > 1 or (g[0], g[0]) in edges)
    maximum = max(depth.values(), default=0)
    layer_widths = [sum(v == i for v in depth.values()) for i in range(1, maximum + 1)]
    return maximum, layer_widths, cyclic


def macro_metrics(graph):
    graph.freeze_sparse_inference()
    _, nodes, rows, _ = graph._structure()
    edges = {(s, d) for d, row in enumerate(rows) for s in row}
    depth, layers, cyclic = structure(graph, edges, nodes)
    col_macs = sum(graph.columns[d].macs() for d in nodes)
    admitted = graph.effective()
    # Keep all positive-admission simplex competitors, including zero-gain edges.
    score_edges = 0
    for d in (*nodes, graph.n_max):
        for delayed in (False, True):
            if any(graph.apical(s, d) == delayed for s in rows[d]):
                count = sum(a > 0 and graph.apical(s, d) == delayed for s, a in enumerate(admitted[d]))
                score_edges += count if count > 1 else 0
    return dict(active_macs=col_macs + 4 * graph.width + 4 * score_edges + 2 * graph.width * len(edges),
                column_macs=col_macs, active_columns=len(nodes), capacity=graph.n_max,
                critical_path=depth, layer_widths=layers, cyclic_scc_columns=sum(map(len, cyclic)),
                edges=sorted(edges), topology=graph.export_topology())


@torch.no_grad()
def measure(graph, observations):
    """Signed three-factor utility through the actual basal/apical adjoints."""
    n = graph.n_max
    salience = torch.zeros_like(graph.gain[..., 0])
    utility = torch.zeros_like(salience)
    pressure = torch.zeros_like(salience[0])
    samples = 0
    for inputs, outputs, weights, result, previous, reset, raw in observations:
        samples += weights.shape[0] * weights.shape[1]
        g = torch.stack([torch.cat([torch.zeros_like(x) if x.grad is None else x.grad for x in row], 1)
                         if row else torch.zeros_like(result) for row in inputs]
                        + [result.grad if result.grad is not None else torch.zeros_like(result)], dim=2)
        pressure += g.float().norm(dim=-1).sum((0, 1))
        apical = torch.stack([graph._apical_pullback(
            torch.cat(row, 1) if row and row[0] is not None else None,
            g[:, :, d], graph.apical_scale[d].tanh()) for d, row in enumerate(raw)], dim=2)
        admitted = graph.plan(weights.device)[0]
        for s, value in outputs.items():
            signal = g * value.detach().unsqueeze(2)
            if s < n:
                old = graph._delay(value.detach(), previous[:, s], reset)
                for d in range(n):
                    if graph.apical(s, d):
                        signal[:, :, d] = apical[:, :, d] * old
            salience[:, s] += signal.float().norm(dim=-1).sum((0, 1))
            signal *= graph.gain[:, s] * (weights[..., s].detach() * admitted[:, s])[..., None]
            utility[:, s] += signal.float().norm(dim=-1).sum((0, 1))
    normalized_utility = utility / pressure[-1].clamp_min(1e-20)
    return (salience.div(samples).tolist(), pressure[:n].div(samples).tolist(),
            normalized_utility.tolist(), normalized_utility[:, :n].sum(0).tolist())


def controller_class(archive):
    class UniformSelfOrg(archive.SelfOrganizationController):
        def observe_backward(self):
            observations = self.graph.observations
            if observations:
                self.pending = measure(self.graph, observations), sum(x[3].size(1) for x in observations)
                observations.clear()

        def priority(self, s, d, score):
            return score

        def _sprout_candidates(self, salience):
            # Both arms use a single ranked queue. No forced feedback quota.
            n = self.graph.n_max
            live = [d for d, curve in self.columns.items() if curve.phase != "fade"]
            candidates = [(s, d) for d in live for s in (*live, n) if
                          (s, d) not in self.edges and self.graph.valid_edge(s, d)]
            for _ in range(self.config.sprout_count):
                ranked = sorted(candidates, key=lambda e: (-self.priority(*e, salience[e[1]][e[0]]), e))
                winner = next((e for e in ranked if salience[e[1]][e[0]] > 0 and self.permits(*e)), None)
                if winner is None:
                    break
                candidates.remove(winner)
                s, d = winner
                raw = salience[d][s]
                effective = self.priority(s, d, raw)
                self.sprout(s, d, effective)
                self.events[-1].update(raw_salience=raw, delay=int(self.graph.apical(s, d)))

    class SiliconCostSelfOrg(UniformSelfOrg):
        def priority(self, s, d, score):
            graph = self.graph
            # Reserve costs for ramping edges as soon as they are proposed.
            edges = set(self.edges)
            old_depth, _, old_scc = structure(graph, edges, self.columns)
            new_depth, _, new_scc = structure(graph, edges | {(s, d)}, self.columns)
            new_cycle = any(group not in old_scc for group in new_scc)
            # Ratio to a same-tick edge's 3× FP32 vector traffic (src, gain, accumulator).
            # A delayed edge also reserves a write of one previous vector per source.
            edge_ratio = 1 + int(graph.apical(s, d)) / 3
            return score / (1 + LAMBDA_DEPTH * (new_depth - old_depth) +
                            LAMBDA_SCC * new_cycle + LAMBDA_EDGE * edge_ratio)

        def _mature_and_prune(self, edges, columns, ticks, decisions):
            graph = self.graph
            costs = [c.macs() for c in graph.columns]
            edge_bytes = 12 * graph.width
            column_costs = [cost + edge_bytes * sum(s == d or dst == d for s, dst in self.edges)
                            for d, cost in enumerate(costs)]
            baseline = min(costs)
            super()._mature_and_prune(
                [[u / (1 + int(graph.apical(s, d)) / 3) for s, u in enumerate(row)]
                 for d, row in enumerate(edges)],
                [u * baseline / cost for u, cost in zip(columns, column_costs, strict=True)],
                ticks, decisions)

    return UniformSelfOrg, SiliconCostSelfOrg


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def state_sha(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        if isinstance(tensor, torch.Tensor):
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        else:
            digest.update(json.dumps(tensor, sort_keys=True).encode())
    return digest.hexdigest()


class Benchmark:
    def __init__(self, task, seed, steps, eval_count, train, tracking):
        self.task, self.seed, self.steps, self.eval_count = task, seed, steps, eval_count
        self.train, self.tracking = train, tracking
        self.batch = TASKS[task][-1]
        self.table = tracking.multiplication(task, "cuda") if task in ("Parity", "A4") else None
        self.data = train.open_data(task, "cuda") if self.table is None else None

    def training(self):
        rng = self.train.generator(8_000_000 + self.seed)
        if self.table is not None:
            for _ in range(self.steps):
                x = torch.randint(len(self.table), (self.batch, 32), generator=rng, device="cuda")
                yield x, self.tracking.products(x, self.table), None
            return
        for epoch in range(self.steps):
            for item in self.data.batches("train", self.batch, rng, steps=self.steps):
                yield item
            rng.manual_seed(8_000_000 + self.seed + 101 * (epoch + 1))

    def predict(self, model, x, select):
        if self.table is not None:
            return model(x)
        return self.train.predict(model, self.task, x, select)

    def evaluate(self, model, split, length=None, regime="clean"):
        model.eval()
        n = self.eval_count
        rng = self.train.generator(32_231 if split == "valid" else 43_981)
        perturb = self.train.generator(43_982)
        use_mse = self.task == "ETTm1-H96"
        if self.table is not None:
            x = torch.randint(len(self.table), (n, length), device="cuda", generator=rng)
            y = self.tracking.products(x, self.table)
            batches = ((a, b, None) for a, b in zip(x.split(self.batch), y.split(self.batch), strict=True))
        else:
            name = "test-noise" if regime == "noise_5db" else split
            if self.task == "SpeechCommands-v2":
                # Fixed, split-wide subset selected before evaluating either arm.
                ids = np.random.default_rng(32_231 if split == "valid" else 43_981).permutation(
                    len(self.data.y[split]))[:n]
                ids = torch.as_tensor(ids, device="cuda")
                batches = ((self.data.x[name][index].float(), self.data.y[split][index], None)
                           for index in ids.split(self.batch))
            elif use_mse:
                from sequence_data import LOOKBACK
                lo, hi = self.data.bounds[split]
                choices = hi - lo - len(self.data.offset) + 1
                ids = np.random.default_rng(32_231 if split == "valid" else 43_981).permutation(choices)[:n]
                ids = torch.as_tensor(ids + lo, device="cuda")
                def forecast_batches():
                    for start in ids.split(self.batch):
                        data = self.data.values[start[:, None] + self.data.offset]
                        yield data[:, :LOOKBACK], data[:, LOOKBACK:], None
                batches = forecast_batches()
            else:
                batches = self.data.batches(name, self.batch, rng, length=length)
        count = examples = 0
        total = torch.zeros((), dtype=torch.float64, device="cuda")
        with torch.inference_mode():
            for x, y, select in batches:
                if examples >= n:
                    break
                limit = min(len(x), n - examples)
                if limit != len(x):
                    x, y = x[:limit], y[:limit]
                    if select is not None:
                        select = tuple(i[:limit] for i in select)
                examples += len(x)
                if self.task == "SpeechCommands-v2":
                    x = self.data.corrupt(x, regime, perturb)
                if regime == "sensor_stress":
                    keep = torch.rand((len(x), 1, x.shape[-1]), device=x.device, generator=perturb) >= .1
                    noise = torch.randn(x.shape, device=x.device, generator=perturb) * .25
                    x = (x + noise).masked_fill(~keep, 0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = self.predict(model, x, select).float()
                if self.table is not None:
                    p, y = p[:, -1], y[:, -1]
                total += (p - y).square().sum() if use_mse else (p.argmax(-1) == y).sum()
                count += y.numel()
        return {"mse" if use_mse else "accuracy": float(total / count),
                "targets": count, "examples": examples}

    def test(self, model):
        cases = {"Parity": (("L256", 256),), "A4": (("L128", 128),),
                 "MQAR-256": (("L256", 256), ("L512", 512)),
                 "SpeechCommands-v2": (("clean", None), ("noise_5db", None), ("time_dropout", None)),
                 "ETTm1-H96": (("clean", None), ("sensor_stress", None))}
        return {label: self.evaluate(model, "test", length, regime=label)
                for label, length in cases[self.task]}


def run_trial(task, mode, arm, seed, args, archive, public, tracking, train, directory):
    train.set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    width, inner, capacity, initial, lr, _ = TASKS[task]
    cfg = public.TASKS[task]
    graph = ModeGraph(width, cfg.heads, inner, capacity, initial, modulatory=mode != "v3")
    model = public.make_model(cfg, "AxiomNet", width)
    model.backbone = archive.SuiteBackbone(graph)
    initial_hash = state_sha(model)
    model.cuda()
    initial_graph = graph.export_topology()
    bench = Benchmark(task, seed, args.steps, args.eval_count, train, tracking)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01, fused=True, capturable=True)
    period = max(4, args.steps // 30)
    seq_ticks = {"Parity": 32, "A4": 32, "MQAR-256": 256, "SpeechCommands-v2": 101, "ETTm1-H96": 96}[task]
    config = replace(archive.PlasticityConfig(), period=period, warmup=period * 2, sprout_count=1,
                     probation_ticks=period * seq_ticks, spacing_ticks=period * seq_ticks,
                     consolidated_ticks=8 * period * seq_ticks, maximum_stability=64 * period * seq_ticks,
                     birth_cooldown=period * 3, grace_intervals=4)
    controller = controller_class(archive)[ARMS.index(arm)](graph, config, seed, args.steps)
    controller.attach(opt, hooks=False)
    opt.register_step_pre_hook(lambda *_: controller.observe_backward() if graph.watch else None)

    def update(x, y, *indices):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = train.objective(task, bench.predict(model, x, indices or None), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss.detach()

    stepper = archive.CudaTrainingStep(graph, update, controller)
    best, selected, history = None, 0, []
    metric = "mse" if task == "ETTm1-H96" else "accuracy"
    training_digest = hashlib.sha256()
    for step, (x, y, indices) in enumerate(bench.training(), 1):
        model.train()
        if task == "SpeechCommands-v2":
            x = bench.data.normalize(x)
        if step == 1 or step % max(1, args.steps // 4) == 0:
            for tensor in (x, y, *(indices or ())):
                training_digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        loss = stepper(x, y, *(indices or ()), eligible=len(x) == bench.batch)
        if step % max(1, args.steps // 3) == 0 or step == args.steps:
            val_length = 32 if bench.table is not None else None
            val = bench.evaluate(model, "valid", val_length)
            entry = dict(step=step, loss=float(loss), **val)
            if not all(math.isfinite(v) for v in entry.values()):
                raise FloatingPointError(entry)
            history.append(entry)
            score = val[metric] * (-1 if metric == "mse" else 1)
            if best is None or score > best:
                best, selected = score, step
                train.cache_checkpoint(directory / "selected.pt", model.state_dict())
            print(f"{task} {mode} {arm} seed={seed} step={step}/{args.steps} {entry}", flush=True)
        if step == args.steps:
            break
    stepper.capture = stepper.inputs = stepper.loss = None
    terminal = macro_metrics(graph)
    graph.export_static_binary(directory / "terminal.bin")
    terminal_scores = bench.test(model)
    if selected == args.steps:
        selected_metrics, selected_scores = terminal, terminal_scores
        (directory / "selected.bin").write_bytes((directory / "terminal.bin").read_bytes())
    else:
        model.load_state_dict(torch.load(directory / "selected.pt", map_location="cpu", weights_only=True))
        model.eval()
        selected_metrics = macro_metrics(graph)
        graph.export_static_binary(directory / "selected.bin")
        selected_scores = bench.test(model)
    return dict(task=task, mode=mode, arm=arm, seed=seed, width=width, inner=inner, heads=cfg.heads,
                steps=args.steps, batch=bench.batch, lr=lr, initial_sha256=initial_hash,
                training_sample_sha256=training_digest.hexdigest(), initial_topology=initial_graph,
                terminal=terminal, selected=selected_metrics, selected_step=selected,
                terminal_scores=terminal_scores, selected_scores=selected_scores,
                validation=history, events=controller.events, cuda_steps=stepper.counts,
                wall_s=time.monotonic() - started,
                peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)


def remote_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--eval-count", type=int, default=384)
    args = parser.parse_args()
    if args.steps < 36 or args.eval_count < 1:
        parser.error("Use at least 36 updates and one evaluation example")
    if os.name != "nt" or socket.gethostname().casefold() != "c3743":
        raise SystemExit("GPU training is restricted to the authorized remote Windows host")
    if not torch.cuda.is_available() or "RTX 5070 Ti" not in torch.cuda.get_device_name(0):
        raise SystemExit("Expected remote RTX 5070 Ti")
    torch.set_float32_matmul_precision("high")
    sys.path.insert(0, str(RUNS / "neurograph_v3"))
    from neurograph_v2 import protocol_ng as archive
    import task_models as public
    import tracking
    import train
    torch.cuda.set_device(0)
    source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    run = CACHE / f"trials-{args.steps}-{args.eval_count}-{source_sha256[:12]}"
    run.mkdir(parents=True, exist_ok=True)
    hardware = dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(0),
                    torch=torch.__version__, torch_cuda=torch.version.cuda,
                    nvidia_smi=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version,memory.total,"
                                                        "temperature.gpu,clocks.sm,power.draw",
                                                        "--format=csv,noheader"], text=True).strip())
    failures = []
    for task in args.tasks:
        for mode in args.modes:
            for seed in args.seeds:
                for arm in ARMS:
                    folder = run / task / mode / str(seed) / arm
                    folder.mkdir(parents=True, exist_ok=True)
                    result = folder / "result.json"
                    if result.exists():
                        prior = json.loads(result.read_text(encoding="utf-8"))
                        if prior["source_sha256"] != source_sha256:
                            raise RuntimeError(f"Source changed since existing trial {folder}")
                        continue
                    print(f"starting {task} {mode} {arm} seed={seed}", flush=True)
                    try:
                        trial = run_trial(task, mode, arm, seed, args, archive, public, tracking, train, folder)
                        write(result, dict(**trial, hardware=hardware, source_sha256=source_sha256))
                    except Exception as exc:
                        import traceback
                        traceback.print_exc()
                        failures.append(dict(task=task, mode=mode, arm=arm, seed=seed, error=str(exc)))
                        write(folder / "error.json", failures[-1])
                    finally:
                        import gc
                        gc.collect()
                        torch.cuda.empty_cache()
    return bool(failures)


if __name__ == "__main__":
    sys.exit(remote_main())

