"""Single-process RTX 5070 Ti runner for the v5 pilot and paired formal study."""

import argparse
from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
from torch.nn import functional as F

from selfgen_memory_v5_data import ALL, CONDITIONS, MID, NEW, OLD, SensorWorld
from selfgen_memory_v5_data import case, hash_episode, train_batch
from selfgen_memory_v5_models import Columns, GatedMamba, MACS, build, protected_hashes, route_penalty
from selfgen_memory_v5_novelty import calibrate

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "selfgen_memory_v5_artifacts"
CONDITIONS_EVAL = (CONDITIONS[0], CONDITIONS[2])
RHO = (0., .35, .60)
CUDA = "cuda"
A_ARMS = {"v5_mi_homeo_k2": "columns", "v5_mamba_blind_gate": "gated_mamba",
          "v5_transformer": "transformer"}
BASE_ARMS = {"v5_mamba_full_finetune": "mamba", "v5_transformer_full_finetune": "transformer"}
B_ARMS = ("v5_protect_grow_residual", "v5_protect_grow_cov", *BASE_ARMS)
C_ARMS = ("v5_dynamic_pool_expand", "v5_fixed_pool_protect", *BASE_ARMS)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def smi(*query):
    return subprocess.check_output(["nvidia-smi", *query], text=True, errors="replace").strip()


def guard_gpu():
    found = [line.strip() for line in smi().splitlines()
             if (match := re.search(r"\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C|C\+G)\s+(.+)", line))
             and int(match[1]) != os.getpid() and (match[2] == "C" or "python" in match[3].lower())]
    if found:
        raise RuntimeError(f"Other CUDA contexts detected: {found}")


def telemetry():
    keys = ("name", "driver_version", "memory.total", "memory.used", "temperature.gpu",
            "clocks.sm", "clocks.mem", "power.draw")
    values = smi("--query-gpu=" + ",".join(keys), "--format=csv,noheader,nounits").split(",")
    return {k: v.strip() for k, v in zip(keys, values, strict=True)}


@contextmanager
def serial_cuda():
    import msvcrt
    with (ROOT / "selfgen_memory_v5_cuda.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            guard_gpu()
            torch.set_num_threads(1)
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            if torch.cuda.device_count() != 1 or "RTX 5070 Ti" not in torch.cuda.get_device_name(0):
                raise RuntimeError("Expected one visible RTX 5070 Ti")
            yield
        finally:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def train(model, world, seed, domain, streams, steps, batch, lr, arm):
    guard_gpu()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    before = telemetry()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0., fused=True)
    digest, curves, topology = hashlib.sha256(), [], []
    frozen = protected_hashes(model) if isinstance(model, Columns) else []
    bank = model.banks[-1] if isinstance(model, Columns) and not model.overflow else None
    growth = ({steps * i // 16: i for i in range(1, 9)}
              if bank is not None and int(bank.mask[0].sum()) < bank.final_edges else {})
    region, packet_total = set(), 0
    window = []
    print(f"start s{seed} {domain} {arm} {steps} steps", flush=True)
    for step in range(1, steps + 1):
        data = train_batch(world, seed, domain, step, streams, batch)
        data.update_hash(digest)
        region.update(np.unique(data.packets).tolist())
        packet_total += data.packets.size
        x, q, y = data.tensors(CUDA)
        opt.zero_grad(set_to_none=True)
        if bank is not None:
            bank.homeo = .90 * min(1., max(0., 2. - 4. * step / steps))
            logits, route, gate, scores, err, group, _ = model(x, q, details=True,
                                                              probe=step in growth)
            mass = gate * (group == len(model.banks) - 1)
            aux = route_penalty(scores, route, mass) + .08 * err.square().mean()
        else:
            logits, aux = model(x, q), 0.
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        (ce + aux).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        if step in growth:
            added = bank.grow(growth[step], opt)
            topology.append(dict(step=step, added=added, edges=int(bank.mask[0].sum())))
        match = logits.detach().argmax(-1) == y
        window.append(torch.stack((ce.detach(), match.float().mean(), match.all(-1).float().mean())))
        if step % 128 == 0 or step == steps:
            a, b, c = torch.stack(window).mean(0).cpu().tolist()
            if not np.isfinite(a):
                raise RuntimeError(f"Nonfinite training loss {arm} {seed} {step}")
            curves.append(dict(step=step, loss=a, accuracy=b, triple=c))
            window.clear()
            print(f"  {step}/{steps}: CE={a:.3f} train={b:.3f}", flush=True)
            guard_gpu()
    if region != set(streams):
        raise AssertionError(f"Unexpected training stream support: {region} != {streams}")
    if isinstance(model, Columns) and frozen != protected_hashes(model):
        raise AssertionError("Frozen bank changed during optimization")
    result = dict(domain=domain, train_sha256=digest.hexdigest(), stream_support=sorted(region),
                  packets=packet_total, steps=steps, batch=batch, lr=lr, trends=curves,
                  topology=topology, frozen_before=frozen, frozen_after=frozen,
                  seconds=time.perf_counter() - begin,
                  params=sum(p.numel() for p in model.parameters()), gpu_before=before,
                  gpu_after=telemetry(), peak_bytes=torch.cuda.max_memory_allocated())
    if isinstance(model, Columns):
        result.update(pool=model.pool, active_positive_writes=[b.writes.cpu().tolist() for b in model.banks])
    return result


def correct_stats(correct):
    return [int(correct.sum()), int(correct.size)]


@torch.inference_mode()
def evaluate(model, data):
    model.eval()
    predictions, gate, groups, routes, cost_min, cost_max = [], [], [], [], MACS, MACS
    for start in range(0, len(data.sensor), 32):
        x, q, y = data.tensors(CUDA, start, start + 32)
        pieces = []
        for slot in range(0, q.shape[1], 3):
            asks = q[:, slot:slot + 3]
            width = asks.shape[1]
            if width < 3:
                asks = torch.cat((asks, asks[:, -1:].expand(-1, 3 - width)), 1)
            if isinstance(model, Columns) and slot == 0:
                logits, route, gain, _, _, group, _ = model(x, asks, details=True)
                raw = model.active_cost(route)
                cost_min, cost_max = min(cost_min, int(raw.min())), max(cost_max, int(raw.max()))
                if not (raw == MACS).all() or not (route[..., 0] != route[..., 1]).all():
                    raise AssertionError("Active top-2 route budget is not matched")
                gate.append(gain.cpu().numpy())
                groups.append(group.cpu().numpy())
                routes.append(route.cpu().numpy())
            elif isinstance(model, GatedMamba) and slot == 0:
                logits, gain = model(x, asks, details=True)
                gate.append(gain.cpu().numpy())
            else:
                logits = model(x, asks)
            pieces.append(logits[:, :width].argmax(-1) == y[:, slot:slot + width])
        predictions.append(torch.cat(pieces, 1).cpu().numpy())
    correct = np.concatenate(predictions)
    if not isinstance(model, Columns):
        cost_min = cost_max = model.cost()
    if (cost_min, cost_max) != (MACS, MACS):
        raise AssertionError("Prefix cost mismatch")
    result = dict(sha256=hash_episode(data), accuracy=float(correct.mean()),
                  all_correct=float(correct.all(1).mean()), total=correct_stats(correct),
                  per_query=[correct_stats(row) for row in correct.T],
                  per_stream={str(i): correct_stats(correct[data.query == i]) for i in np.unique(data.query)},
                  aged_512=correct_stats(correct[data.ages >= 512]), macs=[cost_min, cost_max],
                  trajectories=len(data.sensor), queries_per_trajectory=int(data.query.shape[1]),
                  correct_packed=np.packbits(correct).tobytes().hex(), degradation=data.diagnostics)
    if gate:
        alive, gain = data.event >= 0, np.concatenate(gate)
        result["gate"] = {str(t): dict(tp=int((alive & (gain > t)).sum()), fp=int((~alive & (gain > t)).sum()),
                                       positives=int(alive.sum()), negatives=int((~alive).sum()))
                          for t in (0., .1)}
    if groups:
        group, route = np.concatenate(groups), np.concatenate(routes)
        matrix = np.zeros((10, model.pool), dtype=np.int64)
        routed = np.zeros((10, len(model.banks)), dtype=np.int64)
        routed_effective = np.zeros_like(routed)
        for stream in np.unique(data.event[data.event >= 0]):
            mask = data.event == stream
            effective = mask & (gain > .1)
            matrix[stream] = np.bincount(route[effective].flatten(), minlength=model.pool)
            routed[stream] = np.bincount(group[mask], minlength=len(model.banks))
            routed_effective[stream] = np.bincount(group[effective], minlength=len(model.banks))
        prob = matrix / max(matrix.sum(), 1)
        expected = prob.sum(0)[None, :] * prob.sum(1)[:, None]
        nz = prob > 0
        result.update(write_mi_bits=float((prob[nz] * np.log2(prob[nz] / expected[nz])).sum()),
                      write_routes=matrix.tolist(), dispatch=routed.tolist(),
                      dispatch_effective=routed_effective.tolist(), pool=model.pool)
    return result


def make_eval(world, seed, domain, streams, size, lengths=(512,), fleets=("heldout",), every=False):
    return [(dict(length=t, condition=c, fleet=f), case(world, seed, domain, t, c, size, streams,
                                                       fleet=f if f != "clean" else "heldout",
                                                       impair=f != "clean", all_queries=every))
            for f in fleets for t in lengths for c in CONDITIONS_EVAL]


def score(model, evaluations, tag):
    rows = [dict(**meta, **evaluate(model, episode)) for meta, episode in evaluations]
    print(f"eval {tag} accuracy={np.mean([r['accuracy'] for r in rows]):.3f}", flush=True)
    return rows


def fit(model, world, seed, domain, index, streams, size):
    fit_data = case(world, seed, domain + "_fit", 128, CONDITIONS[0], size, streams, fleet="train")
    calibration = case(world, seed, domain + "_cal", 128, CONDITIONS[2], size, streams, fleet="seen")
    return calibrate(model, index, fit_data, calibration, CUDA)


def freeze_append(model, streams, expand):
    ownership = [b.writes.cpu().tolist() for b in model.banks]
    if any(count <= 0 for bank in ownership for count in bank):
        raise AssertionError("Unoccupied column encountered in this saturated-pool protocol")
    model.append_stage(streams, expand=expand)
    return dict(occupied_by_bank=[sum(x > 0 for x in row) for row in ownership],
                frozen=model.frozen, pool=model.pool, readout_only=bool(model.overflow))


def checkpoint(directory, label, model):
    path = directory / f"selfgen_memory_v5_{label}.pt"
    torch.save(model.state_dict(), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def group_accuracies(rows):
    def subset(cols):
        hits = [r["per_stream"][str(i)] for r in rows for i in cols if str(i) in r["per_stream"]]
        return sum(x for x, _ in hits) / sum(n for _, n in hits) if hits else None
    return dict(old=subset(OLD), mid=subset(MID), new=subset(NEW), total=subset(ALL))


def run_a(directory, seed, pilot, pre, size, batch):
    world = SensorWorld(seed, 0.)
    streams = OLD + MID
    evalset = make_eval(world, seed, "A_eval", streams, size, (512, 1024),
                        ("heldout",) if pilot else ("heldout", "seen", "stress", "clean"))
    records = []
    for arm, architecture in list(A_ARMS.items())[:1 if pilot else 3]:
        model = build(architecture, seed).to(CUDA)
        history = train(model, world, seed, "A", streams, pre, batch, .003, arm)
        rows = score(model, evalset, arm)
        state = checkpoint(directory, f"A_{arm}", model)
        records.append(dict(arm=arm, train=[history], evaluations=rows, weights=state))
    return records


def run_b(directory, seed, pilot, pre, adapt, size, batch, cal_size):
    share = SensorWorld(seed, 0.)
    bases, histories = {}, {}
    methods = B_ARMS[:2] if pilot else B_ARMS
    for arm in methods:
        architecture = BASE_ARMS.get(arm, "columns")
        if architecture not in bases:
            model = build(architecture, seed, mode="residual7", size=12).to(CUDA)
            histories[architecture] = train(model, share, seed, "B0", OLD, pre, batch, .003, arm)
            bases[architecture] = model.eval()
    base_cases = make_eval(share, seed, "B0_eval", OLD, size, every=True)
    base_results = {a: score(m, base_cases, f"B0 {a}") for a, m in bases.items()}
    results = []
    for rho in RHO:
        world = SensorWorld(seed, rho)
        evalset = make_eval(world, seed, "B_eval", OLD + MID, size, every=True)
        for arm in methods:
            architecture = BASE_ARMS.get(arm, "columns")
            model = copy.deepcopy(bases[architecture])
            calibration, allocation = None, None
            if architecture == "columns":
                if arm.endswith("_cov"):
                    model.mode = model.dispatch.mode = "cov"
                # These fit/calibration observations belong to Stage 0 and are
                # consumed before Stage 1 opens; their raw frames are discarded.
                calibration = fit(model, share, seed, "B0", 0, OLD, cal_size)
                allocation = freeze_append(model, MID, False)
            record = train(model, world, seed, "B1", MID, adapt, batch, .004, arm)
            rows = score(model, evalset, f"B rho={rho} {arm}")
            state = checkpoint(directory, f"B_rho{rho}_{arm}", model)
            results.append(dict(arm=arm, rho=rho, train=[histories[architecture], record],
                                calibration=calibration, allocation=allocation, evaluations=rows,
                                old_reference=base_results[architecture], weights=state))
    return results


def known_dispatch_hash(model, slots):
    digest = hashlib.sha256()
    for value in (model.dispatch.centers, model.dispatch.owners,
                  model.dispatch.thresholds, model.dispatch.residual_cut):
        digest.update(value[:slots].cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run_c(directory, seed, pilot, pre, adapt, size, batch, cal_size):
    world = SensorWorld(seed, .35)
    eval0 = make_eval(world, seed, "C0_eval", OLD, size, every=True)
    eval1 = make_eval(world, seed, "C1_eval", OLD + MID, size, every=True)
    eval2 = make_eval(world, seed, "C2_eval", ALL, size, every=True)
    results = []
    for arm in C_ARMS[:2] if pilot else C_ARMS:
        arch = BASE_ARMS.get(arm, "columns")
        if arm == C_ARMS[1]:
            model, h0, c0, a1, r0, h1, c1, r1, lock = copy.deepcopy(shared)
        else:
            model = build(arch, seed, mode="residual", size=12).to(CUDA)
            h0 = train(model, world, seed, "C0", OLD, pre, batch, .003, arm)
            r0 = score(model, eval0, f"C0 {arm}")
            c0, a1, c1, lock = None, None, None, None
            if arch == "columns":
                c0 = fit(model, world, seed, "C0", 0, OLD, cal_size)
                lock = known_dispatch_hash(model, 8)
                a1 = freeze_append(model, MID, False)
            h1 = train(model, world, seed, "C1", MID, adapt, batch, .004, arm)
            r1 = score(model, eval1, f"C1 {arm}")
            if arch == "columns":
                c1 = fit(model, world, seed, "C1", 1, MID, cal_size)
                if lock != known_dispatch_hash(model, 8):
                    raise AssertionError("Stage 0 detector coefficients changed")
                shared = copy.deepcopy((model, h0, c0, a1, r0, h1, c1, r1, lock))
        a2 = None
        lock1 = None
        if arch == "columns":
            a2 = freeze_append(model, NEW, arm == C_ARMS[0])
            lock1 = known_dispatch_hash(model, 12)
        h2 = train(model, world, seed, "C2", NEW, adapt, batch, .004, arm)
        if arch == "columns" and (lock != known_dispatch_hash(model, 8)
                                  or lock1 != known_dispatch_hash(model, 12)):
            raise AssertionError("A previously sealed novelty detector changed")
        rows = score(model, eval2, f"C2 {arm}")
        state = checkpoint(directory, f"C_{arm}", model)
        results.append(dict(arm=arm, train=[h0, h1, h2], calibration=[c0, c1],
                            allocation=[a1, a2], evaluations=rows, before=[r0, r1],
                            stage_detector_hashes=[lock, lock1], weights=state))
    return results


def paired(records):
    first = records[0]
    for record in records[1:]:
        assert [row["train_sha256"] for row in record["train"]] == [
            row["train_sha256"] for row in first["train"]]
        assert [row["sha256"] for row in record["evaluations"]] == [
            row["sha256"] for row in first["evaluations"]]


def run(mode, only=None):
    out = ARTIFACTS / ("pilot_verified" if mode == "pilot" else mode)
    pilot = mode == "pilot"
    config = (320, 160, 72, 24, 192) if pilot else (1280, 480, 256, 24, 384)
    pre, adapt, size, batch, cal_size = config
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(ROOT.glob("selfgen_memory_v5_*.py"))
              if p.stem not in ("selfgen_memory_v5_report", "selfgen_memory_v5_audit")}
    environment = dict(protocol=config, gpu=telemetry(), torch=torch.__version__,
                       cuda=torch.version.cuda, platform=platform.platform(),
                       numpy=np.__version__, python=platform.python_version(),
                       device=torch.cuda.get_device_name(0), source_sha256=source, macs=MACS)
    meta = out / "selfgen_memory_v5_environment.json"
    if meta.exists() and load(meta)["source_sha256"] != source:
        raise RuntimeError(f"Source changed for an existing {mode} run")
    save(meta, environment)
    for seed in ((0,) if pilot else (0, 1, 2)):
        directory = out / f"seed{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        for phase, runner in (("A", run_a), ("B", run_b), ("C", run_c)):
            if only is not None and only != phase:
                continue
            path = directory / f"selfgen_memory_v5_{phase}.json"
            if path.exists():
                print(f"verified existing s{seed} {phase} on final audit", flush=True)
                continue
            args = (directory, seed, pilot, pre, size, batch) if phase == "A" else (
                directory, seed, pilot, pre, adapt, size, batch, cal_size)
            results = runner(*args)
            if phase == "B":
                for rho in RHO:
                    paired([r for r in results if r["rho"] == rho])
            else:
                paired(results)
            save(path, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "formal"))
    parser.add_argument("--only", choices=("A", "B", "C"))
    options = parser.parse_args()
    with serial_cuda():
        run(options.mode, options.only)
