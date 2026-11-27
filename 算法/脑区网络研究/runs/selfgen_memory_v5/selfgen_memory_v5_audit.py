"""Independent sparse step accounting and persisted-result checks."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch

from selfgen_memory_v5_data import ALL, FEATURES, MID, NEW, OLD, SensorWorld, case, hash_episode, train_batch
from selfgen_memory_v5_models import Columns, D, DISPATCH_MACS, K, MACS


@torch.inference_mode()
def trace_sparse(model, frames, asks, nominal_open=True):
    """One-trajectory reference, executing only selected banks/columns and mask edges."""
    model.eval()
    old = torch.zeros(FEATURES, device=frames.device)
    local = frames.new_zeros((model.pool, D))
    state = torch.zeros_like(local)
    offsets = [0]
    for bank in model.banks:
        offsets.append(offsets[-1] + bank.size)
    costs, destinations = [], []
    for x in frames:
        sq = x.square()
        energy = sq.sum()
        group, _ = model.dispatch(x[None, None], energy[None, None], len(model.banks))
        g = int(group)
        bank = model.banks[g]
        scores, gate, _ = bank.evaluate_route(x[None, None], old[None, None],
                                             energy[None, None], sq.amax()[None, None])
        old = x
        route = scores[0, 0].topk(K).indices.tolist()
        destinations.append([offsets[g] + i for i in route])
        cost = FEATURES + FEATURES * 2 + bank.write.numel() + bank.router.numel()
        cost += DISPATCH_MACS[model.mode]
        if not nominal_open and not bool(gate > 0.):
            costs.append(cost)
            continue
        for column in route:
            j = offsets[g] + column
            value, logit = (x @ bank.project[column] + bank.offset[column]).chunk(2)
            alpha = .995 * (2.5 * logit + 1.4).sigmoid() * gate[0, 0]
            output, source = bank.mask[column].nonzero(as_tuple=True)
            prod = bank.internal[column, output, source] * local[j, source]
            residual = x.new_zeros(D).scatter_add_(0, output, prod)
            local[j].lerp_(value.tanh(), alpha)
            state[j].lerp_((value + .45 * residual).tanh(), alpha)
            cost += bank.project[column].numel() + source.numel() + 3 * D
        costs.append(cost)
    logits = state.new_zeros((len(asks), 16))
    for g, bank in enumerate(model.banks):
        pred = torch.einsum("md,qmdc->qc", state[offsets[g]:offsets[g + 1]], bank.decoder[asks])
        logits = logits + pred / math.sqrt(bank.size) * bank.query_live[asks, None]
    if model.overflow:
        index = (asks - 8).clamp(0, 1)
        extra = torch.einsum("md,qmdc->qc", state, model.overflow[0][index])
        logits = torch.where((asks >= 8)[..., None], extra / math.sqrt(model.pool), logits)
    return logits, costs, destinations


def check_rows(record):
    for row in record["evaluations"]:
        total = row["total"]
        assert row["macs"] == [MACS, MACS]
        assert sum(n for _, n in row["per_stream"].values()) == total[1]
        assert sum(k for k, _ in row["per_stream"].values()) == total[0]
        assert sum(n for _, n in row["per_query"]) == total[1]
        assert sum(k for k, _ in row["per_query"]) == total[0]
        assert math.isclose(row["accuracy"], total[0] / total[1])
        packed = bytes.fromhex(row["correct_packed"])
        assert len(packed) == (total[1] + 7) // 8
        assert sum(b.bit_count() for b in packed) == total[0]
        correct = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=total[1]).reshape(
            row["trajectories"], row["queries_per_trajectory"])
        assert math.isclose(correct.all(1).mean(), row["all_correct"])
        assert correct.sum(0).tolist() == [k for k, _ in row["per_query"]]
        if "gate" in row:
            for gate in row["gate"].values():
                assert 0 <= gate["tp"] <= gate["positives"]
                assert 0 <= gate["fp"] <= gate["negatives"]
                assert gate["positives"] + gate["negatives"] == row["trajectories"] * row["length"]
        if "dispatch" in row:
            assert len(row["dispatch"]) == 10
            assert sum(map(sum, row["dispatch"])) == row["gate"]["0.0"]["positives"]
            assert sum(map(sum, row["dispatch_effective"])) == row["gate"]["0.1"]["tp"]
            assert sum(map(sum, row["write_routes"])) == K * row["gate"]["0.1"]["tp"]



def verify_frozen_weights(path, record):
    frozen = record["train"][-1]["frozen_after"]
    if not frozen:
        return
    tensors = torch.load(path, map_location="cpu", weights_only=True)
    for i, expected in enumerate(frozen):
        prefix = f"banks.{i}."
        digest = hashlib.sha256()
        for name, value in tensors.items():
            if name.startswith(prefix):
                digest.update(name.removeprefix(prefix).encode())
                digest.update(value.contiguous().numpy().tobytes())
        assert digest.hexdigest() == expected
    if "stage_detector_hashes" in record:
        for slots, expected in zip((8, 12), record["stage_detector_hashes"], strict=True):
            digest = hashlib.sha256()
            for key in ("centers", "owners", "thresholds", "residual_cut"):
                digest.update(tensors["dispatch." + key][:slots].contiguous().numpy().tobytes())
            assert digest.hexdigest() == expected


def replay_evaluation(rows, seed, phase, rho):
    streams = {"A": OLD + MID, "B": OLD + MID, "C": ALL}[phase]
    domain = {"A": "A_eval", "B": "B_eval", "C": "C2_eval"}[phase]
    world = SensorWorld(seed, rho)
    for row in rows:
        fleet = row["fleet"]
        data = case(world, seed, domain, row["length"], row["condition"],
                    row["trajectories"], streams, fleet=fleet if fleet != "clean" else "heldout",
                    all_queries=phase != "A", impair=fleet != "clean")
        derived = hash_episode(data)
        assert derived == row["sha256"], (seed, phase, rho, fleet, row["length"],
                                          row["condition"], derived, row["sha256"])
    return len(rows)


def audit_run(root, selected=(0, 1, 2)):
    formal = root / "selfgen_memory_v5_artifacts" / "formal"
    environment = json.loads((formal / "selfgen_memory_v5_environment.json").read_text(encoding="utf-8"))
    for name, sha in environment["source_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, name
    seeds = {}
    seen_counts = dict(records=0, evaluation_rows=0, checksums=0, frozen_stages=0, regenerated_eval_batches=0, sparse_checkpoint_frames=0)
    phase_support = {"A": [list(range(8))], "B": [list(range(6)), [6, 7]],
                     "C": [list(range(6)), [6, 7], [8, 9]]}
    for seed in selected:
        directory = formal / f"seed{seed}"
        phases = {}
        for phase, count in (("A", 3), ("B", 12), ("C", 4)):
            records = json.loads((directory / f"selfgen_memory_v5_{phase}.json").read_text(encoding="utf-8"))
            assert len(records) == count
            first = {}
            for record in records:
                rho = record.get("rho", 0. if phase == "A" else .35)
                if rho not in first:
                    seen_counts["regenerated_eval_batches"] += replay_evaluation(
                        record["evaluations"], seed, phase, rho)
                ref = first.setdefault(rho, record)
                assert record["arm"] == ref["arm"] or record["weights"] != ref["weights"]
                assert [stage["train_sha256"] for stage in record["train"]] == [
                    stage["train_sha256"] for stage in ref["train"]]
                assert [row["sha256"] for row in record["evaluations"]] == [
                    row["sha256"] for row in ref["evaluations"]]
                assert [x["stream_support"] for x in record["train"]] == phase_support[phase]
                for stage in record["train"]:
                    assert stage["frozen_before"] == stage["frozen_after"]
                    seen_counts["frozen_stages"] += bool(stage["frozen_before"])
                checkpoint = record["weights"]
                assert hashlib.sha256((directory / checkpoint["file"]).read_bytes()).hexdigest() == checkpoint["sha256"]
                verify_frozen_weights(directory / checkpoint["file"], record)
                seen_counts["records"] += 1
                seen_counts["evaluation_rows"] += len(record["evaluations"])
                seen_counts["checksums"] += len(record["train"]) + len(record["evaluations"]) + 1
                check_rows(record)
            if phase == "C":
                indexed = {r["arm"]: r for r in records}
                grow = indexed["v5_dynamic_pool_expand"]
                fixed = indexed["v5_fixed_pool_protect"]
                assert grow["train"][:2] == fixed["train"][:2]
                assert [a["pool"] for a in grow["allocation"]] == [16, 20]
                assert [a["pool"] for a in fixed["allocation"]] == [16, 16]
                assert grow["train"][2]["frozen_before"] == fixed["train"][2]["frozen_before"]
                seen_counts["sparse_checkpoint_frames"] += check_fitted_sparse(directory, seed, grow)
            phases[phase] = records
        seeds[str(seed)] = phases
    return dict(environment=environment, seeds=seeds, audit=seen_counts)




def replay_training(root, selected):
    base = root / "selfgen_memory_v5_artifacts" / "formal"
    result = {}
    for seed in selected:
        seen = set()
        batches = 0
        directory = base / f"seed{seed}"
        for phase in "ABC":
            records = json.loads((directory / f"selfgen_memory_v5_{phase}.json").read_text(encoding="utf-8"))
            for record in records:
                for stage in record["train"]:
                    domain = stage["domain"]
                    rho = (record["rho"] if domain == "B1" else .35 if phase == "C" else 0.)
                    key = domain, rho
                    if key in seen:
                        continue
                    seen.add(key)
                    world = SensorWorld(seed, rho)
                    digest = hashlib.sha256()
                    for step in range(1, stage["steps"] + 1):
                        train_batch(world, seed, domain, step, tuple(stage["stream_support"]),
                                    stage["batch"]).update_hash(digest)
                    assert digest.hexdigest() == stage["train_sha256"], (seed, domain, rho)
                    batches += stage["steps"]
        result[str(seed)] = dict(paired_stage_inputs=len(seen), regenerated_batches=batches)
    return result


def check_fitted_sparse(directory, seed, record):
    model = Columns(seed, "residual", size=12)
    model.append_stage(MID)
    model.append_stage(NEW, expand=True)
    model.load_state_dict(torch.load(directory / record["weights"]["file"], map_location="cpu",
                                     weights_only=True))
    sample = case(SensorWorld(seed, .35), seed, "C2_eval", 512, "distributed_1of8", 1, ALL)
    x, _, _ = sample.tensors("cpu")
    asks = torch.tensor([0, 6, 8])
    model.eval()
    with torch.inference_mode():
        dense, route, *_ = model(x, asks[None], details=True)
    sparse, cost, picks = trace_sparse(model, x[0], asks)
    torch.testing.assert_close(dense[0], sparse, rtol=1e-4, atol=1e-5)
    assert picks == route[0].tolist()
    assert cost == [MACS] * len(picks)
    return len(picks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--replay-train", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    seeds = (0, 1, 2) if options.seed is None else (options.seed,)
    if options.replay_train:
        result = replay_training(root, seeds)
    else:
        result = audit_run(root, seeds)["audit"]
    print(json.dumps(result, indent=2))
