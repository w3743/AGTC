"""Inference-only sensitivity check with a hard logical MAC ceiling per frame."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from selfgen_memory_v2_audit import EVAL_SIZE, evaluate, saved_model
from selfgen_memory_v2_core import (
    CONDITIONS, FINAL_DEGREE, K, VALID, WIDTH, Microcolumns, domain_seed, episode, freeze_exact, scan,
)
from selfgen_memory_v2_study import DEVICE, SEEDS, exclusive_cuda, guard_gpu, telemetry, write_json

HARD_MACS = 8434
CHECK_ARMS = ("devgrow_ondemand", "static_ondemand", "devgrow_clock", "devgrow_scaled")


def retain(weight, mask, count):
    flat_weight, flat_mask = weight.flatten(1), mask.flatten(1)
    rank = flat_weight.abs().masked_fill(~flat_mask, -torch.inf).argsort(-1, descending=True)
    within_count = torch.arange(rank.shape[1], device=rank.device)[None] < count[:, None]
    selected = torch.zeros_like(flat_mask).scatter_(1, rank, within_count)
    return weight * selected.reshape_as(mask)


class BudgetedMicrocolumns(Microcolumns):
    def __init__(self, original, seed):
        super().__init__(original.arm, seed)
        self.load_state_dict(original.state_dict())

    def route_base(self):
        return self.cost() - K * WIDTH * 2 * FINAL_DEGREE

    def cost_for(self, indices):
        return super().cost_for(indices).clamp(max=HARD_MACS)

    def affordable_edges(self, route):
        unique, inverse = torch.unique(route.flatten(0, 1), return_inverse=True, dim=0)
        i_mask, c_mask = self.mask_internal[unique], self.mask_cross[unique]
        i_available = i_mask.flatten(1).sum(-1)
        c_available = c_mask.flatten(1).sum(-1)
        edge_cap = HARD_MACS - self.route_base()
        # Keep a roughly half-cross allocation when both pools are sufficiently full.
        c_needed = (edge_cap - i_available + WIDTH - 1) // WIDTH
        n_c = torch.minimum(c_needed.clamp(edge_cap // (2 * WIDTH), edge_cap // WIDTH), c_available)
        n_i = torch.minimum(edge_cap - WIDTH * n_c, i_available)
        total = i_available + WIDTH * c_available
        expected = torch.minimum(total, torch.full_like(total, edge_cap))
        if not torch.equal(n_i + WIDTH * n_c, expected):
            raise RuntimeError("Unexpected gap in the per-frame active budget")
        inside = retain(self.internal[unique], i_mask, n_i)
        cross = retain(self.cross[unique], c_mask, n_c)
        return inside[inverse].unflatten(0, route.shape[:2]), cross[inverse].unflatten(0, route.shape[:2])

    def memory(self, sensor, probe=False):
        if probe:
            raise ValueError("Hard cap is for frozen-checkpoint inference")
        route, route_weight, errors = self.routing(sensor)
        route, order = route.sort(-1)
        route_weight = route_weight.gather(-1, order)
        indexed = route.unsqueeze(-1).expand(-1, -1, -1, WIDTH)
        projection = torch.einsum("btf,btkfd->btkd", sensor, self.project[route])
        value, gate = (projection + self.offset[route]).chunk(2, -1)
        alpha = (.0008 + .67 * sensor[..., VALID, None, None]) * (2.5 * gate - 1.1).sigmoid()
        active = ~self.dropped[route]
        alpha = alpha * active.unsqueeze(-1)
        shape = (*sensor.shape[:2], self.modules_count, WIDTH)
        updates = torch.zeros(shape[:-1], dtype=torch.bool, device=sensor.device).scatter(2, route, active)
        write = sensor.new_zeros(shape).scatter(2, indexed, alpha)
        local_drive = sensor.new_zeros(shape).scatter(2, indexed, alpha * value.tanh())
        local = freeze_exact(scan(1 - write, local_drive), updates)
        prior = F.pad(local[:, :-1], (0, 0, 0, 0, 1, 0))
        normalized = prior * (prior.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * self.norm
        normalized = normalized.masked_fill(self.dropped.view(1, 1, -1, 1), 0)
        own = normalized.gather(2, indexed)
        inside, cross = self.affordable_edges(route)
        residual = (inside @ own.unsqueeze(-1)).squeeze(-1) + cross @ normalized
        candidate = (value + .45 * residual).tanh() * route_weight.unsqueeze(-1)
        drive = sensor.new_zeros(shape).scatter(2, indexed, alpha * candidate)
        return freeze_exact(scan(1 - write, drive), updates), route, errors


def main():
    root = Path("formal")
    output = root / "audit"
    records = {}
    with exclusive_cuda():
        for seed in SEEDS:
            old = episode(64, 2, domain_seed("budget_sanity", seed), "distributed_1of8")
            original = saved_model(root, "static_ondemand", seed)
            proxy = BudgetedMicrocolumns(original, seed).to(DEVICE).eval()
            x, q, _ = old.tensors(DEVICE)
            with torch.inference_mode():
                torch.testing.assert_close(original(x, q), proxy(x, q), rtol=0, atol=0)
            del original, proxy, x, q
            for arm in CHECK_ARMS:
                guard_gpu()
                key = f"{arm}_seed{seed}"
                print(f"hard budget {key}", flush=True)
                model = BudgetedMicrocolumns(saved_model(root, arm, seed), seed).to(DEVICE).eval()
                rows, arrays = {}, {}
                for length in (512, 1024):
                    for condition in CONDITIONS:
                        item = episode(length, EVAL_SIZE, domain_seed("stress", seed, length), condition)
                        case = f"{length}_{condition}"
                        arrays[case], rows[case] = evaluate(model, item, diagnostics=True)
                        if rows[case]["logical_macs"]["max"] > HARD_MACS:
                            raise RuntimeError("An inference frame exceeded the logical MAC cap")
                if arm == "static_ondemand":
                    with np.load(output / f"{key}_paired.npz") as original_bits:
                        for case, bits in arrays.items():
                            if not np.array_equal(original_bits[case], bits):
                                raise RuntimeError("The cap changed a uniform static result")
                np.savez_compressed(output / f"{key}_budget_paired.npz", **arrays)
                records[key] = rows
                del model
        write_json(output / "budget_results.json", dict(
            hard_macs=HARD_MACS, records=records, gpu=telemetry(),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ))


if __name__ == "__main__":
    main()
