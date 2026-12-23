"""Replay both archived OmniTopo LunarLander tours with a frozen MotorCore."""
import argparse
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from motor_core import CACHE, PROBE, ROOT, RUNS, SEEDS, control, count, load_core, read, sha, trial
from protocol_v3 import require_n1x

control.select_archived_sources()
sys.path.append(str(RUNS / "omnitopo_v1"))
import omni_tour
from omni_eval import evaluate
from omni_route import OmniCurve, Routing, SLOTS
from omni_run import EPISODES, TRAIN, Trainer
from public_benchmark_tour import TOUR_UPDATES
from v2_evaluate import guard
from v2_forward import PARAMETERS, PREDICTION_MACS


SUITES = ("standard", "composition")
MODES = {"nnls": ("nnls", False), "argmax": ("argmax", False),
         "nnls_guarded": ("nnls", True), "argmax_guarded": ("argmax", True)}
BASELINES = ("AxiomV3-Unified", "CausalTransformer", "GRU", "MambaSSM", "NeuroGraphV4-SelfOrg")
GUARD_FILES = [RUNS.parent / ".cache" / name / "guard-lunar.json"
               for name in ("thousand_brains_clean_v1", "thousand_brains_v2")]


class Specialist(nn.Module):
    """Zero-output hidden and head residual branches on shared frozen features."""
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.hidden_in = nn.Linear(width, 92)
        self.hidden_out = nn.Linear(92, width, bias=False)
        self.head_in = nn.Linear(width, 32)
        self.head_out = nn.Linear(32, 5, bias=False)
        nn.init.zeros_(self.hidden_out.weight)
        nn.init.zeros_(self.head_out.weight)

    def forward(self, features):
        x = self.norm(features)
        return self.hidden_out(F.silu(self.hidden_in(x))), self.head_out(F.silu(self.head_in(x)))


class ResidualTourPolicy(nn.Module):
    def __init__(self, motor):
        super().__init__()
        self.base = motor.requires_grad_(False)
        self.adapters = nn.ModuleDict()

    def initial(self, batch, device):
        return self.base.initial(batch, device)

    def allocate(self, slot):
        if not 1 <= slot <= SLOTS or str(slot) in self.adapters:
            raise ValueError(f"Invalid specialist allocation {slot}")
        self.adapters[str(slot)] = Specialist(self.base.core.width)

    def forward(self, obs, reset, state):
        features, updated = self.base.features(obs[..., :8], reset, state)
        logits, value = self.base.actor(features), self.base.value(features)
        if obs.size(-1) == 8:
            return logits, value.squeeze(-1), updated
        for key, bank in self.adapters.items():
            alpha = obs[..., 7 + int(key):8 + int(key)]
            shift, correction = bank(features)
            dlogits = F.linear(shift, self.base.actor.weight) + correction[..., :4]
            dvalue = F.linear(shift, self.base.value.weight) + correction[..., 4:]
            logits = logits + alpha * dlogits
            value = value + alpha * dvalue
        return logits, value.squeeze(-1), updated


def snapshot(model, *, base_only=False):
    tensors = {name: value.detach().clone() for name, value in model.named_parameters()
               if not value.requires_grad and (not base_only or name.startswith("base."))}
    return tensors, model.base.core.get_extra_state()


def check_snapshot(model, saved):
    tensors, topology = saved
    current = dict(model.named_parameters())
    for name, prior in tensors.items():
        if not omni_tour.bits_equal(current[name], prior):
            raise AssertionError(f"Frozen parameter changed: {name}")
    if model.base.core.get_extra_state() != topology:
        raise AssertionError("Frozen topology changed")


@torch.no_grad()
def birth(model, slot, rollout):
    obs = torch.from_numpy(np.column_stack((rollout.obs, np.full((len(rollout.obs), SLOTS), .73, np.float32))))[:, None]
    reset = torch.from_numpy(rollout.cut[:, None])
    before = model(obs, reset, rollout.state)
    model.allocate(slot)
    after = model(obs, reset, rollout.state)
    left, right = (*before[:2], *before[2]), (*after[:2], *after[2])
    exact = all(omni_tour.bits_equal(a, b) for a, b in zip(left, right, strict=True))
    jump = max(float((a - b).abs().max()) for a, b in zip(before[:2], after[:2], strict=True))
    if not exact or jump != 0.:
        raise AssertionError(f"Nonzero specialist birth jump for slot {slot}: {jump}")
    return dict(birth_max_abs=jump, birth_bitwise=exact, tested_flights=len(obs),
                coefficient=.73, new_parameters=count(model.adapters[str(slot)]))


class VerifiedTrainer(Trainer):
    def __init__(self, model):
        super().__init__(model, "cuda", True)
        self.frozen = snapshot(self.model)
        updater = self.updater
        self.optimizer_steps_checked = 0

        def audited(*args):
            loss = updater(*args)
            check_snapshot(self.model, self.frozen)
            self.optimizer_steps_checked += 1
            return loss

        self.updater = audited


def calibration_info():
    paths = [dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path)) for path in GUARD_FILES]
    archived = read(RUNS / "omnitopo_v1" / "benchmark_summary.json")
    expected = archived["protocol"]["lunar_guard_calibration_sha256"]
    if paths[-1]["sha256"] != expected:
        raise ValueError("Lunar kinematic guard calibration differs from the archived tour")
    return paths


def run_tour(arm, seed, suite):
    folder = CACHE / "tour" / suite / f"s{seed}"
    result = folder / "tour.json"
    checkpoint = folder / "tour.pt"
    source = trial(arm, seed) / "checkpoint.pt"
    profile = {"source_sha256": sha(source), "implementation_sha256": sha(Path(__file__)),
               "guard_calibration": calibration_info()}
    with control.trial_lock(folder):
        if result.is_file() and checkpoint.is_file():
            prior = read(result)
            if all(prior.get(key) == value for key, value in profile.items()) and prior["checkpoint_sha256"] == sha(checkpoint):
                return
            raise ValueError(f"Existing tour cache has different provenance: {folder}")
        _tour(arm, seed, suite, folder, result, checkpoint, profile)


def _tour(arm, seed, suite, folder, result, checkpoint, profile):
    control.configure(seed, "cuda", 1)
    model = ResidualTourPolicy(load_core(arm, seed)).eval()
    base_snapshot = snapshot(model, base_only=True)
    curve = OmniCurve(seed + 10, TOUR_UPDATES * TRAIN["horizon"])
    rngs = omni_tour.streams(seed, 1201, 1301)
    phases = range(4 if suite == "standard" else 3)
    events, growth, before, after = [], [], [], []
    trainer = None
    outer_checks = inner_checks = 0
    started = time.monotonic()

    for regime in phases:
        before.append(evaluate("lunar", model, seed, suite=suite, regime=regime, curve=curve))
        rollout = omni_tour.TourRollout(model, seed + 10, regime, suite)
        route = Routing(curve, TRAIN["envs"], train=True)
        rollout.envs = [omni_tour.CommandTap(env, route.commanded, i) for i, env in enumerate(rollout.envs)]
        try:
            for i in range(TOUR_UPDATES):
                update = regime * TOUR_UPDATES + i + 1
                previous, cursor = curve.open, len(curve.events)
                frozen_parameters = snapshot(model)
                frozen_predictors = {slot: [w.copy() for w in predictor.weights()]
                                     for slot, predictor in enumerate(curve.predictors)
                                     if predictor is not None and slot != previous}
                if trainer is None:
                    batch, _, returns = rollout.collect(rngs[1], TRAIN["horizon"], route)
                    for _ in range(TRAIN["epochs"]):
                        torch.randperm(len(batch[0]), generator=rngs[0])
                else:
                    returns = trainer.step(rollout, rngs, i / TOUR_UPDATES, route)
                check_snapshot(model, frozen_parameters)
                check_snapshot(model, base_snapshot)
                for slot, prior in frozen_predictors.items():
                    predictor = curve.predictors[slot]
                    if predictor is not None and any(not np.array_equal(a.view(np.uint8), b.view(np.uint8))
                                                     for a, b in zip(predictor.weights(), prior, strict=True)):
                        raise AssertionError(f"Frozen forward predictor changed: {slot}")
                outer_checks += 1
                curve.finish_batch(route.samples)
                route.samples = 0
                for event in curve.events[cursor:]:
                    _, kind, slot, *_ = event
                    row = dict(phase=regime, update=update, event=event)
                    if kind in ("natural_death", "pressure_eviction"):
                        del model.adapters[str(slot)]
                        route.clear_slot(slot)
                    elif kind == "recruit":
                        row.update(birth(model, slot, rollout))
                        route.clear_slot(slot)
                    events.append(row)
                if previous != curve.open:
                    if trainer is not None:
                        inner_checks += trainer.optimizer_steps_checked
                    model.requires_grad_(False)
                    if curve.open is None or curve.open == 0:
                        trainer = None
                    else:
                        model.adapters[str(curve.open)].requires_grad_(True)
                        trainer = VerifiedTrainer(model)
                growth.append(dict(update=update, phase=regime, open_bank=curve.open,
                                   policy_parameters=count(model), mean=float(np.mean(returns)) if returns else None,
                                   orthogonal_rms=curve.orthogonal_rms))
                if (i + 1) % 16 == 0:
                    print(suite, f"s{seed}", f"R{regime}", f"{i + 1}/{TOUR_UPDATES}",
                          f"banks={list(model.adapters)}", f"open={curve.open}", flush=True)
                    control.cache_write(folder / "progress.json", dict(growth=growth, events=events))
        finally:
            rollout.close()
        after.append(evaluate("lunar", model, seed, suite=suite, regime=regime, curve=curve))
    if trainer is not None:
        inner_checks += trainer.optimizer_steps_checked
    if curve.open is not None:
        slot = curve.open
        curve.consolidate()
        if curve.predictors[slot] is None:
            del model.adapters[str(slot)]
        events.append(dict(phase=phases[-1], update=len(growth), event=curve.events[-1]))
    model.requires_grad_(False)
    check_snapshot(model, base_snapshot)
    returned = {
        label: [evaluate("lunar", model, seed, suite=suite, regime=regime, curve=curve,
                         mode=mode, guarded=guarded) for regime in range(4)]
        for label, (mode, guarded) in MODES.items()
    }
    base_r0 = evaluate("lunar", model, seed, suite=suite, regime=0)
    if base_r0["returns"] != before[0]["returns"] or base_r0["returns"] != after[0]["returns"]:
        raise AssertionError("Frozen base-only nominal episode returns changed")
    omni_tour.atomic_save(dict(model=model.state_dict(), curve=curve.snapshot()), checkpoint)
    n_forward = sum(p is not None for p in curve.predictors)
    control.cache_write(result, dict(
        **profile, checkpoint_sha256=sha(checkpoint), suite=suite, training_seed=seed, arm=arm,
        training_phases=list(phases), updates_per_phase=TOUR_UPDATES, episodes=EPISODES,
        before=before, after=after, returned=returned, events=events, growth=growth,
        base_only_r0=base_r0, exact_base_r0_return_replay=True,
        ppo_update_freeze_checks=outer_checks, optimizer_step_freeze_checks=inner_checks,
        all_freeze_checks_passed=True, curve=curve.snapshot(), base_parameters=count(model.base),
        final_policy_parameters=count(model), forward_parameters=PARAMETERS * n_forward,
        forward_macs=PREDICTION_MACS * n_forward, elapsed_seconds=time.monotonic() - started))
    print(suite, f"s{seed}", "done", {mode: [round(row["mean"], 2) for row in rows]
                                       for mode, rows in returned.items()}, flush=True)


class GuardAudit:
    """Compare the guarded and injected observations on the same visited frames."""
    def __init__(self, core, arenas):
        self.guard, self.arenas = core, arenas
        self.error = np.zeros(2)
        self.samples = self.flips = self.fault_values = 0
        self.flags = np.zeros(4, dtype=np.int64)

    def step(self, obs, reset):
        repaired, reason = self.guard.step(obs, reset)
        active = np.asarray([not env.finished for env in self.arenas])
        true = np.stack([env.observed for env in self.arenas])[active]
        pair = np.stack((obs[active], repaired[active]))
        self.error += ((pair.astype(np.float64) - true) ** 2).sum(axis=(1, 2))
        self.flips += int((repaired[active].view(np.uint32) != true.view(np.uint32)).sum())
        self.fault_values += int((obs[active].view(np.uint32) != true.view(np.uint32)).sum())
        self.samples += true.size
        self.flags += [int(((reason[active] & flag) != 0).sum()) for flag in (1, 2, 4, 8)]
        return repaired, reason

    def summary(self):
        return dict(channel_values=self.samples, injected_changed_values=self.fault_values,
                    guarded_changed_values=self.flips, flags=dict(zip(("nonfinite", "spike", "dropout", "hold"),
                                                                     self.flags.tolist())),
                    raw_rmse=math.sqrt(self.error[0] / self.samples),
                    guarded_rmse=math.sqrt(self.error[1] / self.samples))


def guarded(model, args, regime):
    import v2_evaluate

    arenas, record = [], []
    arena_class = control.Arena

    class AuditedArena(arena_class):
        def __init__(self, *params, **kw):
            super().__init__(*params, **kw)
            self.finished = False
            arenas.append(self)

        def observe(self, obs):
            result = super().observe(obs)
            self.observed = result[2]
            return result

        def step(self, action):
            result = super().step(action)
            self.finished = result[2] or result[3]
            return result

    def build(task):
        audit = GuardAudit(guard(task), arenas)
        record.append(audit)
        return audit

    original = model.forward

    def without_trace(obs, reset, state, trace=False):
        return original(obs, reset, state, trace=False)

    with (patch.object(control, "Arena", AuditedArena), patch.object(v2_evaluate, "guard", build),
          patch.object(model, "forward", without_trace)):
        row = control.evaluate(args, model, regime, guarded=True)[0]
    return dict(row, sensor_audit=record[0].summary())


def control_baseline(family, seed):
    if family == "NeuroGraphV4-SelfOrg":
        from neurograph_v4.neurograph_model import NeuroGraphBackbone, NeuroGraphPolicy

        location = ROOT / ".cache" / "neurograph_v4" / "pilot" / "LunarLander-v3" / family / "full"
        path = location / f"s{seed}-0.0003" / "checkpoint.pt"
        model = NeuroGraphPolicy(8, 4, NeuroGraphBackbone(32, 4, 88, 4, 3, cross_stream=True))
    else:
        from lunar_fair_baselines import LunarPolicy
        from protocol_v3 import configuration, make_model, LUNAR

        spec = read(RUNS / "axiomnet_v3" / "lunar_fair_baselines.json")["models"][family]
        path = ROOT / spec["checkpoints"][seed]["path"]
        if sha(path) != spec["checkpoints"][seed]["sha256"]:
            raise AssertionError(f"Fair baseline checkpoint mismatch {path}")
        if family == "AxiomV3-Unified":
            width, inner, parameters = configuration(LUNAR, family)
            if (width, parameters) != (spec["width"], spec["parameters"]):
                raise ValueError("AxiomNet live configuration differs from the archive")
            model = make_model(LUNAR, family, width, inner)
        else:
            model = LunarPolicy(family, spec["width"])
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["weights"])
    return model.eval(), path


def guard_control(arm, seed, baselines):
    calibration = calibration_info()
    families = (arm, *BASELINES) if baselines else (arm,)
    for family in families:
        folder = CACHE / "guarded" / family / f"s{seed}"
        with control.trial_lock(folder):
            destination = folder / "guarded.json"
            if destination.is_file():
                continue
            if family == arm:
                model, source = load_core(arm, seed), trial(arm, seed) / "checkpoint.pt"
                regimes = control.REGIMES["lunar"]
            else:
                model, source = control_baseline(family, seed)
                regimes = ("nominal", "sensor_faults")
            args = argparse.Namespace(task="lunar", seed=seed, episodes=EPISODES)
            rows = {regime: guarded(model, args, regime) for regime in regimes}
            control.cache_write(destination, dict(arm=family, training_seed=seed, regimes=rows,
                                                   guard_calibration=calibration, checkpoint_sha256=sha(source)))
            print(f"guard {family} s{seed}", {key: round(row["mean"], 2) for key, row in rows.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    parser.add_argument("--guard-only", action="store_true")
    parser.add_argument("--include-guarded-baselines", action="store_true")
    args = parser.parse_args()
    require_n1x()
    arm = read(PROBE)["winner"]
    for seed in args.seeds:
        if not args.guard_only:
            for suite in args.suites:
                run_tour(arm, seed, suite)
        guard_control(arm, seed, args.include_guarded_baselines)


if __name__ == "__main__":
    main()
