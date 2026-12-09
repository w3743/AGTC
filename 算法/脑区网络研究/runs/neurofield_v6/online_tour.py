"""CPU-only online adaptation evaluation on LunarLander-v3 and ETTm1-H96.

Run from the research directory as python -m runs.neurofield_v6.online_tour.
The ETT adapter projects features from a continuous backbone fed with causally
normalized observations. The offline evaluator resets for each window and
renormalizes the whole window, so its MSE is a different metric.
"""

import argparse
from collections import deque
from collections.abc import Mapping
import copy
from hashlib import file_digest, sha256
from importlib.metadata import version
import math
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import torch

from . import run_suite as suite, triton_scan

# The training recipe installs the official suite paths for these flat imports.
import control
from data import FILES, atomic_json
from sequence_data import DATA, LOOKBACK


STATIC = "Static"
SLOW = "ForwardOnly-SlowMem"
HEAD = "ForwardSlow+HeadOnline"
ARMS = (STATIC, SLOW, HEAD)
LUNAR_STAGES = (*control.REGIMES["lunar"], "nominal_return")
ETT_STAGES = ("clean_initial", "sensor_drift", "clean_recovery")
HORIZON = 96
DROP_RATE = .10
NOISE_STD = .25
ETT_CORRUPTION_SEED = 43_983
GAMMA = .99
REWARD_SCALE = .01
LUNAR_LR = .001
ETT_LR = .001
ANCHOR = .01
GRAD_CAP = 1.
WARMUP = 8


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_model(task, path, seed):
    torch.random.default_generator.manual_seed(seed)
    if path is None:
        model = suite.make(task)
        source = {"kind": "random_initialization", "seed": seed}
    else:
        with path.open("rb") as stream:
            checkpoint_hash = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        require(isinstance(payload, Mapping), f"{path}: expected a state dictionary")
        weights = next((payload[key] for key in ("weights", "state_dict", "model")
                        if key in payload and isinstance(payload[key], Mapping)), payload)
        model = suite.make(task)
        model.load_state_dict(weights, strict=True)
        source = {"kind": "checkpoint", "path": str(path.resolve()), "sha256": checkpoint_hash}
    return model.cpu().eval().requires_grad_(False), source | {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }


def timing(samples):
    if not samples:
        return {"count": 0}
    values = np.asarray(samples, dtype=np.float64) / 1_000_000
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return dict(count=len(samples), mean_ms=float(values.mean()), p50_ms=float(p50),
                p95_ms=float(p95), p99_ms=float(p99), max_ms=float(values.max()))


class Ticks:
    """Keep one norm per tick and measure CPU work separately from the audit."""

    def __init__(self):
        self.memory, self.forward, self.update, self.total = [], [], [], []

    def add(self, norm, forward_ns, update_ns, total_ns):
        require(math.isfinite(norm), "Nonfinite slow memory")
        self.memory.append(norm)
        self.forward.append(forward_ns)
        if update_ns is not None:
            self.update.append(update_ns)
        self.total.append(total_ns)

    def result(self):
        return dict(slow_memory_l2=self.memory, forward_cpu=timing(self.forward),
                    online_update_cpu=timing(self.update), total_cpu=timing(self.total))


class StreamingCore:
    def __init__(self, core, arm, check_state):
        self.core, self.adapt, self.check_state = core, arm != STATIC, check_state
        self.state = core.initial(1, "cpu")
        self.zero_fast = self.state.memory
        self.zero_hidden = self.state.hidden
        self.identity_spin = self.state.spin
        self.zero_tail = self.state.conv_tail

    def reset_fast(self):
        # The model's reset input also erases slow memory. The tour carries it
        # across simulator episodes and regimes while dropping fast state.
        self.state = self.state._replace(memory=self.zero_fast, hidden=self.zero_hidden,
                                         spin=self.identity_spin, conv_tail=self.zero_tail)

    def step(self, x):
        return self.core(x, self.state, online_adapt=self.adapt)

    def accept(self, next_state):
        if self.adapt:
            self.state.slow_memory.copy_(next_state.slow_memory)
            next_state = next_state._replace(slow_memory=self.state.slow_memory)
        self.state = next_state

    def norm(self):
        if self.check_state:
            require(all(torch.isfinite(tensor).all().item() for tensor in self.state),
                    "Nonfinite streaming state")
        return self.state.slow_memory.norm().item()


class HeadSGD:
    """An analytical gradient for a single linear layer, with no autograd tape."""

    def __init__(self, head, lr):
        self.head, self.lr = head, lr
        self.weight0 = head.weight.detach().clone()
        self.bias0 = head.bias.detach().clone()
        self.steps = 0

    def step(self, features, derivative):
        # The caller supplies d(loss)/d(output) for the prediction it issued.
        dw = derivative.T @ features
        db = derivative.sum(0)
        dw.add_(self.head.weight - self.weight0, alpha=ANCHOR)
        db.add_(self.head.bias - self.bias0, alpha=ANCHOR)
        norm = torch.linalg.vector_norm(torch.cat((dw.flatten(), db))).item()
        require(math.isfinite(norm), "Nonfinite head gradient")
        rate = self.lr * min(1., GRAD_CAP / max(norm, 1e-12))
        self.head.weight.add_(dw, alpha=-rate)
        self.head.bias.add_(db, alpha=-rate)
        self.steps += 1

    def displacement(self):
        return math.hypot((self.head.weight - self.weight0).norm().item(),
                          (self.head.bias - self.bias0).norm().item())


def audit_parameters(original, arm_model, head, allowed_prefix, require_update):
    displacement = head.displacement() if head else 0.
    require(math.isfinite(displacement), "Nonfinite head displacement")
    if require_update and head:
        require(head.steps > 0 and displacement > 0., "HeadOnline did not adapt")
    for (name, before), (actual_name, after) in zip(
        original.named_parameters(), arm_model.named_parameters(), strict=True
    ):
        require(name == actual_name and after.grad is None and not after.requires_grad
                and torch.isfinite(after).all().item(), f"Unexpected parameter state: {name}")
        if head is None or not name.startswith(allowed_prefix):
            require(torch.equal(before, after), f"Frozen parameter changed: {name}")
    return dict(head_updates=head.steps if head else 0, head_parameter_delta_l2=displacement,
                gradient_tape=False)


def lander_readout(model, stream, observation):
    features, next_state, _ = stream.step(model.enc(observation).tanh())
    return model.actor(features), model.value(features), features, next_state


@torch.inference_mode()
def run_lunar(original, arm, episodes, seed, smoke):
    model = copy.deepcopy(original)
    head = HeadSGD(model.value, LUNAR_LR) if arm == HEAD else None
    stream = StreamingCore(model.core, arm, smoke)
    controls = []
    for trial in range(episodes):
        episode_seed = 90_000_000 + 10_000 * seed + trial
        uniforms = np.random.default_rng(episode_seed + 131071).random(1601, dtype=np.float32)
        controls.append((episode_seed, uniforms))
    results, actions_hash = {}, sha256()
    for stage in LUNAR_STAGES:
        regime = "nominal" if stage == "nominal_return" else stage
        arena = control.Arena("lunar", regime=regime)
        ticks, rewards, lengths, truncations = Ticks(), [], [], 0
        incoming_slow = stream.norm()
        updates_before = head.steps if head else 0
        try:
            for episode_seed, uniforms in controls:
                observation, _, _ = arena.reset(episode_seed)
                stream.reset_fast()
                obs = torch.from_numpy(observation).unsqueeze(0)
                if not rewards and stage == "nominal":
                    for _ in range(WARMUP):
                        lander_readout(model, stream, obs)
                previous = None
                score = 0.
                for step, uniform in enumerate(uniforms, 1):
                    begin = perf_counter_ns()
                    logits, value, features, next_state = lander_readout(model, stream, obs)
                    stream.accept(next_state)
                    probabilities = logits.softmax(-1).cumsum(-1).numpy()[0]
                    action = min(int(np.count_nonzero(uniform > probabilities)), len(probabilities) - 1)
                    forward_ns = perf_counter_ns() - begin
                    require(torch.isfinite(logits).all().item() and torch.isfinite(value).item(),
                            f"{stage}, step {step}: nonfinite policy output")
                    actions_hash.update(bytes((action,)))
                    update_ns = None
                    if head and previous is not None:
                        old_features, old_value, old_reward = previous
                        begin = perf_counter_ns()
                        head.step(old_features, old_value - (old_reward + GAMMA * value))
                        update_ns = perf_counter_ns() - begin

                    (observation, _, _), reward, terminated, truncated, _ = arena.step(action)
                    score += float(reward)
                    obs = torch.from_numpy(observation).unsqueeze(0)
                    if head and (terminated or truncated):
                        begin = perf_counter_ns()
                        target = reward * REWARD_SCALE
                        if truncated and not terminated:
                            # Bootstrap on the observed terminal frame without committing its state.
                            target = target + GAMMA * lander_readout(model, stream, obs)[1]
                        head.step(features, value - target)
                        update_ns = (update_ns or 0) + perf_counter_ns() - begin
                    previous = (features, value, reward * REWARD_SCALE) if head else None
                    ticks.add(stream.norm(), forward_ns, update_ns, forward_ns + (update_ns or 0))
                    if terminated or truncated:
                        require(math.isfinite(score), f"{stage}: nonfinite return")
                        rewards.append(score)
                        lengths.append(step)
                        truncations += int(truncated and not terminated)
                        break
                else:
                    raise RuntimeError(f"{regime} episode {episode_seed} did not finish")
        finally:
            arena.close()
        results[stage] = dict(
            regime=regime, episodes=len(rewards), mean_return=float(np.mean(rewards)),
            episode_returns=rewards, episode_steps=lengths, time_limit_episodes=truncations,
            episode_seeds=[episode_seed for episode_seed, _ in controls],
            incoming_slow_memory_l2=incoming_slow, **ticks.result(),
            head_updates=(head.steps - updates_before) if head else 0,
        )
    return dict(stages=results, actions_sha256=actions_hash.hexdigest(),
                **audit_parameters(original, model, head, "value.", smoke))



class RollingWindow:
    """Duplicate writes so the current lookback is always a contiguous view."""

    def __init__(self, size, channels):
        self.buffer = torch.empty(2 * size, channels, device="cpu")
        self.size, self.filled, self.pos = size, 0, 0

    def push(self, row):
        self.buffer[self.pos].copy_(row)
        self.buffer[self.pos + self.size].copy_(row)
        self.pos = (self.pos + 1) % self.size
        self.filled = min(self.size, self.filled + 1)

    def view(self):
        end = self.size + self.pos
        return self.buffer[end - self.filled:end]


class ForecastStream:
    def __init__(self, model, arm, smoke):
        self.model = model
        self.stream = StreamingCore(model.backbone.core, arm, smoke)
        channels = model.channel.out_features
        self.inputs = RollingWindow(LOOKBACK, channels)
        self.features = RollingWindow(LOOKBACK, channels)

    def observe(self, row):
        model = self.model
        self.inputs.push(row)
        # Statistics contain only observed sensor rows through this tick. Past
        # backbone inputs are never revised or written to slow memory again.
        normalized, stats = model.revin.normalize(self.inputs.view().unsqueeze(0))
        features, state, _ = self.stream.step(model.input(normalized[:, -1]))
        self.stream.accept(state)
        self.features.push(model.channel(model.norm(features))[0])
        return stats

    def predict(self, row):
        stats = self.observe(row)
        features = self.features.view().T
        output = self.model.temporal(features).T.unsqueeze(0)
        prediction = self.model.revin.denormalize(output, stats)[0]
        return prediction, features, stats[1][0, 0]


class DelayedForecasts:
    """Horizon-sized FIFO for issued forecasts and a separate observed-label ring."""

    def __init__(self, channels, head, gain):
        self.head = head
        self.slope = gain.add(1e-10).reciprocal() if head else None
        self.predictions = torch.empty(HORIZON, HORIZON, channels)
        self.features = torch.empty(HORIZON, channels, LOOKBACK) if head else None
        self.scales = torch.empty(HORIZON, channels) if head else None
        self.labels = deque(maxlen=HORIZON)
        self.origins = [-1] * HORIZON
        self.target = torch.empty(HORIZON, channels)

    def record(self, origin, prediction, features, scale):
        slot = origin % HORIZON
        require(self.origins[slot] == -1, "Overwriting a forecast before its labels matured")
        self.origins[slot] = origin
        self.predictions[slot].copy_(prediction)
        if self.head:
            self.features[slot].copy_(features)
            self.scales[slot].copy_(scale)

    def arrive(self, tick, label):
        self.labels.append(label)
        origin = tick - HORIZON
        if origin < 0:
            return None
        slot = origin % HORIZON
        require(self.origins[slot] == origin and len(self.labels) == HORIZON,
                f"Causality violation at reveal tick {tick}, expected origin {origin}")
        # At tick t the deque spans [t - horizon + 1, t], exactly the
        # complete future window of the forecast issued at t - horizon.
        begin = perf_counter_ns() if self.head else None
        torch.stack(tuple(self.labels), out=self.target)
        error = self.predictions[slot] - self.target
        update_ns = None
        if self.head:
            derivative = (2. / error.numel()) * error * self.scales[slot] * self.slope
            self.head.step(self.features[slot], derivative.T)
            update_ns = perf_counter_ns() - begin
        mse = error.square().mean().item()
        require(math.isfinite(mse), f"Nonfinite forecast error at tick {tick}")
        self.origins[slot] = -1
        return origin, mse, update_ns


def ett_events(values, start, lengths, change_labels_after):
    # Match the official sensor_stress rate and noise scale. A mask persists
    # for one 96-tick block so overlapping windows see a consistent sensor stream.
    noise = torch.Generator(device="cpu").manual_seed(ETT_CORRUPTION_SEED)
    channels = values.shape[1]
    clean, drift, recovery = lengths
    keep = None
    for tick, label in enumerate(values[start:start + clean + drift + recovery + HORIZON]):
        observed = label
        missing = 0
        if clean <= tick < clean + drift:
            if (tick - clean) % LOOKBACK == 0:
                keep = torch.rand(channels, generator=noise) >= DROP_RATE
            observed = (label + NOISE_STD * torch.randn(channels, generator=noise)).masked_fill(~keep, 0.)
            missing = int((~keep).sum().item())
        if change_labels_after is not None and tick >= change_labels_after:
            label = label + 8.  # Keep sensor input fixed in the causal counterfactual.
        yield observed, label, missing


def ett_stage(tick, lengths):
    if tick < lengths[0]:
        return ETT_STAGES[0]
    if tick < lengths[0] + lengths[1]:
        return ETT_STAGES[1]
    return ETT_STAGES[2]


@torch.inference_mode()
def run_ett(original, data, arm, lengths, smoke, *, change_labels_after=None):
    model = copy.deepcopy(original)
    head = HeadSGD(model.temporal, ETT_LR) if arm == HEAD else None
    forecaster = ForecastStream(model, arm, smoke)
    start, end = data.bounds["test"]
    total = sum(lengths)
    require(start >= LOOKBACK - 1 and start + total + HORIZON <= end,
            "ETT protocol extends outside the official test split")
    past = data.values[start - LOOKBACK + 1:start]
    warm = ForecastStream(model, arm, False)
    for row in past:
        warm.observe(row)
    for _ in range(WARMUP):
        warm.predict(past[-1])
    for row in past:
        forecaster.observe(row)
    incoming_slow = forecaster.stream.norm()

    lag = DelayedForecasts(data.values.shape[1], head, model.revin.gain)
    stats = {stage: Ticks() for stage in ETT_STAGES}
    scores = {stage: [] for stage in ETT_STAGES}
    updates = {stage: 0 for stage in ETT_STAGES}
    first_update = None
    tail_updates, dropped = [], 0
    prediction_hash = sha256()
    prefix_hash = None
    recovery_start = sum(lengths[:2])
    for tick, (observed, clean, missing) in enumerate(
        ett_events(data.values, start, lengths, change_labels_after)
    ):
        if smoke and tick == recovery_start:
            prefix_hash = prediction_hash.hexdigest()
        update_ns = None
        revealed = lag.arrive(tick, clean)
        if revealed is not None:
            origin, mse, update_ns = revealed
            scores[ett_stage(origin, lengths)].append(mse)
            if update_ns is not None:
                if first_update is None:
                    first_update = dict(origin_tick=origin, reveal_tick=tick)
                if tick < total:
                    updates[ett_stage(tick, lengths)] += 1
                else:
                    tail_updates.append(update_ns)
        if tick >= total:
            continue
        dropped += missing
        begin = perf_counter_ns()
        prediction, features, scale = forecaster.predict(observed)
        forward_ns = perf_counter_ns() - begin
        lag.record(tick, prediction, features, scale)
        model_ns = perf_counter_ns() - begin
        require(torch.isfinite(prediction).all().item(), f"Nonfinite prediction at ETT tick {tick}")
        prediction_hash.update(prediction.numpy().tobytes())
        stats[ett_stage(tick, lengths)].add(forecaster.stream.norm(), forward_ns, update_ns,
                                          model_ns + (update_ns or 0))

    results, offset = {}, 0
    for stage, length in zip(ETT_STAGES, lengths, strict=True):
        require(len(scores[stage]) == length and len(stats[stage].forward) == length,
                f"{stage}: incomplete forecast coverage")
        results[stage] = dict(
            mean_mse=float(np.mean(scores[stage])), forecasts=length,
            origin_csv_rows=[start + offset, start + offset + length],
            head_updates_on_arrival=updates[stage], **stats[stage].result(),
        )
        offset += length
    require(all(origin == -1 for origin in lag.origins), "ETT has unscored pending forecasts")
    if head:
        require(first_update == dict(origin_tick=0, reveal_tick=HORIZON) and head.steps == total,
                "Delayed head did not receive exactly one complete update per forecast")
    return dict(
        stages=results, pre_roll_slow_memory_l2=incoming_slow,
        first_head_update=first_update, label_only_tail_cpu=timing(tail_updates),
        dropped_sensor_values=dropped, predictions_sha256=prediction_hash.hexdigest(),
        pre_recovery_predictions_sha256=prefix_hash,
        **audit_parameters(original, model, head, "temporal.", smoke),
    )


def add_recovery(lunar, ett):
    static_lunar = lunar[STATIC]["stages"]["nominal_return"]["mean_return"]
    static_ett = ett[STATIC]["stages"]
    static_initial, static_final = (static_ett[stage]["mean_mse"]
                                    for stage in (ETT_STAGES[0], ETT_STAGES[-1]))
    for arm in ARMS:
        stages = lunar[arm]["stages"]
        start, end = (stages[stage]["mean_return"] for stage in ("nominal", "nominal_return"))
        retention = 1. + (end - start) / abs(start) if start else None
        lunar[arm]["recovery"] = dict(
            nominal_return_delta=end - start, retention=retention,
            forgetting=1. - retention if retention is not None else None,
            return_delta_vs_static=end - static_lunar,
        )

        stages = ett[arm]["stages"]
        start, end = (stages[stage]["mean_mse"] for stage in (ETT_STAGES[0], ETT_STAGES[-1]))
        retention = (start / end) / (static_initial / static_final) if min(end, static_initial, static_final) else None
        ett[arm]["recovery"] = dict(
            mse_delta=end - start, retention_vs_static=retention,
            forgetting_vs_static=1. - retention if retention is not None else None,
            recovery_mse_delta_vs_static=end - static_final,
        )



def audit_smoke(lunar, ett, original, data, lengths):
    for task in (lunar, ett):
        for arm, result in task.items():
            norms = [norm for stage in result["stages"].values() for norm in stage["slow_memory_l2"]]
            if arm == STATIC:
                require(max(norms) == 0., "Static slow memory changed")
            else:
                require(max(norms) > 0. and min(norms) < max(norms), "Slow memory did not evolve")
    require(lunar[STATIC]["stages"]["nominal"]["episode_returns"] ==
            lunar[STATIC]["stages"]["nominal_return"]["episode_returns"],
            "Paired Static nominal returns differ")
    require(lunar[SLOW]["actions_sha256"] == lunar[HEAD]["actions_sha256"],
            "Critic-only updates changed the paired action stream")
    for arm in ARMS:
        stages = lunar[arm]["stages"]
        previous_norm = 0.
        for name, stage in stages.items():
            require(stage["incoming_slow_memory_l2"] == previous_norm,
                    f"{arm}/{name}: slow memory was lost at the regime boundary")
            previous_norm = stage["slow_memory_l2"][-1]
            require(stage["episodes"] == 2 and len(stage["slow_memory_l2"]) == sum(stage["episode_steps"]),
                    f"{arm}/{name}: incomplete episode or tick coverage")
    require(ett[HEAD]["stages"][ETT_STAGES[0]]["head_updates_on_arrival"] == 0,
            "Head received an early ETT label")
    for stage in ETT_STAGES:
        require(all(ett[arm]["stages"][stage]["forecasts"] == 64 for arm in ARMS),
                f"{stage}: smoke coverage requires 64 forecasts per arm")
    require(ett[HEAD]["dropped_sensor_values"] > 0, "Smoke did not exercise missing sensor readings")
    # Poison labels from recovery onward, while preserving the complete sensor
    # stream, including the sensor rows arriving after the cutoff.
    original_head = ett[HEAD]
    changed = run_ett(original, data, HEAD, lengths, True, change_labels_after=sum(lengths[:2]))
    require(changed["pre_recovery_predictions_sha256"] == original_head["pre_recovery_predictions_sha256"],
            "Future labels changed forecasts issued before those labels arrived")
    require(changed["predictions_sha256"] != original_head["predictions_sha256"],
            "Label mutation failed to change predictions after reveal")
    require(changed["stages"][ETT_STAGES[-1]]["mean_mse"] !=
            original_head["stages"][ETT_STAGES[-1]]["mean_mse"],
            "Future-label mutation did not exercise the delayed scorer")
    return dict(passed=True, finite_outputs_and_states=True, paired_lunar_replay=True,
                slow_memory_evolved=True, only_local_heads_changed=True,
                delayed_forecast_prefix_invariant=True, post_reveal_predictions_changed=True,
                future_label_mutation_changed_mse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-cpu", action="store_true", help="2 episodes and 64 forecast origins per stage")
    parser.add_argument("--episodes", type=int, default=16, help="episodes per Lunar stage (default: 16)")
    parser.add_argument("--ett-steps", type=int, help="forecast origins per ETT stage (default: full test split)")
    parser.add_argument("--lunar-ckpt", type=Path)
    parser.add_argument("--ett-ckpt", type=Path)
    parser.add_argument("--out", type=Path, default=suite.CACHE / "online_tour" / "result.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads (default: 1)")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error('Launch with CUDA_VISIBLE_DEVICES=""')
    if min(args.episodes, args.threads) < 1 or not 0 <= args.seed < 400_000:
        parser.error("episodes and threads must be positive, and seed must be in [0, 400000)")
    if args.ett_steps is not None and args.ett_steps < 1:
        parser.error("ett-steps must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    csv = DATA / "ETTm1.csv"
    csv_hash = digest(csv)
    require(csv_hash == FILES[csv.name][2], f"ETT dataset SHA256 does not match the official copy: {csv}")
    data = suite.train.open_data(suite.ETT, "cpu")
    require(data.horizon == HORIZON, "Phase A forecast horizon must be 96")
    test_start, test_end = data.bounds["test"]
    available = test_end - test_start - HORIZON
    if args.smoke_cpu:
        episodes, lengths = 2, (64, 64, 64)
    elif args.ett_steps is not None:
        episodes, lengths = args.episodes, (args.ett_steps,) * len(ETT_STAGES)
    else:
        clean, extra = divmod(available, len(ETT_STAGES))
        episodes, lengths = args.episodes, (clean, clean, clean + extra)
    if sum(lengths) > available:
        parser.error(f"ETT test split has {available} usable forecast origins")
    lunar_model, lunar_source = load_model(suite.LUNAR, args.lunar_ckpt, args.seed)
    ett_model, ett_source = load_model(suite.ETT, args.ett_ckpt, args.seed)
    lunar, ett = {}, {}
    for arm in ARMS:
        print(f"LunarLander-v3 {arm}: {episodes} episodes per stage", flush=True)
        lunar[arm] = run_lunar(lunar_model, arm, episodes, args.seed, args.smoke_cpu)
        print(f"ETTm1-H96 {arm}: {lengths} scored ticks", flush=True)
        ett[arm] = run_ett(ett_model, data, arm, lengths, args.smoke_cpu)
    add_recovery(lunar, ett)

    result = {
        "schema_version": 1,
        "mode": "smoke_cpu" if args.smoke_cpu else "evaluation",
        "seed": args.seed,
        "runtime": dict(device="cpu", system=platform.system(), release=platform.release(),
                        machine=platform.machine(), threads=args.threads, torch=torch.__version__,
                        gymnasium=version("gymnasium"), numpy=np.__version__),
        "sources_sha256": {Path(path).name: digest(Path(path)) for path in
                           (suite.__file__, suite.NeuroFieldV6.forward.__code__.co_filename,
                            triton_scan.__file__, control.__file__, __file__)},
        "timing_protocol": {
            "clock": "perf_counter_ns, batch 1, observed CPU wall time",
            "warmup_predictions_per_arm_per_task": WARMUP,
            "forward": "model and slow-state write; Lunar also includes action selection",
            "update": "local head gradient and SGD, with Lunar time-limit bootstrap or ETT target assembly",
            "total": "forward + head update + ETT forecast recording",
            "excluded": "simulator, drift generation, scoring, checks, norms, JSON and the separately reported ETT tail",
            "slow_memory_storage": "persistent buffer with an in-place copy from the allocating v6 PyTorch scan",
        },
        "lunar": {
            "environment": control.TASKS["lunar"], "initialization": lunar_source, "stage_order": LUNAR_STAGES,
            "episode_state": "Fast memory, hidden state, spin and convolution tail reset. Slow memory and critic persist",
            "critic_sgd": dict(lr=LUNAR_LR, gamma=GAMMA, reward_scale=REWARD_SCALE,
                               anchor=ANCHOR, grad_cap=GRAD_CAP),
            "retention_formula": "1 + (nominal_return - nominal_initial) / abs(nominal_initial)",
            "arms": lunar,
        },
        "ett": {
            "dataset": str(csv), "dataset_sha256": csv_hash, "initialization": ett_source,
            "official_test_csv_rows": [test_start, test_end], "row_interval": "zero-based, right exclusive",
            "stage_order": ETT_STAGES, "horizon": HORIZON, "lookback": LOOKBACK,
            "preroll_rows": LOOKBACK - 1, "label_only_tail_rows": HORIZON,
            "targets": "clean, train-standardized rows [t+1, t+96]; MSE grouped by forecast origin",
            "normalization": "rolling causal RevIN on input at arrival; features use the standard normalization and channel projection",
            "drift": dict(missing_probability=DROP_RATE, mask_block_ticks=LOOKBACK, gaussian_std=NOISE_STD,
                          seed=ETT_CORRUPTION_SEED),
            "temporal_sgd": dict(lr=ETT_LR, anchor=ANCHOR, grad_cap=GRAD_CAP),
            "retention_formula": "(initial_mse/recovery_mse) / (Static initial_mse/Static recovery_mse)",
            "arms": ett,
        },
    }
    if args.smoke_cpu:
        result["smoke_checks"] = audit_smoke(lunar, ett, ett_model, data, lengths)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, result)
    print(f"{'CPU smoke PASS' if args.smoke_cpu else 'Evaluation complete'}: {args.out}", flush=True)


if __name__ == "__main__":
    main()

