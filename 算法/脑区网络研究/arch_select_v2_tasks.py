"""Shared, reproducible abstract sensor process. Targets and probe metadata are separate."""
from dataclasses import dataclass
import numpy as np

INPUT, CLASSES, OUTPUT = 32, 16, 19
BLOCKS = (("nominal", 2048, 0, 0, False), ("ood", 2048, 0, 0, True),
          ("rule1", 4096, 1, 1, False), ("rule2", 4096, 2, 2, False),
          ("return_nominal", 2048, 0, 0, False), ("return_rule1", 2048, 1, 1, False))
RHO = 0.45
TRAIN_TICKS = 256
MAX_TRAIN_ANCHOR = 240
EVAL_ANCHORS = (512, 1024)
MIX = np.linalg.qr(np.random.default_rng(71209).normal(size=(INPUT, INPUT)))[0].astype("f")
# All context codewords have equal energy. Each rule shares exactly 0.45
# cosine with its nominal code and retains the same physical sensor coordinates.
_base = np.eye(16, dtype="f")
CODES = np.stack([_base, *[
    RHO * _base + np.sqrt(1 - RHO**2) * np.roll(_base, shift, axis=1)
    for shift in (5, 9)
]]).astype("f")


@dataclass
class Stream:
    x: np.ndarray
    y: np.ndarray
    score: np.ndarray
    age: np.ndarray
    key: np.ndarray
    write: np.ndarray
    dropout: np.ndarray
    impulse: np.ndarray
    freeze: np.ndarray
    observation: np.ndarray
    gain: np.ndarray
    anchor_score: np.ndarray


def generate(seed, batch, ticks, *, ood=False, anchor=False, live=False):
    rng = np.random.default_rng(seed)
    if live and ticks != sum(block[1] for block in BLOCKS):
        raise ValueError("live length must match the whole continuous protocol")
    if ticks < 8 or batch < 1:
        raise ValueError("streams require at least one row and eight ticks")
    if live and anchor:
        raise ValueError("exact anchors belong to independent episodes")
    if anchor and ticks < 9:
        raise ValueError("an exact anchor query requires at least nine ticks")
    shape = (batch, ticks)
    rules = np.zeros(ticks, dtype=np.int64)
    dynamics = rules.copy()
    bad = np.full(ticks, ood, dtype=bool)
    if live:
        start = 0
        for _, length, rule, dynamic, degraded in BLOCKS:
            span = slice(start, start + length)
            rules[span], dynamics[span], bad[span] = rule, dynamic, degraded
            start += length

    key = rng.integers(8, size=shape)
    write = rng.random(shape) < 0.22
    row = np.arange(batch)
    reserved = rng.integers(8, size=batch)
    key[:, 0] = reserved
    key[:, 1:8] = (reserved[:, None] + np.arange(1, 8)) % 8
    write[:, :8] = True
    anchor_score = np.zeros(shape, dtype=bool)
    if anchor:
        if ticks == TRAIN_TICKS:
            # After ordinary initialization, independently randomize the final bind
            # and query times for one key while other keys continue overwriting.
            anchor_rng = np.random.default_rng([seed, 256])
            anchor_age = anchor_rng.integers(2, MAX_TRAIN_ANCHOR + 1, size=batch)
            bind = anchor_rng.integers(8, ticks - anchor_age)
            query = bind + anchor_age
        else:
            # Preserve the age-(ticks - 1) episode API for evaluation and probes.
            bind = np.zeros(batch, dtype=np.int64)
            query = np.full(batch, ticks - 1, dtype=np.int64)
        reserved_key = key[:, 8:] == reserved[:, None]
        after_bind = np.arange(8, ticks)[None, :] >= bind[:, None]
        write[:, 8:] &= ~(reserved_key & after_bind)
        key[row, bind] = reserved
        write[row, bind] = True
        key[row, query] = reserved
        write[row, query] = False
        anchor_score[row, query] = True

    label = rng.integers(16, size=shape)
    last = np.full((batch, 8), -1, dtype=np.int64)
    table = np.zeros_like(last)
    age = np.empty(shape, dtype=np.int32)
    target = np.empty(shape, dtype=np.int64)
    for t in range(ticks):
        writers = row[write[:, t]]
        slots = key[writers, t]
        table[writers, slots] = label[writers, t]
        last[writers, slots] = t
        age[:, t] = t - last[row, key[:, t]]
        target[:, t] = table[row, key[:, t]]
    sensor = rng.standard_normal((*shape, INPUT), dtype=np.float32) * 0.025
    sensor[row[:, None], np.arange(ticks), key] += 2.5
    decoys = rng.standard_normal((*shape, 16), dtype=np.float32)
    decoys /= np.linalg.norm(decoys, axis=-1, keepdims=True)
    sensor[:, :, 8:24] += 2.8 * np.where(write[..., None], CODES[rules[None, :], label], decoys)

    hidden = np.empty((*shape, 2), dtype=np.float32)
    gain = np.empty(shape, dtype=np.float32)
    phase = rng.uniform(-np.pi, np.pi, size=(batch, 2))
    period = rng.uniform(4200, 7200, size=(batch, 2))
    regime = rng.choice([-1.0, 1.0], size=batch)
    innovation = rng.normal(size=(*shape, 2)) * np.array([0.004, 0.003])
    smooth_regime = regime.copy()
    initial_position = 0.70 * np.sin(phase)
    initial_position[:, 1] += 0.24 * regime
    state = initial_position.copy()
    for _ in range(320):
        coupling = np.stack([np.tanh(state[:, 1]), -np.tanh(state[:, 0])], axis=-1)
        state += 0.007 * (initial_position - state) + 0.003 * coupling
    for t in range(ticks):
        regime = np.where(rng.random(batch) < 0.0035, -regime, regime)
        smooth_regime += 0.004 * (regime - smooth_regime)
        dynamic = dynamics[t]
        position = 0.70 * np.sin(phase + t * (2 * np.pi / period))
        position[:, 1] += (0.24 + 0.12 * dynamic) * smooth_regime
        coupling = np.stack([np.tanh(state[:, 1]), -np.tanh(state[:, 0])], axis=-1)
        state += (0.007 + dynamic * 0.004) * (position - state) + 0.003 * coupling + innovation[:, t]
        hidden[:, t] = state
        gain[:, t] = 1.05 + (0.10 + 0.18 * dynamic) * smooth_regime
    observation = hidden.copy()
    observation[..., 0] += 0.13 * np.tanh(hidden[..., 1])
    observation[..., 1] *= gain
    observation += rng.normal(0, 1.05, size=observation.shape).astype("f")
    occluded = rng.random(shape) < 0.15
    observation[..., 0] = np.where(occluded, rng.normal(0, 1.12, size=shape), observation[..., 0])
    sensor[..., 24:26] += observation
    # The remaining six latent channels are independent nonzero distractors.
    sensor[..., 26:] += rng.normal(0, 0.65, size=(*shape, 6)).astype("f")
    x = sensor @ MIX
    x += rng.normal(0, 0.035, size=x.shape).astype("f")

    dropout = rng.random(x.shape) < np.where(bad[None, :, None], 0.35, 0.10)
    replacement = rng.normal(0.12, 0.65, size=x.shape).astype("f")
    np.copyto(x, replacement, where=dropout)
    impulse = (rng.random(x.shape) < 0.05) & bad[None, :, None]
    x += impulse * rng.choice(np.array([-5.5, 5.5], dtype="f"), size=x.shape)
    freeze = np.zeros_like(dropout)
    starts = np.flatnonzero(bad & ~np.r_[False, bad[:-1]])
    stops = np.flatnonzero(bad & ~np.r_[bad[1:], False]) + 1
    for start, stop in zip(starts, stops):
        for t in range(start, stop - 119, 120):
            frozen = rng.random((batch, 1, INPUT)) < 0.15
            freeze[:, t:t + 120, :] = frozen
            np.copyto(x[:, t:t + 120, :], x[:, t:t + 1, :].copy(), where=frozen)

    event = (hidden[..., 0] > 0.48) & (target < 5)
    y = np.zeros((*shape, OUTPUT), dtype="f")
    y[row[:, None], np.arange(ticks), target] = 1.0
    y[..., 16:18] = hidden
    y[..., 18] = event
    score = (~write) & (age >= 2)
    score[:, :8] = False
    return Stream(x, y, score, age, key, write, dropout, impulse, freeze, observation, gain,
                  anchor_score)

