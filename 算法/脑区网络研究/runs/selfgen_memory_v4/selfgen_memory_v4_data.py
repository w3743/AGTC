"""Deterministic, synthetic continuous sensor traces. Annotations stay on the evaluator."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

FEATURES, STREAMS, CLASSES = 32, 8, 16
ALL, OLD, NEW = tuple(range(8)), tuple(range(6)), (6, 7)
CONDITIONS = ("distributed_1of8", "distributed_2of8", "late_1of8", "late_2of8")


def seed_for(domain, seed, index=0):
    return int.from_bytes(hashlib.sha256(f"selfgen_memory_v4/{domain}/{seed}/{index}".encode())
                          .digest()[:8], "little")


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class SensorWorld:
    def __init__(self, seed):
        rng = np.random.default_rng(seed_for("sensor_world", seed))
        q, r = np.linalg.qr(rng.normal(size=(FEATURES, FEATURES)))
        self.q = (q * np.sign(np.diag(r))).astype(np.float32)
        self.stream = np.zeros((STREAMS, FEATURES), dtype=np.float32)
        self.stream[:, :8] = np.eye(STREAMS)
        self.payload = np.zeros((STREAMS, CLASSES, FEATURES), dtype=np.float32)
        self.payload[:6, :, 8:20] = unit(rng.normal(size=(CLASSES, 12)))
        self.payload[6:, :, 20:28] = unit(rng.normal(size=(CLASSES, 8)))

    def episode(self, length, size, seed, condition, streams=ALL, asks_from=None):
        if length < 64 or condition not in CONDITIONS:
            raise ValueError("Unsupported schedule")
        rng, scheduling, channel = (np.random.default_rng(s)
                                    for s in np.random.SeedSequence(seed).spawn(3))
        streams = np.asarray(streams, dtype=np.int64)
        ask_pool = streams if asks_from is None else np.asarray(asks_from, dtype=np.int64)
        if not np.isin(ask_pool, streams).all():
            raise ValueError("Questions require an actual write")
        n = len(streams)
        # Retain four overwrite packets. Adaptation to two streams repeats writes.
        first = scheduling.random((size, n)).argsort(-1)
        ow = np.concatenate([scheduling.random((size, n)).argsort(-1)
                             for _ in range((4 + n - 1) // n)], 1)[:, :4]
        rows = np.arange(size)[:, None]
        initial = scheduling.integers(CLASSES, size=(size, n))
        values = initial.copy()
        overrides = []
        for slot in ow.T:
            current = values[np.arange(size), slot]
            new_value = (current + scheduling.integers(1, CLASSES, size=size)) % CLASSES
            values[np.arange(size), slot] = new_value
            overrides.append(new_value)
        packet_ids = streams[np.concatenate((first, ow), 1)]
        payload = np.concatenate((initial[rows, first], np.stack(overrides, 1)), 1)
        packets = n + 4
        keep = int(condition[-4])
        offsets = np.sort(channel.random((size, packets, 8)).argsort(-1)[..., :keep], -1)
        if condition.startswith("late"):
            bounds = np.r_[np.linspace(0, .76, n + 1), np.linspace(.80, 1, 5)]
            left, right = np.delete(bounds[:-1], n), np.delete(bounds[1:], n)
        else:
            left = np.arange(packets) / packets
            right = (np.arange(packets) + 1) / packets
        starts = np.floor((left + channel.random((size, packets)) * (right - left))
                          * (length - 7)).astype(np.int64)
        receives = starts[..., None] + offsets
        flat = receives.reshape(size, -1)
        order = np.arange(flat.shape[1])
        flat[:] = np.maximum.accumulate(flat - order, axis=1) + order
        flat[:] -= np.maximum(0, flat[:, -1] - length + 1)[:, None]
        if flat.min() < 0:
            raise RuntimeError("No room in the synthetic bus schedule")

        latent = rng.normal(0, .080, (size, length, FEATURES)).astype(np.float32)
        phase = np.arange(length)[None, :, None] * np.array([.011, .027, .043, .061])
        latent[..., 28:] += .145 * np.sin(phase + rng.uniform(0, 2*np.pi, (size, 1, 4)))
        spike = rng.random((size, length)) < .070
        latent[spike] += unit(rng.normal(size=(spike.sum(), FEATURES))) * rng.uniform(
            .28, 1.90, size=(spike.sum(), 1))
        which = np.full((size, length), -1, dtype=np.int8)
        batch = rows[..., None]
        # The continuous signatures have variable gain and overlap the spike energy.
        sid = self.stream[packet_ids]
        code = self.payload[packet_ids, payload]
        sid_gain = rng.uniform(1.25, 1.75, size=receives.shape + (1,))
        code_gain = rng.uniform(.85, 1.25, size=receives.shape + (1,))
        latent[batch, receives] += sid[..., None, :] * sid_gain + code[..., None, :] * code_gain
        which[batch, receives] = packet_ids[..., None]
        obs = np.ascontiguousarray(latent @ self.q, dtype="<f4")

        rank = scheduling.random((size, len(ask_pool))).argsort(-1)
        # Three questions, with balanced repeats when only two streams are eligible.
        asks = ask_pool[rank[:, np.arange(3) % len(ask_pool)]]
        match = (streams[None, None, :] == asks[..., None]).argmax(-1)
        last = np.zeros((size, n), dtype=np.int64)
        for event in range(packets):
            ix = np.searchsorted(streams, packet_ids[:, event])
            last[np.arange(size), ix] = receives[:, event, -1]
        return Episode(obs, asks, values[rows, match], which, length - 1 - last[rows, match],
                       packet_ids, payload, receives)


@dataclass
class Episode:
    sensor: np.ndarray
    query: np.ndarray
    answer: np.ndarray
    event: np.ndarray
    ages: np.ndarray
    packets: np.ndarray
    payload: np.ndarray
    arrivals: np.ndarray

    def tensors(self, device, start=0, end=None):
        return tuple(torch.from_numpy(a[start:end]).to(device)
                     for a in (self.sensor, self.query, self.answer))

    def update_hash(self, digest):
        for array in (self.sensor, self.query, self.answer, self.event, self.ages,
                      self.packets, self.payload, self.arrivals):
            array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
            digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
            digest.update(array.tobytes())


def training_batch(world, seed, step, domain, streams, size):
    if domain == "adapt":
        length = (64, 128, 128, 64)[(step - 1) % 4]
    else:
        length = 64 if step <= 32 else (64, 128, 128, 64)[(step - 1) % 4]
    condition = ("distributed_2of8" if domain != "adapt" and step <= 32
                 else CONDITIONS[((step - 1) // 4 + (step - 1) % 4) % 4])
    return world.episode(length, size, seed_for(domain, seed, step), condition, streams)
