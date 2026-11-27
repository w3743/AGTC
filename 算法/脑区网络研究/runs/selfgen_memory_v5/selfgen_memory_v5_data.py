"""Deterministic 32-channel blind traces and split synthetic vehicle profiles."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch

FEATURES, STREAMS, CLASSES = 32, 10, 16
OLD, MID, NEW = tuple(range(6)), (6, 7), (8, 9)
ALL = OLD + MID + NEW
CONDITIONS = ("distributed_1of8", "distributed_2of8", "late_1of8", "late_2of8")
FLEETS = {"train": (0, 1, 2, 3, 4, 5), "seen": (0, 1, 2, 3, 4, 5),
          "heldout": (10, 11, 12, 13), "stress": (20, 21, 22, 23)}


def seed_for(domain, seed, index=0):
    return int.from_bytes(hashlib.sha256(f"selfgen_memory_v5/{domain}/{seed}/{index}".encode())
                          .digest()[:8], "little")


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class SensorWorld:
    def __init__(self, seed, rho=.35):
        self.seed, self.rho = seed, rho
        rng = np.random.default_rng(seed_for("sensor_world", seed))
        q, r = np.linalg.qr(rng.normal(size=(FEATURES, FEATURES)))
        self.q = (q * np.sign(np.diag(r))).astype(np.float32)
        self.stream = np.zeros((STREAMS, FEATURES), dtype=np.float32)
        self.stream[:, :10] = np.eye(STREAMS)
        self.payload = np.zeros((STREAMS, CLASSES, FEATURES), dtype=np.float32)
        self.payload[:6, :, 10:20] = unit(rng.normal(size=(6, CLASSES, 10)))
        self.payload[6:8, :, 20:24] = unit(rng.normal(size=(2, CLASSES, 4)))
        self.payload[8:, :, 24:28] = unit(rng.normal(size=(2, CLASSES, 4)))
        # For both the address and every value signature the projection onto the
        # entire previously exposed support has exactly norm rho. Stage 2
        # addresses use the stage-1 perpendicular basis, so both hops matter.
        other = np.sqrt(1 - rho**2)
        self.stream[6:8] *= other
        self.stream[6:8] += rho * self.stream[[0, 3]]
        self.stream[8:] *= other
        self.stream[8:, 6:8] += rho * np.eye(2, dtype=np.float32)
        self.payload[6:8] *= other
        self.payload[6:8] += rho * self.payload[[0, 3]]
        self.payload[8:] *= other
        self.payload[8:, :, 20:24] += rho * unit(rng.normal(size=(2, CLASSES, 4)))

    def observe(self, clean, seed, fleet, impair):
        if not impair:
            return np.ascontiguousarray(clean, dtype="<f4"), {}
        rng = np.random.default_rng(seed_for("impairments", seed))
        batch, length, channels = clean.shape
        vehicle = rng.choice(FLEETS[fleet], batch)
        gain, compression, bias, drift = [np.empty((batch, channels), np.float32) for _ in range(4)]
        rotation = np.empty((batch, 1, channels), np.float32)
        for ident in np.unique(vehicle):
            v = np.random.default_rng(seed_for("vehicle_profile", self.seed, int(ident)))
            rows = vehicle == ident
            severity = 1.65 if ident >= 20 else (1.15 if ident >= 10 else 1.)
            gain[rows] = np.exp(v.uniform(-.24, .24, channels) * severity)
            compression[rows] = v.uniform(.52, .87, channels) * severity
            bias[rows] = v.uniform(-.085, .085, channels) * severity
            drift[rows] = v.uniform(-.11, .11, channels) * severity
            rotation[rows, 0] = v.uniform(-.07, .07, channels) * severity
        time = np.arange(length, dtype=np.float32)[None, :, None]
        thermal = (1 - np.exp(-time / 260)) * drift[:, None]
        phase = rng.uniform(0, np.pi * 2, (batch, 1, channels)).astype(np.float32)
        thermal += .032 * np.sin(time * .005 + phase)
        mix = clean + np.roll(clean, 1, axis=-1) * rotation
        scale = compression[:, None]
        linear = gain[:, None] * mix + bias[:, None] + thermal
        saturated = np.tanh(linear * scale) / scale
        observed = np.clip(saturated, -1.35, 1.35)
        # Sample the count without replacement. 4/5 channels are dropped
        # with 20%/80% probability, giving exactly .15 in expectation.
        count = 4 + (rng.random(batch) < .8)
        dropped = rng.random((batch, channels)).argsort(-1).argsort(-1) < count[:, None]
        async_mask = rng.random((batch, length, channels)) < .012
        past = np.concatenate((np.zeros_like(observed[:, :1]), observed[:, :-1]), axis=1)
        observed = np.where(async_mask, past, observed)
        pulse = rng.random((batch, length, channels)) < .0025
        observed += pulse * rng.uniform(.30, 1.2, pulse.shape) * rng.choice((-1, 1), pulse.shape)
        observed = np.where(dropped[:, None], 0., observed)
        stats = dict(vehicles={int(k): int((vehicle == k).sum()) for k in np.unique(vehicle)},
                     dropped=int(dropped.sum()), channels=int(dropped.size),
                     async_count=int((async_mask & ~dropped[:, None]).sum()),
                     pulse_count=int((pulse & ~dropped[:, None]).sum()),
                     thermal_rms=float(np.sqrt(np.mean(thermal**2))),
                     saturation_rms=float(np.sqrt(np.mean((saturated - linear)**2))),
                     clipped=int((np.abs(saturated) > 1.35).sum()))
        return np.ascontiguousarray(observed, dtype="<f4"), stats

    def episode(self, length, size, seed, condition, streams=ALL, asks_from=None, *, fleet="train", all_queries=False, impair=True):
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
        obs, diagnostics = self.observe(latent @ self.q, seed, fleet, impair)

        rank = scheduling.random((size, len(ask_pool))).argsort(-1)
        # Three questions, with balanced repeats when only two streams are eligible.
        asks = ask_pool[rank[:, np.arange(3) % len(ask_pool)]]
        if all_queries:
            asks = np.broadcast_to(ask_pool, (size, len(ask_pool))).copy()
        match = (streams[None, None, :] == asks[..., None]).argmax(-1)
        last = np.zeros((size, n), dtype=np.int64)
        for event in range(packets):
            ix = np.searchsorted(streams, packet_ids[:, event])
            last[np.arange(size), ix] = receives[:, event, -1]
        return Episode(obs, asks, values[rows, match], which, length - 1 - last[rows, match],
                       packet_ids, payload, receives, diagnostics)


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

    diagnostics: dict

    def tensors(self, device, start=0, end=None):
        return tuple(torch.from_numpy(a[start:end]).to(device)
                     for a in (self.sensor, self.query, self.answer))

    def update_hash(self, digest):
        for array in (self.sensor, self.query, self.answer, self.event, self.ages,
                      self.packets, self.payload, self.arrivals):
            array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
            digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
            digest.update(array.tobytes())
        digest.update(json.dumps(self.diagnostics, sort_keys=True).encode())


def hash_episode(episode):
    digest = hashlib.sha256()
    episode.update_hash(digest)
    return digest.hexdigest()


def train_batch(world, seed, domain, step, streams, batch):
    length = 64 if step <= 32 else (64, 96, 128, 96)[(step - 1) % 4]
    condition = ("distributed_2of8" if step <= 32
                 else CONDITIONS[((step - 1) // 4 + (step - 1) % 4) % 4])
    return world.episode(length, batch, seed_for(domain, seed, step), condition, streams)


def case(world, seed, domain, length, condition, size, streams, fleet="heldout",
         all_queries=False, impair=True):
    index = length * 4 + CONDITIONS.index(condition)
    return world.episode(length, size, seed_for(domain, seed, index), condition, streams,
                         fleet=fleet, all_queries=all_queries, impair=impair)
