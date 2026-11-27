"""Synthetic 20 Hz AGTC benchmark. Inputs contain readings and packet amplitudes only."""

from dataclasses import dataclass, fields

import numpy as np
import torch


EVENT, PHYS, STREAMS, CLASSES = 32, 18, 10, 16
STREAM_STAGE = np.repeat(np.arange(3), (6, 2, 2))
UNITS = np.array([40., .6, 8.], dtype=np.float32)


@dataclass
class Batch:
    x: torch.Tensor
    query: torch.Tensor
    label: torch.Tensor
    control: torch.Tensor
    truth: torch.Tensor
    arrivals: torch.Tensor
    sent_at: torch.Tensor
    vehicle: torch.Tensor

    def to(self, device):
        return Batch(*(getattr(self, f.name).to(device) for f in fields(self)))


class Fleet:
    """Fixed sensor calibration per vehicle, new stochastic trajectories per call.

    Vehicle indices [0, 6) train, [6, 10) test and [10, 14) stress-test.
    Each signed packet has a 2-D address/payload support. New supports have
    exactly rho projected norm on the earlier support before vehicle distortion.
    """

    def __init__(self, seed, rho=.45):
        rng = np.random.default_rng(10301 + seed)
        basis = np.linalg.qr(rng.normal(size=(EVENT, EVENT)))[0].T
        support = basis[:2 * STREAMS].copy()
        for begin, end in ((12, 16), (16, 20)):
            old = np.linalg.qr(support[:begin].T)[0]
            weights = rng.normal(size=(end - begin, begin))
            weights /= np.linalg.norm(weights, axis=1, keepdims=True)
            support[begin:end] = (1 - rho ** 2) ** .5 * basis[begin:end] + rho * weights @ old.T
        self.support = support.astype(np.float32).reshape(STREAMS, 2, EVENT)
        # Payload has an independent angular code per class, anchored to shared
        # nuisance dimensions so adjacent labels do not have adjacent codes.
        code = rng.normal(size=(CLASSES, EVENT - 20))
        code /= np.linalg.norm(code, axis=1, keepdims=True)
        self.payload = (code @ basis[20:]).astype(np.float32)
        self.classes = rng.permutation(CLASSES)
        self.gain = rng.uniform(.78, 1.22, (14, EVENT)).astype(np.float32)
        self.coupling = rng.uniform(-.13, .13, (14, 1)).astype(np.float32)
        self.bias = rng.normal(0, .023, (14, EVENT)).astype(np.float32)
        self.track = rng.uniform(.42, .55, 14)
        self.imu_bias = rng.normal(0, .024, 14)
        self.enc_gain = rng.uniform(.91, 1.09, (14, 2))
        self.lidar_bias = rng.normal(0, .012, (14, 8))

    def sample(self, number, length, rng, *, stage=0, split='train',
               arrival='burst', new_only=False, queries=3, event_stage=None):
        event_stage = stage if event_stage is None else event_stage
        if length < 48 or stage not in (0, 1, 2) or event_stage not in (0, 1, 2):
            raise ValueError('need at least 48 ticks and stage 0, 1, or 2')
        limits = {'train': (0, 6), 'holdout': (6, 10), 'stress': (10, 14)}
        v = rng.integers(*limits[split], size=number)
        stress = 1.5 if split == 'stress' else 1.
        t = np.arange(length)
        v0 = rng.uniform(.38, .65, (number, 1))
        phase = rng.uniform(0, 2 * np.pi, (number, 7))

        def wave(period, index):
            return np.sin(t * (2 * np.pi / period) + phase[:, index, None])

        speed = v0 + .18 * wave(77, 0) + .09 * wave(29, 1)
        steer = .26 * wave(97, 2) + .23 * wave(51, 3)
        drift = .018 * wave(221, 4) + rng.normal(0, .009, (number, 1)) + .022 * (1 - np.exp(-t / 160))
        terrain = (.07, .28, .47)[stage] + rng.normal(0, .055, (number, 1))
        drag = np.clip(terrain + .07 * wave(173, 5) + .043 * wave(46, 6), 0, .6)
        side = rng.choice([-1., 1.], size=(number, 1), p=(.25, .75))
        yaw_bias = self.imu_bias[v, None] + drift * stress
        physical = np.zeros((number, length, PHYS), dtype=np.float32)
        truth = np.empty((number, length, 3), dtype=np.float32)
        lateral = rng.uniform(-.12, .12, number)
        heading = rng.uniform(-.17, .17, number)
        bias_angle = rng.normal(0, .035, number)
        lidar_hold = np.zeros((number, 8))
        tele_hold = np.zeros((number, 2))
        volts = rng.uniform(22.1, 25.2, number)
        load = rng.uniform(.6, 1.4, number)
        lidar_phase = rng.integers(0, 4, number)
        tele_phase = rng.integers(0, 20, number)
        rays = np.array([-.31, -.12, .12, .31] * 2)
        # Scans see patches of vegetation and suspended soil, not independent
        # ray failures. Draw a new patch only after a stretch of open row.
        patch_start = rng.integers(8, 48, number)
        patch_end = np.zeros(number, dtype=int)
        obstructed = np.zeros((number, 2), dtype=bool)
        dust = np.zeros(number, dtype=bool)
        canopy_range = np.zeros((number, 2))
        for tick in range(length):
            # Feedback models soft row guidance and independent steering demand.
            turn = steer[:, tick] - 1.2 * heading - 2.5 * lateral
            left = speed[:, tick] - .5 * self.track[v] * turn
            right = speed[:, tick] + .5 * self.track[v] * turn
            d = drag[:, tick]
            actual_l = left * (1 - d * (side[:, 0] > 0))
            actual_r = right * (1 - d * (side[:, 0] < 0))
            yaw = (actual_r - actual_l) / self.track[v]
            heading = np.clip(heading + .05 * yaw + rng.normal(0, .007, number), -.50, .50)
            lateral = np.clip(lateral + .025 * (actual_l + actual_r) * np.sin(heading)
                              + rng.normal(0, .004 + stage * .002, number), -.36, .36)
            bias_angle = .985 * bias_angle + .075 * yaw_bias[:, tick] + rng.normal(0, .004, number)
            truth[:, tick] = np.stack((lateral * 2.5, d / .6, np.rad2deg(bias_angle) / 8.), axis=1)
            physical[:, tick, :6] = np.stack((left, right,
                left * self.enc_gain[v, 0] - .13 * left * d * (side[:, 0] > 0),
                right * self.enc_gain[v, 1] - .13 * right * d * (side[:, 0] < 0),
                yaw + yaw_bias[:, tick], (actual_l + actual_r) / 2), axis=1)
            physical[:, tick, :6] += rng.normal(0, [.10, .10, .06, .06, .19, .23], (number, 6)) * stress
            distance = .4 + np.column_stack((-lateral[:, None] - heading[:, None] * rays[:4],
                                             lateral[:, None] + heading[:, None] * rays[4:]))
            distance += self.lidar_bias[v] + rng.normal(0, .055 * stress, (number, 8))
            lost = rng.random((number, 8)) < .15
            impulse = rng.random((number, 8)) < .035 * stress
            distance = np.clip(distance + impulse * rng.uniform(-.75, .75, (number, 8)), .02, 1.2)
            entering = tick == patch_start
            count = entering.sum()
            patch_end[entering] = tick + rng.integers(10, 25, count)
            patch_start[entering] = patch_end[entering] + rng.integers(16, 51 if stress > 1 else 70, count)
            # Dust often hits both walls, while a dense canopy can extend
            # across either side or both. Near returns hide the row walls.
            sides = rng.choice(3, count, p=(.22, .22, .56))
            obstructed[entering] = np.column_stack((sides != 1, sides != 0))
            dust[entering] = rng.random(count) < .46
            canopy_range[entering] = rng.uniform(.06, .17, (count, 2))
            covered = np.repeat(obstructed & (tick < patch_end[:, None]), 4, axis=1)
            clutter = np.repeat(canopy_range, 4, axis=1) + rng.normal(0, .033, (number, 8))
            distance = np.where(covered, np.clip(clutter, .02, .26), distance)
            lost |= covered & (rng.random((number, 8)) < np.where(dust[:, None], .84, .32))
            lidar = np.where(lost, 0, distance)
            fresh = (tick == 0) | (tick % 4 == lidar_phase)
            lidar_hold[fresh] = lidar[fresh]
            physical[:, tick, 6:14] = lidar_hold
            voltage = volts - .0009 * tick - .25 * load * d + rng.normal(0, .035, number)
            temp = 36. + 27. * load * (1 - np.exp(-tick / 240)) + 5. * d
            fresh = (tick == 0) | (tick % 20 == tele_phase)
            tele_hold[fresh] = np.stack(((voltage - 23.) / 3., (temp - 40.) / 18.), axis=1)[fresh]
            physical[:, tick, 14:16] = tele_hold
            physical[:, tick, 16] = heading + bias_angle + rng.normal(0, .21 * stress, number)
            physical[:, tick, 17] = rng.normal(0, .09, number) + .07 * side[:, 0] * d

        event = rng.normal(0, .033 * stress, (number, length, EVENT)).astype(np.float32)
        event += (.010 * wave(199, 4))[:, :, None] * rng.normal(0, 1, (number, 1, EVENT))
        decoy = rng.random((number, length)) < .032
        directions = rng.normal(size=(decoy.sum(), EVENT))
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-9)
        event[decoy] += directions * rng.uniform(.4, 1.24, (decoy.sum(), 1))
        arrivals = np.full((number, length), -1, dtype=np.int64)
        start, stop = ((4 + event_stage * 2) if new_only and event_stage else 0), 6 + event_stage * 2
        present = np.arange(start, stop)
        total_queries = len(present) if queries is None else queries
        question = np.empty((number, total_queries), dtype=np.int64)
        label = np.empty_like(question)
        sent_at = np.empty_like(question)
        # Control ticks are independent of packet schedule. A current-frame
        # baseline sees the same control reading and query IDs as the full model.
        control = rng.integers(length - 4, length, size=number)
        for b in range(number):
            streams = np.concatenate((present, rng.choice(present, size=4)))
            slots = np.arange(4, length - 12)
            if arrival == 'burst':
                centers = rng.choice(slots[4:-4], size=3, replace=False)
                nearest = np.abs(slots[:, None] - centers).min(1)
                slots = slots[nearest.argsort()[:max(streams.size, np.count_nonzero(nearest <= 4))]]
            elif arrival == 'dispersed_1of8':
                # Blind reception: only one eighth of dispersed transmission
                # attempts survive. Unreceived payloads never affect the input
                # or the receiver's last-packet target.
                attempts = rng.choice(slots, size=8 * streams.size, replace=False)
                slots = rng.choice(attempts, size=streams.size, replace=False)
                incomplete = np.setdiff1d(attempts, slots, assume_unique=True)
                noise = rng.normal(size=(len(incomplete), EVENT))
                noise /= np.linalg.norm(noise, axis=1, keepdims=True)
                event[b, incomplete] += noise * rng.uniform(.06, .48, (len(incomplete), 1))
            elif arrival != 'dispersed':
                raise ValueError('unknown arrival schedule')
            ticks = rng.choice(slots, size=streams.size, replace=False)
            recent = {}
            for tick, stream in sorted(zip(ticks, streams)):
                token = rng.integers(CLASSES)
                signed = (2 * (self.classes[token] % 2) - 1) * .16
                packet = (.85 * self.support[stream, 0] + signed * self.support[stream, 1]
                          + .78 * self.payload[token])
                # Arrival schedules vary independently of label values.
                event[b, tick] += rng.uniform(.76, 1.17) * packet
                arrivals[b, tick] = stream
                recent[stream] = (token, tick)
            question[b] = (present if queries is None else
                           rng.choice(present, size=queries, replace=queries > present.size))
            label[b], sent_at[b] = np.array([recent[s] for s in question[b]]).T
        event = (event + self.coupling[v, None] * np.roll(event, 1, axis=-1)) * self.gain[v, None]
        event += self.bias[v, None] + .018 * wave(271, 6)[:, :, None]
        event = np.tanh(event).astype(np.float32)
        event += (rng.random(event.shape) < .002 * stress) * rng.uniform(-.40, .40, event.shape)
        dropped = rng.random((number, 1, EVENT)) < .15 * stress
        event = np.where(dropped, 0., event)
        x = np.concatenate((event, physical), axis=-1).astype(np.float32)
        return Batch(*map(torch.from_numpy, (x, question, label, control, truth, arrivals, sent_at, v)))
