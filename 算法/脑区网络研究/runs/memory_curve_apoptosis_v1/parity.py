"""Independent NumPy FP32 oracle for the scripted lifecycle fixture."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

F = np.float32


@dataclass
class Slot:
    active: bool = False
    generation: int = 0
    idle: int = 0
    streak: int = 0
    stability: np.float32 = F(0)
    wakeup: np.float32 = F(0)
    quality_sum: np.float32 = F(0)

    def retrievability(self):
        if not self.active:
            return F(0)
        if not self.idle or not self.stability:
            return F(1)
        return F(self.stability / (self.stability + F(self.idle)))


class Oracle:
    def __init__(self, curve):
        self.curve = curve
        self.slots = [Slot(active=True)] + [Slot() for _ in range(4)]
        self.chosen = 0
        self.totals = [0, 0, 0]
        self.event = (0, 0, 0)
        self.death_ticks = []

    def retire(self, slot, t, eviction=False):
        self.slots[slot] = Slot(generation=self.slots[slot].generation + 1)
        self.event = (2 if eviction else 1, t, slot)
        self.totals[int(eviction)] += 1
        if not eviction:
            self.death_ticks.append((t, slot))

    def recruit(self, t):
        free = [g for g in range(1, 5) if not self.slots[g].active]
        if free:
            slot = free[0]
        else:
            candidates = [g for g in range(1, 5) if g != self.chosen]
            rank = (lambda g: self.slots[g].retrievability()) if self.curve else (lambda g: -self.slots[g].idle)
            slot = min(candidates, key=rank)
            self.retire(slot, t, eviction=True)
        self.slots[slot] = Slot(True, self.slots[slot].generation + 1, stability=F(8 if self.curve else 0))

    def step(self, t, wanted):
        self.chosen = wanted if self.slots[wanted].active else 0
        for slot, b in enumerate(self.slots[1:], 1):
            if not b.active:
                continue
            if slot == self.chosen:
                if not self.curve or b.idle < 3:
                    b.idle = 0
                    continue
                if b.streak == 0:
                    b.wakeup = b.retrievability()
                # The fixture presents a zero-innovation winner and a margin of four.
                b.quality_sum += F(1)
                b.streak += 1
                if b.streak == 4:
                    gap = F(1) - b.wakeup
                    attenuation = gap * gap
                    gain = F(2) * attenuation * (b.quality_sum / F(b.streak))
                    previous = b.stability
                    b.stability = min(F(200), previous * (F(1) + gain))
                    if b.stability > previous:
                        self.totals[2] += 1
                        self.event = (3, t, slot)
                    b.idle = b.streak = 0
                    b.wakeup = b.quality_sum = F(0)
            else:
                b.idle += 1
                b.streak = 0
                b.wakeup = b.quality_sum = F(0)
                if (b.retrievability() < F(.15)) if self.curve else (b.idle > 11):
                    self.retire(slot, t)


def verify(path: Path):
    rows = np.loadtxt(path)
    results = []
    for policy, label in ((1, "NaiveTTL"), (3, "MemoryCurve")):
        oracle = Oracle(policy == 3)
        maximum = 0.0
        cases = rows[rows[:, 0] == policy]
        native_death_ticks = []
        previous_active = np.array([True, False, False, False, False])
        for row in cases:
            _, t, attempt, wanted, chosen, allocated, deaths, evictions, boosts, kind, event_tick, event_slot = map(
                int, row[:12])
            if attempt:
                oracle.recruit(t)
            oracle.step(t, wanted)
            assert (chosen, allocated) == (oracle.chosen, sum(s.active for s in oracle.slots)), (label, t)
            assert [deaths, evictions, boosts] == oracle.totals, (label, t)
            assert (kind, event_tick, event_slot) == oracle.event, (label, t)
            slots = row[12:].reshape(5, 8)
            active = slots[:, 0] == 1
            native_death_ticks.extend((t, int(g)) for g in np.flatnonzero(previous_active & ~active))
            previous_active = active
            for b, actual in zip(oracle.slots, slots, strict=True):
                assert list(actual[:4]) == [int(b.active), b.generation, b.idle, b.streak], (label, t)
                predicted = [b.stability, b.retrievability(), b.wakeup, b.quality_sum]
                maximum = max(maximum, max(abs(actual[4:] - np.asarray(predicted, dtype=np.float64))))
        assert maximum < 1e-5 and native_death_ticks == oracle.death_ticks, label
        assert oracle.totals[0] and oracle.totals[1] and (policy == 1 or oracle.totals[2]), label
        results.append({"policy": label, "ticks": len(cases), "max_absolute_fp32_error": maximum,
                        "active_masks_exact": True, "death_ticks_exact": True, "integers_exact": True,
                        **dict(zip(("natural_deaths", "pressure_evictions", "spacing_boosts"), oracle.totals))})
    return results
