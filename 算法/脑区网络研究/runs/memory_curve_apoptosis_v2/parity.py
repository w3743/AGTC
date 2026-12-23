"""Independent FP32 oracle driven by the scripted dynamics-only evidence."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

F = np.float32


@dataclass
class Slot:
    active: bool = False
    frozen: bool = False
    generation: int = 0
    idle: int = 0
    streak: int = 0
    evidence: bool = False
    stability: np.float32 = F(0)
    wakeup: np.float32 = F(0)
    quality_sum: np.float32 = F(0)

    def retrievability(self):
        if not self.active:
            return F(0)
        if not self.stability:
            return F(1)
        return F(self.stability / (self.stability + F(self.idle)))

    def retention(self):
        normalized = self.stability / F(12000)
        return self.retrievability() * normalized * normalized

    def clear_streak(self):
        self.streak = 0
        self.evidence = False
        self.wakeup = self.quality_sum = F(0)


class Oracle:
    def __init__(self, curve):
        self.curve = curve
        self.slots = [Slot(active=True)] + [Slot() for _ in range(4)]
        self.chosen = 0
        self.totals = [0, 0, 0]
        self.event = (0, 0, 0, 0)
        self.death_ticks = []

    def retire(self, slot, t, eviction=False):
        b = self.slots[slot]
        self.slots[slot] = Slot(generation=b.generation + 1)
        self.event = (2 if eviction else 1, t, slot, b.generation + 1)
        self.totals[int(eviction)] += 1
        if not eviction:
            self.death_ticks.append((t, slot, b.frozen))

    def recruit(self, t, promote):
        free = [g for g in range(1, 5) if not self.slots[g].active]
        if free:
            slot = free[0]
        else:
            candidates = [g for g in range(1, 5) if g != self.chosen]
            if self.curve:
                slot = min(candidates, key=lambda g: self.slots[g].retention())
            else:
                slot = max(candidates, key=lambda g: self.slots[g].idle)
            self.retire(slot, t, eviction=True)
        frozen = self.curve and promote
        stability = F((12000 if frozen else 800) if self.curve else 0)
        self.slots[slot] = Slot(True, frozen, self.slots[slot].generation + 1, stability=stability)

    def step(self, t, wanted, matched, age_bank, gap):
        if self.slots[age_bank].active:
            self.slots[age_bank].idle += gap
        self.chosen = wanted if self.slots[wanted].active else 0
        for slot, b in enumerate(self.slots[1:], 1):
            if not b.active:
                continue
            selected = slot == self.chosen
            if selected and (not self.curve or (matched and b.idle < 256)):
                b.idle = 0
            elif self.curve and selected and matched and b.frozen:
                if b.streak == 0:
                    b.wakeup = b.retrievability()
                # The matched fixture gives zero innovation and a four-point margin.
                b.evidence = True
                b.quality_sum += F(1)
                b.streak += 1
                if b.streak < 16:
                    b.idle += 1
                    continue
                spacing = F(1) - b.wakeup
                attenuation = spacing * spacing
                gain = F(3) * attenuation * (b.quality_sum / F(b.streak))
                previous = b.stability
                b.stability = min(F(128000), previous * (F(1) + gain))
                if b.stability > previous:
                    self.totals[2] += 1
                    self.event = (3, t, slot, b.generation)
                b.idle = 0
                b.clear_streak()
            else:
                b.idle += 1
                b.clear_streak()
                if not selected:
                    expired = b.retrievability() < F(.10 if b.frozen else .15) if self.curve else b.idle > 6000
                    if expired:
                        self.retire(slot, t)


def verify(path: Path):
    rows = np.loadtxt(path)
    results = []
    for policy, label in ((1, "NaiveTTL-Short"), (3, "MemoryCurve-v2")):
        oracle = Oracle(policy == 3)
        maximum = 0.0
        cases = rows[rows[:, 0] == policy]
        native_death_ticks = []
        previous_generation = np.zeros(5, dtype=np.int64)
        previous_frozen = np.zeros(5, dtype=bool)
        for row in cases:
            (_, t, attempt, promote, wanted, matched, age_bank, gap, chosen, allocated,
             deaths, evictions, boosts, kind, event_tick, event_slot, event_generation) = map(int, row[:17])
            if attempt:
                oracle.recruit(t, bool(promote))
            oracle.step(t, wanted, bool(matched), age_bank, gap)
            assert (chosen, allocated) == (oracle.chosen, sum(s.active for s in oracle.slots)), (label, t)
            assert [deaths, evictions, boosts] == oracle.totals, (label, t)
            assert (kind, event_tick, event_slot, event_generation) == oracle.event, (label, t)
            slots = row[17:].reshape(5, 10)
            active, frozen = slots[:, :2].T.astype(bool)
            generation = slots[:, 2].astype(np.int64)
            increments = generation - previous_generation
            for g in np.flatnonzero(~active & (increments > 0)):
                retired_frozen = bool(policy == 3 and promote) if increments[g] > 1 else bool(previous_frozen[g])
                native_death_ticks.append((t, int(g), retired_frozen))
            previous_generation, previous_frozen = generation, frozen
            for b, actual in zip(oracle.slots, slots, strict=True):
                assert list(actual[:6]) == [b.active, b.frozen, b.generation, b.idle, b.streak, b.evidence], (label, t)
                predicted = [b.stability, b.retrievability(), b.wakeup, b.quality_sum]
                maximum = max(maximum, max(abs(actual[6:] - np.asarray(predicted, dtype=np.float64))))
        assert maximum < 1e-5
        observed_tier = {frozen for _, _, frozen in oracle.death_ticks}
        assert oracle.totals[0] and oracle.totals[1] and (policy == 1 or oracle.totals[2]), label
        assert policy == 1 or observed_tier == {False, True}, label
        assert native_death_ticks == oracle.death_ticks, (label, native_death_ticks, oracle.death_ticks)
        results.append({"policy": label, "ticks": len(cases), "max_absolute_fp32_error": maximum,
                        "active_masks_exact": True, "death_ticks_exact": True, "integers_exact": True,
                        "consolidated_deaths": sum(bool(frozen) for _, _, frozen in oracle.death_ticks),
                        **dict(zip(("natural_deaths", "pressure_evictions", "spacing_boosts"), oracle.totals))})
    return results
