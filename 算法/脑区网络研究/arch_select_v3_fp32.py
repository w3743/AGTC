"""Independent operation-ordered FP32 reference for the native v3 APIs."""
from pathlib import Path
import struct

import numpy as np

from arch_select_v2_fp32_core import f, lib, linear, softmax, sum32
from arch_select_v3_front import PAYLOAD
from arch_select_v3_model import shapes
from arch_select_v3_native import LEARNED


def checkpoint(path):
    raw = Path(path).read_bytes()
    if struct.unpack_from("<8sI", raw) != (b"ARCHSEL3", 3):
        raise ValueError("invalid reference checkpoint")
    axes = np.frombuffer(raw, "<f4", 1024, 12).reshape(32, 32)
    weights = {}
    offset = 12 + axes.nbytes
    for name, shape in shapes().items():
        weights[name] = np.frombuffer(raw, "<f4", int(np.prod(shape)), offset).reshape(shape)
        offset += weights[name].nbytes
    if offset != len(raw):
        raise ValueError("trailing checkpoint data")
    return axes, weights


def distance(a, b):
    return lib("sqrtf", sum32((a-b)**2))


class Reference:
    def __init__(self, path, columns, live=False, max_groups=3):
        self.axes, self.w = checkpoint(path)
        self.columns, self.live, self.limit = columns, live, max_groups
        self.tick = self.active = self.novel = self.streak = 0
        self.allocated = 1
        self.candidate = -1
        self.previous = None
        self.fault = f(0)
        self.track = np.zeros((2, 2), dtype="f")
        self.estimate = np.zeros(8, dtype="f")
        self.prototypes = np.zeros((3, 8), dtype="f")
        self.frozen_prototypes = self.prototypes.copy()
        self.usage = np.zeros(24, dtype="f")
        self.working = np.zeros((3, 8, 16), dtype="f")
        self.quality = np.full((3, 8), -100, dtype="f")
        self.learned = np.zeros(3, dtype=LEARNED)
        self.learned["precision"] = f(.05)
        self.learned["quality"] = -100
        self.snapshots = self.learned.copy()
        self.freeze = [-1]*3
        self.events = []
        self.threshold = f(2.79) + f(.10)*lib("tanhf", self.w["threshold"][0])

    def sensor(self, raw):
        keep = np.abs(raw)<f(3.25)
        if self.previous is not None:
            keep &= raw != self.previous
        self.previous = raw
        x = np.where(keep, raw, f(0))
        missing = f((~keep).sum())
        keys = linear(self.axes[:8], x)
        key = int(keys.argmax())
        direction = self.axes[key]*keep
        residual = x - (keys[key]/max(f(.2), sum32(direction**2)))*direction
        z = np.concatenate((keys, linear(self.axes[8:], residual)))
        v = z[8:24]
        energy = sum32(v*v)
        peak = v.max()
        concentration = peak/lib("sqrtf", f(.25)+max(f(0), energy-peak*peak))
        quality = f(.35)*peak+f(.91)*concentration+f(.4)*keys[key]-f(.1)*missing
        self.fault += f(.08)*(missing-self.fault)
        risk = f(np.clip((self.fault-f(.15))/f(1.5), 0, 1))
        observation = z[24:26]/(f(.90)-f(.35)*risk)
        self.track += np.array([[.014], [.045]], dtype="f")*np.clip(observation-self.track, f(-1.8), f(1.8))
        context = None
        if self.live:
            ordered = np.empty(16, "f")
            ordered[PAYLOAD] = np.maximum(f(0), v-f(.50))**2 if peak>=f(1.4) else f(0)
            context = np.array([sum32(ordered*np.roll(ordered, lag))/(f(.05)+sum32(ordered**2))
                                for lag in range(1, 9)], "f")
        return x, z, key, quality, risk, context

    def compete(self, context, risk):
        if risk<f(.25):
            rate = f(1)/f(self.tick+1) if self.tick<384 else f(.004)
            self.estimate += rate*(context-self.estimate)
        if self.tick<384:
            self.prototypes[0] = self.estimate
            return False, f(0)
        distances = [distance(self.estimate, p) for p in self.prototypes[:self.allocated]]
        nearest = int(np.argmin(distances))
        best = distances[nearest]
        if risk>=f(.25):
            self.novel = self.streak = 0
            return False, best
        self.novel = self.novel+1 if best>f(.022) else 0
        if self.allocated<self.limit and self.freeze[self.allocated-1]>=0 and self.novel>=100:
            return True, best
        if nearest!=self.active and best<f(.022) and best+f(.006)<distances[self.active]:
            if nearest!=self.candidate:
                self.candidate, self.streak = nearest, 0
            self.streak += 1
            if self.streak>=36:
                self.active, self.streak, self.candidate = nearest, 0, -1
        else:
            self.streak, self.candidate = 0, -1
        if self.freeze[self.active]<0 and nearest==self.active:
            rate = f(.0025) if best<f(.022) else f(.001)
            self.prototypes[self.active] += rate*(self.estimate-self.prototypes[self.active])
        return False, best

    def project(self, x, z, key, lesion):
        g, w = self.active, self.w
        if g:
            start = 16+4*(g-1)
            memory_col, begin, end = start+key%2, start+2, start+4
        else:
            memory_col, begin, end = key, 8, 16 if self.live else self.columns
        routes = linear(w["route"][begin:end], z)
        selected = np.argsort(-routes, kind="stable")[:2]
        weights = softmax(routes[selected])
        ids = [memory_col, *(selected+begin)]
        h = lib("tanhf", linear(w["drive"][ids], z)+w["shift"][ids])
        feature = np.zeros(22, dtype="f")
        if not lesion & (1 << memory_col):
            feature[:16] = linear(w["memory_read"][key], h[0])
        visibility = f(0)
        for k, col in enumerate(ids[1:]):
            if not lesion & (1 << col):
                feature[16:] += weights[k]*linear(w["track_read"][col], h[k+1])
                visibility += weights[k]
        feature = f(.12)*lib("tanhf", feature+linear(w["skip"], x))
        if not self.live and not lesion & (1 << memory_col):
            feature[:16] += self.working[g, key]
        feature[16:20] += visibility*self.track.ravel()
        y = linear(w["head"], feature)+w["bias"]
        if self.live and not lesion & (1 << memory_col):
            y[:16] = f(8)*self.working[g, key]+f(.05)*y[:16]
        y[16:18] += linear(w["track"], feature[16:20])
        if self.live:
            self.usage[ids] += f(1)
        return y, feature, sum(1 << int(col) for col in ids)

    def step(self, raw, target=None, query=False, lesion=0):
        x, z, key, quality, risk, context = self.sensor(raw)
        pending, separation = self.compete(context, risk) if self.live else (False, f(0))
        g = self.active
        state = self.learned[g]
        y, feature, mask = self.project(x, z, key, lesion)
        base = y.copy()
        inputs = np.r_[feature[16:21], f(.10)]
        if self.live:
            y[16:18] += linear(state["readout"], inputs)
        quality += f(.10)*lib("tanhf", linear(self.w["gate"][0], z))
        old = self.quality[g, key]
        coverage = int((state["visits"]>=2).sum())
        boundary = f(1.98) if self.live and coverage>=8 else self.threshold
        cut = f(.85) if old<f(-10) else (f(1)-risk)*boundary+risk*(old+f(.66))
        gate = f(np.clip((quality-cut)*f(4), 0, 1))
        self.quality[g, key] = max(old, quality)
        value = z[8:24]
        unit = value*(f(1)/lib("sqrtf", f(.01)+sum32(value**2)))
        if gate>0:
            if self.live and coverage>=8:
                centers = state["centers"]
                similarity = np.where(state["visits"]>0,
                                      linear(centers, unit)/lib("sqrtf", f(.01)+sum32(centers**2)),
                                      f(-1))
                logits = f(12)*similarity
                second, first = np.sort(similarity)[-2:]
                strength = min(np.clip((first-f(.65))*f(8), f(0), f(1)),
                               np.clip((first-second-f(.08))*f(8), f(0), f(1)))
                gate *= strength
            else:
                logits = linear(self.w["payload"], value)
                if self.live:
                    logits = linear(self.w["head"][:16, :16], softmax(logits))+self.w["bias"][:16]
            self.working[g, key] += gate*(softmax(logits)-self.working[g, key])
        update = self.live and target is not None and self.freeze[g]<0 and risk<=f(.25)
        if update:
            label = int(target[:16].argmax())
            if not query and unit.max()>f(.66) and quality-f(.10)*lib("tanhf", linear(self.w["gate"][0], z))>f(2.15):
                state["visits"][label] += 1
                center = state["centers"][label]
                center += (f(1)/f(state["visits"][label]))*(unit-center)
            observed = np.zeros(16, dtype="f")
            observed[label] = 1
            state["value"][key] += observed-state["value"][key]
            state["seen_keys"] |= np.uint32(1 << key)
            self.working[g, key] += state["value"][key]-self.working[g, key]
            gain = state["precision"]*inputs
            gain *= f(1)/(f(1)+sum32(gain*inputs))
            state["precision"][:] = np.clip(
                (state["precision"]-gain*inputs*state["precision"])/f(.9999), f(.002), f(.08))
            error = np.clip(target[16:18]-y[16:18], f(-1), f(1))
            state["readout"][:] = np.clip(
                state["readout"]+(f(.40)*error[:, None])*gain, f(-.15), f(.15))
            state["credits"] += 1
            if ((state["credits"]>=1200 and (state["visits"]>=2).all() and state["seen_keys"]==255)
                    or state["credits"]>=1800):
                self.freeze[g] = self.tick
                self.snapshots[g] = state
                self.frozen_prototypes[g] = self.prototypes[g]
        columns = self.columns
        if pending:
            new = self.allocated
            self.columns = max(self.columns, 16+4*new)
            parents = np.argsort(-self.usage, kind="stable")[:4].tolist() if columns==24 \
                else np.argsort(-self.usage[:columns], kind="stable")[:4].tolist()
            self.events.append(dict(tick=self.tick, columns=self.columns, group=new,
                                    distance=float(separation), parents=parents, wiring_ticks=[]))
            self.prototypes[new] = self.estimate
            self.active = new
            self.allocated += 1
            self.novel = self.streak = 0
            self.candidate = -1
        self.tick += 1
        return y, base, feature, mask, g, columns, update, key, gate, separation
