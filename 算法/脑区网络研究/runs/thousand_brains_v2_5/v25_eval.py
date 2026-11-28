"""Paired evaluator with causal command feedback and exact route accounting."""

import numpy as np
import torch

from v2_eval import Evaluator as V2Evaluator, flight
from v25_forward import FlightRouting


class Evaluator(V2Evaluator):
    def __init__(self, model, curve=None, guard=None):
        super().__init__(model, curve, guard)
        self.support_counts = np.zeros(1 << model.capacity, dtype=np.int64)
        self.support_bits = 1 << np.arange(model.capacity)
        self.focus_counts = np.zeros(4, dtype=np.int64)

    def __call__(self, obs, state, start):
        reset = np.full(len(obs), start, dtype=bool)
        if self.guard is not None:
            obs, reason = self.guard.step(obs, reset)
            self.changed = (reason != 0).sum(-1)
        if self.curve is not None:
            if start:
                self.routing = FlightRouting(self.curve, len(obs))
            obs = self.routing(obs, reset)
        x, cut = torch.from_numpy(obs[:, None]), torch.from_numpy(reset[:, None])
        logits, _, state, routes = self.model(x, cut, state, diagnostics=True)
        self.routes = routes[:, 0].numpy()
        return logits[:, 0].softmax(-1).numpy(), state

    def count_routes(self, live):
        super().count_routes(live)
        masks = (self.routes[live] > 0) @ self.support_bits
        self.support_counts += np.bincount(masks, minlength=len(self.support_counts))
        if self.routing is not None:
            focus = self.routing.focus[live]
            self.focus_counts += np.bincount(focus[focus >= 0], minlength=4)

    def cost(self):
        sampled = np.flatnonzero(self.support_counts)
        support = (sampled[:, None] & self.support_bits) != 0
        shared = self.model.macs(support[:1] * 0)["effective_macs"]
        edges = support @ self.model.mask.sum((1, 2)).numpy()
        ncols = support.sum(-1)
        per_column = (self.model.macs(np.eye(1, self.model.capacity))["effective_macs"]
                      - shared - int(self.model.mask[0].sum()))
        samples = self.support_counts[sampled]
        return dict(effective_macs=float(np.average(shared + ncols * per_column + edges, weights=samples)),
                    routed_columns=float(np.average(ncols, weights=samples)),
                    routed_edges=float(np.average(edges, weights=samples)), ticks=int(samples.sum()),
                    packed_macs=self.model.macs(support[:1])["packed_macs"])


def rollout_cost(task, model, stream, episodes):
    if task != "lunar":
        return None
    evaluator = Evaluator(model)
    result = flight(model, stream, evaluator=evaluator, episodes=episodes)
    return {**evaluator.cost(), "score": result["mean"]}
