"""Three-factor salience with same-tick and delayed modulatory pullbacks."""
import torch

import neurograph_model
from neurograph_v2.plasticity import (
    MemoryCurve, PlasticityConfig, SelfOrganizationController as V2Controller,
    measure as measure_v2,
)


@torch.no_grad()
def measure(graph, observations):
    """Return mean exact three-factor salience and measured utility per fixed slot."""
    n = graph.n_max
    cross_targets = {s: [d for d in range(s + 1, n) if graph.is_modulatory(s, d)] for s in range(n)}
    count = 0
    pressure = graph.gain.new_zeros(n + 1)
    salience = graph.gain.new_zeros(n + 1, n + 1)
    utility = torch.zeros_like(salience)
    scale = graph.apical_scale.tanh()
    for inputs, outputs, weights, readout, previous, reset, raw in observations:
        size = weights.shape[0] * weights.shape[1]
        count += size
        gradients = []
        for d, parts in enumerate(inputs):
            if not parts:
                gradients.append(torch.zeros_like(outputs[n]))
                continue
            gradients.append(torch.cat([torch.zeros_like(p) if p.grad is None else p.grad for p in parts], dim=1))
        gradients.append(torch.zeros_like(readout) if readout.grad is None else readout.grad)
        gradients = torch.stack(gradients, dim=2).float()
        pressure += gradients.norm(dim=-1).sum(dim=(0, 1))
        apical_gradients = torch.stack([
            graph._apical_pullback(torch.cat(raw[d], dim=1) if raw[d] and raw[d][0] is not None else None,
                                   gradients[:, :, d], scale[d])
            for d in range(n)
        ], dim=2)
        admission = graph.plan(weights.device)[0]
        for s, y in outputs.items():
            now = gradients * y.detach().unsqueeze(2)
            if s < n:
                delayed = graph._delay(y.detach(), previous[:, s].detach(), reset)
                old = apical_gradients[:, :, :s + 1] * delayed.unsqueeze(2)
                now = torch.cat((old, now[:, :, s + 1:]), dim=2)
                targets = cross_targets[s]
                if targets:
                    now[:, :, targets] = apical_gradients[:, :, targets] * y.detach().unsqueeze(2)
            salience[:, s] += now.norm(dim=-1).sum(dim=(0, 1))
            weighted = now * graph.gain[:, s]
            weighted *= (weights[..., s].detach() * admission[:, s])[..., None]
            utility[:, s] += weighted.norm(dim=-1).sum(dim=(0, 1))
    if count == 0:
        raise RuntimeError("The plasticity observation has no examples")
    unit = pressure[-1].clamp_min(1e-20)
    column_utility = utility[:, :n].sum(0)
    return (salience.div(count).tolist(), pressure[:n].div(count).tolist(),
            (utility / unit).tolist(), (column_utility / unit).tolist())


class SelfOrganizationController(V2Controller):
    def observe_backward(self):
        if not getattr(self.graph, "cross_stream", False):
            return super().observe_backward()
        observations = self.graph.observations
        if observations:
            ticks = sum(sample[3].size(1) for sample in observations)
            self.pending = measure(self.graph, observations), ticks
            observations.clear()
