"""Fit PredDelta's sensor descriptor on Stage-0 nominal samples."""
import torch
from torch.nn import functional as fn

from arch_select_v2_model import WRITE_SLOPE, descriptor
from arch_select_v2_tasks import generate


def calibrate(model, data, seed, ticks):
    x, y, _, written, key = data
    w = model.w
    heldout = generate(23811 + seed, 192, ticks, anchor=True)

    def fields(frames, targets, write, keys):
        with torch.no_grad():
            _, rate = model.prepare()
            forecast = frames.new_zeros(frames.shape[0], frames.shape[-1])
            surprises = []
            for sample in frames.unbind(1):
                delta = torch.tanh((sample - forecast) / 1.25)
                reliability = torch.sigmoid(w["reliability"] - 2.8 * delta.abs())
                forecast = forecast + rate * (reliability * delta)
                surprises.append(delta)
        features = (frames.flatten(0, 1), torch.stack(surprises, dim=1).flatten(0, 1))
        return (*features, targets[..., :16].argmax(-1).flatten(), write.flatten(), keys.flatten())

    frames, delta, labels, write, key = fields(x, y, written, key)
    sensor = fields(*(torch.as_tensor(field, device="cuda") for field in
                      (heldout.x, heldout.y, heldout.write, heldout.key)))
    with torch.no_grad():
        inputs = frames + w["innovation"] * delta
        for values, truth, first, count in (
            (inputs, key, 0, 8), (inputs[write], labels[write], 8, 16)
        ):
            mask = fn.one_hot(truth, count).float()
            mean = (mask.T @ values) / mask.sum(0)[:, None]
            residual = values - mean[truth]
            covariance = residual.T @ residual / len(residual)
            inverse = torch.linalg.solve(covariance + 0.025 * torch.eye(32, device="cuda"), mean.T).T
            inverse -= inverse.mean(0)
            w["decode"][first:first+count].copy_(inverse)
            w["decode_bias"][first:first+count].zero_()

    names = ("innovation", "decode", "decode_bias", "event", "event_coef")
    opt = torch.optim.Adam([w[name] for name in names], lr=.025, fused=True)
    generator = torch.Generator(device="cuda").manual_seed(31170 + seed)
    for _ in range(380):
        index = torch.randint(len(frames), (4096,), device="cuda", generator=generator)
        a, b, event = descriptor(frames[index], delta[index], w)
        has_write = write[index]
        payload_error = fn.cross_entropy(b, labels[index], reduction="none")
        event_error = fn.binary_cross_entropy_with_logits(event, has_write.float())
        objective = fn.cross_entropy(a, key[index]) + (payload_error * has_write).mean() + event_error
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
    with torch.no_grad():
        frames, delta, labels, write, key = sensor
        a, b, event = descriptor(frames, delta, w)
        # Rare false writes accumulate because there is no per-tick decay.
        cutoff = torch.quantile(event[~write], .9998)
        w["event_threshold"].copy_(cutoff)
        gate = ((event - cutoff) * WRITE_SLOPE).clamp(0, 1)
        result = dict(threshold=cutoff.item(), outside_write_rate=(gate[~write] > 0).float().mean().item(),
                      write_positive=(gate[write] > 0).float().mean().item(),
                      write_gate_mean=gate[write].mean().item(),
                      payload_acc=(b[write].argmax(-1) == labels[write]).float().mean().item(),
                      key_acc=(a.argmax(-1) == key).float().mean().item())
    for name in (*names, "event_threshold"):
        w[name].requires_grad_(False)
    return result
