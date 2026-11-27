"""Fixed, causal robust sensor preprocessing shared by Stage-0 models."""
import numpy as np

from arch_select_v3_tasks import MIX

f = np.float32
# Physical axes are supplied by the synthetic sensor calibration. The model gets
# independent anonymous address and payload orderings, shared by both protocols.
ADDRESS = np.array([3, 6, 0, 5, 2, 7, 1, 4])
PAYLOAD = np.array([9, 3, 11, 0, 7, 12, 2, 14, 5, 10, 1, 15, 8, 6, 13, 4])
AXES = np.ascontiguousarray(MIX[np.r_[ADDRESS, PAYLOAD + 8, np.arange(24, 32)]])


def clean(x):
    keep = np.abs(x) < f(3.25)
    keep[:, 1:] &= x[:, 1:] != x[:, :-1]
    return np.where(keep, x, f(0)), keep


def candidate_features(cleaned, keep):
    """Per-frame robust demixing and causal PredCode state for batched training."""
    addresses = cleaned @ AXES[:8].T
    key = addresses.argmax(-1)
    direction = AXES[key] * keep
    key_peak = addresses.max(-1)
    amplitude = key_peak / np.maximum(f(.2), (direction**2).sum(-1))
    # Only the candidate's payload/physical projections consume the residual.
    z = np.concatenate((addresses, (cleaned-amplitude[..., None]*direction) @ AXES[8:].T), axis=-1)
    missing = (~keep).sum(-1).astype("f")
    p = z[..., 8:24]
    peak = p.max(-1)
    concentration = peak / np.sqrt(f(.25) + np.maximum(f(0), (p*p).sum(-1)-peak*peak))
    quality = f(.35)*peak + f(.91)*concentration + f(.40)*key_peak - f(.10)*missing
    fault = np.zeros(len(z), dtype="f")
    slow = np.zeros((len(z), 2), dtype="f")
    fast = slow.copy()
    features = np.empty((*z.shape[:2], 5), dtype="f")
    for t in range(z.shape[1]):
        fault += f(.08) * (missing[:, t] - fault)
        risk = np.clip((fault - f(.15)) / f(1.5), f(0), f(1))
        observation = z[:, t, 24:26] / (f(.90) - f(.35)*risk[:, None])
        slow += f(.014) * (np.clip(observation - slow, f(-1.8), f(1.8)))
        fast += f(.045) * (np.clip(observation - fast, f(-1.8), f(1.8)))
        features[:, t, :2] = slow
        features[:, t, 2:4] = fast
        features[:, t, 4] = risk
    return z, quality, features
