"""Fit the shared sensor maps on nominal training examples only."""
from pathlib import Path
import struct

import numpy as np

from arch_select_v2_tasks import generate

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "arch_select_v2"


def fit(seed=82143, batch=96, ticks=512):
    tr = generate(seed, batch, ticks)
    x = tr.x.reshape(-1, 32).astype("d")
    keys = np.eye(8)[tr.key.reshape(-1)]
    write = tr.write.reshape(-1)
    labels = tr.y.reshape(-1, 19)[write, :16].astype("d")

    def regress(samples, values):
        design = np.column_stack((samples, np.ones(len(samples))))
        return np.linalg.solve(design.T @ design + 32 * np.eye(33), design.T @ values).T

    key = regress(x, keys)
    payload = regress(x[write], labels)
    return np.vstack((key, payload)).astype("<f4")


def export(path, weights):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(struct.pack("<8s", b"ASENSR02"))
        out.write(np.asarray(weights, dtype="<f4").tobytes())


if __name__ == "__main__":
    export(RUN / "sensor_calibration.ftbin", fit())
