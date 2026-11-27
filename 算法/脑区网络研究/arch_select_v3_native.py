"""Build and exercise the batched ARM64 C++20 executable."""
import os
from pathlib import Path
import platform
import struct
import subprocess
import tempfile

import numpy as np

from arch_select_v2_native import EVENT, FLAGS, RESULT, SAMPLE

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "arch_select_v3"
MATCHED_COLUMNS = {0: 20, 3: 20, 4: 16, 5: 16, 6: 16, 7: 16}
LEARNED = np.dtype([("value", "<f4", (8, 16)), ("quality", "<f4", 8),
                    ("centers", "<f4", (16, 16)), ("visits", "<u4", 16),
                    ("readout", "<f4", (2, 6)), ("precision", "<f4", 6),
                    ("credits", "<u4"), ("seen_keys", "<u4")])


def build():
    if platform.machine() != "aarch64":
        raise RuntimeError("the requested ARM64 host is required")
    RUN.mkdir(parents=True, exist_ok=True)
    exe = RUN / "arch_select_v3_bench"
    with tempfile.TemporaryDirectory() as scratch:
        temporary = Path(scratch) / exe.name
        subprocess.run(["g++", *FLAGS, str(HERE / "arch_select_v3_bench.cpp"),
                        "-o", str(temporary)], check=True)
        stage = exe.with_suffix(".partial")
        stage.write_bytes(temporary.read_bytes())
        stage.chmod(0o755)
        os.replace(stage, exe)
    return exe


def stream(path, x, y, score, feedback=False):
    count, ticks, _ = x.shape
    samples = np.empty((count, ticks), dtype=SAMPLE)
    samples["x"] = x
    samples["y"] = y
    samples["flags"] = np.asarray(score, dtype=np.uint32) | (np.asarray(feedback, dtype=np.uint32) << 1)
    with Path(path).open("wb") as output:
        output.write(struct.pack("<8sII", b"ASTREAM3", count, ticks))
        output.write(samples.tobytes())


def invoke(exe, checkpoint, data, output, *, mode="step", columns=16, lesion=0, groups=3):
    output = Path(output)
    subprocess.run([str(exe), str(checkpoint), str(data), str(output), mode, str(columns),
                    str(lesion), str(groups)], check=True)
    blob = output.read_bytes()
    count, ticks = struct.unpack_from("<II", blob)
    result = np.frombuffer(blob, dtype=RESULT, count=count*ticks, offset=8).reshape(count, ticks)
    if not np.isfinite(result["y"]).all():
        raise ValueError("nonfinite native predictions")
    offset = 8 + result.nbytes
    state = {}
    if mode in ("live", "bench-learn"):
        allocated, *freeze = struct.unpack_from("<4i", blob, offset)
        offset += 16
        state = dict(allocated=allocated, freeze=freeze, groups=[], events=[])
        for _ in range(3):
            final, snapshot = np.frombuffer(blob, dtype=LEARNED, count=2, offset=offset)
            offset += 2*LEARNED.itemsize
            proto, frozen = np.frombuffer(blob, dtype="<f4", count=16, offset=offset).reshape(2, 8)
            offset += 2*proto.nbytes
            working = np.frombuffer(blob, dtype="<f4", count=8*16+8, offset=offset)
            offset += working.nbytes
            state["groups"].append(dict(final=final, snapshot=snapshot, prototype=proto,
                                        frozen_prototype=frozen, working=working))
        event_count, = struct.unpack_from("<i", blob, offset)
        offset += 4
        for _ in range(event_count):
            tick, size, group, distance, *parents = EVENT.unpack_from(blob, offset)
            state["events"].append(dict(tick=tick, columns=size, group=group,
                                        distance=distance, parents=parents, wiring_ticks=[]))
            offset += EVENT.size
    if offset != len(blob):
        raise ValueError("invalid native result length")
    return result, state
