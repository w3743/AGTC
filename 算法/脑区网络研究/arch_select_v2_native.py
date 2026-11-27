"""Build, stream, and parse the stand-alone C++20 runtime."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from arch_select_v2_tasks import INPUT, OUTPUT

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "arch_select_v2"
FLAGS = ("-std=c++20", "-O3", "-march=native", "-ffp-contract=off", "-Wall", "-Wextra")
SAMPLE = np.dtype([("x", "<f4", INPUT), ("y", "<f4", OUTPUT), ("flags", "<u4")])
RESULT = np.dtype([
    ("y", "<f4", OUTPUT), ("mask", "<u4"), ("ns", "<u8"),
    ("group", "<i4"), ("columns", "<i4"), ("updated", "<u4"), ("key", "<i4"),
    ("confidence", "<f4"), ("distance", "<f4"), ("base", "<f4", OUTPUT),
    ("feature", "<f4", 22),
])
STATE = np.dtype([
    ("weights", "<f4", (OUTPUT, 22)), ("precision", "<f4", 22),
    ("binding", "<f4", (8, 16)), ("visits", "<u4", 8),
])
EVENT = struct.Struct("<3if4i")
CALIBRATION = RUN / "sensor_calibration.ftbin"
NO_BINDING, NO_READOUT, NO_GROWTH, SHARE_CAPACITY, ONE_WAY, NO_SECOND_GROWTH = (1, 2, 4, 8, 16, 32)


def build():
    RUN.mkdir(parents=True, exist_ok=True)
    exe = RUN / "arch_select_v2_bench"
    with tempfile.TemporaryDirectory(dir=RUN) as staging:
        candidate = Path(staging) / exe.name
        subprocess.run(["g++", *FLAGS, str(HERE / "arch_select_v2_bench.cpp"), "-o", str(candidate)],
                       check=True)
        if not CALIBRATION.exists():
            from arch_select_v2_calibration import export, fit

            sensor_maps = Path(staging) / CALIBRATION.name
            export(sensor_maps, fit())
            os.replace(sensor_maps, CALIBRATION)
        os.replace(candidate, exe)
    return exe


def stream(path, x, y, score, feedback=None):
    path = Path(path)
    samples = np.empty(x.reshape(-1, INPUT).shape[0], dtype=SAMPLE)
    samples["x"] = x.reshape(-1, INPUT)
    samples["y"] = y.reshape(-1, OUTPUT)
    samples["flags"] = np.asarray(score, dtype=np.uint32).reshape(-1)
    samples["flags"] |= 2 if feedback is None else (
        np.asarray(feedback, dtype=np.uint32).reshape(-1) << 1
    )
    with path.open("wb") as out:
        out.write(struct.pack("<8sI", b"ASTREAM2", len(samples)))
        out.write(samples.tobytes())


def invoke(exe, model, data, output, mode="step", columns=16, lesion=0, repeats=1,
           config=None, interventions=0, calibration=CALIBRATION):
    config = {} if config is None else config
    threshold = config.get("threshold", .038)
    warmup = config.get("warmup", 1024)
    patience = config.get("patience", 320)
    output = Path(output)
    subprocess.run([str(exe), str(model), str(data), str(output), mode, str(calibration),
                    str(columns), str(lesion), str(interventions), str(repeats),
                    str(threshold), f"{warmup}:{patience}"], check=True)
    blob = output.read_bytes()
    count, = struct.unpack_from("<I", blob)
    result = np.frombuffer(blob, dtype=RESULT, count=count, offset=4)
    offset = 4 + count * RESULT.itemsize
    groups, = struct.unpack_from("<i", blob, offset)
    offset += 4
    final = np.frombuffer(blob, dtype=STATE, count=3, offset=offset)
    offset += final.nbytes
    frozen = np.frombuffer(blob, dtype=STATE, count=3, offset=offset)
    offset += frozen.nbytes
    prototypes = np.frombuffer(blob, dtype="<f4", count=3*8, offset=offset).reshape(3, 8)
    offset += prototypes.nbytes
    fast_weights = np.frombuffer(blob, dtype="<f4", count=24*16*16, offset=offset).reshape(24, 16, 16)
    offset += fast_weights.nbytes
    event_count, = struct.unpack_from("<i", blob, offset)
    offset += 4
    events = []
    for _ in range(event_count):
        tick, size, group, distance, *parents = EVENT.unpack_from(blob, offset)
        events.append(dict(tick=tick, columns=size, group=group, distance=distance, parents=parents))
        offset += EVENT.size
    if offset != len(blob):
        raise ValueError("invalid result length")
    return result, dict(groups=groups, final=final, frozen=frozen, prototypes=prototypes,
                        fast_weights=fast_weights), events




