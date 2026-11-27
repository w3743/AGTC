"""Inputs, build and parser for the stand-alone C++20 executable."""
from pathlib import Path
import struct
import subprocess

import numpy as np

from arch_select_v1_tasks import INPUT, OUTPUT

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "arch_select_v1"
FLAGS = ("-std=c++20", "-O3", "-march=native", "-ffp-contract=off", "-Wall", "-Wextra")
SAMPLE = np.dtype([("x", "<f4", INPUT), ("y", "<f4", OUTPUT), ("flags", "<u4")])
RESULT = np.dtype([("y", "<f4", OUTPUT), ("mask", "<u4"), ("ns", "<u8")])
GROWTH = struct.Struct("<14i8f4i")


def build():
    RUN.mkdir(parents=True, exist_ok=True)
    executable = RUN / "arch_select_v1_bench"
    subprocess.run(["g++", *FLAGS, str(HERE / "arch_select_v1_bench.cpp"), "-o", str(executable)],
                   check=True)
    return executable


def stream(path, x, y, score, force=()):
    samples = np.empty(x.reshape(-1, INPUT).shape[0], dtype=SAMPLE)
    samples["x"] = x.reshape(-1, INPUT)
    samples["y"] = y.reshape(-1, OUTPUT)
    samples["flags"] = score.reshape(-1)
    for tick in force:
        samples["flags"][tick] |= 2
    with path.open("wb") as out:
        out.write(struct.pack("<8sI", b"ASTREAM1", len(samples)))
        out.write(samples.tobytes())


def invoke(exe, model, data, output, mode="step", columns=16, lesion=0,
           growth=True, wiring=True, repeats=1):
    subprocess.run([str(exe), str(model), str(data), str(output), mode, str(columns),
                    str(lesion), str(int(growth)), str(int(wiring)), str(repeats)], check=True)
    blob = output.read_bytes()
    count, = struct.unpack_from("<I", blob)
    result = np.frombuffer(blob, dtype=RESULT, count=count, offset=4)
    offset = 4 + count * RESULT.itemsize
    online = np.frombuffer(blob, dtype="<f4", count=OUTPUT * 22, offset=offset).reshape(OUTPUT, 22)
    offset += online.nbytes
    event_count, = struct.unpack_from("<I", blob, offset)
    offset += 4
    events = []
    for _ in range(event_count):
        event = GROWTH.unpack_from(blob, offset)
        events.append(dict(tick=event[0], columns=event[1], parents=event[2:6],
                           sources=np.array(event[6:14]).reshape(4, 2).tolist(),
                           weights=np.array(event[14:22]).reshape(4, 2).tolist(),
                           wiring_ticks=event[22:26]))
        offset += GROWTH.size
    if offset != len(blob):
        raise ValueError("invalid output length")
    return result, online, events

