"""Batch interface to the canonical native 30 kg closed-loop environment.

The C++ world owns sensor timing, seeded interventions, contact, charging and
vehicle dynamics. Python is used to generate offline supervision and audit the
world. The deployment executable instantiates the same World directly.
"""
import ctypes as C
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "selfgen_vehicle_v7"
D = 52
CASES = {
    "nominal_unseen_256": (256, 0, .12, 0),
    "nominal_unseen_384": (384, 0, .12, 0),
    "glare_nonvisual_384": (384, 1, .18, 0),
    "mud_nonvisual_384": (384, 2, .18, 0),
    "frozen_nonvisual_384": (384, 3, .18, 0),
    "severe_lidar_drop_34pct": (384, 0, .34, 0),
    "swap_cue_a": (384, 0, .12, 1),
    "swap_mid_nonvisual_cue": (384, 0, .12, 2),
    "swap_decoy_charger": (384, 0, .12, 3),
}


def corpus(batch, seed, horizon=384, fault=-1, dropout=-1., edit=0, policy=0):
    lib = C.CDLL(str(RUN / "selfgen_vehicle_v7_world.so"))
    lib.v7_corpus.argtypes = [C.c_int, C.c_uint64, C.c_int, C.c_int, C.c_float,
                             C.c_int, C.c_int, *([C.c_void_p] * 4)]
    lib.v7_corpus.restype = None
    x = np.empty((batch, horizon, D), dtype=np.float32)
    y = np.empty((batch, horizon, 10), dtype=np.float32)
    info = np.empty((batch, 12), dtype=np.int32)
    score = np.empty((batch, 4), dtype=np.float32)
    lib.v7_corpus(batch, seed, horizon, fault, dropout, edit, policy,
                  *(a.ctypes.data for a in (x, y, info, score)))
    return x, y, info, score
