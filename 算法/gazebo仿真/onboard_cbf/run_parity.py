"""Differential parity test: C++20 fa_cbf_filter.hpp vs Python rollover/stability.py."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rollover.stability import DynamicRolloverCBF, compute_force_angle_margin  # noqa: E402


def main() -> None:
    exe = Path("/tmp/test_fa_cbf_parity")
    src = Path(__file__).resolve().with_name("test_fa_cbf_parity.cpp")
    subprocess.run(
        ["g++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
        check=True,
    )

    # Also verify -ffast-math rejection
    ff_res = subprocess.run(
        ["g++", "-O3", "-ffast-math", "-std=c++20", str(src), "-o", "/tmp/test_fa_cbf_ff"],
        capture_output=True,
        text=True,
    )
    assert ff_res.returncode != 0, "Expected -ffast-math to be rejected at compile time"

    rng = np.random.default_rng(2026)
    n_samples = 10000
    inputs = np.zeros((n_samples, 89), dtype=np.float64)
    inputs[:, 0] = rng.uniform(-1.5, 3.0, size=n_samples)  # v_des
    inputs[:, 1] = rng.uniform(-3.0, 3.0, size=n_samples)  # omega_des
    inputs[:, 2] = rng.uniform(-1.1, 1.1, size=n_samples)  # roll
    inputs[:, 3] = rng.uniform(-1.1, 1.1, size=n_samples)  # pitch
    inputs[:, 4:7] = rng.uniform(-2.5, 2.5, size=(n_samples, 3))  # wx, wy, wz
    inputs[:, 7] = rng.uniform(-1.2, 2.8, size=n_samples)  # v_curr
    inputs[:, 8:] = rng.normal(0.0, 0.12, size=(n_samples, 81))  # 9x9 patch

    # Inject NaN / Inf edge cases on first 5 samples
    inputs[0, 0] = float("nan")
    inputs[1, 2] = float("inf")
    inputs[2, 5] = float("-inf")
    inputs[3, 20] = float("nan")  # NaN inside patch
    inputs[4, 2] = 0.50  # critical roll > 24 deg

    proc = subprocess.run(
        [str(exe)],
        input=inputs.tobytes(),
        capture_output=True,
        check=True,
    )
    cpp_out = np.frombuffer(proc.stdout, dtype=np.float64).reshape(n_samples, 4)

    cbf = DynamicRolloverCBF()
    py_out = np.zeros((n_samples, 4), dtype=np.float64)
    for i in range(n_samples):
        r = inputs[i]
        fa = compute_force_angle_margin(r[2], r[3], 0.0, r[0] * r[1], 0.0)
        v_s, w_s, intv = cbf.filter(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8:].reshape(9, 9))
        py_out[i] = [fa.theta_fa_deg, v_s, w_s, 1.0 if intv else 0.0]

    max_err_fa = float(np.max(np.abs(cpp_out[:, 0] - py_out[:, 0])))
    max_err_v = float(np.max(np.abs(cpp_out[:, 1] - py_out[:, 1])))
    max_err_w = float(np.max(np.abs(cpp_out[:, 2] - py_out[:, 2])))
    intv_mismatch = int(np.sum(cpp_out[:, 3] != py_out[:, 3]))

    report = {
        "samples": n_samples,
        "fast_math_rejected": True,
        "max_abs_err_theta_fa_deg": max_err_fa,
        "max_abs_err_v_safe": max_err_v,
        "max_abs_err_omega_safe": max_err_w,
        "intervened_mismatch_count": intv_mismatch,
        "nan_guards_passed": bool(
            np.all(cpp_out[:3, 1:3] == 0.0) and np.all(cpp_out[:3, 3] == 1.0)
        ),
        "rk3588_board_perf": "TBD (host parity verified only; RK3588 target benchmarking pending)",
    }
    print(json.dumps(report, indent=2))
    assert max_err_fa < 1e-9
    assert max_err_v < 1e-9
    assert max_err_w < 1e-9
    assert intv_mismatch == 0
    assert report["nan_guards_passed"]

    out_json = ROOT / "runs" / "rollover_sota_v1" / "cpp_parity_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
