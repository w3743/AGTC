"""Reproduce the R0/R4 affine probes on the six lifetime streams."""
import argparse
import json
import subprocess

import diff_routing_v4_io as io


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained-v4", action="store_true")
    args = parser.parse_args()
    io.require_n1x()
    io.RAW.mkdir(parents=True, exist_ok=True)
    executable = io.RAW / "diagnose"
    source = io.ROOT / "diff_routing_v4_diagnose.cpp"
    flags = io.FLAGS[:-1]
    subprocess.run(["g++", *flags, str(source), "-o", str(executable)], check=True, cwd=io.ROOT)
    kind = 4 if args.trained_v4 else 3
    run = io.RUN.parent / f"diff_routing_v{kind}"
    fits = {(f["seed"], f["model"]): f for f in io.read("training_summary", run)["fits"]}
    rows = []
    for stream in (0, 1, 2, 10, 11, 12):
        seed = stream % 10
        weights = run / "raw" / f"stage0_s{seed}_m{kind}.bin"
        checksum = io.digest(weights)
        assert checksum == fits[seed, kind]["weight_sha256"]
        row = json.loads(subprocess.check_output([str(executable), str(weights), str(stream), str(kind)], text=True))
        rows.append({**row, "checkpoint_sha256": checksum})
    name = "affine_audit_v4_r4.json" if args.trained_v4 else "diagnosis_v3_r4.json"
    io.save(io.RUN / name, {
        "gate_tail": [.05, .95], "drive_derivative_tail": .10, "rows": rows,
        "source_sha256": io.digest(source), "executable_sha256": io.digest(executable),
        "compiler_flags": flags, "model": kind,
    })


if __name__ == "__main__":
    main()
