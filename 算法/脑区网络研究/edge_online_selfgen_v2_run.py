"""Run frozen and plastic C++20 binaries. Python only starts processes and records metadata."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time


def capture(command):
    proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    return dict(exit_code=proc.returncode, output=proc.stdout.decode(errors="replace").replace("\x00", "").strip())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--bench", required=True)
    p.add_argument("--platform", choices=("arm", "x86"), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--kinds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--eval-episodes", type=int, default=192)
    p.add_argument("--rate", type=float, default=.10)
    p.add_argument("--stream-salt", type=int, default=64283)
    p.add_argument("--eval-salt", type=int, default=77309)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    a.root.mkdir(exist_ok=True, parents=True)
    arm = a.platform == "arm"
    launch = ["wsl", "--exec"] if arm and os.name == "nt" else []
    root = a.root.as_posix()
    record = {
        "architecture": a.platform,
        "orchestrator": platform.platform(),
        "build_flags": "-std=c++20 -O3 -march=native -ffp-contract=off"
                       + ("" if arm else " -static-libgcc -static-libstdc++"),
        "bench": a.bench,
        "sources_sha256": {str(path): digest(path) for path in
                           map(Path, ("edge_online_selfgen_v2_runtime.hpp", "edge_online_selfgen_v2_world.hpp",
                                      "edge_online_selfgen_v2_learner.hpp", "edge_online_selfgen_v2_bench.cpp"))},
        "bench_sha256": digest(Path(a.bench)),
        "episodes_per_live_block": a.episodes,
        "episodes_per_stage0_cohort": a.eval_episodes,
        "rate": a.rate,
        "stream_salt": a.stream_salt,
        "eval_salt": a.eval_salt,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta = a.root / f"platform_{a.platform}.json"
    previous_weights = {}
    if a.resume and meta.exists():
        prior = json.loads(meta.read_text(encoding="utf-8"))
        settings = ("architecture", "build_flags", "bench_sha256", "sources_sha256",
                    "episodes_per_live_block", "episodes_per_stage0_cohort", "rate", "stream_salt", "eval_salt")
        if any(prior[key] != record[key] for key in settings):
            raise RuntimeError("cannot resume a benchmark with different settings")
        previous_weights = prior.get("weights_sha256", {})
        record["weights_sha256"] = dict(previous_weights)
        record["started_utc"] = prior["started_utc"]
    compiler = ["g++"] if arm else [r"C:\Users\wangj\msys64\ucrt64\bin\g++.EXE"]
    record["compiler"] = capture(launch + compiler + ["--version"])
    if arm:
        record["kernel"] = capture(launch + ["uname", "-a"])
        record["cpu"] = capture(launch + ["lscpu"])
        record["initial_frequency"] = capture(launch + ["cat", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"])
        record["initial_system_load"] = capture(launch + ["cat", "/proc/loadavg"])
        record["initial_thermal"] = capture(launch + ["bash", "-c",
            "for path in /sys/class/thermal/thermal_zone*/temp; do [ ! -r \"$path\" ] || cat \"$path\"; done"])
    else:
        record["cpu"] = capture(["powershell", "-NoProfile", "-Command",
                                 "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,"
                                 "NumberOfLogicalProcessors,CurrentClockSpeed | ConvertTo-Json -Compress"])
        record["initial_gpu"] = capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,"
                                         "memory.total,temperature.gpu,utilization.gpu", "--format=csv,noheader"])
    def run(*args):
        subprocess.run(launch + [a.bench, *map(str, args)], check=True)

    for seed in a.seeds:
        for kind in a.kinds:
            tag = f"s{seed}_m{kind}"
            weights = f"{root}/stage0_seed{seed}_model{kind}.ftbin"
            weight_hash = digest(Path(weights))
            same_checkpoint = previous_weights.get(tag) == weight_hash
            for online in (0, 1):
                result = f"{root}/{a.platform}_live_{tag}_{online}.json"
                path, raw = Path(result), Path(result + ".ns")
                expected = 6 * a.episodes * 576
                complete = (path.is_file() and raw.is_file() and raw.stat().st_size == expected * 8)
                if not (same_checkpoint and complete):
                    run("bench", weights, result, seed, a.episodes, online, a.rate, a.stream_salt)
                print(result, flush=True)
            if a.platform == "x86":
                result = f"{root}/stage0_eval_{tag}.json"
                if not (same_checkpoint and Path(result).is_file()):
                    run("eval", weights, result, seed, a.eval_episodes, a.eval_salt)
                print(result, flush=True)
            record.setdefault("weights_sha256", {})[tag] = weight_hash
            meta.write_text(json.dumps(record, indent=2), encoding="utf-8")
    record["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if arm:
        record["final_frequency"] = capture(launch + ["cat", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"])
        record["final_system_load"] = capture(launch + ["cat", "/proc/loadavg"])
        record["final_thermal"] = capture(launch + ["bash", "-c",
            "for path in /sys/class/thermal/thermal_zone*/temp; do [ ! -r \"$path\" ] || cat \"$path\"; done"])
    else:
        record["final_gpu"] = capture(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu", "--format=csv,noheader"])
    meta.write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
