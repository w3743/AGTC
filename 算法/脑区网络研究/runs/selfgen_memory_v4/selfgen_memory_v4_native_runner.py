"""Build and run single-threaded C++ validation on an x86-64 or ARM64 host."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLAGS = ["-std=c++20", "-O3", "-march=native"]
NATIVE = ROOT / "selfgen_memory_v4_artifacts" / "native"


def command(argv, env=None):
    return subprocess.check_output(argv, input="", text=True, encoding="utf-8", errors="replace",
                                   env=env).strip()


def optional_command(argv):
    try:
        return command(argv)
    except (OSError, subprocess.CalledProcessError):
        return None


def optional_path(path):
    file = Path(path)
    return file.read_text().strip() if file.is_file() else None


def sha(path):
    fingerprint = hashlib.sha256()
    with path.open("rb") as src:
        for buf in iter(lambda: src.read(1 << 20), b""):
            fingerprint.update(buf)
    return fingerprint.hexdigest()


def machine(core):
    base = dict(system=platform.platform(), architecture=platform.machine(), processor=platform.processor(),
                logical_cpu_count=os.cpu_count())
    if os.name == "nt":
        sys_report = optional_command(["powershell", "-NoProfile", "-Command",
            "$ProgressPreference='SilentlyContinue'; [Console]::OutputEncoding=[Text.Encoding]::UTF8;"
            "$p=Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,"
            "NumberOfLogicalProcessors,CurrentClockSpeed,MaxClockSpeed,LoadPercentage;"
            "$os=Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,"
            "FreePhysicalMemory; [ordered]@{cpu=$p;memory_kib=$os} | ConvertTo-Json -Compress"])
        base["snapshot"] = json.loads(sys_report) if sys_report else None
        base["cpu_temperature"] = None
    else:
        base.update(lscpu=optional_command(["lscpu"]), loadavg=optional_path("/proc/loadavg"),
                    cpuset=sorted(os.sched_getaffinity(0)),
                    scaling_cur_freq_khz=optional_path(
                        f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_cur_freq"),
                    cpu_temperature=optional_path("/sys/class/thermal/thermal_zone0/temp"))
    return base


def percentiles(data):
    data = sorted(data)
    if not data:
        return None
    result = {"n": len(data)}
    for label, fraction in (("p50", .50), ("p95", .95), ("p99", .99)):
        at = (len(data) - 1) * fraction
        lo = int(at)
        result[label] = data[lo] + (data[min(lo + 1, len(data) - 1)] - data[lo]) * (at - lo)
    return result


def csv_samples(file):
    opener = gzip.open if file.suffix == ".gz" else open
    with opener(file, "rt", encoding="ascii", newline="") as data:
        return list(csv.DictReader(data))


def distributions(rows):
    classified = {name: {phase: [] for phase in ("prefix", "event", "background", "query", "write", "sleep")}
                  for name in ("columns", "mamba")}
    for row in rows:
        group = classified[row["model"]]
        value = float(row["microseconds"])
        if row["step"] == "-1":
            group["query"].append(value)
            continue
        group["prefix"].append(value)
        group["event" if row["event"] == "1" else "background"].append(value)
        if row["write"] != "-1":
            group["write" if row["write"] == "1" else "sleep"].append(value)
    return {model: {phase: percentiles(values) for phase, values in phases.items() if values}
            for model, phases in classified.items()}


def run(args):
    host = NATIVE / args.arch
    host.mkdir(parents=True, exist_ok=True)
    source = ROOT / "selfgen_memory_v4_bench.cpp"
    executable = host / ("selfgen_memory_v4_bench.exe" if os.name == "nt" else "selfgen_memory_v4_bench")
    env = os.environ.copy()
    compiler = str(Path(args.compiler).resolve()) if Path(args.compiler).is_file() else args.compiler
    if os.name == "nt":
        env["PATH"] = str(Path(args.compiler).parent) + os.pathsep + env["PATH"]
    subprocess.run([compiler, *FLAGS, str(source), "-o", str(executable)], check=True, env=env)
    macros = command([compiler, *FLAGS, "-dM", "-E", "-x", "c++", "-"], env=env)
    relevant = ("__AVX", "__FMA", "__ARM_NEON", "__ARM_FEATURE_SVE", "__aarch64__", "__x86_64__")
    before = machine(args.core)
    manifest = json.loads((NATIVE / "selfgen_memory_v4_native_manifest.json").read_text(encoding="utf-8"))
    records, grouped = [], {512: [], 1024: []}
    core_arg = [] if args.core is None else [str(args.core)]
    for seed, entry in manifest.items():
        weight = NATIVE / entry["weights"]
        if sha(weight) != entry["weights_sha256"]:
            raise RuntimeError(f"Invalid native weights digest {weight}")
        for length, info in entry["traces"].items():
            fixture = NATIVE / info["file"]
            if sha(fixture) != info["file_sha256"]:
                raise RuntimeError(f"Invalid native fixture digest {fixture}")
            stem = f"selfgen_memory_v4_{args.arch}_seed{seed}_{length}"
            raw = host / f"{stem}.csv"
            result = subprocess.run([str(executable), str(weight), str(fixture), str(raw),
                                     str(args.repetitions), *core_arg], capture_output=True,
                                    text=True, env=env, check=False)
            (host / f"{stem}_verification.json").write_text(result.stdout, encoding="utf-8")
            if result.returncode:
                raise RuntimeError(f"{stem} exit {result.returncode}\n{result.stdout}\n{result.stderr}")
            verification = json.loads(result.stdout)
            if not verification["pinned"] or verification["end_core"] != verification["core"]:
                raise RuntimeError(f"Failed CPU affinity for {stem}")
            measurements = csv_samples(raw)
            grouped[int(length)].extend(measurements)
            archive = raw.with_suffix(".csv.gz")
            with raw.open("rb") as src, gzip.open(archive, "wb", compresslevel=5) as dest:
                shutil.copyfileobj(src, dest)
            raw.unlink()
            records.append(dict(seed=int(seed), length=int(length), verification=verification,
                                timing=distributions(measurements), raw=archive.name,
                                raw_sha256=sha(archive)))
            print(f"{args.arch} seed={seed} length={length} verified", flush=True)
    record = dict(before=before, after=machine(args.core), flags=FLAGS,
                  gcc=command([compiler, "--version"], env=env),
                  native_macros=[line for line in macros.splitlines() if any(x in line for x in relevant)],
                  source_sha256=sha(source), executable_sha256=sha(executable), records=records,
                  aggregate={length: distributions(rows) for length, rows in grouped.items()})
    (host / "selfgen_memory_v4_native_summary.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True)
    p.add_argument("--compiler", required=True)
    p.add_argument("--core", type=int)
    p.add_argument("--repetitions", type=int, default=24)
    run(p.parse_args())
