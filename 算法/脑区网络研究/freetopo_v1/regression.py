"""Run the integrated benchmark on the local ARM64 N1X WSL2 instance."""

import argparse
from array import array
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
from shutil import which
import subprocess
from statistics import mean


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OLD = ROOT.parent
FLAGS = ("-std=c++20", "-O3", "-march=native", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror")
NAMES = {0: "Adv", 3: "Mamba", 5: "FreeTopo", 7: "RouteAB_v7", 8: "RouteAB_v8"}


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def local_environment():
    cpu = command("lscpu")
    release = platform.release()
    if platform.machine() != "aarch64" or "N1X" not in cpu or "microsoft" not in release.lower():
        raise RuntimeError("The qualification run requires the local ARM64 N1X under WSL2")
    return {"lscpu": cpu, "system": platform.platform(), "compiler": command("g++", "--version")}


def cpu_observation(core):
    sys = Path("/sys")
    readings = {}
    frequency = sys / f"devices/system/cpu/cpu{core}/cpufreq"
    for name in ("scaling_cur_freq", "cpuinfo_cur_freq", "scaling_governor"):
        path = frequency / name
        if path.is_file():
            readings[name] = path.read_text().strip()
    for temp in sorted((sys / "class/thermal").glob("thermal_zone*/temp")):
        readings[str(temp.parent.name)] = {
            "type": temp.with_name("type").read_text().strip(),
            "millidegrees_c": int(temp.read_text().strip()),
        }
    record = {"utc": datetime.now(timezone.utc).isoformat(), "cpu_sensors": readings,
              "loadavg": Path("/proc/loadavg").read_text().strip()}
    if which("nvidia-smi"):
        process = subprocess.run(("nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
                                  "--format=csv,noheader"), capture_output=True, text=True)
        record["gpu_compute"] = {"return_code": process.returncode, "rows": process.stdout.splitlines(),
                                 "error": process.stderr.strip()}
    return record


def inputs(reference):
    expected = load(OLD / "runs/edge_adversarial_v1/provenance_manifest.json")["scale_checkpoints"]
    paths = [reference / f"stage0_s{s}_m{m}.bin" for s in range(3) for m in (0, 3)]
    hashes = {}
    for path in paths:
        actual = digest(path)
        if actual != expected[path.name]:
            raise RuntimeError(f"Historical checkpoint digest mismatch for {path}")
        hashes[str(path)] = actual
    for seed in range(3):
        original = RUNS / f"stage0_s{seed}.ftbin"
        path = RUNS / f"stage0_s{seed}_nodelta.ftbin"
        base = original.read_bytes()
        variant = path.read_bytes()
        if base[20:24] != bytes((1, 0, 0, 0)) or variant != base[:20] + bytes(4) + base[24:]:
            raise RuntimeError(f"No-delta checkpoint differs beyond the Delta flag: {path}")
        hashes[str(original)] = sha256(base).hexdigest()
        hashes[str(path)] = sha256(variant).hexdigest()
    return hashes


def label(row):
    if row.get("reference"):
        return "Scale"
    name = NAMES[row["model"]]
    return name + {0: "", 1: "_fast_lesion", 2: "_slow_lesion"}[row.get("lesion", 0)]


def metric(rows, field):
    return {k: mean(row[field][k] for row in rows) for k in ("recall", "rmse")}


def summarize_quality(quality):
    groups = defaultdict(list)
    for row in quality:
        groups[label(row), row["fault"]].append(row)
    return [{"arm": arm, "fault": fault, "seeds": len(rows), "full": metric(rows, "full"),
             **({"in_fault": metric(rows, "in_fault")} if fault else {})}
            for (arm, fault), rows in sorted(groups.items())]


def visit(row):
    nested = row.get("visit")
    return nested if isinstance(nested, dict) else row


def summarize_lifetime(lifetime):
    groups = defaultdict(list)
    paired = defaultdict(list)
    for row in lifetime:
        groups[label(row), row["suite"], row["tier"], row["router"]].append(row)
        if row["router"] == 0:
            paired[row["seed"], row["suite"], row["tier"]].append(row["feedback"])
    identity_fields = ("mask", "fingerprint", "ticks", "queries", "physical", "labels", "outliers",
                       "flips", "delivered_physical", "delivered_labels")
    for feedback in paired.values():
        if len(feedback) != 3 or any(len({entry[k] for entry in feedback}) != 1 for k in identity_fields):
            raise RuntimeError("Lifetime feedback streams are unpaired")
    return [
        {"arm": arm, "suite": suite, "tier": tier, "router": router, "seeds": len(rows),
         "early_return": metric([visit(v) for r in rows for v in r["tour"]], "early"),
         "late_return": metric([visit(v) for r in rows for v in r["tour"]], "late"),
         "groups_by_seed": [len(r["groups"]) for r in rows],
         "mutated_frozen_groups": sum(bool(g["freeze"]) and not g["byte_equal"] for r in rows for g in r["groups"])}
        for (arm, suite, tier, router), rows in sorted(groups.items())
    ]


def route_comparison(path, quality, binaries_root):
    lifetimes = [(5, row) for row in load(path)]
    ood = [(5, row) for row in quality if row["model"] == 5 and row["lesion"] == 0]
    provenance = {}
    if binaries_root:
        for version in (7, 8):
            name = f"diff_routing_v{version}"
            local = binaries_root / name
            manifest = load(OLD / f"runs/{name}/training_summary.json")
            exe = local / f"{name}_bench"
            if digest(exe) != manifest["source_sha256"][exe.name]:
                raise RuntimeError(f"Historical executable digest mismatch for {exe}")
            provenance[str(exe)] = digest(exe)
            for fit in manifest["fits"]:
                if fit["model"] != 5:
                    continue
                seed = fit["seed"]
                weights = local / "raw" / f"stage0_s{seed}_m5.bin"
                if digest(weights) != fit["weight_sha256"]:
                    raise RuntimeError(f"Historical checkpoint digest mismatch for {weights}")
                provenance[str(weights)] = digest(weights)
                for fault in range(4):
                    r = json.loads(command(exe, "ood", weights, str(seed), str(fault), "0", "0", "1"))
                    ood.append((version, r))
                for stream in (seed, seed + 10):
                    r = json.loads(command(exe, "lifetime", weights, str(stream)))
                    lifetimes.append((version, r))
    summary = []
    for arm in sorted({arm for arm, _ in lifetimes}):
        for fresh in (False, True):
            rows = [row for kind, row in lifetimes if kind == arm and (row["seed"] >= 10) == fresh]
            visits = [visit(v) for row in rows for v in row["tour"]]
            summary.append({"arm": NAMES[arm], "fresh": fresh, "seeds": len(rows),
                            "early_return": metric(visits, "early"),
                            "regime4_early_return": metric([v for v in visits if v["regime"] == 4], "early")})
    quality_summary = []
    for arm in sorted({arm for arm, _ in ood}):
        nominal = [row for kind, row in ood if kind == arm and row["fault"] == 0]
        faults = [row for kind, row in ood if kind == arm and row["fault"] != 0]
        quality_summary.append({"arm": NAMES[arm], "nominal": metric(nominal, "full"),
                                "ood_full": metric(faults, "full"),
                                "ood_nonvisual_queries": metric(faults, "nonvisual")})
    return {"ood_summary": quality_summary, "lifetime_summary": summary,
            "ood_details": [{"arm": NAMES[arm], "row": row} for arm, row in ood],
            "lifetime_details": [{"arm": NAMES[arm], "row": row} for arm, row in lifetimes],
            "historical_inputs_sha256": provenance}


def stats(values):
    values.sort()
    return [values[(len(values) * p + 99) // 100 - 1] for p in (50, 95, 99, 100)]


def summarize_timing(cells, samples):
    groups = defaultdict(list)
    for row in cells:
        groups[row["model"], row["capacity"], row["learn"]].append(row)
    cells_report = []
    with samples.open("rb") as raw:
        for (model, capacity, learn), rows in sorted(groups.items()):
            full, events, ordinary = [], [], []
            for row in rows:
                raw.seek(row["raw_byte_offset"])
                records = array("Q")
                records.fromfile(raw, row["n"] * 2)
                full.extend(records[::2])
                for ns, flag in zip(records[::2], records[1::2]):
                    (events if flag else ordinary).append(ns)
            combined = stats(full)
            timing = {"arm": NAMES[model], "capacity": capacity, "learn": bool(learn),
                      "n": len(full), "event_n": len(events), "ns": combined,
                      "event_ns": stats(events), "ordinary_ns": stats(ordinary),
                      "runtime_bytes": sorted({r["runtime_bytes"] for r in rows}),
                      "cell_p50_ns": [r["ns"][0] for r in rows],
                      "all_matched": all(r["matched_workload"] for r in rows)}
            if model == 5 and not learn:
                timing["inference_p50_under_4300ns"] = combined[0] <= 4300 and timing["all_matched"]
            cells_report.append(timing)
        expected = sum(row["n"] for row in cells) * 16
        if raw.seek(0, 2) != expected:
            raise RuntimeError("Raw sample length differs from timing manifest")
    return cells_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--samples", type=int, default=16384)
    parser.add_argument("--baseline", type=Path, required=True, help="Local, digest-matched Adv stage-0 checkpoints")
    parser.add_argument("--route-runs", type=Path, help="Local runs directory with v7/v8 weights and executables")
    parser.add_argument("--quality-only", action="store_true")
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    if args.quality_only and args.timing_only:
        parser.error("Choose either quality or timing")
    env = local_environment()
    reference = args.baseline.resolve()
    input_hashes = inputs(reference)
    exe = RUNS / "freetopo_v1_bench"
    source = ROOT / "freetopo_v1_bench.cpp"
    build = exe.with_suffix(".next")
    subprocess.run(("g++", *FLAGS, source, "-o", build), check=True)
    build.replace(exe)
    source_files = [ROOT / "regression.py", ROOT / "freetopo_v1_runtime.hpp", source, *(
        OLD / f"{stem}{suffix}" for stem, suffix in (
            ("edge_adversarial_v1_bench", ".cpp"), ("edge_adversarial_v1_runtime", ".hpp"),
            ("edge_adversarial_v1_world", ".hpp"), ("edge_scale_v1_bench", ".cpp"),
            ("edge_scale_v1_runtime", ".hpp"), ("edge_scale_v1_world", ".hpp")))]
    record = {"environment": env, "git_head": command("git", "rev-parse", "HEAD"),
              "flags": FLAGS, "executable_sha256": digest(exe),
              "source_sha256": {p.name: digest(p) for p in source_files}, "inputs_sha256": input_hashes}
    if not args.timing_only:
        for mode in ("quality", "lifetime", "route-protocol"):
            subprocess.run((exe, mode, RUNS, reference, RUNS / f"{mode}.json"), check=True)
        quality = load(RUNS / "quality.json")
        save(RUNS / "quality_summary.json", {
            **record, "ood": summarize_quality(quality),
            "adv_lifetime": summarize_lifetime(load(RUNS / "lifetime.json")),
            "route_protocol": route_comparison(RUNS / "route-protocol.json", quality, args.route_runs)})
    if not args.quality_only:
        detail = RUNS / "timing_cells.json"
        raw = RUNS / "timing_samples.bin"
        before = cpu_observation(args.core)
        subprocess.run((exe, "bench", RUNS, reference, detail, raw, str(args.core), str(args.repeats),
                        str(args.samples)), check=True)
        after = cpu_observation(args.core)
        observed = load(detail)
        save(RUNS / "timing_summary.json", {**record, "before": before, "after": after, **observed,
                                          "raw_sha256": digest(raw), "quantiles": [50, 95, 99, 100],
                                          "pooled": summarize_timing(observed["runs"], raw)})


if __name__ == "__main__":
    main()
