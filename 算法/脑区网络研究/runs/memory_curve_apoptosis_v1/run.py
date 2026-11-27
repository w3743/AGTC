"""Build and replay the paired FreeTopo experiment on local WSL2 ARM64."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from array import array
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import platform
import subprocess
import sys
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FT = ROOT / "freetopo_v1"
RAW = HERE / "raw"
BASE = "f8205b782d38ea9a502b6eed46cc303606d789b8"
WEIGHTS = Path("/mnt/c/pinoeer/AGTC/算法/脑区网络研究/freetopo_v1/runs")
FLAGS = ["-std=c++20", "-O3", "-march=native", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]
WRAPS = "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=aligned_alloc,--wrap=posix_memalign"
POLICIES = ("None", "NaiveTTL-Short", "NaiveTTL-Long", "MemoryCurve")


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def build():
    path = command("git", "ls-files", "--full-name", "-z", "freetopo_v1/freetopo_v1_runtime.hpp").rstrip("\0")
    baseline = RAW / "baseline.hpp"
    with baseline.open("wb") as out:
        subprocess.run(("git", "show", f"{BASE}:{path}"), cwd=ROOT, stdout=out, check=True)
    source = (FT / "freetopo_v1_runtime.hpp").read_text().replace(
        "namespace freetopo::v1", "namespace freetopo::no_natural_death")
    for arg in ("1.f", "r"):
        line = f"retire(slot, ApoptosisEventKind::natural_death, {arg});"
        if source.count(line) != 1:
            raise ValueError("counterfactual generation needs the same two retirement call sites")
        source = source.replace(line, f"(void){arg};")
    (RAW / "counterfactual.hpp").write_text(source)

    common = ["g++", *FLAGS, "-I", RAW, HERE / "experiment.cpp"]
    commands = [
        [*common, "-DFREETOPO_ALLOCATOR_ONLY", FT / "freetopo_v1_alloc_bench.cpp", WRAPS, "-o", RAW / "experiment_bench"],
        [*common, '-DFREETOPO_BASELINE_HEADER="baseline.hpp"', "-o", RAW / "baseline_bench"],
        ["g++", *FLAGS, FT / "freetopo_v1_bench.cpp", "-o", RAW / "compat_bench"],
        ["g++", *FLAGS, FT / "freetopo_v1_alloc_bench.cpp", WRAPS, "-o", RAW / "compat_alloc_bench"],
    ]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(subprocess.run, cmd, check=True) for cmd in commands]
        for future in futures:
            future.result()


def run(mode, weights, baseline=False, *args):
    directory = RAW / "baseline" if baseline else RAW
    binary = RAW / ("baseline_bench" if baseline else "experiment_bench")
    with (directory / f"{mode}.json").open("w") as out:
        subprocess.run([binary, mode, weights, directory, *map(str, args)], stdout=out, check=True)


def observe(core):
    freq = Path(f"/sys/devices/system/cpu/cpu{core}/cpufreq")
    paths = [freq / k for k in ("scaling_cur_freq", "cpuinfo_cur_freq", "scaling_governor")]
    paths += sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp"))
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "cpu_sensors": {str(p): p.read_text().strip() for p in paths if p.is_file()},
        "loadavg": Path("/proc/loadavg").read_text().strip(),
    }


def attr(row, field):
    return row[field]["recall"], row[field]["rmse"]


def macro(rows, field):
    return dict(zip(("recall", "rmse"), map(mean, zip(*(attr(r, field) for r in rows), strict=True))))


def paired(rows, get_key, expected):
    groups = {}
    for row in rows:
        groups.setdefault(get_key(row), []).append(row)
    for key, group in groups.items():
        if {r["policy"] for r in group} != set(expected) or len(group) != len(expected):
            raise ValueError(f"missing paired arm for {key}")
        if len({r["lifecycle"]["input_fingerprint"] for r in group}) != 1:
            raise ValueError(f"unpaired observations or feedback for {key}")


def exact_compare(mode, name):
    first, second = RAW / "baseline" / name, RAW / name
    hashes = [sha(first), sha(second)]
    mismatched_bytes = 0
    with first.open("rb") as a, second.open("rb") as b:
        while True:
            ab, bb = a.read(1 << 20), b.read(1 << 20)
            if not ab and not bb:
                break
            mismatched_bytes += abs(len(ab) - len(bb))
            if ab != bb:
                mismatched_bytes += sum(x != y for x, y in zip(ab, bb))
    original = read(RAW / "baseline" / f"{mode}.json")
    current = [r for r in read(RAW / f"{mode}.json") if r["policy"] == "None"]
    a, b = [[(r["result"], r["lifecycle"]["input_fingerprint"]) for r in arm] for arm in (original, current)]
    return {"bit_exact": mismatched_bytes == 0 and a == b, "mismatched_bytes": mismatched_bytes,
            "metrics_and_inputs_equal": a == b, "cases": len(a), "bytes": first.stat().st_size,
            "ticks": sum(r["lifecycle"]["steps"] for r in original), "sha256": hashes}


def summary_a(rows):
    paired(rows, lambda r: (r["seed"], r["tier"]), POLICIES)
    result = []
    for tier in (2, 3):
        for policy in POLICIES:
            cases = [r for r in rows if (r["policy"], r["tier"]) == (policy, tier)]
            first, tour, rare = [], [], []
            for case in cases:
                seen = set()
                for row in case["segments"]:
                    visit = row["visit"]
                    regime = visit["regime"]
                    if row["learning"]:
                        if regime not in seen:
                            first.append(visit)
                            seen.add(regime)
                    else:
                        tour.append(visit)
                        if regime == 1:
                            rare.append(visit)
            result.append({"tier": tier, "policy": policy, "nine_first_acquisition": macro(first, "full"),
                           "tour_first_20pct": macro(tour, "early"), "tour_all_ticks": macro(tour, "full"),
                           "rare_tour_first_20pct": macro(rare, "early"),
                           "mean_slots": mean(r["lifecycle"]["mean_slots"] for r in cases),
                           "totals": {k: sum(r["lifecycle"][k] for r in cases) for k in
                                      ("recruits", "reuses", "natural_deaths", "pressure_evictions", "spacing_boosts")}})
    return result


def summary_b(rows):
    paired(rows, lambda r: (r["fit_seed"], r["stream"]), POLICIES)
    return [{"policy": p, "streams": ("10–12" if fresh else "0–2"),
             "early_return": macro([v["visit"] for r in cells for v in r["result"]["tour"]], "early"),
             "mean_slots": mean(r["lifecycle"]["mean_slots"] for r in cells),
             "final_slots_by_seed": [r["lifecycle"]["final_slots"] for r in cells],
             "pressure_evictions": sum(r["lifecycle"]["pressure_evictions"] for r in cells)}
            for p in POLICIES for fresh in (False, True)
            for cells in [[r for r in rows if r["policy"] == p and (r["stream"] >= 10) == fresh]]]


def summary_c(rows):
    paired(rows, lambda r: (r["protocol"], r["fit_seed"], r["stream"]), ("None", "MemoryCurve"))
    result = []
    for p in ("None", "MemoryCurve"):
        chosen = [r["result"] for r in rows if r["policy"] == p]
        result.append({
            "policy": p,
            "strict_ood": macro([r for r in chosen if r.get("fault", 0)], "full"),
            "adv_i_f3": macro([v["visit"] for r in chosen if r.get("suite") == 1 for v in r["tour"]], "early"),
            "adv_ii_f3": macro([v["visit"] for r in chosen if r.get("suite") == 2 for v in r["tour"]], "early"),
        })
    return result


def timing_summary(core):
    data = read(RAW / "timing.json")
    ns = (50, 95, 99, 100)
    grouped = {}
    with (RAW / "timing.bin").open("rb") as raw:
        for r in data["runs"]:
            if raw.tell() != r["raw_byte_offset"] or not r["matched_workload"]:
                raise ValueError("timing workload or offset mismatch")
            both = array("Q")
            both.fromfile(raw, r["n"] * 2)
            grouped.setdefault((r["columns"], bool(r["learn"]), r["model"] == 5), []).append(both[::2])
        if raw.read(1):
            raise ValueError("unexplained timing samples")

    def quantiles(samples):
        samples = sorted(samples)
        return [samples[(len(samples) * q + 99) // 100 - 1] for q in ns]

    cells = []
    for cols, learn, _ in [k for k in sorted(grouped) if not k[2]]:
        a, b = [[x for batch in grouped[cols, learn, curve] for x in batch] for curve in (False, True)]
        default, curve = quantiles(a), quantiles(b)
        cell = {"columns": cols, "api": "step_and_learn" if learn else "step", "samples_per_arm": len(a),
                "none_ns": default, "curve_ns": curve, "overhead_ns": [y - x for x, y in zip(default, curve)]}
        cells.append(cell)
    assert data["core"] == data["cpu_core_end"] == core
    return {**data, "quantiles": ns, "pooled": cells, "raw_sha256": sha(RAW / "timing.bin"),
            "max_p50_overhead_ns": max(c["overhead_ns"][0] for c in cells),
            "max_p95_overhead_ns": max(c["overhead_ns"][1] for c in cells),
            "max_p99_overhead_ns": max(c["overhead_ns"][2] for c in cells)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--core", type=int, default=5)
    parser.add_argument("--summarize-only", action="store_true", help="Use local raw results from an earlier run")
    args = parser.parse_args()
    release = platform.release()
    if platform.machine() != "aarch64" or "microsoft" not in release.lower():
        raise RuntimeError("Run this experiment inside local WSL2 ARM64")
    RAW.mkdir(exist_ok=True)
    (RAW / "baseline").mkdir(exist_ok=True)
    expected = read(FT / "evidence/delta_header_audit.json")["sha256"]
    inputs = {f"stage0_s{s}_nodelta.ftbin": sha(args.weights / f"stage0_s{s}_nodelta.ftbin") for s in range(3)}
    if any(expected[str(s)][name] != inputs[name] for s, name in enumerate(inputs)):
        raise ValueError("Stage-0 weights differ from the published hashes")
    if not args.summarize_only:
        build()
        jobs = [(mode, False) for mode in ("a", "b", "c", "systems")] + [("b", True), ("c", True)]
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(run, mode, args.weights, base) for mode, base in jobs]
            for future in futures:
                future.result()
        before = observe(args.core)
        run("timing", args.weights, False, args.core)
        save(RAW / "timing_observation.json", {"before": before, "after": observe(args.core)})

    from parity import verify
    a, b, c = (read(RAW / f"{mode}.json") for mode in "abc")
    ts = {**timing_summary(args.core), **read(RAW / "timing_observation.json")}
    d = read(RAW / "systems.json")
    audited = [r["lifecycle"] for r in a + b]
    d.update({
        "allocation_cases": len(audited),
        "allocation_steps": sum(r["steps"] - r["learning_steps"] for r in audited),
        "allocation_step_and_learn": sum(r["learning_steps"] for r in audited),
        "allocation_calls": sum(r["allocation_calls"] for r in audited),
        "death_counterfactual_cases": sum(r["death_jump_cases"] for r in audited),
        "death_jump_bit_mismatches": sum(r["death_jump_bit_mismatches"] for r in audited),
        "max_death_jump": max(r["maximum_death_jump"] for r in audited),
        "none_exact_core": exact_compare("c", "core_exact.bin"),
        "none_exact_routeab": exact_compare("b", "route_exact.bin"),
        "numpy": verify(RAW / "lifecycle.parity.raw"),
    })
    aggregates = {"a": summary_a(a), "b": summary_b(b), "c": summary_c(c)}
    none, curve = aggregates["c"]
    rare = []
    for row in a:
        if row["policy"] != "MemoryCurve":
            continue
        events = row["lifecycle"]["events"]
        original = next(e for e in events if e[3] == 1 and e[5] == "recruit")
        slot, generation = original[1:3]
        end = next((e for e in events if e[1:3] == [slot, generation + 1] and
                    e[5] in ("death", "pressure")), None)
        tour_start = next(v["start"] for v in row["segments"] if not v["learning"])
        boosts = [e for e in events if e[1:3] == [slot, generation] and e[3] == 1 and
                  e[5] == "boost" and e[6] < .2]
        rare.append({"seed": row["seed"], "tier": row["tier"], "original_slot": slot,
                     "generation": generation, "near_threshold_rare_boosts": len(boosts),
                     "active_at_final_tour": end is None or end[0] >= tour_start,
                     "retirement": end[5] if end else None, "retirement_tick": end[0] if end else None})
    aggregates["a_rare_original_generations"] = rare
    gates = {
        "rare_original_survives_final_tour": all(r["active_at_final_tour"] for r in rare),
        "none_bit_exact": d["none_exact_core"]["bit_exact"] and d["none_exact_routeab"]["bit_exact"],
        "memorycurve_core_nonregression": {
            k: curve[k]["recall"] >= none[k]["recall"] and curve[k]["rmse"] <= none[k]["rmse"]
            for k in ("strict_ood", "adv_i_f3", "adv_ii_f3")},
        "memorycurve_published_aggregate_thresholds": (
            curve["strict_ood"]["recall"] >= .88 and curve["strict_ood"]["rmse"] <= .048 and
            curve["adv_i_f3"]["recall"] >= .90 and curve["adv_ii_f3"]["recall"] >= .84),
        "zero_jump_bit_exact": d["death_counterfactual_cases"] > 0 and d["death_jump_bit_mismatches"] == 0,
        "zero_allocations": d["allocation_calls"] == 0,
        "generation_safety": d["tickets_tested"] == d["tickets_rejected"] and d["ticket_corruption_bits"] == 0,
        "pinned_idle": d["pinned_seeds"] == 3 and d["pinned_idle_ticks_per_seed"] > 100000,
        "spacing": all(a == b == 0 and 0 < c < e for a, b, c, e in d["spacing_deltas"]),
        "numpy_lifecycle_parity": all(r["max_absolute_fp32_error"] < 1.e-5 and r["integers_exact"] and
                                      r["active_masks_exact"] and r["death_ticks_exact"] for r in d["numpy"]),
        "timing_overhead_p50_and_p99_at_most_200ns": max(ts["max_p50_overhead_ns"], ts["max_p99_overhead_ns"]) <= 200,
        "timing_overhead_p50_p95_p99_at_most_200ns": max(
            ts["max_p50_overhead_ns"], ts["max_p95_overhead_ns"], ts["max_p99_overhead_ns"]) <= 200,
        "rk3588_pending": True,
    }
    source = [FT / p for p in ("freetopo_v1_runtime.hpp", "freetopo_v1_bench.cpp", "freetopo_v1_alloc_bench.cpp")]
    source += sorted(HERE.glob("*.cpp")) + sorted(HERE.glob("*.hpp")) + sorted(HERE.glob("*.py"))
    source += [ROOT / f"edge_{stem}_v1_{part}.{ext}" for stem in ("adversarial", "scale")
               for part, ext in (("bench", "cpp"), ("world", "hpp"), ("runtime", "hpp"))]
    save(HERE / "manifest.json", {"base_commit": BASE, "compiler_flags": FLAGS, "allocator_linker_flags": WRAPS,
                                 "compiler": command("g++", "--version").splitlines()[0],
                                 "system": platform.platform(), "cpu": command("lscpu"), "python": sys.version,
                                 "numpy": np.__version__, "stage0_sha256": inputs,
                                 "sources_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source},
                                 "exe_sha256": {p.name: sha(p) for p in sorted(RAW.glob("*_bench"))},
                                 "raw_a_sha256": {r["trace"]: sha(RAW / r["trace"]) for r in a}})
    save(HERE / "quality_summary.json", aggregates)
    save(HERE / "lifetime_audit.json", a)
    save(HERE / "transfer_audit.json", {"routeab": b, "core": c})
    save(HERE / "systems_audit.json", d)
    save(HERE / "timing_summary.json", ts)
    save(HERE / "gates.json", gates)


if __name__ == "__main__":
    main()
