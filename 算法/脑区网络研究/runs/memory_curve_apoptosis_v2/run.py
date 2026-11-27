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
HISTORY = HERE.parent / "memory_curve_apoptosis_v1"
BASE = "f8205b782d38ea9a502b6eed46cc303606d789b8"
WEIGHTS = Path("/mnt/c/pinoeer/AGTC/算法/脑区网络研究/freetopo_v1/runs")
FLAGS = ["-std=c++20", "-O3", "-march=native", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]
WRAPS = "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=aligned_alloc,--wrap=posix_memalign"
V1, V2 = "MemoryCurve-v1", "MemoryCurve-v2"
POLICIES = ("None", "NaiveTTL-Short", "NaiveTTL-Long", V2)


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


def historical_pair(before, after, case_key):
    def by_case(rows):
        return {case_key(r): (r["lifecycle"]["input_fingerprint"], r["lifecycle"]["steps"]) for r in rows}

    old = by_case([r for r in before if r["policy"] == "MemoryCurve"])
    new = by_case([r for r in after if r["policy"] == V2])
    if not old or old != new:
        raise ValueError("v1 and v2 stream fingerprints differ")
    return len(new)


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
    paired(rows, lambda r: (r["protocol"], r["fit_seed"], r["stream"]), ("None", V2))
    result = []
    for p in ("None", V2):
        arm = [r for r in rows if r["policy"] == p]
        chosen = [r["result"] for r in arm]
        result.append({
            "policy": p,
            "strict_ood": macro([r for r in chosen if r.get("fault", 0)], "full"),
            "adv_i_f3": macro([v["visit"] for r in chosen if r.get("suite") == 1 for v in r["tour"]], "early"),
            "adv_ii_f3": macro([v["visit"] for r in chosen if r.get("suite") == 2 for v in r["tour"]], "early"),
            "adv_natural_deaths": [sum(r["lifecycle"]["natural_deaths"] for r in arm
                                       if r["result"].get("suite") == suite) for suite in (1, 2)],
            "adv_pressure_evictions": [sum(r["lifecycle"]["pressure_evictions"] for r in arm
                                           if r["result"].get("suite") == suite) for suite in (1, 2)],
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


def lifecycle_a(row, policy):
    events = row["lifecycle"]["events"]
    recruits = {(e[1], e[2]): e for e in events if e[5] == "recruit"}
    original = next(e for e in recruits.values() if e[3] == 1)
    slot, generation = original[1:3]
    end = next((e for e in events if e[1:3] == [slot, generation + 1] and e[5] in ("death", "pressure")), None)
    tour = [v for v in row["segments"] if not v["learning"]]
    tour_start, rare_end = tour[0]["start"], tour[1]["start"]
    boosts = [e for e in events if e[5] == "boost"]
    wrong = [e for e in boosts if recruits[e[1], e[2]][3] != e[3]]
    wrong_obsolete = [e for e in wrong if 2 <= recruits[e[1], e[2]][3] <= 5]
    return {
        "policy": policy, "seed": row["seed"], "tier": row["tier"], "original_slot": slot,
        "generation": generation, "rare_boosts": [e for e in boosts if e[1:3] == [slot, generation] and e[3] == 1],
        "active_at_final_tour": end is None or end[0] >= tour_start,
        "active_through_final_rare_visit": end is None or end[0] >= rare_end,
        "retirement": end[5] if end else None, "retirement_tick": end[0] if end else None,
        "wrong_regime_boosts": wrong,
        "wrong_regime_obsolete_boosts": wrong_obsolete,
        **{k: row["lifecycle"][k] for k in ("natural_deaths", "pressure_evictions", "spacing_boosts")},
    }


def dormancy_pass(rows):
    for seed in range(3):
        once, recalled = [next(r for r in rows if r["seed"] == seed and r["rehearsed"] == arm) for arm in (0, 1)]
        if not (once["gap"] == recalled["gap"] > 120000 and once["death_idle"] == 108001 and
                0 < once["death_r"] < .10 and recalled["pre_dormancy_s"] > once["pre_dormancy_s"] and
                recalled["death_idle"] == 0 and recalled["final_r"] > .10):
            return False
    return all(r["pinned"] and r["lifecycle"]["pressure_evictions"] == 0 for r in rows)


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
        jobs = [(mode, False) for mode in ("a", "b", "c", "systems", "dormancy")] + [("b", True), ("c", True)]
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
    dormancy = read(RAW / "dormancy.json")
    allocation = [r["lifecycle"] for r in a + b]
    audited = [r["lifecycle"] for r in a + b + c + dormancy]
    d.update({
        "allocation_cases": len(allocation),
        "allocation_steps": sum(r["steps"] - r["learning_steps"] for r in allocation),
        "allocation_step_and_learn": sum(r["learning_steps"] for r in allocation),
        "allocation_calls": sum(r["allocation_calls"] for r in allocation),
        "observed_natural_deaths": sum(r["natural_deaths"] for r in audited),
        "death_counterfactual_cases": sum(r["death_jump_cases"] for r in audited),
        "death_jump_bit_mismatches": sum(r["death_jump_bit_mismatches"] for r in audited),
        "max_death_jump": max(r["maximum_death_jump"] for r in audited),
        "v2_death_counterfactual_cases": sum(r["lifecycle"]["death_jump_cases"]
                                            for r in a + b + c + dormancy if r.get("policy", V2) == V2),
        "none_exact_core": exact_compare("c", "core_exact.bin"),
        "none_exact_routeab": exact_compare("b", "route_exact.bin"),
        "numpy": verify(RAW / "lifecycle.parity.raw"),
    })
    old_a = read(HISTORY / "lifetime_audit.json")
    old_transfer = read(HISTORY / "transfer_audit.json")
    old_manifest = read(HISTORY / "manifest.json")
    if old_manifest["stage0_sha256"] != inputs:
        raise ValueError("v1 used different Stage-0 checkpoints")
    key_a = lambda r: (r["seed"], r["tier"])
    key_transfer = lambda r: (r["protocol"], r["fit_seed"], r["stream"])
    historic_inputs = {
        "a": historical_pair(old_a, a, key_a),
        "b": historical_pair(old_transfer["routeab"], b, key_transfer),
        "c": historical_pair(old_transfer["core"], c, key_transfer),
    }
    old_quality = read(HISTORY / "quality_summary.json")
    old = {k: [{**r, "policy": V1} for r in old_quality[k] if r["policy"] == "MemoryCurve"]
           for k in "abc"}
    # Recompute core lifecycle totals with the same aggregation used for v2.
    old_core = [{**r, "policy": V2 if r["policy"] == "MemoryCurve" else r["policy"]}
                for r in old_transfer["core"]]
    old["c"] = [{**summary_c(old_core)[1], "policy": V1}]
    aggregates = {"a": summary_a(a) + old["a"], "b": summary_b(b) + old["b"],
                  "c": summary_c(c) + old["c"]}
    none, curve, _ = aggregates["c"]
    rare = [lifecycle_a(r, V2) for r in a if r["policy"] == V2]
    rare_old = [lifecycle_a(r, V1) for r in old_a if r["policy"] == "MemoryCurve"]
    aggregates["a_lifecycle"] = rare_old + rare
    aggregates["paired_v1_input_fingerprints"] = historic_inputs
    gates = {
        "paired_v1_streams_and_stage0_weights": historic_inputs == {"a": 6, "b": 6, "c": 18},
        "rare_original_survives_final_visit": len(rare) == 6 and all(r["active_through_final_rare_visit"] for r in rare),
        "rare_original_verified_boost": len(rare) == 6 and all(r["rare_boosts"] for r in rare),
        "zero_wrong_regime_obsolete_boosts": all(not r["wrong_regime_obsolete_boosts"] for r in rare),
        "ultra_long_dormancy": dormancy_pass(dormancy),
        "none_bit_exact": d["none_exact_core"]["bit_exact"] and d["none_exact_routeab"]["bit_exact"],
        "strict_ood": curve["strict_ood"]["recall"] >= .88 and curve["strict_ood"]["rmse"] <= .048,
        "adv_i_f3": curve["adv_i_f3"]["recall"] >= .90,
        "adv_ii_f3": curve["adv_ii_f3"]["recall"] >= .84,
        "adv_zero_premature_deaths_and_pressure_evictions": curve["adv_natural_deaths"] == [0, 0] and
            curve["adv_pressure_evictions"] == [0, 0],
        "memorycurve_core_nonregression": {
            k: curve[k]["recall"] >= none[k]["recall"] and curve[k]["rmse"] <= none[k]["rmse"]
            for k in ("strict_ood", "adv_i_f3", "adv_ii_f3")},
        "zero_jump_bit_exact": (d["observed_natural_deaths"] == d["death_counterfactual_cases"] > 0 and
                                d["v2_death_counterfactual_cases"] > 0 and d["death_jump_bit_mismatches"] == 0 and
                                d["max_death_jump"] == 0),
        "zero_allocations": d["allocation_cases"] == 48 and d["allocator_controls"] == 6 and d["allocation_calls"] == 0,
        "generation_safety": d["tickets_tested"] == d["tickets_rejected"] == 12 and d["ticket_corruption_bits"] == 0,
        "pinned_idle": d["pinned_seeds"] == 3 and d["pinned_idle_ticks_per_seed"] > 120000,
        "spacing_zero_continuous_glitch_and_wrong_regime": all(a == b == c == 0 for a, b, c, _, _ in d["spacing_deltas"]),
        "spacing_near_death_greater_than_early": all(0 < early < near for *_, early, near in d["spacing_deltas"]),
        "weighted_pressure_ranking": d["sparse_pressure_consolidation_and_protection_seeds"] == 3,
        "numpy_lifecycle_parity": all(r["max_absolute_fp32_error"] < 1.e-5 and r["integers_exact"] and
                                      r["active_masks_exact"] and r["death_ticks_exact"] for r in d["numpy"]),
        "timing_overhead_p50_and_p99_at_most_200ns": max(ts["max_p50_overhead_ns"], ts["max_p99_overhead_ns"]) <= 200,
        "timing_overhead_p50_p95_p99_at_most_200ns": max(
            ts["max_p50_overhead_ns"], ts["max_p95_overhead_ns"], ts["max_p99_overhead_ns"]) <= 200,
        "rk3588_acceptance": "Pending",
    }
    source = [FT / p for p in ("freetopo_v1_runtime.hpp", "freetopo_v1_bench.cpp", "freetopo_v1_alloc_bench.cpp")]
    source += [HISTORY / "lifetime_fixture.hpp"]
    source += sorted(HERE.glob("*.cpp")) + sorted(HERE.glob("*.hpp")) + sorted(HERE.glob("*.py"))
    source += [ROOT / f"edge_{stem}_v1_{part}.{ext}" for stem in ("adversarial", "scale")
               for part, ext in (("bench", "cpp"), ("world", "hpp"), ("runtime", "hpp"))]
    save(HERE / "manifest.json", {"base_commit": BASE, "compiler_flags": FLAGS, "allocator_linker_flags": WRAPS,
                                 "compiler": command("g++", "--version").splitlines()[0],
                                 "system": platform.platform(), "cpu": command("lscpu"), "python": sys.version,
                                 "numpy": np.__version__, "stage0_sha256": inputs,
                                 "history_commit": "e11f7f4e", "paired_v1_inputs": historic_inputs,
                                 "sources_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source},
                                 "exe_sha256": {p.name: sha(p) for p in sorted(RAW.glob("*_bench"))},
                                 "raw_a_sha256": {r["trace"]: sha(RAW / r["trace"]) for r in a}})
    save(HERE / "quality_summary.json", aggregates)
    save(HERE / "lifetime_audit.json", a)
    save(HERE / "transfer_audit.json", {"routeab": b, "core": c})
    save(HERE / "dormancy_audit.json", dormancy)
    save(HERE / "systems_audit.json", d)
    save(HERE / "timing_summary.json", ts)
    save(HERE / "gates.json", gates)


if __name__ == "__main__":
    main()
