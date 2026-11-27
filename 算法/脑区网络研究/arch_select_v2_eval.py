"""Evaluate exported checkpoints on the CPU through the stand-alone C++ runner."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
import tempfile

import numpy as np

from arch_select_v1_audit import bootstrap_contrasts, episode_losses, holm, metrics, random_growth
from arch_select_v2_native import (
    CALIBRATION, FLAGS, NO_BINDING, NO_GROWTH, NO_READOUT, NO_SECOND_GROWTH,
    ONE_WAY, RUN, SHARE_CAPACITY, invoke, stream,
)
from arch_select_v2_model import KINDS, NAMES, REF
from arch_select_v2_tasks import BLOCKS, generate
from arch_select_v2_train import experiment_signature, path_for

AGES = (512, 1024)
EPISODES = 96
LIVE_TICKS = sum(block[1] for block in BLOCKS)
CANDIDATES = (3, 0)
HELD_EPISODES = 36
CAL_EPISODES = 10
DRAWS = 4096
BENCH_MODES = ("bench-step", "bench-learn")
LIVE_MODES = ("step", "fixed", "learn")
LIVE_CONTROLS = {
    "shared_learner": ("shared", 0),
    "shared_capacity": ("protected", SHARE_CAPACITY),
    "no_growth": ("protected", NO_GROWTH),
    "no_second_growth": ("protected", NO_SECOND_GROWTH),
    "no_binding": ("protected", NO_BINDING),
    "no_readout": ("protected", NO_READOUT),
    "one_way": ("protected", ONE_WAY),
}


def learning_mode(kind):
    return "protected" if kind in CANDIDATES else "fixed"


def summarize_episode(prediction, process):
    result = metrics(prediction, process.y, process.score, track_from=64)
    match = (prediction[process.anchor_score, :16].argmax(-1)
             == process.y[process.anchor_score, :16].argmax(-1))
    result["anchor"] = float(match.mean())
    result["anchor_n"] = len(match)
    bins = [(2, 8), (9, 32), (33, 128), (129, 511), (512, 1024)]
    hit = prediction[..., :16].argmax(-1) == process.y[..., :16].argmax(-1)
    result["age_bins"] = []
    for low, high in bins:
        score = process.score & (process.age >= low) & (process.age <= high)
        result["age_bins"].append(dict(bounds=[low, high], n=int(score.sum()),
                                       memory=float(hit[score].mean()) if score.any() else None))
    return result, episode_losses(prediction, process.y, process.score), match


def window_metrics(output, target, score):
    scores = metrics(output, target, score)
    if not np.isfinite(scores["event_ap"]):
        scores["event_ap"] = None
    return scores


def windows(output, process):
    offset = 0
    results = {}
    for name, length, *_ in BLOCKS:
        windows_ = {"all": (0, length), "first10": (0, int(length*.1)),
                    "last20": (length-int(length*.2), length)}
        results[name] = {
            tag: window_metrics(output[offset+start:offset+stop], process.y[0, offset+start:offset+stop],
                         process.score[0, offset+start:offset+stop])
            for tag, (start, stop) in windows_.items()
        }
        offset += length
    return results


def change(end, start):
    return {key: end[key]-start[key] if end[key] is not None and start[key] is not None else None
            for key in ("memory", "rmse", "event_ap", "memory_ce")}


def live_deltas(summary):
    acquis = {key: change(summary[key]["last20"], summary[key]["first10"])
              for key in ("rule1", "rule2")}
    retention = {pre: change(summary[post]["last20"], summary[pre]["last20"])
                 for pre, post in (("nominal", "return_nominal"), ("rule1", "return_rule1"))}
    return dict(acquisition=acquis, retention=retention,
                joint_zero_forgetting=all(m["memory"] >= 0 and m["rmse"] <= 0
                                          for m in retention.values()))


def resource_snapshot(cpu):
    labels = {}
    paths = {
        "cpu_khz": Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"),
        "governor": Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor"),
        "loadavg": Path("/proc/loadavg"),
    }
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            paths[f"temp_millicelsius_{(zone/'type').read_text().strip()}"] = zone/"temp"
        except OSError:
            continue
    for key, path in paths.items():
        try:
            labels[key] = path.read_text().strip()
        except OSError:
            labels[key] = None
    return labels


def native_environment():
    available = os.sched_getaffinity(0)
    cpu = min((i for i in available if i >= 2), default=min(available))
    return dict(cpu=cpu, platform=platform.platform(), python=platform.python_version(),
                lscpu=subprocess.check_output(["lscpu"], text=True),
                compiler=subprocess.check_output(["g++", "--version"], text=True),
                flags=list(FLAGS))


def checkpoint(seed, kind):
    return path_for(seed, kind) / "stage0.ftbin"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    partial.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def episode_set(scratch, tag, seed, count, age, ood=False):
    process = generate(seed, count, age + 1, ood=ood, anchor=True)
    if not (np.all(process.anchor_score.sum(axis=1) == 1)
            and np.all(process.score[process.anchor_score] & (process.age[process.anchor_score] == age))):
        raise ValueError(f"invalid exact age-{age} anchor")
    paths = []
    for i in range(count):
        path = scratch / f"{tag}-{i}.bin"
        stream(path, process.x[i], process.y[i], process.score[i],
               feedback=np.zeros_like(process.score[i]))
        paths.append(path)
    return process, paths


def datasets(scratch, seed, ages):
    sets = []
    for age in ages:
        pair = [
            (tag, age, episode_set(scratch, f"{tag}-{age}", 33800+10*seed+age, EPISODES, age, ood))
            for tag, ood in (("nominal", False), ("ood", True))
        ]
        nominal, ood = (item[2][0] for item in pair)
        for key in ("y", "score", "age", "key", "write", "anchor_score"):
            if not np.array_equal(getattr(nominal, key), getattr(ood, key)):
                raise ValueError(f"unmatched age-{age} targets ({key})")
        sets.extend(pair)
    return sets


def predict(exe, seed, kind, dataset, scratch, lesion=0):
    process, paths = dataset
    model = checkpoint(seed, kind)
    columns = 24 if kind in CANDIDATES else 16

    def sample(i):
        result, _, _ = invoke(exe, model, paths[i], scratch / f"result-{i}.bin",
                              columns=columns, lesion=lesion)
        predictions = result["y"]
        if predictions.shape != process.y[i].shape or not np.isfinite(predictions).all():
            raise ValueError(f"invalid native predictions for {seed}/{kind}/{i}")
        return predictions

    with ThreadPoolExecutor(max_workers=6) as pool:
        return np.stack(list(pool.map(sample, range(len(paths)))))


def offline(exe, seed, kinds, sets, scratch, persist):
    scores = {}
    for kind in kinds:
        result = {"nominal": {}, "ood": {}}
        raw = {}
        for tag, age, data in sets:
            prediction = predict(exe, seed, kind, data, scratch)
            summary, losses, anchors = summarize_episode(prediction, data[0])
            result[tag][str(age)] = summary
            raw[f"{tag}_{age}_losses"] = losses
            raw[f"{tag}_{age}_anchors"] = anchors
        scores[NAMES[kind]] = result
        if persist:
            directory = path_for(seed, kind)
            write_json(directory / "offline.json", result)
            np.savez_compressed(directory / "offline_episodes.npz", **raw)
        print(f"P1/P2 seed={seed} {NAMES[kind]} ages={list(result['nominal'])}", flush=True)
    return scores


def smoke(exe):
    training = verify_training_inputs(0, (3, 5))
    with tempfile.TemporaryDirectory(dir=RUN, prefix="arch_select_v2_smoke_") as temporary:
        scratch = Path(temporary)
        sets = datasets(scratch, 0, AGES)
        scores = offline(exe, 0, (3, 5), sets, scratch, persist=False)
    candidate, mamba = (scores[NAMES[kind]] for kind in (3, 5))
    anchor = candidate["nominal"]["512"]["anchor"]
    candidate_rmse = float(np.mean([m["rmse"] for m in candidate["ood"].values()]))
    mamba_rmse = float(np.mean([m["rmse"] for m in mamba["ood"].values()]))
    gates = dict(nominal_512_anchor_at_least_70_percent=anchor >= .7,
                 strict_ood_mean_rmse_below_mamba=candidate_rmse < mamba_rmse)
    payload = dict(passed=all(gates.values()), gates=gates, seed=0, episodes_per_age=EPISODES,
                   training_sha256=training["data_sha256"], training_signature=training["training_signature"],
                   checkpoint_sha256={NAMES[kind]: sha256(checkpoint(0, kind)) for kind in (3, 5)},
                   bench_sha256=sha256(exe), sensor_calibration_sha256=sha256(CALIBRATION),
                   nominal_512_anchor=anchor, strict_ood_mean_rmse=candidate_rmse,
                   mamba_strict_ood_mean_rmse=mamba_rmse, scores=scores)
    write_json(RUN / "smoke.json", payload)
    print(json.dumps({key: value for key, value in payload.items() if key != "scores"}), flush=True)
    return payload["passed"]


def lesions(exe, seed, kind, calibration, holdout, scratch):
    def loss(dataset, mask):
        process = dataset[0]
        out = predict(exe, seed, kind, dataset, scratch, lesion=mask)
        return episode_losses(out, process.y, process.score)

    calibration_base = loss(calibration, 0)
    calibration_delta = np.stack([loss(calibration, 1 << col)-calibration_base for col in range(24)])
    held = {}

    def held_lesions(slow, fast):
        for label, group in (("base", []), ("slow", slow), ("fast", fast)):
            held[label] = loss(holdout, sum(1 << col for col in group))
            yield held[label]

    assessment = bootstrap_contrasts(calibration_delta, held_lesions, 9210+seed)
    np.savez_compressed(path_for(seed, kind) / "lesion_episodes.npz",
                        calibration_base=calibration_base, calibration_delta=calibration_delta, **held)
    return assessment


def save_live(exe, seed, kind, process, live_input, scratch):
    summary, raw = {}, dict(target=process.y[0], score=process.score[0], age=process.age[0])
    directory = path_for(seed, kind)
    arms = {"step": ("step", 0), "fixed": ("fixed", 0), "learn": (learning_mode(kind), 0)}
    if kind in CANDIDATES:
        arms.update(LIVE_CONTROLS)
    for label, (mode, flags) in arms.items():
        if label == "learn" and mode == "fixed":
            summary[label] = summary[mode]
            continue
        result, online, events = invoke(exe, checkpoint(seed, kind), live_input,
                                        scratch / "live_out.bin", mode, interventions=flags)
        if len(result) != LIVE_TICKS or not np.isfinite(result["y"]).all():
            raise ValueError(f"invalid native live predictions for {seed}/{kind}/{mode}")
        blocks = windows(result["y"], process)
        summary[label] = dict(windows=blocks, deltas=live_deltas(blocks), events=events,
                              mode=mode, intervention_flags=flags)
        if mode == "protected":
            older = int(online["groups"]) - 1
            summary[label]["frozen_learner_bit_exact"] = [
                before.tobytes() == after.tobytes()
                for before, after in zip(online["frozen"][:older], online["final"][:older])
            ]
            summary[label]["group_occupancy"] = {}
            start = 0
            for block, length, *_ in BLOCKS:
                group = result["group"][start:start+length]
                summary[label]["group_occupancy"][block] = np.bincount(group, minlength=3).tolist()
                start += length
        raw[label] = result
        for key, value in online.items():
            raw[f"{label}_{key}"] = np.asarray(value)
    if kind in CANDIDATES:
        events = summary["learn"]["events"]
        checks = []
        for event, control in zip(events, ("no_growth", "no_second_growth")):
            tick = event["tick"]
            a, b = raw["learn"][:tick+1], raw[control][:tick+1]
            checks.append(dict(tick=tick, control=control,
                               prefix_bit_exact=all(a[key].tobytes() == b[key].tobytes()
                                                    for key in ("y", "mask", "feature")),
                               birth_tick_max_error=float(np.abs(a["y"][-1]-b["y"][-1]).max())))
        summary["learn"]["birth_continuity"] = checks
    np.savez_compressed(directory / "live.npz", **raw)
    return summary, raw


def verify_training_inputs(seed, kinds):
    records = [read(path_for(seed, kind) / "stage0.json") for kind in kinds]
    if len({(m["data_sha256"], m["steps"], m["batch"], m["ticks"]) for m in records}) != 1:
        raise ValueError(f"seed {seed} uses inconsistent Stage-0 training data or schedules")
    if any(m["training_signature"] != experiment_signature() for m in records):
        raise ValueError(f"seed {seed} has stale Stage-0 training provenance")
    return records[0]


def window_edge(exe, seed, kinds, scratch):
    edge = datasets(scratch, seed, (511,))
    kinds = tuple(kind for kind in (6, REF) if kind in kinds)
    scores = offline(exe, seed, kinds, edge, scratch, persist=False)
    for kind in kinds:
        write_json(path_for(seed, kind) / "window_edge.json", scores[NAMES[kind]])


def full_seed(exe, seed, kinds, offline_only=False):
    training = verify_training_inputs(seed, kinds)
    with tempfile.TemporaryDirectory(dir=RUN, prefix="arch_select_v2_eval_") as temporary:
        scratch = Path(temporary)
        sets = datasets(scratch, seed, AGES)
        offline(exe, seed, kinds, sets, scratch, persist=True)
        if REF in kinds:
            window_edge(exe, seed, kinds, scratch)
        hashes = {f"{tag}_{age}": hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
                  for tag, age, (_, paths) in sets}
        meta = dict(seed=seed, ages=AGES, episodes_per_age=EPISODES, episode_sha256=hashes,
                    training_sha256=training["data_sha256"], training_signature=training["training_signature"],
                    models={NAMES[kind]: sha256(checkpoint(seed, kind)) for kind in kinds},
                    bench_sha256=sha256(exe))
        if not offline_only:
            process = generate(45060+seed, 1, LIVE_TICKS, live=True)
            live_input = scratch / "live.bin"
            stream(live_input, process.x, process.y, process.score)
            calibration = episode_set(scratch, "cal", 64238+seed, CAL_EPISODES, 256)
            holdout = episode_set(scratch, "held", 64285+seed, HELD_EPISODES, 512)
            meta.update(live_sha256=sha256(live_input), sensor_calibration_sha256=sha256(CALIBRATION),
                        calibration=CAL_EPISODES,
                        holdout=HELD_EPISODES, live_blocks=BLOCKS)
            for kind in kinds:
                if kind == REF:
                    continue
                live, raw = save_live(exe, seed, kind, process, live_input, scratch)
                if kind in CANDIDATES:
                    events = live["learn"]["events"]
                    structural = [dict(event, wiring_ticks=[]) for event in events]
                    growth, null = random_growth(raw["learn"]["mask"], structural, 5280+10*seed+kind)
                    np.save(path_for(seed, kind) / "growth_null.npy", null)
                    live["audit"] = dict(growth=growth, lesion=lesions(exe, seed, kind, calibration, holdout, scratch))
                write_json(path_for(seed, kind) / "live.json", live)
                print(f"P3/P4 seed={seed} {NAMES[kind]}", flush=True)
        write_json(RUN / f"evaluation_seed{seed}.json", meta)


def pool_growth(seeds, kinds):
    records = []
    for kind in kinds:
        if kind not in CANDIDATES:
            continue
        audit = [read(path_for(seed, kind) / "live.json")["audit"]["growth"] for seed in seeds]
        actual = np.mean([x["statistic"] for x in audit], axis=0)
        reference = np.mean([np.load(path_for(seed, kind) / "growth_null.npy") for seed in seeds], axis=0)
        p = (1+(reference >= actual).sum(0))/(DRAWS+1)
        records.append(dict(name=NAMES[kind], gini=float(actual[0]), hub=float(actual[1]),
                            identifiable_seeds=sum(x["identifiable"] for x in audit), p_one_sided=p.tolist(),
                            recruitments_by_seed=[x["parent_tags"]//4 for x in audit]))
    corrected = holm(np.ravel([m["p_one_sided"] for m in records])) if records else []
    for i, record in enumerate(records):
        record["holm"] = corrected[i*2:i*2+2].tolist()
    write_json(RUN / "growth_holm.json", dict(draws=DRAWS, statistics=["gini", "hub"],
                                              family_size=2*len(records), seeds=list(seeds), results=records))


def timing(exe, seeds, kinds):
    import resource
    environment = native_environment()
    cpu = environment["cpu"]
    affinity = os.sched_getaffinity(0)
    environment.update(flags=list(FLAGS), timing_clock="CLOCK_MONOTONIC_RAW", timing_repeats=8,
                       binary_sha256=sha256(exe), original_affinity=sorted(affinity))
    write_json(RUN / "environment.json", environment)
    os.sched_setaffinity(0, {cpu})
    try:
        with tempfile.TemporaryDirectory(dir=RUN, prefix="arch_select_v2_timing_") as temporary:
            scratch = Path(temporary)
            live_input = scratch / "live.bin"
            output = scratch / "result.bin"
            for seed in seeds:
                process = generate(45060+seed, 1, LIVE_TICKS, live=True)
                stream(live_input, process.x, process.y, process.score)
                frozen_input = scratch / "frozen.bin"
                stream(frozen_input, process.x, process.y, process.score,
                       feedback=np.zeros_like(process.score))
                kinds_ = list(np.roll(kinds, seed))
                for kind in kinds_:
                    summary, raw = {}, {}
                    modes = BENCH_MODES if not (seed+kind) % 2 else BENCH_MODES[::-1]
                    for mode in modes:
                        snapshots = [resource_snapshot(cpu)]
                        before = resource.getrusage(resource.RUSAGE_CHILDREN)
                        command = mode if mode == "bench-step" else f"bench-{learning_mode(kind)}"
                        input_path = frozen_input if mode == "bench-step" else live_input
                        result, _, events = invoke(exe, checkpoint(seed, kind), input_path, output,
                                                   command, repeats=8)
                        after = resource.getrusage(resource.RUSAGE_CHILDREN)
                        snapshots.append(resource_snapshot(cpu))
                        sample = result["ns"]
                        if len(sample) != 131072 or not np.isfinite(result["y"]).all():
                            raise ValueError(f"invalid timing data for {seed}/{kind}/{mode}")
                        summary[mode] = dict(native_mode=command, n=len(sample), ns=np.quantile(sample, (.5, .95, .99, 1)).tolist(),
                                             events=events, before=snapshots[0], after=snapshots[1],
                                             cumulative_child_peak_rss_kib=after.ru_maxrss,
                                             child_user_s=after.ru_utime-before.ru_utime,
                                             child_system_s=after.ru_stime-before.ru_stime)
                        raw[mode] = sample
                        for field in ("columns", "group"):
                            labels = result[field]
                            summary[mode][f"by_{field}"] = {
                                str(int(label)): dict(n=int((labels == label).sum()),
                                                     p99_ns=float(np.quantile(sample[labels == label], .99)))
                                for label in np.unique(labels)
                            }
                            raw[f"{mode}_{field}"] = labels
                    directory = path_for(seed, kind)
                    write_json(directory / "timing.json", summary)
                    np.savez_compressed(directory / "timing_raw.npz", **raw)
                    print(f"P5 timing seed={seed} {NAMES[kind]}", flush=True)
    finally:
        os.sched_setaffinity(0, affinity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "full", "offline", "timing", "pool", "window"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--kinds", nargs="+", type=int, default=(*KINDS, REF))
    args = parser.parse_args()
    exe = RUN / "arch_select_v2_bench"
    if args.phase == "smoke":
        raise SystemExit(0 if smoke(exe) else 2)
    if args.phase in ("full", "offline", "timing", "window"):
        smoke_path = RUN / "smoke.json"
        gate = read(smoke_path) if smoke_path.is_file() else {}
        if not gate.get("passed"):
            parser.error("the seed-0 smoke gate must pass before main evaluation")
        if sha256(exe) != gate["bench_sha256"] or sha256(CALIBRATION) != gate["sensor_calibration_sha256"]:
            parser.error("native executable or sensory calibration changed; rerun the smoke gate")
        if not all(sha256(checkpoint(0, kind)) == gate["checkpoint_sha256"][NAMES[kind]]
                   for kind in (3, 5)):
            parser.error("seed-0 smoke checkpoint digest changed")
    if args.phase in ("full", "offline"):
        for seed in args.seeds:
            full_seed(exe, seed, args.kinds, offline_only=args.phase == "offline")
    if args.phase in ("full", "pool"):
        pool_growth(args.seeds, args.kinds)
    if args.phase == "timing":
        timing(exe, args.seeds, args.kinds)
    if args.phase == "window":
        with tempfile.TemporaryDirectory(dir=RUN, prefix="arch_select_v2_window_") as temporary:
            for seed in args.seeds:
                verify_training_inputs(seed, (6, REF))
                window_edge(exe, seed, args.kinds, Path(temporary))


if __name__ == "__main__":
    main()
