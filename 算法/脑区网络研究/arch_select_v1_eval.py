"""Run isolated capability probes and a boundary-free pure-C++ stream."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import tempfile
import time

import numpy as np

from arch_select_v1_audit import bootstrap_contrasts, episode_losses, holm, metrics, random_growth
from arch_select_v1_model import NAMES, Model
from arch_select_v1_native import FLAGS, RUN, invoke, stream
from arch_select_v1_tasks import BLOCKS, generate
from arch_select_v1_tests import parity_gate, reference
from arch_select_v1_train import path_for, write_json

EPISODES = 96
TIMING_REPEATS = 8
LENGTHS = (512, 1024)
MAX_WORKERS = 6
TOTAL_LIVE = sum(b[1] for b in BLOCKS)


def prepare_episode(directory, tag, seed, count, horizon, ood=False):
    process = generate(seed, count, horizon+1, ood=ood, anchor=True)
    paths = []
    for i in range(count):
        path = directory / f"{tag}-{i}.bin"
        stream(path, process.x[i], process.y[i], process.score[i])
        paths.append(path)
    return process, paths


def matrix_native(exe, model, dataset, scratch, columns, lesion=0, workers=MAX_WORKERS):
    process, paths = dataset
    def one(i):
        output = scratch / f"episode-{i}.bin"
        results, *_ = invoke(exe, model, paths[i], output, columns=columns, lesion=lesion)
        return results["y"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, range(len(paths))))
    return np.stack(results)


def summarize_episode(prediction, process):
    result = metrics(prediction, process.y, process.score, track_from=64)
    match = prediction[:, -1, :16].argmax(-1) == process.y[:, -1, :16].argmax(-1)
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


def offline(exe, seed, datasets, scratch, screen=False):
    results = {}
    for kind, name in enumerate(NAMES):
        directory = path_for(seed, kind)
        checkpoint = directory / "stage0.ftbin"
        columns = 24 if kind < 4 else 16
        result = {"nominal": {}, "ood": {}}
        paired = {}
        for corruption, horizon, data in datasets:
            prediction = matrix_native(exe, checkpoint, data, scratch, columns)
            summary, episodes, anchors = summarize_episode(prediction, data[0])
            result[corruption][str(horizon)] = summary
            paired[f"{corruption}_{horizon}_losses"] = episodes
            paired[f"{corruption}_{horizon}_anchors"] = anchors
        if not screen:
            np.savez_compressed(directory / "offline_episodes.npz", **paired)
            write_json(directory / "offline.json", result)
        results[name] = result
        print(seed, name, result["nominal"]["512"]["memory"], flush=True)
    return results


def windows(output, process):
    offset = 0
    results = {}
    for name, length, *_ in BLOCKS:
        windows_ = {"all": (0, length), "first10": (0, int(length*.1)),
                    "last20": (length-int(length*.2), length)}
        results[name] = {
            tag: metrics(output[offset+start:offset+stop], process.y[0, offset+start:offset+stop],
                         process.score[0, offset+start:offset+stop])
            for tag, (start, stop) in windows_.items()
        }
        offset += length
    return results


def change(end, start):
    return dict(memory=end["memory"]-start["memory"], rmse=end["rmse"]-start["rmse"],
                event_ap=end["event_ap"]-start["event_ap"],
                memory_ce=end["memory_ce"]-start["memory_ce"])


def live_deltas(summary):
    acquis = {key: change(summary[key]["last20"], summary[key]["first10"])
              for key in ("rule1", "rule2")}
    retention = {pre: change(summary[post]["last20"], summary[pre]["last20"])
                 for pre, post in (("nominal", "return_nominal"), ("rule1", "return_rule1"))}
    return dict(acquisition=acquis, retention=retention,
                joint_zero_forgetting=all(m["memory"] >= 0 and m["rmse"] <= 0
                                          for m in retention.values()))


def online_audit(exe, seed, scratch, live, live_input, calibration, holdout):
    for kind, name in enumerate(NAMES):
        directory = path_for(seed, kind)
        model = directory / "stage0.ftbin"
        output = scratch / "live-out.bin"
        result, head, events = invoke(exe, model, live_input, output, "learn")
        frozen, *_ = invoke(exe, model, live_input, output)
        summary = windows(result["y"], live)
        control = windows(frozen["y"], live)
        results = dict(learn=summary, frozen=control, deltas=live_deltas(summary),
                       frozen_deltas=live_deltas(control), events=events)
        traces = {"online_output": result["y"], "frozen_output": frozen["y"],
                  "online_head": head, "active_masks": result["mask"],
                  "target": live.y[0], "score": live.score[0]}
        if kind < 4:
            nogrow, _, _ = invoke(exe, model, live_input, output, "learn", growth=False)
            results["growth_control"] = windows(nogrow["y"], live)
            if kind == 3:
                no_wire, _, no_wire_events = invoke(exe, model, live_input, output, "learn", wiring=False)
                results["wiring_control"] = windows(no_wire["y"], live)
                results["wiring_control_events"] = no_wire_events
                traces["no_wiring_output"] = no_wire["y"]
            null_stats, null = random_growth(result["mask"], events, 5280 + 10*seed + kind)
            np.save(directory / "growth_null.npy", null)
            cal_process = calibration[0]
            held_process = holdout[0]
            base = matrix_native(exe, model, calibration, scratch, 24)
            base = episode_losses(base, cal_process.y, cal_process.score)
            cal = []
            for col in range(24):
                pred = matrix_native(exe, model, calibration, scratch, 24, 1 << col)
                cal.append(episode_losses(pred, cal_process.y, cal_process.score)-base)

            def held_lesions(slow, fast):
                for masks in ([], slow, fast):
                    pred = matrix_native(exe, model, holdout, scratch, 24, sum(1 << c for c in masks))
                    yield episode_losses(pred, held_process.y, held_process.score)

            results["audit"] = dict(growth=null_stats,
                                    lesion=bootstrap_contrasts(np.stack(cal), held_lesions, 9210 + seed))
        np.savez_compressed(directory / "live.npz", **traces)
        write_json(directory / "live.json", results)
        print("live", seed, name, [(e["tick"], e["columns"]) for e in events],
              results["deltas"]["joint_zero_forgetting"], flush=True)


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
    cpu = min(i for i in os.sched_getaffinity(0) if i >= 2)
    return dict(cpu=cpu, platform=platform.platform(), python=platform.python_version(),
                lscpu=subprocess.check_output(["lscpu"], text=True),
                compiler=subprocess.check_output(["g++", "--version"], text=True),
                flags=list(FLAGS))


def run_timing(exe, seeds, environment):
    current_affinity = os.sched_getaffinity(0)
    cpu = environment["cpu"]
    os.sched_setaffinity(0, {cpu})
    try:
        with tempfile.TemporaryDirectory(dir=RUN, prefix="arch_select_v1_timing_") as tmp:
            tmp = Path(tmp)
            for seed in seeds:
                process = generate(45060+seed, 1, TOTAL_LIVE, live=True)
                live_input = tmp / "live.bin"
                output = tmp / "out.bin"
                stream(live_input, process.x, process.y, process.score)
                rotated = np.roll(np.arange(len(NAMES)), seed).tolist()
                for kind in rotated:
                    directory = path_for(seed, kind)
                    model = directory / "stage0.ftbin"
                    results, raw = {}, {}
                    modes = ["bench", "bench-learn"]
                    if (seed+kind) % 2:
                        modes.reverse()
                    for mode in modes:
                        before = resource.getrusage(resource.RUSAGE_CHILDREN)
                        snapshot = resource_snapshot(cpu)
                        records, _, events = invoke(exe, model, live_input, output, mode, repeats=TIMING_REPEATS)
                        after = resource.getrusage(resource.RUSAGE_CHILDREN)
                        ns = records["ns"]
                        measured = np.quantile(ns, (.5, .95, .99, 1)).tolist()
                        assert len(ns) >= 100000 and np.isfinite(records["y"]).all()
                        results[mode] = dict(n=len(ns), ns=measured, events=events, before=snapshot,
                                             after=resource_snapshot(cpu), child_peak_rss_kib=after.ru_maxrss,
                                             child_user_s=after.ru_utime-before.ru_utime,
                                             child_system_s=after.ru_stime-before.ru_stime)
                        raw[mode] = ns
                    write_json(directory / "timing.json", results)
                    np.savez_compressed(directory / "timing_raw.npz", **raw)
                    print("timing", seed, NAMES[kind], results["bench"]["ns"],
                          results["bench-learn"]["ns"], flush=True)
    finally:
        os.sched_setaffinity(0, current_affinity)


def trained_parity(exe, seed):
    import torch
    from arch_select_v1_fp32 import ScalarMamba
    torch.set_num_threads(1)
    models = []
    stock_mamba = None
    for kind in range(len(NAMES)):
        directory = path_for(seed, kind)
        model = Model(kind).eval()
        model.load_state_dict(torch.load(directory / "stage0.pt", map_location="cpu", weights_only=True))
        if kind == 5:
            stock_mamba = model
            model = ScalarMamba(model)
        models.append((model, directory / "stage0.ftbin"))
    with tempfile.TemporaryDirectory(dir=RUN, prefix="arch_select_v1_parity_") as tmp:
        scratch = Path(tmp)
        table = parity_gate(exe, scratch, models=models)
        data = generate(80931, 1, 1650, ood=True)
        path = scratch / "vector_math_stream.bin"
        stream(path, data.x, data.y, data.score)
        stock_table = {}
        for mode in ("step", "forced"):
            native, _, _ = invoke(exe, models[5][1], path, scratch / "vector_math_output.bin", mode)
            stock, _, _ = reference(stock_mamba, data, mode == "forced", ())
            diff = np.abs(stock-native["y"])
            stock_table[mode] = dict(output_max=float(diff.max()), below_1e_5=float((diff < 1e-5).mean()))
        table[NAMES[5]]["stock_torch_cpu"] = stock_table
    write_json(RUN / f"trained_parity_seed{seed}.json", table)


def full_capability(exe, seed):
    with tempfile.TemporaryDirectory(dir=RUN, prefix="arch_select_v1_evaluation_") as tmp:
        scratch = Path(tmp)
        sets = []
        hash_ = hashlib.sha256()
        for h in LENGTHS:
            for ood in (False, True):
                tag = "ood" if ood else "nominal"
                data = prepare_episode(scratch, f"e-{tag}-{h}", 33800+10*seed+h, EPISODES, h, ood)
                for a in (data[0].x, data[0].y, data[0].score):
                    hash_.update(a.tobytes())
                sets.append((tag, h, data))
        offline(exe, seed, sets, scratch)
        live = generate(45060+seed, 1, TOTAL_LIVE, live=True)
        live_input = scratch / "live.bin"
        stream(live_input, live.x, live.y, live.score)
        calibration = prepare_episode(scratch, "cal", 64238+seed, 10, 256)
        holdout = prepare_episode(scratch, "held", 64285+seed, 36, 512)
        online_audit(exe, seed, scratch, live, live_input, calibration, holdout)
        write_json(RUN / f"evaluation_seed{seed}.json",
                   dict(seed=seed, episodes=EPISODES, nominal_ood_sha256=hash_.hexdigest(),
                        live_sha256=hashlib.sha256(live_input.read_bytes()).hexdigest(),
                        episode_horizons=LENGTHS, lesion_calibration=10, lesion_test=36))


def ready(seeds):
    return all((path_for(s, k) / "stage0.json").is_file()
               for s in seeds for k in range(len(NAMES)))


def seed0_screen(exe):
    with tempfile.TemporaryDirectory(dir=RUN, prefix="arch_select_v1_final_screen_") as tmp:
        directory = Path(tmp)
        datasets = [(tag, 512, prepare_episode(directory, tag, 82910, 24, 512, ood))
                    for tag, ood in (("nominal", False), ("ood", True))]
        result = offline(exe, 0, datasets, directory, screen=True)
    write_json(RUN / "seed0_screening.json", result)


def pool_null(seeds):
    raw = []
    ids = []
    for kind in range(4):
        live = [json.loads((path_for(s, kind) / "live.json").read_text()) for s in seeds]
        obs = np.array([x["audit"]["growth"]["statistic"] for x in live]).mean(0)
        null = np.mean([np.load(path_for(s, kind) / "growth_null.npy") for s in seeds], axis=0)
        p = (1 + (null >= obs).sum(0))/(len(null)+1)
        raw.extend(p)
        ids.append(dict(name=NAMES[kind], gini=float(obs[0]), hub=float(obs[1]),
                        identifiable_seeds=sum(x["audit"]["growth"]["identifiable"] for x in live),
                        p_one_sided=p.tolist()))
    corrected = holm(raw)
    for k, output in enumerate(ids):
        output["holm"] = corrected[2*k:2*k+2].tolist()
    write_json(RUN / "growth_holm.json", dict(draws=4096, statistics=["gini", "hub"],
                                              family_size=len(raw), results=ids))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--capability", action="store_true")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--pool-existing", action="store_true")
    parser.add_argument("--wait", action="store_true")
    flags = parser.parse_args()
    exe = RUN / "arch_select_v1_bench"
    if flags.screen:
        while flags.wait and not ready([0]):
            time.sleep(10)
        if not ready([0]):
            raise RuntimeError("seed 0 is not complete")
        seed0_screen(exe)
    for seed in flags.seeds:
        while flags.wait and not ready([seed]):
            time.sleep(10)
        if not ready([seed]):
            raise RuntimeError(f"seed {seed} is not complete")
        if flags.capability:
            full_capability(exe, seed)
        if flags.parity:
            trained_parity(exe, seed)
    if flags.capability or flags.pool_existing:
        pool_null(flags.seeds)
    if flags.timing:
        environment = native_environment()
        write_json(RUN / "environment.json", environment)
        run_timing(exe, flags.seeds, environment)


if __name__ == "__main__":
    main()

