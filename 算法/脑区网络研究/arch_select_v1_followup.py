"""One/few-shot prequential breakdown and schedule-matched synapse intervention."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from arch_select_v1_audit import metrics
from arch_select_v1_eval import TOTAL_LIVE, live_deltas, windows
from arch_select_v1_model import NAMES
from arch_select_v1_native import RUN, invoke, stream
from arch_select_v1_tasks import BLOCKS, generate
from arch_select_v1_train import path_for, write_json


def few_shot(output, frozen, data):
    label = data.y[0, :, :16].argmax(-1)
    predicted = output[:, :16].argmax(-1)
    fixed = frozen[:, :16].argmax(-1)
    names = ("zero", "one", "two_to_four", "five_to_fifteen", "sixteen_or_more")
    answer = {}
    start = 0
    for name, length, *_ in BLOCKS:
        stop = start+length
        if name in ("rule1", "rule2"):
            history = np.zeros(16, dtype=np.int64)
            group = {label_: [] for label_ in names}
            for t in range(start, stop):
                if not data.score[0, t]:
                    continue
                klass = label[t]
                n = history[klass]
                category = 0 if n == 0 else 1 if n == 1 else 2 if n <= 4 else 3 if n <= 15 else 4
                group[names[category]].append(t)
                history[klass] += 1
            stats = {}
            for key, times in group.items():
                stats[key] = dict(n=len(times), memory=float((predicted[times] == label[times]).mean()) if times else None,
                                  frozen=float((fixed[times] == label[times]).mean()) if times else None)
            one_write = data.score[0, start:stop] & (data.age[0, start:stop] == 2)
            window = slice(start, stop)
            stats["age_two"] = dict(n=int(one_write.sum()),
                                    memory=float((predicted[window][one_write] == label[window][one_write]).mean()),
                                    frozen=float((fixed[window][one_write] == label[window][one_write]).mean()))
            answer[name] = stats
        start = stop
    return answer


def same_schedule(exe, directory, scratch, data):
    result = json.loads((directory/"live.json").read_text())
    events = [e["tick"] for e in result["events"]]
    input_ = scratch/"same_schedule.bin"
    output = scratch/"case.bin"
    stream(input_, data.x, data.y, data.score, force=events)
    model = directory/"stage0.ftbin"
    wired, _, actual = invoke(exe, model, input_, output, "forced")
    bare, _, control = invoke(exe, model, input_, output, "forced", wiring=False)
    assert [e["tick"] for e in actual] == [e["tick"] for e in control] == events
    baseline = np.load(directory/"live.npz")["online_output"]
    assert np.array_equal(wired["y"], baseline), float(np.max(np.abs(wired["y"]-baseline)))
    wired_stats, bare_stats = windows(wired["y"], data), windows(bare["y"], data)
    difference = {name: {key: wired_stats[name]["last20"][key]-bare_stats[name]["last20"][key]
                         for key in ("memory", "rmse", "event_ap")}
                  for name, *_ in BLOCKS}
    return dict(fixed_birth_ticks=events, wired_destinations=sum(
        t >= 0 for e in actual for t in e["wiring_ticks"]),
        final20_wired_minus_bare=difference, wired_delta=live_deltas(wired_stats),
        bare_delta=live_deltas(bare_stats))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=RUN, prefix="arch_select_v1_followup_") as tmp:
        scratch = Path(tmp)
        for seed in args.seeds:
            data = generate(45060+seed, 1, TOTAL_LIVE, live=True)
            for kind in range(len(NAMES)):
                directory = path_for(seed, kind)
                trace = np.load(directory/"live.npz")
                result = dict(shots=few_shot(trace["online_output"], trace["frozen_output"], data))
                if kind == 3:
                    result["wiring"] = same_schedule(RUN/"arch_select_v1_bench", directory, scratch, data)
                write_json(directory/"followup.json", result)


if __name__ == "__main__":
    main()

