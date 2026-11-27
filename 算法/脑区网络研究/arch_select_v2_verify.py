"""Check native FP32 outputs, routing, learner weights, and exact decay behavior."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from arch_select_v2_fp32_core import Core
from arch_select_v2_model import KINDS, NAMES, REF, Model, export_ftbin
from arch_select_v2_native import CALIBRATION, RUN, build, invoke, stream
from arch_select_v2_parity import compare
from arch_select_v2_tasks import BLOCKS, INPUT, OUTPUT, generate
from arch_select_v2_train import path_for


LIMIT = 1e-5
TICKS = 1650


def absolute_error(actual, expected):
    peak = float(np.abs(actual-expected).max())
    if not np.isfinite(peak) or peak >= LIMIT:
        raise AssertionError(f"FP32 maximum absolute error {peak:.9g} >= {LIMIT}")
    return peak


def core_check(checkpoint, result, online, events, x, protected):
    core = Core(checkpoint)
    expected = result.copy()
    births = {event["tick"]: event["columns"] for event in events}
    for i, sensor in enumerate(x):
        y, feature, mask = core.step(
            sensor, int(result["columns"][i]), int(result["group"][i]), protected)
        expected["base"][i] = y
        expected["feature"][i] = feature
        expected["mask"][i] = mask
        if i in births:
            core.birth_event(births[i])
    np.testing.assert_array_equal(expected["mask"], result["mask"])
    errors = {tag: absolute_error(result[tag], expected[tag]) for tag in ("base", "feature")}
    if core.kind == 3:
        errors["intrinsic_fast_weights"] = absolute_error(online["fast_weights"], core.assoc)
    return expected, errors


def decay_check(exe, scratch):
    model = Model(3).eval()
    with torch.no_grad():
        for weight in model.parameters():
            weight.zero_()
        model.w["event"][0] = 1
        model.w["event_threshold"][0] = .5
        model.w["decode"][8, 1] = 16
        model.w["decode"][9, 1] = -16
        model.w["plasticity"].fill_(1)
    checkpoint = scratch / "decay.ftbin"
    export_ftbin(model, checkpoint)
    x = np.zeros((4098, INPUT), "f")
    x[0, :2] = (4, 1)
    x[-1, :2] = (4, -1)
    y = np.zeros((len(x), OUTPUT), "f")
    score = np.zeros(len(x), bool)
    arrays = {}
    for end in (1, 513, 1025, 4097, 4098):
        stream(scratch / "decay.bin", x[:end], y[:end], score[:end])
        _, state, _ = invoke(exe, checkpoint, scratch / "decay.bin", scratch / "decay_out.bin")
        arrays[end] = state["fast_weights"]
    assert np.any(arrays[1] != 0)
    for end in (513, 1025, 4097):
        assert arrays[1].tobytes() == arrays[end].tobytes()
    # The stable addressed column is present on both writes. The other active
    # columns may change during idle ticks through balancing and inertia.
    recall = arrays[4098][0].sum(-1) * .25
    np.testing.assert_allclose(recall[[0, 1]], [0, 1], atol=1e-5, rtol=0)
    return dict(bit_exact_ticks=[512, 1024, 4096], first_bound_class=0,
                one_tick_overwrite_class=1, overwrite_recall=recall.tolist())


@torch.no_grad()
def attention_check():
    """Compare the vectorized training path with the sequential FP32 cache."""
    torch.manual_seed(662)
    x = torch.randn(2, 256, INPUT)
    differences = {}
    for kind in (6, REF):
        model = Model(kind).eval()
        bulk, _ = model(x)
        state = model.initial(len(x))
        outputs = []
        for sensor in x.unbind(1):
            prediction = model.step(sensor, state, None)
            state = prediction.state
            outputs.append(prediction.output)
        differences[NAMES[kind]] = absolute_error(bulk.numpy(), torch.stack(outputs, 1).numpy())
    return differences


def verify(seed, kinds, exe, scratch, random=False):
    cal = np.frombuffer(CALIBRATION.read_bytes()[8:], "<f4").reshape(24, 33)
    ood = generate(46552+seed, 1, TICKS, ood=True)
    live = generate(99462+seed, 1, sum(length for _, length, *_ in BLOCKS), live=True)
    result = {}
    for kind in kinds:
        if random:
            torch.manual_seed(58537 + seed + kind)
            checkpoint = scratch / f"random-kind{kind}.ftbin"
            export_ftbin(Model(kind).eval(), checkpoint)
        else:
            checkpoint = path_for(seed, kind) / "stage0.ftbin"
        result[NAMES[kind]] = {}
        for mode in ("step", "learn"):
            protected = mode == "learn" and kind in (0, 3)
            adapter_mode = "protected" if protected else ("fixed" if mode == "learn" else "step")
            columns = 24 if mode == "step" and kind in (0, 3) else 16
            process = live if protected else ood
            x, y, score = (field[0] for field in (process.x, process.y, process.score))
            permitted = np.full(len(x), mode == "learn", bool)
            stream(scratch / "input.bin", x, y, score, permitted)
            native, state, events = invoke(exe, checkpoint, scratch / "input.bin", scratch / "output.bin",
                                           mode=adapter_mode, columns=columns)
            expected, core_errors = core_check(checkpoint, native, state, events, x, protected)
            if mode == "step":
                absolute_error(native["y"], expected["base"])
                wrapper_errors = {}
            else:
                wrapper_errors = compare(expected, state, events, x, y, score, permitted, cal,
                                         mode=adapter_mode, columns=columns)
            model_evidence = dict(mode=adapter_mode, ticks=len(x), core=core_errors,
                                  learned=wrapper_errors, growth=events,
                                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            result[NAMES[kind]][mode] = model_evidence
            print(seed, NAMES[kind], mode, len(x), max([*core_errors.values(), *wrapper_errors.values()]),
                  flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--kinds", nargs="+", type=int, default=[*KINDS, REF])
    parser.add_argument("--random", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    exe = build()
    with tempfile.TemporaryDirectory(prefix="arch_select_v2_verify_", dir=RUN) as tmp:
        scratch = Path(tmp)
        decay = decay_check(exe, scratch)
        attention = attention_check()
        for seed in args.seeds:
            models = verify(seed, args.kinds, exe, scratch, random=args.random)
            prefix = "random_parity" if args.random else "trained_parity"
            report = dict(strict_max_absolute_error=LIMIT,
                          native_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                          decay=decay, training_attention_difference=attention, models=models)
            (RUN / f"{prefix}_seed{seed}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
