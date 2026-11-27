"""Smoke the v2 native file protocol, causal update paths and protected births."""
import json
import tempfile

import numpy as np
import torch

from arch_select_v2_model import KINDS, REF, Model, export_ftbin
from arch_select_v2_native import CALIBRATION, NO_GROWTH, NO_SECOND_GROWTH, RUN, build, invoke, stream
from arch_select_v2_parity import compare
from arch_select_v2_tasks import BLOCKS, generate


def check():
    torch.manual_seed(928317)
    exe = build()
    weights = np.frombuffer(CALIBRATION.read_bytes(), "<f4", offset=8).reshape(24, 33)
    report = {}
    with tempfile.TemporaryDirectory(dir=RUN) as temporary:
        root = RUN / temporary
        checkpoint = root / "model.ftbin"
        data = root / "stream.bin"
        output = root / "out.bin"
        short = generate(758, 1, 513, anchor=True)
        for kind in (*KINDS, REF):
            export_ftbin(Model(kind), checkpoint)
            records = report.setdefault(str(kind), {})
            stream(data, short.x, short.y, short.score)
            for mode in ("step", "fixed"):
                result, state, events = invoke(exe, checkpoint, data, output, mode=mode)
                records[mode] = compare(
                    result, state, events, short.x[0], short.y[0], short.score[0],
                    np.ones(513, bool), weights, mode=mode,
                )
            if kind not in (0, 3):
                continue
            live = generate(731, 1, sum(b[1] for b in BLOCKS), live=True)
            stream(data, live.x, live.y, live.score)
            result, state, events = invoke(exe, checkpoint, data, output, mode="protected")
            assert len(events) == 2
            assert np.array_equal(state["final"][:2].view("u1"), state["frozen"][:2].view("u1"))
            allowed = np.array([0xFFFF, 0xF0000, 0xF00000], dtype="u4")
            assert not np.any(result["mask"] & ~allowed[result["group"]])
            assert all(int(mask).bit_count() == 3 for mask in result["mask"])
            records["older_learner_bytes_unchanged"] = True
            records["protected"] = compare(
                result, state, events, live.x[0], live.y[0], live.score[0],
                np.ones(len(result), bool), weights,
            )
            records["births"] = events
            for event, intervention in zip(events, (NO_GROWTH, NO_SECOND_GROWTH)):
                control, _, _ = invoke(
                    exe, checkpoint, data, output, mode="protected", interventions=intervention,
                )
                tick = event["tick"]
                for name in ("y", "mask", "base", "feature", "group", "columns", "updated"):
                    assert result[name][tick].tobytes() == control[name][tick].tobytes(), (kind, tick, name)
                assert result["group"][tick] == event["group"] - 1
                assert result["group"][tick+1] == event["group"]
            records["both_birth_outputs_bit_exact"] = True
            transitions = np.flatnonzero(np.diff(result["group"]) != 0)+1
            assert np.array_equal(result["group"][transitions], [1, 2, 0, 1])
            records["routing_transitions"] = transitions.tolist()
    (RUN / "native_wrapper_smoke.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    check()

