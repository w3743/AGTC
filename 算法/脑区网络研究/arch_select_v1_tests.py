"""Pre-training gate. Run on the requested native ARM64 compiler, with no trained weights."""
import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as fn

from arch_select_v1_model import COLS, FEATURE, NAMES, ONLINE_RATES, Model, export_ftbin, mac_terms
from arch_select_v1_native import RUN, build, invoke, stream
from arch_select_v1_tasks import BLOCKS, CODES, RHO, generate


def tracking_gate():
    # Give the single-frame comparator clean unmixing AND true sensor gain.
    # Train a polynomial regression on independent rows, with cross terms, and
    # tune a causal alpha-beta filter on those same rows.
    data = generate(19501, 192, 1025, anchor=True)
    observation = data.observation.copy()
    observation[..., 1] /= data.gain
    y = data.y[..., 16:18]
    x1, x2 = observation.transpose(2, 0, 1)
    g = data.gain - 1
    design = np.stack([np.ones_like(g), x1, x2, g, x1*x2, x1*g, x2*g, x1**2, x2**2,
                       x1**3, x2**3, x1**2*x2, x2**2*x1], axis=-1)
    fit = design[:96, 192:].reshape(-1, design.shape[-1])
    weight = np.linalg.lstsq(fit, y[:96, 192:].reshape(-1, 2), rcond=None)[0]
    frame = design[96:, 192:] @ weight
    frame_rmse = np.sqrt(np.mean((frame-y[96:, 192:])**2, axis=(0, 1)))

    def filter_run(alpha, beta, xs):
        estimate = np.zeros_like(xs)
        velocity = np.zeros_like(xs[:, 0])
        for t in range(1, xs.shape[1]):
            prior = estimate[:, t-1] + velocity
            residual = xs[:, t] - prior
            estimate[:, t] = prior + alpha * residual
            velocity = 0.995 * velocity + beta * residual
        return estimate[:, 192:]

    options = [(a, b) for a in (.015, .02, .025, .03, .035, .04, .055, .07)
               for b in (0, .0001, .00025, .0005, .001)]
    fit_rmse = np.stack([np.mean((filter_run(a, b, observation[:96])-y[:96, 192:])**2,
                                axis=(0, 1)) for a, b in options])
    chosen = [options[i] for i in fit_rmse.argmin(axis=0)]
    predictions = np.stack([filter_run(*option, observation[96:])[..., i]
                            for i, option in enumerate(chosen)], axis=-1)
    causal_rmse = np.sqrt(np.mean((predictions-y[96:, 192:])**2, axis=(0, 1)))
    ratio = frame_rmse / causal_rmse
    print("tracking single-frame, causal, ratios", frame_rmse, causal_rmse, ratio, flush=True)
    assert (ratio >= 3).all(), ratio
    return dict(frame=frame_rmse.tolist(), filter=causal_rmse.tolist(), ratio=ratio.tolist(),
                filter_coefficients=chosen)


def task_gate():
    result = {"tracking": tracking_gate()}
    clean = generate(5100, 128, 513, anchor=True)
    bad = generate(5100, 128, 513, anchor=True, ood=True)
    assert np.array_equal(clean.y, bad.y)
    assert np.array_equal(clean.score, bad.score)
    assert not (clean.x == 0).any() and not (bad.x == 0).any()
    assert abs(clean.dropout.mean() - .10) < .003 and not clean.impulse.any()
    assert abs(bad.dropout.mean() - .35) < .003 and abs(bad.impulse.mean() - .05) < .003
    for start in range(0, 480, 120):
        part = bad.x[:, start:start+120]
        frozen = bad.freeze[:, start]
        assert frozen.any()
        assert (part.transpose(0, 2, 1)[frozen] == part[:, :1].transpose(0, 2, 1)[frozen]).all()
    assert np.all(clean.age[:, -1] == 512) and clean.score[:, -1].all()
    assert np.all(generate(7100, 8, 1025, anchor=True).age[:, -1] == 1024)
    assert np.allclose((CODES[1:] * CODES[0]).sum(-1), RHO, atol=1e-6)
    assert np.allclose(np.linalg.norm(CODES, axis=-1), 1, atol=1e-6)

    train_mask, test_mask = clean.score[:64], clean.score[64:]
    train_x, test_x = clean.x[:64][train_mask], clean.x[64:][test_mask]
    train_y, test_y = clean.y[:64][train_mask], clean.y[64:][test_mask]
    # Linear and quadratic current-frame memory decoders see the same query rows.
    pair = np.triu_indices(train_x.shape[-1])
    def frame_design(x):
        return np.column_stack((np.ones(len(x)), x, x[:, pair[0]]*x[:, pair[1]]))
    design = frame_design(train_x)
    ridge = design.T @ design + np.eye(design.shape[-1]) * 2
    weights = np.linalg.solve(ridge, design.T @ train_y[:, :16])
    frame_acc = (np.argmax(frame_design(test_x) @ weights, axis=1) == test_y[:, :16].argmax(1)).mean()
    assert frame_acc < .085, frame_acc
    context = test_y[:, :5].sum(-1)>0
    physical = test_y[:, 16]>.48
    event = test_y[:, 18].astype(bool)
    assert np.array_equal(event, context & physical)
    assert .008 < event.mean() < .13 and .12 < event[physical].mean() < .55
    assert .015 < event[context].mean() < .5
    # Every side of the compound has examples where toggling the other side flips the answer.
    for value in (False, True):
        assert np.sum(physical & (context == value)) > 100
        assert np.sum(context & (physical == value)) > 100
    print("anti-shortcut frame memory, event prevalence", frame_acc, event.mean(), flush=True)
    result.update(memory_frame=float(frame_acc), event_prevalence=float(event.mean()),
                  event_precision_state_only=float(event[physical].mean()),
                  event_precision_context_only=float(event[context].mean()),
                  event_precision_both=1.0, nominal_dropout=float(clean.dropout.mean()),
                  ood_dropout=float(bad.dropout.mean()), ood_impulses=float(bad.impulse.mean()),
                  ood_freeze=float(bad.freeze.mean()))
    return result


def mac_gate():
    ledger = {}
    totals = []
    for kind, name in enumerate(NAMES):
        ledger[name] = {}
        for m in (16, 20, 24) if kind < 4 else (16,):
            terms = mac_terms(kind, m)
            ledger[name][m] = terms
            totals.append(sum(terms.values()))
    # At intermediate ages, C4's edge count can drop from its bound to zero.
    assert all(9500 <= n <= 10500 for n in totals)
    assert (max(totals)-min(totals))/min(totals) <= .05, totals
    return dict(terms=ledger, minimum=min(totals), maximum=max(totals),
                spread=(max(totals)-min(totals))/min(totals))


@torch.inference_mode()
def reference(model, data, online, recruitment):
    state, prepared = model.initial(1), model.prepare()
    columns = 16
    eligibility = torch.zeros(FEATURE)
    adaptive = torch.zeros(19, FEATURE)
    rates = torch.tensor([ONLINE_RATES[0]]*16 + [ONLINE_RATES[1]]*2 + [ONLINE_RATES[2]])
    sources = torch.zeros(COLS, 2, dtype=torch.long)
    strength = torch.zeros(COLS, 2)
    birth = {}
    events = {event["tick"]: event for event in recruitment}
    connections = {}
    for event in recruitment:
        for i, t in enumerate(event["wiring_ticks"]):
            if t >= 0:
                connections.setdefault(t, []).append((event["columns"]-4+i, event["sources"][i], event["weights"][i]))
    outputs, masks = [], []
    xt, yt = torch.from_numpy(data.x[0]), torch.from_numpy(data.y[0])
    for t in range(len(xt)):
        if t in events:
            event = events[t]
            for new in range(columns, event["columns"]):
                birth[new] = t
            columns = event["columns"]
        for destination, src, weight in connections.get(t, ()):
            sources[destination] = torch.tensor(src)
            strength[destination] = torch.tensor(weight)
        visible = columns - sum(t == bor for bor in birth.values())
        bias = torch.tensor([np.log(min(1., (t-birth[m])/192.)) if m in birth else 0.
                             for m in range(visible)], dtype=torch.float32)
        result = model.step(xt[t:t+1], state, prepared, columns=visible, bias=bias,
                            edges=(sources, strength) if model.kind == 3 else None)
        state = result.state
        mask = 0 if result.indices is None else sum(1 << int(i) for i in result.indices[0])
        pred = fn.linear(result.feature[0], model.w["head"] + adaptive, model.w["bias"])
        outputs.append(pred)
        masks.append(mask)
        if online:
            error = torch.zeros(19)
            error[16:18] = (yt[t, 16:18] - pred[16:18]).clamp(-1, 1)
            if data.score[0, t]:
                error[:16] = yt[t, :16] - pred[:16].softmax(0)
                error[18] = yt[t, 18] - pred[18].sigmoid()
            eligibility += .80 * (result.feature[0] - eligibility)
            delta = rates * error / (.8 + eligibility.square().sum())
            adaptive = .9999 * adaptive + delta[:, None] * eligibility
    return torch.stack(outputs).numpy(), np.array(masks, dtype=np.uint32), adaptive.numpy()


def parity_gate(exe, directory, models=None, length=1650):
    data = generate(80931, 1, length, ood=True)
    path = directory / "parity_stream.bin"
    output = directory / "parity_output.bin"
    force = (length // 3, 2 * length // 3)
    stream(path, data.x, data.y, data.score, force=force)
    table = {}
    for kind, name in enumerate(NAMES):
        torch.manual_seed(731 + kind)
        model, model_path = (Model(kind).eval(), directory / f"untrained_{kind}.ftbin") \
            if models is None else models[kind]
        if models is None:
            export_ftbin(model, model_path)
        table[name] = {}
        for mode in ("step", "forced"):
            native, weights, events = invoke(exe, model_path, path, output, mode)
            if kind < 4 and mode == "forced":
                assert [(e["tick"], e["columns"]) for e in events] == list(zip(force, (20, 24)))
                if kind == 3:
                    assert any(w != 0 for e in events for weights_ in e["weights"] for w in weights_)
            else:
                assert not events
            y, active, ref_weights = reference(model, data, mode == "forced", events)
            maximum = np.max(np.abs(native["y"] - y))
            weight_max = np.max(np.abs(weights - ref_weights))
            assert np.array_equal(active, native["mask"]), (name, mode, np.flatnonzero(active != native["mask"])[:8])
            assert maximum < 1e-5 and weight_max < 1e-5, (name, mode, maximum, weight_max)
            table[name][mode] = dict(output=float(maximum), head=float(weight_max), values=int(y.size))
            if mode == "forced" and kind < 4:
                control, *_ = invoke(exe, model_path, path, output, mode, growth=False)
                assert np.array_equal(control["y"][:force[0]+1], native["y"][:force[0]+1])
                prefix = directory / "parity_second_jump.bin"
                stream(prefix, data.x, data.y, data.score, force=force[:1])
                first_only, *_ = invoke(exe, model_path, prefix, output, mode)
                assert np.array_equal(first_only["y"][:force[1]+1], native["y"][:force[1]+1])
                table[name]["growth_jumps"] = [0.0, 0.0]
        print(name, table[name], flush=True)
    path.unlink()
    output.unlink()
    (directory / "parity_second_jump.bin").unlink(missing_ok=True)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert platform.machine() == "aarch64", platform.machine()
    compiler = subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip()
    assert compiler.startswith("15.2"), compiler
    report = dict(compiler=compiler, tasks=task_gate(), mac=mac_gate())
    if args.tasks_only:
        print(report["mac"]["minimum"], report["mac"]["maximum"], report["mac"]["spread"])
        return
    exe = build()
    directory = RUN / "gate"
    directory.mkdir(exist_ok=True)
    report["parity"] = parity_gate(exe, directory)
    (RUN / "gate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TRAINING GATE PASSED", report["mac"]["spread"], flush=True)


if __name__ == "__main__":
    main()

