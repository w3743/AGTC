"""Full paired compute-cost benchmark. GPU training is restricted to the remote 5070 Ti."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from unittest.mock import patch

sys.dont_write_bytecode = True

from silicon_cost_experiment import (ARMS, CACHE, HERE, RUNS, ModeGraph, controller_class,
                                     macro_metrics, state_sha, write)

MODE = "modulatory_cross_stream"
CELLS = {
    "Parity": (48, 96, 3, .001, (0, 1)),
    "A4": (48, 96, 3, .003, (0, 1)),
    "MQAR-256": (72, 80, 4, .001, (0,)),
    "ETTm1-H96": (56, 80, 3, .0001, (0, 1)),
    "SpeechCommands-v2": (72, 200, 4, .001, (0,)),
}


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def batch_hash(parts):
    digest = sha256()
    for tensor in parts:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def tracking_batches(task, seed, tracking, torch):
    table = tracking.multiplication(task, "cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed + 1_500_017)
    positions = torch.arange(32, device="cuda")
    for _ in range(tracking.STEPS):
        x = torch.randint(len(table), (tracking.BATCH, 32), generator=rng, device="cuda")
        lengths = torch.randint(4, 33, (tracking.BATCH, 1), generator=rng, device="cuda")
        yield x, tracking.products(x, table), positions < lengths


def run_trial(task, seed, arm, folder, archive, train, tracking, torch):
    from torch.nn import functional as F

    width, inner, initial, base_lr, _ = CELLS[task]
    group_task = task in tracking.LENGTHS
    train.set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    cfg = train.TASKS[task]
    no_delta_self_loop = task == "SpeechCommands-v2" and arm == "SiliconCostSelfOrg"
    graph = ModeGraph(width, cfg.heads, inner, 6, initial, modulatory=True,
                      no_delta_self_loop=no_delta_self_loop)
    model = train.make_model(cfg, "AxiomNet", width)
    model.backbone = archive.SuiteBackbone(graph)
    init = state_sha(model)
    initial_topology = graph.export_topology()
    model.cuda()
    recipe = None if group_task else train.schedule(task, "full")
    if group_task:
        batch, epochs, per_epoch, ticks = tracking.BATCH, 1, tracking.STEPS, 32
        table = tracking.multiplication(task, "cuda")
        validation = tracking.heldout(table, 32, 42_000_017, count=2048)
        data = None
    else:
        batch, epochs = recipe.batch, recipe.epochs
        data = train.open_data(task, "cuda")
        if task == "MQAR-256":
            per_epoch, ticks = recipe.steps, 256
        elif cfg.group == "audio":
            if {split: len(targets) for split, targets in data.y.items()} != {
                    "train": 84843, "valid": 9981, "test": 11005}:
                raise RuntimeError("Unexpected SpeechCommands-v2 split sizes")
            per_epoch, ticks = math.ceil(len(data.y["train"]) / batch), data.x["train"].shape[1]
        else:
            lo, hi = data.bounds["train"]
            per_epoch = math.ceil((hi - lo - len(data.offset) + 1) / batch)
            ticks = len(data.offset) - data.horizon
    max_steps = epochs * per_epoch
    expected = {"Parity": 1200, "A4": 1200, "MQAR-256": 5000, "SpeechCommands-v2": 16575}
    if task in expected and max_steps != expected[task]:
        raise RuntimeError(f"Archived budget changed for {task}: {max_steps}")
    lr = torch.tensor(base_lr, device="cuda")
    if group_task:
        parameters = model.parameters()
    else:
        parameters = [
            {"params": [p for p in model.parameters() if p.ndim > 1]},
            {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.},
        ]
    opt = torch.optim.AdamW(parameters, lr=lr, weight_decay=.01, fused=True, capturable=True)
    config = archive.plasticity_schedule(max_steps, ticks)
    controller = controller_class(archive)[ARMS.index(arm)](graph, config, seed, max_steps)
    controller.attach(opt, hooks=False)
    opt.register_step_pre_hook(lambda *_: controller.observe_backward() if graph.watch else None)

    def update(x, y, *indices):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if group_task:
                include, = indices
                losses = F.cross_entropy(model(x).transpose(1, 2), y, reduction="none")
                loss = (losses * include).sum() / include.sum()
            else:
                loss = train.objective(task, train.predict(model, task, x, indices or None), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss.detach()

    def group_score(heldout):
        accuracy = tracking.accuracy(model, *heldout)
        return dict(accuracy=accuracy, targets=len(heldout[1]))

    def public_validation():
        # Each scored checkpoint gets its own captured evaluation kernels.
        evaluation = archive.PublicEvaluation(train.predict, batch)
        with patch.object(train, "predict", evaluation):
            return train.evaluate(model, data, task, "valid", batch)

    def test():
        model.eval()
        if group_task:
            return {f"L{length}": group_score(tracking.heldout(table, length, 47_000_013 + length))
                    for length in tracking.LENGTHS[task]}
        evaluation = archive.PublicEvaluation(train.predict, batch)
        with patch.object(train, "predict", evaluation):
            return train.final_metrics(model, data, task, batch)

    start, step, selected_step, best_epoch = 0, 0, 0, 0
    best_value, history, witnesses, training_s = None, [], {}, 0.
    checkpoint = folder / "resume.pt"
    best_path = folder / "selected.pt"
    stepper = archive.CudaTrainingStep(graph, update, controller)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["initial_sha256"] != init:
            raise RuntimeError("Resume checkpoint has a different initial state")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        for opts in opt.param_groups:
            opts["lr"] = lr
        controller.restore(graph.lifecycle)
        controller.arm()
        start, step, selected_step, best_epoch = (saved[k] for k in
                                                  ("epoch", "step", "selected_step", "best_epoch"))
        best_value, history, witnesses, training_s = (saved[k] for k in
                                                      ("best_value", "history", "witnesses", "training_s"))
        stepper.counts.update(saved["cuda_steps"])
    wall_start = time.monotonic()
    prior_wall = saved["wall_s"] if checkpoint.exists() else 0.
    metric = train.metric_key(task)
    for epoch in range(start, epochs):
        if recipe and recipe.patience and epoch - best_epoch >= recipe.patience:
            break
        if group_task:
            batches = ((x, y, (include,)) for x, y, include in tracking_batches(task, seed, tracking, torch))
        else:
            train.set_seed(4_000_000 * seed + epoch)
            rng = train.generator(8_000_000 * seed + epoch)
            progress = (epoch - recipe.warmup) / max(1, epochs - recipe.warmup - 1)
            factor = ((epoch + 1) / recipe.warmup if epoch < recipe.warmup else
                      .05 + .95 * (1 + math.cos(math.pi * progress)) / 2)
            lr.fill_(base_lr * factor)
            batches = data.batches("train", batch, rng, steps=recipe.steps)
        model.train()
        epoch_start = time.monotonic()
        losses = torch.zeros((), device="cuda")
        for index, (x, y, indices) in enumerate(batches, 1):
            step += 1
            if cfg.group == "audio":
                x = data.normalize(x)
            if index in (1, (per_epoch + 1) // 2, per_epoch):
                witnesses[str(step)] = batch_hash((x, y, *(indices or ())))
            loss = stepper(x, y, *(indices or ()), eligible=len(x) == batch)
            losses += loss
            if group_task and (step % 200 == 0 or step == max_steps):
                mean_loss = float(losses / min(200, step))
                training_s += time.monotonic() - epoch_start
                model.eval()
                val = group_score(validation)
                if not math.isfinite(mean_loss):
                    raise FloatingPointError(f"step {step}: {mean_loss}")
                history.append(dict(step=step, mean_loss=mean_loss, validation=val))
                if best_value is None or val[metric] >= best_value:
                    best_value, selected_step = val[metric], step
                    train.cache_checkpoint(best_path, model.state_dict())
                print(f"{task} s{seed} {arm} step={step}/{max_steps} val={val}", flush=True)
                losses.zero_()
                model.train()
                epoch_start = time.monotonic()
        if index != per_epoch:
            raise RuntimeError(f"Expected {per_epoch} batches, consumed {index}")
        if not group_task:
            mean_loss = float(losses / index)
            training_s += time.monotonic() - epoch_start
            if not math.isfinite(mean_loss):
                raise FloatingPointError(f"epoch {epoch + 1}: {mean_loss}")
            val = public_validation()
            history.append(dict(step=step, epoch=epoch + 1, mean_loss=mean_loss, validation=val))
            improved = (best_value is None or
                        (val[metric] < best_value if metric == "mse" else val[metric] > best_value))
            if improved:
                best_value, selected_step, best_epoch = val[metric], step, epoch + 1
                train.cache_checkpoint(best_path, model.state_dict())
            print(f"{task} s{seed} {arm} epoch={epoch + 1}/{epochs} step={step} val={val}", flush=True)
            train.cache_checkpoint(checkpoint, dict(
                model=model.state_dict(), optimizer=opt.state_dict(), initial_sha256=init,
                epoch=epoch + 1, step=step, selected_step=selected_step, best_epoch=best_epoch,
                best_value=best_value, history=history, witnesses=witnesses, training_s=training_s,
                wall_s=prior_wall + time.monotonic() - wall_start, cuda_steps=stepper.counts))
    stepper.capture = stepper.inputs = stepper.loss = None
    model.eval()
    terminal = macro_metrics(graph)
    graph.export_static_binary(folder / "terminal.bin")
    terminal_scores = test()
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    selected = macro_metrics(graph)
    graph.export_static_binary(folder / "selected.bin")
    selected_scores = test()
    torch.cuda.synchronize()
    return dict(task=task, mode=MODE, arm=arm, seed=seed, width=width, inner=inner, heads=cfg.heads,
                no_delta_self_loop=no_delta_self_loop,
                max_steps=max_steps, steps=step, batch=batch, lr=base_lr,
                recipe=asdict(recipe) if recipe else {"steps": max_steps, "batch": batch},
                plasticity=asdict(config), initial_sha256=init, data_order_witnesses=witnesses,
                initial_topology=initial_topology, selected_step=selected_step,
                terminal=terminal, selected=selected, terminal_scores=terminal_scores,
                selected_scores=selected_scores, validation=history, cuda_steps=stepper.counts,
                training_wall_s=training_s, wall_s=prior_wall + time.monotonic() - wall_start,
                peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                export_sha256={v: file_hash(folder / f"{v}.bin") for v in ("selected", "terminal")})


def train_remote(args):
    # Check the host before any CUDA call. The launcher also restricts visible devices.
    if os.name != "nt" or socket.gethostname().casefold() != "c3743":
        raise SystemExit("Full-budget training requires the authorized Windows SSH host")
    import torch
    if not torch.cuda.is_available() or "RTX 5070 Ti" not in torch.cuda.get_device_name(0):
        raise SystemExit("The authorized RTX 5070 Ti was not detected")
    torch.set_float32_matmul_precision("high")
    sys.path.insert(0, str(RUNS / "neurograph_v3"))
    from neurograph_v2 import protocol_ng as archive
    import tracking
    import train
    import sequence_data

    sources = [Path(__file__), HERE / "silicon_cost_experiment.py", Path(train.__file__),
               Path(tracking.__file__), Path(sequence_data.__file__), Path(archive.__file__),
               RUNS / "neurograph_v3" / "neurograph_model.py",
               RUNS / "neurograph_v2" / "plasticity.py"]
    if "SpeechCommands-v2" in args.tasks:
        sources.extend(Path(train.__file__).with_name(f"{name}.py")
                       for name in ("media", "task_models", "fair_models"))
    hashes = {str(p.relative_to(RUNS)): file_hash(p) for p in sources}
    provenance = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    hardware = dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(0),
                    torch=str(torch.__version__), cuda=torch.version.cuda)
    def telemetry():
        fields = "driver_version,memory.total,memory.used,temperature.gpu,clocks.sm,power.draw"
        return subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"], text=True).strip()

    run = CACHE / ("full-" + provenance[:12])
    run.mkdir(parents=True, exist_ok=True)
    manifest = "full-speech-active.json" if args.tasks == ["SpeechCommands-v2"] else "full-active.json"
    write(CACHE / manifest, dict(run=run.name, source_hashes=hashes, hardware=hardware))
    failed = False
    for task in args.tasks:
        for seed in CELLS[task][-1]:
            if args.seed is not None and args.seed != seed:
                continue
            for arm in ARMS if seed == 0 else reversed(ARMS):
                folder = run / task / MODE / str(seed) / arm
                folder.mkdir(parents=True, exist_ok=True)
                if (folder / "result.json").is_file():
                    continue
                print(f"START {task} {seed} {arm}", flush=True)
                try:
                    before = telemetry()
                    record = run_trial(task, seed, arm, folder, archive, train, tracking, torch)
                    write(folder / "result.json", dict(**record, hardware=hardware, source_hashes=hashes,
                                                      telemetry_before=before, telemetry_after=telemetry()))
                    (folder / "error.json").unlink(missing_ok=True)
                    print(f"DONE {task} {seed} {arm}", flush=True)
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    write(folder / "error.json", dict(error=str(exc), type=type(exc).__name__))
                    failed = True
                finally:
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=CELLS, default=list(CELLS))
    parser.add_argument("--seed", type=int, choices=(0, 1))
    return train_remote(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
