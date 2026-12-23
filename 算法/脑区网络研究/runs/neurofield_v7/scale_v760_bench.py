"""Step B2: enwik8 scaling and zero-shot context extrapolation on N1X WSL."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
import zipfile

import torch
from torch.nn import functional as F

from .backbone import NeuroFieldV7Backbone
from .frontier_v740_bench import attention_backend, autocast, choose_inner, gpu_setup, lr_factor, param_count, set_lr
from .realworld_bench import Config, SeqClassifierLM, SotaAdapter, StreamAdapter


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "scale_v760_results.json"
CORPUS = Path("/mnt/c/pinoeer/AGTC/.cache/neurofield_v7/data/enwik8.zip")
CHECKPOINTS = Path("/tmp/nfv760_ckpts")
PYTHON = "/root/.cache/agtc-neurofield-v2/venv/bin/python"
RAW_SHA1 = "57b8363b814821dc9d47aa4d41f58733519076b2"
PROTECTED = (55, "2605efe51179bf16379ebcbdc9870a2371eba8a9850a4522655e1dbe7961fa1d")
PROTECTED_DIRS = ("runs/neurofield_v5", "runs/neurofield_v6", "ortho_bench", "runs/axiomnet_public_suite_v1")
CORE_FILES = ("backbone.py", "cel_core.py", "triton_cel.py")
ROPE, NEURO = "RoPE-Transformer", "NeuroField v7.60"
SCALES = (("5M", 5_000_000, 224, 8, 2, 14, 1.5e-3, 32),
          ("15M", 15_000_000, 384, 12, 4, 24, 1.0e-3, 32),
          ("50M", 50_000_000, 640, 16, 4, 40, 6.0e-4, 8))
SPLITS = {"train": [0, 90_000_000], "valid": [90_000_000, 95_000_000], "test": [95_000_000, 100_000_000]}
VOCAB, SEED, BATCH, STEPS, WARMUP = 256, 0, 32, 2000, 100
TRAIN_CONTEXT, PREFIX, GUARD_LIMIT = 1024, 1_048_576, 3000
EVAL_CONTEXTS = (1024, 2048, 4096, 8192)
VALID_STEPS = (500, 1000, 1500, 2000)
GUARD_WARMUP, GUARD_STEPS = 3, 10


class PrefillSotaAdapter(SotaAdapter):
    def __init__(self, config):
        super().__init__(ROPE, config, EVAL_CONTEXTS[-1])
        reference = self.blocks[0].inv_freq
        angle = torch.arange(EVAL_CONTEXTS[-1], device=reference.device)[:, None] * reference
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def forward(self, inputs):
        batch, steps, width = inputs.shape
        require(1 <= steps <= self.cos.shape[0], f"Unsupported RoPE context: {steps}")
        cos, sin = self.cos[:steps], self.sin[:steps]
        cache = []
        for block in self.blocks:
            query, key, value = block.qkv(block.norm(inputs)).view(
                batch, steps, 3, block.heads, block.size,
            ).unbind(2)
            query = self.rotate(block.q_norm(query).transpose(1, 2), cos, sin).to(value.dtype)
            key = self.rotate(block.k_norm(key).transpose(1, 2), cos, sin).to(value.dtype)
            value = value.transpose(1, 2).contiguous()
            output = F.scaled_dot_product_attention(query, key, value, is_causal=True)
            inputs = inputs + block.output(output.transpose(1, 2).reshape(batch, steps, width))
            inputs = inputs + block.ff(block.ff_norm(inputs))
            cache.extend((key, value))
        return inputs, tuple(cache)

    @staticmethod
    def rotate(inputs, cos, sin):
        cos, sin = cos.to(inputs.dtype), sin.to(inputs.dtype)
        even, odd = inputs[..., ::2], inputs[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


def require(condition, description):
    if not condition:
        raise ValueError(description)


def build(config, inner):
    width, layers, heads = config["width"], config["layers"], config["heads"]
    if config["family"] == ROPE:
        adapter = PrefillSotaAdapter(Config(width, layers, inner, heads))
    else:
        adapter = StreamAdapter(NeuroFieldV7Backbone(
            width=width, layers=layers, inner=inner, heads=config["h_cel"], assoc_heads=heads,
            b_a=4, route="K", mode="S", use_soft_stack=False, cel_decay_range=(0.50, 0.999),
            assoc_max_half_life=2048.0, use_surprise_gate=False,
        ))
    return SeqClassifierLM(adapter, VOCAB, VOCAB)


def plan():
    configs = {}
    for scale, target, width, layers, cel, heads, lr, micro in SCALES:
        for family in (ROPE, NEURO):
            config = dict(scale=scale, family=family, target=target, width=width, layers=layers,
                          heads=heads, h_cel=cel if family == NEURO else None, lr=lr, micro_batch=micro)
            inner, count = choose_inner(lambda inner: build(config, inner), target)
            config.update(inner=inner, parameters=count, target_error_fraction=(count - target) / target)
            require(abs(config["target_error_fraction"]) <= 0.005, f"Parameter target mismatch: {config}")
            configs[f"{scale} / {family}"] = config
        delta = configs[f"{scale} / {ROPE}"]["parameters"] - configs[f"{scale} / {NEURO}"]["parameters"]
        require(abs(delta) <= target * 0.005, f"Family parameter mismatch: {scale}")
    return configs


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protected_digest():
    root = HERE.parents[1]
    files = sorted((path for folder in PROTECTED_DIRS for path in (root / folder).rglob("*") if path.is_file()), key=str)
    manifest = "".join(f"{sha256_file(path)}  {path.relative_to(root).as_posix()}\n" for path in files)
    return len(files), hashlib.sha256(manifest.encode()).hexdigest()


def corpus():
    zip_hash = sha256_file(CORPUS)
    with zipfile.ZipFile(CORPUS) as archive:
        require(archive.getinfo("enwik8").file_size == 100_000_000, "Unexpected zip member size")
        raw = bytearray(archive.read("enwik8"))
    require(len(raw) == 100_000_000 and hashlib.sha1(raw).hexdigest() == RAW_SHA1,
            "enwik8 differs from the publisher's size or SHA-1")
    return raw, dict(bytes=len(raw), zip_sha256=zip_hash, raw_sha256=hashlib.sha256(raw).hexdigest(),
                     raw_sha1=RAW_SHA1, splits=SPLITS)


def batch_stream():
    start, end = SPLITS["train"]
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    return torch.randint(start, end - TRAIN_CONTEXT, (STEPS, BATCH), generator=rng)


def protocol(starts):
    return dict(seed=SEED, train_context=TRAIN_CONTEXT, eval_contexts=list(EVAL_CONTEXTS), batch=BATCH,
                steps=STEPS, warmup_steps=WARMUP, vocab=VOCAB, validation_steps=list(VALID_STEPS),
                train_bytes=STEPS * BATCH * TRAIN_CONTEXT, batch_stream_sha256=hashlib.sha256(starts.numpy()).hexdigest(),
                batch_stream="Uniform seeded training-window starts sampled with replacement",
                precision="BF16 CUDA autocast; FlashAttention-only RoPE; FP32 recurrent state; TF32 disabled",
                evaluation="Independent contiguous windows; input is the preceding true byte, or byte 0 at the "
                           "split boundary. Final targets pad with -100. Timed model and CE, excluding staging "
                           "and warmup; ms/window is batched elapsed/window.",
                state="Per-stream occupied BF16 KV payload versus actual NeuroField state",
                eval_tokens_per_batch=8192, weight_decay=0.01, grad_clip=1.0, final_lr_ratio=0.05)


def atomic_json(report):
    with tempfile.NamedTemporaryFile(dir=HERE, prefix=".scale_v760_", delete=False, mode="w", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, RESULTS)
        finally:
            temporary.unlink(missing_ok=True)


def step_optimizer(model, optimizer, inputs, targets, micro_batch, lr):
    optimizer.zero_grad(set_to_none=True)
    set_lr(optimizer, lr)
    loss = torch.zeros((), device="cuda")
    for tokens, expected in zip(inputs.split(micro_batch), targets.split(micro_batch), strict=True):
        with autocast():
            partial = F.cross_entropy(model(tokens).flatten(0, 1), expected.flatten())
            partial = partial * (tokens.size(0) / inputs.size(0))
        partial.backward()
        loss += partial.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss


def setup(config):
    torch.manual_seed(SEED)
    model = build(config, config["inner"]).cuda()
    require(param_count(model) == config["parameters"], "Runtime model size differs from plan")
    return model, torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.01, fused=True)


def train_batch(data, starts, offsets):
    indices = starts[:, None] + offsets
    return data[indices].long(), data[indices + 1].long()


def state_bytes(model, context):
    backbone = model.backbone
    if isinstance(backbone, PrefillSotaAdapter):
        return 2 * len(backbone.blocks) * context * backbone.width * torch.bfloat16.itemsize
    return sum(tensor.numel() * tensor.element_size() for tensor in backbone.core.initial(1, "meta"))


@torch.inference_mode()
def evaluate(model, data, split, context, length=None):
    model.eval()
    start, end = SPLITS[split]
    size = end - start if length is None else length
    batch = 8192 // context
    windows = math.ceil(size / context)
    targets = data[start:start + size].long()
    inputs = F.pad(targets[:-1], (1, 0))
    padding = windows * context - size
    inputs = F.pad(inputs, (0, padding)).view(windows, context)
    targets = F.pad(targets, (0, padding), value=-100).view(windows, context)
    losses = torch.empty_like(targets, dtype=torch.float32)

    def score(tokens, expected, destination):
        losses_flat = F.cross_entropy(model(tokens).flatten(0, 1), expected.flatten(), reduction="none")
        destination.copy_(losses_flat.view_as(destination))

    with attention_backend(model), autocast():
        score(inputs[:batch], targets[:batch], losses[:batch])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for chunks in zip(inputs.split(batch), targets.split(batch), losses.split(batch), strict=True):
            score(*chunks)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated() / 2**20
    bpb = losses.sum(dtype=torch.float64).item() / (size * math.log(2))
    require(math.isfinite(bpb), f"Nonfinite {split} bpb at T={context}")
    row = dict(bytes=size, windows=windows, batch_size=batch, start=start, end=start + size,
               bpb=bpb, ms_per_window=1000 * elapsed / windows, tokens_per_sec=size / elapsed,
               peak_mib=peak, state_bytes=state_bytes(model, context))
    if split == "test" and context == TRAIN_CONTEXT and size > PREFIX:
        row["same_prefix_bpb"] = losses.flatten()[:PREFIX].sum(dtype=torch.float64).item() / (PREFIX * math.log(2))
    return row


def smoke(config, data, starts, offsets):
    model, optimizer = setup(config)
    inputs, targets = train_batch(data, starts[0, :2], offsets)
    with torch.no_grad(), attention_backend(model), autocast():
        embedded = model.input(inputs[:1, :64])
        actual, cache = model.backbone(embedded)
        expected, _ = SotaAdapter.forward(model.backbone, embedded)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0.015625)
        reference_max_abs = (actual - expected).abs().max().item()
        require(all(tensor.dtype == torch.bfloat16 for tensor in cache) and
                sum(tensor.numel() * tensor.element_size() for tensor in cache) == state_bytes(model, 64),
                "RoPE BF16 cache size mismatch")
    with attention_backend(model):
        loss = step_optimizer(model, optimizer, inputs, targets, 2, config["lr"]).item()
    require(math.isfinite(loss), "Nonfinite RoPE smoke training loss")
    del optimizer
    model.zero_grad(set_to_none=True)
    return dict(train_loss=loss, reference_max_abs=reference_max_abs, max_context=model.backbone.cos.shape[0],
                test={str(context): evaluate(model, data, "test", context, length=context) for context in EVAL_CONTEXTS})


def runtime_guard(config, data, starts, offsets):
    model, optimizer = setup(config)
    timings, peak = [], 0.0
    for index in range(GUARD_WARMUP + GUARD_STEPS):
        inputs, targets = train_batch(data, starts[index], offsets)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        loss = step_optimizer(model, optimizer, inputs, targets, config["micro_batch"],
                              config["lr"] * lr_factor(index, STEPS, WARMUP))
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        require(math.isfinite(loss.item()), "Nonfinite 50M guard loss")
        if index >= GUARD_WARMUP:
            timings.append(elapsed)
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
        print(f"50M guard {index + 1}/{GUARD_WARMUP + GUARD_STEPS}: {elapsed:.1f} ms", flush=True)
    mean = sum(timings) / len(timings)
    return dict(ms_per_step=mean, samples_ms=timings, warmup_steps=GUARD_WARMUP, timed_steps=GUARD_STEPS,
                batch=BATCH, micro_batch=config["micro_batch"], context=TRAIN_CONTEXT, limit_ms=GUARD_LIMIT,
                peak_mib=peak, decision="proceed" if mean <= GUARD_LIMIT else "stop")


def run_trial(config, data, starts, offsets, checkpoint):
    started = time.perf_counter()
    model, optimizer = setup(config)
    best_bpb, best_step, history = math.inf, None, []
    loss_sum = torch.zeros((), device="cuda")
    try:
        for step, positions in enumerate(starts, 1):
            model.train()
            inputs, targets = train_batch(data, positions, offsets)
            with attention_backend(model):
                loss_sum += step_optimizer(model, optimizer, inputs, targets, config["micro_batch"],
                                           config["lr"] * lr_factor(step - 1, STEPS, WARMUP))
            if step % 100 == 0:
                train_loss = loss_sum.item() / 100
                require(math.isfinite(train_loss), f"Nonfinite training loss at step {step}")
                loss_sum.zero_()
                print(f"{config['scale']} {config['family']} {step}/{STEPS}: train bpb={train_loss / math.log(2):.5f}", flush=True)
            if step in VALID_STEPS:
                valid = evaluate(model, data, "valid", TRAIN_CONTEXT)
                history.append(dict(step=step, valid_bpb=valid["bpb"], bytes=valid["bytes"]))
                if valid["bpb"] < best_bpb:
                    best_bpb, best_step = valid["bpb"], step
                    torch.save(model.state_dict(), checkpoint)
                print(f"{config['scale']} {config['family']} {step}: valid bpb={valid['bpb']:.5f}", flush=True)
        del optimizer
        model.zero_grad(set_to_none=True)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        test = {}
        for context in EVAL_CONTEXTS:
            row = evaluate(model, data, "test", context, length=None if context == TRAIN_CONTEXT else PREFIX)
            row["test_bpb"] = row.pop("bpb")
            test[str(context)] = row
            print(f"{config['scale']} {config['family']} test T={context}: {row}", flush=True)
        return dict(config=config, steps=step, best_valid_step=best_step, best_valid_bpb=best_bpb,
                    validation=history, test=test, elapsed_seconds=time.perf_counter() - started)
    finally:
        checkpoint.unlink(missing_ok=True)


def commit_trial(report, key, data, starts, offsets, checkpoint):
    if key in report["trials"]:
        return
    report["status"] = f"training {key}"
    atomic_json(report)
    print(f"START {key}", flush=True)
    report["trials"][key] = run_trial(report["plan"][key], data, starts, offsets, checkpoint)
    atomic_json(report)
    torch.cuda.empty_cache()
    print(f"DONE {key}", flush=True)


def finite_fields(row, fields):
    return all(math.isfinite(row[name]) and row[name] > 0 for name in fields)


def verify_results(report, configs, metadata, starts, *, partial=False):
    require(report["plan"] == configs and report["protocol"] == protocol(starts), "Plan or protocol differs")
    require(report["corpus"] == metadata, "Corpus hashes, bytes or boundaries differ")
    count, digest = protected_digest()
    require((count, digest) == PROTECTED and report["protected"] == dict(count=count, sha256=digest),
            "Protected file inventory or hashes changed")
    require(report["core_sha256"] == {name: sha256_file(HERE / name) for name in CORE_FILES}, "Core hashes changed")
    trials, guard = report["trials"], report.get("guard_50m")
    small = {key for key in configs if not key.startswith("50M")}
    require(trials.keys() <= configs.keys(), "Unknown completed trial")
    if guard is not None:
        samples = guard["samples_ms"]
        require(len(samples) == guard["timed_steps"] == GUARD_STEPS and all(math.isfinite(ms) and ms > 0 for ms in samples)
                and guard["warmup_steps"] == GUARD_WARMUP and guard["batch"] == BATCH
                and guard["micro_batch"] == configs[f"50M / {NEURO}"]["micro_batch"]
                and guard["context"] == TRAIN_CONTEXT and guard["limit_ms"] == GUARD_LIMIT
                and finite_fields(guard, ("peak_mib",)) and math.isclose(sum(samples) / len(samples), guard["ms_per_step"])
                and guard["decision"] == ("proceed" if guard["ms_per_step"] <= GUARD_LIMIT else "stop")
                and small <= trials.keys(), "Invalid 50M guard")
    require(not (trials.keys() - small) or (guard is not None and guard["decision"] == "proceed"),
            "50M trained without a passing guard")
    contexts = {str(context) for context in EVAL_CONTEXTS}
    smoke_result = report.get("rope_smoke")
    require(not trials or smoke_result is not None, "Missing RoPE smoke")
    if smoke_result is not None:
        require(smoke_result["max_context"] == EVAL_CONTEXTS[-1] and 0 <= smoke_result["reference_max_abs"] <= 0.015625
                and finite_fields(smoke_result, ("train_loss",)) and smoke_result["test"].keys() == contexts
                and all(finite_fields(row, ("bpb", "tokens_per_sec")) and row["bytes"] == int(context)
                        for context, row in smoke_result["test"].items()), "Invalid RoPE smoke evidence")
    for key, trial in trials.items():
        require(trial["config"] == configs[key] and trial["steps"] == STEPS
                and finite_fields(trial, ("elapsed_seconds",)), f"Invalid trial config: {key}")
        history = trial["validation"]
        require(tuple(row["step"] for row in history) == VALID_STEPS
                and all(row["bytes"] == 5_000_000 and finite_fields(row, ("valid_bpb",)) for row in history),
                f"Invalid validation history: {key}")
        best = min(history, key=lambda row: row["valid_bpb"])
        require(trial["best_valid_bpb"] == best["valid_bpb"] and trial["best_valid_step"] == best["step"],
                f"Wrong best-valid checkpoint: {key}")
        test = trial["test"]
        require(test.keys() == contexts, f"Missing test context: {key}")
        with torch.device("meta"):
            model = build(configs[key], configs[key]["inner"])
        for context in EVAL_CONTEXTS:
            row = test[str(context)]
            size = 5_000_000 if context == TRAIN_CONTEXT else PREFIX
            require(row["bytes"] == size and row["windows"] == math.ceil(size / context)
                    and row["start"] == SPLITS["test"][0] and row["end"] == SPLITS["test"][0] + size
                    and row["batch_size"] == 8192 // context and row["state_bytes"] == state_bytes(model, context)
                    and finite_fields(row, ("test_bpb", "ms_per_window", "tokens_per_sec", "peak_mib"))
                    and math.isclose(row["tokens_per_sec"] * row["ms_per_window"] * row["windows"], 1000 * size),
                    f"Invalid metrics at T={context}: {key}")
        require(finite_fields(test[str(TRAIN_CONTEXT)], ("same_prefix_bpb",)), f"Missing 1 MiB comparison: {key}")
    if not partial:
        require(guard is not None and trials.keys() == (small if guard["decision"] == "stop" else configs.keys()),
                f"Benchmark incomplete: {len(trials)}/6 trials, guard={'missing' if guard is None else guard['decision']}")
        require(report["status"] == ("guard_stop" if guard["decision"] == "stop" else "complete"), "Run not finished")
    return (f"PASS: {len(trials)}/6 trials; 50M guard={guard['decision'] if guard else 'missing'}; "
            f"enwik8 SHA-256 (zip and raw) match; {count} protected files unchanged")


def run(args, configs, hardware, metadata, starts, raw):
    if RESULTS.exists():
        report = json.loads(RESULTS.read_text())
        verify_results(report, configs, metadata, starts, partial=True)
    else:
        report = dict(schema=1, step="B2", gpu=hardware, corpus=metadata, plan=configs, protocol=protocol(starts),
                      core_sha256={name: sha256_file(HERE / name) for name in CORE_FILES},
                      protected=dict(zip(("count", "sha256"), PROTECTED)), trials={})
    try:
        data = torch.frombuffer(raw, dtype=torch.uint8).cuda()
        offsets, starts_gpu = torch.arange(TRAIN_CONTEXT, device="cuda"), starts.cuda()
        report.pop("failure", None)
        if "rope_smoke" not in report:
            report["status"] = "RoPE smoke"
            atomic_json(report)
            report["rope_smoke"] = smoke(configs[f"5M / {ROPE}"], data, starts_gpu, offsets)
            report["status"] = "RoPE smoke passed"
            atomic_json(report)
            print("RoPE smoke passed: train T=1024; test T=1024/2048/4096/8192", flush=True)
        if args.smoke:
            return
        with tempfile.TemporaryDirectory(dir=CHECKPOINTS) as folder:
            checkpoint = Path(folder) / "best.pt"
            for key in configs:
                if not key.startswith("50M"):
                    commit_trial(report, key, data, starts_gpu, offsets, checkpoint)
            if "guard_50m" not in report:
                report["status"] = "50M runtime guard"
                atomic_json(report)
                report["guard_50m"] = runtime_guard(configs[f"50M / {NEURO}"], data, starts_gpu, offsets)
                atomic_json(report)
                torch.cuda.empty_cache()
            if report["guard_50m"]["decision"] == "stop":
                report["status"] = "guard_stop"
            else:
                for key in configs:
                    if key.startswith("50M"):
                        commit_trial(report, key, data, starts_gpu, offsets, checkpoint)
                report["status"] = "complete"
            report["verification"] = verify_results(report, configs, metadata, starts)
            atomic_json(report)
            print(report["verification"], flush=True)
    except Exception:
        report["failure"] = traceback.format_exc()
        atomic_json(report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--verify-results", action="store_true")
    args = parser.parse_args()
    require(sys.executable == PYTHON and sys.dont_write_bytecode, "Use the pinned WSL local.sh runtime")
    hardware = gpu_setup()
    require(hardware["name"].startswith("NVIDIA RTX Spark N1X"), f"Wrong GPU: {hardware}")
    configs = plan()
    if args.plan:
        print(json.dumps(dict(gpu=hardware, plan=configs), indent=2))
        return
    raw, metadata = corpus()
    starts = batch_stream()
    if args.verify_results:
        parser.exit(0, verify_results(json.loads(RESULTS.read_text()), configs, metadata, starts) + "\n")
    require(protected_digest() == PROTECTED, "Protected files differ from the pre-B2 snapshot")
    CHECKPOINTS.mkdir(exist_ok=True)
    lock = os.open(CHECKPOINTS, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, configs, hardware, metadata, starts, raw)
    finally:
        os.close(lock)


if __name__ == "__main__":
    main()
