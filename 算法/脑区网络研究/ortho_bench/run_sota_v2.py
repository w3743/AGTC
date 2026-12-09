"""Run parameter-matched SOTA baselines against the NeuroField v5 benchmark."""
import argparse
from copy import copy
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ortho_bench import sota_baselines_v2 as sota


RESEARCH = Path(__file__).resolve().parents[1]
ROOT = RESEARCH.parents[1]
CACHE = ROOT / ".cache" / "sota_baselines_v2"
FAMILIES = tuple(sota.BLOCKS)
PARITY, A4, MQAR, VISION, ETT, LUNAR = (
    "Parity", "A4", "MQAR-256", "Patch-CIFAR-10", "ETTm1-H96", "LunarLander-v3"
)
TASKS = (MQAR, VISION, PARITY, A4, ETT, LUNAR)
SEEDS = (0, 1, 2)
CHUNK = 32
COMPILE_FAILED = 78
CIFAR_SPLIT_SEED = 42000017
LUNAR_VALID_SEED_OFFSET = 1000


@lru_cache(maxsize=1)
def protocol():
    # The official WSL launcher also supplies the locally built Box2D dependencies.
    deps = ROOT / ".cache" / "axiomnet_v2" / "deps"
    if platform.system() == "Linux" and deps.is_dir():
        sys.path.append(str(deps))
    return import_module("runs.neurofield_v2.run_suite")


def source_stamp(v2):
    modules = (sota, v2, v2.v1, v2.train, v2.vision, v2.TRACK, v2.recipe,
               v2.recipe.v3, v2.recipe.v3.public, import_module("sequence_data"),
               import_module("neurograph_v3.protocol_ng"), import_module("neurograph_v4.protocol_ng"))
    paths = {Path(module.__file__).resolve() for module in modules}
    paths.update((Path(__file__).resolve(), RESEARCH / "ortho_bench/spec.json",
                  RESEARCH / "public_benchmark.py", RESEARCH / "public_benchmark_models.py"))
    paths.update(RESEARCH / "runs" / name for name in (
        "neurofield_v5/run_suite.py",
        "axiomnet_v1/control.py", "axiomnet_v1/common.py",
        "axiomnet_public_suite_v1/fair_models.py",
    ))
    return {path.relative_to(ROOT).as_posix(): v2.vision.digest(path) for path in sorted(paths)}


def runtime():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("A training worker requires exactly one visible CUDA device")
    device = torch.cuda.get_device_properties(0)
    system = platform.system()
    remote = system == "Windows" and "RTX 5070 Ti" in device.name
    local = (system == "Linux" and platform.machine() in ("aarch64", "arm64")
             and "microsoft" in platform.release().lower() and "N1X" in device.name)
    if not (local or remote):
        raise RuntimeError(f"Unsupported benchmark host: {platform.platform()} / {device.name}")

    from torch._inductor import config

    if remote and hasattr(config, "use_static_cuda_launcher"):
        config.use_static_cuda_launcher = False
    ng3 = import_module("neurograph_v3.protocol_ng")
    host = ng3.hardware(allow_remote_gpu=remote)
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,uuid,pci.bus_id,driver_version", "--format=csv,noheader",
    ], encoding="utf-8").splitlines()
    matches = [part for row in rows if (part := [item.strip() for item in row.split(",")])[0] == device.name]
    if len(matches) > 1:
        selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if selected.startswith("GPU-"):
            matches = [part for part in matches if part[1].startswith(selected)]
    if len(matches) != 1:
        raise RuntimeError(f"Could not identify the single visible benchmark GPU: {rows}")
    name, uuid, bus, driver = matches[0]
    host.update(gpu_identity=dict(name=name, uuid=uuid, pci_bus_id=bus, driver_version=driver),
                hostname=platform.node(), os_release=platform.release(), cpu=platform.processor(),
                static_cuda_launcher=getattr(config, "use_static_cuda_launcher", None),
                nvidia_tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"))
    return ("rtx5070ti" if remote else "n1x"), host


def chunked(forward, x, state=None, reset=None, cache=False):
    if x.ndim != 3 or x.size(1) <= CHUNK:
        return forward(x, state, reset, cache)
    batch, steps, _ = x.shape
    if reset is not None and reset.shape not in ((batch,), (batch, steps)):
        raise ValueError(f"expected reset shape {(batch, steps)} or {(batch,)}, got {tuple(reset.shape)}")
    outputs = []
    for start in range(0, steps, CHUNK):
        if reset is not None and reset.ndim == 2:
            cut = reset[:, start:start + CHUNK]
        else:
            cut = reset if start == 0 else None
        output, state = forward(x[:, start:start + CHUNK], state, cut, cache)
        outputs.append(output)
    return torch.cat(outputs, dim=1), state


def compiled_core(forward, attention):
    compiled = torch.compile(forward, dynamic=False, fullgraph=True,
                             options={"triton.cudagraphs": False})
    if attention:
        return compiled

    def forward_chunks(x, state=None, reset=None, cache=False):
        return chunked(compiled, x, state, reset, cache)

    return forward_chunks


def accelerate(core):
    forward = core.forward
    optimized = compiled_core(forward, core.attention)

    def dispatch(x, state=None, reset=None, cache=False):
        # PPO keeps the original copy of its policy on the CPU for simulator rollouts.
        call = optimized if x.is_cuda else forward
        return call(x, state, reset, cache)

    core.forward = dispatch


def check_core(core, candidate):
    device = next(core.parameters()).device
    x = torch.randn(3, CHUNK + 3, core.width, device=device, requires_grad=True)
    reset = torch.zeros(x.shape[:2], dtype=torch.bool, device=device)
    reset[0, (0, CHUNK)], reset[1, 7] = True, True
    with torch.no_grad():
        _, initial = core(torch.randn(3, 4, core.width, device=device))
    targets = (x, *core.parameters())
    ref, state = core(x, initial, reset)
    actual, candidate_state = candidate(x, initial, reset)
    for a, b in zip((ref, *state), (actual, *candidate_state), strict=True):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    # Include the carried state in backprop, as later chunks and PPO consume it.
    def with_gradient(y, values):
        return (y, *(value for value in values if value.is_floating_point()))

    expected = with_gradient(ref, state)
    measured = with_gradient(actual, candidate_state)
    upstream = tuple(torch.randn_like(value) / math.sqrt(value.numel()) for value in expected)
    reference_grad = torch.autograd.grad(expected, targets, upstream)
    actual_grad = torch.autograd.grad(measured, targets, upstream)
    for a, b in zip(reference_grad, actual_grad, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    with torch.no_grad():
        fresh, fresh_state = core(x[:1, CHUNK:], None)
        torch.testing.assert_close(actual[:1, CHUNK:], fresh, atol=1e-4, rtol=1e-4)
        for a, b in zip(candidate_state, fresh_state, strict=True):
            torch.testing.assert_close(a[:1], b, atol=1e-4, rtol=1e-4)


def core_of(model, task):
    return model.core if task == LUNAR else model.backbone


def verify_cpu(families, tasks, counts):
    torch.set_num_threads(1)
    with torch.device("cpu"):
        for family in families:
            for task in tasks:
                torch.random.default_generator.manual_seed(20261205)
                sota.check_model(family, task, counts[family, task])
                if family != "RoPE-Transformer":
                    core = core_of(sota.make_sota_model(family, task), task)
                    check_core(core, lambda *args: chunked(core.forward, *args))
                print(f"PASS {family} / {task}", flush=True)
        if "RoPE-Transformer" in families:
            sota.check_stream(sota.SequenceAdapter("RoPE-Transformer", sota.Config(16, 2, 32, 4), 4))


class TrainingGraphs:
    """Use the official training capture for each shape, including the remainder batch."""

    def __init__(self, capture, step, counts=None):
        self.capture_step = capture
        self.step = step
        self.graphs = {}
        self.counts = dict(eager=0, watch=0, captures=0, replays=0)
        if counts is not None:
            self.counts.update(counts)

    def __call__(self, *inputs, eligible=True):
        key = tuple(None if x is None else (x.shape, x.dtype, x.device) for x in inputs)
        if key not in self.graphs:
            graph = self.capture_step(SimpleNamespace(watch=False, topology_version=0), self.step)
            graph.counts = self.counts
            self.graphs[key] = graph
        return self.graphs[key](*inputs)


def cifar_validation(data):
    validation = copy(data)
    generator = torch.Generator().manual_seed(CIFAR_SPLIT_SEED)
    valid = torch.randperm(len(data.y), generator=generator)[:5000].to(data.y.device)
    mask = torch.ones(len(data.y), device=data.y.device, dtype=torch.bool)
    mask[valid] = False
    validation.train, validation.y = data.train[mask], data.y[mask]
    validation.test = data.normalize(data.train[valid, 4:36, 4:36].permute(0, 3, 1, 2))
    validation.test_y = data.y[valid]
    return validation


def supervised(v2, task, seed, path, factory, count, rate, validation_only):
    v1, vision = v2.v1, v2.vision

    class Run(v2.Supervised):
        def __init__(self):
            super().__init__(task, seed, path, factory, count, rate)
            self.runner = TrainingGraphs(v1.recipe.CudaTrainingStep, self.update, self.runner.counts)

        def finish(self, steps, evaluate):
            self.runner.graphs.clear()
            self.runner.step = None
            if validation_only and task != VISION:
                evaluate = dict
            return super().finish(steps, evaluate)

    if task == VISION:
        data = v1.vision_data()
        if validation_only:
            data = cifar_validation(data)
        # The official vision loop reads the module's LR for the cosine schedule.
        with patch.object(vision, "LR", rate):
            run = Run()
            result = v1.cifar(run, data)
        result["dataset_sha256"] = data.sha256
    else:
        run = Run()
        if task == MQAR:
            result = v1.mqar(run)
        elif task == ETT:
            result = v2.forecast(run, v2.forecast_data())
        else:
            result = v1.tracking(run)
    return result, run.best


def lunar(v2, seed, path, factory, rate, validation_only, backend):
    control = import_module("control")
    control.configure(seed, "cuda", 1)
    torch.cuda.reset_peak_memory_stats()
    model = factory()
    v1 = v2.v1
    official = v2.SETTINGS[LUNAR][3]
    args = argparse.Namespace(task="lunar", family=model.family, seed=seed, updates=None,
                              envs=64, episodes=32, device="cuda", cache=path, graph=True, archived=False)
    evaluate = control.evaluate
    evaluation_start = None
    graphs = None

    class Updater(control.Updater):
        def __init__(self, trained, device, graph):
            # control.train_and_score deep-copies the CPU rollout policy before updating.
            if backend == "compile":
                accelerate(trained.core)
            super().__init__(trained, device, graph)
            self.scaled_lr = self.lr.clone() if rate != official else None
            self.runner = TrainingGraphs(v1.recipe.CudaTrainingStep, self.step)
            nonlocal graphs
            graphs = self.runner

        def step(self, *inputs):
            if self.scaled_lr is not None:
                torch.mul(self.lr, rate / official, out=self.scaled_lr)
                self.opt.param_groups[0]["lr"] = self.scaled_lr
            return super().step(*inputs)

        def __call__(self, *inputs):
            return self.runner(*inputs)

    def score(options, policy, regime):
        nonlocal evaluation_start
        if evaluation_start is None:
            evaluation_start = time.monotonic()
            if graphs is not None:
                graphs.graphs.clear()
                graphs.step = None
        if validation_only:
            options = copy(options)
            options.seed += LUNAR_VALID_SEED_OFFSET
        return evaluate(options, policy, regime)

    regimes = control.REGIMES | {"lunar": ("nominal",)} if validation_only else control.REGIMES
    with patch.multiple(control, policy_for=lambda *_: model, Updater=Updater, evaluate=score, REGIMES=regimes):
        control.train_and_score(args, f"{LUNAR} {model.family} s{seed}", path)
    row = v1.read(path / "summary.json")
    episodes = row.pop("regimes")
    row.update(test={key: value["mean"] for key, value in episodes.items()}, episodes=episodes,
               gradient_steps=513 * 8, elapsed_seconds=row["history"][-1]["elapsed"] +
               time.monotonic() - evaluation_start,
               peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    if graphs is not None:
        row["cuda_graph"] = graphs.counts
    return row, path / "checkpoint.pt"


def rates_for(args, task, official):
    if args.lr_grid is not None:
        return sorted(set(args.lr_grid or [official / 2, official, official * 2]))
    return [args.lr if args.lr is not None else official]


def cell_profile(args, family, task, seed, v2, counts, stamp):
    official = v2.SETTINGS[task][3]
    spec = sota.TASKS[task]
    if spec.budget != v2.SETTINGS[task][2]:
        raise ValueError(f"Budget disagrees with NeuroField v5 for {task}")
    return dict(family=family, task=task, seed=seed, parameters=counts[family, task], budget=spec.budget,
                architecture=sota.GEOMETRY[family][task]._asdict(), official_lr=official,
                lr_candidates=rates_for(args, task, official), lr_grid=args.lr_grid is not None,
                requested_backend=args.backend, source_stamp=stamp)


def validation_value(task, row):
    if task == VISION:
        return row["test"]["top1"]
    if task == LUNAR:
        return row["test"]["nominal"]
    return row["validation"]


def test_cases(v2, task):
    if task == VISION:
        return ("top1",)
    if task == ETT:
        return ("clean", "sensor_stress")
    if task == LUNAR:
        return v2.v1.REGIMES
    if task == MQAR:
        return ("L256", "L512")
    return tuple(f"L{length}" for length in v2.TRACK.LENGTHS[task])


def run_trial(path, profile, backend, host, v2):
    family, task, seed = (profile[key] for key in ("family", "task", "seed"))
    v1 = v2.v1
    before = v1.gpu_sample()
    started = time.monotonic()

    def factory():
        model = sota.make_sota_model(family, task)
        if backend == "compile" and task != LUNAR:
            accelerate(core_of(model, task))
        return model

    extra = {}
    if task == ETT:
        extra["dataset_sha256"] = v2.task_data(ETT)["ETTm1.csv"]
    elif task == LUNAR:
        extra["environment"] = v2.task_data(LUNAR)

    def train_one(target, rate, validation_only=False):
        target.mkdir(parents=True, exist_ok=True)
        if task == LUNAR:
            return lunar(v2, seed, target, factory, rate, validation_only, backend)
        return supervised(v2, task, seed, target, factory, profile["parameters"], rate, validation_only)

    rates = profile["lr_candidates"]
    finalists = path / "official"
    if profile["lr_grid"]:
        scores = []
        for index, rate in enumerate(rates):
            candidate = path / f"lr_{index}"
            evidence = candidate / "validation.json"
            if evidence.exists():
                score = v1.read(evidence)["score"]
            else:
                row, _ = train_one(candidate, rate, validation_only=True)
                score = validation_value(task, row)
                v1.write(evidence, dict(lr=rate, score=score))
            if not math.isfinite(score):
                raise FloatingPointError(f"Non-finite LR validation score for {task} at {rate}")
            scores.append(dict(lr=rate, score=score))
        official = profile["official_lr"]
        direction = 1 if task == ETT else -1
        winner = min(range(len(rates)), key=lambda i: (direction * scores[i]["score"],
                                                        abs(math.log(rates[i]) - math.log(official)), rates[i]))
        rate = rates[winner]
        extra["lr_selection"] = dict(
            validation=scores, metric={ETT: "mse", VISION: "top1", LUNAR: "nominal_mean_return"}.get(task, "accuracy"),
            scope={VISION: {"train_holdout": 5000, "split_seed": CIFAR_SPLIT_SEED},
                   LUNAR: {"regime": "nominal", "episodes": 32, "seed_offset": LUNAR_VALID_SEED_OFFSET}}
            .get(task, "official_validation"))
        # The winning checkpoint is already trained on the official data except for CIFAR.
        if task != VISION:
            finalists = path / f"lr_{winner}"
    else:
        rate = rates[0]

    row, checkpoint = train_one(finalists, rate)
    if set(row["test"]) != set(test_cases(v2, task)):
        raise ValueError(f"Incomplete official evaluation for {task}: {tuple(row['test'])}")
    row.update(profile, **extra, lr=rate, runtime=host, backend=backend, gpu_before=before,
               gpu_after=v1.gpu_sample(), checkpoint_sha256=v2.vision.digest(checkpoint),
               current_invocation_seconds=time.monotonic() - started)
    return row


def compilation_error(error):
    from torch._dynamo import exc as dynamo
    from torch._inductor import exc as inductor

    if isinstance(error, (dynamo.BackendCompilerFailed, dynamo.Unsupported, inductor.InductorError,
                          torch.OutOfMemoryError)):
        return True
    return isinstance(error, RuntimeError) and any(
        reason in str(error).lower() for reason in (
            "operation not permitted when stream is capturing", "cuda error: stream capture",
            "operation failed due to a previous error during capture", "cuda driver error: invalid argument",
        )
    )


def worker(args, v2, counts, stamp):
    family, task, seed = args.families[0], args.tasks[0], args.seeds[0]
    v1 = v2.v1
    path = args.cache / family / task / f"s{seed}"
    destination = path / "result.json"
    profile = cell_profile(args, family, task, seed, v2, counts, stamp)
    with v1.trial_lock(path):
        if destination.is_file():
            row = v1.read(destination)
            if any(row.get(key) != value for key, value in profile.items()):
                raise ValueError(f"Different recipe at {destination}; use --cache for a separate experiment")
            if set(row["test"]) != set(test_cases(v2, task)):
                raise ValueError(f"Incomplete evaluation in {destination}")
            print(f"SKIP {family} / {task} / s{seed}: {destination}", flush=True)
            return 0
        protocol_file = path / "protocol.json"
        if protocol_file.exists() and v1.read(protocol_file) != profile:
            raise ValueError(f"Different resume recipe at {path}; use --cache for a separate experiment")

        tag, host = runtime()
        torch._dynamo.config.recompile_limit = 128
        torch._dynamo.config.accumulated_recompile_limit = 512
        backend = args.worker_backend
        # Backend and runtime each own their checkpoints. Failed graph capture can
        # leave an invalid CUDA context, so only a fresh process may use fallback.
        runtime_id = sha256(json.dumps(host, sort_keys=True).encode()).hexdigest()[:20]
        attempt = path / f"{tag}_{runtime_id}" / backend
        failure = attempt / "compile_failure.json"
        if args.backend == "auto" and backend == "compile" and failure.exists():
            return COMPILE_FAILED
        with v1.trial_lock(ROOT / ".cache" / "ortho_bench" / f"gpu_{tag}"):
            v1.write(protocol_file, profile)
            try:
                row = run_trial(attempt, profile, backend, host, v2)
            except Exception as error:
                if args.backend != "auto" or backend != "compile" or not compilation_error(error):
                    raise
                reason = f"{type(error).__name__}: {error}"
                v1.write(failure, {"reason": reason[:16000]})
                print(f"{family} / {task} / s{seed}: compile failed, retrying with CUDA Graph in a fresh process\n"
                      f"{reason}", file=sys.stderr, flush=True)
                return COMPILE_FAILED
            fallback = attempt.parent / "compile" / "compile_failure.json"
            if args.backend == "auto" and backend == "cuda-graph" and fallback.exists():
                row["compile_fallback"] = v1.read(fallback)["reason"]
            v1.write(destination, row)
            print(f"DONE {family} / {task} / s{seed}: {row['test']} at lr={row['lr']:g}", flush=True)
    return 0


def positive_lr(text):
    rate = float(text)
    if not math.isfinite(rate) or rate <= 0:
        raise argparse.ArgumentTypeError("learning rates must be finite and positive")
    return rate


def setup_worker_environment():
    os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("PYTHONHASHSEED", "0")
    if platform.system() == "Linux" and "microsoft" in platform.release().lower():
        # Keep compiler temporaries on WSL's native filesystem.
        cache = Path.home() / ".cache" / "agtc-sota-baselines-v2"
        for variable, name in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"),
                               ("CUDA_CACHE_PATH", "cuda")):
            os.environ.setdefault(variable, str(cache / name))


def launch(args, family, task, seed):
    command = [sys.executable, "-X", "utf8", "-B", "-u", "-m", "ortho_bench.run_sota_v2", "run",
               "--families", family, "--tasks", task, "--seeds", str(seed),
               "--cache", str(args.cache.resolve()), "--backend", args.backend]
    if args.lr is not None:
        command.extend(("--lr", str(args.lr)))
    if args.lr_grid is not None:
        command.extend(("--lr-grid", *map(str, args.lr_grid)))
    backends = ("compile", "cuda-graph") if args.backend == "auto" else (args.backend,)
    for backend in backends:
        completed = subprocess.run([*command, "--worker-backend", backend], cwd=RESEARCH)
        if args.backend == "auto" and backend == "compile" and completed.returncode == COMPILE_FAILED:
            continue
        completed.check_returncode()
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("geometry", help="check every family/task parameter budget on meta")
    verify = commands.add_parser("verify", help="check CPU forward, backward and reset semantics")
    run = commands.add_parser("run", help="run each family/task/seed in a fresh CUDA subprocess")
    for command in (verify, run):
        command.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
        command.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    run.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    run.add_argument("--cache", type=Path, default=CACHE, help="use a distinct directory for another recipe")
    run.add_argument("--backend", choices=("auto", "compile", "cuda-graph"), default="auto",
                     help="auto tries static Inductor compilation with CUDA Graph, then CUDA Graph alone")
    run.add_argument("--dry-run", action="store_true", help="print the resolved CPU-only plan")
    run.add_argument("--worker-backend", choices=("compile", "cuda-graph"), help=argparse.SUPPRESS)
    rate = run.add_mutually_exclusive_group()
    rate.add_argument("--lr", type=positive_lr)
    rate.add_argument("--lr-grid", nargs="*", type=positive_lr,
                      help="select on validation only; defaults to half, official, and double per task")
    args = parser.parse_args()
    counts = sota.geometry()
    if args.command == "geometry":
        print(f"{'Family':<17} {'Task':<16} {'W/D/I/H':<14} {'Parameters':>10} {'Budget':>9} {'Delta':>8}")
        for (family, task), count in counts.items():
            config = "/".join(map(str, sota.GEOMETRY[family][task]))
            budget = sota.TASKS[task].budget
            print(f"{family:<17} {task:<16} {config:<14} {count:>10,} {budget:>9,} {count / budget - 1:>+8.2%}")
        return 0
    families, tasks = list(dict.fromkeys(args.families)), list(dict.fromkeys(args.tasks))
    if args.command == "verify":
        verify_cpu(families, tasks, counts)
        return 0
    seeds = list(dict.fromkeys(args.seeds))
    if args.worker_backend or args.dry_run:
        if args.worker_backend and (args.dry_run or len(families) * len(tasks) * len(seeds) != 1
                                    or args.backend not in ("auto", args.worker_backend)):
            parser.error("invalid internal worker configuration")
        v2 = protocol()
        stamp = source_stamp(v2)
        if args.worker_backend:
            return worker(args, v2, counts, stamp)
        for family in families:
            for task in tasks:
                for seed in seeds:
                    profile = cell_profile(args, family, task, seed, v2, counts, stamp)
                    print(json.dumps(dict(family=family, task=task, seed=seed,
                                          parameters=profile["parameters"], budget=profile["budget"],
                                          lr=profile["lr_candidates"], backend=args.backend,
                                          test=test_cases(v2, task),
                                          result=str(args.cache / family / task / f"s{seed}" / "result.json"))))
        return 0
    setup_worker_environment()
    for family in families:
        for task in tasks:
            for seed in seeds:
                launch(args, family, task, seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
