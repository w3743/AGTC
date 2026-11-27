"""Fit and evaluate EdgeSelfGen-Adv entirely on local WSL2 ARM64 N1X."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

DRAW_COUNT = 4096


def call(command, **options):
    return subprocess.run(list(map(str, command)), check=True, **options)


def capture(*command, **options):
    return call(command, capture_output=True, text=True, **options).stdout.strip()


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def nominal_training(root, scale, compiler, resume):
    import torch
    from torch import nn
    import edge_scale_v1_gate as gate
    import edge_scale_v1_train as train
    from edge_scale_v1_model import X, W, R, make

    if not torch.cuda.is_available() or "N1X" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Local N1X required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    scale.mkdir(parents=True, exist_ok=True)
    native = compiler.resolve()
    if not native.exists():
        raise FileNotFoundError(native)
    gate.RUN = train.RUN = scale
    gate.EXE = scale.parent / "scale_bench"
    call([native, "-std=c++20", "-O3", "-march=native", "-ffp-contract=off",
          root / "edge_scale_v1_bench.cpp", "-o", gate.EXE])

    def matched_model(kind, seed):
        model = make(kind, seed)
        if kind == 3:
            size = 59
            model.drive, model.time, model.gate = (nn.Linear(R, size) for _ in range(3))
            model.mix = nn.Linear(size, W)
            model.decay = nn.Parameter(torch.linspace(-.9, .9, size))
            with torch.no_grad():
                model.time.bias.copy_(torch.linspace(-1.2, -4.8, size))
        if kind == 4:
            model.up, model.down = nn.Linear(W, 20), nn.Linear(20, W)
        return model

    train.make = matched_model
    settings = dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                    steps=train.STEPS, batch=train.BATCH, episodes_per_seed=train.EPISODES,
                    fit_regimes=[0], dropout=.10, noise_sd=.038, curriculum=False,
                    ssm_width=59, transformer_ff_width=20, data={}, models=[])
    for seed in range(3):
        data, positions, distribution = train.dataset(seed)
        settings["data"][seed] = distribution
        for kind in range(5):
            record = scale / f"train_s{seed}_m{kind}.json"
            weights = scale / f"stage0_s{seed}_m{kind}.bin"
            if not (resume and record.is_file() and weights.is_file()):
                train.fit(seed, kind, data, positions)
            settings["models"].append(json.loads(record.read_text()))
        del data, positions
    write_json(scale / "training.json", settings)


def standardized(x, train):
    return (x - x[train].mean(axis=0)) / x[train].std(axis=0).clip(min=1.e-8)


def physical_classifier(x, labels, train, test, hidden, seed):
    rng = np.random.default_rng(seed)
    p = x.shape[1]
    layers = [p, hidden, 5] if hidden else [p, 5]
    weights = [rng.normal(0, d**-.5, (d, out)) for d, out in zip(layers, layers[1:])]
    bias = [np.zeros(out) for out in layers[1:]]
    for i in range(1440):
        rows = rng.choice(train, size=100, replace=False)
        z = [x[rows]]
        for w, b in zip(weights, bias):
            z.append(z[-1] @ w + b)
            if len(z) < len(layers):
                z[-1] = np.tanh(z[-1])
        logits = z[-1]
        probability = np.exp(logits - logits.max(axis=1, keepdims=True))
        probability /= probability.sum(1, keepdims=True)
        probability[np.arange(len(rows)), labels[rows]] -= 1
        grad = probability / len(rows)
        for depth in reversed(range(len(weights))):
            lower = (grad @ weights[depth].T) * (1 - z[depth]**2)
            weights[depth] -= .045 * (z[depth].T @ grad + .002 * weights[depth])
            bias[depth] -= .045 * grad.sum(0)
            grad = lower
    z = x[test]
    for depth, (w, b) in enumerate(zip(weights, bias)):
        z = z @ w + b
        if depth != len(weights) - 1:
            z = np.tanh(z)
    pred = np.argmax(z, axis=1)
    matrix = np.zeros((5, 5), dtype=int)
    np.add.at(matrix, (labels[test], pred), 1)
    return dict(accuracy=float(np.trace(matrix) / len(test)), confusion=matrix.tolist())


def probe_audit(fixture, metadata):
    windows = np.fromfile(fixture, dtype="<f4").reshape(-1, 128, 18)
    paired_rows = metadata["paired_streams"] * 5
    paired = windows[:paired_rows].reshape(-1, 5, 128, 18)
    assert np.array_equal(paired, np.broadcast_to(paired[:, :1], paired.shape))
    assert metadata["mismatched_frames"] == 0 and metadata["overlap_error"] < 1.e-6
    x = windows[paired_rows:].astype(np.float64)
    assert len(x) == metadata["independent_windows"]
    m = x.mean(axis=1, keepdims=True)
    z = x - m
    var = (z * z).mean(axis=1)
    autocorr = [np.mean(z[:, t:] * z[:, :-t], axis=1) / var.clip(min=1.e-10)
                for t in (1, 2, 4, 8, 16, 32)]
    cov = (z.transpose(0, 2, 1) @ z) / z.shape[1]
    i, j = np.triu_indices(18, k=1)
    features = np.concatenate([m[:, 0], var, *autocorr, cov[:, i, j],
                               (x[:, ::4] == 0).mean(axis=1), x[:, ::4].reshape(len(x), -1)], axis=1)
    trials = np.random.default_rng(294573).permutation(len(x) // 5)
    rows = np.arange(len(x)).reshape(-1, 5)[trials].ravel()
    train, test = rows[:2500], rows[2500:]
    labels = np.tile(np.arange(5), len(x) // 5)
    features = standardized(features, train)
    models = {label: physical_classifier(features, labels, train, test, hidden, 242149)
              for label, hidden in (("linear_softmax", 0), ("tanh_MLP", 32))}
    return dict(metadata, train_windows=len(train), test_windows=len(test), independent_by_replay_seed=True,
                max_mean_difference=0, max_variance_difference=0, max_acf_difference=0,
                chance=.2, classifiers=models, feature_dim=features.shape[1],
                pass_chance_gate=all(.17 <= m["accuracy"] <= .23 for m in models.values()))


def topology_audit(raw):
    stats = []
    for seed in range(3):
        rng = np.random.default_rng(58239 + seed)
        with np.load(raw / f"sym_s{seed}.npz") as checkpoint:
            edge = checkpoint["edges"]
            weight = np.abs(checkpoint["weights"]).astype(np.float64)
            proj = checkpoint["projection"].astype(np.float64)
        source, target = edge // 56, edge % 56
        column = np.arange(len(edge))[:, None]
        projection = proj / np.linalg.norm(proj, axis=-1, keepdims=True).clip(min=1.e-12)
        modality = np.stack([np.square(proj[:, :, sl]).mean(axis=-1)
                             for sl in (slice(0, 18), slice(18, 31), slice(31, 44),
                                        slice(44, 47), slice(47, 48))], axis=-1)
        modality /= np.linalg.norm(modality, axis=-1, keepdims=True).clip(min=1.e-12)
        similarity = [abs(projection @ projection.transpose(0, 2, 1)),
                      modality @ modality.transpose(0, 2, 1)]
        def score(src):
            return np.array([(s[column, src, target] * weight).sum() / weight.sum() for s in similarity])
        observed = score(source)
        null = np.empty((DRAW_COUNT, 2))
        for k in range(DRAW_COUNT):
            perm = np.array([rng.permutation(56) for _ in range(16)])
            null[k] = score(perm[column, source])
        for i, name in enumerate(("projection_alignment", "modality_preference_alignment")):
            stats.append(dict(seed=seed, statistic=name, observed=float(observed[i]),
                              null_mean=float(null[:, i].mean()), null_sd=float(null[:, i].std(ddof=1)),
                              p=float((1 + np.sum(null[:, i] >= observed[i])) / (DRAW_COUNT + 1))))
    monotone = 0.
    for i, item in enumerate(sorted(stats, key=lambda row: row["p"])):
        monotone = max(monotone, item["p"] * (len(stats)-i))
        item["holm_p"] = min(1., monotone)
    return dict(draws=DRAW_COUNT, family_size=len(stats), rows=stats,
                null="independent within-column source-node relabeling, target stubs and weights fixed")


def validate_lifetime(rows, symmetric=False):
    assert len(rows) == (18 if symmetric else 108)
    for seed in range(3):
        for suite in (1, 2):
            schedule = {}
            for tier in (1, 2, 3):
                ref = None
                selected = [r for r in rows if (r["seed"], r["suite"], r["tier"]) == (seed, suite, tier)]
                expected = 1 if symmetric else 5 + (3 if tier == 3 else 0)
                assert len(selected) == expected
                for r in selected:
                    f = r["feedback"]
                    assert f["stale"] == 0 and f["physical"] - f["delivered_physical"] <= 3
                    assert f["labels"] - f["delivered_labels"] <= 1
                    assert sum(g["physical"] for g in r["groups"]) <= f["delivered_physical"]
                    assert sum(g["labels"] for g in r["groups"]) <= f["delivered_labels"]
                    assert all(g["byte_equal"] for g in r["groups"] if g["freeze"])
                    if tier == 1:
                        assert f["physical"] == f["ticks"] and f["labels"] == f["queries"]
                    else:
                        assert abs(5 * f["physical"] - f["ticks"]) < 5
                        assert abs(2 * f["labels"] - f["queries"]) <= 1
                    if tier == 3:
                        assert abs(10 * f["outliers"] - f["physical"]) < 10
                        assert abs(10 * f["flips"] - f["labels"]) < 10
                    else:
                        assert f["outliers"] == f["flips"] == 0
                    identity = (f["mask"], f["fingerprint"])
                    ref = identity if ref is None else ref
                    assert identity == ref
                schedule[tier] = ref
            assert schedule[2][0] == schedule[3][0] and schedule[2][1] != schedule[3][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    scale, out = args.scale.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    candidates = root.parent.parent
    exe = out / "edge_adversarial_v1_arm"
    if platform.machine() != "aarch64" or "wsl" not in platform.release().lower():
        raise RuntimeError("Run on local WSL2 ARM64")
    gpu = capture("nvidia-smi", "--query-gpu=name,driver_version,memory.total,temperature.gpu",
                  "--format=csv,noheader")
    if "N1X" not in gpu:
        raise RuntimeError("Local RTX Spark N1X required")
    python = os.sys.executable
    if args.phase in ("all", "train"):
        nominal_training(root, scale, args.compiler, args.resume)
        sym_files = [out / f"sym_s{s}.{ext}" for s in range(3) for ext in ("npz", "bin")]
        sym_files += [out / f"sym_train_s{s}.json" for s in range(3)]
        if not (args.resume and all(p.is_file() for p in sym_files)):
            call([python, "-u", root / "edge_adversarial_v1_symmetry.py", scale, out], cwd=root)
    if args.phase == "train":
        return
    built = [args.compiler, "-std=c++20", "-O3", "-march=native", "-ffp-contract=off",
             root / "edge_adversarial_v1_bench.cpp", "-o", exe]
    commands = []
    def run(command):
        commands.append(list(map(str, command)))
        print("run", command[0], *command[1:3], flush=True)
        call(command, cwd=root)
    def git(*params):
        return capture("git", "-C", candidates, *params, timeout=15)
    gpu_state = capture("nvidia-smi", "--query-compute-apps=process_name", "--format=csv,noheader")
    if any("python" in line.lower() for line in gpu_state.splitlines()):
        raise RuntimeError("RTX CUDA Python compute process already running")
    inputs = {p.name: digest(p) for p in sorted(scale.glob("stage0_s?_m?.bin"))}
    data = {p.name: digest(p) for p in sorted(scale.glob("nominal_s?.bin"))}
    assert len(inputs) == 15 and len(data) == 3
    training = json.loads((scale / "training.json").read_text(encoding="utf-8"))
    assert training["fit_regimes"] == [0] and not training["curriculum"]
    assert training["dropout"] == .10 and training["noise_sd"] == .038
    assert "N1X" in training["gpu"]
    branch = git("branch", "--show-current")
    if branch != "brain/exp-adversarial-stress":
        raise RuntimeError(f"Unexpected research branch {branch!r}")
    revision = git("rev-parse", "HEAD")
    source = sorted(root.glob("edge_adversarial_v1*")) + sorted(root.glob("edge_scale_v1*"))
    measured = {p.name: digest(p) for p in source if p.is_file() and p.name != "edge_adversarial_v1_report.py"}
    run(built)
    run([exe, "macs", scale, out / "macs.json"])
    for mode in ("lifetime", "ood"):
        run([exe, mode, scale, out / f"{mode}_summary.json"])
    lifetime = json.loads((out / "lifetime_summary.json").read_text())
    validate_lifetime(lifetime)
    with TemporaryDirectory(prefix="edge_adversarial_v1_probe_") as tmp:
        fixture, meta = Path(tmp) / "physical.bin", Path(tmp) / "probe_generator.json"
        run([exe, "probe", scale, meta, fixture])
        probe = probe_audit(fixture, json.loads(meta.read_text()))
    write_json(out / "physical_audit.json", probe)
    train_records = [json.loads((out / f"sym_train_s{s}.json").read_text()) for s in range(3)]
    for s, record in enumerate(train_records):
        assert record["dataset_sha256"] == data[f"nominal_s{s}.bin"]
        assert "N1X" in record["gpu"] and record["steps"] == 640
    write_json(out / "sym_training_summary.json", train_records)
    write_json(out / "nominal_training_summary.json", training)
    run([exe, "symmetry", out, out / "symmetry_summary.json"])
    run([exe, "symmetry-lifetime", out, out / "symmetry_lifetime_summary.json"])
    symmetric_lifetime = json.loads((out / "symmetry_lifetime_summary.json").read_text())
    validate_lifetime(symmetric_lifetime, symmetric=True)
    for row in symmetric_lifetime:
        pair = next(r for r in lifetime if (r["seed"], r["suite"], r["tier"], r["model"], r["router"])
                    == (row["seed"], row["suite"], row["tier"], 0, 0))
        assert row["feedback"]["fingerprint"] == pair["feedback"]["fingerprint"]
    run([exe, "symmetry-ood", out, out / "symmetry_ood_summary.json"])
    write_json(out / "topology_null.json", topology_audit(out))
    run([python, "-u", root / "edge_adversarial_v1_parity.py", exe, scale, out, out])
    cpu = min(os.sched_getaffinity(0))
    for run_index in (0, 1):
        for mode in (("bench", "bench-scale") if run_index == 0 else ("bench-scale", "bench")):
            name = "scale" if mode == "bench-scale" else "adv"
            command = ["taskset", "-c", cpu, exe, mode, scale, out / f"arm_{name}_{run_index}_platform.json",
                       out / f"arm_{name}_{run_index}.ns", run_index]
            if mode == "bench":
                command.append(0)
            run(command)
    for kind in range(1, 5):
        run(["taskset", "-c", cpu, exe, "bench", scale, out / f"arm_model_{kind}_platform.json",
             out / f"arm_model_{kind}.ns", 0, kind])
    assert measured == {p.name: digest(p) for p in source if p.name in measured}
    write_json(out / "provenance_manifest.json", dict(
        head_at_evaluation=revision, branch=branch, source_sha256=measured,
        scale_checkpoints=inputs, scale_training_digest=digest(scale / "training.json"),
        nominal_datasets=data, symmetry_checkpoints={p.name: digest(p) for p in sorted(out.glob("sym_s?.bin"))},
        seeds=[0, 1, 2], commands=commands, launch_argv=os.sys.argv, executable=digest(exe), host=platform.node(),
        cpu=capture("lscpu"), pinned_vcpu=cpu, os=platform.platform(), gpu=gpu,
        compiler=capture(args.compiler, "--version"), numpy=np.__version__, python=platform.python_version(),
        compiler_flags=["-std=c++20", "-O3", "-march=native", "-ffp-contract=off"],
        timing_status="CPU per-call monotonic wall time; no synchronous CPU frequency or temperature series",
    ))


if __name__ == "__main__":
    main()
