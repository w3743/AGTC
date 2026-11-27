"""Export every trained checkpoint and benchmark the same fixtures on both CPU hosts."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path


ROOT = Path('runs/freetopo_core_v1')
FLAGS = ('-std=c++20', '-O3', '-march=native')
SEEDS = (0, 1, 2)


def write_json(path, data):
    staged = path.with_suffix('.json.tmp')
    staged.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf8')
    staged.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def generate(root, native, seeds):
    from dataclasses import fields

    import numpy as np
    import torch

    from freetopo_core_v1_data import Batch, Fleet
    from freetopo_core_v1_export import export, fixture
    from freetopo_core_v1_train import CONTINUAL, MODELS, checkpoint_path, load_checkpoint

    torch.set_num_threads(2)
    manifest_path = native / 'freetopo_core_v1_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8')) if manifest_path.exists() else []
    for seed in seeds:
        manifest = [r for r in manifest if r['seed'] != seed]
        fleet = Fleet(seed)
        seed_folder = root / f'freetopo_core_v1_seed{seed}'
        for stage in range(3):
            rng = np.random.default_rng(74800 + seed * 10 + stage)
            components = [fleet.sample(4, 1024, rng, stage=regime, event_stage=stage, split='stress', arrival='dispersed_1of8')
                          for regime in (range(stage + 1) if stage == 2 else (stage,) * 3)]
            batch = Batch(*(torch.cat([getattr(b, key.name) for b in components]) for key in fields(Batch)))
            input_hash = hashlib.sha256(batch.x.numpy().tobytes()).hexdigest()
            for name in MODELS if stage == 0 else CONTINUAL:
                source = checkpoint_path(seed_folder, name, stage)
                model = load_checkpoint(source)
                stub = f'freetopo_core_v1_seed{seed}_{name}_stage{stage}'
                binary = native / (stub + '.ftbin')
                case = native / (stub + '.ftcase')
                export(model, binary)
                fixture(model, batch, case)
                manifest.append(dict(seed=seed, model=name, stage=stage, stem=stub, frames=batch.x.shape[0] * batch.x.shape[1],
                                     queries=batch.query.shape[-1], checkpoint_sha256=digest(source),
                                     weights_sha256=digest(binary), fixture_sha256=digest(case), input_sha256=input_hash))
        write_json(manifest_path, manifest)
        print(f'export seed={seed} complete', flush=True)


def snapshot():
    if os.name == 'nt':
        query = ('Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,'
                 'CurrentClockSpeed,MaxClockSpeed,LoadPercentage | ConvertTo-Json -Compress')
        cpu = subprocess.check_output(['powershell.exe', '-NoProfile', '-Command', query], text=True).strip()
        return {'cpu': json.loads(cpu)}
    sys = Path('/sys/devices/system/cpu')
    load = Path('/proc/loadavg').read_text().strip()
    return {'cpu': subprocess.check_output(['lscpu'], text=True).strip(), 'loadavg': load,
            'scaling_cur_freq_khz': {p.parts[-3]: p.read_text().strip() for p in sys.glob('cpu[0-9]*/cpufreq/scaling_cur_freq')}}


def benchmark(native, compiler, target, repeats):
    if (target == 'arm64' and platform.machine().lower() not in ('aarch64', 'arm64')) or (
            target == 'x86_64' and platform.machine().lower() not in ('x86_64', 'amd64')):
        raise RuntimeError(f'wrong host for {target}: {platform.machine()}')
    binary = (native / ('freetopo_core_v1_bench_' + target + ('.exe' if os.name == 'nt' else ''))).resolve()
    env = os.environ.copy()
    if os.name == 'nt':
        env['PATH'] = str(Path(compiler).parent) + os.pathsep + env['PATH']
    subprocess.run([compiler, *FLAGS, 'freetopo_core_v1_bench.cpp', '-o', str(binary)], check=True, env=env)
    version = subprocess.check_output([compiler, '--version'], text=True, env=env).splitlines()[0]
    compiler_arch = subprocess.check_output([compiler, '-dumpmachine'], text=True, env=env).strip()
    expected = 'aarch64' if target == 'arm64' else 'x86_64'
    if not compiler_arch.startswith(expected):
        raise RuntimeError(f'unexpected compiler target: {compiler_arch}')
    records = json.loads((native / 'freetopo_core_v1_manifest.json').read_text(encoding='utf8'))
    if len(records) != 39 or {r['seed'] for r in records} != set(SEEDS):
        raise RuntimeError('Expected 39 trained checkpoints across seeds 0, 1, 2')
    out = ROOT / f'freetopo_core_v1_native_{target}.json'
    summary = dict(platform=platform.platform(), architecture=platform.machine(), compiler=version,
                   compiler_arch=compiler_arch, flags=FLAGS, repeats=repeats, hardware_before=snapshot(),
                   timed='Runtime::step and Runtime::read with three queries, steady_clock, one warmup',
                   source_sha256={name: digest(Path(name)) for name in ('freetopo_core_v1_runtime.hpp', 'freetopo_core_v1_bench.cpp')},
                   results=[])
    timings = ROOT / ('freetopo_core_v1_timings_' + target)
    timings.mkdir(exist_ok=True)
    for r in records:
        stem = r['stem']
        weights, case = [native / (stem + ext) for ext in ('.ftbin', '.ftcase')]
        assert digest(weights) == r['weights_sha256'] and digest(case) == r['fixture_sha256']
        raw = timings / (stem + '.csv')
        result = subprocess.run([str(binary), str(weights), str(case), str(repeats), str(raw)],
                                capture_output=True, text=True, env=env)
        if result.returncode:
            raise RuntimeError(f'{stem}: {result.stdout} {result.stderr}')
        measured = json.loads(result.stdout)
        assert measured['pass'] and measured['wake_mismatches'] == 0
        assert max(measured['max_logits'], measured['max_physical']) < 1e-5
        assert measured['all']['n'] == r['frames'] * repeats
        with raw.open('rb') as source, gzip.open(raw.with_suffix('.csv.gz'), 'wb') as dest:
            shutil.copyfileobj(source, dest)
        raw.unlink()
        summary['results'].append(dict(**r, **{('runtime_stage' if key == 'stage' else key): value for key, value in measured.items()}))
        write_json(out, summary)
        print(f'{target} {stem} parity={max(measured["max_logits"], measured["max_physical"]):.3g} '
              f'all_p99_us={measured["all"]["p99_us"]:.2f}', flush=True)
    summary['hardware_after'] = snapshot()
    write_json(out, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('export', 'bench'))
    parser.add_argument('--formal', type=Path, default=ROOT / 'freetopo_core_v1_formal')
    parser.add_argument('--native', type=Path, default=ROOT / 'freetopo_core_v1_fixtures')
    parser.add_argument('--target', choices=('arm64', 'x86_64'))
    parser.add_argument('--compiler', default='g++')
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    if args.action == 'export':
        args.native.mkdir(parents=True, exist_ok=True)
        generate(args.formal, args.native, args.seeds)
    elif args.target and args.repeats > 0:
        benchmark(args.native, args.compiler, args.target, args.repeats)
    else:
        parser.error('bench requires --target and positive --repeats')
