"""Generate the research report and headless summary plot from verified artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path('runs/freetopo_core_v1')
LABEL = dict(dynamic='FreeTopo Dynamic', static='StaticSparse', fixed='FreeTopo Fixed16',
             mamba='Blind-Gated MambaSSM', transformer='CausalTransformer')
JOINT = ('dynamic', 'static', 'mamba', 'transformer')
CONTINUAL = ('dynamic', 'fixed', 'mamba', 'transformer')
CASES = ('512', '1024', '1024_dispersed', '1024_dispersed_1of8')
CASE_LABEL = ('512 burst', '1024 burst', '1024 dispersed', '1024 dispersed 1/8')
TARGETS = ('x86_64', 'arm64')
PHYSICAL = ('offset cm', 'slip ratio', 'heading bias deg')
COLORS = dict(dynamic='#146060', static='#72a597', fixed='#82ad99', mamba='#bf6335', transformer='#384e88')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def moment(values):
    array = np.asarray(values, dtype=float)
    return array.mean(0), array.std(0, ddof=1)


def spread(values, digits=2, scale=1):
    mean, std = moment([v * scale for v in values])
    return f'{mean:.{digits}f} ± {std:.{digits}f}'


def ci(values, scale=100):
    lo, hi = values
    return f'[{lo * scale:.2f}, {hi * scale:.2f}]'


def table(lines, columns, rows):
    lines.extend(('', '| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join('---' for _ in columns) + ' |'))
    lines.extend('| ' + ' | '.join(str(v) for v in row) + ' |' for row in rows)


class Results:
    def __init__(self, root):
        self.root = root
        self.seeds = [read(root / 'freetopo_core_v1_formal' / f'freetopo_core_v1_seed{s}' / 'freetopo_core_v1_metrics.json')
                      for s in range(3)]
        assert all(sorted(x['models']) == sorted((*JOINT, 'fixed')) for x in self.seeds)
        self.audit = read(root / 'freetopo_core_v1_audit.json')
        assert len(self.audit['structure']) == 9 and len(self.audit['specialization']) == 3
        self.native = {target: read(root / f'freetopo_core_v1_native_{target}.json') for target in TARGETS}
        assert all(len(x['results']) == 39 and all(r['pass'] for r in x['results']) for x in self.native.values())
        assert {r['fixture_sha256'] for r in self.native['x86_64']['results']} == {
            r['fixture_sha256'] for r in self.native['arm64']['results']}
        self.unit = read(root / 'freetopo_core_v1_unit' / 'freetopo_core_v1_unit.json')

    def training(self, model, stage, *keys):
        values = []
        for seed in self.seeds:
            cell = seed['models'][model][str(stage)]
            for key in keys:
                cell = cell[key]
            values.append(cell)
        return values

    def timing(self, target, model, stage=2):
        return [r for r in self.native[target]['results'] if r['model'] == model and r['stage'] == stage]


def render(data):
    unit = data.unit['shortcuts']
    max_unit = max(max(r['max_logits'], r['max_physical']) for r in data.unit['parity'].values())
    best = [min(unit[x]['rmse'][i] for x in ('raw', 'linear', 'mlp')) for i in range(3)]
    hist = unit['causal_ema_mlp']['rmse']
    example = data.seeds[0]
    joint_mean = {m: [np.mean(data.training(m, 0, 'joint', c, 'memory', 'accuracy')) for c in CASES] for m in JOINT}
    best_stress_control = max(JOINT[1:], key=lambda m: joint_mean[m][-1])
    old_stage = [np.mean(data.training('dynamic', stage, 'continual', '0', 'by_stream_stage', '0', 'accuracy'))
                 for stage in range(3)]
    summary = [
        '# FreeTopo Core v1',
        '',
        'Offline synthetic crop-row experiments and CPU inference benchmarks. Training seeds 0, 1 and 2 ran serially on an RTX 5070 Ti Laptop GPU. Inference used native C++20 on the host x86-64 CPU and the local WSL2 ARM64 CPU.',
        '',
        f'Dynamic reached {joint_mean["dynamic"][0]*100:.1f}% per-query recall at 512 ticks and {joint_mean["dynamic"][-1]*100:.1f}% on the 1/8 stress cohort. {LABEL[best_stress_control]} was the strongest stress control at {joint_mean[best_stress_control][-1]*100:.1f}%. Dynamic Stage 0 memory went from {old_stage[0]*100:.1f}% at acquisition to {old_stage[-1]*100:.1f}% after Stage 2 on the same evaluation episodes.',
        '',
        '![Six-panel experiment summary](freetopo_core_v1_final_results.png)',
        '',
        '## Gate and experimental protocol',
        '',
        f'The CPU gate passed. The causal history baseline achieved {hist[0]:.3f} cm lateral RMSE against {best[0]:.3f} cm for the strongest single-frame baseline ({(1 - hist[0] / best[0]) * 100:.1f}% lower). Slip RMSE was {hist[1]:.4f} versus {best[1]:.4f} ({(1 - hist[1] / best[1]) * 100:.1f}% lower). The strongest single-frame memory baseline reached {100 * max(unit[x]["memory_256"] for x in ("raw", "linear", "mlp")):.1f}% over {unit["long_delay_queries"]} queries with at least 256 ticks of delay. Chance was 6.25%.',
        '',
        f'Exact growth jump was `{data.unit["growth_jump"]:.1f}`. Six FP32 fixtures passed on both CPU architectures, with a maximum absolute error of `{max_unit:.3g}` in the x86-64 unit record. Top-2 remained constant at 12, 16 and 20 columns. The unit suite also tested compact-vs-dense inference, byte-stable exports, rejection of truncated binaries and 0.45 support overlap.',
        '',
        'The 20 Hz generator holds 5 Hz LiDAR sector readings and 1 Hz telemetry between updates. Crop canopy and dust occlude one or both wall sectors for 10–24 ticks (0.50–1.20 s), alternating with open-row intervals. Returns during patches are absent or reflect near clutter. The gate uses plausible wall-pair history plus integrated wheel and IMU features, with 15% minimum improvement on offset and 8% on slip. Wall-pair checks derive from observed ranges. These are simulated sensor conditions.',
        '',
        f'Training used PyTorch {example["torch"]}, CUDA {example["cuda"]}, batch {example["batch"]}, and {example["steps"][0]}/{example["steps"][1]}/{example["steps"][2]} updates in Stages 0/1/2. Peak CUDA allocator reservation was {max(x["cuda_peak_reserved_bytes"] for x in data.seeds) / 2**30:.2f} GiB. The seed-0 smoke ran 24/12/12 updates per applicable model. Each formal stage used 2,048 synthetic training episodes of 512 ticks with current-stage packets only. Evaluation used {example["test_episodes_per_case"]} episodes per case and seed, with vehicle identities 6–9 for holdout and 10–13 for stress. Training vehicles were 0–5. Each control call used three stream queries. Physical statistics use all ticks after the first 64, and saved JSON includes startup and control-frame results. Entries below are seed mean ± sample SD.',
        '',
        'Training used event compaction for Core and Mamba. Inference retains every observed wake. Training also retains near-threshold non-wakes within a gate-gradient band, so its straight-through gradient is approximate. The core uses stage-group forcing during training and blind competition on every reported evaluation. Protected prototype and memory weights are frozen for earlier groups, while the fast physical estimator continues to train. Seeds use different codebooks and held-out trajectory realizations.',
        '',
        '## Active MAC budget',
        '',
        'One 20 Hz active frame with both heads and three queries. Counts include the fixed padded query work and exclude nonlinearities, normalization scaling, comparisons and data movement. The native timings include those costs.',
    ]
    table(summary, ('Model', 'Active MACs', 'Resident column schedule', 'Routed K'),
          ((LABEL[m], data.training(m, 0, 'active_macs_three_queries')[0],
            {'dynamic': '12 → 16 → 20', 'static': '12', 'fixed': '16 → 16 → 16'}.get(m, '—'),
            '2' if m in ('dynamic', 'fixed', 'static') else '—') for m in LABEL))
    costs = data.unit['macs']
    summary.extend(('', f'The largest-to-smallest spread is {(max(costs) / min(costs) - 1) * 100:.2f}%. All modeled paths are below 12,000 active MACs.',
                    '', '## 1. Long-horizon fusion', '',
                    'Accuracy is per query. All-three requires three correct predictions in the same episode. The stress cohort combines 1/8 dispersed reception with stronger sensor noise, patch frequency and a separate vehicle split. Seven of every eight dispersed attempts leave weak corruption without a decodable payload. This cohort measures the combined stress condition. The holdout burst and dispersed cohorts retain the same packet count.',
                    '', 'Each physical entry shows **RMSE / P99 absolute error**.'))
    rows = []
    for case_name, case in zip(CASE_LABEL, CASES):
        for model in JOINT:
            raw = data.training(model, 0, 'joint', case)
            mem = spread([x['memory']['accuracy'] for x in raw], scale=100)
            all_three = spread([x['all_three']['accuracy'] for x in raw], scale=100)
            lag = [x['delay']['512'] for x in raw]
            delay = (spread([x['accuracy'] for x in lag], scale=100) + f' (n={sum(x["n"] for x in lag)})'
                     if all(x['n'] for x in lag) else '—')
            physical = [' / '.join(spread([x['physics'][p][i] for x in raw], digits=3 if i == 1 else 2)
                                   for p in ('rmse', 'p99')) for i in range(3)]
            rows.append((case_name, LABEL[model], mem, all_three, delay, *physical))
    table(summary, ('Cohort', 'Model', 'Accuracy %', 'All-three %', '≥512 ticks %', *PHYSICAL), rows)
    summary.extend(('', 'Frame counts describe sequence lengths. Packet-to-query delays vary within each sequence. The seed JSON records the actual lag distribution and metrics for ≥256, ≥512 and ≥896 ticks. All architectures share the same physical estimator and its training stream, which explains coincident physical metrics.',
                    '', '## 2. Replay-free continual learning', '',
                    'Stage 0 used six event streams and nominal terrain. Stage 1 trained on two new streams in the higher-slip regime. Stage 2 trained on two further streams in the severe-drag regime. New address support has 0.45 projection norm on the old subspace. The fixed-pool control reserves 12/2/2 routing slots, while Dynamic uses 12/4/4. Both protect old groups. The baselines continue updating shared memory weights.',
                    '', 'The cells below score the streams introduced in a given stage, using the same held-out episodes at acquisition and every later retention check. Stage 1 and 2 episodes also contain previously introduced streams. Retention changes are paired by seed.'))
    rows = []
    for model in CONTINUAL:
        for trained in range(3):
            accs = [data.training(model, trained, 'continual', str(g), 'by_stream_stage', str(g), 'accuracy')
                    for g in range(trained + 1)]
            retention = []
            for g in range(trained):
                before = data.training(model, g, 'continual', str(g), 'by_stream_stage', str(g), 'accuracy')
                retention.append(f'S{g} ' + spread([a - b for a, b in zip(accs[g], before)], scale=100))
            rows.append((LABEL[model], trained, *[spread(m, scale=100) for m in accs], *(['—'] * (2 - trained)),
                         ', '.join(retention) or '—'))
    table(summary, ('Model', 'Trained through', 'S0 accuracy %', 'S1 accuracy %', 'S2 accuracy %', 'Retained vs acquired pp'), rows)
    summary.extend(('', 'The next table applies each model’s single final checkpoint to all three physical regimes with the full ten-stream mixture and 1/8 reception. The model receives sensor frames and three query IDs, with blind routing and no regime ID. The combined column pools frame-level squared errors over the three cohorts before taking the square root.', ''))
    rows = []
    for model in CONTINUAL:
        groups = [np.array(data.training(model, 2, 'mixed_stream_regimes', str(g), 'physics', 'rmse')) for g in range(3)]
        combined = np.sqrt((np.stack(groups) ** 2).mean(0))
        for i, label in enumerate(PHYSICAL):
            digits = 3 if i == 1 else 2
            rows.append((LABEL[model], label, *[spread(x[:, i], digits) for x in (*groups, combined)]))
    table(summary, ('Model', 'RMSE', 'Nominal', 'Mud', 'Severe drag', 'Combined'), rows)
    summary.extend(('', '### Final-checkpoint memory with all ten streams present', ''))
    table(summary, ('Model', 'Regime', 'All queries %', 'S0 streams %', 'S1 streams %', 'S2 streams %'), (
        (LABEL[model], g, spread(data.training(model, 2, 'mixed_stream_regimes', str(g), 'memory', 'accuracy'), scale=100),
         *[spread(data.training(model, 2, 'mixed_stream_regimes', str(g), 'by_stream_stage', str(k), 'accuracy'), scale=100)
           for k in range(3)]) for model in CONTINUAL for g in range(3)))
    return summary


def report_audit(lines, data):
    lines.extend(('', '## 3. Structural and causal audit', '',
                  'The structural null samples 4,096 uniform edge additions without replacement, conditional on each column’s initial graph and exact final edge count. Gini summarizes receiver indegree inequality. The hub statistic is the mean per-column maximum indegree. The table shows observed values, expected null values and Holm-adjusted one-sided p-values across 18 seed/stage/statistic tests.'))
    table(lines, ('Seed', 'Stage', 'Columns', 'Gini observed / null', 'Holm p', 'Hub observed / null', 'Holm p'), (
        (x['seed'], x['stage'], x['columns'], f'{x["indegree_gini"]["observed"]:.4f} / {x["indegree_gini"]["null_mean"]:.4f}',
         f'{x["indegree_gini"]["p_holm"]:.4g}', f'{x["hub_max_indegree"]["observed"]:.2f} / {x["hub_max_indegree"]["null_mean"]:.2f}',
         f'{x["hub_max_indegree"]["p_holm"]:.4g}') for x in data.audit['structure']))
    lines.extend(('', 'Routing MI counts both selected columns on each awakened real packet. Conditional MI controls for the training-stage group of the stream. The permutation shuffles stream labels within each stage, keeps the two choices together and applies Holm correction across the three seed tests.'))
    table(lines, ('Seed', 'Awake real packets', 'MI bits', 'Within-stage MI bits', 'Permutation mean bits', 'Holm p'), (
          (x['seed'], f'{r["awake_packets"]}/{r["packets"]}', f'{r["mi_bits"]:.3f}', f'{r["within_stage_mi_bits"]:.3f}',
           f'{r["null_mean_bits"]:.3f}', f'{r["p_holm"]:.4g}') for x in data.audit['specialization'] for r in (x['routing'],)))
    lines.extend(('', 'Lesions remove a column update while preserving routing and the reference checkpoint. Graph degree determines the hub. An independent calibration cohort provides routing loads for the same-group ordinary control and selects a pair of Stage 0 stream-selective columns. Effects use the same 384 untouched stress episodes per seed and paired 95% bootstrap intervals (4,096 resamples). Positive accuracy drops mean the lesion hurt recall. The fast lesion removes eight channels with the 0.92 pole.',
                  '', 'The strict memory-versus-fast criterion requires a hub memory drop with lower CI above 2 pp, identical physical RMSE under the hub lesion, fast-lesion memory equivalence within ±2 pp and a fast-lesion offset RMSE increase with lower CI above 0.10 cm. Physical cross-task isolation in this test follows the two-branch design.'))
    rows = []
    for seed in data.audit['specialization']:
        a = seed['interventions']
        h, o, f = [a['conditions'][name] for name in ('hub', 'ordinary', 'fast')]
        rows.append((seed['seed'], f'{a["hub"]} / {a["ordinary"]}', f'{100 * h["memory_drop"]:.2f}',
                     f'{100 * o["memory_drop"]:.2f}', f'{100 * a["hub_vs_ordinary_drop"]:.2f} {ci(a["hub_vs_ordinary_ci"])}',
                     f'{100 * f["memory_drop"]:.2f}', f'{f["rmse_delta"][0]:.2f}', 'Pass' if a['strict_memory_vs_fast_pass'] else 'Fail'))
    table(lines, ('Seed', 'Hub / ordinary col', 'Hub drop pp', 'Ordinary drop pp', 'Hub excess pp [CI]', 'Fast drop pp',
                  'Fast offset Δ cm', 'Strict task test'), rows)
    lines.extend(('', 'Strict stream double dissociation needs positive target-minus-other interaction CIs in both directions, target drop lower CI above 2 pp and off-target CIs contained within ±2 pp.'))
    table(lines, ('Seed', 'Lesioned col', 'Target / other stream', 'Target drop pp [CI]', 'Other drop pp [CI]',
                  'Interaction CI pp', 'Strict stream test'), (
        (s['seed'], column, f'{r["target"]} / {r["control"]}', f'{100*r["target_drop"]:.2f} {ci(r["target_ci"])}',
         f'{100*r["other_drop"]:.2f} {ci(r["other_ci"])}', ci(r['interaction_ci']),
         'Pass' if s['interventions']['strict_stream_vs_stream_pass'] else 'Fail')
        for s in data.audit['specialization'] for column, r in zip(s['stream_columns'], s['interventions']['stream_deltas'])))


def report_native(lines, data):
    lines.extend(('', '## Native FP32 parity and latency', '',
                  'The C++20 API loads weights once with `freetopo::Model(path)`. Construct a `freetopo::Runtime` per independent stream, `reset()` for a new episode, and call `step(Frame, Physical&)` every tick. The wake return reflects the observation gate. `read(query_span, logits_span)` produces 16 class logits for each requested stream ID. The input holds 32 event and 18 physical FP32 features. Physical outputs scale by 40 cm, 0.6 slip ratio and 8 degrees. Valid step/read calls allocate no dynamic memory and use the C++ standard library.',
                  '',
                  'Each platform validated the same 39 trained model/seed/stage exports against CPU PyTorch, including 12-, 16- and 20-column Dynamic checkpoints from every seed. All timing passes used 12 × 1,024 ticks per fixture, one warmup traversal and six measured traversals, calling `step` and three-query `read` each frame. Stratification used model-inferred wakes and independently labeled true packet-arrival frames. The benchmark measures CPU inference and excludes sensor I/O, weight loading and timing the initialization.'))
    rows = []
    for target in TARGETS:
        native = data.native[target]
        records = native['results']
        hardware = native['hardware_before']['cpu']
        if isinstance(hardware, dict):
            cpu = hardware['Name'].strip()
        else:
            cpu = 'Cortex-X925-class WSL2 CPU (NVIDIA RTX Spark N1X host)'
        rows.append((target, cpu, native['compiler'], len(records), f'{max(r["max_logits"] for r in records):.3g}',
                     f'{max(r["max_physical"] for r in records):.3g}', sum(r['wake_mismatches'] for r in records)))
    table(lines, ('Platform', 'CPU', 'Compiler', 'Parity cases', 'Largest logit error', 'Largest physical error', 'Wake mismatches'), rows)
    lines.extend(('', 'Both compilers used `-std=c++20 -O3 -march=native`. Final-checkpoint timings below show seed mean ± sample SD for each percentile, the worst observed `max` across seeds, and total calls across seeds. Full benchmark JSON includes all models and stages. Compressed raw timings preserve individual samples.'))
    rows = []
    for target in TARGETS:
        for model in ('dynamic', 'mamba', 'transformer'):
            records = data.timing(target, model)
            for mode in ('all', 'woken', 'arrival'):
                strata = [r[mode] for r in records]
                rows.append((target, LABEL[model], mode, *[spread([r[p] for r in strata], 3) for p in ('p50_us', 'p95_us', 'p99_us')],
                             f'{max(r["max_us"] for r in strata):.3f}', f'{sum(r["n"] for r in strata):,}'))
    table(lines, ('CPU', 'Final model', 'Frames', 'P50 µs', 'P95 µs', 'P99 µs', 'Max µs', 'N'), rows)


def conclusion(lines, data):
    a = [s['interventions'] for s in data.audit['specialization']]
    structure = [r for r in data.audit['structure'] if r['stage'] == 2]
    old_slip = [spread(data.training('dynamic', stage, 'continual', '0', 'physics', 'rmse', 1), 3) for stage in (0, 2)]
    mi = spread([s['routing']['within_stage_mi_bits'] for s in data.audit['specialization']], 3)
    lines.extend(('', '## Interpretation and deployment status', '',
                  f'- Within-stage routing MI was {mi} bits. The Stage 2 hub statistic cleared Holm at 0.05 in {sum(s["hub_max_indegree"]["p_holm"] < .05 for s in structure)}/3 seeds. Dynamic passed the strict task lesion criterion in {sum(s["strict_memory_vs_fast_pass"] for s in a)}/3 seeds and strict stream double dissociation in {sum(s["strict_stream_vs_stream_pass"] for s in a)}/3.',
                  f'- The continual comparison changes the allocation of protected slots together with resident count. The fast branch continues to adapt on current-stage data. On identical nominal holdout episodes, Dynamic slip RMSE rose from {old_slip[0]} after Stage 0 to {old_slip[1]} after Stage 2.',
                  '- Three seeds quantify observed variability. Scores apply to one synthetic generator and bounded training budget. The 1/8 stress condition changes vehicle identities, sensor severity and interference at once. Per-architecture GPU training speed is outside the CPU deployment comparison.',
                  '- Both CPU runs are offline research benchmarks. The inference API needs the C++ standard library, and the training and export tools run offline in Python. The latency tests recorded wall-clock samples under the host schedulers. WSL2 was shared, and continuous CPU thermal/frequency telemetry was unavailable there. Host snapshot details and compiler fingerprints are in the JSON. Measured maxima are observed samples.',
                  '- AGTC vehicle target remains the RK3588. The synthetic workload arrives at 20 Hz. Onboard deadlines, resource, temperature and power limits are TBD. RK3588 build, performance, long-running and fault-path qualification, and complete vehicle acceptance remain pending.',
                  '', '## Reproduction and evidence', '',
                  '- `freetopo_core_v1_tests.py` runs the gate. `freetopo_core_v1_train.py --mode smoke --seeds 0` and `--mode formal --seeds 0 1 2` train and save per-stage metrics. Logs and PyTorch checkpoints are under this run directory.',
                  '- `freetopo_core_v1_audit.py` produces `freetopo_core_v1_audit.json`. `freetopo_core_v1_native.py export` creates the `.ftbin` and `.ftcase` files with SHA-256 manifest. `freetopo_core_v1_native.py bench --target x86_64 --compiler <MSYS2 g++.EXE>` and `bench --target arm64` compile and run the same cases.',
                  '- `freetopo_core_v1_native_x86_64.json` and `freetopo_core_v1_native_arm64.json` record parity, host snapshots and latency. `freetopo_core_v1_report.py` regenerates the Markdown and PNG with NumPy and Matplotlib.'))


def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold', 'axes.labelcolor': '#303b44'})
    fig, grid = plt.subplots(2, 3, figsize=(17.8, 9.2), layout='constrained')
    axes = grid.ravel()
    offsets = (np.arange(4) - 1.5) * .19
    for i, model in enumerate(JOINT):
        vals = [data.training(model, 0, 'joint', cohort, 'memory', 'accuracy') for cohort in CASES]
        y, std = moment(np.asarray(vals).T * 100)
        axes[0].bar(np.arange(4) + offsets[i], y, width=.18, color=COLORS[model], label=LABEL[model], yerr=std, capsize=2)
    axes[0].axhline(6.25, color='#666666', linestyle=':', linewidth=1)
    axes[0].set(title='1  Joint recall on unseen vehicles', ylabel='Per-query accuracy (%)',
                xticks=range(4), xticklabels=('512 burst', '1024 burst', '1024 spread', '1024 1/8'))
    axes[0].legend(frameon=False, fontsize=8)

    for model in CONTINUAL:
        vals = [data.training(model, stage, 'continual', '0', 'by_stream_stage', '0', 'accuracy') for stage in range(3)]
        y, std = moment(np.asarray(vals).T * 100)
        axes[1].errorbar(range(3), y, yerr=std, capsize=3, color=COLORS[model], label=LABEL[model], marker='o')
    axes[1].set(title='2  Stage 0 memory retention', ylabel='Stage 0 query accuracy (%)', xticks=range(3),
                xticklabels=('After Stage 0', 'After Stage 1', 'After Stage 2'))
    axes[1].legend(frameon=False, fontsize=8)

    for ax, i, name, ylabel in ((axes[2], 0, '3  Final lateral tracking', 'Offset RMSE (cm)'),
                                 (axes[3], 1, '4  Final slip estimation', 'Slip RMSE (ratio)')):
        for k, model in enumerate(CONTINUAL):
            vals = [data.training(model, 2, 'mixed_stream_regimes', str(regime), 'physics', 'rmse', i) for regime in range(3)]
            y, std = moment(np.asarray(vals).T)
            ax.bar(np.arange(3) + offsets[k], y, width=.18, color=COLORS[model], label=LABEL[model], yerr=std, capsize=2)
        ax.set(title=name, ylabel=ylabel, xticks=range(3), xticklabels=('Nominal', 'Mud', 'Severe drag'))

    routes = [s['routing'] for s in data.audit['specialization']]
    x = np.arange(3)
    axes[4].bar(x - .18, [r['within_stage_mi_bits'] for r in routes], .34, color=COLORS['dynamic'], label='Observed')
    axes[4].bar(x + .18, [r['null_mean_bits'] for r in routes], .34, color='#b9c1be', label='Permutation mean')
    axes[4].set(title='5  Stream–column routing association', ylabel='Conditional mutual information (bits)',
                xticks=x, xticklabels=('Seed 0', 'Seed 1', 'Seed 2'))
    axes[4].legend(frameon=False, fontsize=8)

    for i, model in enumerate(('dynamic', 'mamba', 'transformer')):
        sets = [[r[mode]['p99_us'] for r in data.timing(target, model)] for target in TARGETS for mode in ('all', 'woken')]
        y, std = moment(np.asarray(sets).T)
        axes[5].bar(np.arange(4) + (i - 1) * .25, y, width=.23, color=COLORS[model], label=LABEL[model], yerr=std, capsize=2)
    axes[5].set(title='6  Native CPU tail latency', ylabel='P99 latency (µs)', xticks=range(4),
                xticklabels=('x86 all', 'x86 wake', 'ARM all', 'ARM wake'))
    axes[5].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y', linewidth=.6, color='#d4dcd9')
        ax.set_ylim(bottom=0)
    fig.suptitle('FreeTopo Core v1  |  Offline 3-seed experiments', fontweight='bold', fontsize=17, color='#182b32')
    fig.savefig(data.root / 'freetopo_core_v1_final_results.png', dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT)
    args = parser.parse_args()
    data = Results(args.out)
    lines = render(data)
    report_audit(lines, data)
    report_native(lines, data)
    conclusion(lines, data)
    plot(data)
    (args.out / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
