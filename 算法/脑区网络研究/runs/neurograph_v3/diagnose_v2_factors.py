#!/usr/bin/env python3
"""Run the seed-0 NeuroGraph v2 interventions with the archived training recipes."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass, replace
import fcntl
from functools import lru_cache
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = HERE.parents[3]
CACHE = ROOT / ".cache/neurograph_v3/diag"
REPORT = HERE / "diagnostic_probe.json"
V2_BASIS = "9479c168"
sys.path[:0] = [str(RUNS / directory) for directory in ("neurograph_v2", "axiomnet_v3", "axiomnet_v1")]

import torch
import protocol_ng as ng
import run_ng as archived
from neurograph_model import GRUColumn
from run_v2 import Tee

V3 = ng.v3
SELF, STATIC, NOFB = archived.ARMS
LUNAR = V3.LUNAR
MQAR = "MQAR-256"
REGIME = {"A4": "L128", MQAR: "L256", LUNAR: "nominal"}
STD_APICAL = .5
LOW_APICAL = .15
DELAY_STEP = 1000


@dataclass(frozen=True)
class Probe:
    name: str
    task: str
    width: int
    inner: int
    n_max: int
    n_init: int
    lr: float
    family: str = STATIC
    seed_graph: str = "v2"
    gru_conv: str = "trainable"
    apical_scale_initial: float = STD_APICAL
    feedback_earliest_step: int = 0
    column_death: bool = True
    compare: str | None = None
    factor: str = "reference reproduction"


A4_REF = Probe("A4_v2_static_control", "A4", 40, 152, 6, 3, .001)
A4_DUAL = replace(A4_REF, name="A4_only_dual_stream_seed", seed_graph="dual",
                  compare=A4_REF.name, factor="seed graph")
A4_FIXED = (
    A4_REF,
    replace(A4_REF, name="A4_only_in_to_gru", seed_graph="v2_plus_in_to_gru",
            compare=A4_REF.name, factor="add IN -> G1"),
    A4_DUAL,
    replace(A4_REF, name="A4_only_no_gru_conv", gru_conv="identity",
            compare=A4_REF.name, factor="disable trainable GRU temporal filter"),
    replace(A4_DUAL, name="A4_dual_stream_lr003", lr=.003, compare=A4_DUAL.name, factor="LR"),
)
M_REF = Probe("MQAR_v2_static_control", MQAR, 72, 80, 6, 4, .001)
M_DUAL = replace(M_REF, name="MQAR_only_dual_stream_seed", seed_graph="dual",
                 compare=M_REF.name, factor="seed graph")
M_HEALTHY = replace(M_DUAL, name="MQAR_dual_stream_healthy_ffn_static", width=64, inner=128,
                    compare=M_DUAL.name, factor="width and FFN allocation")
M_CANDIDATES = (
    M_DUAL,
    replace(M_REF, name="MQAR_only_v1_width_ffn", width=56, inner=160,
            compare=M_REF.name, factor="width and FFN allocation at fixed slot count"),
    replace(M_REF, name="MQAR_only_no_gru_conv", gru_conv="identity",
            compare=M_REF.name, factor="freeze GRU filter at identity"),
    M_HEALTHY,
    replace(M_HEALTHY, name="MQAR_dual_stream_healthy_ffn_nofeedback", family=NOFB,
            compare=M_HEALTHY.name, factor="basal plasticity with apical routes prohibited"),
)
L_STATIC = Probe("Lunar_dual_stream_ninit3_static", LUNAR, 32, 96, 4, 3, .0003,
                 seed_graph="dual", compare="archived_v2_Lunar_static",
                 factor="combined seed graph and n_init change")
L_STD = replace(L_STATIC, name="Lunar_dual_stream_ninit3_selforg_standard", family=SELF,
                compare=L_STATIC.name, factor="activate v2 SelfOrg controller")
LUNAR_FIXED = (
    L_STATIC,
    L_STD,
    replace(L_STD, name="Lunar_dual_stream_ninit3_selforg", column_death=False,
            compare=L_STD.name, factor="disable column apoptosis"),
)
A4_ADAPTIVE = "A4_dual_stream_selforg"
M_STANDARD = "MQAR_dual_stream_selforg_probe_standard"
M_LOW = "MQAR_dual_stream_selforg_probe_scale_only"
M_DELAY = "MQAR_dual_stream_selforg_probe_gentle"
FIXED = (*A4_FIXED, *LUNAR_FIXED, M_REF, *M_CANDIDATES)
ALL_NAMES = (*(p.name for p in A4_FIXED), A4_ADAPTIVE, *(p.name for p in LUNAR_FIXED),
             M_REF.name, *(p.name for p in M_CANDIDATES), M_STANDARD, M_LOW, M_DELAY)


@torch.no_grad()
def seed_graph(graph, variant):
    n = graph.n_max
    if variant == "v2":
        return
    if variant == "v2_plus_in_to_gru":
        graph.set_edge(n, 1, 1., 1.)
        return
    if variant != "dual":
        raise ValueError(variant)
    desired = {(n, 0), (0, 2), (n, 1)}
    if graph.n_init == 4:
        desired.add((1, 3))
    desired.update((slot, n) for slot in range(graph.n_init))
    for dst, row in enumerate(graph.edges):
        for src, present in enumerate(row):
            if present and (src, dst) not in desired:
                graph.edges[dst][src] = False
                graph.edge_admission[dst][src] = 0.
                graph.gain[dst, src].zero_()
    for src, dst in sorted(desired):
        graph.set_edge(src, dst, 1., 1.)
    actual = {(edge["src"], edge["dst"]) for edge in graph.export_topology()["edges"]}
    if actual != desired:
        raise RuntimeError(f"Unexpected dual-stream seed: {actual}")


@dataclass(frozen=True)
class DiagnosticCell(ng.Cell):
    probe: Probe | None = None

    def make(self, width=None):
        probe = self.probe
        # Reuse the exact v2 wrapper and parameter initialization order.
        base = ng.NeuroGraphBackbone

        def backbone(w, heads, inner, _capacity, _initial, **kwargs):
            return base(w, heads, inner, probe.n_max, probe.n_init, **kwargs)

        with patch.object(ng, "NeuroGraphBackbone", backbone):
            model = ng.make_model(self.task, self.family, probe.width, probe.inner)
        graph = ng.graph_of(model)
        seed_graph(graph, probe.seed_graph)
        if probe.gru_conv == "identity":
            # Preserve allocation, carry layout and RMSNorm. The causal kernel
            # passes only the current normalized sample, with no optimizer state.
            for column in graph.columns:
                if isinstance(column, GRUColumn):
                    column.conv.requires_grad_(False)
        if probe.apical_scale_initial != STD_APICAL:
            with torch.no_grad():
                graph.apical_scale.fill_(probe.apical_scale_initial)
        return model


def controller_class(probe):
    class DiagnosticController(ng_controller):
        def __init__(self, graph, config=None, seed=0, total_steps=None):
            if not probe.column_death:
                # In v2, min_alive is used only by the column retirement gate.
                config = replace(config, min_alive=graph.n_max)
            super().__init__(graph, config, seed, total_steps)

        def advance(self, stats, ticks):
            if self.index >= probe.feedback_earliest_step:
                return super().advance(stats, ticks)
            # This covers both salience-driven sprouts and mitosis inheritance.
            with patch.object(self.graph, "allow_feedback", False):
                return super().advance(stats, ticks)

    return DiagnosticController


ng_controller = ng.SelfOrganizationController


def read(path):
    return V3.read(path)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


@lru_cache(maxsize=1)
def identity():
    V3.require_n1x()
    head = git("rev-parse", "HEAD")
    if head != git("rev-parse", V2_BASIS):
        raise RuntimeError(f"Stage A requires the pinned v2 basis, found {head}")
    props = torch.cuda.get_device_properties(0)
    summary = ng.HERE / "benchmark_summary.json"
    source = archived.sources()
    reference = read(summary)["provenance"]
    if reference["training_source_sha256"] != source:
        raise RuntimeError("Active v2 recipe source differs from the archived v2 source")
    return dict(
        head=head, branch=git("branch", "--show-current"), seed=0, stage="full", gpu_workers=1,
        source_sha256=source | {relative(path): V3.digest(path) for path in (Path(__file__), HERE / "local.sh")},
        archived_summary_sha256=V3.digest(summary),
        data=reference["datasets"],
        python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        packages={name: importlib.metadata.version(name)
                  for name in ("numpy", "triton", "gymnasium", "pygame-ce", "box2d-py")},
        gpu=props.name, compute_capability=[props.major, props.minor],
        gpu_driver=subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True).strip(),
        environment={key: os.environ[key] for key in ("CUDA_VISIBLE_DEVICES", "PYTHONHASHSEED", "OMP_NUM_THREADS")},
    )


def cell_path(probe):
    return CACHE / "cells" / probe.name


def saved_result(probe):
    path = cell_path(probe) / "result.json"
    if not path.exists():
        return None
    row = read(path)
    if row["probe"] != asdict(probe) or row["provenance"] != identity():
        raise RuntimeError(f"Stale measurement at {path}")
    return row


def validation_winner(probes):
    rows = {probe.name: saved_result(probe) for probe in probes}
    if any(row is None for row in rows.values()):
        return None
    return min(probes, key=lambda probe: (-rows[probe.name]["validation"]["accuracy"],
                                          probe.family != STATIC, probe.lr, probe.name))


def plan():
    a4 = validation_winner((A4_DUAL, A4_FIXED[-1]))
    mqar = validation_winner(M_CANDIDATES)
    adaptive = []
    if a4 is not None:
        adaptive.append(replace(a4, name=A4_ADAPTIVE, family=SELF, compare=a4.name,
                                factor="activate v2 SelfOrg controller"))
    if mqar is not None:
        standard = replace(mqar, name=M_STANDARD, family=SELF, compare=mqar.name,
                           factor="enable apical plasticity" if mqar.family == NOFB
                           else "activate v2 SelfOrg controller")
        low = replace(standard, name=M_LOW, apical_scale_initial=LOW_APICAL,
                      compare=standard.name, factor="apical initial scale")
        gentle = replace(low, name=M_DELAY, feedback_earliest_step=DELAY_STEP,
                         compare=low.name, factor="delay apical edge creation")
        adaptive.extend((standard, low, gentle))
    known = {probe.name: probe for probe in (*FIXED, *adaptive)}
    return {name: known.get(name) for name in ALL_NAMES}


def archived_values(summary):
    values = {task: {} for task in REGIME}
    for row in summary["rows"]:
        if row["task"] in values:
            values[row["task"]][row["regime"]] = {
                arm: score for arm, score in row["values"].items() if arm.startswith("NeuroGraph")
            }
    return values


def lunar_forensics(archive):
    from control import HORIZON

    root = ng.CACHE / "pilot" / LUNAR / SELF
    (plasticity_path,) = sorted(root.rglob("plasticity.json"))
    result_path = plasticity_path.with_name("result.json")
    plasticity, result = read(plasticity_path), read(result_path)
    summary_path = plasticity_path.with_name("summary.json")
    ppo_summary = read(summary_path)
    envs = ppo_summary["provenance"]["config"]["envs"]
    ppo_updates = result["transitions"] // (HORIZON * envs)
    updates_per_rollout = result["gradient_steps"] // ppo_updates
    assert result["gradient_steps"] == ppo_updates * updates_per_rollout
    nominal = archive[LUNAR]["nominal"]
    assert result["test"]["nominal"]["return"] == nominal[SELF]
    windows = [dict(ppo_update=row["transitions"] // (HORIZON * envs),
                    mean_episode_return=row["mean"]) for row in result["history"]]
    timeline = []
    for event in plasticity["events"]:
        if event["kind"] not in {"mitosis", "column_fade", "column_apoptosis"}:
            continue
        step = event["update"]
        update = (step + updates_per_rollout - 1) // updates_per_rollout
        # PPO collects its rollout before the optimizer minibatches in that update.
        first_exposed = update + 1
        pre = next((row for row in reversed(windows) if row["ppo_update"] < first_exposed
                    and row["mean_episode_return"] is not None), None)
        post = next((row for row in windows if row["ppo_update"] >= first_exposed
                     and row["mean_episode_return"] is not None), None)
        delta = None if pre is None or post is None else post["mean_episode_return"] - pre["mean_episode_return"]
        timeline.append(dict(event=event, ppo_update=update, first_possibly_exposed_rollout=first_exposed,
                             previous_window=pre, next_window=post, window_delta=delta))
    return dict(
        sources_sha256={relative(path): V3.digest(path) for path in (plasticity_path, result_path, summary_path)},
        evaluation_nominal_returns=nominal, optimizer_steps_per_ppo_update=updates_per_rollout,
        reward_window_note=("Window means use completed episodes from the archived rollout batches. "
                            "Episodes can span an edit, multiple edits can share a window, and temporal "
                            "coincidence alone cannot attribute a return change."),
        timeline=timeline, training_return_windows=windows,
    )


def compact(row):
    p = row["probe"]
    return {key: row[key] for key in (
        "probe", "test", "validation", "parameters", "initial_topology", "selected_topology",
        "gradient_steps", "selected_step", "selected_epoch", "elapsed_seconds", "start_utc", "end_utc",
        "events", "peak_cuda_allocated_mib", "cuda_training_steps", "artifacts",
    ) if key in row} | {"primary_metric": REGIME[p["task"]]}


def publish(failures=None):
    failures = failures or {}
    archive = archived_values(read(ng.HERE / "benchmark_summary.json"))
    matrix = plan()
    rows = {name: saved_result(probe) for name, probe in matrix.items() if probe is not None}
    result = {}
    for name, probe in matrix.items():
        row = rows.get(name)
        if row is None:
            result[name] = dict(status="failed" if name in failures else "pending",
                                probe=None if probe is None else asdict(probe),
                                **({"exit_code": failures[name]} if name in failures else {}))
            continue
        regime = REGIME[probe.task]
        metric = "return" if probe.task == LUNAR else "accuracy"
        reference = rows.get(probe.compare)
        base = archive[LUNAR][regime][STATIC] if probe == L_STATIC else (
            reference["test"][regime][metric] if reference else None)
        result[name] = dict(status="complete", **compact(row), delta_vs_control=None if base is None
                            else row["test"][regime][metric] - base)
    complete = sum(row["status"] == "complete" for row in result.values())
    intervals = sorted((row["start_utc"], row["end_utc"]) for row in rows.values() if row)
    if any(current[0] < previous[1] for previous, current in zip(intervals, intervals[1:])):
        raise RuntimeError("Recorded cell intervals overlap")
    reproductions = {}
    for reference in (A4_REF, M_REF):
        row = rows.get(reference.name)
        if row is not None:
            regime = REGIME[reference.task]
            published = archive[reference.task][regime][STATIC]
            reproduced = row["test"][regime]["accuracy"]
            reproductions[reference.name] = dict(archived=published, measured=reproduced,
                                                 delta=reproduced - published)
    ng.write_json(REPORT, dict(
        status="complete" if complete == len(result) else "incomplete",
        completed_cells=complete, expected_cells=len(result), provenance=identity(),
        interpretation=dict(
            validation_selection=("A4 LR maximizes the v2 L32 validation accuracy across both dual-stream Static LRs. "
                                  "MQAR maximizes L256 validation accuracy over M1–M4, including NoFeedback. "
                                  "Ties prefer Static, then lower LR, then the probe name."),
            accuracy_units="fractions; deltas are fractions too",
            scope="Seed 0 offline intervention diagnostics. Width/FFN and seed rewiring are allocation and topology interventions.",
            gru_identity="Identity kernels are frozen in all slots; allocated parameters and the v2 carry layout are unchanged.",
            apical_gate=("The gentle cell uses the same 0.15 initialization as the scale-only control. "
                         "Delayed routes first become eligible at optimizer step 1000 of 5000. "
                         "The original v2 basal/apical equations and critical period are used throughout."),
        ),
        archived_v2_and_v1=archive, v2_static_reproduction=reproductions, gpu_cell_overlaps=0,
        lunar_v2_forensics=lunar_forensics(archive), probes=result,
    ))


def event_summary(path, probe):
    if not path.exists():
        return dict(mitosis=[], column_apoptosis=[], basal_sprout_steps=[], apical_sprout_steps=[])
    plasticity = read(path)
    events = plasticity["events"]
    sprouts = [event for event in events if event["kind"] == "sprout"]
    basal = [e["update"] for e in sprouts if not e["dst"] <= e["src"] < probe.n_max]
    apical = [e["update"] for e in sprouts if e["dst"] <= e["src"] < probe.n_max]
    apical_topology = [
        snapshot["update"] for snapshot in plasticity["snapshots"]
        if any(edge["delay"] for edge in snapshot["edges"])
    ]
    deaths = [event for event in events if event["kind"] == "column_apoptosis"]
    if apical_topology and min(apical_topology) < probe.feedback_earliest_step:
        raise RuntimeError("An apical edge appeared before its eligibility gate")
    if not probe.column_death and deaths:
        raise RuntimeError("A protected LunarLander column retired")
    return dict(mitosis=[e for e in events if e["kind"] == "mitosis"], column_apoptosis=deaths,
                basal_sprout_steps=basal, apical_sprout_steps=apical,
                first_apical_topology_step=min(apical_topology, default=None),
                config=plasticity["config"], growth_stop=plasticity["growth_stop"], freeze_step=plasticity["freeze_step"])


def run_cell(probe):
    path = cell_path(probe)
    path.mkdir(parents=True, exist_ok=True)
    stamp = path / "sources.json"
    expected = dict(probe=asdict(probe), provenance=identity())
    if stamp.exists():
        if read(stamp) != expected:
            raise RuntimeError(f"Preserved checkpoints do not match this specification: {path}")
    elif any(path.iterdir()):
        raise RuntimeError(f"Refusing to resume an unstamped cell: {path}")
    else:
        ng.write_json(stamp, expected)
    if saved_result(probe) is not None:
        return
    with (path / "terminal.log").open("a", encoding="utf-8", buffering=1) as stream:
        with redirect_stdout(Tee(sys.stdout, stream)), redirect_stderr(Tee(sys.stderr, stream)):
            start = archived.utc()
            print(f"{start} START {probe.name}", flush=True)
            try:
                before = archived.gpu_sample()
                torch.backends.cudnn.allow_tf32 = True
                cell = DiagnosticCell(probe.task, probe.family, 0, probe.lr, "full", path, probe=probe)
                recipe = {LUNAR: ng.run_lunar, "A4": ng.run_tracking, MQAR: ng.run_public}[probe.task]
                with patch.object(ng, "SelfOrganizationController", controller_class(probe)):
                    out = recipe(cell)
                out.update(expected, start_utc=start, end_utc=archived.utc(), gpu_before=before,
                           gpu_after=archived.gpu_sample(), events=event_summary(path / "plasticity.json", probe))
                out["artifacts"] = {name: relative(path / name) for name in (
                    "result.json", "terminal.log", "plasticity.json", "progress.json",
                ) if name == "result.json" or (path / name).is_file()}
                ng.write_json(path / "result.json", out)
            except Exception:
                traceback.print_exc()
                raise
    print(f"{archived.utc()} COMPLETED {probe.name}", flush=True)


def wait_for_gpu():
    command = ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"]
    while subprocess.check_output(command, text=True).strip():
        print("Waiting for other CUDA processes to exit", flush=True)
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=ALL_NAMES, help="run selected cells with resolved controls")
    parser.add_argument("--forensics-only", action="store_true", help="publish archived evidence and current results")
    parser.add_argument("--worker", choices=ALL_NAMES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if "NG_STAGE_A_LOCK" not in os.environ:
            parser.error("A worker requires the serial dispatcher lock")
        run_cell(plan()[args.worker])
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = {}
        publish()
        if args.forensics_only:
            return
        for name in ALL_NAMES:
            if args.only and name not in args.only:
                continue
            probe = plan()[name]
            if probe is None:
                print(f"WAITING FOR CONTROLS {name}", flush=True)
                failures[name] = 2
                publish(failures)
                continue
            if saved_result(probe) is not None:
                continue
            wait_for_gpu()
            process = subprocess.run([sys.executable, "-u", __file__, "--worker", name],
                                     env=dict(os.environ, NG_STAGE_A_LOCK=str(lock.fileno())),
                                     pass_fds=(lock.fileno(),), check=False)
            if process.returncode:
                failures[name] = process.returncode
            publish(failures)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
