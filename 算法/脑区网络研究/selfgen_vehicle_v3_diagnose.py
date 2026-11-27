"""Development-checkpoint behavior and hardware provenance."""

import argparse
import platform
import subprocess

import torch

import selfgen_vehicle_env as env
import selfgen_vehicle_study as base
from selfgen_vehicle_v2_study import RUN as V2_RUN, collect, load_model as load_v2
from selfgen_vehicle_v3_eval import evaluate, events
from selfgen_vehicle_v3_model import MODELS, RoutedFreeTopo, probe_logits
from selfgen_vehicle_v3_objective import STATE_FIELDS, capture
from selfgen_vehicle_v3_study import ROOT, RUN, GATE_SEEDS, checkpoint, digest, load


def command_result(command):
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return str(exc)


def manifest():
    shared = [ROOT / name for name in (
        "selfgen_vehicle_env.py", "selfgen_vehicle_model.py", "selfgen_vehicle_bench.cpp",
        "selfgen_vehicle_study.py", "selfgen_vehicle_v2_study.py", "selfgen_vehicle_v2_model.py",
        "selfgen_vehicle_v2_audit.py", "selfgen_vehicle_native.py", "freetopo_can.py",
        "baselines.py", "micro_agtc.py")]
    own = sorted(ROOT.glob("selfgen_vehicle_v3_*.py")) + [ROOT / "test_selfgen_vehicle_v3.py"]
    data = {
        "scope": "Offline WSL2 simulation and desktop ARM64 inference. RK3588 validation pending.",
        "platform": platform.platform(), "machine": platform.machine(), "torch": str(torch.__version__),
        "cuda_torch": torch.version.cuda, "compiler": command_result(["g++", "--version"]).splitlines()[0],
        "gpu": command_result(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                               "--format=csv,noheader"]),
        "inputs": {p.name: digest(p) for p in shared},
        "implementation": {p.name: digest(p) for p in own},
    }
    v2 = base.json_read(V2_RUN / "selfgen_vehicle_v2_inputs.json")["sha256_before"]
    data["v2_shared_hash_checks"] = {
        name: digest(ROOT / name) == expected for name, expected in v2.items()
    }
    base.json_write(RUN / "selfgen_vehicle_v3_manifest.json", data)


@torch.no_grad()
def common_suffix(model, probe, scene, seed):
    # Hold every observation after the command fixed between twin histories.
    ticks, trace = 160, {}
    graph = scene.initial_x.is_cuda
    (recorded, _, _), _, _ = collect(None, scene, ticks, seed=seed, mode="teacher",
                                    near_weight=0., graph=graph, trace=trace)
    other = base.modify(scene, query=~scene.query)
    history = trace["history"]
    alternate = recorded.clone()
    for t in range(9, 15):
        state = env.State(*(field[t] for field in history))
        alternate[:, t] = env.observe(state, other, t)
    fixed = torch.cat((recorded, alternate)).transpose(0, 1).contiguous()
    memory = model.initial_state(fixed.shape[1])
    tick = torch.zeros((), dtype=torch.long, device=fixed.device)
    result = fixed.new_zeros(8)
    side = scene.query ^ scene.cue_swap
    correct = torch.cat((side, ~side))
    position = history[STATE_FIELDS.index("x")]

    def process(apply):
        index = tick.view(1)
        obs = fixed.index_select(0, index).squeeze(0)
        output, next_memory = model.step(obs, memory)
        activity = probe_logits(model, probe, next_memory)[:, 0]
        matched = ((activity > 0) == correct).reshape(2, -1)
        x = position.index_select(0, index).squeeze(0)
        late = env.camera_blackout(scene, tick) & (tick >= 85) & (x < 10.23)
        at_choice = (x >= 10.27) & (x < 10.91)
        actions = output["action"]
        turn = (actions[:, 1] - actions[:, 0]).reshape(2, -1)
        effect = (turn[0] - turn[1]) * (2 * side.float() - 1)
        if apply:
            result.add_(torch.stack((
                (late & matched[0]).sum(), (late & matched[1]).sum(), (late & matched.all(0)).sum(), late.sum(),
                (effect * at_choice).sum(), (effect.abs() * at_choice).sum(),
                ((effect > 0) & at_choice).sum(), at_choice.sum())))
            base.static_copy(memory, next_memory)
            tick.add_(1)

    if graph:
        warmup, _ = capture(lambda: process(False))
        del warmup
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            process(True)
        for _ in range(ticks):
            captured.replay()
    else:
        for _ in range(ticks):
            process(True)
    a, b, both, n_late, mean, amplitude, right, n_choice = result.tolist()
    return {
        "late_eligible_ticks": int(n_late),
        "late_probe_original": a / n_late if n_late else None,
        "late_probe_flipped": b / n_late if n_late else None,
        "late_probe_both_correct": both / n_late if n_late else None,
        "choice_ticks": int(n_choice), "command_aligned_turn_delta_mean": mean / n_choice if n_choice else None,
        "turn_delta_mean_abs": amplitude / n_choice if n_choice else None,
        "command_aligned_turn_fraction": right / n_choice if n_choice else None,
    }


def diagnose(path, scenarios, device, command_pair=True):
    model, probe, saved = load(path, device)
    rows = {}
    for key in scenarios:
        scene = base.one_scenario(512, 256, "unseen", device, key)
        metrics, raw = evaluate(model, scene, 256, probe=probe, routing=isinstance(model, RoutedFreeTopo))
        oracle, _ = evaluate(None, scene, 256)
        row = {"metrics": metrics, "oracle": oracle, "events": events(raw)}
        if command_pair:
            other = base.modify(scene, query=~scene.query)
            paired_metrics, paired = evaluate(model, other, 256, probe=probe)
            eligible = raw["any_stop"] & paired["any_stop"]
            switched = raw["first_stop_side"] != paired["first_stop_side"]
            correct_both = raw["first_stop_target"] & paired["first_stop_target"]
            row["counterbalanced_command"] = {
                "metrics": paired_metrics, "events": events(paired), "stopped_both": int(eligible.sum()),
                "flipped_first_stop": int((eligible & switched).sum()),
                "correct_on_both": int(correct_both.sum()),
                "both_safe_arrival": int((raw["safe_reached"] & paired["safe_reached"]).sum()),
            }
            row["common_suffix"] = common_suffix(model, probe, scene, key + 619)
        rows[str(key)] = row
    return {"checkpoint_sha256": digest(path), "checkpoint_update": saved["update"],
            "config": saved["config"], "trials": rows, "gate_eligible": False}


def v2_reference(device):
    path = V2_RUN / "closed2_mamba_stable_s0_best.pt"
    model = load_v2(path, device)
    trials = {}
    for seed in GATE_SEEDS:
        scene = base.one_scenario(512, 256, "unseen", device, seed)
        summary, raw = evaluate(model, scene, 256)
        trials[str(seed)] = {"metrics": summary, "events": events(raw)}
    output = {"checkpoint": path.name, "sha256": digest(path), "trials": trials}
    base.json_write(RUN / "selfgen_vehicle_v3_v2_reference.json", output)


def screen(label):
    rows = {}
    for name in (MODELS[0], MODELS[2]):
        path = checkpoint(label, name, 0)
        meta = base.json_read(path.with_suffix(".json"))
        source = path.with_name(path.stem + "_diagnostic.json")
        data = base.json_read(source)
        if (not meta["complete"] or meta["sha256"] != data["checkpoint_sha256"]
                or meta["sha256"] != digest(path)
                or set(data["trials"]) != set(map(str, GATE_SEEDS))):
            raise ValueError(f"Completed two-batch screen unavailable for {name}")
        trials = {key: item["metrics"]["safe_arrival"] for key, item in data["trials"].items()}
        if any(value["n"] != 512 for value in trials.values()):
            raise ValueError("Every mandatory holdout batch must have 512 episodes")
        rows[name] = {"checkpoint_sha256": data["checkpoint_sha256"], "trials": trials,
                      "below_gate": any(item["count"] < 256 for item in trials.values()),
                      "source": source.name}
    outcome = {"label": label, "status": "failed" if any(v["below_gate"] for v in rows.values()) else "incomplete",
               "scene_seeds": GATE_SEEDS, "threshold": 0.5, "completed_candidate_screens": rows,
               "four_model_gate_complete": False}
    base.json_write(RUN / f"selfgen_vehicle_v3_{label}_screen.json", outcome)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label")
    parser.add_argument("--model", choices=MODELS, default="mamba_stable")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gate-scenes", action="store_true")
    parser.add_argument("--v2-reference", action="store_true")
    parser.add_argument("--screen", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest()
    if args.v2_reference:
        v2_reference(args.device)
    if args.label:
        if args.screen:
            screen(args.label)
            return
        path = checkpoint(args.label, args.model, 0)
        seeds = GATE_SEEDS if args.gate_scenes else (6_311_669, 6_882_331)
        report = diagnose(path, seeds, args.device)
        base.json_write(path.with_name(path.stem + "_diagnostic.json"), report)
        for key, row in report["trials"].items():
            print(args.label, key, row["metrics"]["safe_arrival"], row["metrics"]["first_stop_correct_side"],
                  row["metrics"]["row_clear"], flush=True)


if __name__ == "__main__":
    main()
