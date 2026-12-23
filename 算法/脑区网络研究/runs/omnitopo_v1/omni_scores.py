"""Collect immutable paired scores from new and archived checkpoints."""
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import platform

import numpy as np

import public_benchmark as public
import public_benchmark_tour as public_tour
from clean_evaluate import check_scores
from omni_eval import COMPOSITION, evaluate
from omni_run import BUDGETS, CONTROLS, EPISODES, HERE, OMNI, RAW, SEEDS, TRAIN
from omni_run import configure, dest, load, read_json, sha
from omni_tour import load_tour, tour_folder
from v2_eval import Evaluator as V2Evaluator, flight
from v2_evaluate import guard
from v2_run import case_path as v2_path, load as v2_load
from v2_tour import load_tour as v2_load_tour


REFERENCE = HERE.parent / "thousand_brains_v2" / "benchmark_summary.json"
FAMILIES = (OMNI, *CONTROLS, "FreeTopo v1.1", "TBNet-v2")
SCALED = (OMNI, *CONTROLS)
SENSORS = ("cart", "lunar")
SHORT = dict(zip(FAMILIES, ("OmniTopo", "Transformer", "Mamba", "GRU", "FreeTopo", "TBNet-v2")))


def archived_policy(task, family, seed):
    if family == "TBNet-v2":
        return v2_load(task, seed)[0], v2_path(task, seed) / "checkpoint.pt"
    name = "FreeTopo" if family == "FreeTopo v1.1" else family
    model, _ = public.load(task, name, seed)
    return model, public.path_for(task, name, seed) / "checkpoint.pt"


class FreeTopoGuard(public_tour.Evaluator):
    def __init__(self, model, curve):
        super().__init__(model, curve)
        self.guard = guard("lunar")

    def __call__(self, obs, state, start):
        clean, _ = self.guard.step(obs, np.full(len(obs), start, bool))
        return super().__call__(clean, state, start)


def checked(score, seed):
    check_scores(score, seed)
    if not np.isclose(np.mean(score["returns"]), score["mean"], rtol=0., atol=1e-9):
        raise ValueError("Case mean differs from the episode mean")
    return score


def nominal_case(task, family, scale, seed):
    target = dest(task, family, scale, seed) / "evaluation.json"
    archived = scale == 1 and family != OMNI
    if archived:
        row = read_json(REFERENCE)["tasks"][task][family][seed]
        model, checkpoint = archived_policy(task, family, seed)
        if row["checkpoint_sha256"] != sha(checkpoint):
            raise ValueError(f"Archived checkpoint hash mismatch: {checkpoint}")
        data = None
    else:
        checkpoint = dest(task, family, scale, seed) / "checkpoint.pt"
        if not checkpoint.is_file():
            return
        model, data = load(task, family, scale, seed, checkpoint)
        if data["updates"] != BUDGETS[task] or data["seed"] != seed:
            raise ValueError(f"Case budget or seed mismatch: {checkpoint}")
        row = dict(seed=seed, cost=model.cost(), checkpoint_sha256=sha(checkpoint))
    prior = read_json(target) if target.exists() else None
    if (prior is not None and prior["checkpoint_sha256"] == row["checkpoint_sha256"]
            and (task != "cards" or "pairs_matched" in prior["nominal"])):
        return
    fields = ("nominal", "fault", "guard_nominal", "guard_fault") if task in SENSORS else ("nominal",)
    raw = dict(seed=seed, cost=row["cost"], checkpoint_sha256=row["checkpoint_sha256"],
               origin="archived" if archived else "new", updates=BUDGETS[task])
    for key in fields:
        score = row.get(key)
        if score is None:
            score = evaluate(task, model, seed, corrupt=key.endswith("fault"), guarded=key.startswith("guard"))
        if task == "cards" and "pairs_matched" not in score:
            replay = evaluate(task, model, seed)
            if not np.allclose(replay["returns"], score["returns"], rtol=0., atol=1e-9):
                raise ValueError(f"Card replay returns changed for {family} seed {seed}")
            score = {**score, **{k: replay[k] for k in ("pairs_matched", "max_pairs", "complete")}}
        raw[key] = checked(score, seed)
    if data is not None:
        raw["training"] = data["curves"]
        raw["elapsed"] = data["elapsed"]
    public.write_json(target, raw)
    print("SCORE", task, family, scale, seed, round(raw["nominal"]["mean"], 4), flush=True)


def archive_return(family, seed):
    ref = read_json(REFERENCE)["tours"][family][seed]
    target = tour_folder(family, 1, seed, "standard") / "archive.json"
    if target.is_file():
        return
    if family == "TBNet-v2":
        model, curve = v2_load_tour(seed)
        ckpt = v2_path("lunar", seed) / "tour.pt"
    elif family == "FreeTopo v1.1":
        model, curve = public_tour.load_tour("FreeTopo", seed)
        ckpt = public.path_for("lunar", "FreeTopo", seed) / "tour.pt"
    else:
        model, curve = load_tour(family, 1, seed, "standard")
        ckpt = public.path_for("lunar", family, seed) / "tour.pt"
    if ref.get("checkpoint_sha256") and ref["checkpoint_sha256"] != sha(ckpt):
        raise ValueError(f"Archive tour hash mismatch: {ckpt}")
    guarded = []
    for i in range(4):
        if family == "TBNet-v2":
            ev = V2Evaluator(model, curve, guard("lunar"))
            result = flight(model, seed, i, evaluator=ev)
        elif family == "FreeTopo v1.1":
            result = public.evaluate("lunar", model, seed, regime=i,
                                     evaluator=FreeTopoGuard(model, curve))
        else:
            result = evaluate("lunar", model, seed, regime=i, guarded=True)
        guarded.append(checked(result, seed))
    data = dict(updates=ref["updates"], before=ref["before"], after=ref["after"],
                returned=dict(raw=[checked(row, seed) for row in ref["returned"]], guarded=guarded),
                checkpoint_sha256=sha(ckpt), origin="archived")
    public.write_json(target, data)


def job(args):
    fn, *params = args
    fn(*params)


def score_all(workers):
    jobs = [
        (nominal_case, task, family, scale, seed)
        for scale, tasks, families in ((1, public.TASKS, FAMILIES), (10, ("cards", "lunar"), SCALED))
        for task in tasks for family in families for seed in SEEDS
    ]
    jobs += [(archive_return, family, seed) for family in FAMILIES if family != OMNI for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=workers, initializer=configure) as executor:
        list(executor.map(job, jobs))


def collect():
    missing = []
    nominal, standard, combo = {"1": {}, "10": {}}, {"1": {}, "10": {}}, {}
    for scale, tasks, families in ((1, public.TASKS, FAMILIES), (10, ("cards", "lunar"), SCALED)):
        for task in tasks:
            group = nominal[str(scale)].setdefault(task, {})
            for family in families:
                group[family] = []
                for seed in SEEDS:
                    path = dest(task, family, scale, seed) / "evaluation.json"
                    if path.is_file():
                        row = read_json(path)
                        if "training" in row:
                            row["training"] = row["training"][15::16]
                        group[family].append(row)
                    else:
                        missing.append(str(path.relative_to(RAW)))
        for family in families:
            for seed in SEEDS:
                kind = "archive" if scale == 1 and family != OMNI else "tour"
                path = tour_folder(family, scale, seed, "standard") / f"{kind}.json"
                add_tour(standard[str(scale)], family, seed, path, missing)
    for family in SCALED:
        for seed in SEEDS:
            path = tour_folder(family, 1, seed, "composition") / "tour.json"
            add_tour(combo, family, seed, path, missing)
    pilots = {}
    for label, root in (("linear", RAW / "pilot-a-linear"), ("tanh", RAW)):
        pilots[label] = {task: read_json(root / f"{task}-{OMNI}-1x-s0" / "pilot.json")
                         for task in ("lunar", "repeat", "cart")}
    versions = {pkg: importlib.metadata.version(pkg) for pkg in ("torch", "numpy", "gymnasium", "popgym")}
    archives = {name: sha(HERE.parent / name / "benchmark_summary.json") for name in (
        "public_benchmarks_v1", "thousand_brains_v1", "thousand_brains_clean_v1", "thousand_brains_v2"
    )}
    source = {p.name: sha(p) for p in sorted(HERE.glob("*.py"))}
    return dict(nominal=nominal, standard=standard, composition=combo, missing=missing, pilots=pilots,
                protocol=dict(reference_commit="056cfa8a", seeds=SEEDS, episodes=EPISODES,
                              trainer=TRAIN, updates=BUDGETS, standard=public.REGIMES,
                              standard_r3_side_thruster_duty=.5, composition=COMPOSITION,
                              composition_training_regimes=[0, 1, 2],
                              tour_updates=public_tour.TOUR_UPDATES, versions=versions, platform=platform.platform(),
                              source_sha256=source, archive_sha256=archives,
                              lunar_guard_calibration_sha256=sha(v2_path("lunar", 0).parent / "guard-lunar.json")))


def add_tour(group, family, seed, path, missing):
    rows = group.setdefault(family, [])
    if not path.is_file():
        missing.append(str(path.relative_to(RAW)))
        return
    row = read_json(path)
    row["seed"] = seed
    phases = 3 if row.get("suite") == "composition" else 4
    if (row["updates"] != public_tour.TOUR_UPDATES or len(row["before"]) != phases
            or len(row["after"]) != phases):
        raise ValueError(f"Incompatible tour budget: {path}")
    for modes in row["returned"].values():
        if len(modes) != 4:
            raise ValueError(f"Four evaluation regimes expected: {path}")
        for result in modes:
            checked(result, seed)
    if "growth" in row:
        sizes = [(r["policy_parameters"], r["forward_parameters"]) for r in row["growth"]]
        row["growth"] = [r for i, r in enumerate(row["growth"])
                         if i == 0 or i + 1 == len(sizes) or sizes[i] != sizes[i-1]]
    rows.append(row)


METRICS = (
    ("cards", "nominal", "Concentration", 3),
    ("repeat", "nominal", "RepeatPrevious", 3),
    ("cart", "nominal", "CartPole clean, raw", 3),
    ("cart", "guard_nominal", "CartPole clean, guarded", 3),
    ("cart", "fault", "CartPole faults, raw", 3),
    ("cart", "guard_fault", "CartPole faults, guarded", 3),
    ("lunar", "nominal", "Lunar clean, raw", 2),
    ("lunar", "guard_nominal", "Lunar clean, guarded", 2),
    ("lunar", "fault", "Lunar faults, raw", 2),
    ("lunar", "guard_fault", "Lunar faults, guarded", 2),
)
SCALE_METRICS = (METRICS[0], *METRICS[6:], ("tour", "raw", "Tour raw macro", 2),
                 ("tour", "guarded", "Tour guarded macro", 2))


def tour_values(data, scale, family, mode="raw", regime=None, composition=False):
    group = data["composition"] if composition else data["standard"][str(scale)]
    if family == OMNI and mode == "raw":
        mode = "nnls"
    return [float(np.mean([r["mean"] for r in row["returned"][mode]])) if regime is None
            else row["returned"][mode][regime]["mean"]
            for row in group.get(family, ()) if mode in row["returned"]]


def values(data, scale, task, family, field):
    if task == "tour":
        return tour_values(data, scale, family, field)
    return [row[field]["mean"] for row in data["nominal"][str(scale)].get(task, {}).get(family, ())
            if field in row]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    score_all(args.workers)
