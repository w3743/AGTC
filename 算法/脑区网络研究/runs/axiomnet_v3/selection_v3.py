"""Predeclared nine-domain ranking for the seed-0 experiment."""
from statistics import mean

from models_v3 import CANDIDATES
from protocol_v3 import FORECAST, LUNAR, PUBLIC, V1, V2, read

METRICS = ("accuracy", "return", "mse", "mae", "bpb")
LOWER_IS_BETTER = {"mse", "mae", "bpb"}
ARCHIVES = {name: folder / "benchmark_summary.json"
            for name, folder in (("public", PUBLIC), ("v1", V1), ("v2", V2))}
LUNAR_ARCHIVE = {"nominal": "Lunar clean", "sensor_faults": "Lunar sensor",
                 "heavy_wind": "Lunar heavy/wind", "composite": "Lunar composite"}
# Each task has one vote in the mean. A unit is a practical change in its metric.
# Tuple entries are regime, metric, scale and weight.
RULES = {
    "Parity": [("L32", "accuracy", .10, 1), ("L64", "accuracy", .10, 1),
               ("L128", "accuracy", .10, 2), ("L256", "accuracy", .10, 4)],
    "A4": [("L32", "accuracy", .10, 1), ("L64", "accuracy", .10, 2), ("L128", "accuracy", .10, 4)],
    "Hopper-v5": [(k, "return", 500, 1) for k in ("clean", "velocity_dropout")],
    "Walker2d-v5": [(k, "return", 250, 1) for k in ("clean", "velocity_dropout")],
    FORECAST: [(k, "mse", .02, 1) for k in ("clean", "sensor_stress")],
    LUNAR: [(k, "return", 100, 2 if k == "sensor_faults" else 1) for k in LUNAR_ARCHIVE],
    "MQAR-256": [(k, "accuracy", .001, 1) for k in ("L256", "L512")],
    "SpeechCommands-v2": [(k, "accuracy", .02, 1) for k in ("clean", "noise_5db", "time_dropout")],
    "WikiText-2": [(k, "bpb", .02, 1) for k in ("L256", "L512", "L1024")],
}


def archived_values(data, v2_rows, task, regime, metric):
    row = v2_rows.get((task, regime, metric))
    if task in ("Parity", "A4"):
        return row["v1"], row["v2"], row["baselines"]
    if task == LUNAR:
        metrics = data["v1"]["control"][LUNAR_ARCHIVE[regime]]
    else:
        source = data["public"]["metrics"].get(task, {})
        metrics = {family: record[f"{regime}/{metric}"] for family, record in source.items()
                   if f"{regime}/{metric}" in record}
    return (metrics.get("AxiomNet"), row["v2"] if row else None,
            {family: values for family, values in metrics.items() if family not in ("AxiomNet", "OmniTopo")})


def compare(records):
    from run_v3 import STRENGTH_FLOORS

    data = {name: read(path) for name, path in ARCHIVES.items()}
    v2_rows = {(r["task"], r["regime"], r["metric"]): r for r in data["v2"]["rows"]}
    scores = {}
    for family in CANDIDATES:
        domains, shortfalls = {}, []
        guarded_domains = set()
        for task, rules in RULES.items():
            contributions = []
            for regime, metric, scale, weight in rules:
                observed = records[task][family]["test"][regime][metric]
                v1, _, _ = archived_values(data, v2_rows, task, regime, metric)
                direction = -1 if metric in LOWER_IS_BETTER else 1
                relative = direction * (observed - v1["seeds"][0]) / scale
                contributions.append(weight * max(-3, min(3, relative)))
                if task not in STRENGTH_FLOORS:
                    continue
                # Allow one practical unit of seed-0 drift where no absolute target was given.
                limit = STRENGTH_FLOORS[task].get(regime, v1["seeds"][0] - direction * scale)
                shortfall = direction * (limit - observed) / scale
                if shortfall > 0:
                    guarded_domains.add(task)
                    shortfalls.append(dict(task=task, regime=regime, observed=observed, limit=limit,
                                           scaled_shortfall=shortfall))
            domains[task] = sum(contributions) / sum(row[3] for row in rules)
        scores[family] = dict(domain_scores=domains, cross_domain_score=mean(domains.values()),
                              strength_domains_missed=sorted(guarded_domains), shortfalls=shortfalls)

    def rank(family):
        score = scores[family]
        return (len(score["strength_domains_missed"]), -score["cross_domain_score"],
                sum(r["scaled_shortfall"] for r in score["shortfalls"]), CANDIDATES.index(family))

    winner = min(CANDIDATES, key=rank)
    chosen = scores[winner]
    if chosen["strength_domains_missed"]:
        reason = "Both candidates missed strength criteria. The ranking selected the confirmation candidate with that limitation."
    else:
        reason = "The selected candidate met all strength criteria and led among eligible candidates on the nine-task ranking."
    return dict(winner=winner, reason=reason, candidates=scores, rules=RULES,
                strength_criteria_met=not chosen["strength_domains_missed"])
