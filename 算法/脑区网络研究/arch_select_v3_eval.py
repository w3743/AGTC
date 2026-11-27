"""Native exact-age, growth, and lifetime experiments for the fair protocols."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import tempfile

import numpy as np

from arch_select_v1_audit import bootstrap_contrasts, episode_losses, holm, random_growth
from arch_select_v2_eval import live_deltas, native_environment, resource_snapshot, summarize_episode, window_metrics
from arch_select_v3_front import ADDRESS
from arch_select_v3_native import MATCHED_COLUMNS, RUN, build, invoke, stream
from arch_select_v3_tasks import BLOCKS, EVAL_ANCHORS, generate
from arch_select_v3_tests import LIVE, growth_continuity
from arch_select_v3_train import NAMES, PROTOCOLS, path_for, signature, write_json

EPISODES = 96
DRAWS = 4096
TIMING_TICKS = 131072


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint(protocol, seed, kind):
    return path_for(protocol, seed, kind) / "stage0.ftbin"


def provenance(seed, arms):
    records = {}
    for protocol, kind in arms:
        root = path_for(protocol, seed, kind)
        record = read(root / "stage0.json")
        if (record["source_sha256"]!=signature(kind) or record["ood_training_ticks"] or
                record["labels"]!=(["key", "write"] if protocol=="A" else []) or
                not .095<=record["nominal_dropout"]<=.105):
            raise ValueError(f"invalid Stage-0 provenance at {root}")
        records[f"{protocol}/{NAMES[kind]}"] = dict(record, checkpoint_sha256=sha(root/"stage0.ftbin"))
    common = ("task_sha256", "schedule_sha256", "batch", "ticks", "steps", "corpus")
    if len({tuple(row[k] for k in common) for row in records.values()})!=1:
        raise ValueError("Stage-0 data, minibatches, or training budget differ")
    if len({row["aux_sha256"] for row in records.values() if row["protocol"]=="A"})!=1:
        raise ValueError("Protocol A auxiliary labels differ")
    return records


def dataset(scratch, name, seed, count, age, ood=False):
    data = generate(seed, count, age+1, ood=ood, anchor=True)
    if not (np.all(data.anchor_score.sum(axis=1)==1) and
            np.all(data.score[data.anchor_score] & (data.age[data.anchor_score]==age))):
        raise ValueError(f"invalid age-{age} probes")
    path = scratch / f"{name}.bin"
    stream(path, data.x, data.y, data.score)
    return data, path


def gate_audit(rows, data):
    gate = rows["confidence"] > 0
    key = np.argsort(ADDRESS)[data.key]
    address = key[:, :1]
    late_reserved = gate[:, 1:] & (rows["key"][:, 1:]==address)
    ordinary_queries = ~data.write
    impulse_queries = ordinary_queries & (data.impulse & ~data.freeze).any(-1)
    return dict(bind_gate_open=float(gate[:, 0].mean()),
                bind_address=float((rows["key"][:, 0]==key[:, 0]).mean()),
                query_address=float((rows["key"][data.anchor_score]==key[data.anchor_score]).mean()),
                new_reserved_write_episodes=float(late_reserved.any(-1).mean()),
                query_gate_open=float(gate[ordinary_queries].mean()),
                impulse_query_gate_open=float(gate[impulse_queries].mean()) if impulse_queries.any() else None,
                impulse_query_ticks=int(impulse_queries.sum()))


def offline(exe, seed, arms, scratch, ages=EVAL_ANCHORS):
    evidence = {}
    scores = {f"{protocol}/{NAMES[kind]}": {"nominal": {}, "ood": {}}
              for protocol, kind in arms}
    for age in ages:
        pair = {tag: dataset(scratch, f"{tag}-{age}", 33800+10*seed+age, EPISODES, age, tag=="ood")
                for tag in ("nominal", "ood")}
        for name in ("y", "score", "age", "write", "key", "anchor_score"):
            if not np.array_equal(getattr(pair["nominal"][0], name), getattr(pair["ood"][0], name)):
                raise ValueError(f"unpaired probe {name}")
        for tag, (data, path) in pair.items():
            evidence[f"{tag}_{age}"] = sha(path)
            for protocol, kind in arms:
                rows, _ = invoke(exe, checkpoint(protocol, seed, kind), path, scratch/"result.bin",
                                 columns=MATCHED_COLUMNS[kind])
                summary, losses, anchors = summarize_episode(rows["y"], data)
                base = f"{protocol}/{NAMES[kind]}"
                scores[base][tag][str(age)] = dict(summary, anchor_hits=int(anchors.sum()),
                                                   episode_rmse_mean=float(np.sqrt(losses[:, 1]).mean()))
                if kind==3:
                    scores[base][tag][str(age)]["write_audit"] = gate_audit(rows, data)
    return scores, evidence


def live_windows(output, data):
    offset = 0
    result = {}
    for name, length, *_ in BLOCKS:
        ranges = {"all": (0, length), "first10": (0, int(length*.10)),
                  "first20": (0, int(length*.20)), "last20": (length-int(length*.20), length)}
        result[name] = {tag: window_metrics(output[a+offset:b+offset], data.y[0, a+offset:b+offset],
                                            data.score[0, a+offset:b+offset])
                        for tag, (a, b) in ranges.items()}
        offset += length
    return result


def live_experiment(exe, protocol, seed, scratch):
    data = generate(45060+seed, 1, LIVE, live=True)
    inp, out = (scratch / name for name in ("live.bin", "live-result.bin"))
    feedback = np.zeros(data.score.shape, dtype=bool)
    feedback[:, :sum(b[1] for b in BLOCKS[:3])] = True
    stream(inp, data.x, data.y, data.score, feedback)
    path = checkpoint(protocol, seed, 3)
    rows, state = invoke(exe, path, inp, out, mode="live")
    rows = rows[0]
    windows = live_windows(rows["y"], data)
    deltas = live_deltas(windows)
    continuity = growth_continuity(exe, path, scratch, data, rows, state, feedback)
    groups = []
    for group, tick in zip(state["groups"], state["freeze"]):
        row = group["final"]
        groups.append(dict(freeze_tick=tick, frozen_bit_exact=bool(tick>=0 and
                           row.tobytes()==group["snapshot"].tobytes() and
                           group["prototype"].tobytes()==group["frozen_prototype"].tobytes()),
                           coverage=int((row["visits"]>=2).sum()), credits=int(row["credits"]),
                           addresses=int(row["seen_keys"]).bit_count(),
                           prototype=group["prototype"].tolist()))
    occupancy = {}
    offset = 0
    for name, length, rule, *_ in BLOCKS:
        section = rows[offset:offset+length]
        occupancy[name] = dict(ticks=np.bincount(section["group"], minlength=3).tolist(),
                               last20=np.bincount(section["group"][-int(length*.2):], minlength=3).tolist(),
                               expected=rule, feedback_updates=int(section["updated"].sum()))
        offset += length
    no_feedback = all(occupancy[n]["feedback_updates"]==0 for n in ("return_nominal", "return_rule1"))
    return dict(windows=windows, deltas=deltas, growth=state["events"], freeze=groups,
                continuity=continuity, occupancy=occupancy, return_feedback_free=no_feedback,
                input_sha256=sha(inp), all_groups_frozen=bool(state["allocated"]==3 and
                                                             all(g["frozen_bit_exact"] for g in groups))), rows


def smoke(exe, scratch):
    seed = 0
    arms = [(protocol, kind) for protocol in PROTOCOLS for kind in (3, 5)]
    training = provenance(seed, arms)
    scores, evidence = offline(exe, seed, arms, scratch)
    checks, live = {}, {}
    for protocol in PROTOCOLS:
        candidate, mamba = (scores[f"{protocol}/{NAMES[k]}"] for k in (3, 5))
        run, _ = live_experiment(exe, protocol, seed, scratch)
        live[protocol] = run
        candidate_rmse = np.mean([r["rmse"] for r in candidate["ood"].values()])
        mamba_rmse = np.mean([r["rmse"] for r in mamba["ood"].values()])
        checks[protocol] = dict(nominal_anchor_512=candidate["nominal"]["512"]["anchor"]>=.70,
                                ood_anchor_512=candidate["ood"]["512"]["anchor"]>=.45,
                                rmse_below_mamba=bool(candidate_rmse<mamba_rmse),
                                both_returns=run["deltas"]["joint_zero_forgetting"],
                                isolation_and_coverage=run["all_groups_frozen"] and
                                all(g["coverage"]==16 and g["addresses"]==8 for g in run["freeze"]),
                                feedback_free_returns=run["return_feedback_free"])
    result = dict(passed=all(v for row in checks.values() for v in row.values()),
                  gates=checks, seed=seed, episodes=EPISODES, evidence=evidence, training=training,
                  scores=scores, live=live, binary_sha256=sha(exe))
    write_json(RUN/"smoke_gate.json", result)
    print(json.dumps(dict(passed=result["passed"], gates=checks,
                         live={p: r["deltas"] for p, r in live.items()})), flush=True)
    return result["passed"]


def lesion_audit(exe, seed, protocol, scratch):
    calibration = dataset(scratch, "calibration", 64238+seed, 10, 256)
    holdout = dataset(scratch, "holdout", 64285+seed, 36, 512)
    path = checkpoint(protocol, seed, 3)

    def losses(pair, mask):
        data, inp = pair
        rows, _ = invoke(exe, path, inp, scratch/"lesion-result.bin", columns=24, lesion=mask)
        return episode_losses(rows["y"], data.y, data.score)

    base = losses(calibration, 0)
    disjoint = np.stack([losses(calibration, 1 << col)-base for col in range(24)])

    def hidden(slow, fast):
        return [losses(holdout, sum(1 << col for col in group)) for group in ([], slow, fast)]

    return bootstrap_contrasts(disjoint, hidden, 9210+seed)


def evaluate(exe, seeds, scratch):
    arms = [(p, k) for p, kinds in PROTOCOLS.items() for k in kinds]
    nulls = {p: [] for p in PROTOCOLS}
    observed = {p: [] for p in PROTOCOLS}
    for seed in seeds:
        training = provenance(seed, arms)
        scores, evidence = offline(exe, seed, arms, scratch)
        edge, edge_ids = offline(exe, seed, [("A", 6), ("A", 7)], scratch, ages=(511,))
        live = {}
        for protocol in PROTOCOLS:
            evidence_live, rows = live_experiment(exe, protocol, seed, scratch)
            growth, draws = random_growth(rows["mask"], evidence_live["growth"], 5280+10*seed, DRAWS)
            evidence_live["lesion"] = lesion_audit(exe, seed, protocol, scratch)
            evidence_live["topology"] = growth
            live[protocol] = evidence_live
            nulls[protocol].append(draws)
            observed[protocol].append(growth["statistic"])
        write_json(RUN/f"evaluation_seed{seed}.json",
                   dict(seed=seed, training=training, scores=scores, boundary=edge, evidence=evidence|edge_ids,
                        live=live, episodes=EPISODES, blocks=BLOCKS, binary_sha256=sha(exe)))
        print("evaluated seed", seed, flush=True)
    p = {}
    for protocol in PROTOCOLS:
        actual = np.mean(observed[protocol], axis=0)
        null = np.mean(nulls[protocol], axis=0)
        p[protocol] = (1+(null>=actual).sum(0))/(DRAWS+1)
    corrected = holm(np.ravel(list(p.values())))
    write_json(RUN/"growth_holm.json", dict(draws=DRAWS, seeds=seeds, family_size=4,
               statistics=["gini", "peak_outdegree"],
               arms={protocol: dict(raw=p[protocol].tolist(), holm=corrected[2*i:2*i+2].tolist(),
                                    observed=observed[protocol]) for i, protocol in enumerate(PROTOCOLS)}))


def require_smoke(exe):
    gate = read(RUN/"smoke_gate.json")
    arms = [(p, k) for p in PROTOCOLS for k in (3, 5)]
    if not gate["passed"] or gate["training"]!=provenance(0, arms) or gate["binary_sha256"]!=sha(exe):
        raise RuntimeError("three-seed evaluation requires a passing, current seed-0 smoke")


def latencies(ns):
    if not len(ns):
        return None
    return dict(zip(("p50_us", "p95_us", "p99_us", "max_us"),
                    (np.percentile(ns, [50, 95, 99, 100])/1e3).tolist(), strict=True))


def timing(exe, args, scratch):
    if any(seed!=0 for seed in args.seeds):
        require_smoke(exe)
    environment = native_environment()
    affinity = os.sched_getaffinity(0)
    cpu = environment["cpu"]
    environment.update(binary_sha256=sha(exe), available=sorted(affinity),
                       clock="CLOCK_MONOTONIC_RAW", budget="offline, RK3588 limits pending")
    results = []
    os.sched_setaffinity(0, {cpu})
    try:
        environment["before"] = resource_snapshot(cpu)
        for seed in args.seeds:
            # Tile real five-block sensory trajectories. The runtime processes
            # the resulting input as one continuous stream.
            data = generate(45060+seed, 1, LIVE, live=True)
            t = np.arange(TIMING_TICKS) % LIVE
            path = checkpoint("A", seed, 3)
            inp, out = (scratch / name for name in ("timing.bin", "timing-result.bin"))
            stream(inp, data.x[:, t], data.y[:, t], data.score[:, t], True)
            for size in (16, 20, 24):
                for api in ("step", "learn"):
                    rows, _ = invoke(exe, path, inp, out, mode=f"bench-{api}", columns=size,
                                     groups=(size-12)//4)
                    rows = rows[0]
                    assert len(rows)==TIMING_TICKS and (rows["columns"]==size).all()
                    update = rows["updated"]!=0
                    results.append(dict(seed=seed, cols=size, api=api, n=len(rows),
                                        latencies=latencies(rows["ns"]), n_updates=int(update.sum()),
                                        during_update=latencies(rows["ns"][update]),
                                        binary_sha256=sha(exe), input_sha256=sha(inp)))
            print("timed seed", seed, flush=True)
        environment["after"] = resource_snapshot(cpu)
        environment["python_max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        environment["child_max_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    finally:
        os.sched_setaffinity(0, affinity)
    write_json(RUN/"timing_summary.json", results)
    write_json(RUN/"environment.json", environment)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("smoke", "seed0", "full", "timing"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    exe = build()
    with tempfile.TemporaryDirectory(prefix=f"agtc-v3-{args.stage}-") as tmp:
        scratch = Path(tmp)
        if args.stage=="smoke":
            raise SystemExit(0 if smoke(exe, scratch) else 1)
        if args.stage=="timing":
            timing(exe, args, scratch)
        elif args.stage=="seed0":
            evaluate(exe, [0], scratch)
        else:
            require_smoke(exe)
            evaluate(exe, args.seeds, scratch)


if __name__ == "__main__":
    main()
