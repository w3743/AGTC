"""Render the three-seed decision matrix and supporting metric tables."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from arch_select_v1_model import NAMES
from arch_select_v1_native import RUN
from arch_select_v1_train import path_for, write_json

SEEDS = [0, 1, 2]
HORIZONS = ["512", "1024"]
FIELD = ["memory", "anchor", "rmse", "event_ap"]
SCORES = ["memory", "rmse"]
RULES = ["rule1", "rule2"]
RETURNS = ["nominal", "rule1"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect():
    summaries = []
    for kind, name in enumerate(NAMES):
        files = [{key: read(path_for(seed, kind)/f"{key}.json")
                  for key in ("offline", "live", "timing", "stage0", "followup")}
                 for seed in SEEDS]
        row = dict(name=name, files=files)
        for group in ("nominal", "ood"):
            row[group] = {s: np.array([np.mean([f["offline"][group][h][s] for h in HORIZONS])
                                       for f in files]) for s in FIELD}
        for group, blocks in (("acquisition", RULES), ("retention", RETURNS)):
            row[group] = {b: {s: np.array([f["live"]["deltas"][group][b][s] for f in files])
                              for s in SCORES} for b in blocks}
        row["strict"] = sum(f["live"]["deltas"]["joint_zero_forgetting"] for f in files)
        row["timing"] = np.array([[f["timing"][mode]["ns"] for mode in ("bench", "bench-learn")]
                                  for f in files]) / 1000
        if kind < 4:
            row["growth"] = [len(f["live"]["events"]) for f in files]
            row["dissociation"] = sum(f["live"]["audit"]["lesion"]["double_dissociation"] for f in files)
        summaries.append(row)
    return summaries


def stat(x, decimals=2, scale=1, signed=False):
    x = np.asarray(x, dtype="f8") * scale
    mean = f"{x.mean():+.{decimals}f}" if signed else f"{x.mean():.{decimals}f}"
    return f"{mean} ± {x.std(ddof=1):.{decimals}f}"


def core(score):
    return " / ".join(stat(score[f], 3 if f=="rmse" else 1, 1 if f=="rmse" else 100) for f in FIELD)


def live_format(row, group, block):
    s = row[group][block]
    return f"{stat(s['memory'], 1, 100, True)} / {stat(s['rmse'], 3, signed=True)}"


def table(lines, header, body):
    lines.extend(["| " + " | ".join(header) + " |",
                  "| " + " | ".join(["---"]*len(header)) + " |"])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in body)
    lines.append("")


def describe(a, b):
    delta = a-b
    return dict(mean=float(delta.mean()), std=float(delta.std(ddof=1)),
                positives=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                negatives=int((delta < 0).sum()), seed_deltas=delta.tolist())


def compare(a, b):
    paired = {g: {f: describe(a[g][f], b[g][f]) for f in FIELD} for g in ("nominal", "ood")}
    for g in ("acquisition", "retention"):
        paired[g] = {block: {f: describe(a[g][block][f], b[g][block][f]) for f in SCORES}
                     for block in a[g]}
    paired["latency_p99_us"] = {mode: describe(a["timing"][:, m, 2], b["timing"][:, m, 2])
                               for m, mode in enumerate(("step", "step_and_learn"))}
    return paired


def report(rows):
    gate = read(RUN/"gate.json")
    holm = read(RUN/"growth_holm.json")["results"]
    parity = [read(RUN/f"trained_parity_seed{s}.json") for s in SEEDS]
    cut = RUN/"arch_select_v1_decision.md"
    decision = cut.read_text(encoding="utf-8") if cut.exists() else ""
    lines = ["# AGTC abstract architecture selection", "", decision.rstrip(), "",
             "## Seven architectures × five capabilities", "",
             "Entries give mean ± sample SD over seeds 0, 1 and 2. Offline and online evaluation "
             "ran the exported Stage-0 checkpoints in the ARM64 C++20 executable.", "",
             "P1 and P2 give all-query accuracy %, exact age-512/1024 accuracy %, tracking RMSE "
             "and event average precision %. P3 gives Rule 1 and Rule 2 last-20% minus first-10% "
             "memory accuracy in percentage points and tracking RMSE, followed by joint strict "
             "retention passes. P4 gives recruitment events by seed, held-out lesion passes, and "
             "Holm-adjusted Gini and hub p-values. P5 gives p99 latency in µs for both APIs.", ""]
    body = []
    for i, row in enumerate(rows):
        p4 = "—"
        if i < 4:
            p = holm[i]["holm"]
            p4 = f"{'/'.join(map(str,row['growth']))}; {row['dissociation']}/3; {p[0]:.3f}/{p[1]:.3f}"
        body.append([row["name"], core(row["nominal"]), core(row["ood"]),
                     "<br>".join(live_format(row, "acquisition", r) for r in RULES) + f"<br>{row['strict']}/3",
                     p4, " / ".join(stat(row["timing"][:, m, 2]) for m in (0, 1))])
    table(lines, ["Architecture", "P1 · Nominal", "P2 · OOD", "P3 · Live", "P4 · Growth / lesion",
                  "P5 · Native p99"], body)

    g = gate["tasks"]
    raw_tracking = read(RUN/"raw_sensor_tracking_audit.json")["ratios"]
    lines += ["## P1 and P2 · Mixed streams and OOD corruption", "",
              "Eight interleaved keys are bound at episode start. Other keys continue to overwrite. "
              "Non-write payloads are equal-energy decoys. One reserved key has its first and only "
              "binding queried at exactly age 512 or age 1024. Accuracy uses non-write queries of "
              "age ≥2. Event positives require both the physical threshold and the stored class "
              "subset. Frozen tracking scores begin at tick 64.", "",
              f"An independent current-frame quadratic decoder reached {g['memory_frame']:.2%} "
              f"memory accuracy against 6.25% chance. The single-frame tracking comparator's "
              f"RMSE was {g['tracking']['ratio'][0]:.2f}× and {g['tracking']['ratio'][1]:.2f}× "
              "the causal filter’s by axis, with the same uncorrupted latent observations and gain "
              f"given to both. Threshold-only and context-only oracle event precision were "
              f"{g['event_precision_state_only']:.1%} and {g['event_precision_context_only']:.1%}.", "",
              f"A supplemental comparator using exactly the raw nominal inputs achieved causal "
              f"RMSE ratios of {raw_tracking[0]:.2f}× and {raw_tracking[1]:.2f}×. The second raw-sensor "
              "axis fell below 3× in this check.", "",
              "Each seed uses identical training examples and minibatches across all seven models. "
              "Nominal inputs have 10% nonzero channel replacement and mild Gaussian noise. "
              "OOD applies 35% replacement, 5% high impulses and per-channel 120-tick freezes. "
              "Replacement and impulse rates refer to masks sampled before freezes. Paired nominal "
              "and OOD episodes share targets. Each condition uses 96 independent sequences per "
              "seed and horizon.", ""]
    body = []
    for row in rows:
        for group in ("nominal", "ood"):
            scores = [core({f: [s["offline"][group][h][f] for s in row["files"]] for f in FIELD})
                      for h in HORIZONS]
            body.append([row["name"], group, *scores])
    table(lines, ["Architecture", "Sensors", "512 acc / anchor / RMSE / AP",
                  "1024 acc / anchor / RMSE / AP"], body)

    lines += ["## P3 · Feedback and return tests", "",
              "Each checkpoint runs one uninterrupted 16,384-tick stream through nominal, OOD, "
              "Rule 1, Rule 2, return nominal and return Rule 1. The forward call receives only "
              "sensors. All models use the same normalized eligibility update after prediction, "
              "with persistent state and weights, zero BPTT and zero replay. Both novel "
              "codebooks have cosine overlap 0.45 with nominal. Live candidates begin at "
              "16 columns and use the same boundary-blind sustained-error trigger.", "",
              "Each return compares its final 20% against the final 20% of the previous "
              "matching block. A strict seed pass requires non-decreasing accuracy and "
              "non-increasing tracking RMSE on both returns. Frozen-control traces quantify "
              "score drift across different samples in the stream.", ""]
    table(lines, ["Architecture", "Rule 1 Δ pp / RMSE", "Rule 2 Δ pp / RMSE", "Return nominal Δ pp / RMSE",
                  "Return Rule 1 Δ pp / RMSE", "Joint strict passes / 3"], [
        [row["name"], *(live_format(row, "acquisition", r) for r in RULES),
         *(live_format(row, "retention", r) for r in RETURNS), row["strict"]] for row in rows])
    body = []
    for row in rows:
        for rule in RULES:
            entries = [f["followup"]["shots"][rule] for f in row["files"]]
            body.append([row["name"], rule, *(stat([f[b]["memory"] for f in entries], 1, 100)+" / "+
                        stat([f[b]["frozen"] for f in entries], 1, 100)
                        for b in ("one", "two_to_four", "age_two"))])
    lines += ["One- and two-to-four-shot bins count scored feedback of the same class "
              "within the current novel block. Age two is a query two ticks after its last "
              "single binding write. Cells give online and frozen accuracy in percent. Early-shot "
              "bins are small and may include knowledge retained from earlier blocks.", ""]
    table(lines, ["Architecture", "Rule", "One feedback", "Two–four feedback", "Age 2 query"], body)

    lines += ["## P4 · Self-generation and specialization", "",
              "The 4,096-draw conditional null preserves recruitment timing, eligible older "
              "columns, parent counts and the number of links for each wired destination. "
              "Functional links require ≥5 pre/post coactivations for eligibility. It tests "
              "out-degree Gini and maximum out-degree, with Holm correction across four candidates "
              "and two statistics. C1–C3 contribute parent tags. C4 contributes tags and "
              "functional synapses.", "",
              "Single-column readout silencing on ten calibration episodes ranks columns by "
              "standardized memory cross-entropy harm minus tracking MSE harm. The top and bottom "
              "three define disjoint slow and fast groups. On 36 fresh episodes per seed, both "
              "paired contrasts need a bootstrap 95% lower limit above zero plus positive "
              "damage to the intended task. The intervention preserves routing and state updates.", ""]
    body = []
    for i, row in enumerate(rows[:4]):
        audit = [x["live"]["audit"] for x in row["files"]]
        p = holm[i]
        body.append([row["name"], "/".join(map(str,row["growth"])),
                     "/".join(str(x["growth"]["synapses"]) for x in audit),
                     f"{p['gini']:.3f} / {p['hub']:.2f}", " / ".join(f"{s:.4f}" for s in p["holm"]),
                     stat([x["lesion"]["difference"][0] for x in audit], 4, signed=True),
                     stat([x["lesion"]["difference"][1] for x in audit], 5, signed=True), f"{row['dissociation']}/3"])
    table(lines, ["Architecture", "Recruitments by seed", "Synapses by seed", "Gini / hub",
                  "Holm adjusted p", "Memory CE contrast", "Tracking MSE contrast", "Double dissociation"], body)
    wires = [x["followup"]["wiring"] for x in rows[3]["files"]]
    table(lines, ["C4 wired minus bare, fixed births", "Final 20% Δ memory pp", "Final 20% Δ tracking RMSE"], [
        [name, stat([x["final20_wired_minus_bare"][name]["memory"] for x in wires], 2, 100, True),
         stat([x["final20_wired_minus_bare"][name]["rmse"] for x in wires], 4, signed=True)]
        for name in ("rule1", "rule2", "return_nominal", "return_rule1")])

    pairs = {f"{c['name']}_vs_{b['name']}": compare(c, b) for c in rows[:4] for b in rows[4:]}
    write_json(RUN/"paired_differences.json", pairs)
    lines += ["Paired differences below use identical seeds and are candidate minus Static Sparse. "
              "The live columns compare acquisition changes. The paired JSON adds Mamba and "
              "Transformer comparisons, return blocks, event AP and per-seed signs.", ""]
    table(lines, ["Candidate − B1", "P1 acc pp", "P1 anchor pp", "P1 RMSE", "P2 acc pp",
                  "P2 anchor pp", "P2 RMSE", "P3 Rule 1 pp / RMSE", "P3 Rule 2 pp / RMSE"], [
        [row["name"], *(stat(row[g][f]-rows[4][g][f], 3 if f=="rmse" else 1,
                             1 if f=="rmse" else 100, True)
                        for g in ("nominal", "ood") for f in FIELD[:3]),
         *(" / ".join(stat(row["acquisition"][r][f]-rows[4]["acquisition"][r][f],
                           3 if f=="rmse" else 1, 1 if f=="rmse" else 100, True) for f in SCORES)
           for r in RULES)] for row in rows[:4]])

    lines += ["## P5 · MAC accounting, parity and timing", ""]
    ledger = []
    for i, row in enumerate(rows):
        totals = [sum(v.values()) + (32 if i in (1,3) else 0) + (3 if i in (2,3) else 0)
                  + (64 if i==6 else 0) for v in gate["mac"]["terms"][row["name"]].values()]
        ledger.append(totals)
    flattened = [n for counts in ledger for n in counts]
    spread = (max(flattened)-min(flattened))/min(flattened)
    assert spread <= .05 and min(flattened) >= 9500 and max(flattened) <= 10500
    lines += [f"The conservative ledger spans **{min(flattened):,}–{max(flattened):,} "
              f"MACs/tick**, a **{spread:.2%}** spread relative to the minimum. The original "
              "gate used 4.40%. The conservative audit also counts scalar reliability, "
              "plasticity and attention-logit affine terms. The shared feedback learner "
              "adds 462 MACs for eligibility, normalization and the readout "
              "update. Other scalar and structural work is included in runtime timing. The "
              "Transformer uses a fixed 32-position causal window with startup padding. "
              "DeltaCols use fixed-size 16×16 matrices.", "",
              "Parity compares every output element, routing mask and final adaptive weight "
              "against an FP32 reference on 1,650 sequential OOD ticks per model and API. "
              "The untrained gate uses native PyTorch FP32 kernels as the reference for all seven. "
              "Trained Mamba uses an independent ordered scalar FP32 reference. Its direct "
              "comparison against default PyTorch vector math exceeded 1e-5 and is retained separately. "
              "C4 parity uses the native edge install times and weights as the reference graph. "
              "The two forced recruitment events have bitwise-identical predictions against "
              "their controls on the event tick.", ""]
    table(lines, ["Architecture", "Active MACs", "Gate step", "Gate learn", "Trained step",
                  "Trained learn", "Trained online weights"], [
        [row["name"], "/".join(map(str, ledger[i])),
         *(f"{gate['parity'][row['name']][m]['output']:.2e}" for m in ("step", "forced")),
         *(f"{max(p[row['name']][m]['output'] for p in parity):.2e}" for m in ("step", "forced")),
         f"{max(p[row['name']]['forced']['head'] for p in parity):.2e}"]
        for i, row in enumerate(rows)])
    table(lines, ["Architecture", "Method", "p50 µs", "p95 µs", "p99 µs", "Max µs mean ± SD",
                  "Highest observed µs"], [
        [row["name"], mode, *(stat(row["timing"][:, m, i]) for i in range(4)),
         f"{row['timing'][:, m, 3].max():.2f}"] for row in rows
        for m, mode in enumerate(("step", "step_and_learn"))])
    lines += ["GCC 15.2.0 with C++20, -O3, -march=native and -ffp-contract=off. Timing "
              "used one pinned WSL2 aarch64 CPU on the RTX Spark N1X host. Each API ran "
              "131,072 timed ticks per seed after warming a separate runner. Each call was "
              "wrapped by CLOCK_MONOTONIC_RAW samples. Raw timings, process CPU time, "
              "cumulative child RSS high-water marks and available thermal/frequency data "
              "are retained. The observed maximum includes host scheduling and measurement overhead.", "",
              "## Reproducibility and AGTC scope", "",
              "Stage-0 uses 1,440 optimizer updates of 48 × 64 ticks and 2,688 unique nominal "
              "sequences per seed. Candidates phase in four reserve columns starting at 25% "
              "and four more starting at 62.5%, reaching full eligibility by the last update. "
              "Frozen C1–C4 evaluation uses 24 columns. Live C1–C4 start at 16. Both births "
              "exclude the new columns on their event tick, then ramp them over 192 ticks. "
              "Reserve weights were learned during development. Parent tags record salience. "
              "C4 installs up to two signed links per new column using actual older-column "
              "pre- and newborn post-activation statistics.", "",
              "The 480-update screening iteration exposed weak fast-weight signal. The final "
              "protocol bounded and normalized delta keys and moved Hebbian wiring to actual "
              "newborn activation. The seven-architecture gate ran again before all 21 final "
              "fits. The screening checkpoints are archived separately.", "",
              "This offline research benchmark uses abstract synthetic sensors and a standalone "
              "C++20 runner. RK3588 real-board validation, target control periods and deadlines, "
              "sustained power and thermal budgets, and worst-case response remain pending.", "",
              chr(96)*3+"sh",
              "python -B arch_select_v1_tests.py",
              "python -B arch_select_v1_train.py",
              "python -B arch_select_v1_eval.py --screen --capability --parity --timing",
              "python -B arch_select_v1_followup.py",
              "python -B arch_select_v1_tracking_check.py",
              "python -B arch_select_v1_report.py",
              chr(96)*3, "",
              "Use /opt/agtc-brain-cuda/bin/python for the offline stages. See [gate evidence](gate.json), "
              "[paired differences](paired_differences.json), [growth null](growth_holm.json), "
              "[verification summary](arch_select_v1_verification.json), and "
              "[native environment](environment.json). Per-seed folders hold the .ftbin, "
              "live predictions and timing samples.", ""]
    (RUN/"README.md").write_text("\n".join(lines), encoding="utf-8")


def figure(rows):
    fig, ax = plt.subplots(figsize=(17, 8.2), dpi=160)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 9.9)
    ax.axis("off")
    xs = (0.36, 3.95, 6.60, 9.25, 12.55, 15.35)
    labels = ("ARCHITECTURE", "1   NOMINAL", "2   OOD", "3   LIVE RULE LEARNING", "4   SELF-GENERATION",
              "5   NATIVE C++20")
    foot = ("Seeds 0, 1, 2", "Memory % · RMSE", "Memory % · RMSE", "Rule 1 / 2 Δ memory pp",
            "Recruitments · lesion passes", "p99 µs · step / learn")
    ax.text(.36, 9.38, "AGTC abstract architecture selection", color="#142639", weight="bold", fontsize=23)
    ax.text(.36, 8.94, "Three-seed mean ± sample SD   •   ARM64 Cortex-X925 / RTX Spark N1X   •   Offline research",
            color="#465b71", fontsize=11)
    for x, name, note in zip(xs, labels, foot):
        ax.text(x, 8.3, name, color="#194d62", weight="bold", fontsize=10)
        ax.text(x, 8.02, note, color="#546a7b", fontsize=9)
    for i, row in enumerate(rows):
        y = 7.5-i*.99
        ax.add_patch(Rectangle((.22, y-.67), 17.55, .91, color="#e8f0f3" if i%2==0 else "white", lw=0))
        ax.text(xs[0], y-.03, row["name"].replace("_", " "), color="#142639", weight="bold", fontsize=10.5)
        ax.text(xs[0], y-.34, "Developmental" if i<4 else "Baseline", color="#546a7b", fontsize=9)
        for k, c in enumerate(("nominal", "ood"), 1):
            ax.text(xs[k], y-.03, stat(row[c]["memory"], 1, 100)+"%", color="#142639", weight="bold", fontsize=11)
            ax.text(xs[k], y-.34, "RMSE "+stat(row[c]["rmse"], 3), color="#546a7b", fontsize=9)
        deltas = [stat(row["acquisition"][key]["memory"], 1, 100, True) for key in RULES]
        ax.text(xs[3], y-.03, " / ".join(deltas), color="#142639", weight="bold", fontsize=10)
        ax.text(xs[3], y-.34, f"Joint retention {row['strict']}/3", color="#546a7b", fontsize=9)
        if i<4:
            ax.text(xs[4], y-.03, " / ".join(map(str, row["growth"])), color="#142639", weight="bold", fontsize=11)
            ax.text(xs[4], y-.34, f"Lesion passes {row['dissociation']}/3", color="#546a7b", fontsize=9)
        else:
            ax.text(xs[4], y-.19, "—", color="#546a7b", fontsize=10)
        ax.text(xs[5], y-.03, stat(row["timing"][:, 0, 2]), color="#142639", weight="bold", fontsize=11)
        ax.text(xs[5], y-.34, stat(row["timing"][:, 1, 2]), color="#546a7b", fontsize=9)
    ax.text(.36, .32, "Exact-age accuracy, statistical tests, FP32 parity and full latency distributions are in README.md.",
            color="#465b71", fontsize=9)
    fig.savefig(RUN/"arch_select_v1_bakeoff.png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


if __name__ == "__main__":
    data = collect()
    report(data)
    figure(data)

