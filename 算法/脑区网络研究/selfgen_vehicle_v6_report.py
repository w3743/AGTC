"""Render the v6 report and figure from the measured per-seed JSON records."""
import json
import os
import statistics as st

from selfgen_vehicle_v6_models import MODELS
from selfgen_vehicle_v6_study import A_CASES, B_CASES, RUN, SEEDS

os.environ.setdefault("MPLCONFIGDIR", str(RUN / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OLD = RUN.parent / "selfgen_vehicle_v5"
DISPLAY = dict(zip(MODELS, ("DevGrow-Reflex", "Static-Reflex", "Mamba-Stable", "CausalTransformer")))
V5 = dict(zip(MODELS, ("devgrow_mi_freetopo", "static_freetopo", "mamba_stable", "causal_transformer")))
COLORS = ("#187A66", "#72AA9E", "#D89138", "#806FB4")
REGIMES = ("nominal", "rule", "fault")
STAGES = ("phase1", "rule", "fault", "sequential_rule_then_fault")
FINAL = STAGES[-1]


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def fmt(x, pct=False, decimals=2):
    if not x:
        return "Pending"
    factor, unit = (100, "%") if pct else (1, "")
    mean = f"{st.mean(x)*factor:.{decimals}f}"
    if len(x) == 1:
        return f"{mean}{unit} (n=1)"
    suffix = f" (n={len(x)})" if len(x) != 3 else ""
    return f"{mean} ± {st.stdev(x)*factor:.{decimals}f}{unit}{suffix}"


def table(out, headers, rows):
    out.extend(("", "| " + " | ".join(headers) + " |",
                "| " + " | ".join("---" for _ in headers) + " |"))
    out.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    out.append("")


class Results:
    def __init__(self):
        self.nominal, self.adapt = {}, {}
        for suite in ("a", "b"):
            for model in MODELS:
                for seed in SEEDS:
                    stem=RUN/f"{suite}_{model}_s{seed}"
                    for collection, suffix in ((self.nominal, "_phase1.json"), (self.adapt, "_adaptation.json")):
                        item=read(stem.with_name(stem.name+suffix))
                        if item:
                            collection[suite,model,seed]=item
        self.native=read(RUN/"native_sequential_rule_then_fault.json",{}) or read(
            RUN/"native_sequential_rule_then_fault_a.json",{})
        self.audits=read(RUN/"topology_audit.json",[])

    def values(self,suite,model,case,metric="safe_arrival",stage=None):
        result=[]
        for seed in SEEDS:
            key=suite,model,seed
            if stage is None:
                record=self.nominal.get(key,{}).get("cases",{}).get(case,{})
            else:
                record=self.adapt.get(key,{}).get(stage,{}).get(case,{})
            value=record.get("metrics",{}).get(metric)
            if value is not None:
                result.append(value)
        return result

    def native_rows(self,suite,model,regime):
        rows=[]
        for seed in SEEDS:
            item=self.native.get("models",{}).get(f"{suite}_{model}_s{seed}")
            if item and regime in item["rows"]:
                rows.append((item,item["rows"][regime]))
        return rows


def generate(r):
    geom=read(RUN/"geometry_gate.json",{})
    smoke=read(RUN/"smoke_gate.json",{})
    units=read(RUN/"unit_gate.json",{})
    diag=read(RUN/"diagnosis_v5_fault.json",{}).get("rows",[])
    out=["# DevGrow-Reflex vehicle study","",
         f"Nominal evaluations {len(r.nominal)}/24. Replay-free adaptation groups {len(r.adapt)}/24. "
         f"Topology audits {len(r.audits)}/6. Native checkpoint groups {len(r.native.get('models',{}))}/24.",
         "",
         "**Offline research benchmarks.** Training and closed-loop simulation use WSL2 and the RTX Spark N1X GPU. "
         "The C++20 model step runs on the N1X desktop ARM64 CPU in WSL2. "
         "RK3588 board performance, vehicle control, fault response, power and thermal acceptance remain pending. "
         "The simulator runs at 5 Hz. The native model-step p50 target is 10.5 µs.",
         "", "## v5 severe-fault diagnosis", ""]
    for name,label in zip((V5[MODELS[0]],*MODELS[2:]),("DevGrow","Mamba-Stable","CausalTransformer")):
        d=[v for v in diag if v["model"]==name]
        if not d:
            continue
        main=[x["original"]["safe"]/x["original"]["n"] for x in d]
        zero=[x["zero_motor_residual"]["safe"]/x["original"]["n"] for x in d]
        hold=[x["hold_prefault_route_through_tick_four"]["safe"]/x["original"]["n"]
              for x in d if "hold_prefault_route_through_tick_four" in x]
        timing=[sum(x["original"]["crash_age_0_to_4"][i] for x in d) for i in range(5)]
        out.append(f"- {label} reproduced {fmt(main,True)} fault safe arrival. "
                   f"Zero learned motor residual yielded {fmt(zero,True)}. "
                   f"Counts at fault ages 0–4 were {timing}."
                   + (f" Holding pre-fault routes through age 4 yielded {fmt(hold,True)}." if hold else ""))
    out+=["","The first measurement affected by the drag arrives at age 1. "
          "Holding the routes helped on average and hurt in one seed. "
          "Removing the residual reduced safety for every backbone. "
          "The v5 adaptation freezes the active policy and trains four reserve columns. "
          "The diagnostic JSON records track-command error and route overlap at each onset tick.",
          "", "## Architecture and gates","",
          "The cortical path has 16 columns at width 80 with three active receivers. "
          "Dormant-edge gradient energy selects added edges and their weights start at zero. "
          "Growth reaches its full connection budget at the midpoint and then freezes. "
          "The router uses an EMA homeostatic threshold and minimizes conditional entropy minus marginal entropy. "
                    "A separate 32-unit GRU processes raw LiDAR and proprioception every tick. "
          "PyTorch training evaluates masked dense matrices for gradient collection. "
          "The native kernel traverses only active receivers and their stored edges.",
          "",
          "A kinematic head fits healthy encoder and yaw transitions using the current input and executed action. "
          "Its nominal error distribution sets the standardized surprise scale. "
                    "During adaptation a squared clipped gate enables a zero-initialized motor head. "
          "It squares clip((z − z_floor)/3, 0, 1). The threshold uses the healthy calibration error's "
          "99th percentile and a fixed error floor. "
          "Competing learned patch prototypes latch novel contexts, recruit one reserve receiver on visual ticks, "
          "and enable an order classifier. Rule adaptation updates that classifier. Fault adaptation updates the motor head. "
          "The same model checkpoint takes observations and actual action feedback in all three regimes.",
          "",
          "At a fixed state the adapter contribution is bounded by 7.5 times the surprise gate per output. "
          "Gate zero gives an exact zero motor correction. Episode safety also depends on nonlinear contact and clearance. "
          "The geometric servo is common to all policies and retains v5's kinematic track estimate. "
          "The learned path receives raw measurements and action feedback.",
          "",
          f"Structural checks {units.get('count','pending')}, pass {units.get('passed','pending')}. "
          f"Geometry pass {geom.get('passed','pending')}. Smoke pass {smoke.get('passed','pending')}."]
    table(out,("Geometry case","Safe arrival","Row clear","Episodes","Decisions before cue C ended"),[
        (key,f"{v['counts']['safe_arrival']/v['n']:.2%}",f"{v['counts']['row_clear']/v['n']:.2%}",v["n"],v.get("decision_before_cue_c_end","Pending"))
        for key,v in geom.get("cases",{}).items()])
    table(out,("Smoke case","Safe arrival","Full order","Pass"),[
        (key,f"{v['metrics']['safe_arrival']:.2%}",f"{v['metrics']['decoded_order']:.2%}",v["passed"])
        for key,v in smoke.get("cases",{}).items()])
    growth=[v["training"]["growth"] for (_,m,_),v in r.nominal.items()
            if m==MODELS[0] and v["training"].get("growth")]
    if growth:
        jumps=[step["forward_jump"] for steps in growth for step in steps]
        macs=[v["training"]["macs"] for (_,m,_),v in r.nominal.items() if m==MODELS[0]]
        out+=["",f"The {len(jumps)} recorded developmental growth steps had a maximum forward jump of "
              f"{max(jumps):.1f}. DevGrow-Reflex native MAC bounds span {min(macs):,} to {max(macs):,} per step "
              f"across the checkpoints measured so far."]
    out+=["The early Suite B pilot exposed a gradient-rebinding error when switching CUDA graph shapes. "
          "Instrumented episodes also located most raw-servo collisions at the row entrance. "
          "The revised shared servo uses a slower approach and cross-checks opposite-wall returns. "
          "An additional fixed-track-gain pilot crashed in about 71% of geometry episodes, so the common kinematic "
          "estimate was restored. The final long-horizon smoke requires 80% order decoding for both tested models. "
          "Eight-way chance is 12.5%.",
          "", "## Nominal closed-loop results","",
          "Tables use the mean and sample standard deviation across seeds 0, 1 and 2. Nominal holdouts "
          "use 512 episodes each. Adaptation holdouts use 256. Suite A keeps v5 scenes, test seeds, servo and "
          "episode timing. Mamba and Transformer phase-one checkpoints are reused from v5. The two new reflex models "
                    "use the same nominal scenario stream, objective and 144-update schedule. "
          "The v5 nominal policy stream includes occasional moderate 0.67 drag. "
          "Predictor calibration uses newly generated healthy transitions. Severe 0.45 drag enters only during adaptation "
                    "and fault evaluation. Suite A Mamba and Transformer use the original v5 closed-loop adaptation objective. "
          "The reflex architectures train newly enabled heads with frozen base weights.",
          "",
          "Suite B models a 30 kg tracked chassis with a 0.47 m wide footprint in 0.80 m crop rows. "
          "Its 512 steps span 102.4 s. Independent camera cues select one of eight bays. The middle cue lasts four ticks "
          "and starts at a random tick from 140 to 260. LiDAR dropout is 15% with impulse outliers, or 34% on the severe split. "
                    "Mud patches vary each track rate by up to ±15%. The beacons are scheduled simulated camera events. "
                    "All four models share 704 teacher trajectories per training horizon, 192 updates and a 23% sensor-servo "
          "mixture for exploration. Suite B order supervision is censored before the teacher's destination-specific steering. "
          "The 384-step route and cue-C timing were revised after an initial timing audit, and the earlier pilot is excluded."]
    for suite,cases in (("a",A_CASES),("b",B_CASES)):
        for metric,label in (("safe_arrival","safe arrival"),("decoded_order","order decoding")):
            out+=["",f"### Suite {suite.upper()} {label}"]
            table(out,("Case",*(DISPLAY[m] for m in MODELS)),
                  [(case,*(fmt(r.values(suite,m,case,metric),True) for m in MODELS)) for case in cases])
    out+=["","## Counterfactual order audit","",
          "Each row compares model choices on paired scenes. A cue swap should flip only the specified mission bit. "
          "A decoy edit should preserve the encoded order. This measure includes all episodes and is paired by scene seed."]
    counter=[]
    for suite,baseline,cases in (
        ("a","unseen_256",dict(swap_cues_only=3,swap_decoy_charger=0,relocate_decoy_charger=0)),
        ("b","unseen_512",dict(swap_cue_a=4,swap_cue_b=2,swap_cue_c=1)),
    ):
        for key,mask in cases.items():
            row=[suite.upper(),key]
            for model in MODELS:
                values=[]
                for seed in SEEDS:
                    info=r.nominal.get((suite,model,seed))
                    if info:
                        base=info["cases"][baseline]["choices"]
                        changed=info["cases"][key]["choices"]
                        values.append(float((np.asarray(base)^mask == np.asarray(changed)).mean()))
                row.append(fmt(values,True))
            counter.append(row)
    table(out,("Suite","Counterfactual",*(DISPLAY[m] for m in MODELS)),counter)
    out+=["","## Paired v5 to v6 safe-arrival deltas"]
    paired=[]
    for model in MODELS:
        for case in A_CASES:
            pairs=[]
            for seed in SEEDS:
                old=read(OLD/f"selfgen_vehicle_v5_final_{V5[model]}_s{seed}_evaluation.json")
                new=r.nominal.get(("a",model,seed))
                if old and new:
                    pairs.append((old["cases"][case]["metrics"]["safe_arrival"],
                                  new["cases"][case]["metrics"]["safe_arrival"]))
            if pairs:
                x,y=zip(*pairs)
                paired.append((DISPLAY[model],case,fmt(x,True),fmt(y,True),fmt([100*(j-i) for i,j in pairs])))
    prior=read(OLD/"selfgen_vehicle_v5_final_adapt.json",[])
    for model in MODELS:
        for regime in ("rule","fault"):
            for stage,index in (("phase1",0),(regime,-1)):
                pairs=[]
                for seed in SEEDS:
                    old=next((item for item in prior if (item["model"],item["seed"],item["shift"])==
                              (V5[model],seed,regime)),None)
                    new=r.adapt.get(("a",model,seed))
                    if old and new:
                        pairs.append((old["points"][index]["new"]["metrics"]["safe_arrival"],
                                      new[stage][regime]["metrics"]["safe_arrival"]))
                if pairs:
                    x,y=zip(*pairs)
                    paired.append((DISPLAY[model],f"{regime} {stage}",fmt(x,True),fmt(y,True),
                                   fmt([100*(j-i) for i,j in pairs])))
    table(out,("Model","Case","v5","v6","Paired Δ pp"),paired)
    for suite in ("a","b"):
        out+=["",f"## Suite {suite.upper()} replay-free adaptation","",
              "Each phase uses 24 updates and zero old replay. The final sequential row evaluates one checkpoint. "
              "The reflex adapter contributes up to 7.5 times the gate in residual units. "
              "The original dense policy residual remains bounded by its unit tanh output. "
              "Static-Reflex matches DevGrow-Reflex's correction range and isolates the developmental topology."]
        table(out,("Model","Stage",*(regime.title() for regime in REGIMES)),[
            (DISPLAY[m],stage,*(fmt(r.values(suite,m,g,stage=stage),True) for g in REGIMES))
            for m in MODELS for stage in STAGES])
        table(out,("Model","Regime","Novel episode","Mean gate","Gate > 0.1 ticks","Mean gate in fault"),[
            (DISPLAY[m],g,*(fmt(r.values(suite,m,g,q,FINAL),True) for q in
              ("novel_context_rate","gate_mean","gate_active_tick_fraction","fault_gate_average")))
            for m in MODELS[:2] for g in REGIMES])
    closed_probe=read(RUN/"b_closed_fault_development_probe.json",{})
    one_step_probe=read(RUN/"b_imitation_development_probe.json",{})
    if closed_probe and one_step_probe:
        previous=one_step_probe["fault"]["metrics"]["safe_arrival"]
        new=closed_probe["fault"]["metrics"]["safe_arrival"]
        out+=["",f"On the separate Suite B development scenarios, sequential fault safe arrival rose from {previous:.2%} "
              f"with one-step imitation to {new:.2%} with closed-loop fault adaptation. "
              "The formal reflex schedules use the closed-loop adapter objective."]
    out+=["","## Causal topology audit","",
          "The random-growth null matches the initial degrees and final edge count, with 4,096 draws and Holm "
          "correction across suite, seed and statistic. A separate intervention rewires connections while preserving "
          "both endpoint degrees. Calibration selects a memory candidate from the four highest in-degree receivers. "
                    "Held-out selectivity requires positive paired-bootstrap evidence for both intended impairments and their contrasts. "
          "Suite A probes the phase-one policy. Suite B probes the sequential checkpoint, where the fault adapter "
          "creates a measurable fault-clearance endpoint above the zero-shot floor."]
    table(out,("Suite","Seed","Intra Gini / p","In-degree / p","Out-degree / p","Phase MI bits",
               "Cue MI bits","Double dissociation"),[
        (x["suite"].upper(),x["seed"],*(f"{v['observed']:.3f} / {v['p_holm']:.4f}" for v in x["growth_null"].values()),
         f"{x['specialization']['phase_mi_bits']:.4f}",
         " / ".join(f"{v['mi_bits']:.4f}" for v in x["specialization"]["cue_mi"]),
         x["strict_double_dissociation"]) for x in r.audits])
    table(out,("Suite","Seed","Intervention","Order drop pp [95% CI]","Fault clearance drop pp [95% CI]"),[
        (x["suite"].upper(),x["seed"],key,*(f"{100*v[q]['diff']:.2f} [{100*v[q]['ci95'][0]:.2f}, "
          f"{100*v[q]['ci95'][1]:.2f}]" for q in ("memory","fault_navigation")))
        for x in r.audits for key,v in x["effects"].items()])
    out+=["","## ARM64 C++20 latency and FP32 parity","",
          "The model-only benchmark uses batch one, recorded sensor traces and measured action feedback. "
          "It excludes the shared servo and simulator. FP32 parity uses maximum absolute error below 1e-5 "
          "against the Torch CPU recurrence, including recorded internal states. Timing maxima describe measured samples.",
          "",
          f"Compiler {r.native.get('compiler','pending')}. CPU affinity {r.native.get('cpu','pending')}. "
          "Per-run CPU frequency visibility, Linux load and available thermal probes are recorded in the native JSON."]
    timing=[]
    failures=0
    for suite in ("a","b"):
        for model in MODELS:
            for regime in REGIMES:
                matches=r.native_rows(suite,model,regime)
                if not matches:
                    continue
                models,rows=zip(*matches)
                passed=sum(x["parity_pass"] for x in rows)
                failures+=len(rows)-passed
                timing.append((suite.upper(),DISPLAY[model],regime,fmt([x["macs"] for x in models],decimals=0),
                    *(fmt([x[k] for x in rows]) for k in ("p50_step_us","p95_step_us","p99_step_us")),
                    f"{max(x['max_step_us'] for x in rows):.2f}",sum(x["samples"] for x in rows),
                    f"{max(x['max_abs_error'] for x in rows):.3g}",f"{passed}/{len(rows)}"))
    table(out,("Suite","Model","Trace","MAC upper bound","p50 µs","p95 µs","p99 µs","Max µs","Samples",
               "Max FP32 error","Parity pass"),timing)
    out+=["The v5 desktop p50 references were 8.00 µs for DevGrow, 14.00 µs for Mamba and 30.20 µs "
          "for Transformer. The original Suite A Mamba MAC reference is 117,504.","","## Conclusions and remaining weaknesses",""]
    for suite,key in (("a","unseen_384"),("b","unseen_512")):
        row=[(DISPLAY[m],r.values(suite,m,key)) for m in MODELS]
        if row[0][1]:
            out.append(f"- Suite {suite.upper()} {key} safe arrival was "+
                       ", ".join(f"{fmt(x,True)} for {label}" for label,x in row if x)+".")
    for key in ("unseen_512","unseen_512_severe_sensor_drop"):
        values={m:r.values("b",m,key) for m in MODELS}
        if all(len(v)==3 for v in values.values()):
            comparator=max(MODELS[1:],key=lambda model:st.mean(values[model]))
            deltas=[100*(x-y) for x,y in zip(values[MODELS[0]],values[comparator],strict=True)]
            wins=sum(d>0 for d in deltas)
            out.append(f"- Suite B {key} paired DevGrow-Reflex margin was {fmt(deltas)} percentage points "
                       f"against {DISPLAY[comparator]}, with wins in {wins}/3 seeds.")
    for suite in ("a","b"):
        v=[r.values(suite,MODELS[0],regime,stage=FINAL) for regime in REGIMES]
        if all(v):
            status=f" The nominal mean {'met' if st.mean(v[0])>=.98 else 'missed'} 98%." if suite=="a" else ""
            out.append(f"- Suite {suite.upper()} DevGrow-Reflex final sequential safe arrival was "
                       +", ".join(f"{fmt(x,True)} on {g}" for x,g in zip(v,REGIMES))+f".{status}")
    if r.audits:
        out.append(f"- Strict double dissociation passed {sum(v['strict_double_dissociation'] for v in r.audits)}"
                   f"/{len(r.audits)} audited seeds.")
    if timing:
        agreement=[trace["goal_argmax_agreement"] for model in r.native["models"].values()
                   for trace in model["rows"].values() if "goal_argmax_agreement" in trace]
        out.append(f"- Strict native FP32 parity had {failures} failing traces. Per-field maxima are in the native JSON."
                   +(f" Minimum trace-level goal argmax agreement was {min(agreement):.2%}." if agreement else ""))
    out+=["- The first severe-drag transition precedes the first affected observation. The simulator samples chassis "
          "clearance at the midpoint and endpoint and omits continuum track–soil dynamics, electrical transients and "
          "camera detection uncertainty.","","## Reproduction","",
          "Run from the research directory in WSL2 with /opt/agtc-brain-cuda/bin/python -B.",""]
    for entry in ("diagnosis.py","tests.py","study.py smoke","study.py formal","adapt.py","audit.py","native.py","report.py","verify.py"):
        out.append(f"    /opt/agtc-brain-cuda/bin/python -B selfgen_vehicle_v6_{entry}")
    out+=["","Per-seed JSON includes training traces, paired episode outcomes, checkpoint hashes, collision onset "
          "and gate evidence. [Diagnosis](diagnosis_v5_fault.json), [geometry](geometry_gate.json), "
          "[smoke](smoke_gate.json), [topology](topology_audit.json), "
          "[native](native_sequential_rule_then_fault.json).",""]
    (RUN/"README.md").write_text("\n".join(out),encoding="utf-8")


def bars(ax,r,suite,keys,labels,title,stages=None):
    xi=np.arange(len(keys))
    for i,model in enumerate(MODELS):
        for j,key in enumerate(keys):
            values=r.values(suite,model,key,stage=stages[j] if stages else None)
            if values:
                ax.bar(xi[j]+(i-1.5)*.18,100*st.mean(values),.16,
                       yerr=100*st.stdev(values) if len(values)>1 else None,
                       color=COLORS[i],error_kw={"capsize":3,"lw":1})
    if not ax.patches:
        ax.text(.5,.5,"Pending measurements",ha="center",transform=ax.transAxes,color="#64726A")
    ax.set_xticks(xi,labels)
    ax.set_ylim(0,105)
    ax.set_title(title,loc="left",fontweight="bold")
    ax.set_ylabel("Safe arrival (%)")
    ax.grid(axis="y",alpha=.18)


def figure(r):
    fig,axs=plt.subplots(2,3,figsize=(17,9),layout="constrained")
    fig.suptitle("DevGrow-Reflex vehicle study  |  Offline simulation and ARM64",fontsize=20,fontweight="bold")
    bars(axs[0,0],r,"a",A_CASES[:3],("Seen 256","Unseen 256","Unseen 384"),"Suite A nominal holdouts")
    bars(axs[0,1],r,"b",B_CASES[:3],("Seen 384","Unseen 512","Sensor dropout"),"Suite B harder holdouts")
    bars(axs[0,2],r,"a",("fault","fault"),("Zero-shot","After 24 updates"),"Suite A severe unilateral drag",("phase1","fault"))
    for ax,suite in zip(axs[1,:2],("a","b")):
        bars(ax,r,suite,REGIMES,("Nominal","Rule","Fault"),f"Suite {suite.upper()} after rule then fault",(FINAL,)*3)
    ax=axs[1,2]
    for i,m in enumerate(MODELS):
        rows=[row for _,row in r.native_rows("a",m,"fault")]
        if rows:
            ax.bar(i,st.mean(x["p50_step_us"] for x in rows),color=COLORS[i])
            ax.scatter(i,st.mean(x["p95_step_us"] for x in rows),marker="^",c="#263238",zorder=3)
            ax.scatter(i,st.mean(x["p99_step_us"] for x in rows),marker="x",c="#263238",zorder=3)
    if not ax.patches:
        ax.text(.5,.5,"Pending measurements",ha="center",transform=ax.transAxes,color="#64726A")
    ax.axhline(10.5,linestyle=":",color="#69716C")
    ax.set_xticks(range(4),("DevGrow","Static","Mamba","Transformer"))
    ax.set_ylabel("µs per model step")
    ax.set_title("ARM64 fault trace  |  p50, p95 ▲, p99 ×",loc="left",fontweight="bold")
    handles=[plt.Rectangle((0,0),1,1,color=c) for c in COLORS]
    axs[0,0].legend(handles,[DISPLAY[m] for m in MODELS],loc="lower left",frameon=False,fontsize=9)
    fig.savefig(RUN/"selfgen_vehicle_v6_final_results.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    results=Results()
    generate(results)
    figure(results)

