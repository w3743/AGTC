"""Four-panel scorecard generated from paired trials and replay data."""
import matplotlib.pyplot as plt
import numpy as np

from omni_run import HERE, OMNI, read_json
from omni_scores import FAMILIES, SCALED, SHORT, tour_values, values


COLORS = dict(zip(FAMILIES, ("#087d72", "#426ab7", "#d4832f", "#b55478", "#646aa8", "#66798d")))
A_METRICS = (
    ("cards", "nominal", "Concentration", 3),
    ("repeat", "nominal", "RepeatPrevious", 3),
    ("cart", "nominal", "CartPole clean", 3),
    ("cart", "fault", "CartPole faults · raw", 3),
    ("cart", "guard_fault", "CartPole faults · guard", 3),
    ("lunar", "nominal", "Lunar clean", 1),
    ("lunar", "fault", "Lunar faults · raw", 1),
    ("lunar", "guard_fault", "Lunar faults · guard", 1),
    ("tour", "raw", "Tour macro · raw", 1),
    ("tour", "guarded", "Tour macro · guard", 1),
)
C_METRICS = (A_METRICS[0], *A_METRICS[5:])


def axis_title(ax, text):
    ax.set_title(text, loc="left", fontsize=13, weight="bold", pad=14)


def group_mean(vals):
    return float(np.mean(vals)) if len(vals) == 3 else np.nan


def heatmap(ax, rows, labels, names, formats):
    values = np.asarray(rows)
    shade = np.full_like(values, np.nan, dtype=float)
    for i, row in enumerate(values):
        finite = np.isfinite(row)
        if finite.any():
            lo, hi = row[finite].min(), row[finite].max()
            shade[i, finite] = (row[finite] - lo) / max(hi-lo, 1e-12)
    ax.imshow(shade, cmap="YlGnBu", vmin=-.15, vmax=1.26, aspect="auto")
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0)
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.{formats[i]}f}" if np.isfinite(v) else "—",
                    ha="center", va="center", fontsize=9,
                    color="white" if shade[i,j] > .73 else "#182936")
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_a(ax, data):
    rows = [[group_mean(values(data, 1, t, f, k)) for f in FAMILIES] for t, k, _, _ in A_METRICS]
    heatmap(ax, rows, [r[2] for r in A_METRICS], [SHORT[f] for f in FAMILIES],
            [r[3] for r in A_METRICS])
    axis_title(ax, "A  |  1× paired public benchmarks")


def draw_b(upper, lower, data):
    axis_title(upper, "B  |  Frozen policies on gravity + crosswind")
    labels = ["OmniTopo\nNNLS", "OmniTopo\nargmax", *[SHORT[f] for f in SCALED[1:]]]
    groups = [tour_values(data, 1, OMNI, mode, 3, composition=True) for mode in ("raw", "argmax")]
    groups += [tour_values(data, 1, f, "raw", 3, composition=True) for f in SCALED[1:]]
    color = [COLORS[OMNI], "#76a99b", *[COLORS[f] for f in SCALED[1:]]]
    for i, row in enumerate(groups):
        if len(row) != 3:
            upper.text(i, 0, "—", ha="center", va="center")
            continue
        upper.bar(i, np.mean(row), color=color[i], alpha=.76)
        upper.scatter(i + np.array([-.13,0,.13]), row, color="#192e43", s=12, zorder=3)
    upper.set_xticks(range(len(labels)), labels, fontsize=8)
    upper.set_ylabel("Episodic return")
    upper.axhline(0, linewidth=.7, color="#53677a")
    manifest_path = HERE / "replay_manifest.json"
    frames = read_json(manifest_path)["composite_trace"] if manifest_path.exists() else []
    if frames and len(frames[0]) > 11 and frames[0][11]:
        weights = np.asarray([r[11] for r in frames])
        for i in range(weights.shape[1]):
            if weights[:,i].max() > 0:
                lower.plot(np.arange(len(weights))*3, weights[:,i], label=f"Bank {i+1}", lw=1.2)
        lower.legend(frameon=False, ncol=3, fontsize=8)
    else:
        lower.text(.5,.5,"Composite flight trace pending",ha="center",transform=lower.transAxes)
    lower.set_xlabel("Flight step · seed 0")
    lower.set_ylabel("NNLS α")
    lower.set_ylim(-.03, 1.3)


def draw_c(parent, subset, data):
    axis_title(parent, "C  |  1× → 10× paired scaling")
    parent.set_axis_off()
    for ax, (task, field, label, _) in zip(subset, C_METRICS):
        for family in SCALED:
            pair = [group_mean(values(data, s, task, family, field)) for s in (1,10)]
            if np.isfinite(pair).any():
                ax.plot([1,10], pair, "o-", lw=1.5, ms=3.5,
                        color=COLORS[family], label=SHORT[family])
        ax.set_xscale("log")
        ax.set_xlim(.83,12)
        ax.set_xticks([1,10], ["1×","10×"], fontsize=8)
        ax.minorticks_off()
        ax.set_title(label, fontsize=9)
        ax.grid(axis="y", color="#e4eaf1", linewidth=.55)
        ax.tick_params(axis="y", labelsize=7)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", ms=3, color=COLORS[f], lw=1.5, label=SHORT[f])
               for f in SCALED]
    parent.legend(handles=handles, loc="lower right", bbox_to_anchor=(1., .05),
                  ncol=2, fontsize=8, frameon=False)


def draw_d(ax, engineering, data):
    axis_title(ax, "D  |  Parameter growth and host cost")
    for s, color in ((1, "#087d72"), (10, "#426ab7")):
        rows = data["standard"][str(s)].get(OMNI, ())
        for row in rows:
            grow = row["growth"]
            ax.step([r["update"] for r in grow],
                    [r["policy_parameters"] + r["forward_parameters"] for r in grow],
                    where="post", color=color, alpha=.95 if row["seed"] == 0 else .38,
                    label=f"{s}×" if row is rows[0] else None)
    if ax.lines:
        ax.legend(frameon=False)
    for i in (128,256,384):
        ax.axvline(i, color="#b5c0cc", ls=":", lw=.8)
    ax.set_xlim(1,512)
    ax.set_yscale("log")
    ax.set_xlabel("Tour PPO update")
    ax.set_ylabel("Resident learned parameters")
    ax.grid(axis="y", alpha=.25)
    if engineering:
        lines = [["Scale","Base MACs","Base p50","Expanded p50"]]
        for s in ("1","10"):
            row = engineering.get(s, {})
            raw = row.get("raw",{}).get("us",{})
            expanded = row.get("expanded_raw",{}).get("us",{})
            lines.append([s+"×",f"{row['base']['macs']:,}",f"{raw['p50']:.0f} µs",
                          f"{expanded['p50']:.0f} µs" if expanded else "—"])
        info = ax.table(cellText=lines[1:], colLabels=lines[0], loc="lower right",
                        bbox=(.2,.12,.77,.25), cellLoc="center")
        info.auto_set_font_size(False)
        info.set_fontsize(8)


def chart(data):
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":"#223549",
                         "axes.labelcolor":"#2c4058","axes.edgecolor":"#b4c2ce"})
    figure = plt.figure(figsize=(15.5, 11.), facecolor="white")
    layout = figure.add_gridspec(2, 2, left=.11, right=.97, top=.91, bottom=.084,
                                wspace=.30, hspace=.40, height_ratios=(1.,1.1))
    draw_a(figure.add_subplot(layout[0,0]), data)
    b = layout[0,1].subgridspec(2,1,height_ratios=(1.3,1.),hspace=.65)
    draw_b(figure.add_subplot(b[0]), figure.add_subplot(b[1]), data)
    c = layout[1,0].subgridspec(3,3,hspace=.85,wspace=.42)
    draw_c(figure.add_subplot(layout[1,0]), [figure.add_subplot(c[i,j])
            for i in range(3) for j in range(3)][:len(C_METRICS)], data)
    verify_path = HERE / "verification.json"
    engineering = read_json(verify_path)["engineering"] if verify_path.exists() else None
    draw_d(figure.add_subplot(layout[1,1]), engineering, data)
    figure.text(.11,.965,"OmniTopo · sequence control and parameter scaling",
                fontsize=19, fontweight="bold")
    figure.text(.11,.937,"Offline N1X · 32 paired held-out episodes × 3 training seeds · "
                "row-relative shading in A · points in B show seed means",fontsize=10)
    figure.savefig(HERE / "omnitopo_v1_results.png", dpi=150, facecolor="white")
    plt.close(figure)
