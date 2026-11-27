"""Render validation histories from the public sequence benchmarks."""
import base64
import html
import json
from pathlib import Path
from statistics import mean, pstdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


RUNS = Path(__file__).resolve().parent / "runs"
ORIGINAL = RUNS / "public_ucr_v1"
READOUT = RUNS / "public_readout_v1"
OUT = RUNS / "public_curves_v1"
MODELS = {"adaptive": "动态 FreeTopo", "fixed": "固定 K=4 FreeTopo",
          "mamba": "MambaSSM", "transformer": "Causal Transformer"}
DATA = {"ECG200": ("心电波形", "cuda", 20), "GunPoint": ("手臂动作", "cpu", 10),
        "SyntheticControl": ("控制图", "cuda", 60), "Optdigits": ("手写数字", "cpu", 763)}
COLORS = dict(zip(MODELS, ("#006D75", "#D47912", "#5046A2", "#BA405B")))
MARKERS = dict(zip(MODELS, ("o", "s", "^", "D")))
STYLES = dict(zip(MODELS, ("-", "--", "-.", ":")))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def acc(val):
    assert sum(sum(row) for row in val["confusion"]) == val["count"]
    assert sum(row[i] for i, row in enumerate(val["confusion"])) == val["correct"]
    return 100 * val["correct"] / val["count"]


def balanced(val):
    return 100 * mean(row[i] / sum(row) for i, row in enumerate(val["confusion"]))


def load_curves():
    curves = {name: {} for name in DATA}
    core_hashes = {}
    archive_hashes = {}
    for path in [*READOUT.glob("*.json"), *(OUT/"raw").glob("*_curve.json")]:
        r = read(path)
        if "mean" not in r["validation"]:
            continue
        name, arch = r["dataset"], r.get("model", "adaptive")
        assert arch not in curves[name] and r["device"] == DATA[name][1], path
        assert archive_hashes.setdefault(name, r["archive_sha256"]) == r["archive_sha256"]
        for source in ("baselines.py", "freetopo_can.py", "micro_agtc.py"):
            digest = r["source_sha256"][source]
            assert core_hashes.setdefault(source, digest) == digest
        hist = r["validation"]["mean"]
        assert set(hist) == {"0", "1", "2"}
        stride = 60 if name == "Optdigits" else 24
        steps = list(range(stride, stride * 8 + 1, stride))
        assert all(sorted(map(int, seed)) == steps for seed in hist.values())
        assert all(v["count"] == DATA[name][2] for seed in hist.values() for v in seed.values())
        curves[name][arch] = hist
    assert all(set(v) == set(MODELS) for v in curves.values())
    return curves


def samples(hist, step, metric=acc):
    return [metric(hist[str(seed)][str(step)]) for seed in range(3)]


def table(headers, rows, label="模型"):
    h = "".join(f"<th scope='col'>{html.escape(str(x))}</th>" for x in [label, *headers])
    body = []
    for name, values in rows:
        cells = "".join(f"<td>{html.escape(str(x))}</td>" for x in values)
        body.append(f"<tr><th scope='row'>{html.escape(name)}</th>{cells}</tr>")
    return "<div class='scroll'><table><thead><tr>"+h+"</tr></thead><tbody>"+"".join(body)+"</tbody></table></div>"


def curve_tables(histories, metric=acc):
    steps = sorted(map(int, next(iter(histories.values()))["0"]))
    summary, seeds = [], []
    for label, hist in histories.items():
        series = [samples(hist, t, metric) for t in steps]
        summary.append((label, [f"{mean(v):.1f} ± {pstdev(v):.1f}" for v in series]))
        for seed in range(3):
            seeds.append((f"{label} · {seed}", [f"{v[seed]:.1f}" for v in series]))
    return table(steps, summary) + "<details><summary>逐种子数值（%）</summary>"+table(steps,seeds)+"</details>"


def first_round_curves():
    curves = {n:{} for n in DATA}
    for n in DATA:
        for a in MODELS:
            curves[n][a] = {}
            for seed in range(3):
                history = read(ORIGINAL/f"{n}_{a}_{seed}.json")["validation"]
                curves[n][a][str(seed)] = {str(h["step"]):h["val"] for h in history}
    return curves


def chart(curves, first_round=False):
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if any(font.name == family for font in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = [family, "DejaVu Sans"]
            break
    plt.rcParams.update({"axes.unicode_minus":False, "font.size":10})
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    fig.subplots_adjust(left=.078, right=.976, bottom=.095, top=.82, hspace=.43, wspace=.17)
    for ax, (dataset, (label, device, n)) in zip(axes.flat, DATA.items()):
        steps = sorted(map(int, curves[dataset]["adaptive"]["0"]))
        if not first_round:
            ax.axvline(steps[3], color="#84929C", lw=1, linestyle=(0,(3,4)), zorder=1)
        for arch, name in MODELS.items():
            hist = curves[dataset][arch]
            ys = [mean(samples(hist,t)) for t in steps]
            ax.plot(steps, ys, label=name, color=COLORS[arch], marker=MARKERS[arch],
                    linestyle=STYLES[arch], ms=4.8, lw=2.1, zorder=3)
        ax.set_title(f"{dataset}  ·  {label}", loc="left", fontsize=13, fontweight="bold", pad=9)
        platform = "CPU" if first_round or device == "cpu" else "GPU"
        ax.set_title(f"{platform} · 验证 {n} 例", loc="right", fontsize=9, color="#546571", pad=9)
        ax.set_xlim(steps[0]-.25*steps[0],steps[-1]+.25*steps[0])
        ax.set_xticks(steps)
        ax.set_ylim(0,103)
        ax.set_yticks([0,20,40,60,80,100])
        ax.grid(axis="y", color="#DCE1E4", lw=.7, zorder=0)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#BCC7CB")
        ax.tick_params(length=0, pad=5, labelsize=9, colors="#40545C")
        if ax in axes[:,0]:
            ax.set_ylabel("验证准确率（%）")
        if ax in axes[1]:
            ax.set_xlabel("训练更新次数")
    title = "首轮统一预算下的学习曲线" if first_round else "四种序列模型随训练步数的表现"
    fig.suptitle(title, x=.078, y=.97, ha="left", fontsize=20, fontweight="bold")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.073,.926),
               ncol=4, frameon=False, handlelength=2.6, columnspacing=2.4)
    note = ("首轮数据均来自本机 CPU。" if first_round else "竖虚线标记首轮训练预算。")
    fig.text(.078,.025,"每个点为三个训练种子的平均值。"+note+"点间连线仅用于阅读。",fontsize=9,color="#546571")
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/("first_round.png" if first_round else "validation_curves.png")
    fig.savefig(path,dpi=180,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)
    return path


def variant_chart(variants):
    fig, axes = plt.subplots(2,2,figsize=(12.8,8.2))
    fig.subplots_adjust(left=.08,right=.98,top=.87,bottom=.09,wspace=.2,hspace=.43)
    fig.suptitle("分类读出与类别加权的逐步对照",x=.08,y=.97,ha="left",fontsize=20,fontweight="bold")
    for ax,(name,histories) in zip(axes.flat,variants.items()):
        metric = balanced if name=="ECG200" else acc
        steps = sorted(map(int,next(iter(histories.values()))["0"]))
        for i,(label,hist) in enumerate(histories.items()):
            ax.plot(steps,[mean(samples(hist,t,metric)) for t in steps],
                    color=("#006D75","#D47912","#5046A2","#BA405B")[i],
                    linestyle=("-","--","-.",":")[i],marker=("o","s","^","D")[i],ms=4,lw=2,label=label)
        ax.set_ylim(0,104)
        ax.set_xticks(steps)
        ax.set_ylabel("平衡准确率（%）" if name=="ECG200" else "验证准确率（%）")
        ax.set_title(name+" · "+DATA[name][0],loc="left",fontweight="bold")
        ax.grid(axis="y",color="#DCE1E4",lw=.7)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(loc="lower right",fontsize=8,frameon=False)
        if ax in axes[1]:
            ax.set_xlabel("训练更新次数")
    fig.text(.08,.025,"每个点是三个训练种子的验证集均值。平均与末步指全时序平均分数和最后一步分数各占一半。",fontsize=9,color="#546571")
    path=OUT/"readout_curves.png"
    fig.savefig(path,dpi=180,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)
    return path


def main():
    curves = load_curves()
    path = chart(curves)
    embedded = base64.b64encode(path.read_bytes()).decode("ascii")
    parts = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>FreeTopo 公开任务学习曲线</title><style>
    *{box-sizing:border-box}body{font:16px/1.6 'Microsoft YaHei',system-ui,sans-serif;color:#253943;margin:36px auto;padding:0 24px;max-width:1240px}
    h1,h2,h3{line-height:1.3}h2{margin-top:2.1em}p{max-width:95ch}img{width:100%;height:auto}
    table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.91rem}th,td{padding:.44em .64em;text-align:right;white-space:nowrap;border-bottom:1px solid #dde4e8}thead{background:#eef4f5}tr th:first-child{text-align:left}
    .scroll{overflow-x:auto}summary{cursor:pointer;color:#006d75;margin:.65rem 0}details{margin:1em 0}nav a,a{color:#006d75}nav a{margin-right:1.2em}
    </style><main><h1>公开任务学习曲线</h1><p>四种模型使用相同的时间平均读出，在同一任务上使用相同主机、划分和训练预算。更新一次对应一批 32 个训练样本。主图与表格报告验证准确率。</p>""",
    f"<img alt='四个公开任务的验证准确率曲线，每项四种模型' src='data:image/png;base64,{embedded}'>",
    "<nav>"+"".join(f"<a href='#{n}'>{n}</a>" for n in DATA)+"<a href='#variants'>读出与心电对照</a><a href='#test'>官方测试</a></nav>"]
    for n,(label,device,size) in DATA.items():
        parts.append(f"<section id='{n}'><h2>{n} · {label}</h2><p>{device.upper()}，验证集 {size} 例。横向为更新次数，表格为百分比的均值 ± 种子间总体标准差。</p>")
        histories = {label:curves[n][a] for a,label in MODELS.items()}
        parts.append(curve_tables(histories))
        if n=="ECG200":
            parts.append("<details><summary>平衡准确率（类别召回率的算术平均）</summary>"+curve_tables(histories, balanced)+"</details>")
        parts.append("</section>")
    initial = first_round_curves()
    first = base64.b64encode(chart(initial, first_round=True).read_bytes()).decode("ascii")
    parts.extend(["<details><summary>查看首轮全部在 CPU 上完成的对照</summary>",
                  f"<img alt='首轮 CPU 三种子验证准确率' src='data:image/png;base64,{first}'>"])
    for n,hist in initial.items():
        parts.append(f"<h3>{n}</h3>"+curve_tables({MODELS[a]:h for a,h in hist.items()}))
    parts.append("</details>")
    parts.append("<h2 id='variants'>上轮训练改进的逐步结果</h2><p>以下是另行训练的读出和加权对照。平均与末步读出各占一半。心电实验在 CPU 使用三种子，每个验证集含 6 个少数类和 14 个多数类样本。</p>")
    variants = {}
    variant_tables = []
    for n in DATA:
        paths=sorted(READOUT.glob(n+"*.json"))
        series={}
        for p in paths:
            r=read(p)
            if n=="ECG200":
                for arm,desc in (("plain","普通损失"),("weighted","类别加权损失")):
                    series[desc] = {s:{str(v["step"]):v["val"] for v in rows} for s,rows in r["validation"][arm].items()}
            else:
                arch=r.get("model","adaptive")
                for key,desc in (("mean","平均"),("mean_last","平均与末步")):
                    series[MODELS[arch]+" · "+desc] = r["validation"][key]
        metric=balanced if n=="ECG200" else acc
        variants[n] = series
        variant_tables.append(f"<details><summary>{n} · {'平衡准确率' if n=='ECG200' else '验证准确率'}</summary>"+curve_tables(series,metric)+"</details>")
    img = base64.b64encode(variant_chart(variants).read_bytes()).decode("ascii")
    parts.append(f"<img alt='不同读出和损失设置下的学习曲线' src='data:image/png;base64,{img}'>")
    parts.extend(variant_tables)
    tests=[]
    for n in DATA:
        values = []
        for a in MODELS:
            scores=[acc(read(ORIGINAL/f"{n}_{a}_{s}.json")["test"]) for s in range(3)]
            values.append(f"{mean(scores):.1f} ± {pstdev(scores):.1f}")
        tests.append((n,values))
    parts.extend(["<h2 id='test'>官方测试成绩（%）</h2><p>首轮统一预算、三个 CPU 种子的测试成绩。每次训练按验证集选一个检查点，测试成绩不连接成学习曲线。</p>",
                  table(MODELS.values(),tests,"任务")])
    rows=[]
    for p in sorted(READOUT.glob("*.json")):
        r=read(p)
        if r["dataset"]=="ECG200":
            vals=[acc(v["test"]) for v in r["test"][r["selected"]]]
        else:
            vals=[acc(v) for v in r["selected_test"].values()]
        rows.append((r["dataset"],[MODELS[r.get("model","adaptive")],f"{mean(vals):.1f} ± {pstdev(vals):.1f}"]))
    parts.extend(["<p>上轮按验证集选出的改进方案，三种子官方测试成绩如下。</p>",
                  table(["模型","准确率（%）"],rows,"任务"),
                  "<p>GunPoint 的验证集只有 10 例，一个种子每多判对一例就增加 10 个百分点。种子间标准差描述重复训练的波动。最长序列为 25 步，模型规模约 3.5–3.8 万参数。MambaSSM 使用仓库中的选择性状态空间实现。</p></main></html>"])
    (OUT/"learning_curves.html").write_text("\n".join(parts),encoding="utf-8")


if __name__ == "__main__":
    main()
