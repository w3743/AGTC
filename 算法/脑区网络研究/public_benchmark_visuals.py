"""Make the four-panel scorecard and self-contained action replays."""

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from public_benchmark import ROOT, evaluate, load
from public_benchmark_models import MODELS
from public_benchmark_tour import load_tour, score


COLORS = ["#2464b2", "#d77526", "#208671", "#8a529c"]
TITLES = {"cards": "Concentration", "repeat": "Repeat Previous", "cart": "Position-only CartPole"}
SCENES = ["Nominal", "Sensor faults from step 26", "Return · R0 Nominal", "Return · R1 Heavy + wind"]
HTML_LIMIT = 1_500_000
GIF_LIMIT = 1_200_000


def means(data, task, family, field):
    return np.array([trial[field]["mean"] for trial in data["tasks"][task]["models"][family]["trials"]])


def axes_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dae2eb", linewidth=.75)
    ax.set_axisbelow(True)


def grouped(ax, labels, values, errors, ylabel="Episodic return"):
    positions = np.arange(len(labels))
    for m, family in enumerate(MODELS):
        ax.bar(positions + (m - 1.5) * .19, values[m], .17, label=family,
               color=COLORS[m], yerr=errors[m], capsize=2,
               error_kw={"elinewidth": .8, "capthick": .8})
    ax.set_xticks(positions, labels)
    ax.set_ylabel(ylabel)
    axes_style(ax)


def chart(data):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.labelcolor": "#263750",
                         "text.color": "#18283e", "axes.edgecolor": "#9baabd",
                         "xtick.color": "#344860", "ytick.color": "#344860"})
    fig = plt.figure(figsize=(13.3, 12.3), layout="constrained", facecolor="#f8fafc")
    grid = fig.add_gridspec(4, 1, height_ratios=[1, 1.2, 1.08, .86])
    fig.suptitle("Can FreeTopo win on public benchmarks?", fontweight="bold", fontsize=22)
    for i, (task, name) in enumerate(TITLES.items()):
        row = grid[0].subgridspec(1, 3) if i == 0 else row
        ax = fig.add_subplot(row[i])
        fields = ("nominal", "ood") if task == "cart" else ("nominal",)
        values = np.array([[means(data, task, f, field) for field in fields] for f in MODELS])
        labels = ["Nominal", "Sensor faults"] if task == "cart" else ["Nominal · categorical"]
        grouped(ax, labels, values.mean(-1), values.std(-1, ddof=1))
        chance = np.mean([r["mean"] for r in data["tasks"][task]["random"]])
        ax.axhline(chance, color="#344860", linewidth=1, linestyle="--")
        ax.set_title(("A · " if i == 0 else "") + name)
    ax.legend(ncols=2, fontsize=8, loc="lower right")

    row = grid[1].subgridspec(1, 2, width_ratios=[1.5, 1])
    ax = fig.add_subplot(row[0])
    for family, color in zip(MODELS, COLORS):
        trials = data["tasks"]["lunar"]["models"][family]["trials"]
        x = np.asarray([r["steps"] for r in trials[0]["curve"]]) / 1000
        values = np.array([[r["mean"] for r in trial["curve"]] for trial in trials], float)
        y, sd = values.mean(0), values.std(0, ddof=1)
        ax.plot(x, y, color=color, linewidth=1.6)
        ax.fill_between(x, y - sd, y + sd, color=color, alpha=.12, linewidth=0)
    ax.axhline(200, linestyle="--", linewidth=1, color="#485770")
    ax.set(title="B · LunarLander-v3 | Training", xlabel="Environment steps (thousands)",
           ylabel="Training episodic return")
    axes_style(ax)
    ax = fig.add_subplot(row[1])
    values = np.array([[means(data, "lunar", f, field) for field in ("nominal", "ood")] for f in MODELS])
    grouped(ax, ["Nominal", "Sensor faults"], values.mean(-1), values.std(-1, ddof=1))
    ax.axhline(200, linestyle="--", linewidth=1, color="#485770")
    ax.set_title("Frozen policies | 32 episodes per seed")

    row = grid[2].subgridspec(1, 2, width_ratios=[1.25, 1])
    values, after = [], []
    for family in MODELS:
        trials = data["tasks"]["lunar"]["models"][family]["trials"]
        values.append([[s["mean"] for s in trial["tour"]["returned"]] for trial in trials])
        after.append([[s["mean"] for s in trial["tour"]["after"]] for trial in trials])
    values, after = np.array(values), np.array(after)
    delta = values - after
    values = np.concatenate((values, values.mean(-1, keepdims=True)), axis=-1)
    delta = np.concatenate((delta, delta.mean(-1, keepdims=True)), axis=-1)
    labels = ["R0\nNominal", "R1\nHeavy + wind", "R2\nLow g", "R3\nThruster fault", "Macro\nmean"]
    ax = fig.add_subplot(row[0])
    grouped(ax, labels, values.mean(1), values.std(1, ddof=1))
    ax.set_title("C · Frozen four-regime return tour")
    ax.axhline(200, linestyle="--", linewidth=1, color="#485770")
    ax = fig.add_subplot(row[1])
    grouped(ax, labels, delta.mean(1), delta.std(1, ddof=1), "Change in episodic return")
    ax.set_title("Retention | Return minus just after acquisition")
    ax.axhline(0, linewidth=1, color="#485770")

    row = grid[3].subgridspec(1, 2)
    for i, field in enumerate(("parameters", "latency")):
        ax = fig.add_subplot(row[i])
        for m, family in enumerate(MODELS):
            model = data["tasks"]["lunar"]["models"][family]
            value = (model["cost"]["parameters"] / 1000 if i == 0
                     else np.median([t["latency"]["p50_us"] for t in model["trials"]]))
            bar = ax.barh(m, value, color=COLORS[m])
            ax.bar_label(bar, fmt="%.1f", padding=4)
        ax.set_yticks(range(4), MODELS)
        ax.invert_yaxis()
        ax.set_xlim(right=ax.get_xlim()[1] * 1.1)
        ax.set_title("D · Nominal policy parameters (thousands)" if i == 0
                     else "Batch 1 WSL CPU inference (p50 µs)")
        ax.spines[["top", "right"]].set_visible(False)
    path = ROOT / "public_benchmarks_v1_results.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    assert path.stat().st_size < HTML_LIMIT


def replay_data():
    traces = [[] for _ in SCENES]
    cards = []
    for family in MODELS:
        model, _ = load("lunar", family, 0)
        for idx in range(2):
            _, trace = evaluate("lunar", model, 0, episodes=1, trace=True, corrupt=idx == 1, onset=25)
            traces[idx].append(trace[0])
        toured, curve = load_tour(family, 0)
        for regime in range(2):
            _, trace = score(toured, curve, 0, regime=regime, episodes=1, trace=True)
            traces[regime + 2].append(trace[0])
        model, _ = load("cards", family, 0)
        _, trace = evaluate("cards", model, 0, episodes=1, trace=True)
        cards.append([[o.tolist(), a, round(r, 6), round(total, 6), status, sorted(matched)]
                      for _, o, a, r, total, status, matched, _ in trace[0]])
    return traces, cards


def tile(scene, step, width, font, small, labels=True):
    w = width // 2
    height = round(w * 2 / 3)
    band = 43
    top = 19 if labels else 0
    board = Image.new("RGB", (width, 2 * (height + band) + top), "#121f32")
    draw = ImageDraw.Draw(board)
    if labels:
        draw.text((6, 2), f"{SCENES[scene[0]]}  /  seed 90000000  /  step {step + 1}",
                  font=small, fill="#edf4fd")
    for i, trace in enumerate(scene[1]):
        frame, _, _, reward, total, status, _, meta = trace[min(step, len(trace) - 1)]
        x, y = (i % 2) * w, top + (i // 2) * (height + band)
        panel = Image.fromarray(frame).resize((w - 2, height), Image.Resampling.BILINEAR)
        board.paste(panel, (x + 1, y))
        if not labels:
            continue
        text_y = y + height
        color = "#80edbe" if status == "LANDED" else "#ffab9a" if status == "CRASHED" else "#edf4fd"
        title = f"{MODELS[i]}  {status}"
        title_font = font if draw.textlength(title, font=font) < w - 10 else small
        draw.text((x + 5, text_y + 1), title, font=title_font, fill=color)
        draw.text((x + 5, text_y + 16), f"r {reward:+.1f}   Σ {total:+.1f}",
                  font=small, fill="#c7d7e9")
        if i == 0:
            if meta is None:
                expert = "Base policy · R/S off"
            else:
                b, r, s = meta
                expert = f"Bank {b}   R {r:.2f}   S {s:.0f}"
            draw.text((x + 5, text_y + 29), expert, font=small, fill="#c7d7e9")
    return board


def selected(trace, stride):
    length = max(map(len, trace))
    return sorted(set(range(0, length, stride)) | {len(t) - 1 for t in trace} | {length - 1})


def make_gif(traces, font, small):
    dest = ROOT / "lunarlander_splitscreen.gif"
    for width, stride, palette in [(448, 5, 64), (400, 6, 48), (360, 7, 40), (320, 8, 32),
                                   (320, 11, 24), (320, 14, 16)]:
        frames = []
        durations = []
        for k in range(3):
            steps = selected(traces[k], stride)
            for i, step in enumerate(steps):
                board = tile((k, traces[k]), step, width, font, small)
                frames.append(board.quantize(colors=palette, dither=Image.Dither.NONE))
                durations.append(900 if i == len(steps) - 1 else 100)
        frames[0].save(dest, save_all=True, append_images=frames[1:], duration=durations,
                       optimize=True, loop=0)
        if dest.stat().st_size < GIF_LIMIT:
            return
    raise RuntimeError("GIF exceeds size budget")


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FreeTopo public benchmark replay</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#0c1728;color:#edf4fd;font:16px system-ui,sans-serif}
main{max-width:1000px;margin:auto;padding:24px}
h1{font-size:clamp(22px,4vw,35px);margin:0 0 4px}
p{color:#b8cbe4;margin:0 0 18px}
.controls{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin:12px 0}
button,select{font:inherit;background:#192d48;color:#edf4fd;border:1px solid #4d6b8f;padding:6px 11px;border-radius:6px}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #93d5ff}
#scrub{flex:1;min-width:110px}
#flight{position:relative;width:min(100%,760px);margin:auto}
#frame{display:block;width:100%;border-radius:8px}
#hud{position:absolute;inset:0;display:grid;grid-template-columns:repeat(2,1fr)}
.flight-panel{position:relative}.readout{position:absolute;bottom:2%;left:3%;font-size:clamp(9px,1.7vw,16px);line-height:1.15}
.readout span{color:#c7d7e9}.landed{color:#80edbe}.crashed{color:#ffab9a}
#cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
#cards[hidden],#flight[hidden],#frame[hidden]{display:none}
section{padding:12px;background:#15243b;border:1px solid #314762;border-radius:8px}
section h2{margin:0;font-size:16px}
section p{font-size:12px;margin:5px 0 9px}
.deck{display:grid;grid-template-columns:repeat(13,minmax(0,1fr));gap:3px}
.card{aspect-ratio:.78;display:grid;place-items:center;border:1px solid #58759b;
border-radius:3px;font-size:clamp(8px,2vw,15px);color:#111b2b;background:#f7faff}
.back{background:repeating-linear-gradient(45deg,#253c5e,#253c5e 3px,#325077 3px,#325077 5px)}
.matched{background:#94e7bb;border-color:#dafcea}.red{color:#af2934}.last{outline:2px solid #ffd185}
@media(max-width:650px){main{padding:13px}#cards{grid-template-columns:1fr}}
</style>
<main><h1>Public benchmark replay</h1>
<p>Paired episode seed 90000000. Sampled from the frozen policies. The full 32-episode-per-seed scores are in the benchmark report.</p>
<div class="controls"><label for="scene">Replay</label><select id="scene"></select>
<button id="back" aria-label="Previous frame">◀</button><button id="play">Play</button>
<button id="next" aria-label="Next frame">▶</button><input id="scrub" type="range" min="0" value="0" aria-label="Replay frame">
<output id="counter"></output></div>
<div id="flight"><img id="frame" alt="Actual Gymnasium LunarLander render"><div id="hud"></div></div>
<div id="cards" hidden></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.querySelector('#data').textContent);
const byId=id=>document.getElementById(id);
const menu=byId('scene'),scrub=byId('scrub'),frame=byId('frame'),cards=byId('cards');
const play=byId('play'),counter=byId('counter'),flight=byId('flight'),hud=byId('hud');
const names=['FreeTopo','MambaSSM','CausalTransformer','GRU'];
const escStatus=s=>s==='PLAYING'?'':s.toLowerCase();
let selected=0,index=0,timer=null;
for (const title of [...data.scenes.map(s=>s.name),'POPGym Concentration · 翻牌配对记忆']) {
  menu.add(new Option(title,String(menu.length)));
}
function maxIndex(){return selected===data.scenes.length?
  Math.max(...data.cards.map(s=>s.length))-1:data.scenes[selected].frames.length-1}
function stop(){if(timer!==null)clearInterval(timer);timer=null;play.textContent='Play'}
function cardPanel(trace,name){
  const [obs,action,reward,total,status,matched]=trace[Math.min(index,trace.length-1)];
  const matchedSet=new Set(matched);
  const board=obs.map((v,pos)=>{
    const cls='card '+(matchedSet.has(pos)?'matched ':'')+(v===2?'back ':v===1?'red ':'')+
      (pos===action?'last':'');
    return '<span class="'+cls+'" title="Card '+(pos+1)+'">'+(v===2?'':v===1?'♥':'♠')+'</span>';
  }).join('');
  return '<section><h2>'+name+'</h2><p>Latest flip '+(action+1)+' · reward '+reward.toFixed(3)+
    ' · total '+total.toFixed(3)+' · pairs '+matched.length/2+' '+escStatus(status)+'</p><div class="deck">'+
    board+'</div></section>';
}
function draw(){
  index=Math.max(0,Math.min(index,maxIndex()));scrub.max=maxIndex();scrub.value=index;
  const isCards=selected===data.scenes.length;
  frame.hidden=isCards;flight.hidden=isCards;cards.hidden=!isCards;
  if(isCards){
    cards.innerHTML=data.cards.map((trace,i)=>cardPanel(trace,names[i])).join('');
    counter.value='Flip '+(index+1)+' / '+(maxIndex()+1);
  } else {
    const [step,image,readouts]=data.scenes[selected].frames[index];
    frame.src='data:image/webp;base64,'+image;
    hud.innerHTML=readouts.map(([reward,total,status,bank],i)=>
      '<div class="flight-panel"><div class="readout"><b class="'+status.toLowerCase()+'">'+
      names[i]+' · '+status+'</b><br><span>r '+reward.toFixed(1)+' · Σ '+total.toFixed(1)+
      '</span>'+(i===0?'<br><span>'+(bank?'Bank '+bank[0]+' · R '+bank[1].toFixed(2)+
      ' · S '+bank[2].toFixed(0):'Base policy · R/S off')+'</span>':'')+'</div></div>').join('');
    counter.value='Step '+(step+1)+' · '+(index+1)+' / '+(maxIndex()+1);
  }
}
menu.onchange=()=>{stop();selected=Number(menu.value);index=0;draw()};
scrub.oninput=()=>{stop();index=Number(scrub.value);draw()};
byId('back').onclick=()=>{stop();index--;draw()};
byId('next').onclick=()=>{stop();index++;draw()};
play.onclick=()=>{
  if(timer!==null){stop();return}if(index===maxIndex()){index=0;draw()}
  play.textContent='Pause';timer=setInterval(()=>{
    if(index===maxIndex()){stop();return}index++;draw()
  },selected===data.scenes.length?180:100)
};
draw();
</script></html>
"""


def make_html(traces, cards, font, small):
    path = ROOT / "public_benchmarks_replay.html"
    for width, stride, quality in [(400, 6, 45), (376, 8, 43), (352, 10, 40),
                                   (328, 12, 36), (320, 15, 33), (320, 20, 30), (320, 26, 27)]:
        scenes = []
        for i, trace in enumerate(traces):
            frames = []
            for step in selected(trace, stride):
                stream = io.BytesIO()
                tile((i, trace), step, width, font, small, labels=False).save(stream, "WEBP",
                                                                            quality=quality)
                readouts = []
                for episode in trace:
                    _, _, _, r, total, status, _, bank = episode[min(step, len(episode) - 1)]
                    readouts.append([round(r, 2), round(total, 2), status,
                                     [bank[0], round(bank[1], 3), round(bank[2], 1)] if bank else None])
                frames.append([step, base64.b64encode(stream.getvalue()).decode("ascii"), readouts])
            scenes.append({"name": SCENES[i], "frames": frames})
        text = HTML.replace("__DATA__", json.dumps(dict(scenes=scenes, cards=cards), separators=(",", ":")))
        if len(text.encode("utf-8")) < HTML_LIMIT:
            path.write_text(text, encoding="utf-8")
            print(f"HTML replay {path.stat().st_size:,} bytes, width {width}, sample stride {stride}",
                  flush=True)
            return
    raise RuntimeError("Replay exceeds size budget")


def main():
    torch.set_num_threads(1)
    data = json.loads((ROOT / "benchmark_summary.json").read_text(encoding="utf-8"))
    chart(data)
    traces, cards = replay_data()
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 12) if font_path.exists() else ImageFont.load_default(size=12)
    small = ImageFont.truetype(str(font_path), 10) if font_path.exists() else ImageFont.load_default(size=10)
    make_gif(traces, font, small)
    make_html(traces, cards, font, small)


if __name__ == "__main__":
    main()
