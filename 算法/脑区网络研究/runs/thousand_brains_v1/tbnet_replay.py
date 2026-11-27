"""Render paired held-out LunarLander episodes with the upstream RGB renderer."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import public_benchmark as public
from public_benchmark_tour import MemoryCurve, load_tour, score as public_score
from public_benchmark_visuals import GIF_LIMIT, HTML_LIMIT
from tbnet_report import NAMES, read, sha
from tbnet_run import FlightEvaluator, HERE, RAW, case_path, load

FAMILIES = ("TBNet", "FreeTopo", "CausalTransformer", "MambaSSM")
SCENES = ("Nominal", "Sensor faults", "Return R0 · Nominal", "Return R1 · Heavy gravity + wind",
          "Return R2 · Low gravity + wind", "Return R3 · Intermittent side engines")
GIF_SCENES = ("Nominal", "Sensor faults", "R0 return · Nominal", "R1 return · Heavy + wind",
              "R2 return · Low gravity + wind", "R3 return · Side-engine fault")
EPISODE_SEED = 90_000_000


class ReplayEvaluator(FlightEvaluator):
    def __init__(self, model, curve):
        super().__init__(model, curve)
        self.edge_gamma = model.edge_logit.detach().sigmoid().numpy()
        self.edge_mask = model.mask.numpy()

    def hud(self, i):
        hud = super().hud(i)
        active = self.edge_mask & (self.routes[i] > 0)[:, None, None]
        hud["edge_gamma"] = float(self.edge_gamma[active].mean())
        return hud


def capture():
    """Keep the paired simulator samples and only retain resized RGB frames."""
    scenes = [[] for _ in SCENES]
    ref = read(public.ROOT / "benchmark_summary.json")
    trial_ref = ref["tasks"]["lunar"]["models"]
    for family in FAMILIES:
        if family == "TBNet":
            path = case_path("lunar", 0, family)
            nominal, _ = load("lunar", 0)
            toured, _ = load("lunar", 0, tour=True)
            summary = read(path / "tour.json")
            curve = MemoryCurve.from_snapshot(summary["routing"])
        else:
            path = public.path_for("lunar", family, 0)
            checks = trial_ref[family]["trials"][0]
            assert sha(path / "checkpoint.pt") == checks["checkpoint_sha256"]
            assert sha(path / "tour.pt") == checks["tour_sha256"]
            nominal, _ = public.load("lunar", family, 0)
            toured, curve = load_tour(family, 0)
        for i in range(len(SCENES)):
            regime = max(0, i - 2)
            model = nominal if i < 2 else toured
            options = dict(episodes=1, trace=True, corrupt=i == 1, onset=0)
            if family == "TBNet":
                evaluator = ReplayEvaluator(model, curve if i >= 2 else None)
                result, traces = public.evaluate("lunar", model, 0, regime=regime, evaluator=evaluator, **options)
            elif i < 2:
                result, traces = public.evaluate("lunar", model, 0, regime=regime, **options)
            else:
                result, traces = public_score(model, curve, 0, regime, **options)
            assert result["seeds"] == [EPISODE_SEED]
            assert traces[0][-1][4] == result["returns"][0]
            compact = []
            for image, _, action, r, total, status, _, metadata in traces[0]:
                tile = Image.fromarray(image).resize((228, 152), Image.Resampling.BILINEAR)
                compact.append((tile, action, r, total, status, metadata if family == "TBNet" else None))
            scenes[i].append(compact)
            print("REPLAY", family, SCENES[i], len(compact), f"return={result['mean']:.3f}", flush=True)
    return scenes


def sample(traces, stride):
    end = max(map(len, traces))
    return sorted(set(range(0, end, stride)) | {len(t) - 1 for t in traces})


def hud_text(meta):
    return (f"Cols {meta['routed']}/{meta['resident']}  Edges {100 * meta['edges']:.0f}%  "
            f"γ {meta['gamma']:.2f}/{meta['edge_gamma']:.2f}")


def compose(scene, traces, step, width, font, small, annotations):
    w = width // 2
    h = round(w * 2 / 3)
    band = 43
    top = 19 if annotations else 0
    board = Image.new("RGB", (width, top + 2 * (h + band)), "#142137")
    draw = ImageDraw.Draw(board)
    if annotations:
        draw.text((5, 2), f"{GIF_SCENES[scene]}  |  Seed {EPISODE_SEED}  |  Step {step + 1}",
                  font=small, fill="#f2f6ff")
    readouts = []
    for i, trace in enumerate(traces):
        index = min(step, len(trace) - 1)
        image, action, reward, total, status, meta = trace[index]
        x, y = (i % 2) * w, top + (i // 2) * (h + band)
        board.paste(image.resize((w - 2, h), Image.Resampling.BILINEAR), (x + 1, y))
        note = hud_text(meta) if meta else ""
        color = "#86eac3" if status == "LANDED" else "#ffac9a" if status == "CRASHED" else "#eff6fd"
        if annotations:
            title = f"{NAMES[FAMILIES[i]]} · {status}"
            title_font = font if draw.textlength(title, font=font) < w - 10 else small
            draw.text((x + 4, y + h + 1), title, font=title_font, fill=color)
            draw.text((x + 4, y + h + 16), f"r {reward:+.1f}   Σ {total:+.1f}   a {action}",
                      font=small, fill="#c3d6e7")
            if note:
                compact = note.replace("Cols ", "C ").replace("  Edges ", " · E ").replace("  γ ", " · γ ")
                draw.text((x + 4, y + h + 29), compact, font=small, fill="#abdfe8")
        readouts.append([round(reward, 2), round(total, 2), status, action, index + 1, note])
    return board, readouts


def export_gif(scenes, font, small):
    dest = HERE / "tbnet_lunarlander_splitscreen.gif"
    buffer = io.BytesIO()
    for width, stride, colors in ((448, 6, 48), (400, 8, 40), (384, 10, 32), (368, 12, 32),
                                  (352, 16, 28), (352, 20, 26), (352, 28, 24), (352, 42, 22)):
        frames, durations = [], []
        for i, traces in enumerate(scenes):
            steps = sample(traces, stride)
            for j, step in enumerate(steps):
                board, _ = compose(i, traces, step, width, font, small, True)
                frames.append(board.quantize(colors=colors, dither=Image.Dither.NONE))
                durations.append(950 if j == len(steps) - 1 else 100)
        buffer.seek(0)
        buffer.truncate(0)
        frames[0].save(buffer, format="GIF", save_all=True, append_images=frames[1:],
                       duration=durations, loop=0, optimize=True)
        if buffer.tell() < GIF_LIMIT:
            dest.write_bytes(buffer.getvalue())
            print(f"GIF {dest.stat().st_size:,} bytes at {width}px stride {stride}", flush=True)
            return dict(bytes=dest.stat().st_size, stride=stride, width=width, frames=len(frames))
    raise RuntimeError("Replay GIF exceeds size budget")


HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TBNet · LunarLander Replay</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#0c1728;color:#edf4fd;font:16px system-ui,sans-serif}
main{max-width:920px;margin:auto;padding:20px}
h1{font-size:clamp(23px,4vw,34px);margin:0 0 6px}
p{color:#bed0e2;margin:.4em 0 1.1em;line-height:1.45}
.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:10px 0}
button,select{font:inherit;background:#1b314b;color:#edf4fd;border:1px solid #5b7692;
padding:5px 8px;border-radius:5px}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #9decf5}
#slider{flex:1;min-width:100px}
#flight{width:min(100%,770px);position:relative;margin:10px auto}
#frame{display:block;width:100%;border-radius:7px}
#hud{position:absolute;inset:0;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));
grid-template-rows:repeat(2,minmax(0,1fr));pointer-events:none}
.flight-panel{position:relative}
.readout{position:absolute;bottom:2%;left:3%;font-size:clamp(8px,1.8vw,15px);
line-height:1.12;white-space:nowrap}
.readout span{color:#c6d7e8}.landed{color:#86eac3}.crashed{color:#ffac9a}
.key{font-size:13px}
</style>
<main>
<h1>LunarLander flight replay</h1>
<p>Held-out episode seed 90000000, policy seed 0. The fault scene starts corruption on the first observation after reset. Each aircraft samples from its own policy using the same action uniforms.</p>
<div class="controls">
<label for="scene">Flight</label><select id="scene"></select>
<button id="prev" aria-label="Previous frame">◀</button><button id="play">Play</button>
<button id="next" aria-label="Next frame">▶</button>
<input type="range" id="slider" aria-label="Seek frames" min="0" value="0">
<output id="counter"></output>
</div>
<div id="flight"><img id="frame" alt="Four synchronized Gymnasium LunarLander flights"><div id="hud"></div></div>
<p class="key">The TBNet readout shows routed / resident columns, percentage of live routed edge slots, and mean input / recurrent retention γ. The final frame of each completed flight stays visible.</p>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent);
const byId=id=>document.getElementById(id);
const scene=byId('scene'),slider=byId('slider'),play=byId('play');
const frame=byId('frame'),hud=byId('hud'),counter=byId('counter');
let sceneNo=0,index=0,timer;
data.scenes.forEach((s,i)=>scene.add(new Option(s.title,i)));
const last=()=>data.scenes[sceneNo].frames.length-1;
function stop(){
  if(timer!==undefined)clearInterval(timer);
  timer=undefined;play.textContent='Play';
}
function show(){
  index=Math.min(last(),Math.max(0,index));
  const [step,image,traces]=data.scenes[sceneNo].frames[index];
  frame.src='data:image/webp;base64,'+image;
  slider.max=last();slider.value=index;counter.value='Step '+(step+1);
  hud.innerHTML=traces.map(([r,total,status,action,t,note],i)=>
    '<div class="flight-panel"><div class="readout"><b class="'+status.toLowerCase()+'">'+
    data.policies[i]+' · '+status+'</b><br><span>r '+r.toFixed(1)+' · Σ '+total.toFixed(1)+
    ' · a '+action+' · t '+t+'</span>'+(note?'<br><span>'+note+'</span>':'')+'</div></div>').join('');
}
scene.onchange=()=>{stop();sceneNo=Number(scene.value);index=0;show()};
slider.oninput=()=>{stop();index=Number(slider.value);show()};
byId('prev').onclick=()=>{stop();index--;show()};
byId('next').onclick=()=>{stop();index++;show()};
play.onclick=()=>{
  if(timer!==undefined){stop();return}
  if(index===last()){index=0;show()}
  play.textContent='Pause';
  timer=setInterval(()=>{if(index===last()){stop();return}index++;show()},100);
};
show();
</script>
</html>
"""


def export_html(scenes, font, small):
    dest = HERE / "thousand_brains_replay.html"
    for width, stride, quality in ((400, 9, 45), (376, 12, 42), (360, 16, 39), (352, 20, 36),
                                   (352, 25, 33), (352, 32, 29), (352, 40, 26), (352, 55, 26)):
        outputs = []
        for i, traces in enumerate(scenes):
            frames = []
            for step in sample(traces, stride):
                board, readouts = compose(i, traces, step, width, font, small, False)
                stream = io.BytesIO()
                board.save(stream, "WEBP", quality=quality)
                frames.append([step, base64.b64encode(stream.getvalue()).decode("ascii"), readouts])
            outputs.append(dict(title=SCENES[i], frames=frames))
        payload = dict(policies=[NAMES[f] for f in FAMILIES], scenes=outputs)
        html = HTML.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
        content = html.encode("utf-8")
        if len(content) < HTML_LIMIT:
            dest.write_bytes(content)
            print(f"HTML {len(content):,} bytes at {width}px stride {stride}", flush=True)
            return dict(bytes=len(content), stride=stride, width=width, frames=sum(len(s["frames"]) for s in outputs))
    raise RuntimeError("Standalone replay exceeds size budget")


def main():
    torch.set_num_threads(1)
    scenes = capture()
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font, small = (ImageFont.truetype(str(font_path), size) if font_path.exists()
                   else ImageFont.load_default(size=size) for size in (12, 10))
    gif = export_gif(scenes, font, small)
    html = export_html(scenes, font, small)
    manifest = dict(seed=EPISODE_SEED, names=SCENES, families=FAMILIES, gif=gif, html=html,
                    returns=[[t[-1][3] for t in scene] for scene in scenes],
                    lengths=[[len(t) for t in scene] for scene in scenes])
    public.write_json(RAW / "replay_manifest.json", manifest)


if __name__ == "__main__":
    main()
