"""Generate a paired six-scene replay directly from headless simulator states."""

import io
import json
import math

from PIL import Image, ImageDraw, ImageFont

import public_benchmark as public
from clean_evaluate import load_policy
from clean_run import CLEAN, configure
from clean_tour import Evaluator as SavedEvaluator, load_tour as clean_tour
from public_benchmark_tour import load_tour as baseline_tour
from v2_eval import Evaluator, flight
from v2_evaluate import MAMBA, TRANSFORMER, guard
from v2_run import HERE, V2, case_path, load, read, require_pilots, sha, verify_reference
from v2_tour import load_tour


FAMILIES = (V2, CLEAN, TRANSFORMER, MAMBA)
TITLES = ("Nominal", "Sensor faults", "Frozen R0 · Nominal", "Frozen R1 · Heavy gravity and wind",
          "Frozen R2 · Low gravity and wind", "Frozen R3 · Intermittent side thrusters")
GIF_CAP, HTML_CAP = 1_200_000, 1_500_000
SEED = 0
ENV_SEED = 90_000_000


def models(family, archive):
    source = archive["tasks"]["lunar"][family][SEED] if family != V2 else None
    fallback = archive["tours"][family][SEED] if family != V2 else None
    if family == V2:
        nominal = load("lunar", SEED)[0]
        tour, curve = load_tour(SEED)
        fallback = read(case_path("lunar", SEED) / "tour.json")
        source = read(case_path("lunar", SEED) / "evaluation.json")
    else:
        nominal = load_policy("lunar", SEED, family)
        if family == CLEAN:
            tour, curve = clean_tour(SEED)
            base = HERE.parents[1] / ".cache" / "thousand_brains_clean_v1" / f"lunar-{CLEAN}-s{SEED}"
        else:
            tour, curve = baseline_tour(family, SEED)
            base = public.path_for("lunar", family, SEED)
        assert sha(base / "tour.pt") == fallback["checkpoint_sha256"]
    return nominal, tour, curve, source, fallback


def capture():
    _, archive, _ = verify_reference()
    scenes = [[] for _ in TITLES]
    manifest = []
    for family in FAMILIES:
        nominal, tour, curve, trial, returned = models(family, archive)
        current = read(case_path("lunar", SEED, family) / "evaluation.json")
        for i, title in enumerate(TITLES):
            guarded = i == 1 or (i == 0 and family == V2)
            sensor = guard("lunar") if guarded else None
            policy = nominal if i < 2 else tour
            constructor = Evaluator if family == V2 else SavedEvaluator
            runner = constructor(policy, curve if i >= 2 else None, guard=sensor)
            if i == 0:
                reference = current["guard_nominal"] if guarded else trial["nominal"]
            elif i == 1:
                reference = current["guard_fault"]
            else:
                reference = returned["returned"][i - 2]
            result, frames = flight(policy, SEED, max(0, i - 2), evaluator=runner, corrupt=i == 1, trace=True)
            assert result["seeds"][0] == ENV_SEED
            # The batch size and paired action draws match the aggregate score.
            biggest = max(abs(x - y) for x, y in zip(result["returns"], reference["returns"]))
            assert biggest < 1e-8, (family, title, biggest)
            for row in frames:
                row[:8] = [round(float(v), 5) for v in row[:8]]
            label = f"{family} + Guard" if guarded else family
            scenes[i].append(dict(label=label, frames=frames, result=result["returns"][0]))
            manifest.append(dict(family=family, scene=title, guarded=guarded, frames=len(frames),
                                 return_=result["returns"][0], all_episode_max_error=biggest))
            print(f"{title} · {label} · {len(frames)} ticks · {result['returns'][0]:+.2f}", flush=True)
    return scenes, manifest


def coordinates(frame, w, h):
    x, y, _, _, theta = frame[:5]
    point = ((x + 1.) * .5 * w, h * .83 - y * h * .55)
    c, s = math.cos(theta), math.sin(theta)
    def transform(v):
        a, b = v
        return point[0] + c * a + s * b, point[1] - s * a + c * b
    return [transform(v) for v in ((-6, -5), (6, -5), (8, 4), (-8, 4))], transform


def render(scene, title, tick):
    w, h, band, header = 207, 114, 30, 24
    img = Image.new("RGB", (2 * w, header + 2 * (h + band)), "#0b1726")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=10)
    draw.text((6, 5), f"{title}  |  step {tick + 1}", font=font, fill="#e7f0fc")
    for idx, track in enumerate(scene):
        item = track["frames"][min(tick, len(track["frames"]) - 1)]
        a, total, status = item[8], item[10], item[11]
        ox = idx % 2 * w
        oy = header + idx // 2 * (h + band)
        tile = Image.new("RGB", (w - 2, h - 1), "#142a40")
        canvas = ImageDraw.Draw(tile)
        pad = h * .83
        canvas.rectangle((0, pad, w, h), fill="#233d4c")
        canvas.line((w * .39, pad, w * .61, pad), fill="#f2be6c", width=2)
        for f in track["frames"][max(0, tick - 90):tick:8]:
            x, y = (f[0] + 1.) * .5 * w, h * .83 - f[1] * h * .55
            canvas.point((x, y), fill="#86a6c2")
        hull, xy = coordinates(item, w, h)
        canvas.polygon(hull, fill="#c4dff2", outline="#f3f7fc")
        canvas.line([xy((-5, 3)), xy((-11, 10))], fill="#f3f7fc", width=1)
        canvas.line([xy((5, 3)), xy((11, 10))], fill="#f3f7fc", width=1)
        if a:
            p = {1: ((-7, 0), (-15, 2)), 2: ((0, 4), (0, 13)), 3: ((7, 0), (15, 2))}[a]
            canvas.line([xy(z) for z in p], fill="#ff9b61", width=2)
        img.paste(tile, (ox + 1, oy))
        draw.text((ox + 5, oy + h + 1), track["label"], font=font, fill="#e7f0fc")
        draw.text((ox + 5, oy + h + 14), f"{status}  {total:+.1f}", font=font,
                  fill={"LANDED": "#82e6bc", "CRASHED": "#ffb495"}.get(status, "#c4dff2"))
    return img


def gif(scenes):
    for stride in (7, 10, 14, 18, 24, 32):
        frames, delays = [], []
        for title, scene in zip(TITLES, scenes):
            sizes = [len(track["frames"]) for track in scene]
            steps = sorted(set(range(0, max(sizes), stride)) | {s - 1 for s in sizes})
            for tick in steps:
                img = render(scene, title, tick)
                frames.append(img.quantize(colors=24, dither=Image.Dither.NONE))
                delays.append(950 if tick == steps[-1] else 90)
        stream = io.BytesIO()
        frames[0].save(stream, format="GIF", save_all=True, append_images=frames[1:],
                       duration=delays, loop=0, optimize=True)
        if stream.tell() < GIF_CAP:
            (HERE / "tbnet_v2_splitscreen.gif").write_bytes(stream.getvalue())
            return dict(bytes=stream.tell(), stride=stride, frames=len(frames))
    raise RuntimeError("GIF exceeds byte cap")


HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TBNet-v2 flight replay</title>
<style>
:root{color-scheme:dark;font:16px system-ui;background:#0b1726;color:#e7f0fc}
*{box-sizing:border-box}body{margin:0}main{max-width:900px;margin:auto;padding:16px}
h1{font-size:clamp(22px,5vw,34px);margin:0 0 8px}.tools{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:12px 0}
select,button{font:inherit;background:#173047;border:1px solid #5b7994;border-radius:4px;padding:5px 8px;color:inherit}
input[type=range]{width:100%;margin:8px 0}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
article{background:#142a40;border-radius:5px;overflow:hidden}canvas{display:block;width:100%;height:auto}
h2{font-size:clamp(12px,2.5vw,17px);margin:8px 8px 3px}.meta{font:clamp(10px,2vw,13px) monospace;margin:0 8px 8px;min-height:3em;color:#bdd3e8}
small{color:#bdd3e8}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #ebbb71}
</style>
<main>
<h1>TBNet-v2 flight replay</h1>
<small>Matched LunarLander observations and commanded actions · Training seed 0 · Episode 90,000,000</small>
<div class="tools"><label for="scene">Flight</label><select id="scene"></select><button id="play" type="button">Play</button>
<span id="tick"></span><label for="speed">Speed</label><select id="speed"><option value="1">1×</option><option value="2" selected>2×</option><option value="4">4×</option></select></div>
<input id="seek" type="range" min="0" step="1" value="0" aria-label="Flight timestep">
<div id="views" class="grid"></div>
<p><small>Flight positions and orientations come from the simulator. Terrain and commanded exhaust are schematic. A side command can fail in R3.</small></p>
</main>
<script id="dataset" type="application/json">__DATA__</script>
<script>
const info=JSON.parse(document.getElementById("dataset").textContent);
const by=id=>document.getElementById(id), sel=by("scene"), seek=by("seek"), play=by("play"), speeds=by("speed");
let slot=0, step=0, playing=false, time=0;
info.titles.forEach((title,i)=>{const o=document.createElement("option");o.value=i;o.textContent=title;sel.append(o)});
const panes=Array.from({length:4},()=>{const article=document.createElement("article"), cv=document.createElement("canvas"),
h=document.createElement("h2"), meta=document.createElement("p");cv.width=410;cv.height=230;
meta.className="meta";article.append(cv,h,meta);by("views").append(article);return [cv.getContext("2d"),h,meta]});
function paint() {
  const tracks=info.scenes[slot], last=Math.max(...tracks.map(t=>t.frames.length))-1;
  seek.max=last;seek.value=step;by("tick").textContent=(step+1)+" / "+(last+1);
  tracks.forEach((t,i)=>{
    const [g,label,meta]=panes[i], j=Math.min(step,t.frames.length-1), f=t.frames[j], w=410,h=230,pad=h*.83;
    const xx=(f[0]+1)*w/2, yy=pad-f[1]*h*.55, action=f[8], status=f[11], hud=f[12]||{};
    g.fillStyle="#142a40";g.fillRect(0,0,w,h);g.fillStyle="#233d4c";g.fillRect(0,pad,w,h-pad);
    g.fillStyle="#f2be6c";g.fillRect(w*.39,pad,w*.22,3);g.fillStyle="#86a6c2";
    for(let k=Math.max(0,j-130);k<j;k+=6){const p=t.frames[k];g.fillRect((p[0]+1)*w/2,pad-p[1]*h*.55,2,2)}
    g.save();g.translate(xx,yy);g.rotate(-f[4]);g.lineWidth=2;
    g.fillStyle="#c4dff2";g.strokeStyle="#f3f7fc";g.beginPath();g.moveTo(-11,-8);g.lineTo(11,-8);
    g.lineTo(15,7);g.lineTo(-15,7);g.closePath();g.fill();g.stroke();
    g.beginPath();g.moveTo(-10,5);g.lineTo(-19,18);g.moveTo(10,5);g.lineTo(19,18);g.stroke();
    if(action){const d=[null,[-12,0,-27,3],[0,8,0,24],[12,0,27,3]][action];g.strokeStyle="#ff9b61";
      g.lineWidth=3;g.beginPath();g.moveTo(d[0],d[1]);g.lineTo(d[2],d[3]);g.stroke()}
    g.restore();
    label.textContent=t.label;
    const bank=(hud.bank!==undefined)?" · bank "+hud.bank:"";
    const fixed=hud.guarded_channels??hud.changed;
    meta.textContent=status+" · return "+f[10].toFixed(1)+" · command "+action+bank+
      (fixed!==undefined?" · repaired "+fixed:"");
  });
  return last;
}
function setPlaying(on){playing=on;play.textContent=on?"Pause":"Play";if(on) time=0}
sel.onchange=()=>{slot=Number(sel.value);step=0;paint()};
seek.oninput=()=>{step=Number(seek.value);paint()};
play.onclick=()=>{if(!playing&&step===Number(seek.max)) step=0;setPlaying(!playing);paint()};
function animate(now){if(playing){if(time){const inc=Math.floor((now-time)*Number(speeds.value)/20);
  if(inc){time+=inc*20/Number(speeds.value);step=Math.min(step+inc,Number(seek.max));
  if(step===paint())setPlaying(false)}}else time=now}requestAnimationFrame(animate)}
paint();requestAnimationFrame(animate);
</script>
</html>
"""


def html(scenes):
    payload = json.dumps(dict(scenes=scenes, titles=TITLES), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    output = HTML.replace("__DATA__", payload).encode("utf-8")
    if len(output) >= HTML_CAP:
        raise RuntimeError(f"HTML exceeds byte cap: {len(output)}")
    (HERE / "thousand_brains_v2_replay.html").write_bytes(output)
    return dict(bytes=len(output), scenes=len(scenes), policies=len(FAMILIES))


def main():
    configure()
    require_pilots()
    scenes, details = capture()
    public.write_json(HERE / "replay_manifest.json", dict(seed=SEED, episode_seed=ENV_SEED, scores=details,
                      gif=gif(scenes), html=html(scenes)))


if __name__ == "__main__":
    main()
