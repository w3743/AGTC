"""Export six paired, headless Gymnasium replays using fixed seed 0, episode 0."""

import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import public_benchmark as public
from public_benchmark_tour import MemoryCurve, load_tour as reference_tour
from tbnet_run import FlightEvaluator as PriorEvaluator, load as load_prior, case_path as prior_path
from clean_evaluate import calibration, load_policy, read
from clean_guard import BypassGuard
from clean_run import CLEAN, HERE, case_path, configure, sha
from clean_tour import Evaluator, load_tour


FAMILIES = (CLEAN, "TBNet v1", "CausalTransformer", "MambaSSM")
SCENES = ("Nominal", "Sensor faults", "Frozen R0 · Nominal", "Frozen R1 · Heavy gravity + wind",
          "Frozen R2 · Low gravity + wind", "Frozen R3 · Intermittent side engines")
EPISODE_SEED = 90_000_000
GIF_LIMIT, HTML_LIMIT = 1_200_000, 1_500_000


def labels(scene):
    names = list(FAMILIES)
    if scene < 2:
        names[0] += " + Guard"
    if scene == 1:
        names[2] += " + Guard"
        names[3] += " + Guard"
    return names


def capture():
    scene_data = [[] for _ in SCENES]
    originals = read(public.ROOT / "benchmark_summary.json")["tasks"]["lunar"]["models"]
    prior = read(HERE.parent / "thousand_brains_v1" / "benchmark_summary.json")["cases"]["lunar"][0]
    frozen = calibration("lunar")
    for name in FAMILIES:
        if name == CLEAN:
            nominal = load_policy("lunar", 0, name)
            model, curve = load_tour(0)
            trial = read(case_path("lunar", 0) / "evaluation.json")
            paired = [trial["guard_nominal"], trial["guard_fault"],
                      *read(case_path("lunar", 0) / "tour.json")["returned"]]
        elif name == "TBNet v1":
            dest = prior_path("lunar", 0, "TBNet")
            assert sha(dest / "checkpoint.pt") == prior["checkpoint_sha256"]
            assert sha(dest / "tour.pt") == prior["tour"]["checkpoint_sha256"]
            nominal, _ = load_prior("lunar", 0)
            model, _ = load_prior("lunar", 0, tour=True)
            curve = MemoryCurve.from_snapshot(prior["tour"]["routing"])
            paired = [prior["nominal"], prior["ood"], *prior["tour"]["returned"]]
        else:
            trial = originals[name]["trials"][0]
            assert sha(public.path_for("lunar", name, 0) / "tour.pt") == trial["tour_sha256"]
            nominal = load_policy("lunar", 0, name)
            model, curve = reference_tour(name, 0)
            fault = read(case_path("lunar", 0, name) / "evaluation.json")["guard_fault"]
            paired = [trial["nominal"], fault, *trial["tour"]["returned"]]
        for scene, title in enumerate(SCENES):
            policy = nominal if scene < 2 else model
            is_guarded = (name == CLEAN and scene < 2) or (scene == 1 and name in FAMILIES[2:])
            if name == "TBNet v1":
                evaluator = PriorEvaluator(policy, curve if scene >= 2 else None)
            else:
                evaluator = Evaluator(policy, curve if scene >= 2 else None,
                                      BypassGuard(frozen) if is_guarded else None)
            result, traces = public.evaluate("lunar", policy, 0, episodes=1, regime=max(0, scene - 2),
                                             corrupt=scene == 1, trace=True, evaluator=evaluator)
            assert result["seeds"] == [EPISODE_SEED]
            # A GEMM can round differently for batch one and batch 32. Keep the
            # original single-flight replay and publish its difference if present.
            reference = paired[scene]["returns"][0]
            track = [(Image.fromarray(rgb).resize((222, 148), Image.Resampling.BILINEAR),
                      action, reward, total, status, meta or {})
                     for rgb, _, action, reward, total, status, _, meta in traces[0]]
            assert track[-1][3] == result["mean"]
            scene_data[scene].append((track, reference))
            print(f"{name} / {title} / {len(track)} frames / {result['mean']:+.3f} "
                  f"(paired return {reference:+.3f})", flush=True)
    return scene_data


def sampled(tracks, stride):
    return sorted(set(range(0, max(map(len, tracks)), stride)) | {len(t) - 1 for t in tracks})


def frame(tracks, scene, tick, width, font, annotation):
    w, band = width // 2, 38
    h = round(w * 2 / 3)
    top = 20 if annotation else 0
    image = Image.new("RGB", (width, top + 2 * (h + band)), "#101c2c")
    draw = ImageDraw.Draw(image)
    data = []
    if annotation:
        draw.text((6, 3), f"{SCENES[scene]}   •   Seed {EPISODE_SEED}   •   Step {tick + 1}",
                  font=font, fill="#eef3fc")
    for i, (track, label) in enumerate(zip(tracks, labels(scene))):
        j = min(tick, len(track) - 1)
        rgb, action, reward, total, status, meta = track[j]
        x, y = i % 2 * w, top + i // 2 * (h + band)
        image.paste(rgb.resize((w - 2, h), Image.Resampling.BILINEAR), (x + 1, y))
        note = ""
        if "bank" in meta and scene >= 2:
            note = f"Bank {meta['bank']}"
            if "retention" in meta:
                note += f" · retention {meta['retention']:.2f}"
        if "changed" in meta:
            note = f"{meta['changed']} guarded channel(s)"
        if annotation:
            color = {"LANDED": "#89e8b5", "CRASHED": "#ffb5a0"}.get(status, "#eef3fc")
            draw.text((x + 5, y + h + 2), label, font=font, fill="#eef3fc")
            draw.text((x + 5, y + h + 18), f"{status}  Σ {total:+.1f}  a {action}", font=font, fill=color)
        data.append([j + 1, round(reward, 2), round(total, 2), action, status, note])
    return image, data


OPTIONS = ((440, 6, 48), (416, 9, 42), (384, 13, 36), (372, 18, 32),
           (360, 24, 29), (360, 32, 26), (360, 45, 24))


def gif(scenes, font):
    for width, stride, colors in OPTIONS:
        frames, durations = [], []
        for scene, tracks in enumerate(scenes):
            steps = sampled(tracks, stride)
            for j, tick in enumerate(steps):
                image, _ = frame(tracks, scene, tick, width, font, True)
                frames.append(image.quantize(colors=colors, dither=Image.Dither.NONE))
                durations.append(1000 if j + 1 == len(steps) else 100)
        stream = io.BytesIO()
        frames[0].save(stream, format="GIF", save_all=True, append_images=frames[1:],
                       duration=durations, loop=0, optimize=True)
        if stream.tell() < GIF_LIMIT:
            (HERE / "tbnet_clean_splitscreen.gif").write_bytes(stream.getvalue())
            return dict(bytes=stream.tell(), width=width, stride=stride, frames=len(frames))
    raise RuntimeError("GIF exceeds 1.2 MB")


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TBNet-Clean · LunarLander replay</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#101c2c;color:#eef3fc;font:16px system-ui}
main{max-width:880px;margin:auto;padding:20px}h1{margin:0;font-size:clamp(22px,4vw,34px)}
p{color:#c4d1e1;max-width:76ch;line-height:1.5}.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:16px 0}
button,select{font:inherit;background:#21344b;color:inherit;border:1px solid #647a93;border-radius:5px;padding:5px 8px}
#seek{flex:1;min-width:90px}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #80dfb1}
#flight{position:relative;width:min(760px,100%)}#rgb{display:block;width:100%}#hud{position:absolute;inset:0;display:grid;
grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;pointer-events:none}.cell{position:relative}
.readout{position:absolute;left:2%;bottom:1%;font-size:clamp(8px,1.75vw,15px);line-height:1.15}
.landed{color:#89e8b5}.crashed{color:#ffb5a0}.note{color:#b9ccdf}
</style>
<main><h1>LunarLander flight replay</h1>
<p>Policy seed 0 and held-out environment seed 90000000. The panes share action-sampling uniforms.
Nominal uses the guard on TBNet-Clean. Faults use the same guard on TBNet-Clean, Transformer and MambaSSM.
Frozen returns use the unguarded policies from the continual benchmark.</p>
<div class="toolbar"><label for="scene">Flight</label><select id="scene"></select>
<button id="prev" aria-label="Previous frame">◀</button><button id="play">Play</button>
<button id="next" aria-label="Next frame">▶</button><input type="range" min="0" value="0" id="seek" aria-label="Seek frames">
<output id="tick"></output></div>
<div id="flight"><img id="rgb" alt="Four synchronized LunarLander simulator panes"><div id="hud"></div></div>
<p>Each pane retains its final frame after termination. Σ is cumulative return.</p></main>
<script type="application/json" id="data">__DATA__</script>
<script>
const id=s=>document.getElementById(s);
const data=JSON.parse(id('data').textContent), scene=id('scene'), seek=id('seek'), play=id('play');
let index=0,timer=null;
for(const [i,s] of data.entries())scene.add(new Option(s.title,i));
const selected=()=>data[Number(scene.value)];
const last=()=>selected().frames.length-1;
function stop(){clearInterval(timer);timer=null;play.textContent='Play';}
function show(){
  index=Math.max(0,Math.min(index,last()));
  const s=selected(),[tick,image,panes]=s.frames[index];
  id('rgb').src='data:image/webp;base64,'+image; seek.max=last();seek.value=index;id('tick').value='Step '+(tick+1);
  id('hud').innerHTML=panes.map(([t,r,total,a,status,note],i)=>'<div class="cell"><div class="readout"><b>'+
    s.labels[i]+'</b><br><span class="'+status.toLowerCase()+'">'+status+'</span> · Σ '+total.toFixed(1)+
    ' · r '+r.toFixed(1)+' · a '+a+' · t '+t+(note?'<br><span class="note">'+note+'</span>':'')+'</div></div>').join('');
}
scene.onchange=()=>{stop();index=0;show();};
seek.oninput=()=>{stop();index=Number(seek.value);show();};
id('prev').onclick=()=>{stop();index--;show();};id('next').onclick=()=>{stop();index++;show();};
play.onclick=()=>{
  if(timer!==null){stop();return;}if(index===last()){index=0;show();}
  play.textContent='Pause';timer=setInterval(()=>{if(index===last()){stop();return;}index++;show();},100);
};
show();
</script></html>
"""


def html(scenes, font):
    for width, stride, quality in OPTIONS:
        data = []
        for scene, tracks in enumerate(scenes):
            frames = []
            for tick in sampled(tracks, stride):
                image, panes = frame(tracks, scene, tick, width, font, False)
                stream = io.BytesIO()
                image.save(stream, "WEBP", quality=quality)
                frames.append([tick, base64.b64encode(stream.getvalue()).decode("ascii"), panes])
            data.append(dict(title=SCENES[scene], labels=labels(scene), frames=frames))
        content = HTML.replace("__DATA__", json.dumps(data, separators=(",", ":"))).encode("utf-8")
        if len(content) < HTML_LIMIT:
            (HERE / "thousand_brains_clean_replay.html").write_bytes(content)
            return dict(bytes=len(content), width=width, stride=stride,
                        frames=sum(len(s["frames"]) for s in data))
    raise RuntimeError("HTML exceeds 1.5 MB")


def main():
    configure()
    data = capture()
    scenes = [[track for track, _ in scene] for scene in data]
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(path), 11) if path.exists() else ImageFont.load_default(size=11)
    summary = dict(seed=EPISODE_SEED, scenes=SCENES, families=FAMILIES,
                   returns=[[t[-1][3] for t, _ in scene] for scene in data],
                   expected_returns=[[reference for _, reference in scene] for scene in data],
                   lengths=[[len(t) for t in tracks] for tracks in scenes],
                   gif=gif(scenes, font), html=html(scenes, font))
    public.write_json(HERE / "replay_manifest.json", summary)


if __name__ == "__main__":
    main()
