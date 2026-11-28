"""Build headless, frame-accurate Box2D comparisons from trained policies."""
import argparse
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import torch

from common import cache_write, configure
from control import FAMILIES, evaluate, policy_for

CASES = (("bipedal", "nominal", "BipedalWalker · nominal"),
         ("bipedal", "sensor_faults", "BipedalWalker · LiDAR / IMU faults"),
         ("lunar", "sensor_faults", "LunarLander · extreme sensor faults"),
         ("lunar", "heavy_wind", "LunarLander · gravity −12.2 / wind 20"),
         ("lunar", "composite", "LunarLander · heavy wind + 50% side thrust"))
COLORS = ("#46d9b9", "#7da5ff", "#ffbb72", "#d18cff")
FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/dejavu/DejaVuSans.ttf",
         "C:/Windows/Fonts/segoeui.ttf")


def font(size):
    for path in FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def sample_frames(runs, frames, size):
    w, h = size
    count = max(len(frames) for frames, _ in runs)
    stride = max(1, (count + frames - 1) // frames)
    selected = sorted({*range(0, count, stride), count - 1})
    output = []
    for step in selected:
        sheet = Image.new("RGB", (2*w, 2*h))
        for i, (images, hud) in enumerate(runs):
            x, y = (i % 2) * w, (i // 2) * h
            index = min(step, len(images) - 1)
            frame = Image.fromarray(images[index]).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
            sheet.paste(frame, (x, y))
            draw = ImageDraw.Draw(sheet)
            draw.rectangle((x, y, x + w, y + 19), fill="#101a2b")
            draw.text((x + 5, y + 3), FAMILIES[i], font=font(10), fill=COLORS[i])
            row = hud[index]
            text = f"t {row['step']}  R {row['reward']:+.0f}"
            if row["beta"] is not None:
                text += f"  s {row['surprise']:.2f}  β {row['beta']:.3f}"
            if row["spikes"]:
                text += "  SPIKE"
            if step >= len(images):
                text += "  END"
            draw.rectangle((x, y + h - 20, x + w, y + h), fill="#101a2b")
            draw.text((x+5, y+h-17), text, font=font(10), fill="#f0f4fa")
            draw.rectangle((x, y, x + w-1, y+h-1), outline="#33465c")
        output.append(sheet)
    return output


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AxiomNet Box2D replay</title>
<style>
:root{color-scheme:dark;font:16px system-ui;color:#e8f0f6;background:#0a1221}
main{max-width:820px;margin:28px auto;padding:0 18px}h1{margin:8px 0 16px;font-size:1.7rem}
canvas{width:100%;height:auto;display:block;background:#101a2b;border:1px solid #304257;border-radius:12px}
.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:16px 0}
select,button{font:inherit;background:#1b2a41;color:#f0f4fa;padding:8px;border:1px solid #415876;border-radius:6px}
input{flex:1;min-width:100px}p{color:#aabbce}
</style><main><h1>AxiomNet Box2D replay</h1>
<canvas id="screen" width="600" height="400" aria-label="Four paired policies in Box2D"></canvas>
<div class="controls"><select id="regime" aria-label="Evaluation regime"></select>
<button id="play" type="button">Pause</button><input id="cursor" type="range" min="0" value="0" aria-label="Replay frame">
<output id="index"></output></div>
<p>Paired held-out seed 0. Each pane runs its own frozen policy in Box2D.
The AxiomNet HUD averages surprise <i>s</i> and write gate β across layers and heads each displayed tick.</p>
<script>
const clips = __CLIPS__;
const $ = id => document.getElementById(id);
const c = $("screen"), ctx = c.getContext("2d"), s = $("regime"), bar = $("cursor");
let clip, frame = 0, running = true, imageLoaded = false, img = new Image();
for (const [index, item] of clips.entries()) s.add(new Option(item.label,index));
function render(){
 if (!imageLoaded) return;
 ctx.drawImage(img,0,frame*clip.h,clip.w,clip.h,0,0,c.width,c.height);
 bar.value=frame;
 $("index").value=String(frame+1)+" / "+clip.n;
}
function choose(){
 clip=clips[Number(s.value)]; frame=0; imageLoaded=false;
 bar.max=clip.n-1;
 img=new Image();
 img.onload=()=>{imageLoaded=true;render()};
 img.src="data:image/webp;base64,"+clip.data;
}
s.onchange=choose;
bar.oninput=()=>{frame=Number(bar.value);render()};
$("play").onclick=()=>{running=!running;$("play").textContent=running?"Pause":"Play"};
setInterval(()=>{if(running&&imageLoaded){frame=(frame+1)%clip.n;render()}},115);
choose();
</script></main></html>
"""


def compose(root, recordings):
    for max_frames, tile, quality in ((52, (192, 122), 65), (36, (160, 102), 58), (24, (144, 92), 48)):
        strips, gif_frames = [], []
        for label, runs in recordings:
            images = sample_frames(runs, max_frames, tile)
            width, height = images[0].size
            stack = Image.new("RGB", (width, height * len(images)))
            for i, image in enumerate(images):
                stack.paste(image, (0, i * height))
            encoded = BytesIO()
            stack.save(encoded, format="WEBP", quality=quality, method=4)
            strips.append(dict(label=label, w=width, h=height, n=len(images),
                               data=base64.b64encode(encoded.getvalue()).decode("ascii")))
            for image in images[::2]:
                slide = Image.new("RGB", (width, height+23), color="#17263a")
                slide.paste(image, (0, 23))
                ImageDraw.Draw(slide).text((5, 4), label, font=font(12), fill="#f0f4fa")
                gif_frames.append(slide.quantize(colors=96))
        html = HTML.replace("__CLIPS__", json.dumps(strips, separators=(",", ":"))).encode("utf-8")
        encoded = BytesIO()
        gif_frames[0].save(encoded, format="GIF", save_all=True, append_images=gif_frames[1:],
                           duration=135, loop=0, optimize=True)
        gif = encoded.getvalue()
        if len(html) < 1_500_000 and len(gif) < 1_200_000:
            root.mkdir(parents=True, exist_ok=True)
            (root / "axiomnet_replay.html").write_bytes(html)
            (root / "bipedal_and_lunar_splitscreen.gif").write_bytes(gif)
            with Image.open(BytesIO(gif)) as check:
                assert check.is_animated and check.n_frames > 5
            return dict(gif_bytes=len(gif), html_bytes=len(html),
                        frames={row["label"]: row["n"] for row in strips})
    raise RuntimeError("Replay exceeded the two artifact limits at minimum size")


def run(args):
    configure(2026, "cpu", 1)
    paths = {(task, family): args.cache / f"control-{task}-{family}-s0/checkpoint.pt"
             for task in ("bipedal", "lunar") for family in FAMILIES}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Replay requires all eight formal seed-0 checkpoints: " + ", ".join(missing))
    models, fingerprints = {}, {}
    for (task, family), path in paths.items():
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["transitions"] < 1_000_000:
            raise ValueError(f"Replay checkpoint {path} used {data['transitions']} transitions")
        model = policy_for(task, family).eval()
        model.load_state_dict(data["weights"])
        models[task, family] = model
        fingerprints[f"{task}-{family}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    results, episodes = [], {}
    for task, regime, label in CASES:
        args.task = task
        seed_runs = [evaluate(args, models[task, family], regime, capture=True, episodes=1)
                     for family in FAMILIES]
        results.append((label, [(frames, hud) for _, frames, hud in seed_runs]))
        episodes[f"{task}/{regime}"] = {f: data["mean"] for f, (data, _, _) in zip(FAMILIES, seed_runs)}
    info = compose(args.output, results)
    cache_write(args.output / "replay_manifest.json",
                dict(artifacts=info, checkpoints_sha256=fingerprints, eval_seed=90_000_000, returns=episodes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/axiomnet_v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/axiomnet_v1"))
    args = parser.parse_args()
    args.seed = 0
    run(args)
