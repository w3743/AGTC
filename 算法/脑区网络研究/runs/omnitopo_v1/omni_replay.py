"""Generate headless GIF and standalone canvas replay from paired flight telemetry."""
import json

from PIL import Image, ImageDraw, ImageFont

from omni_eval import evaluate
from omni_run import CONTROLS, HERE, OMNI, configure, load
from omni_tour import load_tour


NAMES = (OMNI, *CONTROLS)
LABELS = ("OmniTopo 1×", "CausalTransformer", "MambaSSM", "GRU")
COLORS = ("#64edc4", "#80a9fc", "#e7bc6c", "#e8899f")
SCENES = (
    ("Nominal", "nominal", 0, False),
    ("Sensor faults + BypassGuard", "nominal", 0, True),
    ("Frozen return · R0 nominal", "standard", 0, False),
    ("Frozen return · R1 gravity and wind", "standard", 1, False),
    ("Frozen return · R2 turbulence", "standard", 2, False),
    ("Frozen return · R3 thruster fault", "standard", 3, False),
    ("Unseen gravity + crosswind", "composition", 3, False),
)


def collect():
    scenes = []
    for title, source, regime, fault in SCENES:
        tiles = []
        for family in NAMES:
            try:
                if source == "nominal":
                    model, _ = load("lunar", family, 1, 0)
                    curve = None
                else:
                    model, curve = load_tour(family, 1, 0, source)
            except FileNotFoundError:
                continue
            stats, frames = evaluate(
                "lunar", model, 0, regime=regime,
                suite=source if source != "nominal" else "standard",
                corrupt=fault, guarded=fault, curve=curve, episodes=1, trace=True
            )
            base = model.cost()["parameters"]
            if curve is not None:
                from v2_forward import PARAMETERS
                base += PARAMETERS * sum(p is not None for p in curve.predictors)
            tiles.append(dict(name=family, parameters=base, final=round(stats["mean"], 2), rows=frames))
        if len(tiles) == 4:
            scenes.append(dict(title=title, tiles=tiles, seed=90_000_000))
    return scenes


def packed(scenes, stride):
    return [{**scene, "tiles": [{**tile, "rows": tile["rows"][::stride] + (
        tile["rows"][-1:] if (len(tile["rows"]) - 1) % stride else []
    )} for tile in scene["tiles"]]} for scene in scenes]


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>OmniTopo paired flight replay</title>
<style>
:root{color-scheme:dark;font:15px system-ui;background:#0a111d;color:#dbe7fa}
body{max-width:1100px;margin:24px auto;padding:0 16px}h1{font-size:24px;margin:0 0 12px}
p{color:#a0b3cb}select,button{font:inherit;padding:7px 9px;border:1px solid #465b76;border-radius:6px;background:#142234;color:inherit}
nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0}
input{flex:1;min-width:120px}canvas{width:100%;display:block;border:1px solid #334760;border-radius:8px}
</style>
<h1>OmniTopo paired flight replay</h1>
<p>Training seed 0 · evaluation seed 90,000,000 · simulator telemetry on a schematic pad</p>
<nav><label>Scene <select id="scene"></select></label><button id="play">Pause</button>
<label for="time">Time</label><input id="time" type="range" min="0" value="0"><output id="step"></output></nav>
<canvas id="canvas" width="1080" height="620" aria-label="Four simultaneous policy trajectories"></canvas>
<script>
const scenes=__DATA__, names=__NAMES__, colors=__COLORS__;
const scene=document.getElementById("scene"), time=document.getElementById("time"), play=document.getElementById("play");
const ctx=document.getElementById("canvas").getContext("2d");
let playing=true, index=0, tick=0, last=0;
scenes.forEach((s,i)=>scene.add(new Option(s.title,i)));
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
function text(s,x,y,color="#dbe7fa",font="16px system-ui"){ctx.fillStyle=color;ctx.font=font;ctx.fillText(s,x,y)}
function tile(data,i,step){
 const c=colors[i], dx=(i%2)*540, dy=Math.floor(i/2)*310, rows=data.rows;
 const r=rows[Math.min(step,rows.length-1)], x=dx+270+clamp(r[0],-1.15,1.15)*175;
 const y=dy+240-clamp(r[1],-.05,1.3)*135;
 ctx.fillStyle="#142234";ctx.fillRect(dx+5,dy+5,530,300);
 ctx.strokeStyle="#2c405a";ctx.beginPath();ctx.moveTo(dx+28,dy+242);ctx.lineTo(dx+512,dy+242);ctx.stroke();
 ctx.fillStyle="#526e8d";ctx.fillRect(dx+235,dy+240,70,4);
 ctx.strokeStyle=c;ctx.globalAlpha=.45;ctx.beginPath();
 const end=Math.min(step,rows.length-1);
 for(let j=Math.max(0,end-32);j<=end;j++){
   const q=rows[j], xx=dx+270+clamp(q[0],-1.15,1.15)*175, yy=dy+240-clamp(q[1],-.05,1.3)*135;
   if(j===Math.max(0,end-32))ctx.moveTo(xx,yy);else ctx.lineTo(xx,yy);
 }
 ctx.stroke();ctx.globalAlpha=1;
 ctx.save();ctx.translate(x,y);ctx.rotate(-r[4]);
 ctx.fillStyle=c;ctx.beginPath();ctx.moveTo(0,-12);ctx.lineTo(10,7);ctx.lineTo(-10,7);ctx.closePath();ctx.fill();
 if(r[8]){ctx.fillStyle="#f5ae5d";ctx.beginPath();
 const off=r[8]===1?12:r[8]===3?-12:0;ctx.moveTo(off,6);ctx.lineTo(off+3,17);
 ctx.lineTo(off-3,17);ctx.fill();}ctx.restore();
 text(names[i],dx+20,dy+34,c,"600 20px system-ui");
 text(data.parameters.toLocaleString()+" params · "+r[10],dx+20,dy+58,"#a0b3cb");
 text("Return "+r[9].toFixed(1),dx+20,dy+274);
 if(r[11].length) text(r[11].map((v,b)=>"α"+(b+1)+" "+v.toFixed(2)).join("  "),dx+210,dy+274,c,"15px monospace");
}
function draw(){
 const active=scenes[index];ctx.clearRect(0,0,1080,620);
 active.tiles.forEach((tileData,i)=>tile(tileData,i,tick));
 time.value=tick;document.getElementById("step").value="Frame "+(tick+1)+"/"+(+time.max+1);
}
function reset(){tick=0;time.max=Math.max(...scenes[index].tiles.map(t=>t.rows.length))-1;draw()}
scene.onchange=()=>{index=+scene.value;reset()};
time.oninput=()=>{tick=+time.value;draw()};
play.onclick=()=>{playing=!playing;play.textContent=playing?"Pause":"Play"};
function animate(ms){
 if(playing&&ms-last>65){tick=(tick+1)%(+time.max+1);draw();last=ms}
 requestAnimationFrame(animate)
}
reset();requestAnimationFrame(animate)
</script></html>
"""


def render_gif(scenes, path, stride, size):
    width, height = size
    text = ImageFont.load_default()
    frames, durations = [], []
    for scene in scenes:
        end = max(len(t["rows"]) for t in scene["tiles"])
        for frame in [*range(0, end - 1, stride), end - 1]:
            image = Image.new("RGB", size, "#0a111d")
            draw = ImageDraw.Draw(image)
            draw.text((8, 5), scene["title"].replace("·", "-"), fill="#f0f5fe", font=text)
            for i, tile in enumerate(scene["tiles"]):
                rows = tile["rows"]
                r = rows[min(frame, len(rows)-1)]
                tw, th = width // 2, (height - 20) // 2
                left, top = (i % 2) * tw, 20 + (i // 2) * th
                color = COLORS[i]
                draw.rectangle((left+3, top+2, left+tw-4, top+th-3), fill="#142234")
                ground = top + th - 37
                cx = left + tw / 2
                x = cx + max(-1.15, min(1.15, r[0])) * tw * .32
                y = ground - max(-.05, min(1.3, r[1])) * (th - 75) * .65
                draw.line((left+15, ground, left+tw-15, ground), fill="#334760")
                draw.line((cx-18, ground, cx+18, ground), fill="#879ebc", width=2)
                draw.polygon(((x, y-6), (x+6, y+5), (x-6, y+5)), fill=color)
                if r[8]:
                    draw.line((x, y+5, x+(r[8]-2)*4, y+11), width=3, fill="#e9ad5c")
                draw.text((left+10, top+8), LABELS[i], fill=color, font=text)
                draw.text((left+10, top+23), f"{tile['parameters']:,} params | {r[10]}", fill="#a0b3cb", font=text)
                draw.text((left+10, ground+6), f"R {r[9]:+.1f}", fill="#e6effe", font=text)
                if r[11]:
                    weights = "  ".join(f"a{b+1} {v:.2f}" for b,v in enumerate(r[11]))
                    draw.text((left+10, ground+20), weights, fill=color, font=text)
            frames.append(image.quantize(32))
            durations.append(490 if frame == end-1 else 95)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


def main():
    configure()
    scenes = collect()
    if not scenes:
        raise RuntimeError("No replay scene has all four checkpoints")
    html = HERE / "omnitopo_replay.html"
    gif = HERE / "omnitopo_splitscreen.gif"
    for stride in (3, 5, 7, 10):
        data = json.dumps(packed(scenes, stride), separators=(",", ":"))
        output = HTML.replace("__DATA__", data).replace("__NAMES__", json.dumps(LABELS)).replace(
            "__COLORS__", json.dumps(COLORS)
        )
        html.write_text(output, encoding="utf8")
        if html.stat().st_size < 1_500_000:
            break
    for stride, size in ((10,(680,400)), (16,(600,350)), (24,(520,320)), (40,(480,300))):
        render_gif(scenes, gif, stride, size)
        if gif.stat().st_size < 1_200_000:
            break
    assert gif.stat().st_size < 1_200_000 and html.stat().st_size < 1_500_000
    from public_benchmark import write_json
    write_json(HERE / "replay_manifest.json", dict(
        seed=90_000_000, training_seed=0,
        scenes=[dict(title=s["title"], tiles=[{k: v for k,v in t.items() if k != "rows"}
                                             for t in s["tiles"]]) for s in scenes],
        composite_trace=scenes[-1]["tiles"][0]["rows"][::3] if scenes[-1]["title"].startswith("Unseen") else [],
        bytes={p.name:p.stat().st_size for p in (gif, html)}
    ))
    print(f"Wrote {len(scenes)}/{len(SCENES)} replay scenes", flush=True)


if __name__ == "__main__":
    main()
