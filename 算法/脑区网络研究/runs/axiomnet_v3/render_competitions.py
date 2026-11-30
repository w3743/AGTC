"""Replay trained checkpoints and encode the four-way competitions headlessly."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from html import escape
import os

os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from lunar_fair_baselines import AXIOM, BASELINES, SEEDS, SUMMARY, LunarPolicy, aggregate
from protocol_v3 import CACHE, HERE, LUNAR, ROOT, configuration, digest, make_model, read
import control
from rl import RunningMeanStd
import task_models as public


FPS = 30
HOLD = 45
SIZE = (960, 760)
OUT = HERE / "videos"
WORK = CACHE / "competition_render"
PUBLIC_CELLS = ROOT / ".cache" / "axiomnet_public_suite_v1" / "cells" / "full"
FONT_DIR = "/usr/share/fonts/truetype/dejavu"
INK, SUBTLE, PAPER = "#f3f6ff", "#b0bed0", "#0a101a"
NAMES = {AXIOM: "AxiomNet v3", "GRU": "GRU", "CausalTransformer": "CausalTransformer (RoPE)",
         "MambaSSM": "MambaSSM (2x)"}
ACCENTS = {AXIOM: "#74e4ec", "GRU": "#aff093", "CausalTransformer": "#f7c987", "MambaSSM": "#c5a9ff"}
ROUNDS = {
    "clean": "Clean 3D physics",
    "velocity_dropout": "25% joint-velocity dropout",
    "nominal": "Nominal clean landing",
    "heavy_wind": "Gravity −12.2  /  Wind power 20",
    "sensor_faults": "Sensor faults  /  25% drop · ±5 spikes · 8-step freeze",
}
TASKS = {
    "hopper": ("Hopper-v5", ("clean", "velocity_dropout")),
    "walker2d": ("Walker2d-v5", ("clean", "velocity_dropout")),
    "lunarlander": (LUNAR, ("nominal", "heavy_wind", "sensor_faults")),
}


def sources(name, family, regimes):
    if name == LUNAR:
        return read(SUMMARY)["models"][family]
    axiom = family == AXIOM
    paths = [(CACHE / "cells" / name / family / "full" / f"s{seed}-0.0003"
              if axiom else PUBLIC_CELLS / name / family / f"s{seed}") for seed in SEEDS]
    rows = [read(path / ("result.json" if axiom else "summary.json")) for path in paths]
    if len({(row["width"], row["parameters"]) for row in rows}) != 1:
        raise ValueError(f"Architecture mismatch across seeds for {name} {family}")
    return dict(width=rows[0]["width"], parameters=rows[0]["parameters"],
                checkpoints=[dict(training_seed=seed, path=(path / "resume.pt").relative_to(ROOT).as_posix())
                             for seed, path in zip(SEEDS, paths, strict=True)],
                regimes={regime: aggregate([row["test"][regime]["return"] for row in rows]) for regime in regimes})


def select_policy(name, family, regimes):
    spec = sources(name, family, regimes)
    selection = spec["regimes"][regimes[0]]
    seed = min(SEEDS, key=lambda s: (abs(selection["seed_means"][s] - selection["mean"]), s))
    reference = spec["checkpoints"][seed]
    path = ROOT / reference["path"]
    sha = digest(path)
    if reference.get("sha256", sha) != sha:
        raise ValueError(f"Checkpoint digest mismatch in {path}")
    lunar = name == LUNAR
    if family == AXIOM:
        width, inner, _ = configuration(name, family)
        model = make_model(name, family, width, inner)
    elif lunar:
        model = LunarPolicy(family, spec["width"])
    else:
        model = public.make_model(public.TASKS[name], family, spec["width"])
    if sum(p.numel() for p in model.parameters()) != spec["parameters"]:
        raise ValueError(f"Checkpoint model count differs for {name} {family}")
    # These are locally generated training artifacts. MuJoCo saves NumPy state.
    ck = torch.load(path, map_location="cpu", weights_only=lunar)
    model.load_state_dict(ck["weights" if lunar else "model"], strict=True)
    scale = None
    if not lunar:
        scale = RunningMeanStd()
        scale.load(ck["rollout"]["scale"])
    receipt = dict(reference, sha256=sha, family=family, label=NAMES[family], parameters=spec["parameters"],
                   width=spec["width"], selection_regime=regimes[0],
                   regimes={key: spec["regimes"][key] for key in regimes})
    return model.eval(), scale, receipt


@dataclass
class Pane:
    model: torch.nn.Module
    scale: RunningMeanStd | None
    receipt: dict
    mean: float
    env: object
    observation: np.ndarray
    state: tuple | None
    fault: tuple
    frame: Image.Image | None = None
    score: float = 0.
    steps: int = 0
    status: str = "RUNNING"
    fault_steps: int = 0
    terminal_reward: float | None = None


def begin(name, regime, seed, policies):
    lunar = name == LUNAR
    panes = []
    secondary_rng = np.random.default_rng(seed + (131071 if lunar else 800000))
    cap = 1000 if lunar else 500
    # Session lane 0 from the published evaluation. Draw all 32 lanes for each
    # MuJoCo step to preserve the published fault schedule for episode index 0.
    shared = (secondary_rng.random(1601, dtype=np.float32) if lunar else
              secondary_rng.random((cap, 32))[:, 0] < .25)
    for model, scale, receipt in policies:
        if lunar:
            env = control.Arena("lunar", regime, render=True)
            observation, fault, _ = env.reset(seed)
            state = model.initial(1, "cpu")
        else:
            env = gym.make(name, render_mode="rgb_array", width=462, height=258)
            observation, _ = env.reset(seed=seed)
            fault, state = (), None
            layout = env.unwrapped.observation_structure
            if layout["qpos"] + layout["qvel"] != observation.size or layout["qvel"] != env.action_space.shape[0] + 3:
                raise ValueError(f"Unexpected joint velocity layout in {name}")
        panes.append(Pane(model, scale, receipt, receipt["regimes"][regime]["mean"],
                          env, observation, state, tuple(fault)))
    return panes, shared, cap


def advance(pane, regime, shared, cap, lunar):
    reset = torch.tensor([[pane.steps == 0]])
    if lunar:
        x = torch.from_numpy(pane.observation[None, None])
        logits, _, pane.state, _ = pane.model(x, reset, pane.state)
        probs = logits[0, 0].softmax(-1).numpy()
        action = min(int((shared[pane.steps] > probs.cumsum()).sum()), probs.size - 1)
        active = tuple(label for label, firing in zip(("DROP", "SPIKE", "FREEZE"), pane.fault, strict=True) if firing)
        (pane.observation, pane.fault, _), reward, term, trunc, _ = pane.env.step(action)
        env = pane.env.env
    else:
        z = pane.scale.observation(pane.observation)
        drop = regime == "velocity_dropout" and bool(shared[pane.steps])
        if drop:
            z[-pane.env.action_space.shape[0]:] = 0.
        active = ("VEL DROP",) if drop else ()
        logits, _, pane.state = pane.model(torch.from_numpy(z[None, None]), pane.state, reset, cache=True)
        action = np.clip(logits[0, 0].numpy(), pane.env.action_space.low, pane.env.action_space.high)
        pane.observation, reward, term, trunc, _ = pane.env.step(action)
        env = pane.env
    pane.frame = Image.fromarray(env.render())
    pane.steps += 1
    pane.score += float(reward)
    pane.fault_steps += bool(active)
    if term:
        pane.terminal_reward = float(reward)
        pane.status = ("LANDED" if reward == 100. else "CRASHED") if lunar else "DONE"
    elif trunc or pane.steps == cap:
        pane.status = "TIME LIMIT" if trunc else "STEP CAP"
    return active


@lru_cache
def font(size, bold=False):
    return ImageFont.truetype(f"{FONT_DIR}/DejaVuSans{'-Bold' if bold else ''}.ttf", size)


def label(draw, xy, value, size=15, color=INK, bold=False, anchor="lt"):
    draw.text(xy, value, font=font(size, bold), fill=color, anchor=anchor)


def frame(name, regime, number, total, episode_seed, panes, active, summary=False):
    image = Image.new("RGB", SIZE, PAPER)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, 959, 60), fill="#131f31")
    label(d, (17, 9), name, 25, bold=True)
    label(d, (17, 39), ROUNDS[regime], 15, SUBTLE)
    label(d, (943, 13), f"ROUND {number} / {total}", 17, "#74e4ec", True, "rt")
    label(d, (943, 39), f"Paired episode seed {episode_seed:,}", 14, SUBTLE, anchor="rt")
    ranking = sorted(range(4), key=lambda i: (-panes[i].score, i))
    for i, pane in enumerate(panes):
        x, y = 12 + (i % 2) * 472, 68 + (i // 2) * 342
        color = ACCENTS[pane.receipt["family"]]
        d.rectangle((x, y, x + 463, y + 333), fill="#131f31", outline="#2b3a50")
        d.rectangle((x, y, x + 3, y + 72), fill=color)
        label(d, (x + 13, y + 9), pane.receipt["label"], 20, color, True)
        label(d, (x + 449, y + 12), f"S{pane.receipt['training_seed']}", 14, SUBTLE, anchor="rt")
        label(d, (x + 13, y + 35), f"3-seed mean  {pane.mean:,.2f}", 15, SUBTLE)
        label(d, (x + 449, y + 34), f"Episode  {pane.score:,.2f}", 17, bold=True, anchor="rt")
        state_color = {"CRASHED": "#ff9f9f", "LANDED": "#aff093"}.get(pane.status, SUBTLE)
        label(d, (x + 13, y + 55), f"Step {pane.steps:>4}   ·   {pane.status}", 13, state_color)
        if active[i] and not summary:
            fault = " / ".join(active[i])
            right, top = x + 449, y + 52
            width = int(d.textlength(fault, font=font(12, True))) + 14
            d.rounded_rectangle((right - width, top, right, top + 18), radius=4, fill="#a52736")
            label(d, (right - 7, top + 3), fault, 12, "#fff3f4", True, "rt")
        if summary:
            d.rectangle((x + 1, y + 74, x + 462, y + 332), fill="#101928")
            label(d, (x + 23, y + 97), f"ROUND RESULT   /   #{ranking.index(i) + 1}", 15, color, True)
            label(d, (x + 21, y + 133), f"{pane.score:,.2f}", 53, bold=True)
            label(d, (x + 23, y + 208), "Final episode return", 17, SUBTLE)
            label(d, (x + 23, y + 247), f"{pane.status}   ·   {pane.steps} steps", 16, state_color)
        else:
            if pane.frame.size != (462, 258):
                scene = pane.frame.copy()
                scene.thumbnail((462, 258), Image.Resampling.LANCZOS)
                d.rectangle((x + 1, y + 74, x + 462, y + 331), fill="#000000")
            else:
                scene = pane.frame
            image.paste(scene, (x + 1 + (462 - scene.width) // 2, y + 74 + (258 - scene.height) // 2))
    return np.asarray(image)


@torch.inference_mode()
def render(key):
    name, regimes = TASKS[key]
    lunar = name == LUNAR
    episode_seed = 90_000_000 if lunar else 500_000
    policies = [select_policy(name, family, regimes) for family in (AXIOM, *BASELINES)]
    filename = f"{key}_competition.mp4"
    path = WORK / filename
    records, offset = [], 0
    with imageio.get_writer(path, format="FFMPEG", fps=FPS, codec="libx264", pixelformat="yuv420p",
                            quality=None, macro_block_size=8,
                            output_params=["-preset", "veryfast", "-crf", "18", "-movflags", "+faststart",
                                           "-threads", "2"]) as writer:
        for number, regime in enumerate(regimes, 1):
            panes, shared, cap = begin(name, regime, episode_seed, policies)
            preview_frame, replay_frames = None, 0
            preview_after = 90 if lunar else 10
            try:
                while any(pane.status == "RUNNING" for pane in panes):
                    active = [advance(pane, regime, shared, cap, lunar) if pane.status == "RUNNING" else ()
                              for pane in panes]
                    writer.append_data(frame(name, regime, number, len(regimes), episode_seed, panes, active))
                    if number == len(regimes) and preview_frame is None and replay_frames >= preview_after and any(active):
                        preview_frame = offset + replay_frames
                    replay_frames += 1
                end_frame = frame(name, regime, number, len(regimes), episode_seed, panes, [()] * 4, summary=True)
                for _ in range(HOLD):
                    writer.append_data(end_frame)
            finally:
                for pane in panes:
                    pane.env.close()
            scores = [dict(family=pane.receipt["family"], episode_return=pane.score,
                           episode_return_hud=f"{pane.score:,.2f}", three_seed_mean=pane.mean,
                           three_seed_mean_hud=f"{pane.mean:,.2f}", steps=pane.steps, status=pane.status,
                           active_fault_steps=pane.fault_steps, terminal_reward=pane.terminal_reward)
                      for pane in panes]
            records.append(dict(round=number, regime=regime, title=ROUNDS[regime], episode_seed=episode_seed,
                                paired_episode_index=0, paired_episode_seed_group=0,
                                first_frame=offset, replay_frames=replay_frames, scoreboard_frames=HOLD,
                                preview_frame=preview_frame if preview_frame is not None else offset + replay_frames // 2,
                                step_cap=cap, scores=scores))
            offset += replay_frames + HOLD
            print(f"{name} round {number} · {replay_frames} frames · {[s['episode_return_hud'] for s in scores]}",
                  flush=True)
    video = dict(task=name, file=filename, fps=FPS, width=SIZE[0], height=SIZE[1], frames=offset,
                 duration_seconds=offset / FPS, bytes=path.stat().st_size, sha256=digest(path),
                 physics_seed=episode_seed, models=[receipt for _, _, receipt in policies], rounds=records)
    verify(path, video, save_preview=True)
    path.replace(OUT / filename)
    control.cache_write(WORK / f"{key}.json", video)


def verify(path, video, save_preview=False):
    with imageio.get_reader(path, "FFMPEG") as reader:
        info = reader.get_meta_data()
        if (reader.count_frames() != video["frames"] or tuple(info["size"]) != SIZE
                or info["fps"] != FPS or info["codec"] != "h264" or "yuv420p" not in info["pix_fmt"]
                or path.stat().st_size != video["bytes"] or path.stat().st_size == 0):
            raise ValueError(f"Unexpected encoding in {path}")
        probe = reader.get_data(video["rounds"][-1]["preview_frame"])
        final = reader.get_data(video["frames"] - 1)
        if probe.shape != (SIZE[1], SIZE[0], 3) or final.shape != probe.shape or np.std(probe) < 5:
            raise ValueError(f"Invalid frames in {path}")
        if save_preview:
            Image.fromarray(probe).save(WORK / f"{path.stem}.png")
            Image.fromarray(final).save(WORK / f"{path.stem}_scoreboard.png")


def gallery(videos):
    style = """*{box-sizing:border-box}body{margin:0;background:#0a101a;color:#f3f6ff;font:15px/1.55 system-ui}
main{max-width:1750px;margin:auto;padding:clamp(16px,3vw,48px)}h1{font-size:clamp(28px,4vw,51px);margin:0}
header p,p.meta{color:#b0bed0}header{margin-bottom:26px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
article{min-width:0;background:#131f31;border:1px solid #2b3a50;border-radius:12px;overflow:hidden}
h2{font-size:22px;margin:0}h3{font-size:15px;margin:18px 0 5px}video{width:100%;display:block;background:#000;aspect-ratio:960/760}
.card{padding:16px}.meta{font-size:13px;margin:.35rem 0 0}table{border-collapse:collapse;width:100%;font-size:12px}
td,th{padding:5px 3px;text-align:right;border-bottom:1px solid #2b3a50;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left;overflow-wrap:anywhere}a{color:#74e4ec}
@media(max-width:920px){.grid{grid-template-columns:1fr}}"""
    cards = []
    for video in videos:
        tables = []
        for round_ in video["rounds"]:
            rows = []
            for model, score in zip(video["models"], round_["scores"], strict=True):
                rows.append(f'<tr><th scope="row" style="color:{ACCENTS[model["family"]]}">{escape(model["label"])}</th>'
                            f'<td>{model["training_seed"]}</td>'
                            f'<td title="{score["three_seed_mean"]}">{score["three_seed_mean_hud"]}</td>'
                            f'<td title="{score["episode_return"]}">{score["episode_return_hud"]}</td>'
                            f'<td>{score["status"]}</td></tr>')
            replay_at = round_["first_frame"] / FPS
            tables.append(f'<h3>{round_["round"]}. {escape(round_["title"])}</h3>'
                          f'<p class="meta">Round starts at {replay_at:.2f} s</p>'
                          '<table><thead><tr><th>Model</th><th>Seed</th><th>3-seed mean</th>'
                          '<th>Episode</th><th>Status</th></tr></thead><tbody>'
                          + "".join(rows) + "</tbody></table>")
        cards.append(f'<article><video controls playsinline preload="metadata" src="{video["file"]}" '
                     f'aria-label="{video["task"]} competition"></video><div class="card">'
                     f'<h2>{video["task"]}</h2><p class="meta">Paired episode seed {video["physics_seed"]:,} '
                     f'· {video["duration_seconds"]:.2f} s · <a href="{video["file"]}">MP4</a></p>'
                     + "".join(tables) + "</div></article>")
    return ("<!doctype html><html lang='en'><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>AxiomNet competition replays</title><style>{style}</style>"
            "<main><header><h1>AxiomNet competition replays</h1>"
            "<p>Four saved policies share a fixed held-out episode seed in every round. Each family uses the "
            "training seed closest to its three-seed clean or nominal mean. Scorecards show the benchmark "
            "mean for the round’s regime and the return in this CPU replay.</p>"
            "<p>MuJoCo replays stop at 500 steps. LunarLander runs to termination or its 1,000-step limit. "
            "Offline PyTorch on N1X. RK3588 C++20 and real-board validation remain pending.</p>"
            "<p><a href='video_manifest.json'>Checkpoints, exact returns and frame counts</a></p></header>"
            f"<section class='grid' aria-label='Competition videos'>{''.join(cards)}</section></main></html>\n")


def publish():
    videos = [read(WORK / f"{key}.json") for key in TASKS]
    settings = {
        "clean": dict(velocity_dropout_probability=0.),
        "velocity_dropout": dict(velocity_dropout_probability=.25),
        "nominal": dict(gravity=-10., wind_power=0., turbulence_power=0.),
        "heavy_wind": dict(gravity=-12.2, wind_power=20., turbulence_power=0.),
        "sensor_faults": dict(gravity=-10., wind_power=0., turbulence_power=0., dropout_probability=.25,
                              spike_probability=.05, spike_amplitude=5., freeze_steps=8,
                              freeze_start_probability=.03, fault_channels=list(range(6))),
    }
    preview = Image.new("RGB", (1440, 406), PAPER)
    draw = ImageDraw.Draw(preview)
    for i, video in enumerate(videos):
        for round_ in video["rounds"]:
            round_["settings"] = settings[round_["regime"]]
        path = OUT / video["file"]
        verify(path, video)
        if digest(path) != video["sha256"]:
            raise ValueError(f"Digest mismatch in {path}")
        with Image.open(WORK / f"{path.stem}.png") as image:
            preview.paste(image.resize((480, 380), Image.Resampling.LANCZOS), (480 * i, 26))
        label(draw, (480 * i + 10, 5), video["task"] + "   /   Fault round", 14, bold=True)
    preview.save(OUT / "video_preview_sheet.png", optimize=True)
    control.cache_write(OUT / "video_manifest.json", dict(
        selection="Minimum absolute deviation from the three-seed mean on clean (MuJoCo) or nominal (LunarLander); "
                  "lower seed breaks ties. Same training checkpoint across rounds.",
        episodes="Paired held-out seed group 0, episode index 0 across every model; framed at one action per frame.",
        inference="CPU, float32, checkpoint evaluation mode. MuJoCo uses clipped deterministic means and saved "
                  "observation normalization. LunarLander uses the published shared inverse-CDF RNG.",
        faults="MuJoCo masks the last action_dim normalized channels on 25% of steps. LunarLander runs the "
               "stock held-out fault injector on six channels (25% drop, 5% spike at ±5, eight-step freezes). "
               "Badges report the observation used for the displayed action.",
        video=dict(codec="H.264", pixel_format="yuv420p", fps=FPS, scoreboard_seconds=HOLD / FPS),
        scope="Offline PyTorch on N1X. RK3588 C++20 runtime and real-board validation pending.", videos=videos))
    (OUT / "competition_gallery.html").write_text(gallery(videos), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*TASKS, "publish"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if args.task == "publish":
        publish()
    else:
        render(args.task)


if __name__ == "__main__":
    main()
