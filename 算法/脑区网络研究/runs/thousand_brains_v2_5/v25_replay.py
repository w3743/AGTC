"""Build an offline, six-scene replay from paired simulator observations."""

import io
import json

from PIL import Image

import public_benchmark as public
from clean_evaluate import load_policy
from clean_run import configure
from clean_tour import Evaluator as BaselineEvaluator
from public_benchmark_tour import load_tour as baseline_tour
from v2_eval import Evaluator as V2Evaluator
from v2_evaluate import MAMBA, TRANSFORMER, guard
from v2_replay import GIF_CAP, HTML, HTML_CAP, TITLES, render
from v2_run import V2 as ARCHIVE_V2, load as load_v2
from v2_tour import load_tour as tour_v2
from v25_eval import Evaluator, flight
from v25_run import HERE, V2, case_path, load, read, sha
from v25_tour import load_tour


FAMILIES = (V2, ARCHIVE_V2, TRANSFORMER, MAMBA)
SEED = 0
ENV_SEED = 90_000_000


def models(family):
    if family == V2:
        nominal, _ = load("lunar", SEED)
        tour, curve = load_tour(SEED)
        return nominal, tour, curve, Evaluator
    if family == ARCHIVE_V2:
        nominal, _ = load_v2("lunar", SEED)
        tour, curve = tour_v2(SEED)
        return nominal, tour, curve, V2Evaluator
    nominal = load_policy("lunar", SEED, family)
    tour, curve = baseline_tour(family, SEED)
    return nominal, tour, curve, BaselineEvaluator


def capture():
    archive = read(HERE.parent / "thousand_brains_v2" / "benchmark_summary.json")
    scenes = [[] for _ in TITLES]
    manifest = []
    for family in FAMILIES:
        nominal, tour, curve, evaluator = models(family)
        if family == V2:
            dest = case_path("lunar", SEED)
            trial = read(dest / "evaluation.json")
            returned = read(dest / "tour.json")["returned"]
        else:
            trial = archive["tasks"]["lunar"][family][SEED]
            saved_tour = archive["tours"][family][SEED]
            returned = saved_tour["returned"]
            dest = (public.path_for("lunar", family, SEED) if family != ARCHIVE_V2 else
                    case_path("lunar", SEED).parents[1] / "thousand_brains_v2" / f"lunar-{family}-s{SEED}")
            assert sha(dest / "tour.pt") == saved_tour["checkpoint_sha256"]
        assert sha(dest / "checkpoint.pt") == trial["checkpoint_sha256"]
        for i, title in enumerate(TITLES):
            guarded = i == 1 or (i == 0 and family == V2)
            sensor = guard("lunar") if guarded else None
            policy = nominal if i < 2 else tour
            runner = evaluator(policy, curve if i >= 2 else None, guard=sensor)
            reference = trial["guard_fault" if i == 1 else "guard_nominal" if guarded else "nominal"] if i < 2 else returned[i - 2]
            result, frames = flight(policy, SEED, max(0, i - 2), evaluator=runner, corrupt=i == 1, trace=True)
            assert result["seeds"] == reference["seeds"] and result["seeds"][0] == ENV_SEED
            biggest = max(abs(x - y) for x, y in zip(result["returns"], reference["returns"]))
            assert biggest < 1e-8, (family, title, biggest)
            for frame in frames:
                frame[12] = {k: v for k, v in frame[12].items()
                             if k in ("bank", "guarded_channels", "changed", "action_focus")}
            label = f"{family} + Guard" if guarded else family
            scenes[i].append(dict(label=label, frames=frames, result=result["returns"][0]))
            manifest.append(dict(family=family, scene=title, guarded=guarded, frames=len(frames),
                                 return_=result["returns"][0], all_episode_max_error=biggest))
            print(f"{title} · {label} · {len(frames)} ticks · {result['returns'][0]:+.2f}", flush=True)
    return scenes, manifest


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
        out = io.BytesIO()
        frames[0].save(out, format="GIF", save_all=True, append_images=frames[1:],
                       duration=delays, loop=0, optimize=True)
        if out.tell() < GIF_CAP:
            (HERE / "tbnet_v2_5_splitscreen.gif").write_bytes(out.getvalue())
            return dict(bytes=out.tell(), stride=stride, frames=len(frames))
    raise RuntimeError("GIF exceeds byte cap")


def html(scenes):
    # Keep the coordinates and telemetry used by the canvas at every tick.
    compact = [[{**track, "frames": [[round(f[0], 4), round(f[1], 4), round(f[4], 4),
                                      f[8], f[10], f[11], f[12]] for f in track["frames"]]}
                for track in scene] for scene in scenes]
    payload = json.dumps(dict(scenes=compact, titles=TITLES), ensure_ascii=False, allow_nan=False,
                         separators=(",", ":"))
    template = HTML.replace("TBNet-v2 flight replay", "TBNet-v2.5 flight replay")
    template = template.replace('(fixed!==undefined?" · repaired "+fixed:"");',
                                '(fixed!==undefined?" · repaired "+fixed:"")+'
                                '(hud.action_focus>=0?" · residual action "+hud.action_focus:"");')
    for full, compact_index in ((4, 2), (8, 3), (10, 4), (11, 5), (12, 6)):
        template = template.replace(f"f[{full}]", f"frame[{compact_index}]")
    template = template.replace("frame[", "f[")
    output = template.replace("__DATA__", payload).encode("utf-8")
    assert len(output) < HTML_CAP, len(output)
    (HERE / "thousand_brains_v2_5_replay.html").write_bytes(output)
    return dict(bytes=len(output), scenes=len(scenes), policies=len(FAMILIES))


def main():
    configure()
    scenes, scores = capture()
    public.write_json(HERE / "replay_manifest.json", dict(seed=SEED, episode_seed=ENV_SEED, scores=scores,
                      gif=gif(scenes), html=html(scenes)))


if __name__ == "__main__":
    main()
