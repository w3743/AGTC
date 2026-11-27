"""Run native lifetime trials, frozen OOD holdouts and topology interventions."""
import json

from edge_scale_v1_gate import RUN, run


def evaluate():
    if not (RUN / "training.json").exists():
        raise RuntimeError("complete all three serial training seeds first")
    lifetime, ood, lesions, rewires, benchmarks = [], [], [], [], []
    for seed in range(3):
        for kind in range(5):
            weights = RUN / f"stage0_s{seed}_m{kind}.bin"
            lifetime.append(json.loads(run("lifetime", weights, seed)))
            for fault in range(4):
                ood.append(json.loads(run("ood", weights, seed, fault, 0, 0)))
            if kind == 0:
                for fault in (0, 1):
                    for lesion in (1, 2):
                        lesions.append(json.loads(run("ood", weights, seed, fault, lesion, 0)))
                    for draw in range(12):
                        rewires.append(json.loads(run("ood", weights, seed, fault, 3, draw)))
            raw = RUN / f"timing_x86_s{seed}_m{kind}.ns"
            benchmarks.append(json.loads(run("bench", weights, raw, seed, 3)))
            print(f"NATIVE COMPLETE seed={seed} model={kind}", flush=True)
    outputs = {"lifetime": lifetime, "ood": ood, "lesions": lesions, "rewires": rewires, "x86": benchmarks}
    for name, value in outputs.items():
        (RUN / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")


if __name__ == "__main__":
    evaluate()
