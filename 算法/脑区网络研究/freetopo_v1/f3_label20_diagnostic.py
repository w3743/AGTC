"""Replay F3 with one labeled query per five-query block."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from regression import FLAGS, OLD, ROOT, RUNS, digest, inputs, load, local_environment, save, summarize_lifetime


def replace_once(text, original, updated):
    if text.count(original) != 1:
        raise RuntimeError(f"Expected one occurrence of diagnostic input {original!r}")
    return text.replace(original, updated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Local, digest-matched Adv stage-0 checkpoints")
    reference = parser.parse_args().baseline.resolve()
    env = local_environment()
    checkpoints = inputs(reference)

    adv_source = OLD / "edge_adversarial_v1_bench.cpp"
    native_source = ROOT / "freetopo_v1_bench.cpp"
    details = RUNS / "f3_label20_details.json"
    with TemporaryDirectory(prefix="f3_label20_", dir=RUNS) as work:
        root = Path(work)
        adv = root / adv_source.name
        adv.write_text(replace_once(adv_source.read_text(), "label.select(2, label_rng)", "label.select(5, label_rng)"))
        candidate = root / native_source.name
        candidate_text = replace_once(native_source.read_text(), "../edge_adversarial_v1_bench.cpp", adv.name)
        candidate_text = replace_once(candidate_text, "tier = 1; tier <= 3", "tier = 3; tier <= 3")
        candidate.write_text(candidate_text)
        exe = root / "f3_label20_bench"
        subprocess.run(("g++", *FLAGS, "-I", ROOT, "-I", OLD, candidate, "-o", exe), check=True)
        subprocess.run((exe, "lifetime", RUNS, reference, details), check=True)
        save(RUNS / "f3_label20_summary.json", {
            "protocol": "Adv F3 with one labeled query per randomized block of five queries",
            "environment": env,
            "flags": FLAGS,
            "executable_sha256": digest(exe),
            "source_sha256": {str(p): digest(p) for p in (adv_source, native_source, ROOT / "freetopo_v1_runtime.hpp")},
            "diagnostic_source_sha256": {p.name: digest(p) for p in (adv, candidate)},
            "inputs_sha256": checkpoints,
            "details_sha256": digest(details),
            "adv_lifetime": summarize_lifetime(load(details)),
        })


if __name__ == "__main__":
    main()
