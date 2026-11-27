"""Compare FreeTopo-RNN training and audit results across ablations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable, TypedDict


TRAINING_METRICS = (
    "reached_goal", "normal_reached_goal", "avoided_collision", "occluded_reach_rate",
    "low_bat_charge_rate", "survived_battery", "target_scanned_ratio",
    "parameter_count", "training_seconds",
)
ADAPTATION_METRICS = (
    "new_rule_recovery_before", "new_rule_recovery_after", "new_rule_recovery_gain",
    "old_skill_retention",
)
AUDIT_METRICS = (
    "specialization_index", "cfr_low_bat_charge_drop", "cfr_occluded_memory_drop",
    *ADAPTATION_METRICS, "native_cpp_p50_ms_per_step",
)

JsonObject = dict[str, Any]


class MetricStats(TypedDict):
    mean: float
    std: float
    n: int


class VariantResult(TypedDict):
    variant: str
    seed_count: int
    metrics: dict[str, MetricStats]


def read_json(path: Path) -> JsonObject:
    """Read a JSON object from a training or audit result."""
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def summarize(values: Iterable[object]) -> MetricStats | None:
    """Calculate population statistics for the available finite numbers."""
    numbers = [float(value) for value in values
               if type(value) in (int, float) and math.isfinite(value)]
    if numbers:
        return {"mean": mean(numbers), "std": pstdev(numbers), "n": len(numbers)}
    return None


def audit_rows(summary: JsonObject, model: str, seeds: set[str]) -> list[JsonObject]:
    """Extract representative audit results and matching per-seed adaptation rows."""
    lesions = summary.get("lesion_audit", {})
    cfr = summary.get("cfr_audit", {})
    probes = cfr.get(model, cfr).get("probes", {})
    native = summary.get("native_cpp", {})
    timing = native.get("groups", {}).get("d48", {}).get(model, native)
    representative = {
        "specialization_index": lesions.get(model, lesions).get(
            "specialization_index", summary.get("specialization_index")),
        "cfr_low_bat_charge_drop": probes.get("low_bat_charge", {}).get("drop"),
        "cfr_occluded_memory_drop": probes.get("occluded_memory", {}).get("drop"),
        "native_cpp_p50_ms_per_step": timing.get(
            "p50_ms_per_step", timing.get("median_ms_per_step")),
    }
    adaptation = summary.get("adaptation", {})
    if any(key in adaptation for key in ADAPTATION_METRICS):
        return [representative, adaptation]
    model_rows = {
        name: row for name, row in adaptation.items() if name.startswith(f"{model}_seed")
    }
    return [representative, *(row for name, row in model_rows.items() if not seeds or name in seeds)]


def summarize_variant(name: str, directory: Path, paths: Iterable[Path]) -> VariantResult:
    """Combine seed metadata and an optional audit summary for one variant."""
    metadata = [read_json(path) for path in paths]
    metrics: dict[str, MetricStats] = {}
    for key in TRAINING_METRICS:
        values = (meta.get("evaluation", {}).get(key, meta.get(key)) for meta in metadata)
        if (stats := summarize(values)) is not None:
            metrics[key] = stats

    summary_path = directory / "summary.json"
    if summary_path.is_file():
        model = metadata[0].get("model", "freetopo") if metadata else "freetopo"
        seeds = {f"{model}_seed{meta['seed']}" for meta in metadata if "seed" in meta}
        rows = audit_rows(read_json(summary_path), model, seeds)
        for key in AUDIT_METRICS:
            if (stats := summarize(row.get(key) for row in rows)) is not None:
                metrics[key] = stats
    return {"variant": name, "seed_count": len(metadata), "metrics": metrics}


def compare_ablations(base_dir: Path, ablation_dir: Path) -> list[VariantResult]:
    """Read the pilot baseline and each available ablation directory."""
    base_paths = sorted(base_dir.glob("freetopo_seed*/meta.json"))
    results = [summarize_variant("FreeTopo-RNN-Base", base_dir, base_paths)]
    if ablation_dir.is_dir():
        for directory in sorted(ablation_dir.iterdir()):
            if directory.is_dir():
                paths = sorted(directory.rglob("meta.json"))
                if paths or (directory / "summary.json").is_file():
                    results.append(summarize_variant(directory.name, directory, paths))
    return results


def format_markdown(results: list[VariantResult]) -> str:
    """Render the metrics as a Markdown table with one column per variant."""
    names = [result["variant"].replace("|", r"\|") for result in results]
    lines = ["| " + " | ".join(["Metric", *names]) + " |",
             "| --- |" + " ---: |" * len(results),
             "| Seeds | " + " | ".join(str(result["seed_count"]) for result in results) + " |"]
    for key in (*TRAINING_METRICS, *AUDIT_METRICS):
        cells = [result["metrics"].get(key) for result in results]
        if key in TRAINING_METRICS or any(cells):
            values = [f"{cell['mean']:.4f} ± {cell['std']:.4f}" if cell else "—"
                      for cell in cells]
            lines.append("| " + " | ".join([key, *values]) + " |")
    return "\n".join(lines) + "\n\nValues are mean ± population standard deviation. — indicates missing data.\n"


def output_paths(output: Path) -> tuple[Path, Path]:
    """Resolve an output directory or a JSON/Markdown filename to both paths."""
    if not output.is_dir() and output.suffix.lower() in (".json", ".md"):
        return output.with_suffix(".json"), output.with_suffix(".md")
    return output / "comparison.json", output / "comparison.md"


def main(argv: list[str] | None = None) -> int:
    """Print the comparison and write both output formats when a destination exists."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path("runs/pilot_v1"))
    parser.add_argument("--ablation-dir", type=Path, default=Path("runs/ablation_v1"))
    parser.add_argument("--output", type=Path, help="Output directory or .json/.md filename")
    args = parser.parse_args(argv)
    results = compare_ablations(args.base_dir, args.ablation_dir)
    markdown = format_markdown(results)
    print(markdown, end="")
    output = args.output
    if output is None and args.ablation_dir.is_dir():
        output = args.ablation_dir
    if output is not None:
        json_path, md_path = output_paths(output)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps({"variants": results}, indent=2, ensure_ascii=False,
                                        allow_nan=False) + "\n", encoding="utf-8")
        md_path.write_text(markdown, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
