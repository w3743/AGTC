"""Public data acquisition and verification. Run with --prepare before training."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
from statistics import median
from types import SimpleNamespace
import tarfile
import zipfile

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[3] / ".cache" / "axiomnet_public_suite_v1"
DATA = CACHE / "data"
LIBRARY = "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/ffdb671/"
LRA_REPO = "https://raw.githubusercontent.com/google-research/long-range-arena/"
LRA_RELEASE = "https://storage.googleapis.com/long-range-arena/lra_release.gz"
LRA_GENERATOR = LRA_REPO + "cd31e5c6b8e5bceabd28de2d2afb23f7ae5d36d8/lra_benchmarks/data/listops.py"
WIKI_ORIGINAL = "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip"
WIKI_MIRROR = ("https://huggingface.co/datasets/ggml-org/ci/resolve/"
               "927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip")
SPEECH = "speech_commands_v0.02.tar.gz"
WIKI = "wikitext-2-raw-v1.zip"
FILES = {
    WIKI: (WIKI_MIRROR, "sha256", "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"),
    SPEECH: ("https://storage.googleapis.com/download.tensorflow.org/data/" + SPEECH,
             "sha256", "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"),
    "cifar-10-python.tar.gz": ("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", "md5",
                               "c58f30108f718f92721af3b95e74349a"),
    "cifar-100-python.tar.gz": ("https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz", "md5",
                                "eb9058c3a382ffc7106e4002c42a8d85"),
    "ETTh1.csv": (LIBRARY + "ETT-small/ETTh1.csv", "sha256",
                  "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"),
    "ETTm1.csv": (LIBRARY + "ETT-small/ETTm1.csv", "sha256",
                  "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e"),
    "weather.csv": (LIBRARY + "weather/weather.csv", "sha256",
                    "34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63"),
}
CSV_SHAPES = {"ETTh1.csv": (17420, 7), "ETTm1.csv": (69680, 7), "weather.csv": (52696, 21)}
LRA_SPLITS = {"train": 96000, "val": 2000, "test": 2000}


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def hashes(path, *algorithms):
    digests = {name: hashlib.new(name) for name in algorithms}
    with path.open("rb") as stream:
        while chunk := stream.read(2 ** 22):
            for digest in digests.values():
                digest.update(chunk)
    return {name: digest.hexdigest() for name, digest in digests.items()}


def fetch(name, url):
    path = DATA / name
    if path.is_file() and path.stat().st_size:
        return path
    partial = path.with_suffix(path.suffix + ".download")
    subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                    "--continue-at", "-", "--output", str(partial), url], check=True)
    partial.replace(path)
    return path


def wiki_counts(path):
    with zipfile.ZipFile(path) as archive:
        result = {}
        for split, count in (("train", 36718), ("valid", 3760), ("test", 4358)):
            content = archive.read(f"wikitext-2-raw/wiki.{split}.raw")
            if len(content.splitlines()) != count:
                raise ValueError(f"WikiText unexpected {split} line count")
            result[split] = {"lines": count, "bytes": len(content),
                             "sha256": hashlib.sha256(content).hexdigest()}
        return result


def speech_counts(path):
    names, lists = set(), {}
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            name = entry.name.removeprefix("./")
            if name in ("validation_list.txt", "testing_list.txt"):
                text = archive.extractfile(entry).read().decode()
                lists[name] = set(text.splitlines())
            elif entry.isfile() and name.endswith(".wav") and not name.startswith("_background_noise_/"):
                names.add(name)
    valid, test = lists["validation_list.txt"], lists["testing_list.txt"]
    if valid & test or not (valid | test) <= names:
        raise ValueError("Speech Commands split lists are inconsistent with the WAV archive")
    result = {"train": len(names - valid - test), "validation": len(valid), "test": len(test),
              "classes": len({name.split("/")[0] for name in names})}
    if result != {"train": 84843, "validation": 9981, "test": 11005, "classes": 35}:
        raise ValueError(f"Unexpected Speech Commands v2 counts: {result}")
    return result


def cifar_counts(path, kind):
    if kind == 10:
        train_names = {f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)}
        test_name, label_key = "cifar-10-batches-py/test_batch", b"labels"
    else:
        train_names = {"cifar-100-python/train"}
        test_name, label_key = "cifar-100-python/test", b"fine_labels"
    found = {"train": 0, "test": 0}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.name not in train_names and member.name != test_name:
                continue
            split = "test" if member.name == test_name else "train"
            record = pickle.load(archive.extractfile(member), encoding="bytes")
            found[split] += len(record[label_key])
    if found != {"train": 50000, "test": 10000}:
        raise ValueError(f"Unexpected CIFAR-{kind} split counts: {found}")
    return found


def prepare_file(name):
    url, check, expected = FILES[name]
    path = fetch(name, url)
    checks = hashes(path, "sha256", "md5") if check == "md5" else hashes(path, "sha256")
    if check and checks[check] != expected:
        raise ValueError(f"{name}: expected {check} {expected}, found {checks[check]}")
    result = {"url": url, "bytes": path.stat().st_size, **checks, "digest_verified": check,
              "digest_source": "pinned THUML source bytes" if name in CSV_SHAPES else "published checksum"}
    if name == WIKI:
        result["original_url"] = WIKI_ORIGINAL
        result["splits"] = wiki_counts(path)
    elif name == SPEECH:
        result["splits"] = speech_counts(path)
    elif name.startswith("cifar-"):
        result["splits"] = cifar_counts(path, int(name.split("-")[1]))
    else:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            columns = len(next(reader)) - 1
            rows = sum(1 for row in reader if len(row) == columns + 1)
        if (rows, columns) != CSV_SHAPES[name]:
            raise ValueError(f"{name}: unexpected shape {(rows, columns)}")
        result.update(rows=rows, channels=columns)
    return result


def generate_listops():
    """Run the pinned upstream tree/string/evaluation functions with the upstream split sizes."""
    source = fetch("listops_upstream.py", LRA_GENERATOR)
    expected_sha = "321f36f42f19bd4e3ae86de0905f17d83b399556cf0c593d05d12238f0a950dd"
    if hashes(source, "sha256")["sha256"] != expected_sha:
        raise ValueError("ListOps generator differs from the pinned source")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = {"MIN", "MAX", "MED", "FIRST", "LAST", "SUM_MOD", "END", "OPERATORS", "VALUES", "VALUE_P"}
    wanted = {"generate_tree", "to_string", "to_value"}
    tree.body = [
        node for node in tree.body
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in names)
        or (isinstance(node, ast.FunctionDef) and node.name in wanted)
    ]
    namespace = {"random": random.Random(1729), "np": SimpleNamespace(median=median, sum=sum)}
    exec(compile(tree, str(source), "exec"), namespace)
    target = sum(LRA_SPLITS.values())
    examples = set()
    outputs = {split: DATA / f"listops-{split}.tsv" for split in LRA_SPLITS}
    if not all(path.is_file() for path in outputs.values()):
        if os.environ.get("PYTHONHASHSEED") != "0":
            raise RuntimeError("ListOps generation requires PYTHONHASHSEED=0")
        while len(examples) < target:
            example, length = namespace["generate_tree"](1, 10, 10)
            if 500 < length < 2000:
                examples.add(example)
        iterator = iter(examples)
        for split, count in LRA_SPLITS.items():
            path = outputs[split]
            tmp = path.with_suffix(".tsv.part")
            with tmp.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(("Source", "Target"))
                for _ in range(count):
                    example = next(iterator)
                    writer.writerow((namespace["to_string"](example), namespace["to_value"](example)))
            tmp.replace(path)
    result = {"mode": "regenerated upstream protocol", "release_url": LRA_RELEASE,
              "generator_url": LRA_GENERATOR, "generator_sha256": expected_sha,
              "random_seed": 1729, "PYTHONHASHSEED": 0, "max_depth_argument": 10,
              "max_args": 10, "exclusive_length_bounds": [500, 2000], "splits": {}}
    for split, path in outputs.items():
        result["splits"][split] = {"rows": LRA_SPLITS[split], **hashes(path, "sha256")}
    return result


def prepare(selected):
    DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        requests = {name: pool.submit(generate_listops if name == "ListOps" else prepare_file,
                                      *(() if name == "ListOps" else (name,))) for name in selected}
        result = {}
        for name, future in requests.items():
            try:
                result[name] = future.result()
                print(f"verified {name}", flush=True)
            except Exception as error:
                result[name] = {"status": "pending", "error": str(error)}
                print(f"{name}: {error}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", nargs="*", choices=[*FILES, "ListOps"], required=True)
    args = parser.parse_args()
    path = HERE / "data_provenance.json"
    prior = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    result = prepare(args.prepare or [*FILES, "ListOps"])
    atomic_json(path, prior | result)
    raise SystemExit(any(entry.get("status") == "pending" for entry in result.values()))
