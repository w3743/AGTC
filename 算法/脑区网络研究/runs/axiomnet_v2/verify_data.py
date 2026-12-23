import hashlib
import json
from pathlib import Path
import numpy as np

root = Path.cwd()
cache = root / ".cache/axiomnet_v2"
data = root / ".cache/axiomnet_public_suite_v1/data"
archive = root / "算法/脑区网络研究/runs/axiomnet_public_suite_v1/data_provenance.json"
ref = json.loads(archive.read_text(encoding="utf-8"))
records = {}

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

for name in ("ETTm1.csv", "wikitext-2-raw-v1.zip"):
    actual = digest(data / name)
    assert actual == ref[name]["sha256"], name
    records[name] = {"sha256": actual, "matches_archive": True}

speech = data / "speech_v2_logmel"
records["speech_source"] = ref["speech_commands_v0.02.tar.gz"]
assert len((speech / "labels.txt").read_text(encoding="utf-8").splitlines()) == 35
for split, count in (("train", 84843), ("valid", 9981), ("test", 11005), ("test-noise", 11005)):
    feature = speech / f"{split}.npy"
    arr = np.load(feature, mmap_mode="r")
    assert arr.shape == (count, 101, 64), arr.shape
    labels = np.load(speech / f"{split.removesuffix('-noise')}-labels.npy", mmap_mode="r")
    assert labels.shape == (count,) and labels.min() >= 0 and labels.max() < 35
    records[str(feature.relative_to(data))] = {"shape": list(arr.shape), "sha256": digest(feature)}

(cache / "data_audit.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
print("Verified cached public inputs.", flush=True)
