"""Run the forecasting reference implementations from pinned upstream TSLib."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from functools import lru_cache
import subprocess
import sys
from types import SimpleNamespace

from torch import nn

from data import CACHE, HERE, atomic_json, hashes

REV = "4e938a1767106324dd753b2a44832bf870a0252e"
URL = f"https://raw.githubusercontent.com/thuml/Time-Series-Library/{REV}/"
SOURCE = CACHE / "tslib" / REV
FILES = ("models/DLinear.py", "models/PatchTST.py", "layers/Autoformer_EncDec.py",
         "layers/Transformer_EncDec.py", "layers/SelfAttention_Family.py", "layers/Embed.py",
         "utils/masking.py")


def prepare():
    files = {}
    for name in FILES:
        path = SOURCE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            tmp = path.with_suffix(".part")
            subprocess.run(["curl", "-fsSL", "--retry", "2", URL + name, "-o", str(tmp)], check=True)
            tmp.replace(path)
        files[name] = hashes(path, "sha256")["sha256"]
    import json

    provenance = HERE / "data_provenance.json"
    entries = json.loads(provenance.read_text(encoding="utf-8")) if provenance.exists() else {}
    entries["Time-Series-Library reference code"] = {"revision": REV, "url": URL, "files": files}
    atomic_json(provenance, entries)


@lru_cache
def load(family):
    path = SOURCE / "models" / f"{family}.py"
    spec = spec_from_file_location(f"public_suite_tslib_{family}", path)
    module = module_from_spec(spec)
    sys.path.insert(0, str(SOURCE))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SOURCE))
    return module.Model


class ForecastAnchor(nn.Module):
    def __init__(self, family, task):
        super().__init__()
        # Standard 96-step input, 16/8 patches, and shared channel weights.
        # Use a fixed labeled configuration throughout this independent anchor.
        config = SimpleNamespace(task_name="long_term_forecast", seq_len=task.length,
                                 pred_len=task.horizon, enc_in=task.inputs, moving_avg=25,
                                 d_model=128, n_heads=16, d_ff=256, dropout=0.2,
                                 factor=3, activation="gelu", e_layers=3)
        self.model = load(family)(config)

    def forward(self, x):
        return self.model(x, None, None, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    prepare()
