"""Write trained FP32 weights, CSR supports and paired native reference fixtures."""

import hashlib
import struct

import numpy as np
import torch

from selfgen_memory_v4_data import CONDITIONS, SensorWorld
from selfgen_memory_v4_models import ARMS, CROSS, D, INTERNAL, M, MAMBA_GATED
from selfgen_memory_v4_study import ARTIFACTS, SEEDS, case, hash_episode, load, save_json

WEIGHT_MAGIC, TRACE_MAGIC = 0x34574D53, 0x34544D53
NATIVE = ARTIFACTS / "native"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def dump(out, arr, dtype="<f4"):
    out.write(np.asarray(arr, dtype=dtype, order="C").tobytes())


def weights(path, columns, mamba):
    a, b = columns.state_dict(), mamba.state_dict()
    with path.open("wb") as out:
        out.write(struct.pack("<I", WEIGHT_MAGIC))
        for key in ("project", "offset", "decoder", "route_x", "route_e", "route_bias",
                    "predict_gain", "predict_bias", "write_x", "write_e",
                    "write_energy", "write_bias"):
            dump(out, a[key])
        csr = []
        for cid in range(M):
            block = a["mask_internal"][cid].numpy()
            offsets = np.r_[0, np.cumsum(block.sum(1))]
            rows, cols = np.where(block)
            if len(cols) != INTERNAL or len(offsets) != D + 1:
                raise RuntimeError("Bad internal topology")
            values = a["internal"][cid].numpy()[rows, cols]
            connected = np.flatnonzero(a["mask_cross"][cid].numpy())
            if len(connected) != CROSS:
                raise RuntimeError("Bad cross topology")
            csr.append((offsets, cols, values, connected, a["cross"][cid].numpy()[connected]))
        for field, dtype in enumerate(("<u2", "<u1", "<f4", "<u1", "<f4")):
            dump(out, np.stack([row[field] for row in csr]), dtype)
        for key in ("embed.weight", "embed.bias", "norm.weight", "input.weight", "gate.weight",
                    "conv.weight", "conv.bias", "mix.weight", "read.weight",
                    "delta.weight", "delta.bias", "bn.weight", "cn.weight", "rate", "skip",
                    "output.weight", "head.0.weight", "head.1.weight", "head.1.bias",
                    "write.weight", "write.bias", "energy"):
            dump(out, b[key])


@torch.inference_mode()
def trace(path, world, seed, length, columns, mamba):
    hashes = []
    with path.open("wb") as out:
        out.write(struct.pack("<4I", TRACE_MAGIC, length, len(CONDITIONS), 3))
        for condition in CONDITIONS:
            ex = case(world, seed, "native_holdout", length, condition, 1)
            x, asks, _ = ex.tensors("cpu")
            state, local, route, _, gate, _ = columns.memory(x)
            logits = torch.einsum("bmd,bqmdc->bqc", state[:, -1], columns.decoder[asks]) / 4
            m_state, _ = mamba.memory(x)
            m_logits = mamba(x, asks)
            dump(out, x)
            dump(out, asks, "<u1")
            dump(out, ex.event >= 0, "<u1")
            dump(out, state)
            dump(out, local)
            dump(out, route, "<u1")
            dump(out, gate)
            dump(out, logits)
            dump(out, m_state)
            dump(out, m_logits)
            hashes.append(dict(condition=condition, sha256=hash_episode(ex),
                               sensor_sha256=hashlib.sha256(ex.sensor.tobytes()).hexdigest()))
    return hashes


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    NATIVE.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for seed in SEEDS:
        columns = load(ARTIFACTS / "formal", ARMS[0], seed, device="cpu")
        mamba = load(ARTIFACTS / "mamba_control", MAMBA_GATED, seed, device="cpu")
        weight_file = NATIVE / f"selfgen_memory_v4_weights_seed{seed}.bin"
        weights(weight_file, columns, mamba)
        files = {}
        for length in (512, 1024):
            fixture = NATIVE / f"selfgen_memory_v4_native_seed{seed}_{length}.bin"
            hashes = trace(fixture, SensorWorld(seed), seed, length, columns, mamba)
            files[length] = dict(fixtures=hashes, file=fixture.name, file_sha256=digest(fixture))
        metadata[seed] = dict(weights=weight_file.name, weights_sha256=digest(weight_file), traces=files,
                              trained_columns_sha256=digest(
                                  ARTIFACTS / "formal" / f"{ARMS[0]}_seed{seed}.pt"),
                              trained_mamba_sha256=digest(
                                  ARTIFACTS / "mamba_control" / f"{MAMBA_GATED}_seed{seed}.pt"))
        print(f"exported seed={seed}", flush=True)
    save_json(NATIVE / "selfgen_memory_v4_native_manifest.json", metadata)


if __name__ == "__main__":
    main()
