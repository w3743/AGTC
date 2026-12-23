"""Pack legacy bounded-MGU weights into a versioned little-endian FreeTopo file."""

import argparse
from pathlib import Path
import struct
import tempfile

MAGIC = b"FTOPv1\r\n"
FORMAT_VERSION = 1
HEADER = struct.Struct("<8s6I")
LEGACY_HEADER = struct.Struct("<8sI")
LEGACY_VERSION = (b"DFROUT05", 5)
ROUTING = {"entmax": 0, "topk": 1}
RECURRENCE = {"softsign": 0, "tanh": 1}

INPUTS, WIDTH, OUTPUTS, COLUMNS, EDGES = 48, 56, 10, 16, 32
HEAD_BYTES = (WIDTH + 1) * OUTPUTS * 4 + 8
DRIVE_ROUTER_BYTES = (INPUTS + 1) * WIDTH * 4 + 5 * 8
LEGACY_TAU_WRITE_BYTES = 2 * 4
EDGES_GATE_RATE_BYTES = EDGES * 12 + (INPUTS + 1 + WIDTH) * 4
COLUMN_BYTES = DRIVE_ROUTER_BYTES + EDGES_GATE_RATE_BYTES
PAYLOAD_BYTES = HEAD_BYTES + COLUMNS * COLUMN_BYTES
LEGACY_BYTES = LEGACY_HEADER.size + PAYLOAD_BYTES + COLUMNS * LEGACY_TAU_WRITE_BYTES


def fnv1a(data):
    value = 2166136261
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def encode_checkpoint(legacy, *, routing="entmax", recurrence="softsign", delta=True):
    if len(legacy) != LEGACY_BYTES or LEGACY_HEADER.unpack_from(legacy) != LEGACY_VERSION:
        raise ValueError("expected a complete DFROUT05 MGU checkpoint")
    view = memoryview(legacy)
    offset = LEGACY_HEADER.size + HEAD_BYTES
    parts = [view[LEGACY_HEADER.size:offset]]
    for _ in range(COLUMNS):
        drive_router_end = offset + DRIVE_ROUTER_BYTES
        edges_start = drive_router_end + LEGACY_TAU_WRITE_BYTES
        parts.append(view[offset:drive_router_end])
        offset = edges_start + EDGES_GATE_RATE_BYTES
        parts.append(view[edges_start:offset])
    payload = b"".join(parts)
    header = HEADER.pack(MAGIC, FORMAT_VERSION, ROUTING[routing], RECURRENCE[recurrence],
                         int(delta), len(payload), fnv1a(payload))
    return header + payload


def convert_checkpoint(source, destination, **settings):
    destination = Path(destination)
    packed = encode_checkpoint(Path(source).read_bytes(), **settings)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.name, delete=False) as out:
        temp = Path(out.name)
        out.write(packed)
    try:
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--routing", choices=ROUTING, default="entmax")
    parser.add_argument("--recurrence", choices=RECURRENCE, default="softsign")
    parser.add_argument("--disable-delta", action="store_true")
    args = parser.parse_args()
    convert_checkpoint(args.source, args.destination, routing=args.routing, recurrence=args.recurrence,
                       delta=not args.disable_delta)


if __name__ == "__main__":
    main()
