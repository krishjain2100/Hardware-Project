#!/usr/bin/env python3
"""Repack the exported P=16 MLP tables for another P without changing values.

mem/mlp stays the P=16 source from export_mlp_tables.py; no training dependency.
"""
import argparse
from pathlib import Path

SOURCE_P = 16
DIMS = ((784, 256), (256, 128), (128, 10))


def unpack(text, bits):
    """Hex rows -> flat list of raw lane values, lane 0 first."""
    mask = (1 << bits) - 1
    return [(int(row, 16) >> (lane * bits)) & mask
            for row in text.split() for lane in range(SOURCE_P)]


def pack(values, bits, p):
    rows = []
    for base in range(0, len(values), p):
        word = sum(v << (lane * bits) for lane, v in enumerate(values[base:base + p]))
        rows.append(f"{word:0{p * bits // 4}x}")
    return "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--p", type=int, required=True)
    args = ap.parse_args()
    if args.p < 1:
        ap.error("P must be positive")
    args.outdir.mkdir(parents=True, exist_ok=True)

    for layer, (in_dim, out_dim) in enumerate(DIMS):
        raw = unpack((args.source / f"l{layer}_weights.hex").read_text(), 8)
        bias = unpack((args.source / f"l{layer}_bias.hex").read_text(), 32)
        src_groups = (out_dim + SOURCE_P - 1) // SOURCE_P
        if len(raw) != src_groups * in_dim * SOURCE_P:
            raise ValueError(f"l{layer}_weights.hex is not packed for P={SOURCE_P}")
        if len(bias) != src_groups * SOURCE_P:
            raise ValueError(f"l{layer}_bias.hex is not packed for P={SOURCE_P}")

        # Source order is group, input k, lane. Target rows need the same order.
        def weight(o, k):
            return raw[((o // SOURCE_P) * in_dim + k) * SOURCE_P + o % SOURCE_P]

        groups = (out_dim + args.p - 1) // args.p
        weights = [weight(g * args.p + lane, k) if g * args.p + lane < out_dim else 0
                   for g in range(groups) for k in range(in_dim) for lane in range(args.p)]
        biases = [bias[o] if o < out_dim else 0 for o in range(groups * args.p)]
        (args.outdir / f"l{layer}_weights.hex").write_text(pack(weights, 8, args.p))
        (args.outdir / f"l{layer}_bias.hex").write_text(pack(biases, 32, args.p))

    image = unpack((args.source / "test_img.hex").read_text(), 8)[:DIMS[0][0]]
    (args.outdir / "test_img.hex").write_text(pack(image, 8, args.p))


if __name__ == "__main__":
    main()
