#!/usr/bin/env python3
"""Create deterministic nonzero MLP ROMs for structural synthesis only.

The functional MLP exporter (export_mlp_tables.py) requires the trained PyTorch
checkpoint and FashionMNIST data.  This dependency-free generator preserves the
same ROM dimensions and packing when those ignored artifacts are unavailable.
Its values are not trained weights and must not be used for accuracy claims.
"""

import argparse
import random
from pathlib import Path


LAYER_DIMS = ((784, 256), (256, 128), (128, 10))


def pack(values, bits):
    mask = (1 << bits) - 1
    word = sum((value & mask) << (lane * bits) for lane, value in enumerate(values))
    return f"{word:0{len(values) * bits // 4}x}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=int, default=16)
    parser.add_argument("--seed", type=int, default=8085)
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parents[2] / "mem" / "mlp")
    args = parser.parse_args()
    if args.p < 1:
        parser.error("P must be positive")

    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    for layer, (in_dim, out_dim) in enumerate(LAYER_DIMS):
        groups = (out_dim + args.p - 1) // args.p
        weight_lines = []
        bias_lines = []
        for group in range(groups):
            for input_index in range(in_dim):
                values = [
                    rng.randint(-8, 8) if group * args.p + lane < out_dim else 0
                    for lane in range(args.p)
                ]
                weight_lines.append(pack(values, 8))
            values = [
                rng.randint(-32, 32) if group * args.p + lane < out_dim else 0
                for lane in range(args.p)
            ]
            bias_lines.append(pack(values, 32))

        (args.outdir / f"l{layer}_weights.hex").write_text("\n".join(weight_lines) + "\n")
        (args.outdir / f"l{layer}_bias.hex").write_text("\n".join(bias_lines) + "\n")

    image = [rng.randint(-127, 127) for _ in range(784)]
    image_lines = []
    for base in range(0, len(image), args.p):
        values = image[base:base + args.p] + [0] * max(0, args.p - len(image[base:base + args.p]))
        image_lines.append(pack(values, 8))
    (args.outdir / "test_img.hex").write_text("\n".join(image_lines) + "\n")

    print(f"Generated synthesis-only MLP ROMs for P={args.p} in {args.outdir}")


if __name__ == "__main__":
    main()
