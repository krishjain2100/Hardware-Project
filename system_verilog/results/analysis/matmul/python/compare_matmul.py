#!/usr/bin/env python3
"""Compare FP32 matmul with a Python-only symmetric INT8 matmul.

The INT8 result is accumulated in INT32 and dequantized before comparison
with the FP32 reference. This measures quantization error without requiring
HDL simulation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def quantize(values: np.ndarray) -> tuple[np.ndarray, float]:
    scale = max(float(np.max(np.abs(values))) / 127.0, 1e-12)
    return np.clip(np.rint(values / scale), -127, 127).astype(np.int8), scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=3)
    parser.add_argument("--k", type=int, default=11)
    parser.add_argument("--n", type=int, default=7)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.m, args.k, args.n) <= 0:
        parser.error("matrix dimensions must be positive")

    rng = np.random.default_rng(args.seed)
    a_fp32 = rng.uniform(-1.0, 1.0, (args.m, args.k)).astype(np.float32)
    b_fp32 = rng.uniform(-1.0, 1.0, (args.k, args.n)).astype(np.float32)
    a_int8, a_scale = quantize(a_fp32)
    b_int8, b_scale = quantize(b_fp32)

    reference = a_fp32.astype(np.float64) @ b_fp32.astype(np.float64)
    accumulated = a_int8.astype(np.int32) @ b_int8.astype(np.int32)
    dequantized = accumulated.astype(np.float64) * a_scale * b_scale
    error = dequantized - reference

    metrics = {
        "shape": [args.m, args.k, args.n],
        "seed": args.seed,
        "input_scale": a_scale,
        "weight_scale": b_scale,
        "mse": float(np.mean(error**2)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "max_absolute_error": float(np.max(np.abs(error))),
        "reference_min": float(np.min(reference)),
        "reference_max": float(np.max(reference)),
        "int8_dequantized_min": float(np.min(dequantized)),
        "int8_dequantized_max": float(np.max(dequantized)),
        "int32_accumulator_min": int(np.min(accumulated)),
        "int32_accumulator_max": int(np.max(accumulated)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
