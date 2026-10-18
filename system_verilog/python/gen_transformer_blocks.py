#!/usr/bin/env python3
"""
gen_transformer_blocks.py

Reference implementation and vector generator for LayerNorm and Softmax blocks
in an INT8 Transformer Encoder.

Features:
  - Generates random or deterministic INT8 test vectors.
  - Implements the exact fixed-point reference algorithms:
      * LayerNorm with INT32 mean/variance, Q8.8 rsqrt ROM, gamma/beta scaling,
        and post_proc round-half-up/saturation.
      * Softmax with max-subtraction, exp LUT (1.0 = 127), INT32 sum,
        fixed-point scaled division, and post_proc requantization.
  - Emits hex files for testbench verification.
"""

import os
import math
import argparse
import numpy as np


def rsqrt_q88(variance, epsilon=1):
    """Q8.8 reciprocal square root table reference: round(256 / sqrt(var + eps))"""
    val = 256.0 / math.sqrt(float(variance + epsilon))
    return int(round(val))


def exp_lut(diff_mag, scale=127.0):
    """Exponential LUT reference: round(127 * exp(-diff_mag))"""
    val = scale * math.exp(-float(diff_mag))
    return int(round(val))


def post_proc(val_int32, mult=1, shift=8):
    """Emulates post_proc.sv: mult, round-half-up offset, right-shift, INT8 clamp"""
    prod = val_int32 * mult
    round_offset = 0 if shift == 0 else (1 << (shift - 1))
    shifted = (prod + round_offset) >> shift
    return int(np.clip(shifted, -128, 127))


def layernorm_golden(x, gamma=None, beta=None, epsilon=1, mult=1, shift=8):
    """
    Bit-exact LayerNorm reference matching layernorm.sv.
    x: 1D array of signed int8
    """
    x = np.array(x, dtype=np.int32)
    d = len(x)
    if gamma is None:
        gamma = np.ones(d, dtype=np.int32)
    if beta is None:
        beta = np.zeros(d, dtype=np.int32)

    mean = int(np.sum(x)) // d
    diff = x - mean
    var_val = int(np.sum(diff * diff)) // d

    rsqrt = rsqrt_q88(var_val, epsilon=epsilon)
    norm = diff * rsqrt
    scaled = (norm * gamma) + beta

    out = [post_proc(int(s), mult=mult, shift=shift) for s in scaled]
    return np.array(out, dtype=np.int8)


def softmax_golden(scores, mask=None, div_scale_bits=15, mult=127, shift=15):
    """
    Bit-exact Softmax reference matching softmax.sv.
    scores: 1D array of signed int8 (or int32)
    mask: 1D boolean / 0-1 array
    """
    scores = np.array(scores, dtype=np.int32)
    p = len(scores)
    if mask is None:
        mask = np.ones(p, dtype=bool)
    else:
        mask = np.array(mask, dtype=bool)

    active_scores = [scores[i] for i in range(p) if mask[i]]
    if len(active_scores) == 0:
        return np.zeros(p, dtype=np.int8)

    s_max = max(active_scores)
    exp_vals = np.zeros(p, dtype=np.int32)
    for i in range(p):
        if mask[i]:
            diff_mag = s_max - scores[i]
            exp_vals[i] = exp_lut(diff_mag)

    exp_sum = int(np.sum(exp_vals))
    out = np.zeros(p, dtype=np.int8)
    if exp_sum > 0:
        for i in range(p):
            if mask[i]:
                scaled_num = exp_vals[i] << div_scale_bits
                quotient = scaled_num // exp_sum
                out[i] = post_proc(quotient, mult=mult, shift=shift)

    return out


def main():
    parser = argparse.ArgumentParser(description="Generate LayerNorm and Softmax reference vectors")
    parser.add_argument("--dim", type=int, default=16, help="Vector dimension P / D (default: 16)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--outdir", type=str, default="/tmp/transformer_blocks", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. Generate LayerNorm test vector
    x = rng.integers(-64, 64, size=args.dim, dtype=np.int8)
    ln_out = layernorm_golden(x)

    x_hex_path = os.path.join(args.outdir, "layernorm_in.hex")
    ln_out_hex_path = os.path.join(args.outdir, "layernorm_golden.hex")

    with open(x_hex_path, "w") as f:
        for v in x:
            f.write(f"{int(v) & 0xFF:02x}\n")

    with open(ln_out_hex_path, "w") as f:
        for v in ln_out:
            f.write(f"{int(v) & 0xFF:02x}\n")

    print(f"LayerNorm:")
    print(f"  Input:  {x.tolist()}")
    print(f"  Output: {ln_out.tolist()}")
    print(f"  Wrote:  {x_hex_path}, {ln_out_hex_path}")

    # 2. Generate Softmax test vector
    scores = rng.integers(-30, 30, size=args.dim, dtype=np.int8)
    sm_out = softmax_golden(scores)

    sm_in_hex_path = os.path.join(args.outdir, "softmax_in.hex")
    sm_out_hex_path = os.path.join(args.outdir, "softmax_golden.hex")

    with open(sm_in_hex_path, "w") as f:
        for v in scores:
            f.write(f"{int(v) & 0xFF:02x}\n")

    with open(sm_out_hex_path, "w") as f:
        for v in sm_out:
            f.write(f"{int(v) & 0xFF:02x}\n")

    print(f"Softmax:")
    print(f"  Input:  {scores.tolist()}")
    print(f"  Output: {sm_out.tolist()} (Sum: {np.sum(sm_out)})")
    print(f"  Wrote:  {sm_in_hex_path}, {sm_out_hex_path}")


if __name__ == "__main__":
    main()
