#!/usr/bin/env python3
"""
gen_transformer_blocks.py

Reference implementation and vector generator for LayerNorm and Softmax blocks
in an INT8 Transformer Encoder.
"""

import os
import math
import random
import argparse


def clamp8(val):
    return max(-128, min(127, int(val)))


def c_div(num, den):
    return int(float(num) / float(den))


def rsqrt_q88(variance, epsilon=1):
    val = 256.0 / math.sqrt(float(variance + epsilon))
    return int(round(val))


def rsqrt_lookup(var_val, epsilon=1, rom_depth=1024):
    if var_val < rom_depth:
        idx, r_shift = var_val, 0
    elif (var_val >> 2) < rom_depth:
        idx, r_shift = var_val >> 2, 1
    elif (var_val >> 4) < rom_depth:
        idx, r_shift = var_val >> 4, 2
    else:
        idx, r_shift = rom_depth - 1, 2
    return rsqrt_q88(idx, epsilon=epsilon), r_shift


def exp_lut(diff_mag, scale=127.0, step=0.125):
    val = scale * math.exp(-float(diff_mag) * step)
    return int(round(val))


def post_proc(val_int32, mult=1, shift=8):
    prod = int(val_int32) * mult
    round_offset = 0 if shift == 0 else (1 << (shift - 1))
    shifted = (prod + round_offset) >> shift
    return clamp8(shifted)


def layernorm_golden(x, gamma=None, beta=None, epsilon=1, mult=1, shift=8):
    d = len(x)
    if gamma is None:
        gamma = [16] * d
    if beta is None:
        beta = [0] * d

    mean = c_div(sum(x), d)
    diff = [v - mean for v in x]
    var_val = c_div(sum(df * df for df in diff), d)
    rsqrt, r_shift = rsqrt_lookup(var_val, epsilon=epsilon)

    out = []
    for i in range(d):
        norm = (diff[i] * rsqrt) >> r_shift
        scaled = (norm * gamma[i]) + beta[i]
        out.append(post_proc(scaled, mult=mult, shift=shift))
    return out


def softmax_golden(scores, mask=None, div_scale_bits=15, mult=127, shift=15):
    p = len(scores)
    if mask is None:
        mask = [True] * p

    active_scores = [scores[i] for i in range(p) if mask[i]]
    if not active_scores:
        return [0] * p

    s_max = max(active_scores)
    exp_vals = [exp_lut(min(s_max - scores[i], 255)) if mask[i] else 0 for i in range(p)]
    exp_sum = sum(exp_vals)

    out = [0] * p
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
    rng = random.Random(args.seed)

    x = [rng.randint(-64, 63) for _ in range(args.dim)]
    ln_out = layernorm_golden(x)

    x_hex_path = os.path.join(args.outdir, "layernorm_in.hex")
    ln_out_hex_path = os.path.join(args.outdir, "layernorm_golden.hex")

    with open(x_hex_path, "w") as f:
        for v in x:
            f.write(f"{int(v) & 0xFF:02x}\n")

    with open(ln_out_hex_path, "w") as f:
        for v in ln_out:
            f.write(f"{int(v) & 0xFF:02x}\n")

    print("LayerNorm:")
    print(f"  Input:  {x}")
    print(f"  Output: {ln_out}")
    print(f"  Wrote:  {x_hex_path}, {ln_out_hex_path}")

    scores = [rng.randint(-30, 29) for _ in range(args.dim)]
    sm_out = softmax_golden(scores)

    sm_in_hex_path = os.path.join(args.outdir, "softmax_in.hex")
    sm_out_hex_path = os.path.join(args.outdir, "softmax_golden.hex")

    with open(sm_in_hex_path, "w") as f:
        for v in scores:
            f.write(f"{int(v) & 0xFF:02x}\n")

    with open(sm_out_hex_path, "w") as f:
        for v in sm_out:
            f.write(f"{int(v) & 0xFF:02x}\n")

    print("Softmax:")
    print(f"  Input:  {scores}")
    print(f"  Output: {sm_out} (Sum: {sum(sm_out)})")
    print(f"  Wrote:  {sm_in_hex_path}, {sm_out_hex_path}")


if __name__ == "__main__":
    main()
