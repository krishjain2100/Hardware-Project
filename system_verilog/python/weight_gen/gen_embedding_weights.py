#!/usr/bin/env python3
"""
gen_embedding_weights.py

Bit-exact golden model and vector generator for embedding.sv / embedding_layer.sv.
"""

import os
import math
import random
import argparse


def clamp8(val):
    return max(-128, min(127, int(val)))


def c_div(num, den):
    return int(float(num) / float(den))


def post_proc(val_int32, mult=1, shift=8):
    prod = int(val_int32) * mult
    round_offset = 0 if shift == 0 else (1 << (shift - 1))
    shifted = (prod + round_offset) >> shift
    return clamp8(shifted)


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


def layernorm_row(row, gamma, beta, epsilon=1, mult=1, shift=8):
    d = len(row)
    mean = c_div(sum(row), d)
    diff = [v - mean for v in row]
    var_val = c_div(sum(df * df for df in diff), d)
    rsqrt, r_shift = rsqrt_lookup(var_val, epsilon=epsilon)
    out = []
    for i in range(d):
        norm = (diff[i] * rsqrt) >> r_shift
        scaled = (norm * gamma[i]) + beta[i]
        out.append(post_proc(scaled, mult=mult, shift=shift))
    return out


def write_packed_row_hex(path, matrix, P):
    K = len(matrix)
    N = len(matrix[0])
    cols_padded = ((N + P - 1) // P) * P

    with open(path, "w") as f:
        for k in range(K):
            for g in range(cols_padded // P):
                chunk = [matrix[k][g * P + l] if (g * P + l) < N else 0 for l in range(P)]
                hex_str = "".join(f"{int(val) & 0xFF:02x}" for val in reversed(chunk))
                f.write(hex_str + "\n")


def rand_mat(rng, rows, cols, low, high):
    return [[rng.randint(low, high) for _ in range(cols)] for _ in range(rows)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=16)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--ln-shift", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="mem/blocks/embedding")
    args = ap.parse_args()

    V = args.vocab_size
    T = args.seq_len
    DM = args.d_model
    P = args.p

    rng = random.Random(args.seed)
    scale = max(1, int(math.sqrt(DM)))

    Token_ROM = rand_mat(rng, V, DM, -scale, scale)
    Pos_ROM   = rand_mat(rng, T, DM, -scale, scale)

    gamma = [16] * DM
    beta  = [0] * DM

    token_ids = [rng.randint(0, V - 1) for _ in range(T)]

    os.makedirs(args.outdir, exist_ok=True)

    write_packed_row_hex(os.path.join(args.outdir, "token_rom.hex"), Token_ROM, P)
    write_packed_row_hex(os.path.join(args.outdir, "pos_rom.hex"), Pos_ROM, P)

    with open(os.path.join(args.outdir, "emb_gamma.hex"), "w") as f:
        for val in gamma: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "emb_beta.hex"), "w") as f:
        for val in beta: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    with open(os.path.join(args.outdir, "token_ids.hex"), "w") as f:
        for tid in token_ids:
            f.write(f"{int(tid):04x}\n")

    X_golden = []
    for i in range(T):
        tid = token_ids[i]
        sum_vec = [clamp8(Token_ROM[tid][c] + Pos_ROM[i][c]) for c in range(DM)]
        norm_row = layernorm_row(sum_vec, gamma, beta, epsilon=1, mult=1, shift=args.ln_shift)
        X_golden.append(norm_row)

    with open(os.path.join(args.outdir, "emb_x_golden.hex"), "w") as f:
        for row in X_golden:
            for val in row:
                f.write(f"{int(val) & 0xFF:02x}\n")

    flat_x = [v for row in X_golden for v in row]
    print(f"Generated Embedding files in {args.outdir}")
    print(f"Sample Token IDs: {token_ids[:8]}")
    print(f"Golden X[0]: {X_golden[0]}")
    print(f"Golden X min/max: {min(flat_x)} to {max(flat_x)}")


if __name__ == "__main__":
    main()
