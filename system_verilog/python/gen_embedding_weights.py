#!/usr/bin/env python3
"""
gen_embedding_weights.py

Bit-exact golden model and vector generator for embedding.sv:
  1. TOKEN_ROM lookup: token_vec = TOKEN_ROM[token_id[i]]
  2. POS_ROM lookup:   pos_vec   = POS_ROM[i]
  3. Element-wise add: sum_vec   = clip(token_vec + pos_vec, -128, 127)
  4. LayerNorm:        X[i]      = layernorm(sum_vec)
"""

import os
import math
import argparse
import numpy as np


def post_proc(val_int32, mult=1, shift=8):
    prod = int(val_int32) * mult
    round_offset = 0 if shift == 0 else (1 << (shift - 1))
    shifted = (prod + round_offset) >> shift
    return int(np.clip(shifted, -128, 127))


def rsqrt_q88(variance, epsilon=1):
    val = 256.0 / math.sqrt(float(variance + epsilon))
    return int(round(val))


def layernorm_row(row, gamma, beta, epsilon=1, mult=1, shift=8):
    row = np.array(row, dtype=np.int32)
    d = len(row)
    mean = int(np.sum(row) / d)
    diff = row - mean
    var_val = int(np.sum(diff * diff) / d)
    rsqrt = rsqrt_q88(var_val, epsilon=epsilon)
    norm = diff * rsqrt
    scaled = (norm * gamma) + beta
    out = [post_proc(int(s), mult=mult, shift=shift) for s in scaled]
    return np.array(out, dtype=np.int8)


def write_packed_hex(path, matrix, P):
    K, N = matrix.shape
    cols_padded = ((N + P - 1) // P) * P
    padded = np.zeros((K, cols_padded), dtype=matrix.dtype)
    padded[:, :N] = matrix

    with open(path, "w") as f:
        for g in range(cols_padded // P):
            for k in range(K):
                chunk = padded[k, g * P : (g + 1) * P]
                hex_str = "".join(f"{int(val) & 0xFF:02x}" for val in reversed(chunk))
                f.write(hex_str + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=16)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--ln-shift", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="/tmp/embedding_sv")
    args = ap.parse_args()

    V = args.vocab_size
    T = args.seq_len
    DM = args.d_model
    P = args.p

    rng = np.random.default_rng(args.seed)
    scale = max(1, int(math.sqrt(DM)))

    # Generate token embedding ROM (V x DM)
    Token_ROM = rng.integers(-scale, scale + 1, size=(V, DM), dtype=np.int8)
    # Generate positional embedding ROM (T x DM)
    Pos_ROM   = rng.integers(-scale, scale + 1, size=(T, DM), dtype=np.int8)

    gamma = np.ones(DM, dtype=np.int32)
    beta  = np.zeros(DM, dtype=np.int32)

    # Generate an arbitrary sequence of token IDs within [0, V-1]
    token_ids = rng.integers(0, V, size=(T,), dtype=np.int32)

    os.makedirs(args.outdir, exist_ok=True)

    # Write ROM files
    write_packed_hex(os.path.join(args.outdir, "token_rom.hex"), Token_ROM, P)
    write_packed_hex(os.path.join(args.outdir, "pos_rom.hex"), Pos_ROM, P)

    # Write LayerNorm weights
    with open(os.path.join(args.outdir, "emb_gamma.hex"), "w") as f:
        for val in gamma: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "emb_beta.hex"), "w") as f:
        for val in beta: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    # Write Token IDs hex
    with open(os.path.join(args.outdir, "token_ids.hex"), "w") as f:
        for tid in token_ids:
            f.write(f"{int(tid):04x}\n")

    # Compute golden reference X
    X_golden = []
    for i in range(T):
        tid = token_ids[i]
        token_vec = Token_ROM[tid]
        pos_vec   = Pos_ROM[i]
        sum_vec   = np.clip(token_vec.astype(np.int32) + pos_vec.astype(np.int32), -128, 127).astype(np.int8)
        norm_row  = layernorm_row(sum_vec, gamma, beta, epsilon=1, mult=1, shift=args.ln_shift)
        X_golden.append(norm_row)
    X_golden = np.array(X_golden, dtype=np.int8)

    with open(os.path.join(args.outdir, "emb_x_golden.hex"), "w") as f:
        for val in X_golden.flatten():
            f.write(f"{int(val) & 0xFF:02x}\n")

    print(f"Generated Embedding files in {args.outdir}")
    print(f"Sample Token IDs: {token_ids[:8].tolist()}")
    print(f"Golden X[0]: {X_golden[0].tolist()}")
    print(f"Golden X min/max: {X_golden.min()} to {X_golden.max()}")


if __name__ == "__main__":
    main()
