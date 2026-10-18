#!/usr/bin/env python3
"""
gen_mhsa_weights.py

Generates weights, input activations, and bit-exact golden reference outputs
for Multi-Head Self-Attention (mhsa_core.sv).

Datapath:
  1. Q_h = clamp8(X · WQ_h)
  2. K_h = clamp8(X · WK_h)
  3. V_h = clamp8(X · WV_h)
  4. S_h = (Q_h · K_hᵀ) >> SCALE_SHIFT
  5. A_h = softmax(S_h)
  6. O_h = clamp8((A_h · V_h + 64) >> 7)
  7. O_concat = [O_0, O_1, ..., O_{H-1}]
  8. Y = clamp8(O_concat · W_O)
"""

import os
import math
import argparse
import numpy as np


def post_proc(val, mult=1, shift=0):
    prod = val * mult
    round_offset = 0 if shift == 0 else (1 << (shift - 1))
    shifted = (prod + round_offset) >> shift
    return int(np.clip(shifted, -128, 127))


def exp_lut(diff_mag, scale=127.0):
    val = scale * math.exp(-float(diff_mag))
    return int(round(val))


def softmax_row(s_row):
    s_max = max(s_row)
    exp_vals = [exp_lut(min(s_max - int(v), 255)) for v in s_row]
    exp_sum = sum(exp_vals)
    out = []
    for e in exp_vals:
        if exp_sum > 0:
            quot = (e << 15) // exp_sum
            q = post_proc(quot, mult=127, shift=15)
            out.append(q)
        else:
            out.append(0)
    return np.array(out, dtype=np.int8)


def write_packed_hex(path, matrix, P):
    """Writes (K, N) matrix packed along N dimension in rows of P elements."""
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


def compute_mhsa_golden(X, Wq, Wk, Wv, Wo, proj_mult=1, proj_shift=1, scale_shift=7, wo_mult=1, wo_shift=3):
    T, DM = X.shape
    _, DK = Wq.shape
    _, DV = Wv.shape
    H = DM // DV

    # Q, K, V projections with PROJ_MULT and PROJ_SHIFT
    Q0 = np.array([[post_proc(int(v), proj_mult, proj_shift) for v in row] for row in (X.astype(np.int32) @ Wq.astype(np.int32))], dtype=np.int8)
    K0 = np.array([[post_proc(int(v), proj_mult, proj_shift) for v in row] for row in (X.astype(np.int32) @ Wk.astype(np.int32))], dtype=np.int8)
    V0 = np.array([[post_proc(int(v), proj_mult, proj_shift) for v in row] for row in (X.astype(np.int32) @ Wv.astype(np.int32))], dtype=np.int8)

    # Scores S = (Q · K^T) >> scale_shift
    S0 = (Q0.astype(np.int32) @ K0.astype(np.int32).T) >> scale_shift

    # Softmax probabilities A (scale 1.0 = 127)
    A0 = np.array([softmax_row(row) for row in S0], dtype=np.int8)

    # Context vector O = A · V (ATTN_MULT=1, ATTN_SHIFT=7)
    O0 = np.array([[post_proc(int(v), 1, 7) for v in row] for row in (A0.astype(np.int32) @ V0.astype(np.int32))], dtype=np.int8)

    # Concatenate across H identical heads
    heads_O = [O0 for _ in range(H)]
    O_concat = np.hstack(heads_O)

    # Output projection Y = O_concat · W_O with WO_MULT and WO_SHIFT
    Y = np.array([[post_proc(int(v), wo_mult, wo_shift) for v in row] for row in (O_concat.astype(np.int32) @ Wo.astype(np.int32))], dtype=np.int8)
    return Y, O_concat, A0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=16)
    ap.add_argument("--num-heads", type=int, default=2)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--proj-mult", type=int, default=1)
    ap.add_argument("--proj-shift", type=int, default=1)
    ap.add_argument("--scale-shift", type=int, default=7)
    ap.add_argument("--wo-mult", type=int, default=1)
    ap.add_argument("--wo-shift", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="/tmp/mhsa_sv")
    args = ap.parse_args()

    T = args.seq_len
    DM = args.d_model
    H = args.num_heads
    D_K = DM // H
    D_V = DM // H
    P = args.p

    rng = np.random.default_rng(args.seed)
    scale = max(1, int(math.sqrt(DM)))

    X = rng.integers(-scale, scale + 1, size=(T, DM), dtype=np.int8)
    Wq = rng.integers(-scale, scale + 1, size=(DM, D_K), dtype=np.int8)
    Wk = rng.integers(-scale, scale + 1, size=(DM, D_K), dtype=np.int8)
    Wv = rng.integers(-scale, scale + 1, size=(DM, D_V), dtype=np.int8)
    Wo = rng.integers(-scale, scale + 1, size=(DM, DM), dtype=np.int8)

    os.makedirs(args.outdir, exist_ok=True)

    wq_path = os.path.join(args.outdir, "mhsa_wq.hex")
    wk_path = os.path.join(args.outdir, "mhsa_wk.hex")
    wv_path = os.path.join(args.outdir, "mhsa_wv.hex")
    wo_path = os.path.join(args.outdir, "mhsa_wo.hex")
    x_path  = os.path.join(args.outdir, "mhsa_x.hex")
    y_hex_path = os.path.join(args.outdir, "mhsa_y_golden.hex")
    y_txt_path = os.path.join(args.outdir, "mhsa_y_golden.txt")

    write_packed_hex(wq_path, Wq, P)
    write_packed_hex(wk_path, Wk, P)
    write_packed_hex(wv_path, Wv, P)
    write_packed_hex(wo_path, Wo, P)

    with open(x_path, "w") as f:
        for val in X.flatten():
            f.write(f"{int(val) & 0xFF:02x}\n")

    Y, O_concat, A0 = compute_mhsa_golden(
        X, Wq, Wk, Wv, Wo,
        proj_mult=args.proj_mult,
        proj_shift=args.proj_shift,
        scale_shift=args.scale_shift,
        wo_mult=args.wo_mult,
        wo_shift=args.wo_shift
    )

    with open(y_hex_path, "w") as f:
        for val in Y.flatten():
            f.write(f"{int(val) & 0xFF:02x}\n")

    with open(y_txt_path, "w") as f:
        f.write(f"// Golden MHSA Output Y shape ({T}, {DM})\n")
        for i in range(T):
            row_str = " ".join(f"{int(v):5d}" for v in Y[i])
            f.write(f"// row {i:2d}: {row_str}\n")

    print(f"Generated MHSA hex and golden reference files in {args.outdir}")
    print(f"Golden Y[0]: {Y[0].tolist()}")
    print(f"Golden Y min/max: {Y.min()} to {Y.max()}")


if __name__ == "__main__":
    main()
