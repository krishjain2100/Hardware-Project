#!/usr/bin/env python3
"""
gen_mhsa_weights.py

Generates distinct per-head weights, input activations, and bit-exact golden
reference outputs for Multi-Head Self-Attention (mhsa_core.sv).
"""

import os
import math
import random
import argparse


def clamp8(val):
    return max(-128, min(127, int(val)))


def post_proc(val, mult=1, shift=0):
    prod = int(val) * mult
    round_offset = 0 if shift == 0 else (1 << (shift - 1))
    shifted = (prod + round_offset) >> shift
    return clamp8(shifted)


def exp_lut(diff_mag, scale=127.0, step=0.125):
    val = scale * math.exp(-float(diff_mag) * step)
    return int(round(val))


def softmax_row(s_row):
    s_max = max(s_row)
    exp_vals = [exp_lut(min(s_max - int(v), 255)) for v in s_row]
    exp_sum = sum(exp_vals)
    out = []
    for e in exp_vals:
        if exp_sum > 0:
            quot = (e << 15) // exp_sum
            out.append(post_proc(quot, mult=127, shift=15))
        else:
            out.append(0)
    return out


def matmul_int32(A, B):
    M, K, N = len(A), len(A[0]), len(B[0])
    return [[sum(A[m][k] * B[k][n] for k in range(K)) for n in range(N)] for m in range(M)]


def transpose_2d(M):
    return [list(col) for col in zip(*M)]


def pack_matrix_lines(matrix, P):
    """Returns packed hex lines for one (K, N) matrix slice in matmul_v2 B layout."""
    K = len(matrix)
    N = len(matrix[0])
    cols_padded = ((N + P - 1) // P) * P
    lines = []
    for g in range(cols_padded // P):
        for k in range(K):
            chunk = [matrix[k][g * P + l] if (g * P + l) < N else 0 for l in range(P)]
            hex_str = "".join(f"{int(val) & 0xFF:02x}" for val in reversed(chunk))
            lines.append(hex_str)
    return lines


def write_packed_slices(path, slices, P):
    """Writes multiple per-head/per-layer (K, N) slices sequentially for b_base indexing."""
    with open(path, "w") as f:
        for mat in slices:
            for line in pack_matrix_lines(mat, P):
                f.write(line + "\n")


def compute_mhsa_golden(X, Wq_heads, Wk_heads, Wv_heads, Wo, proj_mult=1, proj_shift=1, scale_shift=7, wo_mult=1, wo_shift=3):
    T = len(X)
    H = len(Wq_heads)

    heads_O = []
    heads_A = []
    for h in range(H):
        Qh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wq_heads[h])]
        Kh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wk_heads[h])]
        Vh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wv_heads[h])]

        Sh = [[v >> scale_shift for v in row] for row in matmul_int32(Qh, transpose_2d(Kh))]
        Ah = [softmax_row(row) for row in Sh]
        Oh = [[post_proc(v, 1, 7) for v in row] for row in matmul_int32(Ah, Vh)]
        heads_O.append(Oh)
        heads_A.append(Ah)

    O_concat = []
    for r in range(T):
        row_concat = []
        for h in range(H):
            row_concat.extend(heads_O[h][r])
        O_concat.append(row_concat)

    Y = [[post_proc(v, wo_mult, wo_shift) for v in row] for row in matmul_int32(O_concat, Wo)]
    return Y, O_concat, heads_A[0]


def rand_mat(rng, rows, cols, low, high):
    return [[rng.randint(low, high) for _ in range(cols)] for _ in range(rows)]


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
    ap.add_argument("--outdir", type=str, default="mem/blocks/mhsa")
    args = ap.parse_args()

    T = args.seq_len
    DM = args.d_model
    H = args.num_heads
    D_K = DM // H
    D_V = DM // H
    P = args.p

    rng = random.Random(args.seed)
    scale = max(1, int(math.sqrt(DM)))

    X        = rand_mat(rng, T, DM, -scale, scale)
    Wq_heads = [rand_mat(rng, DM, D_K, -scale, scale) for _ in range(H)]
    Wk_heads = [rand_mat(rng, DM, D_K, -scale, scale) for _ in range(H)]
    Wv_heads = [rand_mat(rng, DM, D_V, -scale, scale) for _ in range(H)]
    Wo       = rand_mat(rng, DM, DM, -scale, scale)

    os.makedirs(args.outdir, exist_ok=True)

    wq_path = os.path.join(args.outdir, "mhsa_wq.hex")
    wk_path = os.path.join(args.outdir, "mhsa_wk.hex")
    wv_path = os.path.join(args.outdir, "mhsa_wv.hex")
    wo_path = os.path.join(args.outdir, "mhsa_wo.hex")
    x_path  = os.path.join(args.outdir, "mhsa_x.hex")
    y_hex_path = os.path.join(args.outdir, "mhsa_y_golden.hex")
    y_txt_path = os.path.join(args.outdir, "mhsa_y_golden.txt")

    write_packed_slices(wq_path, Wq_heads, P)
    write_packed_slices(wk_path, Wk_heads, P)
    write_packed_slices(wv_path, Wv_heads, P)
    write_packed_slices(wo_path, [Wo], P)

    with open(x_path, "w") as f:
        for row in X:
            for val in row:
                f.write(f"{int(val) & 0xFF:02x}\n")

    Y, O_concat, A0 = compute_mhsa_golden(
        X, Wq_heads, Wk_heads, Wv_heads, Wo,
        proj_mult=args.proj_mult,
        proj_shift=args.proj_shift,
        scale_shift=args.scale_shift,
        wo_mult=args.wo_mult,
        wo_shift=args.wo_shift
    )

    with open(y_hex_path, "w") as f:
        for row in Y:
            for val in row:
                f.write(f"{int(val) & 0xFF:02x}\n")

    with open(y_txt_path, "w") as f:
        f.write(f"// Golden MHSA Output Y shape ({T}, {DM})\n")
        for i in range(T):
            row_str = " ".join(f"{int(v):5d}" for v in Y[i])
            f.write(f"// row {i:2d}: {row_str}\n")

    flat_y = [v for row in Y for v in row]
    print(f"Generated MHSA hex and golden reference files in {args.outdir} ({H} distinct heads)")
    print(f"Golden Y[0]: {Y[0]}")
    print(f"Golden Y min/max: {min(flat_y)} to {max(flat_y)}")


if __name__ == "__main__":
    main()
