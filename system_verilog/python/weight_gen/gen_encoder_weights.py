#!/usr/bin/env python3
"""
gen_encoder_weights.py

Bit-exact golden model and vector generator for the complete Transformer Encoder Block
with distinct per-head attention weights.
"""

import os
import math
import random
import argparse


def clamp8(val):
    return max(-128, min(127, int(val)))


def post_proc(val_int32, mult=1, shift=0):
    prod = int(val_int32) * mult
    round_offset = 0 if shift == 0 else (1 << (shift - 1))
    shifted = (prod + round_offset) >> shift
    return clamp8(shifted)


def exp_lut(diff_mag, scale=127.0, step=0.125):
    return int(round(scale * math.exp(-float(diff_mag) * step)))


def softmax_row(scores, div_scale_bits=15):
    s_max = max(scores)
    exp_vals = [exp_lut(min(int(s_max - s), 255)) for s in scores]
    exp_sum = sum(exp_vals)
    out = []
    for e in exp_vals:
        if exp_sum > 0:
            quot = (e << div_scale_bits) // exp_sum
            out.append(post_proc(quot, mult=127, shift=div_scale_bits))
        else:
            out.append(0)
    return out


def rsqrt_q88(variance, epsilon=1):
    val = 256.0 / math.sqrt(float(variance + epsilon))
    return int(round(val))


def c_div(num, den):
    return int(float(num) / float(den))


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
    diff = [x - mean for x in row]
    var_val = c_div(sum(df * df for df in diff), d)
    rsqrt, r_shift = rsqrt_lookup(var_val, epsilon=epsilon)
    out = []
    for i in range(d):
        norm = (diff[i] * rsqrt) >> r_shift
        scaled = (norm * gamma[i]) + beta[i]
        out.append(post_proc(scaled, mult=mult, shift=shift))
    return out


def matmul_int32(A, B):
    M, K, N = len(A), len(A[0]), len(B[0])
    return [[sum(A[m][k] * B[k][n] for k in range(K)) for n in range(N)] for m in range(M)]


def transpose_2d(M):
    return [list(col) for col in zip(*M)]


def pack_matrix_lines(matrix, P):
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
    with open(path, "w") as f:
        for mat in slices:
            for line in pack_matrix_lines(mat, P):
                f.write(line + "\n")


def write_packed_bias(path, bias_vec, P):
    N = len(bias_vec)
    padded_len = ((N + P - 1) // P) * P

    with open(path, "w") as f:
        for g in range(padded_len // P):
            chunk = [bias_vec[g * P + l] if (g * P + l) < N else 0 for l in range(P)]
            hex_str = "".join(f"{int(val) & 0xFFFFFFFF:08x}" for val in reversed(chunk))
            f.write(hex_str + "\n")


def compute_encoder_golden(
    X, Wq_heads, Wk_heads, Wv_heads, Wo,
    gamma1, beta1,
    W1, b1, W2, b2,
    gamma2, beta2,
    proj_mult=1, proj_shift=1, scale_shift=7, wo_mult=1, wo_shift=3,
    ln1_mult=1, ln1_shift=8,
    fc1_mult=1, fc1_shift=3, fc2_mult=1, fc2_shift=3,
    ln2_mult=1, ln2_shift=8
):
    T = len(X)
    DM = len(X[0])
    H = len(Wq_heads)

    heads_O = []
    for h in range(H):
        Qh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wq_heads[h])]
        Kh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wk_heads[h])]
        Vh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wv_heads[h])]

        Sh = [[v >> scale_shift for v in row] for row in matmul_int32(Qh, transpose_2d(Kh))]
        Ah = [softmax_row(row) for row in Sh]
        Oh = [[post_proc(v, 1, 7) for v in row] for row in matmul_int32(Ah, Vh)]
        heads_O.append(Oh)

    O_concat = []
    for r in range(T):
        row_concat = []
        for h in range(H):
            row_concat.extend(heads_O[h][r])
        O_concat.append(row_concat)

    Att_X = [[post_proc(v, wo_mult, wo_shift) for v in row] for row in matmul_int32(O_concat, Wo)]

    Res1 = [[clamp8(X[r][c] + Att_X[r][c]) for c in range(DM)] for r in range(T)]
    X_mid = [layernorm_row(row, gamma1, beta1, epsilon=1, mult=ln1_mult, shift=ln1_shift) for row in Res1]

    H_lin = matmul_int32(X_mid, W1)
    H_relu = [[max(0, post_proc(H_lin[r][c] + b1[c], fc1_mult, fc1_shift)) for c in range(len(b1))] for r in range(T)]

    FFN_lin = matmul_int32(H_relu, W2)
    FFN_X = [[post_proc(FFN_lin[r][c] + b2[c], fc2_mult, fc2_shift) for c in range(DM)] for r in range(T)]

    Res2 = [[clamp8(X_mid[r][c] + FFN_X[r][c]) for c in range(DM)] for r in range(T)]
    Y = [layernorm_row(row, gamma2, beta2, epsilon=1, mult=ln2_mult, shift=ln2_shift) for row in Res2]

    return Y, Att_X, Res1, X_mid, FFN_X, Res2


def rand_mat(rng, rows, cols, low, high):
    return [[rng.randint(low, high) for _ in range(cols)] for _ in range(rows)]


def rand_vec(rng, length, low, high):
    return [rng.randint(low, high) for _ in range(length)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=16)
    ap.add_argument("--num-heads", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=64)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--proj-shift", type=int, default=1)
    ap.add_argument("--scale-shift", type=int, default=7)
    ap.add_argument("--wo-shift", type=int, default=3)
    ap.add_argument("--fc1-shift", type=int, default=3)
    ap.add_argument("--fc2-shift", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="mem/blocks/encoder")
    args = ap.parse_args()

    T = args.seq_len
    DM = args.d_model
    H = args.num_heads
    DK = DM // H
    DV = DM // H
    DFF = args.d_ff
    P = args.p

    rng = random.Random(args.seed)
    scale = max(1, int(math.sqrt(DM)))

    X        = rand_mat(rng, T, DM, -scale, scale)
    Wq_heads = [rand_mat(rng, DM, DK, -scale, scale) for _ in range(H)]
    Wk_heads = [rand_mat(rng, DM, DK, -scale, scale) for _ in range(H)]
    Wv_heads = [rand_mat(rng, DM, DV, -scale, scale) for _ in range(H)]
    Wo       = rand_mat(rng, DM, DM, -scale, scale)

    gamma1 = [16] * DM
    beta1  = [0] * DM

    W1 = rand_mat(rng, DM, DFF, -scale, scale)
    b1 = rand_vec(rng, DFF, -scale * 2, scale * 2)
    W2 = rand_mat(rng, DFF, DM, -scale, scale)
    b2 = rand_vec(rng, DM, -scale * 2, scale * 2)

    gamma2 = [16] * DM
    beta2  = [0] * DM

    os.makedirs(args.outdir, exist_ok=True)

    with open(os.path.join(args.outdir, "encoder_x.hex"), "w") as f:
        for row in X:
            for val in row:
                f.write(f"{int(val) & 0xFF:02x}\n")

    write_packed_slices(os.path.join(args.outdir, "encoder_wq.hex"), Wq_heads, P)
    write_packed_slices(os.path.join(args.outdir, "encoder_wk.hex"), Wk_heads, P)
    write_packed_slices(os.path.join(args.outdir, "encoder_wv.hex"), Wv_heads, P)
    write_packed_slices(os.path.join(args.outdir, "encoder_wo.hex"), [Wo], P)

    with open(os.path.join(args.outdir, "encoder_ln1_gamma.hex"), "w") as f:
        for val in gamma1:
            f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "encoder_ln1_beta.hex"), "w") as f:
        for val in beta1:
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    write_packed_slices(os.path.join(args.outdir, "encoder_w1.hex"), [W1], P)
    write_packed_bias(os.path.join(args.outdir, "encoder_b1.hex"), b1, P)
    write_packed_slices(os.path.join(args.outdir, "encoder_w2.hex"), [W2], P)
    write_packed_bias(os.path.join(args.outdir, "encoder_b2.hex"), b2, P)

    with open(os.path.join(args.outdir, "encoder_ln2_gamma.hex"), "w") as f:
        for val in gamma2:
            f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "encoder_ln2_beta.hex"), "w") as f:
        for val in beta2:
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    Y, Att_X, Res1, X_mid, FFN_X, Res2 = compute_encoder_golden(
        X, Wq_heads, Wk_heads, Wv_heads, Wo,
        gamma1, beta1,
        W1, b1, W2, b2,
        gamma2, beta2,
        proj_shift=args.proj_shift,
        scale_shift=args.scale_shift,
        wo_shift=args.wo_shift,
        fc1_shift=args.fc1_shift,
        fc2_shift=args.fc2_shift
    )

    y_hex_path = os.path.join(args.outdir, "encoder_y_golden.hex")
    with open(y_hex_path, "w") as f:
        for row in Y:
            for val in row:
                f.write(f"{int(val) & 0xFF:02x}\n")

    flat_y = [v for row in Y for v in row]
    print(f"Generated Encoder hex and golden reference files in {args.outdir} ({H} distinct heads)")
    print(f"Golden Y[0]: {Y[0]}")
    print(f"Golden Y min/max: {min(flat_y)} to {max(flat_y)}")


if __name__ == "__main__":
    main()
