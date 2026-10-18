#!/usr/bin/env python3
"""
gen_encoder_weights.py

Bit-exact golden model and vector generator for the complete Transformer Encoder Block:
  1. Multi-Head Self-Attention: Att(X) = MHSA(X)
  2. First Residual Addition: Res1 = clip(X + Att(X), -128, 127)
  3. First LayerNorm: X_mid = LayerNorm(Res1, gamma1, beta1)
  4. Feed-Forward Network:
       H = ReLU(post_proc(X_mid · W1 + b1))
       FFN(X_mid) = post_proc(H · W2 + b2)
  5. Second Residual Addition: Res2 = clip(X_mid + FFN(X_mid), -128, 127)
  6. Second LayerNorm: Y = LayerNorm(Res2, gamma2, beta2)
"""

import os
import math
import argparse
import numpy as np


def post_proc(val_int32, mult=1, shift=0):
    prod = int(val_int32) * mult
    round_offset = 0 if shift == 0 else (1 << (shift - 1))
    shifted = (prod + round_offset) >> shift
    return int(np.clip(shifted, -128, 127))


def exp_lut(diff_mag, scale=127.0):
    return int(round(scale * math.exp(-float(diff_mag))))


def softmax_row(scores, div_scale_bits=15):
    scores = np.array(scores, dtype=np.int32)
    s_max = max(scores)
    exp_vals = [exp_lut(s_max - s) for s in scores]
    exp_sum = sum(exp_vals)
    out = []
    for e in exp_vals:
        if exp_sum > 0:
            quot = (e << div_scale_bits) // exp_sum
            q = post_proc(quot, mult=127, shift=div_scale_bits)
            out.append(q)
        else:
            out.append(0)
    return np.array(out, dtype=np.int8)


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


def write_packed_bias(path, bias_vec, P):
    """Writes 1D bias vector (length N) packed in rows of P 32-bit words."""
    N = len(bias_vec)
    padded_len = ((N + P - 1) // P) * P
    padded = np.zeros(padded_len, dtype=np.int32)
    padded[:N] = bias_vec

    with open(path, "w") as f:
        for g in range(padded_len // P):
            chunk = padded[g * P : (g + 1) * P]
            hex_str = "".join(f"{int(val) & 0xFFFFFFFF:08x}" for val in reversed(chunk))
            f.write(hex_str + "\n")


def compute_encoder_golden(
    X, Wq, Wk, Wv, Wo,
    gamma1, beta1,
    W1, b1, W2, b2,
    gamma2, beta2,
    proj_mult=1, proj_shift=1, scale_shift=7, wo_mult=1, wo_shift=3,
    ln1_mult=1, ln1_shift=8,
    fc1_mult=1, fc1_shift=3, fc2_mult=1, fc2_shift=3,
    ln2_mult=1, ln2_shift=8
):
    T, DM = X.shape
    _, DK = Wq.shape
    _, DV = Wv.shape
    H = DM // DV

    # 1. MHSA
    Q0 = np.array([[post_proc(int(v), proj_mult, proj_shift) for v in row] for row in (X.astype(np.int32) @ Wq.astype(np.int32))], dtype=np.int8)
    K0 = np.array([[post_proc(int(v), proj_mult, proj_shift) for v in row] for row in (X.astype(np.int32) @ Wk.astype(np.int32))], dtype=np.int8)
    V0 = np.array([[post_proc(int(v), proj_mult, proj_shift) for v in row] for row in (X.astype(np.int32) @ Wv.astype(np.int32))], dtype=np.int8)

    S0 = (Q0.astype(np.int32) @ K0.astype(np.int32).T) >> scale_shift
    A0 = np.array([softmax_row(row) for row in S0], dtype=np.int8)
    O0 = np.array([[post_proc(int(v), 1, 7) for v in row] for row in (A0.astype(np.int32) @ V0.astype(np.int32))], dtype=np.int8)

    O_concat = np.hstack([O0 for _ in range(H)])
    Att_X = np.array([[post_proc(int(v), wo_mult, wo_shift) for v in row] for row in (O_concat.astype(np.int32) @ Wo.astype(np.int32))], dtype=np.int8)

    # 2. First Residual Addition: Res1 = clip(X + Att(X), -128, 127)
    Res1 = np.clip(X.astype(np.int32) + Att_X.astype(np.int32), -128, 127).astype(np.int8)

    # 3. First LayerNorm: X_mid = LN1(Res1)
    X_mid = np.array([layernorm_row(row, gamma1, beta1, epsilon=1, mult=ln1_mult, shift=ln1_shift) for row in Res1], dtype=np.int8)

    # 4. FFN
    # Linear 1: H = ReLU(post_proc(X_mid · W1 + b1))
    H_lin = X_mid.astype(np.int32) @ W1.astype(np.int32) + b1.astype(np.int32)
    H_quant = np.array([[post_proc(int(v), fc1_mult, fc1_shift) for v in row] for row in H_lin], dtype=np.int8)
    H_relu = np.maximum(H_quant, 0).astype(np.int8)

    # Linear 2: FFN(X_mid) = post_proc(H · W2 + b2)
    FFN_lin = H_relu.astype(np.int32) @ W2.astype(np.int32) + b2.astype(np.int32)
    FFN_X = np.array([[post_proc(int(v), fc2_mult, fc2_shift) for v in row] for row in FFN_lin], dtype=np.int8)

    # 5. Second Residual Addition: Res2 = clip(X_mid + FFN(X_mid), -128, 127)
    Res2 = np.clip(X_mid.astype(np.int32) + FFN_X.astype(np.int32), -128, 127).astype(np.int8)

    # 6. Second LayerNorm: Y = LN2(Res2)
    Y = np.array([layernorm_row(row, gamma2, beta2, epsilon=1, mult=ln2_mult, shift=ln2_shift) for row in Res2], dtype=np.int8)

    return Y, Att_X, Res1, X_mid, FFN_X, Res2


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
    ap.add_argument("--outdir", type=str, default="/tmp/encoder_sv")
    args = ap.parse_args()

    T = args.seq_len
    DM = args.d_model
    H = args.num_heads
    DK = DM // H
    DV = DM // H
    DFF = args.d_ff
    P = args.p

    rng = np.random.default_rng(args.seed)
    scale = max(1, int(math.sqrt(DM)))

    X = rng.integers(-scale, scale + 1, size=(T, DM), dtype=np.int8)
    Wq = rng.integers(-scale, scale + 1, size=(DM, DK), dtype=np.int8)
    Wk = rng.integers(-scale, scale + 1, size=(DM, DK), dtype=np.int8)
    Wv = rng.integers(-scale, scale + 1, size=(DM, DV), dtype=np.int8)
    Wo = rng.integers(-scale, scale + 1, size=(DM, DM), dtype=np.int8)

    gamma1 = np.ones(DM, dtype=np.int32)
    beta1  = np.zeros(DM, dtype=np.int32)

    W1 = rng.integers(-scale, scale + 1, size=(DM, DFF), dtype=np.int8)
    b1 = rng.integers(-scale * 2, scale * 2 + 1, size=(DFF,), dtype=np.int32)
    W2 = rng.integers(-scale, scale + 1, size=(DFF, DM), dtype=np.int8)
    b2 = rng.integers(-scale * 2, scale * 2 + 1, size=(DM,), dtype=np.int32)

    gamma2 = np.ones(DM, dtype=np.int32)
    beta2  = np.zeros(DM, dtype=np.int32)

    os.makedirs(args.outdir, exist_ok=True)

    # Write input X
    with open(os.path.join(args.outdir, "encoder_x.hex"), "w") as f:
        for val in X.flatten():
            f.write(f"{int(val) & 0xFF:02x}\n")

    # Write MHSA weights
    write_packed_hex(os.path.join(args.outdir, "encoder_wq.hex"), Wq, P)
    write_packed_hex(os.path.join(args.outdir, "encoder_wk.hex"), Wk, P)
    write_packed_hex(os.path.join(args.outdir, "encoder_wv.hex"), Wv, P)
    write_packed_hex(os.path.join(args.outdir, "encoder_wo.hex"), Wo, P)

    # Write LN1 parameters
    with open(os.path.join(args.outdir, "encoder_ln1_gamma.hex"), "w") as f:
        for val in gamma1:
            f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "encoder_ln1_beta.hex"), "w") as f:
        for val in beta1:
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    # Write FFN weights & biases
    write_packed_hex(os.path.join(args.outdir, "encoder_w1.hex"), W1, P)
    write_packed_bias(os.path.join(args.outdir, "encoder_b1.hex"), b1, P)
    write_packed_hex(os.path.join(args.outdir, "encoder_w2.hex"), W2, P)
    write_packed_bias(os.path.join(args.outdir, "encoder_b2.hex"), b2, P)

    # Write LN2 parameters
    with open(os.path.join(args.outdir, "encoder_ln2_gamma.hex"), "w") as f:
        for val in gamma2:
            f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "encoder_ln2_beta.hex"), "w") as f:
        for val in beta2:
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    # Compute golden reference
    Y, Att_X, Res1, X_mid, FFN_X, Res2 = compute_encoder_golden(
        X, Wq, Wk, Wv, Wo,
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
        for val in Y.flatten():
            f.write(f"{int(val) & 0xFF:02x}\n")

    print(f"Generated Encoder hex and golden reference files in {args.outdir}")
    print(f"Golden Y[0]: {Y[0].tolist()}")
    print(f"Golden Y min/max: {Y.min()} to {Y.max()}")


if __name__ == "__main__":
    main()
