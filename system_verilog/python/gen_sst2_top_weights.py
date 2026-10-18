#!/usr/bin/env python3
"""
gen_sst2_top_weights.py

Generates .mem files and bit-exact golden reference outputs for the complete
SST-2 Sentiment Analysis Transformer top (sst2_transformer_top.sv):
  - token_embed.mem      (VOCAB_SIZE x D_MODEL INT8)
  - pos_embed.mem        (SEQ_LEN x D_MODEL INT8)
  - w_cls.mem            (D_MODEL x 2 INT8)
  - b_cls.mem            (2 INT32)
  - encoder weights:     WQ, WK, WV, WO, LN1, W1, B1, W2, B2, LN2
  - expected_cls_vec.mem (D_MODEL INT8: Golden Layer 1 [CLS] vector)
  - expected_logits.mem  (2 INT32: Golden [logit_neg, logit_pos])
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


def exp_lut(diff_mag, scale=127.0):
    return int(round(scale * math.exp(-float(diff_mag))))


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
    """Integer division truncating toward zero (matching SystemVerilog signed '/')."""
    return int(float(num) / float(den))


def layernorm_row(row, gamma, beta, epsilon=1, mult=1, shift=8):
    d = len(row)
    mean = c_div(sum(row), d)
    diff = [x - mean for x in row]
    var_val = c_div(sum(df * df for df in diff), d)
    rsqrt = rsqrt_q88(min(var_val, 1023), epsilon=epsilon)
    out = []
    for i in range(d):
        norm = diff[i] * rsqrt
        scaled = (norm * gamma[i]) + beta[i]
        out.append(post_proc(scaled, mult=mult, shift=shift))
    return out


def matmul_int32(A, B):
    """Multiply 2D integer matrices A (M x K) and B (K x N) -> (M x N)."""
    M = len(A)
    K = len(A[0])
    N = len(B[0])
    C = [[0] * N for _ in range(M)]
    for m in range(M):
        a_row = A[m]
        c_row = C[m]
        for k in range(K):
            ak = a_row[k]
            if ak != 0:
                b_row = B[k]
                for n in range(N):
                    c_row[n] += ak * b_row[n]
    return C


def transpose_2d(M):
    return [list(col) for col in zip(*M)]


def compute_encoder_golden(
    X, Wq, Wk, Wv, Wo,
    gamma1, beta1,
    W1, b1, W2, b2,
    gamma2, beta2,
    proj_mult=1, proj_shift=1, scale_shift=2, wo_mult=1, wo_shift=3,
    ln1_mult=1, ln1_shift=8,
    fc1_mult=1, fc1_shift=3, fc2_mult=1, fc2_shift=3,
    ln2_mult=1, ln2_shift=8
):
    T = len(X)
    DM = len(X[0])
    DV = len(Wv[0])
    H = DM // DV

    # 1. MHSA
    Q0 = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wq)]
    K0 = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wk)]
    V0 = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wv)]

    KT0 = transpose_2d(K0)
    S0_raw = matmul_int32(Q0, KT0)
    S0 = [[v >> scale_shift for v in row] for row in S0_raw]
    A0 = [softmax_row(row) for row in S0]
    O0 = [[post_proc(v, 1, 7) for v in row] for row in matmul_int32(A0, V0)]

    # Concatenate across H heads
    O_concat = []
    for r in range(T):
        row_concat = []
        for _ in range(H):
            row_concat.extend(O0[r])
        O_concat.append(row_concat)

    Att_X = [[post_proc(v, wo_mult, wo_shift) for v in row] for row in matmul_int32(O_concat, Wo)]

    # 2. First Residual Addition: Res1 = clip(X + Att(X), -128, 127)
    Res1 = [[clamp8(X[r][c] + Att_X[r][c]) for c in range(DM)] for r in range(T)]

    # 3. First LayerNorm: X_mid = LN1(Res1)
    X_mid = [layernorm_row(row, gamma1, beta1, epsilon=1, mult=ln1_mult, shift=ln1_shift) for row in Res1]

    # 4. FFN
    H_lin = matmul_int32(X_mid, W1)
    H_relu = [[max(0, post_proc(H_lin[r][c] + b1[c], fc1_mult, fc1_shift)) for c in range(len(b1))] for r in range(T)]

    FFN_lin = matmul_int32(H_relu, W2)
    FFN_X = [[post_proc(FFN_lin[r][c] + b2[c], fc2_mult, fc2_shift) for c in range(DM)] for r in range(T)]

    # 5. Second Residual Addition: Res2 = clip(X_mid + FFN(X_mid), -128, 127)
    Res2 = [[clamp8(X_mid[r][c] + FFN_X[r][c]) for c in range(DM)] for r in range(T)]

    # 6. Second LayerNorm: Y = LN2(Res2)
    Y = [layernorm_row(row, gamma2, beta2, epsilon=1, mult=ln2_mult, shift=ln2_shift) for row in Res2]
    return Y


def write_packed_hex(path, matrix, P):
    """Writes (K, N) weight matrix in matmul_v2 B layout: group-major (g * K + k)."""
    K = len(matrix)
    N = len(matrix[0])
    cols_padded = ((N + P - 1) // P) * P

    with open(path, "w") as f:
        for g in range(cols_padded // P):
            for k in range(K):
                chunk = [matrix[k][g * P + l] if (g * P + l) < N else 0 for l in range(P)]
                hex_str = "".join(f"{int(val) & 0xFF:02x}" for val in reversed(chunk))
                f.write(hex_str + "\n")


def write_packed_row_hex(path, matrix, P):
    """Writes (K, N) embedding table in row-major layout: (k * GROUPS + g)."""
    K = len(matrix)
    N = len(matrix[0])
    cols_padded = ((N + P - 1) // P) * P

    with open(path, "w") as f:
        for k in range(K):
            for g in range(cols_padded // P):
                chunk = [matrix[k][g * P + l] if (g * P + l) < N else 0 for l in range(P)]
                hex_str = "".join(f"{int(val) & 0xFF:02x}" for val in reversed(chunk))
                f.write(hex_str + "\n")


def write_packed_bias(path, bias_vec, P):
    N = len(bias_vec)
    padded_len = ((N + P - 1) // P) * P

    with open(path, "w") as f:
        for g in range(padded_len // P):
            chunk = [bias_vec[g * P + l] if (g * P + l) < N else 0 for l in range(P)]
            hex_str = "".join(f"{int(val) & 0xFFFFFFFF:08x}" for val in reversed(chunk))
            f.write(hex_str + "\n")


def rand_mat(rng, rows, cols, low, high):
    return [[rng.randint(low, high) for _ in range(cols)] for _ in range(rows)]


def rand_vec(rng, length, low, high):
    return [rng.randint(low, high) for _ in range(length)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=256)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="/tmp/sst2_top")
    args = ap.parse_args()

    V = args.vocab_size
    T = args.seq_len
    DM = args.d_model
    H = args.num_heads
    DK = DM // H
    DV = DM // H
    DFF = args.d_ff
    P = args.p

    os.makedirs(args.outdir, exist_ok=True)
    rng = random.Random(args.seed)
    scale = max(1, int(math.sqrt(DM)))

    # 1. Embeddings (row-major packed: token_id * DM_GROUPS + grp)
    token_embed = rand_mat(rng, V, DM, -scale, scale)
    pos_embed   = rand_mat(rng, T, DM, -scale, scale)
    write_packed_row_hex(os.path.join(args.outdir, "token_embed.mem"), token_embed, P)
    write_packed_row_hex(os.path.join(args.outdir, "pos_embed.mem"), pos_embed, P)

    # 2. Classifier Head
    w_cls_neg = rand_vec(rng, DM, -scale, scale)
    w_cls_pos = rand_vec(rng, DM, -scale, scale)
    w_cls = w_cls_neg + w_cls_pos
    with open(os.path.join(args.outdir, "w_cls.mem"), "w") as f:
        for val in w_cls:
            f.write(f"{int(val) & 0xFF:02x}\n")

    b_cls = [10, 20]
    with open(os.path.join(args.outdir, "b_cls.mem"), "w") as f:
        f.write(f"{int(b_cls[0]) & 0xFFFFFFFF:08x}\n")
        f.write(f"{int(b_cls[1]) & 0xFFFFFFFF:08x}\n")

    # 3. Encoder Block Weights
    Wq = rand_mat(rng, DM, DK, -scale, scale)
    Wk = rand_mat(rng, DM, DK, -scale, scale)
    Wv = rand_mat(rng, DM, DV, -scale, scale)
    Wo = rand_mat(rng, DM, DM, -scale, scale)

    write_packed_hex(os.path.join(args.outdir, "top_wq.mem"), Wq, P)
    write_packed_hex(os.path.join(args.outdir, "top_wk.mem"), Wk, P)
    write_packed_hex(os.path.join(args.outdir, "top_wv.mem"), Wv, P)
    write_packed_hex(os.path.join(args.outdir, "top_wo.mem"), Wo, P)

    gamma = [1] * DM
    beta  = [0] * DM

    with open(os.path.join(args.outdir, "top_ln1_gamma.mem"), "w") as f:
        for val in gamma: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "top_ln1_beta.mem"), "w") as f:
        for val in beta: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    W1 = rand_mat(rng, DM, DFF, -scale, scale)
    b1 = rand_vec(rng, DFF, -scale, scale)
    W2 = rand_mat(rng, DFF, DM, -scale, scale)
    b2 = rand_vec(rng, DM, -scale, scale)

    write_packed_hex(os.path.join(args.outdir, "top_w1.mem"), W1, P)
    write_packed_bias(os.path.join(args.outdir, "top_b1.mem"), b1, P)
    write_packed_hex(os.path.join(args.outdir, "top_w2.mem"), W2, P)
    write_packed_bias(os.path.join(args.outdir, "top_b2.mem"), b2, P)

    with open(os.path.join(args.outdir, "top_ln2_gamma.mem"), "w") as f:
        for val in gamma: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "top_ln2_beta.mem"), "w") as f:
        for val in beta: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    # 4. Compute End-to-End Bit-Exact Golden Reference for tb_sst2_top Token Sequence
    base_tokens = [101, 6, 259, 1137, 2005, 118, 39, 90, 1012, 102]
    token_ids = [base_tokens[i] % V if i < len(base_tokens) else 0 for i in range(T)]

    # Phase 1: Embedding Layer (saturating add + LayerNorm)
    buf_a = []
    for i in range(T):
        tid = token_ids[i]
        summed = [clamp8(token_embed[tid][c] + pos_embed[i][c]) for c in range(DM)]
        buf_a.append(layernorm_row(summed, gamma, beta, epsilon=1, mult=1, shift=8))

    # Phase 3: Layer 0 Encoder Block (Full T rows)
    buf_b = compute_encoder_golden(
        buf_a, Wq, Wk, Wv, Wo, gamma, beta, W1, b1, W2, b2, gamma, beta,
        proj_shift=1, scale_shift=2, wo_shift=3, ln1_shift=8, fc1_shift=3, fc2_shift=3, ln2_shift=8
    )

    # Phase 5: Layer 1 Encoder Block ([CLS] Row 0)
    layer1_full = compute_encoder_golden(
        buf_b, Wq, Wk, Wv, Wo, gamma, beta, W1, b1, W2, b2, gamma, beta,
        proj_shift=1, scale_shift=2, wo_shift=3, ln1_shift=8, fc1_shift=3, fc2_shift=3, ln2_shift=8
    )
    cls_vec = layer1_full[0]

    # Phase 6: Classifier Head
    logit_neg = sum(cls_vec[c] * w_cls_neg[c] for c in range(DM)) + b_cls[0]
    logit_pos = sum(cls_vec[c] * w_cls_pos[c] for c in range(DM)) + b_cls[1]

    with open(os.path.join(args.outdir, "expected_cls_vec.mem"), "w") as f:
        for val in cls_vec:
            f.write(f"{int(val) & 0xFF:02x}\n")

    with open(os.path.join(args.outdir, "expected_logits.mem"), "w") as f:
        f.write(f"{logit_neg & 0xFFFFFFFF:08x}\n")
        f.write(f"{logit_pos & 0xFFFFFFFF:08x}\n")

    print(f"Generated SST-2 Top .mem files in {args.outdir}")
    print(f"Golden [CLS] row[0..7]: {cls_vec[:8]}")
    print(f"Golden Logits: logit_neg={logit_neg}, logit_pos={logit_pos}, pred={1 if logit_pos > logit_neg else 0}")


if __name__ == "__main__":
    main()
