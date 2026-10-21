#!/usr/bin/env python3
"""
gen_tinystories_weights.py

Generates .mem files and bit-exact golden reference token outputs for the
TinyStories GPT Decoder architecture (gpt_decoder_top.sv):
  - VOCAB_SIZE = 512
  - SEQ_LEN = 32
  - D_MODEL = 64
  - NUM_HEADS = 4 (D_K = 16, D_V = 16)
  - D_FF = 256
  - NUM_LAYERS = 2
  - P = 16
  - Causal masking with autoregressive generation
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


def causal_softmax_row(scores, cur_row, div_scale_bits=15):
    """Computes softmax across valid causal tokens (indices <= cur_row)."""
    valid_scores = [scores[i] for i in range(cur_row + 1)]
    s_max = max(valid_scores)
    exp_vals = [exp_lut(min(int(s_max - s), 255)) for s in valid_scores]
    exp_sum = sum(exp_vals)

    out = []
    for i in range(len(scores)):
        if i <= cur_row:
            e = exp_vals[i]
            quot = (e << div_scale_bits) // exp_sum if exp_sum > 0 else 0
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


def compute_decoder_layer_golden(
    X, Wq_heads, Wk_heads, Wv_heads, Wo,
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
    H = len(Wq_heads)

    # 1. Causal MHSA across H distinct heads
    heads_O = []
    for h in range(H):
        Qh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wq_heads[h])]
        Kh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wk_heads[h])]
        Vh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wv_heads[h])]

        KT_h = transpose_2d(Kh)
        S_raw = matmul_int32(Qh, KT_h)
        Sh = [[v >> scale_shift for v in row] for row in S_raw]

        # Apply causal masking: row r only attends to positions <= r
        Ah = [causal_softmax_row(Sh[r], r) for r in range(T)]
        Oh = [[post_proc(v, 1, 7) for v in row] for row in matmul_int32(Ah, Vh)]
        heads_O.append(Oh)

    O_concat = []
    for r in range(T):
        row_concat = []
        for h in range(H):
            row_concat.extend(heads_O[h][r])
        O_concat.append(row_concat)

    Att_X = [[post_proc(v, wo_mult, wo_shift) for v in row] for row in matmul_int32(O_concat, Wo)]

    # 2. First Residual Addition: Res1 = clip(X + Att(X), -128, 127)
    Res1 = [[clamp8(X[r][c] + Att_X[r][c]) for c in range(DM)] for r in range(T)]

    # 3. First LayerNorm: X_mid = LN1(Res1)
    X_mid = [layernorm_row(row, gamma1, beta1, epsilon=1, mult=ln1_mult, shift=ln1_shift) for row in Res1]

    # 4. FFN: Linear 1 -> ReLU -> Linear 2
    H_lin = matmul_int32(X_mid, W1)
    H_relu = [[max(0, post_proc(H_lin[r][c] + b1[c], fc1_mult, fc1_shift)) for c in range(len(b1))] for r in range(T)]

    FFN_lin = matmul_int32(H_relu, W2)
    FFN_X = [[post_proc(FFN_lin[r][c] + b2[c], fc2_mult, fc2_shift) for c in range(DM)] for r in range(T)]

    # 5. Second Residual Addition: Res2 = clip(X_mid + FFN(X_mid), -128, 127)
    Res2 = [[clamp8(X_mid[r][c] + FFN_X[r][c]) for c in range(DM)] for r in range(T)]

    # 6. Second LayerNorm: Y = LN2(Res2)
    Y = [layernorm_row(row, gamma2, beta2, epsilon=1, mult=ln2_mult, shift=ln2_shift) for row in Res2]
    return Y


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


def write_packed_bias_slices(path, bias_slices, P):
    with open(path, "w") as f:
        for bias_vec in bias_slices:
            N = len(bias_vec)
            padded_len = ((N + P - 1) // P) * P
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
    ap.add_argument("--vocab-size", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=256)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--prompt-len", type=int, default=6)
    ap.add_argument("--max-gen-len", type=int, default=16)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--outdir", type=str, default="mem/tinystories")
    args = ap.parse_args()

    V = args.vocab_size
    T = args.seq_len
    DM = args.d_model
    H = args.num_heads
    L = args.num_layers
    DK = DM // H
    DV = DM // H
    DFF = args.d_ff
    P = args.p
    prompt_len = args.prompt_len
    max_gen_len = args.max_gen_len

    os.makedirs(args.outdir, exist_ok=True)
    rng = random.Random(args.seed)
    scale = max(1, int(math.sqrt(DM)))

    # 1. Embeddings (row-major packed)
    token_embed = rand_mat(rng, V, DM, -scale, scale)
    pos_embed = rand_mat(rng, T, DM, -scale, scale)
    write_packed_row_hex(os.path.join(args.outdir, "token_embed.mem"), token_embed, P)
    write_packed_row_hex(os.path.join(args.outdir, "pos_embed.mem"), pos_embed, P)

    # LayerNorm weights
    gamma = [1] * DM
    beta = [0] * DM

    with open(os.path.join(args.outdir, "top_embed_ln_gamma.mem"), "w") as f:
        for val in gamma: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "top_embed_ln_beta.mem"), "w") as f:
        for val in beta: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    # 2. Distinct Per-Layer & Per-Head Decoder Block Weights
    Wq_layers = [[rand_mat(rng, DM, DK, -scale, scale) for _ in range(H)] for _ in range(L)]
    Wk_layers = [[rand_mat(rng, DM, DK, -scale, scale) for _ in range(H)] for _ in range(L)]
    Wv_layers = [[rand_mat(rng, DM, DV, -scale, scale) for _ in range(H)] for _ in range(L)]
    Wo_layers = [rand_mat(rng, DM, DM, -scale, scale) for _ in range(L)]

    write_packed_slices(os.path.join(args.outdir, "top_wq.mem"), [m for l_heads in Wq_layers for m in l_heads], P)
    write_packed_slices(os.path.join(args.outdir, "top_wk.mem"), [m for l_heads in Wk_layers for m in l_heads], P)
    write_packed_slices(os.path.join(args.outdir, "top_wv.mem"), [m for l_heads in Wv_layers for m in l_heads], P)
    write_packed_slices(os.path.join(args.outdir, "top_wo.mem"), Wo_layers, P)

    with open(os.path.join(args.outdir, "top_ln1_gamma.mem"), "w") as f:
        for _ in range(L):
            for val in gamma: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "top_ln1_beta.mem"), "w") as f:
        for _ in range(L):
            for val in beta: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    W1_layers = [rand_mat(rng, DM, DFF, -scale, scale) for _ in range(L)]
    b1_layers = [rand_vec(rng, DFF, -scale, scale) for _ in range(L)]
    W2_layers = [rand_mat(rng, DFF, DM, -scale, scale) for _ in range(L)]
    b2_layers = [rand_vec(rng, DM, -scale, scale) for _ in range(L)]

    write_packed_slices(os.path.join(args.outdir, "top_w1.mem"), W1_layers, P)
    write_packed_bias_slices(os.path.join(args.outdir, "top_b1.mem"), b1_layers, P)
    write_packed_slices(os.path.join(args.outdir, "top_w2.mem"), W2_layers, P)
    write_packed_bias_slices(os.path.join(args.outdir, "top_b2.mem"), b2_layers, P)

    with open(os.path.join(args.outdir, "top_ln2_gamma.mem"), "w") as f:
        for _ in range(L):
            for val in gamma: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "top_ln2_beta.mem"), "w") as f:
        for _ in range(L):
            for val in beta: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    # 3. LM Head Weights (DM x V) & Biases (V)
    W_lm = rand_mat(rng, DM, V, -scale, scale)
    b_lm = rand_vec(rng, V, -scale, scale)

    write_packed_slices(os.path.join(args.outdir, "w_lm.mem"), [W_lm], P)
    with open(os.path.join(args.outdir, "b_lm.mem"), "w") as f:
        for val in b_lm:
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    # 4. Prompt Tokens
    # "Once upon a time there was" -> 6 initial prompt token IDs
    prompt_tokens = [42, 105, 17, 88, 203, 14]
    with open(os.path.join(args.outdir, "prompt_tokens.mem"), "w") as f:
        for val in prompt_tokens:
            f.write(f"{val:04x}\n")
        # Pad up to T
        for _ in range(T - len(prompt_tokens)):
            f.write("0000\n")

    # 5. Bit-Exact Autoregressive Generation Simulation
    generated_tokens = list(prompt_tokens)
    print(f"Starting Autoregressive Golden Generation for Prompt (length {len(prompt_tokens)}): {prompt_tokens}")

    for step in range(len(prompt_tokens) - 1, max_gen_len - 1):
        cur_len = len(generated_tokens)
        # Pad current sequence to SEQ_LEN with 0
        seq = [generated_tokens[i] if i < cur_len else 0 for i in range(T)]

        # 1. Embedding Layer
        buf_a = []
        for i in range(T):
            tid = seq[i]
            summed = [clamp8(token_embed[tid][c] + pos_embed[i][c]) for c in range(DM)]
            buf_a.append(layernorm_row(summed, gamma, beta, epsilon=1, mult=1, shift=8))

        # 2. Layer 0 Decoder Block
        buf_b = compute_decoder_layer_golden(
            buf_a, Wq_layers[0], Wk_layers[0], Wv_layers[0], Wo_layers[0],
            gamma, beta, W1_layers[0], b1_layers[0], W2_layers[0], b2_layers[0], gamma, beta,
            proj_shift=1, scale_shift=2, wo_shift=3, ln1_shift=8, fc1_shift=3, fc2_shift=3, ln2_shift=8
        )

        # 3. Layer 1 Decoder Block
        layer1_out = compute_decoder_layer_golden(
            buf_b, Wq_layers[1], Wk_layers[1], Wv_layers[1], Wo_layers[1],
            gamma, beta, W1_layers[1], b1_layers[1], W2_layers[1], b2_layers[1], gamma, beta,
            proj_shift=1, scale_shift=2, wo_shift=3, ln1_shift=8, fc1_shift=3, fc2_shift=3, ln2_shift=8
        )

        # 4. LM Head on current token position `step`
        token_vec = layer1_out[step]
        logits = [sum(token_vec[c] * W_lm[c][v] for c in range(DM)) + b_lm[v] for v in range(V)]

        best_token = 0
        best_logit = logits[0]
        for v in range(1, V):
            if logits[v] > best_logit:
                best_logit = logits[v]
                best_token = v

        generated_tokens.append(best_token)
        print(f"  Step {step}: cur_pos={step} -> predicted next token {best_token} (logit={best_logit})")

    with open(os.path.join(args.outdir, "expected_tokens.mem"), "w") as f:
        for val in generated_tokens:
            f.write(f"{val:04x}\n")
        for _ in range(T - len(generated_tokens)):
            f.write("0000\n")

    print(f"\nGenerated TinyStories Weights in '{args.outdir}'")
    print(f"Total Sequence: {generated_tokens}")


if __name__ == "__main__":
    main()
