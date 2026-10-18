#!/usr/bin/env python3
"""
gen_sst2_top_weights.py

Generates .mem files for the complete SST-2 Sentiment Analysis Transformer top:
  - token_embed.mem (VOCAB_SIZE x D_MODEL INT8)
  - pos_embed.mem   (SEQ_LEN x D_MODEL INT8)
  - w_cls.mem       (D_MODEL x 2 INT8)
  - b_cls.mem       (2 INT32)
  - encoder weights: WQ, WK, WV, WO, LN1, W1, B1, W2, B2, LN2
"""

import os
import math
import argparse
import numpy as np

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

def write_packed_bias(path, bias_vec, P):
    N = len(bias_vec)
    padded_len = ((N + P - 1) // P) * P
    padded = np.zeros(padded_len, dtype=np.int32)
    padded[:N] = bias_vec

    with open(path, "w") as f:
        for g in range(padded_len // P):
            chunk = padded[g * P : (g + 1) * P]
            hex_str = "".join(f"{int(val) & 0xFFFFFFFF:08x}" for val in reversed(chunk))
            f.write(hex_str + "\n")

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
    rng = np.random.default_rng(args.seed)
    scale = max(1, int(math.sqrt(DM)))

    # 1. Embeddings
    token_embed = rng.integers(-scale, scale + 1, size=(V, DM), dtype=np.int8)
    pos_embed   = rng.integers(-scale, scale + 1, size=(T, DM), dtype=np.int8)
    write_packed_hex(os.path.join(args.outdir, "token_embed.mem"), token_embed, P)
    write_packed_hex(os.path.join(args.outdir, "pos_embed.mem"), pos_embed, P)

    # 2. Classifier Head
    # Shape: 2 * DM elements (neg weights then pos weights)
    w_cls_neg = rng.integers(-scale, scale + 1, size=(DM,), dtype=np.int8)
    w_cls_pos = rng.integers(-scale, scale + 1, size=(DM,), dtype=np.int8)
    w_cls = np.concatenate([w_cls_neg, w_cls_pos])
    with open(os.path.join(args.outdir, "w_cls.mem"), "w") as f:
        for val in w_cls:
            f.write(f"{int(val) & 0xFF:02x}\n")

    b_cls = np.array([10, 20], dtype=np.int32)
    with open(os.path.join(args.outdir, "b_cls.mem"), "w") as f:
        f.write(f"{int(b_cls[0]) & 0xFFFFFFFF:08x}\n")
        f.write(f"{int(b_cls[1]) & 0xFFFFFFFF:08x}\n")

    # 3. Encoder Block Weights
    Wq = rng.integers(-scale, scale + 1, size=(DM, DK), dtype=np.int8)
    Wk = rng.integers(-scale, scale + 1, size=(DM, DK), dtype=np.int8)
    Wv = rng.integers(-scale, scale + 1, size=(DM, DV), dtype=np.int8)
    Wo = rng.integers(-scale, scale + 1, size=(DM, DM), dtype=np.int8)

    write_packed_hex(os.path.join(args.outdir, "top_wq.mem"), Wq, P)
    write_packed_hex(os.path.join(args.outdir, "top_wk.mem"), Wk, P)
    write_packed_hex(os.path.join(args.outdir, "top_wv.mem"), Wv, P)
    write_packed_hex(os.path.join(args.outdir, "top_wo.mem"), Wo, P)

    gamma = np.ones(DM, dtype=np.int32)
    beta  = np.zeros(DM, dtype=np.int32)

    with open(os.path.join(args.outdir, "top_ln1_gamma.mem"), "w") as f:
        for val in gamma: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "top_ln1_beta.mem"), "w") as f:
        for val in beta: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    W1 = rng.integers(-scale, scale + 1, size=(DM, DFF), dtype=np.int8)
    b1 = rng.integers(-scale, scale + 1, size=(DFF,), dtype=np.int32)
    W2 = rng.integers(-scale, scale + 1, size=(DFF, DM), dtype=np.int8)
    b2 = rng.integers(-scale, scale + 1, size=(DM,), dtype=np.int32)

    write_packed_hex(os.path.join(args.outdir, "top_w1.mem"), W1, P)
    write_packed_bias(os.path.join(args.outdir, "top_b1.mem"), b1, P)
    write_packed_hex(os.path.join(args.outdir, "top_w2.mem"), W2, P)
    write_packed_bias(os.path.join(args.outdir, "top_b2.mem"), b2, P)

    with open(os.path.join(args.outdir, "top_ln2_gamma.mem"), "w") as f:
        for val in gamma: f.write(f"{int(val) & 0xFF:02x}\n")
    with open(os.path.join(args.outdir, "top_ln2_beta.mem"), "w") as f:
        for val in beta: f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

    print(f"Generated SST-2 Top .mem files in {args.outdir}")

if __name__ == "__main__":
    main()
