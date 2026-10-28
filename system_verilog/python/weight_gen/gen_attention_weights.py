#!/usr/bin/env python3
"""
gen_attention_weights.py
Generates W_Q, W_K and W_V weight hex files and golden outputs for
attention_core.sv (one head, layer 0, no mask).

Weight format is identical to existing mlp_core ROM files:
  - Each file has DK_GROUPS * D_MODEL hex lines (DV_GROUPS for W_V).
  - Line (dk_group * D_MODEL + d_idx) holds P int8 weights packed as a
    (P*8)-bit little-endian hex word (lane 0 in the least-significant byte).
  - Semantics: W[d_idx][dk_group*P + lane] = weights[line][lane]

Golden files:
  - attention_scores_golden.hex: raw S = Q·Kᵀ (int32, row-major)
  - attention_out_golden.hex:    module output O = A·V (int8, row-major)

Usage:
  python3 gen_attention_weights.py \
      --seq-len 16 --d-model 16 --d-k 16 --p 16 \
      [--proj-shift 1] [--scale-shift 7] [--seed 42] [--outdir .]
"""

import argparse
import math
import numpy as np
import os

from gen_mhsa_weights import softmax_row

def write_packed_hex(path: str, weights: np.ndarray, P: int) -> None:
    """
    weights: shape (D_MODEL, D_K), dtype int8
    Writes DK_GROUPS * D_MODEL hex lines.
    """
    D_MODEL, D_K = weights.shape
    DK_GROUPS = (D_K + P - 1) // P
    lines = []
    for dk_grp in range(DK_GROUPS):
        for d_idx in range(D_MODEL):
            start_col = dk_grp * P
            end_col = min(start_col + P, D_K)
            row = weights[d_idx, start_col:end_col]
            # Pack as little-endian: lane 0 = LSB
            word = 0
            for lane, val in enumerate(row):
                word |= (int(val) & 0xFF) << (lane * 8)
            nibbles = P * 2   # 2 hex digits per byte
            lines.append(f"{word:0{nibbles}x}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Wrote {len(lines)} lines → {path}")


def gen_golden(X: np.ndarray, Wq: np.ndarray, Wk: np.ndarray, Wv: np.ndarray,
               proj_shift: int, scale_shift: int):
    """
    Compute attention_core's datapath in Python, matching the RTL integer arithmetic.
    Q, K, V = clamp(round((X @ W) >> proj_shift), -128, 127)   [int8, post_proc]
    S       = Q @ K.T                                          [int32 score RAM]
    A       = softmax(S >> scale_shift)                        [int8, 127 = 1.0]
    O       = clamp(round((A @ V) >> 7), -128, 127)            [int8, module output]
    """
    def requant(acc, shift):
        if shift > 0:
            # arithmetic right shift with rounding (same as post_proc)
            acc = (acc + (1 << (shift - 1))) >> shift
        return np.clip(acc, -128, 127)

    def project(X, W):
        return requant(X.astype(np.int32) @ W.astype(np.int32), proj_shift)

    Q = project(X, Wq)
    K = project(X, Wk)
    V = project(X, Wv)
    S = Q @ K.T
    A = np.array([softmax_row([int(v) for v in row]) for row in S >> scale_shift],
                 dtype=np.int32)
    O = requant(A @ V, 7)
    return S, O


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len",  type=int, default=16)
    ap.add_argument("--d-model",  type=int, default=16)
    ap.add_argument("--d-k",      type=int, default=16)
    ap.add_argument("--d-v",      type=int, help="value dimension (default: --d-k)")
    ap.add_argument("--p",        type=int, default=16)
    ap.add_argument("--proj-shift", type=int, default=1,
                    help="PROJ_SHIFT parameter (int32→int8 right shift after projection)")
    ap.add_argument("--scale-shift", type=int, default=7,
                    help="SCALE_SHIFT parameter (score right shift before softmax)")
    ap.add_argument("--seed",     type=int, default=42)
    ap.add_argument("--outdir",   type=str, default="mem/blocks/attention")
    args = ap.parse_args()

    T, D_M, D_K, P = args.seq_len, args.d_model, args.d_k, args.p
    D_V = args.d_v or D_K

    rng = np.random.default_rng(args.seed)

    # Small integer weights keep int32 accumulators from overflowing.
    scale = max(1, int(math.sqrt(D_M)))
    X  = rng.integers(-scale, scale+1, size=(T,  D_M), dtype=np.int8)
    Wq = rng.integers(-scale, scale+1, size=(D_M, D_K), dtype=np.int8)
    Wk = rng.integers(-scale, scale+1, size=(D_M, D_K), dtype=np.int8)
    Wv = rng.integers(-scale, scale+1, size=(D_M, D_V), dtype=np.int8)

    os.makedirs(args.outdir, exist_ok=True)

    wq_path = os.path.join(args.outdir, "attention_wq.hex")
    wk_path = os.path.join(args.outdir, "attention_wk.hex")
    wv_path = os.path.join(args.outdir, "attention_wv.hex")
    x_path  = os.path.join(args.outdir, "attention_x.hex")
    s_path  = os.path.join(args.outdir, "attention_scores_golden.txt")

    write_packed_hex(wq_path, Wq, P)
    write_packed_hex(wk_path, Wk, P)
    write_packed_hex(wv_path, Wv, P)

    # Write X as flat hex (one int8 per line, for the testbench to load)
    with open(x_path, "w") as f:
        for val in X.flatten():
            f.write(f"{int(val) & 0xFF:02x}\n")
    print(f"  Wrote {T*D_M} lines → {x_path}")

    # Golden reference scores and outputs
    S, O = gen_golden(X, Wq, Wk, Wv, args.proj_shift, args.scale_shift)
    s_hex_path = os.path.join(args.outdir, "attention_scores_golden.hex")
    with open(s_hex_path, "w") as f:
        for val in S.flatten():
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")
    print(f"  Wrote {T*T} lines → {s_hex_path}")

    o_hex_path = os.path.join(args.outdir, "attention_out_golden.hex")
    with open(o_hex_path, "w") as f:
        for val in O.flatten():
            f.write(f"{int(val) & 0xFF:02x}\n")
    print(f"  Wrote {T*D_V} lines → {o_hex_path}")

    with open(s_path, "w") as f:
        f.write(f"// Golden S = Q·Kᵀ  shape ({T}, {T})  int32\n")
        for i in range(T):
            row = "  ".join(f"{int(v):10d}" for v in S[i])
            f.write(f"// row {i:2d}: {row}\n")
    print(f"  Wrote golden scores → {s_path}")

    print(f"\nInstantiate attention_core with:")
    print(f"  SEQ_LEN={T}, D_MODEL={D_M}, D_K={D_K}, D_V={D_V}, P={P}")
    print(f"  PROJ_SHIFT={args.proj_shift}, SCALE_SHIFT={args.scale_shift}")
    print(f"  WQ_FILE=\"{os.path.abspath(wq_path)}\"")
    print(f"  WK_FILE=\"{os.path.abspath(wk_path)}\"")
    print(f"  WV_FILE=\"{os.path.abspath(wv_path)}\"")


if __name__ == "__main__":
    main()
