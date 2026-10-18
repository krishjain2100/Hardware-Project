#!/usr/bin/env python3
"""
gen_attention_weights.py
Generates W_Q and W_K weight hex files for attention_core.sv.

Weight format is identical to existing mlp_core ROM files:
  - Each file has DK_GROUPS * D_MODEL hex lines.
  - Line (dk_group * D_MODEL + d_idx) holds P int8 weights packed as a
    (P*8)-bit little-endian hex word (lane 0 in the least-significant byte).
  - Semantics: W[d_idx][dk_group*P + lane] = weights[line][lane]

Usage:
  python3 gen_attention_weights.py \
      --seq-len 8 --d-model 16 --d-k 16 --p 16 \
      [--seed 42] [--outdir .]
"""

import argparse
import math
import numpy as np
import os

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


def gen_golden(X: np.ndarray, Wq: np.ndarray, Wk: np.ndarray,
               proj_shift: int) -> np.ndarray:
    """
    Compute S = Q·Kᵀ in Python, matching the RTL integer arithmetic.
    Q = clamp(round((X @ Wq) >> proj_shift), -128, 127)  [int8]
    K = clamp(round((X @ Wk) >> proj_shift), -128, 127)  [int8]
    S = Q @ K.T                                           [int32]
    """
    def project(X, W, shift):
        acc = X.astype(np.int32) @ W.astype(np.int32)   # (T, D_K) int32
        if shift > 0:
            # arithmetic right shift with rounding (same as post_proc)
            rounded = acc + (1 << (shift - 1))
            acc = rounded >> shift
        return np.clip(acc, -128, 127).astype(np.int8)

    Q = project(X, Wq, proj_shift)
    K = project(X, Wk, proj_shift)
    S = Q.astype(np.int32) @ K.astype(np.int32).T
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len",  type=int, default=8)
    ap.add_argument("--d-model",  type=int, default=16)
    ap.add_argument("--d-k",      type=int, default=16)
    ap.add_argument("--p",        type=int, default=16)
    ap.add_argument("--proj-shift", type=int, default=0,
                    help="PROJ_SHIFT parameter (int32→int8 right shift after projection)")
    ap.add_argument("--seed",     type=int, default=42)
    ap.add_argument("--outdir",   type=str, default=".")
    args = ap.parse_args()

    T, D_M, D_K, P = args.seq_len, args.d_model, args.d_k, args.p

    rng = np.random.default_rng(args.seed)

    # Small integer weights keep int32 accumulators from overflowing.
    scale = max(1, int(math.sqrt(D_M)))
    X  = rng.integers(-scale, scale+1, size=(T,  D_M), dtype=np.int8)
    Wq = rng.integers(-scale, scale+1, size=(D_M, D_K), dtype=np.int8)
    Wk = rng.integers(-scale, scale+1, size=(D_M, D_K), dtype=np.int8)

    os.makedirs(args.outdir, exist_ok=True)

    wq_path = os.path.join(args.outdir, "attention_wq.hex")
    wk_path = os.path.join(args.outdir, "attention_wk.hex")
    x_path  = os.path.join(args.outdir, "attention_x.hex")
    s_path  = os.path.join(args.outdir, "attention_scores_golden.txt")

    write_packed_hex(wq_path, Wq, P)
    write_packed_hex(wk_path, Wk, P)

    # Write X as flat hex (one int8 per line, for the testbench to load)
    with open(x_path, "w") as f:
        for val in X.flatten():
            f.write(f"{int(val) & 0xFF:02x}\n")
    print(f"  Wrote {T*D_M} lines → {x_path}")

    # Golden reference scores
    S = gen_golden(X, Wq, Wk, args.proj_shift)
    s_hex_path = os.path.join(args.outdir, "attention_scores_golden.hex")
    with open(s_hex_path, "w") as f:
        for val in S.flatten():
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")
    print(f"  Wrote {T*T} lines → {s_hex_path}")

    with open(s_path, "w") as f:
        f.write(f"// Golden S = Q·Kᵀ  shape ({T}, {T})  int32\n")
        for i in range(T):
            row = "  ".join(f"{int(v):10d}" for v in S[i])
            f.write(f"// row {i:2d}: {row}\n")
    print(f"  Wrote golden scores → {s_path}")

    print(f"\nInstantiate attention_core with:")
    print(f"  SEQ_LEN={T}, D_MODEL={D_M}, D_K={D_K}, P={P}")
    print(f"  PROJ_SHIFT={args.proj_shift}")
    print(f"  WQ_FILE=\"{os.path.abspath(wq_path)}\"")
    print(f"  WK_FILE=\"{os.path.abspath(wk_path)}\"")


if __name__ == "__main__":
    main()
