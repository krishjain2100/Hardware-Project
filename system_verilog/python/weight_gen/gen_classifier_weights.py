#!/usr/bin/env python3
"""
gen_classifier_weights.py

Generates weights and biases for testing classifier_head.sv:
  W_neg = +1 for all D lanes
  W_pos = -1 for all D lanes
  B_neg = 10
  B_pos = 20
"""

import os
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-model", type=int, default=16)
    ap.add_argument("--outdir", type=str, default="mem/blocks/classifier")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    w_path = os.path.join(args.outdir, "cls_w.hex")
    b_path = os.path.join(args.outdir, "cls_b.hex")

    with open(w_path, "w") as f:
        # W_neg (all +1)
        for _ in range(args.d_model):
            f.write("01\n")
        # W_pos (all -1 -> 0xff)
        for _ in range(args.d_model):
            f.write("ff\n")

    with open(b_path, "w") as f:
        f.write("0000000a\n") # B_neg = 10
        f.write("00000014\n") # B_pos = 20

    print(f"Generated {w_path} and {b_path}")

if __name__ == "__main__":
    main()
