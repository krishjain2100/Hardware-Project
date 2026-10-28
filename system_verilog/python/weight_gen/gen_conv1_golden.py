#!/usr/bin/env python3
"""Generate deterministic Conv1 input/weights/bias files and a golden output.

ROMs use lenet's Conv1 layout: L = ceil(6 / ceil(6/P)) lanes per output
group, and one ROM row holds KP consecutive terms of a kernel row (term i in
lanes i*L..i*L+L-1). The golden is Conv1 -> post_proc -> ReLU as it streams
into Pool1, one row per (position, group).
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MEM = ROOT / "mem" / "lenet"
MEM.mkdir(parents=True, exist_ok=True)
H = W = 32
K = 5
OC = 6
OH = OW = 28

ap = argparse.ArgumentParser()
ap.add_argument("--p", type=int, default=16)
ap.add_argument("--kpar", type=int, default=5, help="lenet C1_K_PAR")
args = ap.parse_args()
P = args.p
KP = args.kpar
GROUPS = (OC + P - 1) // P
L = (OC + GROUPS - 1) // GROUPS

image = [((i * 3) % 17) - 8 for i in range(H * W)]
weights = [[((oc * 5 + k * 3) % 5) - 2 for oc in range(OC)] for k in range(K * K)]
bias = [oc - 2 for oc in range(OC)]

def packed(values, bits):
    value = 0
    for lane, x in enumerate(values):
        value |= (x & ((1 << bits) - 1)) << (lane * bits)
    return f"{value:0{(len(values) * bits + 3) // 4}x}"

def lanes(values, group):
    return [values[group * L + l] if group * L + l < OC else 0 for l in range(L)]

with (MEM / "tb_conv1_input.hex").open("w") as f:
    for base in range(0, len(image), P):
        row = image[base:base + P]
        f.write(packed(row + [0] * (P - len(row)), 8) + "\n")

with (MEM / "tb_conv1_weights.hex").open("w") as f:
    for group in range(GROUPS):
        for ky in range(K):
            for chunk in range((K + KP - 1) // KP):
                row = []
                for i in range(KP):
                    kx = chunk * KP + i
                    row += lanes(weights[ky * K + kx], group) if kx < K else [0] * L
                f.write(packed(row, 8) + "\n")

with (MEM / "tb_conv1_bias.hex").open("w") as f:
    for group in range(GROUPS):
        f.write(packed(lanes(bias, group), 32) + "\n")

with (MEM / "tb_conv1_expected.hex").open("w") as f:
    for oy in range(OH):
        for ox in range(OW):
            out = []
            for oc in range(OC):
                total = bias[oc]
                for ky in range(K):
                    for kx in range(K):
                        total += image[(oy + ky) * W + ox + kx] * weights[ky * K + kx][oc]
                # Match lenet post_proc: identity scaling with int8 saturation,
                # followed by packed ReLU.
                quantized = max(-128, min(127, total))
                out.append(max(0, quantized))
            for group in range(GROUPS):
                f.write(packed(lanes(out, group), 8) + "\n")

print(f"generated Conv1 golden files in {MEM} (P={P}, lanes={L}, K_PAR={KP})")
