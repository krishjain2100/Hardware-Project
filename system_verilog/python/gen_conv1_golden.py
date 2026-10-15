#!/usr/bin/env python3
"""Generate deterministic Conv1 input/weights/bias files and a golden output."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEM = ROOT / "mem"
MEM.mkdir(exist_ok=True)
H = W = 32
K = 5
OC = 6
P = 16
OH = OW = 28

image = [((i * 3) % 17) - 8 for i in range(H * W)]
weights = [[((oc * 5 + k * 3) % 5) - 2 if oc < OC else 0 for oc in range(P)]
           for k in range(K * K)]
bias = [oc - 2 if oc < OC else 0 for oc in range(P)]

def packed(values, bits):
    value = 0
    for lane, x in enumerate(values):
        value |= (x & ((1 << bits) - 1)) << (lane * bits)
    return f"{value:0{(len(values) * bits + 3) // 4}x}"

with (MEM / "tb_conv1_input.hex").open("w") as f:
    for base in range(0, len(image), P):
        f.write(packed(image[base:base + P], 8) + "\n")

with (MEM / "tb_conv1_weights.hex").open("w") as f:
    for row in weights:
        f.write(packed(row, 8) + "\n")

with (MEM / "tb_conv1_bias.hex").open("w") as f:
    f.write(packed(bias, 32) + "\n")

with (MEM / "tb_conv1_expected.hex").open("w") as f:
    for oy in range(OH):
        for ox in range(OW):
            out = []
            for oc in range(P):
                total = bias[oc]
                if oc < OC:
                    for ky in range(K):
                        for kx in range(K):
                            total += image[(oy + ky) * W + ox + kx] * weights[ky * K + kx][oc]
                # Match lenet post_proc: identity scaling with int8 saturation.
                quantized = max(-128, min(127, total))
                out.append(quantized & 0xff)
            # ReLU is currently bypassed in lenet for this test.
            f.write(packed(out, 8) + "\n")

print(f"generated Conv1 golden files in {MEM}")
