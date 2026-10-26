#!/usr/bin/env python3
"""Export FashionMNIST MLP weights and packed biases for mlp_core (P=16)."""
import os, sys
from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parents[2]
MLP_DIR = BASE_DIR / "verilog" / "MLP"
sys.path.insert(0, str(MLP_DIR / "python"))

from qmodel import MLP, QuantMLP, DIMS, IN_QMAX, load_fmnist, quantize_input, input_to_float
from quantize_export import requant_params, CALIB_SAMPLES, CALIB_PCT

P = 16
OUT_DIR = BASE_DIR / "system_verilog" / "mem" / "mlp"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def pack_line(values, bits):
    mask = (1 << bits) - 1
    word = sum((int(v) & mask) << (i * bits) for i, v in enumerate(values))
    return f"{word:0{P * bits // 4}x}"

def main():
    model = MLP()
    model.load_state_dict(torch.load(MLP_DIR / "models" / "mlp_fp32.pt"))
    model.eval()
    layers = [model.fc1, model.fc2, model.fc3]

    xtr_u8, _ = load_fmnist(train=True)
    xte_u8, yte = load_fmnist(train=False)
    xte_q = quantize_input(xte_u8)

    with torch.no_grad():
        h1, h2, _ = model(input_to_float(quantize_input(xtr_u8[:CALIB_SAMPLES])), return_hidden=True)
    act_scale = [1.0 / IN_QMAX]
    for h in (h1, h2):
        act_scale.append(torch.quantile(h.flatten(), CALIB_PCT).item() / 127)

    Wq, bq, Ms, Ss = [], [], [], []
    for l, fc in enumerate(layers):
        W = fc.weight.detach().double()
        b = fc.bias.detach().double()
        s_in = act_scale[l]
        s_w = W.abs().max().item() / 127
        s_b = s_in * s_w
        Wq.append((W / s_w).round().clamp(-128, 127).to(torch.int8))
        bq.append((b / s_b).round().to(torch.int32))
        if l < len(layers) - 1:
            M, S = requant_params(s_b / act_scale[l + 1])
            Ms.append(M)
            Ss.append(S)

    # Export each layer's weights and packed biases
    for l in range(3):
        W = Wq[l]
        N, K = W.shape
        G = (N + P - 1) // P
        
        # Weights: group g = 0..G-1, input k = 0..K-1, lane p = 0..P-1
        w_lines = []
        for g in range(G):
            for k in range(K):
                row = [W[g * P + p, k].item() if (g * P + p) < N else 0 for p in range(P)]
                w_lines.append(pack_line(row, 8))
        (OUT_DIR / f"l{l}_weights.hex").write_text("\n".join(w_lines) + "\n")
        print(f"Layer {l}: {N}x{K} -> {len(w_lines)} weight rows")

        # Biases: G groups, each P * 32-bit
        b = bq[l].tolist()
        b_lines = []
        for g in range(G):
            row = [b[g * P + p] if (g * P + p) < N else 0 for p in range(P)]
            b_lines.append(pack_line(row, 32))
        (OUT_DIR / f"l{l}_bias.hex").write_text("\n".join(b_lines) + "\n")
        print(f"Layer {l}: {G} bias rows")

    # Export test sample 0 for FashionMNIST
    test_img = xte_q[0].numpy().flatten()
    img_lines = []
    for base in range(0, len(test_img), P):
        row = test_img[base:base + P]
        img_lines.append(pack_line(row, 8))
    (OUT_DIR / "test_img.hex").write_text("\n".join(img_lines) + "\n")
    print(f"Wrote test_img.hex (label={yte[0].item()})")

if __name__ == "__main__":
    main()
