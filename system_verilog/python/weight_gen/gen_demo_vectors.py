#!/usr/bin/env python3
"""Generate the trained FashionMNIST vectors for the demo testbenches (demo/tb).

Uses the same int8 model as export_mlp_tables.py and writes mem/demo/:
  l{0,1,2}_w_p{P}.hex, l{0,1,2}_b_p{P}.hex   packed weights and biases for each P
  net_img/h1/h2/logits/pred/label.hex          NUM_IMG test images through mlp_net
  fc2_in/raw/out.hex                           FC2 alone (mlp_core demo)
  mm_a/b/c.hex, mm_bias.hex                    C = h2 x W3^T (matmul demo)
The images are the first test images of NUM_IMG different classes.
"""
from pathlib import Path
from export_mlp_tables import load_model, quantize, load_fmnist, quantize_input

DEMO_DIR = Path(__file__).resolve().parents[2] / "mem" / "demo"
P_LIST = (4, 8, 16)
NUM_IMG = 4


def write_values(path, values, bits):
    """One value per line, two's complement."""
    mask = (1 << bits) - 1
    path.write_text("".join(f"{int(v) & mask:0{bits // 4}x}\n" for v in values))


def write_packed(path, rows, bits):
    """One word per line, element 0 in the least-significant bits."""
    mask = (1 << bits) - 1
    words = (sum((int(v) & mask) << (i * bits) for i, v in enumerate(row)) for row in rows)
    path.write_text("".join(f"{w:0{len(rows[0]) * bits // 4}x}\n" for w in words))


def main():
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    Wq, bq, Ms, Ss = quantize(load_model())
    (DEMO_DIR / "mlp_quant.env").write_text(
        f"M0={Ms[0]}\nS0={Ss[0]}\nM1={Ms[1]}\nS1={Ss[1]}\n"
    )
    W = [w.long() for w in Wq]
    b = [x.long() for x in bq]

    # ROMs as mlp_core reads them: output group g, input k, lane p
    for P in P_LIST:
        for l in range(3):
            Wl, bl = W[l].tolist(), b[l].tolist()
            N, K = len(Wl), len(Wl[0])
            groups = range((N + P - 1) // P)
            w_rows = [[Wl[g * P + p][k] if g * P + p < N else 0 for p in range(P)]
                      for g in groups for k in range(K)]
            b_rows = [[bl[g * P + p] if g * P + p < N else 0 for p in range(P)] for g in groups]
            write_packed(DEMO_DIR / f"l{l}_w_p{P}.hex", w_rows, 8)
            write_packed(DEMO_DIR / f"l{l}_b_p{P}.hex", b_rows, 32)

    xte_u8, yte = load_fmnist(train=False)
    idx, classes = [], set()
    for i, y in enumerate(yte.tolist()):
        if y not in classes:
            idx.append(i)
            classes.add(y)
        if len(idx) == NUM_IMG:
            break
    x = quantize_input(xte_u8[idx])
    labels = yte[idx]

    # int8 network, same arithmetic as mlp_net: requant with round-half-up,
    # ReLU fused into the [0, 127] clamp, int32 logits
    acc1 = x @ W[0].T + b[0]
    h1 = ((acc1 * Ms[0] + (1 << (Ss[0] - 1))) >> Ss[0]).clamp(0, 127)
    acc2 = h1 @ W[1].T + b[1]
    h2 = ((acc2 * Ms[1] + (1 << (Ss[1] - 1))) >> Ss[1]).clamp(0, 127)
    c = h2 @ W[2].T
    logits = c + b[2]
    pred = logits.argmax(1)

    write_values(DEMO_DIR / "net_img.hex", x.flatten().tolist(), 8)
    write_values(DEMO_DIR / "net_h1.hex", h1.flatten().tolist(), 8)
    write_values(DEMO_DIR / "net_h2.hex", h2.flatten().tolist(), 8)
    write_values(DEMO_DIR / "net_logits.hex", logits.flatten().tolist(), 32)
    write_values(DEMO_DIR / "net_pred.hex", pred.tolist(), 8)
    write_values(DEMO_DIR / "net_label.hex", labels.tolist(), 8)

    write_values(DEMO_DIR / "fc2_in.hex", h1.flatten().tolist(), 8)
    write_values(DEMO_DIR / "fc2_raw.hex", acc2.flatten().tolist(), 32)
    write_values(DEMO_DIR / "fc2_out.hex", h2.flatten().tolist(), 8)

    write_values(DEMO_DIR / "mm_a.hex", h2.flatten().tolist(), 8)
    write_values(DEMO_DIR / "mm_b.hex", W[2].T.flatten().tolist(), 8)
    write_values(DEMO_DIR / "mm_c.hex", c.flatten().tolist(), 32)
    write_values(DEMO_DIR / "mm_bias.hex", b[2].tolist(), 32)

    print(f"test images {idx}, labels {labels.tolist()}, predictions {pred.tolist()}")
    for i in range(NUM_IMG):
        print(f"  image {i} logits: {logits[i].tolist()}")
    print(f"wrote demo vectors to {DEMO_DIR}")


if __name__ == "__main__":
    main()
