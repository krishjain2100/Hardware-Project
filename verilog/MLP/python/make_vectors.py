"""Generate testbench input + golden output files from the Fashion-MNIST test set.

  python make_vectors.py --idx 123              # demo: one image, prints PyTorch outputs
  python make_vectors.py --start 0 --count 100  # regression over many images

Writes to mem/: inputs.hex, exp_l1.hex, exp_l2.hex, exp_logits.hex, exp_pred.hex,
labels.hex, num_img.txt. For a single image also writes out/torch_{l1,l2,logits}.txt
(same format as the testbench's out/hw_*.txt dumps).
"""
import os
import argparse
import torch
from qmodel import (MLP, QuantMLP, CLASSES, MODEL_DIR, MEM_DIR, OUT_DIR,
                    load_fmnist, quantize_input, input_to_float)


def write_hex(path, values, digits):
    mask = (1 << (4 * digits)) - 1
    with open(path, "w") as f:
        for v in values:
            f.write(f"{int(v) & mask:0{digits}x}\n")


def write_dec(path, values):
    with open(path, "w") as f:
        for v in values:
            f.write(f"{int(v)}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, help="single test-set image index (demo mode)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=1)
    args = ap.parse_args()
    if args.idx is not None:
        args.start, args.count = args.idx, 1

    xte_u8, yte = load_fmnist(train=False)
    sel = slice(args.start, args.start + args.count)
    xq = quantize_input(xte_u8[sel])
    labels = yte[sel]

    qp = torch.load(os.path.join(MODEL_DIR, "qparams.pt"))
    h1, h2, logits = QuantMLP(qp)(xq)
    pred = logits.argmax(1)

    os.makedirs(MEM_DIR, exist_ok=True)
    write_hex(os.path.join(MEM_DIR, "inputs.hex"), xq.flatten(), 2)
    write_hex(os.path.join(MEM_DIR, "exp_l1.hex"), h1.flatten(), 2)
    write_hex(os.path.join(MEM_DIR, "exp_l2.hex"), h2.flatten(), 2)
    write_hex(os.path.join(MEM_DIR, "exp_logits.hex"), logits.flatten(), 8)
    write_hex(os.path.join(MEM_DIR, "exp_pred.hex"), pred, 2)
    write_hex(os.path.join(MEM_DIR, "labels.hex"), labels, 2)
    with open(os.path.join(MEM_DIR, "num_img.txt"), "w") as f:
        f.write(f"{args.count}\n")

    if args.count == 1:
        os.makedirs(OUT_DIR, exist_ok=True)
        write_dec(os.path.join(OUT_DIR, "torch_l1.txt"), h1[0])
        write_dec(os.path.join(OUT_DIR, "torch_l2.txt"), h2[0])
        write_dec(os.path.join(OUT_DIR, "torch_logits.txt"), logits[0])

        model = MLP()
        model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "mlp_fp32.pt")))
        model.eval()
        with torch.no_grad():
            flog = model(input_to_float(xq))[0]
        print(f"Test image #{args.start}   label = {labels[0].item()} ({CLASSES[labels[0]]})")
        print(f"{'class':>3} {'name':<12} {'float logit':>12} {'int32 logit':>12} {'dequant':>10}")
        for c in range(len(CLASSES)):
            print(f"{c:>3} {CLASSES[c]:<12} {flog[c].item():12.4f} {logits[0, c].item():12d} "
                  f"{logits[0, c].item() * qp['logit_scale']:10.4f}")
        print(f"float pred = {flog.argmax().item()}   int8 pred = {pred[0].item()} ({CLASSES[pred[0]]})")
        print("layer-2 output (int8, 128):", h2[0].tolist())
    else:
        acc = (pred == labels).float().mean().item()
        print(f"images {args.start}..{args.start + args.count - 1}: int8 model accuracy {acc * 100:.2f}%")
    print(f"vectors written to {MEM_DIR} (NUM_IMG = {args.count})")


if __name__ == "__main__":
    main()
