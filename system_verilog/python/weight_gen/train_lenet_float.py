#!/usr/bin/env python3
"""Float reference for LeNet: the same network as train_weights.py, trained in
plain float32 (no rounding, no activation clamp, no shifts).

Same input as the hardware (MNIST pixels scaled to 0..15, padded to 32x32), same
epochs, batch size and seed. Only used to compare against the int8 model; it is
not exported to the hardware. Writes mem/lenet/float/{checkpoint.pt,metrics.json}.

  python python/weight_gen/train_lenet_float.py
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from train_weights import dataset

ROOT = Path(__file__).resolve().parents[2]


class LeNetFloat(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, 5)
        self.c2 = nn.Conv2d(6, 16, 5)
        self.c3 = nn.Conv2d(16, 120, 5)
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)

    def forward(self, image_u8):
        # same preprocessing as the hardware: uint8 -> 0..15, pad 2, then /15
        x = ((image_u8.float() * 15 + 127) // 255).unsqueeze(1) / 15
        x = F.pad(x, (2, 2, 2, 2))
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = F.relu(self.c3(x)).flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def accuracy(model, data, batch=1000):
    images, labels = data.tensors
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(images[i:i + batch]).argmax(1) for i in range(0, len(images), batch)])
    return (pred == labels).float().mean().item(), pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT.parent / "data/mnist/MNIST/raw")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--outdir", type=Path, default=ROOT / "mem/lenet/float")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    train = dataset(args.data_dir, True, False)
    test = dataset(args.data_dir, False, False)
    loader = torch.utils.data.DataLoader(train, batch_size=args.batch_size, shuffle=True)
    model = LeNetFloat()
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for images, labels in loader:
            optim.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optim.step()
            total += float(loss) * len(labels)
        acc, _ = accuracy(model, test)
        print(f"epoch {epoch + 1}/{args.epochs} loss={total / len(train):.4f} test={acc:.2%}", flush=True)

    acc, pred = accuracy(model, test)
    args.outdir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.outdir / "checkpoint.pt")
    metrics = {"accuracy": acc, "correct": int(round(acc * len(pred))), "test_images": len(pred),
               "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, "seed": args.seed,
               "first_four_predictions": pred[:4].tolist()}
    (args.outdir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"float test accuracy: {metrics['correct']}/{len(pred)} = {acc:.2%}")
    print(f"first 4 test images predicted {pred[:4].tolist()}")


if __name__ == "__main__":
    main()
