#!/usr/bin/env python3
"""Train the exact LeNet shape used by RTL, then export INT8/INT32 ROMs.

Forward training uses straight-through rounding at every RTL quantization
boundary, with mult=1 and shifts 0/2/4/3 at Conv1/Conv2/Conv3/FC1.
Activations are rounded, clamped to signed INT8, then ReLU and max pool. This script uses
the same order. Reported test accuracy is from the quantized PyTorch forward;
the image demo also checks exported ROMs against an independent integer model.
"""
from __future__ import annotations

import argparse
import gzip
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": (2051, 60000),
    "train-labels-idx1-ubyte.gz": (2049, 60000),
    "t10k-images-idx3-ubyte.gz": (2051, 10000),
    "t10k-labels-idx1-ubyte.gz": (2049, 10000),
}


def read_idx(path: Path, magic: int, count: int) -> np.ndarray:
    with gzip.open(path, "rb") as src:
        data = src.read()
    actual_magic, actual_count = struct.unpack_from(">II", data)
    if (actual_magic, actual_count) != (magic, count):
        raise ValueError(f"invalid MNIST IDX header in {path}")
    if magic == 2051:
        rows, cols = struct.unpack_from(">II", data, 8)
        if (rows, cols) != (28, 28):
            raise ValueError(f"expected 28x28 images, got {rows}x{cols}")
        array = np.frombuffer(data, dtype=np.uint8, offset=16)
        return array.reshape(count, 28, 28).copy()
    return np.frombuffer(data, dtype=np.uint8, offset=8).copy()


def dataset(data_dir: Path, train: bool, download: bool):
    names = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz") if train else \
            ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = data_dir / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"{path} missing; rerun with --download")
            urllib.request.urlretrieve(URL + name, path)
    images = read_idx(data_dir / names[0], *FILES[names[0]])
    labels = read_idx(data_dir / names[1], *FILES[names[1]])
    return torch.utils.data.TensorDataset(torch.from_numpy(images), torch.from_numpy(labels).long())


def ste_round(x):
    return x + (torch.round(x) - x).detach()


def weight_q(x):
    return ste_round(x.clamp(-128, 127))


def bias_q(x):
    return ste_round(x)


SHIFTS = {"c1": 0, "c2": 2, "c3": 4, "fc1": 3}


def activation_q(x, shift):
    scaled = x / (1 << shift)
    if shift:
        rounded = torch.floor((x + (1 << (shift-1))) / (1 << shift))
    else:
        rounded = torch.round(x)
    return (scaled + (rounded-scaled).detach()).clamp(0, 127)


class LeNetRTL(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, 5)
        self.c2 = nn.Conv2d(6, 16, 5)
        self.c3 = nn.Conv2d(16, 120, 5)
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)
        # Initialize in hardware integer units, then let STE training move
        # values across integer boundaries.
        for m in (self.c1, self.c2, self.c3, self.fc1, self.fc2):
            nn.init.normal_(m.weight, mean=0.0, std=0.7)
            nn.init.zeros_(m.bias)

    def forward(self, image_u8, return_stats=False):
        # Exact preprocessing used by the image demo: uint8 -> 0..15, pad 2.
        x = ((image_u8.float() * 15 + 127) // 255).unsqueeze(1)
        x = F.pad(x, (2, 2, 2, 2))
        stats = {}
        for layer in (self.c1, self.c2):
            name = "c1" if layer is self.c1 else "c2"
            x = F.conv2d(x, weight_q(layer.weight), bias_q(layer.bias))
            x = F.max_pool2d(activation_q(x, SHIFTS[name]), 2)
            if return_stats: stats[name] = (int((x==0).sum()), x.numel())
        x = activation_q(F.conv2d(x, weight_q(self.c3.weight), bias_q(self.c3.bias)), SHIFTS["c3"])
        if return_stats: stats["c3"] = (int((x==0).sum()), x.numel())
        x = x.flatten(1)
        x = activation_q(F.linear(x, weight_q(self.fc1.weight), bias_q(self.fc1.bias)), SHIFTS["fc1"])
        if return_stats: stats["fc1"] = (int((x==0).sum()), x.numel())
        logits = F.linear(x, weight_q(self.fc2.weight), bias_q(self.fc2.bias))
        return (logits, stats) if return_stats else logits


def pack(values, bits):
    word = sum((int(value) & ((1 << bits)-1)) << (i*bits) for i, value in enumerate(values))
    return f"{word:0{len(values)*bits//4}x}"


def export_layer(layer, name: str, p: int, kpar: int, outdir: Path):
    w = torch.round(layer.weight.detach()).clamp(-128, 127).to(torch.int32).cpu().numpy()
    b = torch.round(layer.bias.detach()).to(torch.int32).cpu().numpy()
    out_c = w.shape[0]
    groups = (out_c+p-1)//p
    lanes = (out_c+groups-1)//groups
    if w.ndim == 4:
        _, in_c, kernel, _ = w.shape
        flat = w.transpose(2, 3, 1, 0).reshape(kernel*kernel*in_c, out_c)
        terms_per_kernel_row = kernel*in_c
        chunks = (terms_per_kernel_row+kpar-1)//kpar
        rows = []
        for group in range(groups):
            for ky in range(kernel):
                for chunk in range(chunks):
                    values = []
                    for t in range(kpar):
                        term = chunk*kpar+t
                        for lane in range(lanes):
                            oc = group*lanes+lane
                            values.append(int(flat[ky*terms_per_kernel_row+term, oc])
                                          if term<terms_per_kernel_row and oc<out_c else 0)
                    rows.append(pack(values, 8))
    else:
        in_dim = w.shape[1]
        rows = []
        for group in range(groups):
            for term in range(in_dim):
                rows.append(pack([int(w[group*lanes+lane,term])
                                  if group*lanes+lane<out_c else 0
                                  for lane in range(lanes)], 8))
    bias_rows = [pack([int(b[group*lanes+lane]) if group*lanes+lane<out_c else 0
                       for lane in range(lanes)], 32) for group in range(groups)]
    (outdir / f"tb_{name}_weights.hex").write_text("\n".join(rows)+"\n")
    (outdir / f"tb_{name}_bias.hex").write_text("\n".join(bias_rows)+"\n")
    zeros = int((w==0).sum())
    return {"zero_weights": zeros, "total_weights": int(w.size),
            "zero_fraction": zeros/int(w.size), "lanes": lanes,
            "rom_rows": len(rows)}


def evaluate(model, loader, device, limit=None):
    model.eval()
    correct = total = 0
    activation_counts = {name:[0,0] for name in ("c1","c2","c3","fc1")}
    with torch.no_grad():
        for images, labels in loader:
            logits, batch_stats = model(images.to(device), return_stats=True)
            correct += int((logits.argmax(1).cpu()==labels).sum())
            total += len(labels)
            for name,(zeros,elements) in batch_stats.items():
                activation_counts[name][0] += zeros
                activation_counts[name][1] += elements
            if limit and total>=limit:
                break
    return correct, total, activation_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/mnist")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--train-limit", type=int, default=0,
                    help="first N training images for a quick smoke run")
    ap.add_argument("--test-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--p", type=int, default=8)
    ap.add_argument("--kpar", type=int, default=5)
    for layer in ("c1", "c2", "c3"):
        ap.add_argument(f"--{layer}-kpar", type=int)
    ap.add_argument("--outdir", type=Path)
    ap.add_argument("--checkpoint", type=Path, help="load this checkpoint instead of training")
    args = ap.parse_args()
    factors = {name: args.kpar if getattr(args, name+"_kpar") is None else getattr(args, name+"_kpar") for name in ("c1","c2","c3")}
    if min(args.p, args.kpar, *factors.values()) < 1: ap.error("parallelism must be positive")
    if args.outdir is None:
        suffix = str(args.kpar) if len(set(factors.values())) == 1 and factors["c1"] == args.kpar else "_".join(map(str, factors.values()))
        args.outdir = ROOT / f"mem/lenet/trained/p{args.p}_k{suffix}"
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LeNetRTL().to(device)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
        training_images = None
        training_epochs = None
    else:
        train = dataset(args.data_dir, True, args.download)
        if args.train_limit:
            train = torch.utils.data.Subset(train, range(min(args.train_limit,len(train))))
        training_images = len(train)
        training_epochs = args.epochs
        loader = torch.utils.data.DataLoader(train, batch_size=args.batch_size, shuffle=True)
        optim = torch.optim.Adam(model.parameters(), lr=args.lr)
        for epoch in range(args.epochs):
            model.train()
            total_loss = 0.0
            for images, labels in loader:
                optim.zero_grad(set_to_none=True)
                logits = model(images.to(device))
                loss = F.cross_entropy(logits/64.0, labels.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
                optim.step()
                total_loss += float(loss.detach())*len(labels)
            print(f"epoch {epoch+1}/{args.epochs} loss={total_loss/len(train):.4f}",flush=True)
    test = dataset(args.data_dir, False, args.download)
    if args.test_limit:
        test = torch.utils.data.Subset(test, range(min(args.test_limit,len(test))))
    test_loader = torch.utils.data.DataLoader(test, batch_size=args.batch_size)
    correct,total,activation_counts = evaluate(model,test_loader,device)
    args.outdir.mkdir(parents=True,exist_ok=True)
    stats = {name: export_layer(getattr(model,name),name,args.p,factors.get(name,args.kpar),args.outdir)
             for name in ("c1","c2","c3","fc1","fc2")}
    previous = {}
    if args.checkpoint and (args.checkpoint.parent/"metrics.json").exists():
        previous = json.loads((args.checkpoint.parent/"metrics.json").read_text())
    activation_stats = {name:{"zero_activations":v[0],"total_activations":v[1],
                              "zero_fraction":v[0]/v[1]}
                        for name,v in activation_counts.items()}
    summary = {"accuracy":correct/total,"correct":correct,"test_images":total,
               "training_images":training_images or previous.get("training_images"),
               "training_epochs":training_epochs or previous.get("training_epochs"),
               "shifts":SHIFTS,
               "p":args.p,"kpar":args.kpar,"factors":factors,"seed":args.seed,
               "layers":stats,"activations":activation_stats}
    (args.outdir/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    torch.save(model.cpu().state_dict(),args.outdir/"checkpoint.pt")
    print(f"quantized test accuracy: {correct}/{total} = {correct/total:.2%}")
    for name,stat in stats.items():
        print(f"{name}: {stat['zero_weights']}/{stat['total_weights']} "
              f"zero after INT8 rounding ({stat['zero_fraction']:.1%})")
    for name,stat in activation_stats.items():
        print(f"{name}: {stat['zero_fraction']:.1%} zero output activations")
    print(f"ROMs and metrics: {args.outdir}")


if __name__ == "__main__":
    main()
