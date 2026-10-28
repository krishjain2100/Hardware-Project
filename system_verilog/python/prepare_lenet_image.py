#!/usr/bin/env python3
"""Convert a digit image to the exact 32x32, 0..15 RTL input format."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("image", type=Path)
ap.add_argument("--out", type=Path, default=ROOT / "mem/lenet/tb_custom_input.hex")
ap.add_argument("--invert", action="store_true", help="force black-on-white inversion")
ap.add_argument("--no-auto-invert", action="store_true")
args = ap.parse_args()
img = Image.open(args.image).convert("L").resize((28,28), Image.Resampling.LANCZOS)
gray = np.asarray(img, dtype=np.uint8)
border = np.concatenate((gray[0],gray[-1],gray[:,0],gray[:,-1]))
invert = args.invert or (not args.no_auto_invert and float(border.mean())>127)
if invert:
    gray = 255-gray
q28 = ((gray.astype(np.uint16)*15+127)//255).astype(np.uint8)
q32 = np.pad(q28,2)
args.out.parent.mkdir(parents=True,exist_ok=True)
flat = q32.flatten().tolist()
with args.out.open("w") as out:
    for base in range(0,len(flat),8):
        row = flat[base:base+8]
        out.write(f"{sum(v << (8*i) for i,v in enumerate(row)):016x}\n")
print(f"Prepared {args.image}: 28x28 -> 32x32, values 0..15, "
      f"{'inverted' if invert else 'normal'} -> {args.out}")
