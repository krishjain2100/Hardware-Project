#!/usr/bin/env python3
"""Generate distinct LeNet images and independent Python golden maps/logits.

The existing reference model runs once per input. All runs use identical
weights; only --input-variant changes. The copied files are deliberately
image-indexed so a second generation cannot silently replace image 0.
"""
from pathlib import Path
import argparse
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
GEN = Path(__file__).with_name("gen_lenet_golden.py")
MEM = ROOT / "mem" / "lenet"
FILES = {
    "input": "tb_lenet_input.hex",
    "pool1": "tb_lenet_pool1.hex",
    "pool2": "tb_lenet_pool2.hex",
    "logits": "tb_lenet_expected_logits.hex",
}
ap = argparse.ArgumentParser()
ap.add_argument("--p", type=int, default=8)
ap.add_argument("--kpar", type=int, default=5)
ap.add_argument("--c1-kpar", type=int)
ap.add_argument("--c2-kpar", type=int)
ap.add_argument("--c3-kpar", type=int)
ap.add_argument("--seed", type=int, default=104729,
                help="fixed random weights, with distinct random images")
ap.add_argument("--weight-bits",type=int,choices=range(2,9))
ap.add_argument("--images", type=int, default=2)
args = ap.parse_args()
if args.images < 1: ap.error("--images must be positive")
combined = {name: [] for name in FILES}
for image in range(args.images):
    command = [sys.executable, str(GEN), "--p", str(args.p), "--kpar",
               str(args.kpar), "--seed", str(args.seed),
               "--input-variant", str(image)]
    if args.weight_bits is not None: command += ["--weight-bits", str(args.weight_bits)]
    for name in ("c1_kpar", "c2_kpar", "c3_kpar"):
        value = getattr(args, name)
        if value is not None:
            command += ["--" + name.replace("_", "-"), str(value)]
    subprocess.run(command, check=True)
    for name, source in FILES.items():
        shutil.copyfile(MEM / source, MEM / f"tb_pipeline_image{image}_{name}.hex")
        combined[name].append((MEM / source).read_text())
for name, chunks in combined.items():
    (MEM / f"tb_stream_{name}.hex").write_text("".join(chunks))
print(f"Generated {args.images} image-indexed RTL vectors at P={args.p}, K_PAR={args.kpar}")
