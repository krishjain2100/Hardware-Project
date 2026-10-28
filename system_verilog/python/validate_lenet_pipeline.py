#!/usr/bin/env python3
"""Check the RTL's two-image transcript against independent golden logits.

The SV bench also checks every pooled-map row. This script independently
checks image identity, each signed logit, actual Conv1/Conv2 overlap, and
latency accounting from the machine-readable output lines.
"""
from pathlib import Path
import argparse
import re

MEM = Path(__file__).resolve().parents[1] / "mem" / "lenet"
ap = argparse.ArgumentParser()
ap.add_argument("log", type=Path)
ap.add_argument("--p", type=int, default=8)
args = ap.parse_args()
text = args.log.read_text()
assert "PASS pipeline two-image regression" in text, "RTL bench did not pass"
for suffix in ("input", "pool1", "pool2", "logits"):
    a = (MEM / f"tb_pipeline_image0_{suffix}.hex").read_bytes()
    b = (MEM / f"tb_pipeline_image1_{suffix}.hex").read_bytes()
    assert a != b, f"fixture {suffix} is identical for both images"

first_latency = None
for image in range(2):
    rows = (MEM / f"tb_pipeline_image{image}_logits.hex").read_text().splitlines()
    expected = []
    for row in rows:
        word = int(row, 16)
        for lane in range(args.p):
            value = (word >> (32*lane)) & 0xffffffff
            expected.append(value - (1 << 32) if value & (1 << 31) else value)
    expected = expected[:10]
    found = re.findall(rf"^RESULT image={image} class=(\d+) logit=(-?\d+)$", text, re.M)
    assert len(found) == 10, f"image {image}: got {len(found)} logits"
    got = [None] * 10
    for cls, value in found:
        assert got[int(cls)] is None, f"image {image}: duplicate class {cls}"
        got[int(cls)] = int(value)
    assert got == expected, f"image {image}: {got} != {expected}"
    match = re.search(rf"^CYCLES image={image} latency=(\d+) overlap=(\d+) writes_during_c2=(\d+)$", text, re.M)
    assert match, f"image {image}: missing cycle counters"
    latency, overlap, writes = map(int, match.groups())
    assert latency > 0 and overlap > 0 and writes > 0
    if image == 0:
        first_latency = latency
    print(f"image {image}: logits match Python; latency={latency}, "
          f"Conv1/Conv2 concurrent cycles={overlap}, pooled writes during Conv2={writes}")
match = re.search(r"^CROSS cycles=(\d+) completion_spacing=(\d+)$", text, re.M)
assert match, "missing cross-image pipeline counters"
cross, spacing = map(int, match.groups())
assert cross > 0, "two images never occupied different pipeline stages"
assert 0 < spacing < first_latency, "completion spacing did not improve over first-image latency"
print(f"cross-image Conv1/Conv2 overlap={cross} cycles; "
      f"completion spacing={spacing} cycles")
print(f"both results from first-image start={first_latency+spacing} cycles")
print("PASS Python two-image validation")
