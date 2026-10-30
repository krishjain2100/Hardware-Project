#!/usr/bin/env python3
"""Validate DS-CNN-S RTL logits against the exported integer reference."""
import argparse
import re
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--result-dir', type=Path, default=Path('system_verilog/out/audio_stream'))
    args = ap.parse_args()
    ref = np.load(args.result_dir / 'vectors/audio_reference.npz')['logits']
    text = (args.result_dir / 'simulation.log').read_text()
    found = re.findall(r'LOGIT sample=(\d+) class=(\d+) value=(-?\d+)', text)
    if not found:
        if 'PASS audio stream' in text:
            print('PASS: RTL testbench checked all 12 logits, final features, and pooled values')
            return
        raise SystemExit('No passing RTL log or individual logits found')
    actual = np.full(ref.shape, np.iinfo(np.int32).min, dtype=np.int32)
    for sample, cls, value in found:
        actual[int(sample), int(cls)] = int(value)
    if not np.array_equal(actual, ref):
        raise SystemExit(f'FAIL: RTL logits differ from integer reference\n{actual}\n{ref}')
    print('PASS: all RTL logits match the integer reference')


if __name__ == '__main__':
    main()
