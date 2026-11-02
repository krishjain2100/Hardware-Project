"""Signed little-endian lane decoding for the submitted HDL memory files."""
from pathlib import Path
import numpy as np

def read(path, lanes=1, bits=8):
    values = []
    mask = (1 << bits) - 1
    for line in Path(path).read_text().split():
        word = int(line, 16)
        for lane in range(lanes):
            v = (word >> (bits * lane)) & mask
            values.append(v - (1 << bits) if v & (1 << (bits - 1)) else v)
    return np.array(values, dtype=np.int64)

def matrix(path, k, n, p, slices=1):
    groups = (n + p - 1) // p
    raw = read(path, p).reshape(slices, groups, k, p)
    return raw.transpose(0, 2, 1, 3).reshape(slices, k, groups*p)[:, :, :n]

def check(actual, expected, name):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or not np.array_equal(a, b):
        raise ValueError(f"{name}: Python inference differs from supplied golden data")
