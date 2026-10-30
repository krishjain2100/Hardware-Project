#!/usr/bin/env python3
"""Repack exported P=16 BERT or GPT tables for another P without changing values.

mem/bert and mem/gpt stay the P=16 source from the exporters; no training dependency.
"""
import argparse
import shutil
from pathlib import Path

from repack_mlp_tables import SOURCE_P, pack, unpack

D_MODEL, D_K, D_FF, NUM_HEADS, NUM_LAYERS = 64, 16, 256, 4, 2
HEAD_SLOTS = NUM_LAYERS * NUM_HEADS
# table -> (slices, input terms K, outputs N); rows are slice, group, k, lane
WEIGHTS = {
    "top_wq": (HEAD_SLOTS, D_MODEL, D_K),
    "top_wk": (HEAD_SLOTS, D_MODEL, D_K),
    "top_wv": (HEAD_SLOTS, D_MODEL, D_K),
    "top_wo": (NUM_LAYERS, D_MODEL, D_MODEL),
    "top_w1": (NUM_LAYERS, D_MODEL, D_FF),
    "top_w2": (NUM_LAYERS, D_FF, D_MODEL),
}
# table -> (slices, outputs N); rows are slice, group, lane
BIASES = {"top_b1": (NUM_LAYERS, D_FF), "top_b2": (NUM_LAYERS, D_MODEL)}
# one value per line, so these do not depend on P
SCALARS = ("top_embed_ln_gamma", "top_embed_ln_beta", "top_ln1_gamma", "top_ln1_beta",
           "top_ln2_gamma", "top_ln2_beta", "w_cls", "b_cls", "b_lm")


def groups(n, p):
    return (n + p - 1) // p


def repack_weights(text, slices, k_dim, n, p):
    raw = unpack(text, 8)
    src_groups = groups(n, SOURCE_P)
    if len(raw) != slices * src_groups * k_dim * SOURCE_P:
        raise ValueError(f"expected {slices * src_groups * k_dim} rows packed for P={SOURCE_P}")

    def weight(s, o, k):
        return raw[((s * src_groups + o // SOURCE_P) * k_dim + k) * SOURCE_P + o % SOURCE_P]

    return pack([weight(s, g * p + l, k) if g * p + l < n else 0
                 for s in range(slices) for g in range(groups(n, p))
                 for k in range(k_dim) for l in range(p)], 8, p)


def repack_bias(text, slices, n, p):
    raw = unpack(text, 32)
    src_groups = groups(n, SOURCE_P)
    if len(raw) != slices * src_groups * SOURCE_P:
        raise ValueError(f"expected {slices * src_groups} rows packed for P={SOURCE_P}")
    return pack([raw[s * src_groups * SOURCE_P + g * p + l] if g * p + l < n else 0
                 for s in range(slices) for g in range(groups(n, p)) for l in range(p)], 32, p)


def repack_embedding(text, p):
    """Rows are token, group, lane: the lanes of each token are already in column order."""
    raw = unpack(text, 8)
    if len(raw) % D_MODEL:
        raise ValueError(f"expected a multiple of {D_MODEL} embedding values")
    return pack([raw[i] for t in range(0, len(raw), D_MODEL)
                 for i in range(t, t + D_MODEL)], 8, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--p", type=int, required=True)
    args = ap.parse_args()
    if args.p < 2:
        ap.error("P must be at least 2")
    args.outdir.mkdir(parents=True, exist_ok=True)

    def read(name):
        return (args.source / f"{name}.mem").read_text()

    def write(name, text):
        (args.outdir / f"{name}.mem").write_text(text)

    for name, (slices, k_dim, n) in WEIGHTS.items():
        write(name, repack_weights(read(name), slices, k_dim, n, args.p))
    for name, (slices, n) in BIASES.items():
        write(name, repack_bias(read(name), slices, n, args.p))
    for name in ("token_embed", "pos_embed"):
        write(name, repack_embedding(read(name), args.p))
    if (args.source / "w_lm.mem").exists():  # GPT's LM head: D_MODEL inputs, one output per token
        vocab = len(read("b_lm").split())
        write("w_lm", repack_weights(read("w_lm"), 1, D_MODEL, vocab, args.p))
    for name in SCALARS:
        if (args.source / f"{name}.mem").exists():
            shutil.copy(args.source / f"{name}.mem", args.outdir / f"{name}.mem")


if __name__ == "__main__":
    main()
