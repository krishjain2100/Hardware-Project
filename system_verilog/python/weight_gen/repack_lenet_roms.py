#!/usr/bin/env python3
"""Repack existing LeNet INT8 convolution ROMs without changing model values.

P and quantization stay unchanged. Only each convolution's reduction grouping
changes. Bias and FC ROMs are copied byte-for-byte; no training dependency.
"""
import argparse
from pathlib import Path


def repack(text, p, in_channels, out_channels, source_k, target_k):
    groups = (out_channels + p - 1) // p
    lanes = (out_channels + groups - 1) // groups
    terms = 5 * in_channels
    old_chunks = (terms + source_k - 1) // source_k
    new_chunks = (terms + target_k - 1) // target_k
    rows = [int(word, 16) for word in text.split()]
    if len(rows) != groups * 5 * old_chunks:
        raise ValueError(f'expected {groups * 5 * old_chunks} source rows, got {len(rows)}')
    if any(word < 0 or word.bit_length() > lanes * source_k * 8 for word in rows):
        raise ValueError('source word exceeds configured lane/reduction width')
    output = []
    for group in range(groups):
        for ky in range(5):
            for chunk in range(new_chunks):
                word = 0
                for t in range(target_k):
                    term = chunk * target_k + t
                    if term >= terms:
                        continue
                    old = rows[(group * 5 + ky) * old_chunks + term // source_k]
                    for lane in range(lanes):
                        if group * lanes + lane < out_channels:
                            byte = (old >> ((term % source_k * lanes + lane) * 8)) & 255
                            word |= byte << ((t * lanes + lane) * 8)
                output.append(f'{word:0{lanes * target_k * 2}x}')
    return '\n'.join(output) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--p', type=int, default=8)
    ap.add_argument('--source-kpar', type=int, default=5)
    ap.add_argument('--kpar', type=int, default=8)
    for layer in ('c1', 'c2', 'c3'):
        ap.add_argument(f'--source-{layer}-kpar', type=int)
        ap.add_argument(f'--{layer}-kpar', type=int)
    args = ap.parse_args()
    if args.source.resolve() == args.out.resolve():
        ap.error('use a separate output directory to retain the original model ROMs')
    old = [getattr(args, f'source_{layer}_kpar') for layer in ('c1', 'c2', 'c3')]
    new = [getattr(args, f'{layer}_kpar') for layer in ('c1', 'c2', 'c3')]
    old = [args.source_kpar if k is None else k for k in old]
    new = [args.kpar if k is None else k for k in new]
    if min(args.p, *old, *new) < 1:
        ap.error('P and reduction factors must be positive')
    files = {f'tb_{layer}_{kind}.hex': (args.source / f'tb_{layer}_{kind}.hex').read_bytes()
             for layer in ('c1', 'c2', 'c3', 'fc1', 'fc2') for kind in ('weights', 'bias')}
    if any(not contents.strip() for contents in files.values()):
        ap.error('all ten source ROMs must be nonempty')
    for i, (layer, cin, cout) in enumerate((('c1', 1, 6), ('c2', 6, 16), ('c3', 16, 120))):
        name = f'tb_{layer}_weights.hex'
        files[name] = repack(files[name].decode('ascii'), args.p, cin, cout, old[i], new[i]).encode('ascii')
    args.out.mkdir(parents=True, exist_ok=True)
    for name, contents in files.items():
        (args.out / name).write_bytes(contents)
    print(f'Repacked P={args.p}, K={old} -> {new}; unchanged INT8 values and INT32 biases: {args.out}')


if __name__ == '__main__':
    main()
