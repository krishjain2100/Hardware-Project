#!/usr/bin/env python3
"""Export DS-CNN-S ROMs and exact integer reference vectors for WAV clips."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import wave
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'preProcess'))
from preprocess_audio import preprocess, write_packed_hex, SR


def synthetic_wav(path):
    t = np.arange(SR) / SR
    x = .3 * np.sin(2 * np.pi * 440 * t)
    pcm = np.rint(x * 32767).astype('<i2')
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())


def synthetic_weights():
    rng = np.random.default_rng(8085)
    result = {}
    for i in range(9):
        shape = (64, 1, 10, 4) if i == 0 else (64, 1, 3, 3) if i % 2 else (64, 64, 1, 1)
        w = rng.integers(-1, 2, shape, dtype=np.int8)
        if i % 2 == 0 and i:
            w[rng.random(shape) < .85] = 0
        result[f'w{i}'] = w
        result[f'b{i}'] = rng.integers(0, 4, 64, dtype=np.int32)
    result['wf'] = rng.integers(-1, 2, (12, 64), dtype=np.int8)
    result['bf'] = rng.integers(-3, 4, 12, dtype=np.int32)
    result['shifts'] = np.zeros(9, np.int32)
    return result


def weights_to_hex(out, weights):
    for i in range(9):
        (out / f'audio_w{i}.hex').write_text('\n'.join(f'{int(v)&255:02x}' for v in weights[f'w{i}'].reshape(-1)) + '\n')
        (out / f'audio_b{i}.hex').write_text('\n'.join(f'{int(v)&0xffffffff:08x}' for v in weights[f'b{i}']) + '\n')
    (out / 'audio_wf.hex').write_text('\n'.join(f'{int(v)&255:02x}' for v in weights['wf'].reshape(-1)) + '\n')
    (out / 'audio_bf.hex').write_text('\n'.join(f'{int(v)&0xffffffff:08x}' for v in weights['bf']) + '\n')


def integer_reference(x, weights):
    t = torch.from_numpy(x.astype(np.float32))[None, None]
    shifts = weights['shifts']
    features = []
    for i in range(9):
        if i == 0:
            t = F.pad(t, (1, 1, 4, 5))
        w = torch.from_numpy(weights[f'w{i}'].astype(np.float32))
        b = torch.from_numpy(weights[f'b{i}'].astype(np.float32))
        t = F.conv2d(t, w, b, stride=2 if i == 0 else 1,
                     padding=1 if i % 2 else 0, groups=64 if i % 2 else 1)
        shift = int(shifts[i])
        t = torch.floor((t + (1 << (shift - 1)) if shift else t) / (1 << shift)).clamp(0, 127)
        features.append(t[0].permute(1, 2, 0).numpy().astype(np.int8))
    pooled = torch.floor((t.sum((2, 3)) + 62) / 125)
    w = torch.from_numpy(weights['wf'].astype(np.float32))
    b = torch.from_numpy(weights['bf'].astype(np.float32))
    logits = (F.linear(pooled, w, b)[0]).numpy().astype(np.int32)
    return features, pooled[0].numpy().astype(np.int8), logits


def packed_feature(arr, p):
    flat = arr.reshape(-1)
    # Every feature pixel has its own channel group, including partial P groups.
    lines = []
    for pixel in range(arr.shape[0] * arr.shape[1]):
        for group in range((arr.shape[2] + p - 1) // p):
            vals = arr.reshape(-1, arr.shape[2])[pixel, group*p:(group+1)*p]
            word = sum((int(v)&255) << (8*j) for j,v in enumerate(vals))
            lines.append(f'{word:0{2*p}x}')
    return '\n'.join(lines) + '\n'


def generate(args):
    torch.set_num_threads(1)
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    if args.weights:
        with np.load(args.weights) as z:
            weights = {key: z[key] for key in z.files}
    else:
        weights = synthetic_weights()
    for i in range(9):
        shape = (64, 1, 10, 4) if i == 0 else (64, 1, 3, 3) if i % 2 else (64, 64, 1, 1)
        if weights[f'w{i}'].shape != shape or weights[f'b{i}'].shape != (64,):
            raise ValueError(f'layer {i} is not DS-CNN-S: expected weights {shape} and 64 biases')
    if weights['wf'].shape != (12, 64) or weights['bf'].shape != (12,) or weights['shifts'].shape != (9,):
        raise ValueError('classifier or shift metadata is not DS-CNN-S')
    weights_to_hex(out, weights)
    wavs = args.wav
    if not wavs:
        wav = out / 'synthetic_command.wav'
        synthetic_wav(wav)
        wavs = [wav]
    inputs, expected, final_features, pooled = [], [], [], []
    logits_list = []
    for wav in wavs:
        x = preprocess(wav)
        features, gap, logits = integer_reference(x, weights)
        input_file = out / 'sample_input.hex'
        write_packed_hex(x, input_file, args.p)
        inputs.append(input_file.read_text())
        final_features.append(packed_feature(features[-1], args.p))
        pooled.append(packed_feature(gap.reshape(1, 1, 64), args.p))
        lines = []
        for base in range(0, 12, args.p):
            word = sum((int(v) & 0xffffffff) << (32 * j)
                       for j, v in enumerate(logits[base:base + args.p]))
            lines.append(f'{word:0{8*args.p}x}')
        expected.append('\n'.join(lines) + '\n')
        logits_list.append(logits)
        print('sample', wav, 'class', int(np.argmax(logits)), 'logits', logits.tolist())
    for name, parts in [('audio_input.hex', inputs), ('audio_expected.hex', expected),
                        ('audio_final_feature.hex', final_features), ('audio_gap.hex', pooled)]:
        (out / name).write_text(''.join(parts))
    np.savez(out / 'audio_reference.npz', logits=np.asarray(logits_list))
    meta = {'model': 'DS-CNN-S', 'p': args.p, 'shifts': list(map(int, weights['shifts'])),
            'samples': [str(w) for w in wavs],
            'weights': str(args.weights) if args.weights else 'synthetic fixture',
            'weight_sha256': hashlib.sha256(args.weights.read_bytes()).hexdigest() if args.weights else None}
    (out / 'vectors.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('wav', nargs='*', type=Path)
    ap.add_argument('--p', type=int, default=16)
    ap.add_argument('--weights', type=Path)
    ap.add_argument('--outdir', type=Path, default=ROOT / 'mem/audio/dscnn_s_vectors')
    args = ap.parse_args()
    if args.p < 1 or args.p > 64:
        ap.error('P must be between 1 and 64')
    generate(args)


if __name__ == '__main__':
    main()
