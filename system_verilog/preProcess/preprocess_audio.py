#!/usr/bin/env python3
"""Speech Commands V1 to DS-CNN-S features: 49 time frames x 10 MFCCs.

The paper fixes 10 MFCC coefficients, 40 ms frames, and 20 ms frame stride.
FFT size, mel bank, DCT, and integer scaling below are documented local choices.
"""
from pathlib import Path
import argparse
import wave
import numpy as np

SR = 16000
WINDOW = 640
HOP = 320
N_FFT = 1024
N_MELS = 40
N_MFCC = 10
FRAMES = 49
INPUT_SHAPE = (FRAMES, N_MFCC)


def read_wav(path):
    with wave.open(str(path), 'rb') as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise ValueError('expected mono 16-bit PCM WAV')
        sr = f.getframerate()
        x = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32) / 32768.0
    if sr != SR:
        old = np.arange(len(x)) / sr
        new = np.arange(round(len(x) * SR / sr)) / SR
        x = np.interp(new, old, x).astype(np.float32)
    return np.pad(x[:SR], (0, max(0, SR - len(x))))


def _mel(hz):
    return 2595 * np.log10(1 + hz / 700)


def _hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)


def _mel_bank():
    edges = _hz(np.linspace(_mel(20), _mel(SR / 2), N_MELS + 2))
    bins = np.floor((N_FFT + 1) * edges / SR).astype(int)
    bank = np.zeros((N_MELS, N_FFT // 2 + 1), np.float32)
    for m in range(N_MELS):
        left, centre, right = bins[m:m + 3]
        for k in range(left, centre):
            bank[m, k] = (k - left) / max(1, centre - left)
        for k in range(centre, right):
            bank[m, k] = (right - k) / max(1, right - centre)
    return bank


_MEL_BANK = _mel_bank()
_DCT = (np.cos(np.pi * (np.arange(N_MELS) + .5)[None, :] * np.arange(N_MFCC)[:, None] / N_MELS)
        * np.sqrt(2 / N_MELS)).astype(np.float32)
_DCT[0] /= np.sqrt(2)


def mfcc_from_samples(x):
    if len(x) != SR:
        x = np.pad(x[:SR], (0, max(0, SR - len(x))))
    window = np.hanning(WINDOW).astype(np.float32)
    spectrum = np.stack([np.abs(np.fft.rfft(x[t:t + WINDOW] * window, n=N_FFT)) ** 2
                         for t in range(0, SR - WINDOW + 1, HOP)]).T
    assert spectrum.shape[1] == FRAMES
    logmel = np.log(np.maximum(_MEL_BANK @ spectrum, 1e-6))
    return (_DCT @ logmel).T.astype(np.float32)


def quantize_mfcc(features):
    # One fixed scale for all clips, also used by the training and RTL paths.
    return np.clip(np.rint(features * 4), -128, 127).astype(np.int8)


def preprocess(path):
    return quantize_mfcc(mfcc_from_samples(read_wav(path)))


def write_packed_hex(q, path, p=16):
    flat = q.reshape(-1)
    lines = []
    for base in range(0, len(flat), p):
        word = sum((int(v) & 255) << (8 * lane) for lane, v in enumerate(flat[base:base + p]))
        lines.append(f'{word:0{2*p}x}')
    Path(path).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('wav', type=Path)
    ap.add_argument('--output', type=Path, default=Path('system_verilog/mem/audio/audio_input.hex'))
    ap.add_argument('--p', type=int, default=16)
    a = ap.parse_args()
    if a.p < 1:
        ap.error('--p must be positive')
    q = preprocess(a.wav)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_packed_hex(q, a.output, a.p)
    print(f'wrote {a.output}: shape={q.shape}, range={q.min()}..{q.max()}')
