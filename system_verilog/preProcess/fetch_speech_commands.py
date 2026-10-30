#!/usr/bin/env python3
"""Fetch the Speech Commands V1 archive used by Hello Edge (not the mini subset)."""
from pathlib import Path
import argparse
import tarfile
import urllib.request

URL = 'https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz'
ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive', type=Path, default=ROOT / 'speech_commands_v0.01.tar.gz')
    ap.add_argument('--output', type=Path, default=ROOT / 'speech_commands_v0.01')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.archive.exists():
        print('Downloading the 1.5 GB Speech Commands V1 archive:', URL, flush=True)
        partial = args.archive.with_name(args.archive.name + '.part')
        urllib.request.urlretrieve(URL, partial)
        partial.replace(args.archive)
    with tarfile.open(args.archive, 'r:gz') as tar:
        for member in tar:
            target = (args.output / member.name).resolve()
            if not target.is_relative_to(args.output.resolve()) or member.issym() or member.islnk():
                raise ValueError(f'unsafe archive member: {member.name}')
        tar.extractall(args.output, filter='data')
    print('Extracted to', args.output)


if __name__ == '__main__':
    main()
