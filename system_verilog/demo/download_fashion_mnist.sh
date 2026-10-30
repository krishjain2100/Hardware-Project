#!/usr/bin/env bash
# Fetch the official FashionMNIST IDX files used by the MLP demo.
set -euo pipefail
cd "$(dirname "$0")/../.."
dest=verilog/MLP/data/FashionMNIST/raw
base=https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion
mkdir -p "$dest"
for name in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
            t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  if [[ ! -s "$dest/$name" ]]; then
    curl -fL --retry 2 -o "$dest/$name" "$base/$name"
  fi
done
printf '%s\n' \
  "8d4fb7e6c68d591d4c3dfef9ec88bf0d  $dest/train-images-idx3-ubyte.gz" \
  "25c81989df183df01b3e8a0aad5dffbe  $dest/train-labels-idx1-ubyte.gz" \
  "bef4ecab320f06d8554ea6380940ec79  $dest/t10k-images-idx3-ubyte.gz" \
  "bb300cfdad3c16e7a12a480ee83cd310  $dest/t10k-labels-idx1-ubyte.gz" | md5sum --check
