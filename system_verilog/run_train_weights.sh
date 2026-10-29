#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SCRIPT=system_verilog/python/weight_gen/train_weights.py
# Recommended stream packing; explicit caller options below can override it.
set -- --c1-kpar 5 --c2-kpar 8 --c3-kpar 3 "$@"
if .venv/bin/python -c 'import torch,numpy' >/dev/null 2>&1; then
  exec .venv/bin/python "$SCRIPT" "$@"
fi
if python3 -c 'import torch, numpy' >/dev/null 2>&1; then
  exec python3 "$SCRIPT" "$@"
fi

# This workspace also has a managed Python 3.11 and offline uv package cache.
# Use them when the default Python lacks PyTorch. On other machines, install
# torch and numpy in python3 and the first branch above will be used.
for candidate in "$HOME"/.local/share/uv/python/cpython-3.11.*-linux-x86_64-gnu/bin/python3.11; do
  if [[ -x "$candidate" ]]; then
    if "$candidate" -c 'import sys,glob,os; sys.path[:0]=glob.glob(os.path.expanduser("~/.cache/uv/archive-v0/*")); import torch,numpy' >/dev/null 2>&1; then
      exec "$candidate" -c 'import sys,glob,os,runpy; sys.path[:0]=glob.glob(os.path.expanduser("~/.cache/uv/archive-v0/*")); sys.argv=["train_weights.py",*sys.argv[1:]]; runpy.run_path("system_verilog/python/weight_gen/train_weights.py",run_name="__main__")' "$@"
    fi
  fi
done
echo "PyTorch is unavailable. Install torch and numpy for python3, then rerun." >&2
exit 1
