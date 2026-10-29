#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for candidate in .venv/bin/python python3; do
  if "$candidate" -c 'import torch,numpy' >/dev/null 2>&1; then
    exec "$candidate" -u system_verilog/python/weight_gen/train_audio_weights.py "$@"
  fi
done
echo 'Install torch and numpy in .venv or python3.' >&2
exit 1
