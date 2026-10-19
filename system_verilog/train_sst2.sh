#!/usr/bin/env bash
# train_sst2.sh
# One-click script to train the SST-2 Sentiment Analysis Transformer in PyTorch
# and export all hardware-aligned INT8 .mem files for sst2_transformer_top.sv.

set -euo pipefail
cd "$(dirname "$0")"

# ─── Locate Python with PyTorch ──────────────────────────────────────────────
PYTHON=""
if [ -x "/Users/krishjain/miniforge3/envs/assign1/bin/python" ]; then
    PYTHON="/Users/krishjain/miniforge3/envs/assign1/bin/python"
elif python3 -c "import torch" 2>/dev/null; then
    PYTHON="python3"
elif python -c "import torch" 2>/dev/null; then
    PYTHON="python"
else
    echo "ERROR: Could not find Python interpreter with 'torch' installed." >&2
    exit 1
fi

echo "================================================================================"
echo "==> Training SST-2 Transformer with PyTorch ($PYTHON)"
echo "================================================================================"
$PYTHON python/train_sst2.py "$@"

echo "================================================================================"
echo "==> Training and RTL Memory Export Complete!"
echo "================================================================================"
