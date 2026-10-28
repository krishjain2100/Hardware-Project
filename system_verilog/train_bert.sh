#!/usr/bin/env bash
# train_bert.sh
# One-click script to train the BERT Transformer (on SST-2 dataset) in PyTorch
# and export all hardware-aligned INT8 .mem files for bert_encoder_top.sv.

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
echo "==> Training BERT Transformer on SST-2 with PyTorch ($PYTHON)"
echo "================================================================================"
$PYTHON python/weight_gen/train_bert.py "$@"

echo "================================================================================"
echo "==> Training and RTL Memory Export Complete!"
echo "================================================================================"
