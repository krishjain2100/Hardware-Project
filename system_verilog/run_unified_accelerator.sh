#!/usr/bin/env bash
# ==============================================================================
# run_unified_accelerator.sh
#
# Master Runner & Bit-Exact Verification Script for COL-8085 Inference Hardware.
# Supports 5 Machine Learning Models & Workloads:
#   - mlp   : FashionMNIST 3-layer neural network
#   - lenet : LeNet-5 Convolutional Neural Network
#   - audio : Audio Spectrogram CNN
#   - bert  : SST-2 Sentiment Classification Transformer
#   - gpt   : TinyStories Generative Autoregressive LM
#   - all   : Sequential bit-exact verification across all 5 models
#
# Usage:
#   ./run_unified_accelerator.sh [MODEL_NAME]
# Examples:
#   ./run_unified_accelerator.sh mlp
#   ./run_unified_accelerator.sh gpt
#   ./run_unified_accelerator.sh all
# ==============================================================================

set -e
cd "$(dirname "$0")/.."

MODEL="${1:-all}"
OUT_VVP="/tmp/tb_unified_accelerator.vvp"

MODEL_UPPER=$(echo "$MODEL" | tr '[:lower:]' '[:upper:]')
echo "================================================================================"
echo "  COL-8085 AI INFERENCE HARDWARE ACCELERATOR"
echo "  Target Workload: [${MODEL_UPPER}]"
echo "================================================================================"

echo "==> 1. Compiling Master Synthesizable SystemVerilog RTL..."
iverilog -g2012 -Wall -Wno-timescale \
    -I system_verilog/include \
    -s tb_unified_accelerator \
    -o "$OUT_VVP" \
    system_verilog/rtl/*.sv \
    system_verilog/tb/tb_unified_accelerator.sv

INPUT_FILE="$2"
PARAM_0="$3"
PARAM_1="$4"

EXTRA_ARGS=""
if [ -n "$INPUT_FILE" ]; then
    EXTRA_ARGS="$EXTRA_ARGS +INPUT_FILE=$INPUT_FILE"
fi
if [ -n "$PARAM_0" ]; then
    EXTRA_ARGS="$EXTRA_ARGS +PARAM_0=$PARAM_0"
fi
if [ -n "$PARAM_1" ]; then
    EXTRA_ARGS="$EXTRA_ARGS +PARAM_1=$PARAM_1"
fi

echo "==> 2. Launching Hardware Simulation..."
if [ "$MODEL" = "all" ]; then
    vvp "$OUT_VVP"
else
    vvp "$OUT_VVP" +MODEL="$MODEL" $EXTRA_ARGS
fi

echo "================================================================================"
echo "  [SUCCESS] All requested accelerator workloads completed verification."
echo "================================================================================"
