#!/usr/bin/env bash
# run_gpt_top.sh
# End-to-end simulation and benchmarking runner for TinyStories GPT Decoder
# (gpt_decoder_top.sv and tb_gpt_decoder_top.sv)

set -e
cd "$(dirname "$0")"

VOCAB_SIZE=${1:-512}
SEQ_LEN=${2:-32}
D_MODEL=${3:-64}
NUM_HEADS=${4:-4}
D_FF=${5:-256}
P=${6:-16}
OUTDIR=${OUTDIR:-mem/tinystories}

PYTHON_BIN="${PYTHON:-python3}"
if ! $PYTHON_BIN -c "import torch" 2>/dev/null; then
    for cand in /Users/krishjain/miniforge3/envs/*/bin/python3 /Users/krishjain/miniforge3/bin/python3; do
        if [ -x "$cand" ] && $cand -c "import torch" 2>/dev/null; then
            PYTHON_BIN="$cand"
            break
        fi
    done
fi

mkdir -p "$OUTDIR"

echo "================================================================================"
echo "==> 1. Generating TinyStories GPT Weights, Embeddings & Golden Reference"
echo "================================================================================"
$PYTHON_BIN python/gen_tinystories_weights.py \
    --vocab-size "$VOCAB_SIZE" \
    --seq-len "$SEQ_LEN" \
    --d-model "$D_MODEL" \
    --num-heads "$NUM_HEADS" \
    --d-ff "$D_FF" \
    --p "$P" \
    --outdir "$OUTDIR"

echo "================================================================================"
echo "==> 2. Compiling TinyStories GPT RTL & Verification Testbench with Icarus Verilog"
echo "================================================================================"
iverilog -g2012 -I include -s tb_gpt_decoder_top \
    -o /tmp/tb_gpt_decoder_top.vvp \
    tb/tb_gpt_decoder_top.sv \
    rtl/*.sv

echo "================================================================================"
echo "==> 3. Running Autoregressive Decoder Simulation (kv_cache_en=0 vs kv_cache_en=1)"
echo "================================================================================"
vvp /tmp/tb_gpt_decoder_top.vvp
