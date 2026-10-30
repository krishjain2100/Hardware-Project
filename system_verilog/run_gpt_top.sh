#!/usr/bin/env bash
# run_gpt_top.sh
# End-to-end simulation runner for TinyStories GPT Decoder
# (gpt_decoder_top.sv and tb_gpt_decoder_top.sv)

set -e
cd "$(dirname "$0")"

VOCAB_SIZE=${1:-512}
SEQ_LEN=${2:-32}
D_MODEL=${3:-64}
NUM_HEADS=${4:-4}
D_FF=${5:-256}
P=${6:-16}
OUTDIR=${OUTDIR:-mem/gpt}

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
echo "==> 1. Verifying TinyStories GPT Weights & Embeddings"
echo "================================================================================"
if [ -f "$OUTDIR/expected_tokens.mem" ]; then
    echo "Using pre-generated hardware memory tables in $OUTDIR"
elif [ -f "$OUTDIR/tinystories_model.pt" ] && $PYTHON_BIN -c "import torch" 2>/dev/null; then
    echo "Exporting weights from $OUTDIR/tinystories_model.pt..."
    $PYTHON_BIN python/weight_gen/train_tinystories.py --outdir "$OUTDIR" --p "$P"
fi

echo "================================================================================"
echo "==> 2. Compiling TinyStories GPT RTL & Verification Testbench with Icarus Verilog"
echo "================================================================================"
iverilog -g2012 -I include -s tb_gpt_decoder_top \
    -o /tmp/tb_gpt_decoder_top.vvp \
    tb/tb_gpt_decoder_top.sv \
    rtl/*.sv

echo "================================================================================"
echo "==> 3. Running Autoregressive Decoder Simulation (kv_cache_en=1)"
echo "================================================================================"
if [ "${WAVE:-0}" = 1 ]; then
    mkdir -p demo/waves
    vvp /tmp/tb_gpt_decoder_top.vvp -fst +wave=demo/waves/gpt.fst
else
    vvp /tmp/tb_gpt_decoder_top.vvp
fi
