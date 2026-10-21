#!/usr/bin/env bash
# run_bert_top.sh
# End-to-end simulation runner for bert_encoder_top.sv and tb_bert_encoder_top.sv

set -e
cd "$(dirname "$0")"

if [ "${1:-}" = "--trained" ]; then
    USE_TRAINED_MODEL=1
    shift
fi

VOCAB_SIZE=${1:-2048}
SEQ_LEN=${2:-32}
D_MODEL=${3:-64}
NUM_HEADS=${4:-4}
D_FF=${5:-256}
P=${6:-16}
OUTDIR=${OUTDIR:-mem/sst2}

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
echo "==> 1. Preprocessing Input Review Text into Token Sequence"
echo "================================================================================"
if [ -n "${INPUT_TEXT:-}" ]; then
    python3 preProcess/preprocess_text.py --text "$INPUT_TEXT" --seq-len "$SEQ_LEN" --vocab-size "$VOCAB_SIZE" --out-dir "$OUTDIR"
elif [ -n "${INPUT_FILE:-}" ]; then
    python3 preProcess/preprocess_text.py --file "$INPUT_FILE" --seq-len "$SEQ_LEN" --vocab-size "$VOCAB_SIZE" --out-dir "$OUTDIR"
else
    python3 preProcess/preprocess_text.py --file "preProcess/samples/positive_review.txt" --seq-len "$SEQ_LEN" --vocab-size "$VOCAB_SIZE" --out-dir "$OUTDIR"
fi

echo "================================================================================"
echo "==> 2. Generating BERT Model Weights, Embeddings & Classifier Biases"
echo "================================================================================"
if [ "${USE_TRAINED_MODEL:-0}" = "1" ] || [ "${1:-}" = "--trained" ]; then
    echo "Using existing PyTorch-trained BERT model weights in $OUTDIR"
    echo "Recomputing golden reference outputs for input sentence..."
    $PYTHON_BIN python/train_bert.py \
        --outdir "$OUTDIR" \
        --vocab-size "$VOCAB_SIZE" \
        --seq-len "$SEQ_LEN" \
        --d-model "$D_MODEL" \
        --num-heads "$NUM_HEADS" \
        --d-ff "$D_FF" \
        --p "$P" \
        --export-only
else
    python3 python/gen_bert_weights.py \
        --vocab-size "$VOCAB_SIZE" \
        --seq-len "$SEQ_LEN" \
        --d-model "$D_MODEL" \
        --num-heads "$NUM_HEADS" \
        --d-ff "$D_FF" \
        --p "$P" \
        --outdir "$OUTDIR"
fi

echo "================================================================================"
echo "==> 3. Compiling BERT Top-Level RTL & Verification Testbench with Icarus Verilog"
echo "================================================================================"
iverilog -g2012 -I include -s tb_bert_encoder_top \
    -Ptb_bert_encoder_top.VOCAB_SIZE="$VOCAB_SIZE" \
    -Ptb_bert_encoder_top.SEQ_LEN="$SEQ_LEN" \
    -Ptb_bert_encoder_top.D_MODEL="$D_MODEL" \
    -Ptb_bert_encoder_top.NUM_HEADS="$NUM_HEADS" \
    -Ptb_bert_encoder_top.D_FF="$D_FF" \
    -Ptb_bert_encoder_top.P="$P" \
    "-Ptb_bert_encoder_top.MEM_DIR=\"$OUTDIR\"" \
    -o /tmp/tb_bert_encoder_top.vvp \
    tb/tb_bert_encoder_top.sv \
    rtl/*.sv

echo "================================================================================"
echo "==> 4. Running BERT Top Simulation"
echo "================================================================================"
vvp /tmp/tb_bert_encoder_top.vvp
