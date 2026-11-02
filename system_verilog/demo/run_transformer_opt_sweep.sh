#!/usr/bin/env bash
# BERT/GPT demo traces: full flow, KV cache on/off, [CLS] on/off, packed X RAM
# (FlightLLM-inspired) before/after.
# Run from any directory. Each run gets a log and trace.fst in out/transformer_opt/<name>/.
# COMPILE_ONLY=1 builds everything without simulating.
# The tracked RTL is never edited: [CLS] off is patched into a copy.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=out/transformer_opt
FAILED=0
PY=${PYTHON:-python3}   # the integer reference is plain Python
mkdir -p "$OUT"

for m in bert gpt; do
  if [ ! -f "mem/$m/top_w1.mem" ]; then
    echo "Missing mem/$m. Generate it first (see demo/TRANSFORMER_OPT_EXPERIMENTS.md)." >&2
    exit 1
  fi
done

# Table copies with the goldens, so later flows rewriting mem/ cannot change a rerun
rm -rf "$OUT/tables"
for m in bert gpt; do
  mkdir -p "$OUT/tables/$m"
  cp mem/$m/*.mem "$OUT/tables/$m/"
done

# GTKWave state-name filters for the demo/gtkw views (gitignored, written here)
# filter <name> <value names, in order>
filter() {
  f=demo/gtkw/tx_$1.flt; shift
  : > "$f"
  i=0; for n in "$@"; do echo "$i $n" >> "$f"; i=$((i + 1)); done
}
filter bert_fsm_current IDLE EMBED ENC_L0 ENC_L1 CLASSIFY DONE
filter bert_fsm_old     IDLE EMBED L0_LOAD ENC_L0 L1_LOAD ENC_L1 CLASSIFY DONE
filter gpt_fsm_current  IDLE INIT EMBED DEC_L0 DEC_L1 LM_HEAD STEP ADVANCE DONE
filter block_current    IDLE MHSA LN1 FFN LN2 FINISH EMBED
filter block_old        IDLE MHSA LN1 FFN LN2 FINISH
filter head_current     IDLE PROJ_Q PROJ_K PROJ_V SCORES ATTN_V FINISH
filter head_old         IDLE PROJ_Q PROJ_K PROJ_V TRANSP_K SCORES SOFTMAX ATTN_V FINISH
filter mhsa             IDLE ATTN_HEADS PROJ_WO FINISH
filter ffn              IDLE FC1 FC2 FINISH
filter lm_head          IDLE COMPUTE DONE

# variant <name> <rtl file> <sed expression>: a source copy with one line changed
variant() {
  d="$OUT/src_$1"
  rm -rf "$d"; mkdir -p "$d"
  cp -r rtl include "$d/"
  sed "$3" "rtl/$2" > "$d/rtl/$2"
  if cmp -s "rtl/$2" "$d/rtl/$2"; then
    echo "Patch for variant $1 changed nothing in rtl/$2." >&2
    exit 1
  fi
}
variant nocls bert_encoder_top.sv "s/enc_is_last_layer <= 1'b1;/enc_is_last_layer <= 1'b0;/"

# simulate <name> <vvp plusargs...>: uses the vvp built in that run's folder
simulate() {
  name=$1; shift
  if [ "${COMPILE_ONLY:-0}" = 1 ]; then return; fi
  vvp "$OUT/$name/sim.vvp" -fst "$@" | tee "$OUT/$name/simulation.log"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILED=$((FAILED + 1)); echo "FAILED: $name"; fi
}

# model <name> <testbench> <source root with rtl/ and include/> <table dir> <plusargs, quoted>
# The demo testbench only simulates and prints the outputs as RESULT lines.
model() {
  name=$1; tb=$2; root=$3; tables=$4; args=$5
  mkdir -p "$OUT/$name"
  iverilog -g2012 -I "$root/include" -s "$tb" "-P$tb.MEM_DIR=\"$tables\"" \
    -o "$OUT/$name/sim.vvp" "demo/tb/$tb.sv" "$root"/rtl/*.sv || exit 1
  # shellcheck disable=SC2086
  simulate "$name" "+wave=$OUT/$name/trace.fst" $args
}

T="$OUT/tables"

# 1. Full flow, and the "on" side of 2-4
model bert_current tb_demo_bert        .                "$T/bert" ""
model gpt_current  tb_demo_gpt         .                "$T/gpt"  ""
# 2. GPT KV cache off: about 530k cycles, roughly 10 minutes
model gpt_nokv     tb_demo_gpt         .                "$T/gpt"  "+kv=0"
# 3. BERT [CLS] optimisation off
model bert_nocls   tb_demo_bert        "$OUT/src_nocls" "$T/bert" ""
# 4. BERT before the packed X RAM: the d1d1bbe RTL kept in demo/rtl_before
model bert_before  tb_demo_bert_before demo/rtl_before  "$T/bert" ""

if [ "${COMPILE_ONLY:-0}" = 1 ]; then echo "All configurations compiled."; exit 0; fi

# Hardware outputs of every run, then the Python integer reference for the same input
for m in bert gpt; do
  echo
  for r in "$OUT/${m}_"*/simulation.log; do
    echo "== RTL $(basename "$(dirname "$r")")"
    grep '^RESULT' "$r"
  done
  echo "== Python reference"
  "$PY" demo/transformer_reference.py "$m" --mem-dir "$T/$m" | tee "$OUT/reference_$m.log"
done
echo "Runs that failed to simulate: $FAILED"
[ "$FAILED" -eq 0 ]
