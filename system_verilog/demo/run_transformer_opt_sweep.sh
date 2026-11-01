#!/usr/bin/env bash
# BERT/GPT optimisation traces, full model and per module. Run from any directory.
# Each run gets a log and trace.fst in out/transformer_opt/<name>/.
# COMPILE_ONLY=1 builds everything without simulating.
# The tracked RTL is never edited: K_PAR = 1 and [CLS] off are patched into copies.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=out/transformer_opt
PY=${PYTHON:-python3}
FAILED=0
mkdir -p "$OUT"

for m in bert gpt; do
  if [ ! -f "mem/$m/top_w1.mem" ]; then
    echo "Missing mem/$m. Generate it first (see demo/TRANSFORMER_OPT_EXPERIMENTS.md)." >&2
    exit 1
  fi
done

# Table copies: P=16 as exported, other P repacked, always with the goldens
for m in bert gpt; do
  rm -rf "$OUT/tables/${m}_p16"; mkdir -p "$OUT/tables/${m}_p16"
  cp mem/$m/*.mem "$OUT/tables/${m}_p16/"
  for p in 4 8; do
    d="$OUT/tables/${m}_p$p"
    rm -rf "$d"; mkdir -p "$d"
    "$PY" python/weight_gen/repack_transformer_tables.py --p "$p" --source "mem/$m" --outdir "$d" || exit 1
    for f in expected_cls_vec expected_logits input_tokens prompt_tokens expected_tokens; do
      if [ -f "mem/$m/$f.mem" ]; then cp "mem/$m/$f.mem" "$d/"; fi
    done
  done
done

# The RTL and testbenches from before the optimisations
rm -rf "$OUT/old"; mkdir -p "$OUT/old"
git -C .. archive d1d1bbe system_verilog/rtl system_verilog/tb system_verilog/include | tar -x -C "$OUT/old" || exit 1
OLD="$OUT/old/system_verilog"

# variant <name> <rtl file> <sed expression>: a source copy with one line changed
variant() {
  d="$OUT/src_$1"
  rm -rf "$d"; mkdir -p "$d"
  cp -r rtl tb include "$d/"
  sed "$3" "rtl/$2" > "$d/rtl/$2"
  if cmp -s "rtl/$2" "$d/rtl/$2"; then
    echo "Patch for variant $1 changed nothing in rtl/$2." >&2
    exit 1
  fi
}
variant k1    ffn_core.sv         's/localparam int K_PAR        = 2;/localparam int K_PAR        = 1;/'
variant nocls bert_encoder_top.sv "s/enc_is_last_layer <= 1'b1;/enc_is_last_layer <= 1'b0;/"

# simulate <name> <vvp plusargs...>: uses the vvp built in that run's folder
simulate() {
  name=$1; shift
  if [ "${COMPILE_ONLY:-0}" = 1 ]; then return; fi
  vvp "$OUT/$name/sim.vvp" -fst "$@" | tee "$OUT/$name/simulation.log"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILED=$((FAILED + 1)); echo "FAILED: $name"; fi
}

# model <name> <bert|gpt> <source root> <table dir> <plusargs, quoted> [iverilog flags...]
model() {
  name=$1; m=$2; root=$3; tables=$4; args=$5; shift 5
  if [ "$m" = bert ]; then tb=tb_bert_encoder_top; else tb=tb_gpt_decoder_top; fi
  mkdir -p "$OUT/$name"
  iverilog -g2012 -I "$root/include" -s "$tb" -s "opt_probe_$m" \
    "-P$tb.MEM_DIR=\"$tables\"" "$@" -o "$OUT/$name/sim.vvp" \
    "$root/tb/$tb.sv" "$root"/rtl/*.sv demo/tb/transformer_wave_probe.sv || exit 1
  # shellcheck disable=SC2086
  simulate "$name" "+optwave=$OUT/$name/trace.fst" $args
}

# unit <name> <testbench> [iverilog flags...]: a demo/tb module testbench
unit() {
  name=$1; tb=$2; shift 2
  mkdir -p "$OUT/$name"
  iverilog -g2012 -I include -s "$tb" "$@" -o "$OUT/$name/sim.vvp" "demo/tb/$tb.sv" rtl/*.sv || exit 1
  simulate "$name" "+wave=$OUT/$name/trace.fst"
}

T="$OUT/tables"

# ---- Full model, most to least impressive ----
model gpt_current  gpt  . "$T/gpt_p16"  "" -DCURRENT
model bert_current bert . "$T/bert_p16" "" -DCURRENT
# 1. GPT KV cache off
model gpt_nokv     gpt  . "$T/gpt_p16"  "+kv=0" -DCURRENT
# 2. Before T13-T20
model bert_before  bert "$OLD" "$T/bert_p16" ""
model gpt_before   gpt  "$OLD" "$T/gpt_p16"  ""
# 3. BERT [CLS] optimisation off
model bert_nocls   bert "$OUT/src_nocls" "$T/bert_p16" "+cls_off" -DCURRENT
# 4. FFN K_PAR = 1
model bert_k1      bert "$OUT/src_k1" "$T/bert_p16" "" -DCURRENT
model gpt_k1       gpt  "$OUT/src_k1" "$T/gpt_p16"  "" -DCURRENT
# 5. Lane width
for p in 8 4; do
  model bert_p$p   bert . "$T/bert_p$p" "" -DCURRENT -Ptb_bert_encoder_top.P=$p
  model gpt_p$p    gpt  . "$T/gpt_p$p"  "" -DCURRENT -Ptb_gpt_decoder_top.P=$p
done

# ---- Modules, most to least impressive ----
unit mod_lm_head   tb_opt_lm_head   "-Ptb_opt_lm_head.MEM_DIR=\"$T/gpt_p16\""
unit mod_layernorm tb_opt_layernorm
unit mod_softmax   tb_opt_softmax
unit mod_post_proc tb_opt_post_proc

# attention_core: the existing self-checking testbench with the wave probe
A=mem/blocks/attention
"$PY" python/weight_gen/gen_attention_weights.py --seq-len 16 --d-model 16 --d-k 16 --p 16 \
  --proj-shift 1 --scale-shift 7 --outdir "$A" || exit 1
mkdir -p "$OUT/mod_attention"
iverilog -g2012 -I include -s tb_attention -s opt_probe_attention \
  "-Ptb_attention.WQ_FILE=\"$A/attention_wq.hex\"" "-Ptb_attention.WK_FILE=\"$A/attention_wk.hex\"" \
  "-Ptb_attention.WV_FILE=\"$A/attention_wv.hex\"" "-Ptb_attention.X_FILE=\"$A/attention_x.hex\"" \
  "-Ptb_attention.SCORES_FILE=\"$A/attention_scores_golden.hex\"" \
  "-Ptb_attention.GOLDEN_FILE=\"$A/attention_out_golden.hex\"" \
  -o "$OUT/mod_attention/sim.vvp" tb/tb_attention.sv rtl/*.sv demo/tb/transformer_wave_probe.sv || exit 1
simulate mod_attention "+optwave=$OUT/mod_attention/trace.fst"

# ffn_core: K_PAR = 1 and 2 in one simulation, using a renamed K_PAR = 1 copy
sed -e 's/^module ffn_core/module ffn_core_k1/' \
    -e 's/localparam int K_PAR        = 2;/localparam int K_PAR        = 1;/' rtl/ffn_core.sv > "$OUT/ffn_core_k1.sv"
unit mod_ffn tb_opt_ffn "-Ptb_opt_ffn.MEM_DIR=\"$T/gpt_p16\"" "$OUT/ffn_core_k1.sv"

# classifier_head: the existing self-checking testbench with the wave probe
"$PY" python/weight_gen/gen_classifier_weights.py --outdir mem/blocks/classifier || exit 1
mkdir -p "$OUT/mod_classifier"
iverilog -g2012 -I include -s tb_classifier_head -s opt_probe_classifier \
  -o "$OUT/mod_classifier/sim.vvp" tb/tb_classifier_head.sv rtl/classifier_head.sv rtl/tree_sum.sv \
  demo/tb/transformer_wave_probe.sv || exit 1
simulate mod_classifier "+optwave=$OUT/mod_classifier/trace.fst"

if [ "${COMPILE_ONLY:-0}" = 1 ]; then echo "All configurations compiled."; exit 0; fi

echo
grep -HE 'TOTAL INFERENCE LATENCY|GENERATION COMPLETED|PASS|SUCCESS|latency|cycles$' "$OUT"/*/simulation.log \
  | grep -vE '\[FSM\]|\[Cycle|\| *PASS'
echo "Runs that failed: $FAILED"
[ "$FAILED" -eq 0 ]
