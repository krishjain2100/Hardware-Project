# Shared steps for the per-scenario scripts (sourced, not run directly).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# GTKWave state-name filters used by the layouts in gtkw/
filter() { f=gtkw/tx_$1.flt; shift; : > "$f"; i=0; for n in "$@"; do echo "$i $n" >> "$f"; i=$((i + 1)); done; }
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

# input.txt -> token file read by the testbench (and by the Python reference)
tokens() { python3 tokens.py "$1" || exit 1; }

# run <name> <testbench> <source folder with rtl/ and include/> <weights> [plusargs]
run() {
  name=$1; tb=$2; src=$3; mem=$4; shift 4
  mkdir -p "waves/$name" build
  iverilog -g2012 -I "$src/include" -s "$tb" "-P$tb.MEM_DIR=\"$mem\"" \
    -o "build/$name.vvp" "tb/$tb.sv" "$src"/rtl/*.sv 2>/dev/null || { echo "BUILD FAILED: $name"; exit 1; }
  echo "Simulating $name ..."
  vvp "build/$name.vvp" -fst "+wave=waves/$name/trace.fst" "$@" > "waves/$name/simulation.log" || { echo "SIM FAILED: $name"; exit 1; }
  echo "== Hardware ($name)"; grep '^RESULT' "waves/$name/simulation.log" | grep -v 'cls_vec\|tokens\|kv_cache'
}

# [CLS] optimisation off: a copy of the RTL with one line changed (rtl/ is not edited)
make_nocls() {
  rm -rf build/src_nocls; mkdir -p build/src_nocls; cp -r rtl include build/src_nocls/
  sed "s/enc_is_last_layer <= 1'b1;/enc_is_last_layer <= 1'b0;/" rtl/bert_encoder_top.sv > build/src_nocls/rtl/bert_encoder_top.sv
}


view() { [ "${NO_VIEW:-0}" = 1 ] && return; gtkwave "$1" "$2" >/dev/null 2>&1 & }
