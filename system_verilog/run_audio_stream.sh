#!/usr/bin/env bash
# Trained audio inference, arbitrary WAV stream, exact pooled/logit checks.
set -euo pipefail
cd "$(dirname "$0")/.."
p=${P:-16}; c1=${C1_K_PAR:-3}; c2=${C2_K_PAR:-6}
slots=${AUDIO_SLOTS:-2}; memopt=${MEMORY_OPT:-2}
weights=${AUDIO_WEIGHTS:-system_verilog/mem/audio/trained/weights.npz}
out=${RESULT_DIR:-system_verilog/out/audio_stream}
mkdir -p "$out"
if [[ ! -f "$weights" ]]; then
  echo "Missing trained weights: $weights. Run bash system_verilog/run_train_audio_weights.sh first." >&2; exit 1
fi
if [[ $# == 0 ]]; then
  echo 'Usage: bash system_verilog/run_audio_stream.sh sample1.wav [sample2.wav ...]' >&2; exit 2
fi
for wav in "$@"; do
  [[ -f "$wav" ]] || { echo "WAV not found: $wav" >&2; exit 2; }
done
python3 system_verilog/python/weight_gen/gen_audio_cnn_vectors.py --p "$p" --c1-kpar "$c1" --c2-kpar "$c2" --weights "$weights" --outdir "$out/vectors" "$@" > "$out/reference.log"
read -r s1 s2 sf < <(python3 -c 'import json,sys; print(*json.load(open(sys.argv[1]))["shifts"])' "$out/vectors/vectors.json")
rtl=${AUDIO_RTL_DIR:-system_verilog/rtl}
args=()
if [[ ${AUDIO_BASELINE:-0} == 1 ]]; then args+=(-DAUDIO_BASELINE); fi
iverilog -g2012 -I system_verilog/include -s tb_audio_stream "${args[@]}" \
  -Ptb_audio_stream.P="$p" -Ptb_audio_stream.C1_K_PAR="$c1" -Ptb_audio_stream.C2_K_PAR="$c2" \
  -Ptb_audio_stream.IMAGE_SLOTS="$slots" -Ptb_audio_stream.MEMORY_OPT="$memopt" \
  -Ptb_audio_stream.IMAGES="$#" -Ptb_audio_stream.STALL="${STALL:-0}" -Ptb_audio_stream.RESET_MID="${RESET_MID:-0}" \
  -Ptb_audio_stream.C1_SHIFT="$s1" -Ptb_audio_stream.C2_SHIFT="$s2" -Ptb_audio_stream.FC1_SHIFT="$sf" \
  -Ptb_audio_stream.ROM_DIR="\"$out/vectors\"" -o "$out/simulation.vvp" \
  "$rtl"/*.sv system_verilog/tb/tb_audio_stream.sv > "$out/compile.log" 2>&1
vvp "$out/simulation.vvp" > "$out/simulation.log"
python3 - "$out/simulation.log" "$@" <<'PY'
import re,sys
labels=['yes','no','up','down','left','right','go','stop','reserved8','reserved9']
s=open(sys.argv[1]).read()
if 'PASS audio stream' not in s or re.search(r'ERROR:|FATAL:',s):raise SystemExit('RTL validation failed; see '+sys.argv[1])
for line in re.findall(r'^RESULT .*$',s,re.M):
    fields=dict(re.findall(r'(\w+)=(\d+)',line));i=int(fields['sample']);c=int(fields['class'])
    print(f'{sys.argv[2+i]} -> {labels[c]} (class {c}); latency {fields["latency"]} cycles, completion gap {fields["interval"]}')
print(re.search(r'^PASS .*$',s,re.M)[0]);print('All ten logits per sample:',sys.argv[1])
PY
