#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
P=16
C1_K_PAR=3
C2_K_PAR=3
WAV=
usage() {
  echo "Usage: $0 [-p P|--p P] [--c1-kpar N] [--c2-kpar N] [audio.wav]"
}
while [ "$#" -gt 0 ]; do
  case "$1" in
    -p|--p) [ "$#" -ge 2 ] || { usage >&2; exit 2; }; P=$2; shift 2 ;;
    --c1-kpar) [ "$#" -ge 2 ] || { usage >&2; exit 2; }; C1_K_PAR=$2; shift 2 ;;
    --c2-kpar) [ "$#" -ge 2 ] || { usage >&2; exit 2; }; C2_K_PAR=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) [ -z "$WAV" ] || { echo "Only one WAV path may be supplied" >&2; exit 2; }; WAV=$1; shift ;;
  esac
done
case "$P" in *[!0-9]*|'') echo "P must be an integer" >&2; exit 2;; esac
[ "$P" -ge 2 ] || { echo "P must be at least 2" >&2; exit 2; }
for kpar in "$C1_K_PAR" "$C2_K_PAR"; do
  case "$kpar" in *[!0-9]*|'') echo "K_PAR must be a positive integer" >&2; exit 2;; esac
  [ "$kpar" -ge 1 ] || { echo "K_PAR must be a positive integer" >&2; exit 2; }
done
if [ -n "$WAV" ]; then
  [ -f "$WAV" ] || { echo "WAV not found: $WAV" >&2; exit 2; }
  python3 system_verilog/python/weight_gen/gen_audio_cnn_vectors.py --p "$P" --c1-kpar "$C1_K_PAR" --c2-kpar "$C2_K_PAR" "$WAV"
else
  python3 system_verilog/python/weight_gen/gen_audio_cnn_vectors.py --p "$P" --c1-kpar "$C1_K_PAR" --c2-kpar "$C2_K_PAR"
fi
mkdir -p system_verilog/out
iverilog -g2012 -Wall -Wno-timescale -I system_verilog/include -s tb_audio_cnn -o system_verilog/out/audio_cnn.vvp \
  -P tb_audio_cnn.P="$P" \
  -P tb_audio_cnn.C1_K_PAR="$C1_K_PAR" -P tb_audio_cnn.C2_K_PAR="$C2_K_PAR" \
  system_verilog/rtl/bram.sv system_verilog/rtl/reluElement.sv system_verilog/rtl/maxPoolElement.sv \
  system_verilog/rtl/packed_row_ram.sv system_verilog/rtl/packed_row_rom.sv \
  system_verilog/rtl/mac_array.sv system_verilog/rtl/mac_tree_array.sv system_verilog/rtl/matmul_v1.sv system_verilog/rtl/matmul_v2.sv system_verilog/rtl/matmul.sv \
  system_verilog/rtl/addBias.sv system_verilog/rtl/post_proc.sv system_verilog/rtl/packedRelu.sv \
  system_verilog/rtl/packedMaxPool.sv system_verilog/rtl/poolWrapper.sv system_verilog/rtl/pool_stream.sv \
  system_verilog/rtl/packed_row_ram_rw.sv system_verilog/rtl/conv_line_buffer.sv system_verilog/rtl/convLayer.sv \
  system_verilog/rtl/mlp_core.sv system_verilog/rtl/flatten_hwc.sv system_verilog/rtl/argmax_tree.sv system_verilog/rtl/audioCNN.sv system_verilog/tb/tb_audio_cnn.sv
vvp -n system_verilog/out/audio_cnn.vvp
python3 system_verilog/python/validate_audio_cnn.py
