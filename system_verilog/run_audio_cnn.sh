#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python3 system_verilog/python/gen_audio_cnn_vectors.py "$@"
mkdir -p system_verilog/out
iverilog -g2012 -Wall -Wno-timescale -I system_verilog/include -s tb_audio_cnn -o system_verilog/out/audio_cnn.vvp \
  system_verilog/rtl/bram.sv system_verilog/rtl/reluElement.sv system_verilog/rtl/maxPoolElement.sv \
  system_verilog/rtl/packed_row_ram.sv system_verilog/rtl/packed_row_rom.sv \
  system_verilog/rtl/mac_array.sv system_verilog/rtl/matmul_v1.sv system_verilog/rtl/matmul_v2.sv system_verilog/rtl/matmul.sv \
  system_verilog/rtl/addBias.sv system_verilog/rtl/post_proc.sv system_verilog/rtl/packedRelu.sv \
  system_verilog/rtl/packedMaxPool.sv system_verilog/rtl/poolWrapper.sv system_verilog/rtl/convLayer.sv \
  system_verilog/rtl/mlp_core.sv system_verilog/rtl/flatten_hwc.sv system_verilog/rtl/audioCNN.sv system_verilog/tb/tb_audio_cnn.sv
vvp -n system_verilog/out/audio_cnn.vvp
python3 system_verilog/python/validate_audio_cnn.py
