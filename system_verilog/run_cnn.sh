#!/bin/sh
set -eu
cd "$(dirname "$0")"
P=${1:-4}
python3 python/make_cnn_mem.py --p "$P"
mkdir -p out
iverilog -g2012 -Wall -Wno-timescale -I include -s tb_cnn -o out/cnn.vvp \
 -P tb_cnn.P="$P" rtl/bram.sv rtl/packed_row_rom.sv rtl/mac_array.sv rtl/relu.sv \
 rtl/matmul_v1.sv rtl/matmul_v2.sv rtl/matmul.sv rtl/cnn.sv tb/tb_cnn.sv
vvp -n out/cnn.vvp
