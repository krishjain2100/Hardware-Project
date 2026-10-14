#!/bin/sh
# Usage: ./run_mlp.sh [MLP_IMPL] [MATMUL_IMPL] [P] [ZERO_SKIP] [NUM_IMAGES]
set -eu
cd "$(dirname "$0")"
MLP_IMPL=${1:-2}
MATMUL_IMPL=${2:-2}
P=${3:-16}
ZERO_SKIP=${4:-1}
NUM_IMAGES=${5:-1}
mkdir -p out

iverilog -g2012 -Wall -Wno-timescale -I include -s tb_mlp -o out/mlp.vvp \
    -P tb_mlp.MLP_IMPL="$MLP_IMPL" \
    -P tb_mlp.MATMUL_IMPL="$MATMUL_IMPL" \
    -P tb_mlp.P="$P" \
    -P tb_mlp.ZERO_SKIP="$ZERO_SKIP" \
    -P tb_mlp.NUM_IMAGES="$NUM_IMAGES" \
    -P tb_mlp.W_FILE="\"../MLP/mem/weights_p$P.hex\"" \
    rtl/bram.sv rtl/packed_row_rom.sv rtl/mac_array.sv rtl/relu.sv rtl/post_proc.sv \
    rtl/matmul_v1.sv rtl/matmul_v2.sv rtl/matmul.sv \
    rtl/mlp_core.sv rtl/mlp_v1.sv rtl/mlp_v2.sv tb/tb_mlp.sv
vvp -n out/mlp.vvp
