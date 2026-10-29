#!/bin/sh
# Usage: ./run_matmul.sh [MATMUL_IMPL] [P] [ZERO_SKIP]   (MATMUL_IMPL: only 2 is implemented)
set -eu
cd "$(dirname "$0")"
IMPL=${1:-2}
P=${2:-4}
ZERO_SKIP=${3:-1}
mkdir -p out

iverilog -g2012 -Wall -Wno-timescale -I include -s tb_matmul -o out/matmul.vvp \
    -P tb_matmul.MATMUL_IMPL="$IMPL" \
    -P tb_matmul.P="$P" \
    -P tb_matmul.ZERO_SKIP="$ZERO_SKIP" \
    rtl/mac_array.sv rtl/matmul_v2.sv rtl/matmul.sv tb/tb_matmul.sv
vvp -n out/matmul.vvp
