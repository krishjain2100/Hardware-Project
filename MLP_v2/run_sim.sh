#!/bin/sh
# Behavioral simulation of the MLP with Icarus Verilog.
#   ./run_sim.sh [P] [ZERO_SKIP] [NUM_IMG]   (defaults: 16, 1, all images in the vector set)
# Test vectors / weights come from ../MLP (generate with ../MLP/python/make_vectors.py).
cd "$(dirname "$0")" || exit 1
P=${1:-16}
ZS=${2:-1}
NUM_IMG=${3:-$(cat ../MLP/mem/num_img.txt)}
VERBOSE=1
[ "$NUM_IMG" -gt 20 ] && VERBOSE=0
mkdir -p out
iverilog -g2005 -Wall -Wno-timescale -I ../MLP/mem -o out/sim_p${P}_zs${ZS}.vvp -s tb_mlp \
    -P tb_mlp.P="$P" -P tb_mlp.ZERO_SKIP="$ZS" -P tb_mlp.NUM_IMG="$NUM_IMG" -P tb_mlp.VERBOSE="$VERBOSE" \
    -P tb_mlp.W_FILE="\"../MLP/mem/weights_p$P.hex\"" \
    ../bram.v ../MLP/rtl/mac_array.v ../MLP/rtl/post_proc.v rtl/matmul_vec.v rtl/mlp_top.v tb/tb_mlp.v || exit 1
vvp -n out/sim_p${P}_zs${ZS}.vvp
