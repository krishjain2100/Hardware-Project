#!/bin/sh
# Standalone regression of matmul_vec over sizes x P x ZERO_SKIP (Icarus Verilog).
cd "$(dirname "$0")" || exit 1
mkdir -p out
# "M K N USE_FILES SEED"
CASES="8_8_8_1_1 3_37_21_0_7 2_5_40_0_3 4_64_33_0_11 1_784_256_0_5"
for c in $CASES; do
    set -- $(echo "$c" | tr '_' ' ')
    for P in 1 4 16; do
        for ZS in 0 1; do
            iverilog -g2005 -Wall -Wno-timescale -o out/tb_mm.vvp -s tb_matmul_vec \
                -P tb_matmul_vec.P=$P -P tb_matmul_vec.ZERO_SKIP=$ZS \
                -P tb_matmul_vec.M=$1 -P tb_matmul_vec.K=$2 -P tb_matmul_vec.N=$3 \
                -P tb_matmul_vec.USE_FILES=$4 -P tb_matmul_vec.SEED=$5 \
                ../MLP/rtl/mac_array.v rtl/matmul_vec.v tb/tb_matmul_vec.v || exit 1
            vvp -n out/tb_mm.vvp | grep -v '\$finish'
        done
    done
done
