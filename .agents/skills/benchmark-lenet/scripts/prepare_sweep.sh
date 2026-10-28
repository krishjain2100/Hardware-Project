#!/usr/bin/env bash
set -euo pipefail

repo_root=$(git rev-parse --show-toplevel)
cd "$repo_root"

if (($#)); then
  parallelism=("$@")
else
  parallelism=(1 2 4 8 16 32)
fi

rom_files=(
  tb_c1_weights.hex tb_c1_bias.hex
  tb_c2_weights.hex tb_c2_bias.hex
  tb_c3_weights.hex tb_c3_bias.hex
  tb_fc1_weights.hex tb_fc1_bias.hex
  tb_fc2_weights.hex tb_fc2_bias.hex
)

for p in "${parallelism[@]}"; do
  case "$p" in
    1|2|4|8|16|32) ;;
    *) echo "unsupported LeNet P: $p" >&2; exit 2 ;;
  esac

  python3 system_verilog/python/gen_lenet_golden.py --p "$p"
  sweep_dir="benchmark_mem_sweeps/lenet/p$p"
  mkdir -p "$sweep_dir"
  for rom in "${rom_files[@]}"; do
    cp "system_verilog/mem/$rom" "$sweep_dir/$rom"
  done

  sim="/tmp/tb_lenet_p$p.vvp"
  iverilog -g2012 -s tb_lenet -Ptb_lenet.P="$p" \
    -I system_verilog/include -o "$sim" \
    system_verilog/tb/tb_lenet.sv system_verilog/rtl/*.sv
  vvp "$sim"
done
