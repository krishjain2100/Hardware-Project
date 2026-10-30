#!/bin/sh
# Usage (from system_verilog/): sh demo/run_demo.sh all | matmul [P] | mlp_layer [P] | mlp_net [P]
# Creates the trained vectors in mem/demo/ on the first run, then compiles and
# runs each demo testbench: logs in demo/logs/, waveforms in demo/waves/*.fst.
set -eu
cd "$(dirname "$0")/.."
WHAT=${1:-all}

if [ ! -f mem/demo/net_logits.hex ]; then
  PYTHON=${PYTHON:-python3}
  for cand in "$PYTHON" "$HOME"/miniforge3/envs/*/bin/python3 "$HOME"/miniforge3/bin/python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import torch, torchvision' 2>/dev/null; then
      PYTHON=$cand
      break
    fi
  done
  "$PYTHON" python/weight_gen/gen_demo_vectors.py
fi
mkdir -p demo/out demo/waves demo/logs

# only the rtl each demo needs, so it does not depend on the other models
MATMUL_SRC="rtl/mac_array.sv rtl/mac_tree_array.sv rtl/matmul_v2.sv rtl/matmul.sv"
MLP_SRC="rtl/bram.sv rtl/packed_row_ram.sv rtl/packed_row_rom.sv rtl/mac_array.sv
  rtl/mac_tree_array.sv rtl/matmul_v2.sv rtl/addBias.sv rtl/post_proc.sv
  rtl/reluElement.sv rtl/packedRelu.sv rtl/mlp_core.sv rtl/mlp_net.sv"

status=0
# run NAME TOP [iverilog options]: compile, simulate, print the PASS/FAIL line
run() {
  name=$1; top=$2; shift 2
  case "$top" in
    tb_demo_matmul) src=$MATMUL_SRC ;;
    *) src=$MLP_SRC ;;
  esac
  iverilog -g2012 -I include -s "$top" "$@" -o "demo/out/$name.vvp" "demo/tb/$top.sv" $src
  vvp -n "demo/out/$name.vvp" -fst "+vcd=demo/waves/$name.fst" > "demo/logs/$name.log"
  if ! grep '^PASS' "demo/logs/$name.log"; then
    echo "FAIL $name, see demo/logs/$name.log"
    status=1
  fi
}

matmul() {
  P=${1:-4}
  run "matmul_p${P}_dense" tb_demo_matmul -P tb_demo_matmul.P="$P" -P tb_demo_matmul.ZERO_SKIP=0
  run "matmul_p${P}_zero_skip" tb_demo_matmul -P tb_demo_matmul.P="$P" -P tb_demo_matmul.ZERO_SKIP=1
}

mlp_layer() {
  P=${1:-16}
  run "mlp_layer_p$P" tb_demo_mlp_layer -P tb_demo_mlp_layer.P="$P" \
    -P "tb_demo_mlp_layer.W_FILE=\"mem/demo/l1_w_p$P.hex\"" \
    -P "tb_demo_mlp_layer.B_FILE=\"mem/demo/l1_b_p$P.hex\""
}

mlp_net() {
  P=${1:-16}
  set --
  for l in 0 1 2; do
    set -- "$@" -P "tb_demo_mlp_net.L${l}_W=\"mem/demo/l${l}_w_p$P.hex\"" \
                -P "tb_demo_mlp_net.L${l}_B=\"mem/demo/l${l}_b_p$P.hex\""
  done
  run "mlp_net_p$P" tb_demo_mlp_net -P tb_demo_mlp_net.P="$P" "$@"
}

case "$WHAT" in
  all) matmul; mlp_layer; mlp_net ;;
  matmul|mlp_layer|mlp_net) shift; "$WHAT" "$@" ;;
  *) echo "Usage: $0 all | matmul [P] | mlp_layer [P] | mlp_net [P]" >&2; exit 2 ;;
esac
exit $status
