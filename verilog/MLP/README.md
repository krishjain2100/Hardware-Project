# MLP inference accelerator — Fashion-MNIST 784-256-128-10

## Model / quantization
- Float MLP (ReLU), trained in `python/train.py`: **89.66%** test accuracy.
- Post-training int8 quantization (`python/quantize_export.py`): **89.57%** test accuracy.
  - input pixels: `x_q = round(p*127/255)` in [0,127]
  - weights: per-layer symmetric int8; biases: int32 (scale `s_in*s_w`)
  - hidden layers: `y = clamp((acc*M + 2^(S-1)) >>> S, 0, 127)` (ReLU fused into the clamp)
  - last layer: raw int32 logits; argmax in hardware
- `QuantMLP` in `python/qmodel.py` is the bit-exact PyTorch golden model of the hardware.

## Hardware (`rtl/`)
| file | content |
|---|---|
| `mlp_top.v` | controller FSM (layer engine built in), activation ping-pong buffers, weight/bias ROMs, drain logic, argmax |
| `mac_array.v` | P parallel int8×int8 → int32 MAC lanes (activation broadcast) |
| `post_proc.v` | bias add → ×M → rounding shift → ReLU/clamp (shared, 1 neuron/cycle) |
| `../bram.v` | the project's existing BRAM model (shared, not copied) |

Parameters (same as `../MLP_v2`, which builds the same MLP on a separate reusable `matmul_vec`):
- `P` — number of lanes; `mem/weights_p{P}.hex` exists for P = 1, 2, 4, 8, 16, 32.
- `ZERO_SKIP` — 0: dense activation buffers; 1: buffers hold only the nonzero activations as
  (index, value) lists and only those are processed (a group of P neurons costs max(nnz, P)
  cycles instead of K). Results are bit-identical in both modes.

Cycles per inference: dense ≈ Σ ceil(N/P)·K + ~21 per layer (P=1: 234,774, P=16: 14,784);
zero-skip depends on the image (see `out/reg2_*.log` for averages).

## Running (from this `MLP/` directory)
```
cd python
python train.py              # only once (models/mlp_fp32.pt)
python quantize_export.py    # only once (mem/*.hex, mem/mlp_params.vh, models/qparams.pt)
python make_vectors.py --idx 123            # demo: one test image, prints PyTorch outputs
python make_vectors.py --start 0 --count 100  # regression
cd ..
sh run_sim.sh 16 1           # Icarus Verilog: P=16, ZERO_SKIP=1   (args: P ZERO_SKIP [NUM_IMG])
sh run_sim.sh 16 0           # dense baseline
```
Demo mode (1 image) also writes `out/hw_{l1,l2,logits}.txt` next to `out/torch_{l1,l2,logits}.txt`.

**Vivado:** add `rtl/*.v` and `../bram.v` as design sources and `tb/tb_mlp.v` as the simulation source, add `mem/` to the
include directories (for `mlp_params.vh`), and set the TB generics `P`, `ZERO_SKIP`, `NUM_IMG`, `W_FILE`. The TB opens
`mem/...` and `out/...` by relative path, so either use absolute paths or copy `mem/` (and create `out/`)
in the xsim run directory.
