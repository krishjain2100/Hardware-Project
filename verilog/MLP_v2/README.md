# MLP_v2 — reusable P-lane matmul + zero-activation skipping

Same model, weights and test vectors as `../MLP` (Fashion-MNIST 784-256-128-10, int8).
`../MLP` is the same design with the layer engine built into `mlp_top` (same ports, parameters,
testbench and `ZERO_SKIP` option); this version moves the engine into a reusable matmul.

## What changed vs `../MLP`
- **`rtl/matmul_vec.v`** — standalone, reusable matrix multiply `C[MxN] = A[MxK]·B[KxN]`
  (int8 → int32) with P parallel lanes, runtime sizes (M, K, N, B base address) and a
  streamed C output. Successor of `../matmul.v` (1 MAC/cycle, K+2 cycles per
  output, K×8-bit row buffer, compile-time sizes).
- **Zero-skip (`ZERO_SKIP = 1`)** — activation buffers store only nonzero activations as
  (index, value) lists, appended by the producer (input loader / post_proc). matmul_vec streams
  only those, so a group of P neurons costs max(nnz, P) cycles instead of K.
  `ZERO_SKIP = 0` gives the dense baseline from the same code.
- **`rtl/mlp_top.v`** — now just sequencing: one `matmul_vec` + one `post_proc` reused for all
  three layers, ping-pong buffers, bias ROM, argmax.
- Shared, not copied: `../bram.v`, `../MLP/rtl/mac_array.v`, `../MLP/rtl/post_proc.v`;
  weights and test vectors from `../MLP/mem`.

## Results (Icarus behavioral simulation, all bit-exact vs PyTorch)
| P | dense cycles | zero-skip cycles | speedup | images checked |
|---|---|---|---|---|
| 1  | 234,789 | 106,072 | 2.21× | 30 / 50 |
| 2  | – | 53,057 | – | 50 |
| 4  | 58,796 | 26,585 | 2.21× | 30 / 50 |
| 8  | – | 13,358 | – | 50 |
| 16 | 14,799 | 7,073 | 2.09× | 200 / **1000** |
| 32 | 7,551 | 3,485 | 2.17× | 30 / 50 |

Original `../matmul.v` dataflow on this MLP: 256·786 + 128·258 + 10·130 = 235,540 cycles.
P=16 + zero-skip: 7,073 cycles (≈33× fewer). Accuracy on test images 0–999: 901/1000 (90.1%),
identical to the PyTorch int8 model.

## Running (from this `MLP_v2/` directory)
```
cd ../MLP/python && python make_vectors.py --idx 123 && cd ../../MLP_v2   # demo vectors
sh run_sim.sh 16 1          # P=16, zero-skip on   (args: P ZERO_SKIP [NUM_IMG])
sh run_sim.sh 16 0          # dense baseline
sh run_matmul_tests.sh      # standalone matmul_vec tests (incl. ../matrix_{a,b,c}.txt 8x8)
```
Demo mode (1 image) writes `out/hw_{l1,l2,logits}.txt`, comparable with `../MLP/out/torch_*.txt`.
For Vivado: sources are `rtl/*.v`, `../bram.v`, `../MLP/rtl/mac_array.v`, `../MLP/rtl/post_proc.v`;
add `../MLP/mem` as include directory and adjust the relative `../MLP/mem/...` paths in
`tb/tb_mlp.v` to absolute paths if xsim runs from another directory.
