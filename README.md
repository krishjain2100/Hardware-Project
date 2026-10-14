# Hardware Project

This repository contains integer matrix-multiplication and three-layer MLP inference RTL.
The original Verilog implementations remain in `matmul.v`, `MLP/`, and `MLP_v2/`.

For new work, use [`system_verilog/`](system_verilog/README.md). It contains the cleaned-up
SystemVerilog design, self-checking testbenches, and a compile-time selector that lets either
MLP entry module use either matrix-multiplication implementation.

Quick start:

```sh
cd system_verilog
./run_matmul.sh 2 4 1
./run_mlp.sh 2 2 16 1 1
```

The arguments and architecture are documented in `system_verilog/README.md`.
