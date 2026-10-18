# Hardware Project
 
This repository contains pure RTL integer matrix-multiplication, MLP, CNN, and Transformer inference architectures.
The original Verilog implementations remain in `matmul.v`, `MLP/`, and `MLP_v2/`.
 
For new work, use [`system_verilog/`](system_verilog/README.md). It contains complete SystemVerilog implementations and self-checking testbenches for:
- **INT8 SST-2 Sentiment Analysis Transformer** ([`TRANSFORMER_README.md`](system_verilog/TRANSFORMER_README.md)): End-to-end 2-layer Transformer accelerator with ping-pong buffering and a 91.4% faster `[CLS]` last-layer optimization.
- **Audio Spectrogram CNN** ([`AUDIO_README.md`](system_verilog/AUDIO_README.md)): End-to-end log-mel spectrogram keyword-spotting accelerator.
- **LeNet & MLP inference datapaths**.

Quick start:

```sh
cd system_verilog

# Run INT8 SST-2 Sentiment Transformer inference & benchmark
./run_sst2_top.sh

# Run matrix multiplication & MLP benchmarks
./run_matmul.sh 2 4 1
./run_mlp.sh 2 2 16 1 1
```

Architecture details and benchmarks are documented in [`system_verilog/README.md`](system_verilog/README.md) and [`system_verilog/TRANSFORMER_README.md`](system_verilog/TRANSFORMER_README.md).

