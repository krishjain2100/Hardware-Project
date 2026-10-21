# Hardware Project
 
This repository contains pure RTL integer matrix-multiplication, MLP, CNN, and Transformer inference architectures.
The original Verilog implementations remain in `matmul.v`, `MLP/`, and `MLP_v2/`.
 
For new work, use [`system_verilog/`](system_verilog/README.md). It contains complete SystemVerilog implementations and self-checking testbenches for:
- **INT8 TinyStories GPT Autoregressive Decoder** ([`GPT_README.md`](system_verilog/GPT_README.md)): End-to-end 2-layer causal GPT decoder with hardware KV-cache yielding ~17× faster per-token generation.
- **INT8 BERT Transformer Encoder (SST-2)** ([`BERT_README.md`](system_verilog/BERT_README.md)): End-to-end 2-layer BERT accelerator with ping-pong buffering and a 91.4% faster `[CLS]` last-layer optimization.
- **Audio Spectrogram CNN** ([`AUDIO_README.md`](system_verilog/AUDIO_README.md)): End-to-end log-mel spectrogram keyword-spotting accelerator.
- **LeNet & MLP inference datapaths**.

Quick start:

```sh
cd system_verilog

# Run INT8 TinyStories GPT Decoder inference with KV-Cache (~4s)
./verify_tinystories.sh

# Run INT8 BERT Transformer Encoder on SST-2 sentiment review
./run_bert_top.sh

# Run matrix multiplication & MLP benchmarks
./run_matmul.sh 2 4 1
./run_mlp.sh 2 2 16 1 1
```

Architecture details and benchmarks are documented in [`system_verilog/README.md`](system_verilog/README.md), [`system_verilog/GPT_README.md`](system_verilog/GPT_README.md), and [`system_verilog/BERT_README.md`](system_verilog/BERT_README.md).

