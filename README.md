# Hardware Project
 
This repository contains pure RTL integer matrix-multiplication, MLP, CNN, and Transformer inference architectures.
The original Verilog implementations remain in `matmul.v`, `MLP/`, and `MLP_v2/`.
 
For new work, use [`system_verilog/`](system_verilog/README.md). It contains complete SystemVerilog implementations and self-checking testbenches for:
- **Unified AI Inference Hardware Accelerator Wrapper** ([`WRAPPER_README.md`](system_verilog/WRAPPER_README.md)): Master SoC wrapper integrating all 5 course workloads (FashionMNIST MLP, LeNet-5 Image CNN, Audio DS-CNN-S keyword spotter, SST-2 BERT, and TinyStories GPT) with a configurable packed bus (64 bits by default), runtime model selection, and cycle counter.
- **INT8 TinyStories GPT Autoregressive Decoder** ([`GPT_README.md`](system_verilog/GPT_README.md)): End-to-end 2-layer causal GPT decoder with a hardware KV-cache, at 5,519 cycles per generated token.
- **INT8 BERT Transformer Encoder (SST-2)** ([`BERT_README.md`](system_verilog/BERT_README.md)): End-to-end 2-layer BERT accelerator with one packed activation RAM and an 88.8% faster `[CLS]` last-layer optimization.
- **Audio DS-CNN-S keyword spotter** ([`AUDIO_README.md`](system_verilog/AUDIO_README.md)): Paper-defined Speech Commands V1 keyword spotter with 49×10 MFCC input and 12 outputs. Its default 64-bit wrapper configuration uses 8 output lanes, 16 convolution reduction terms per cycle, and three reusable clip slots; the measured completion gap is 18,159 simulation cycles without output stalls. FPGA timing at this setting remains unmeasured.
- **LeNet & MLP inference datapaths**.

Quick start:

```sh
# Run Unified Hardware Accelerator across all 5 models:
./system_verilog/run_unified_accelerator.sh all

# Or run any individual workload:
./system_verilog/run_unified_accelerator.sh mlp
./system_verilog/run_unified_accelerator.sh lenet
bash system_verilog/run_audio_cnn.sh --synthetic  # DS-CNN-S arithmetic/RTL check
bash system_verilog/run_unified_cnn_stream.sh     # LeNet and audio wrapper streams
bash system_verilog/run_audio_throughput_sweep.sh  # trained audio throughput comparison
./system_verilog/run_unified_accelerator.sh bert
./system_verilog/run_unified_accelerator.sh gpt
```

Architecture details and benchmarks are documented in [`system_verilog/README.md`](system_verilog/README.md), [`system_verilog/GPT_README.md`](system_verilog/GPT_README.md), and [`system_verilog/BERT_README.md`](system_verilog/BERT_README.md).

## Reproducing benchmarks

The consolidated results and exact flow are in [`system_verilog/BENCHMARKS.md`](system_verilog/BENCHMARKS.md) and [`system_verilog/BENCHMARK_PROCEDURE.md`](system_verilog/BENCHMARK_PROCEDURE.md). Transformer weights must come from `train_bert.py` and `train_tinystories.py`; the old random-weight generators are not valid model baselines.

Full PyTorch training, transformer RTL simulation, and Vivado synthesis can each take several minutes or longer. Run them in separate output directories, retain the raw logs, and copy values into the ledger only after the self-checking RTL test passes. Vivado resource, timing, and vectorless-power numbers are not interchangeable with Icarus functional-simulation results.

