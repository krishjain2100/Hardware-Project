# COL-8085 inference accelerator

This package contains the HDL, Python model definitions and inference code, memory initialization files, top-level testbenches, and execution scripts. Original project files were copied, not moved. The report is submitted separately.

## Design hierarchy

| Model | Top module | Architecture and principal submodules |
|---|---|---|
| FashionMNIST MLP | `mlp_net` | 784 → FC256/ReLU → FC128/ReLU → FC10. Three `mlp_core` layers use `matmul_v2`, MAC arrays, packed memories, bias addition and requantization. |
| MNIST LeNet-5 | `lenet` | Conv5×5/6 → pool2 → Conv5×5/16 → pool2 → Conv5×5/120 → FC84 → FC10. Uses `convLayer`, `conv_line_buffer`, MAC trees, `pool_stream` and `mlp_core`. |
| Speech Commands DS-CNN-S | `audioCNN` | 49×10 MFCC → 10×4 stride-2 conv64 → four depthwise3×3/pointwise1×1 blocks → global average pool → FC12. Three engines use rectangular/depthwise/pointwise term generators and MAC trees. |
| SST-2 BERT | `bert_encoder_top` | Embedding/LayerNorm → two folded transformer passes → final [CLS] classifier. Four heads, hidden dimension 64, FFN dimension 256, sequence length 32, vocabulary 2048. |
| TinyStories GPT | `gpt_decoder_top` | Embedding/LayerNorm → two folded causal transformer passes with KV cache → `lm_head` projection/argmax → autoregressive feedback. Four heads, hidden dimension 64, FFN dimension 256, context length 32, vocabulary 512. |
| Unified accelerator | `unified_accelerator_top` | Dispatches to the five model tops through one host interface. |

The transformer blocks contain MHSA, attention, FFN, residual addition and normalization. Shared RTL and architecture headers are in `common/HDL/`. Shared Python memory loaders and inference helpers are in `common/Python/`.

Each workload folder contains Python inference sources, HDL memories, and separate `HDL/tb/demo/` and `HDL/tb/correctness/` top testbenches. Model implementations are reused by the LeNet parameter comparison and unified wrapper. Keep the complete directory structure together. The shell runner selects HDL sources directly; no compiler file-list files are needed.

## HDL and tools

All HDL is hand-written SystemVerilog, compiled in IEEE 1800-2012 mode. HLS was not used.

- HDL validation: Icarus Verilog/vvp 12.0 (stable), Bash 5.2.21 and GNU `timeout`.
- Python validation: Python 3.12.3, NumPy 2.4.6 and PyTorch 2.14.1+cpu. Only audio inference requires PyTorch.
- Earlier project synthesis: Vivado 2022.1. Package validation is behavioral simulation; it does not establish new FPGA area or timing results.

## Running

From the package root:

```bash
bash run_correctness.sh          # run the correctness testbenches
bash run_demo.sh                 # run the demo testbenches
PYTHON=python3 bash run_python.sh
```

Each workload folder also has its own `run_demo.sh` and `run_correctness.sh` for running that workload individually. The scripts locate the package root automatically.

HDL simulation uses only the bundled memories and needs no Python, training, downloads or checkpoints. Python inference loads the HDL memories and compares its results with the included golden tensors. The audio inference script also preprocesses the four supplied WAV clips. MLP/audio calibration constants are defined directly in their Python models and matching HDL settings.

Demo benches are self-checking and produce an FST waveform. Correctness benches suppress dumping; audio streaming and the LeNet parameter tests additionally exercise stalls and reset cancellation. The standalone GPT bench retains the existing Icarus workaround of reading DUT token storage hierarchically; the unified bench checks the propagated wrapper token outputs.

Generated files go under `results/`. `OUTPUT_DIR` changes that location; `SIM_TIMEOUT` sets the per-simulation timeout in seconds (default 1800). The runner fails on compilation/simulation errors, missing PASS banners, memory-loading warnings and timeouts. Generated waveforms, executables, logs and viewer presets are not included in this package.

## Memory configurations

| Design configuration | Parameters |
|---|---|
| MLP | P=16; M0=25711, S0=25, M1=24668, S1=24 |
| Trained LeNet | P=8; convolution K_PAR=5/8/3; three slots; Conv1/Conv2/Conv3/FC1 shifts=0/2/4/3 |
| LeNet parameter comparison | P=4/8/16 with K_PAR=8/8/8; P=8 with K_PAR=5/8/3 and 5/8/2; three slots; zero activation shifts |
| Audio | P=8; K_PAR=16; three slots; S0..S8=10,6,7,6,7,6,7,6,7 |
| BERT and GPT | P=16; complete fixed-point settings are in their HDL parameter headers |
| Unified | Host/MLP/CNN P=8; transformer P=16; audio K_PAR=16; LeNet K_PAR=5/5/5 with zero activation shifts |

Every P/K combination has matching ROMs and packed input/golden files. The LeNet comparison uses deterministic validation fixtures with seed 104729, separately from the trained MNIST model. The unified wrapper has separate P=8 MLP/CNN memories and reuses the P=16 transformer memories. Do not change P or K without repacking the corresponding files.

All packed words place lane 0 in the least significant bits. Weights and activations are signed INT8; biases and logits are signed INT32, represented in two's complement.

- **MLP:** weight order is output group, input term, lane. Bias order is group, lane. Its standalone input and expected activation/logit files contain scalar entries.
- **LeNet:** for C output channels, groups=ceil(C/P) and local lanes=ceil(C/groups). Convolution weights are ordered by output group, kernel row, K_PAR chunk, term, local lane. Bias and FC memories use the layer's local lane count. Padding is included where needed.
- **Audio:** weights and biases are scalar files. Inputs, feature maps, pooled values and expected logits are packed for P=8; each feature pixel starts its own channel group.
- **Transformers:** embeddings are ordered by token/position, column group, lane. Projection and FFN weights are ordered by layer/head slice, output group, input term, lane. LayerNorm parameters are scalar. BERT classifier weights are scalar and class-major; GPT LM weights use output group, hidden term, lane. Token IDs are scalar 16-bit values.

Exponential and reciprocal-square-root lookup tables are initialized inside the HDL for the selected parameters. Quantized parameters are included as required HDL memory files; separate trained checkpoint files and training code are omitted.

## Archive name

Select one representative and ZIP the package as `ProjectFiles_<FirstName>_<LastName>_<EntryNo>.zip`. Exclude any `results/` or `__pycache__/` directories created by local runs, and submit the report separately.
