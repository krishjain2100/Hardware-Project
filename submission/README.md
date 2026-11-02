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

- HDL GUI: AMD/Xilinx Vivado for project setup, behavioral simulation with XSim, and waveform viewing.
- Command-line HDL validation: Icarus Verilog/vvp 12.0 (stable), Bash 5.2.21 and GNU `timeout`.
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

### Preparing another input

`prepare_inputs.py` is included and works from this package alone. It uses the supplied weights, converts your input, and generates matching expected outputs in a new copy of the package. It does not train or generate new model weights. Python preparation needs NumPy, Pillow for images, and PyTorch for audio.

```bash
python3 prepare_inputs.py --model lenet --image /path/to/digit.png --output /tmp/lenet-test
bash /tmp/lenet-test/run_custom.sh
```

Use `--model mlp|lenet|audio|bert|gpt|sweep` and `--case 1`, `2`, or `3` for the supplied choices. For your own inputs, use `--image`, `--wav`, `--text-file`, or `--tokens-file` with the corresponding model. Add `--unified` to prepare one of the five models for the unified wrapper. LeNet places the selected image first and keeps the other three images fixed. The output directory must be new and outside the source package/repository.

For Vivado, use the prepared copy and set the testbench's memory paths to absolute paths accessible to Vivado. LeNet uses `ROM` for weights, `INPUT_FILE` for pixels, and `REFERENCE_DIR` for expected outputs; the other standalone benches use `INPUT_DIR` for inputs/reference files and their existing weight-path parameters. Relaunch after changing paths. `run_custom.sh demo` optionally generates a waveform through Icarus.

BERT's matching word vocabulary is included in `Miscellaneous/vocab.json` for text preparation. GPT accepts six decimal token IDs from its 512-token vocabulary; the matching GPT word vocabulary is not bundled. The optional historical BERT comparison is available only when the full repository is present; current-model input preparation needs only this package.

HDL simulation uses only the bundled memories and needs no Python, training, downloads or checkpoints. Python inference loads the HDL memories and compares its results with the included golden tensors. The audio inference script also preprocesses the four supplied WAV clips. MLP/audio calibration constants are defined directly in their Python models and matching HDL settings.

Demo benches are self-checking. The shell demo runners produce FST waveforms; Vivado provides its native Wave window for GUI simulation. Correctness benches suppress dumping; audio streaming and the LeNet parameter tests additionally exercise stalls and reset cancellation. The standalone GPT bench retains the existing Icarus workaround of reading DUT token storage hierarchically; the unified bench checks the propagated wrapper token outputs.

Generated files go under `results/`. `OUTPUT_DIR` changes that location; `SIM_TIMEOUT` sets the per-simulation timeout in seconds (default 1800). The runner fails on compilation/simulation errors, missing PASS banners, memory-loading warnings and timeouts. Generated waveforms, executables, logs and viewer presets are not included in this package.

## Archive name

Select one representative and ZIP the package as `ProjectFiles_<FirstName>_<LastName>_<EntryNo>.zip`. Exclude any `results/` or `__pycache__/` directories created by local runs, and submit the report separately.
