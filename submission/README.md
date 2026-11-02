# COL-8085 inference accelerator

This package contains the HDL, Python model definitions and inference code, memory initialization files, top-level testbenches, and ready-made input HEX files. Original project files were copied, not moved. The report is submitted separately.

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

Each workload folder contains Python inference sources, HDL memories, and separate `HDL/tb/demo/` and `HDL/tb/correctness/` top testbenches. Model implementations are reused by the LeNet parameter comparison and unified wrapper. Keep the complete directory structure together. Add the HDL sources directly to Vivado; no compiler file-list files are needed.

## HDL and tools

All HDL is hand-written SystemVerilog, compiled in IEEE 1800-2012 mode. HLS was not used.

- HDL GUI: AMD/Xilinx Vivado for project setup, behavioral simulation with XSim, and waveform viewing.
- Command-line HDL validation: Icarus Verilog/vvp 12.0 (stable), Bash 5.2.21 and GNU `timeout`.
- Python validation: Python 3.12.3, NumPy 2.4.6 and PyTorch 2.14.1+cpu. Only audio inference requires PyTorch.
- Earlier project synthesis: Vivado 2022.1. Package validation is behavioral simulation; it does not establish new FPGA area or timing results.

## Running in Vivado GUI

Add `common/HDL/rtl/*.sv` and the workload `HDL/rtl/*.sv` files as design sources, including the individual model tops when simulating the unified accelerator. Add `common/HDL/include` to the Verilog include search path. Add one top-level testbench from `HDL/tb/demo/` or `HDL/tb/correctness/` as a simulation source and select it as the simulation top.

At the top of the testbench, set `ROOT` to the absolute package location. Comment out the default `INPUT_FILE` line and uncomment one supplied input choice; leave exactly one ROOT and one INPUT_FILE declaration active. Keep `REFERENCE_ROOT=""` for the normal workflow. Weight paths follow ROOT automatically. Select Run Behavioral Simulation, then Run All. Relaunch after editing parameters.

Ready-made input HEX files are under `inputs/`. Source images, WAV clips and text/token prompts remain under `Miscellaneous/` for reference. Model weights remain in `HDL/mem/`. No Python, image conversion, downloads, shell runner or Tcl script is required on the Vivado machine.

LeNet's choices select the first digit and keep the next three digits fixed. The unified bench's five commented paths select the corresponding engine automatically; its default empty INPUT_FILE runs the original five inputs. The sweep's choices select inputs packed for P; choose its weight directory and P/K parameters together.

## Comparing with Python locally

Saved expected outputs are not included. Run the corresponding `Python/inference.py --case 1`, `2` or `3` on a local machine with Python and NumPy; audio also requires PyTorch. It computes logits/token IDs from the supplied input memories and model weights. Compare every printed output with the corresponding HDL run. With no case argument, it uses the original input.

Unified inference accepts `--model mlp|lenet|audio|bert|gpt --case 1`. The sweep accepts `--config` for the selected P/K combination. BERT's matching vocabulary is retained in Miscellaneous; GPT uses token-ID prompts because its matching word vocabulary is not bundled.

Demo benches print inference results and expose focused waveforms. Correctness benches retain runtime checks, including streaming stalls/reset where implemented. Without external references, completion is reported as HDL_OUTPUT_READY, not a claim of agreement with Python. Optional automatic numerical checking is enabled by setting REFERENCE_ROOT to a separately generated reference package for the same input and configuration. Such reference outputs are kept outside this submission.

The full repository's `testing/README.md` documents the exact paths and local comparison commands. `testing/prepare_inputs.py` can prepare new inputs locally, and `testing/scripts/` contains optional local shell runners; these are outside the submission. Keep generated Vivado projects, logs, waveforms and Python caches outside the submitted package. Vivado's Wave window has its own signal selection; add only the presentation signals you want.

## Archive name

Select one representative and ZIP the package as `ProjectFiles_<FirstName>_<LastName>_<EntryNo>.zip`. Exclude any `results/` or `__pycache__/` directories created by local runs, and submit the report separately.
