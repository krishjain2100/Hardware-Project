> **Audio model update:** The active audio network is the paper-defined DS-CNN-S. See [AUDIO_README.md](AUDIO_README.md). Older AudioCNN optimization/benchmark sections below describe the retired 40×100 model and are historical.

# SystemVerilog Deep Learning Accelerators

## Unified AI Inference Hardware Accelerator Wrapper (COL-8085)

See [`WRAPPER_README.md`](WRAPPER_README.md) for full architectural specifications, memory-mapped host I/O protocols, port definitions, and hardware cycle count benchmarks.

If full-design Vivado synthesis is too slow, follow [`SYNTHESIS_ESTIMATION.md`](SYNTHESIS_ESTIMATION.md) to synthesize smaller physical modules and extrapolate LUT, FF, BRAM, and DSP totals without double-counting folded transformer layers.

The synthesizable top-level wrapper [`rtl/unified_accelerator_top.sv`](rtl/unified_accelerator_top.sv) integrates all **5 course workloads** into a single master SoC accelerator:
1. **FashionMNIST 3-Layer MLP** (`model_sel = 3'b000`)
2. **Image Dataset LeNet-5 CNN** (`model_sel = 3'b001`)
3. **Audio DS-CNN-S keyword spotter** (`model_sel = 3'b010`)
4. **SST-2 Sentiment BERT Transformer** (`model_sel = 3'b011`)
5. **TinyStories GPT Autoregressive Decoder** (`model_sel = 3'b100`)

### Quickstart Simulation:
```sh
# Run any single model:
./run_unified_accelerator.sh mlp
./run_unified_accelerator.sh lenet
./run_unified_accelerator.sh audio
./run_unified_accelerator.sh bert
./run_unified_accelerator.sh gpt

# Check ordered multi-sample streams through the public wrapper CNN ports:
./run_unified_cnn_stream.sh

# Or run complete regression across all 5 models sequentially:
./run_unified_accelerator.sh all
```

---

## INT8 TinyStories GPT Autoregressive Decoder (with KV-Cache)

See [`GPT_README.md`](GPT_README.md) for full architectural specifications, causal attention mathematics, hardware KV-Cache microarchitecture, cycle benchmarks, and bit-exact PyTorch verification.

`rtl/gpt_decoder_top.sv` implements an end-to-end INT8 GPT Autoregressive Decoder:

```text
Prompt Token IDs -> embedding_layer (single_token_en / full seq) -> LayerNorm -> X RAM
 -> transformer_block, CAUSAL=1 (Layer 0, layer-folded + KV-cache append) -> X RAM
 -> transformer_block, CAUSAL=1 (Layer 1, layer-folded + KV-cache append)
 -> lm_head (1x64 . 64x512 projection + streaming argmax) -> next_token_id
 -> append to token_id_mem[cur_pos + 1], loop until MAX_GEN_LEN or EOS
```

Run hardware inference & bit-exact verification on any prompt (~4s):

```sh
# Generate 5 next tokens (fluent English: "a little girl named lily")
./verify_tinystories.sh "once upon a time there was" 5
```

## INT8 BERT Transformer Encoder (SST-2 Sentiment Classification)

See [`BERT_README.md`](BERT_README.md) for full architectural specifications, mathematical formulations, `[CLS]` last-layer optimization benchmarks, and RTL datapath details.

`rtl/bert_encoder_top.sv` implements an end-to-end INT8 BERT Transformer classifier:

```text
32 Token IDs -> embedding_layer (Token+Pos ROM) -> LayerNorm -> X RAM
 -> transformer_block, CAUSAL=0 (Layer 0, full 32 tokens) -> X RAM
 -> transformer_block, CAUSAL=0 (Layer 1, [CLS] row 0 optimization: 88.8% cycle reduction) -> cls_vec
 -> classifier_head (dual INT32 dot products) -> {logit_neg, logit_pos, prediction}
```

Run the end-to-end simulation with:

```sh
sh system_verilog/run_bert_top.sh
```

## Audio DS-CNN-S keyword spotter

See [`AUDIO_README.md`](AUDIO_README.md) for the dataset, preprocessing,
masking, generated-memory and Python-versus-RTL validation details.

`rtl/audioCNN.sv` implements DS-CNN-S: 49×10 MFCC input, an initial 64-channel convolution, four depthwise separable blocks, global average pooling, and 12 Speech Commands logits. The top owns the layer ROMs and clip schedule; reusable rectangular, depthwise, and pointwise term modules prepare inputs for the three compute engines. Each engine reuses LeNet's `mac_tree_array` per output lane, sharing its MACs across its layers. The engines overlap different clips through bounded, reusable feature-map slots. Batch normalization is folded into exported INT8 weights. The default wrapper command packs the trained DS-CNN-S checkpoint; `AUDIO_SYNTHETIC=1` selects synthetic verification weights explicitly.

At the wrapper's 64-bit `P=8` input width, the default audio configuration is `K_PAR=16` with three clip slots. A trained four-clip Icarus sweep measured 18,159 cycles between completed clips, versus 46,311 for K=4. These are functional simulation cycle counts; two bounded P=8 Vivado runs produced no FPGA timing or utilization report. See [AUDIO_README.md](AUDIO_README.md#throughput-configuration) for the controlled comparison and synthesis status.

```sh
bash system_verilog/run_audio_cnn.sh --synthetic
python3 system_verilog/preProcess/fetch_speech_commands.py
bash system_verilog/run_train_audio_weights.sh
bash system_verilog/run_audio_cnn.sh path/to/sample.wav
bash system_verilog/run_audio_throughput_sweep.sh  # trained four-clip comparison
```

## Current repository state

The optimization ideas and their origins are collected in [ideas.md](../ideas.md).
The current checkout supports per-layer `K_PAR`. LeNet and AudioCNN use dense
convolution scheduling; their experimental bitmap-based zero skipping was removed.
The `C2_GROUP_PAR` and `FF_ACTIVATION_RAM` experiments recorded in
[the historical benchmark](LENET_BENCHMARK.md) are not exposed by this
checkout's LeNet RTL, so those reports must not be treated as measurements
of the current source. AudioCNN ports the available counter, line-buffer,
reduction, fused-pool, lane-sizing, and layer-overlap techniques.

The complete `rtl/lenet.sv` path is connected and its ten final logits are
validated against `python/weight_gen/gen_lenet_golden.py`.

### LeNet waveform demo

Run `(cd system_verilog && PYTHON=../.venv/bin/python sh demo/run_demo.sh lenet_pipeline)`
and open `demo/waves/lenet_pipeline_p8.fst` with
`demo/gtkw/lenet_pipeline.gtkw`. The [waveform signal guide](demo/WAVEFORM_DEMO.md#lenet-waveform-signal-guide)
defines the current testbench probes, including `allocated`, `c2_waiting`,
`c2_working`, `p1_committed`, `c2_read_issue`, `c2_mac_issue`, `result_id`,
`logits_valid`, and the ten signed RTL logits. The [result preset](demo/gtkw/lenet_result.gtkw)
shows FC2's two five-class writes and the final prediction. Python reference
logits are checked by the testbench but are not displayed as waveform signals.

Working components:

- `convLayer.sv`: parameterized convolution with internal weight/bias ROMs.
- `mlp_core.sv`: reusable single fully-connected layer.
- `post_proc.sv`: aligned int32 result, scaling, rounding and int8 saturation.
- `packedRelu.sv`: combinational `P`-lane signed ReLU.
- `pool_stream.sv`: streaming 2x2 max-pool controller used by LeNet.
- Maximum-sized ping/pong activation RAMs shared by convolution and pooling.
- Grouped final-logit storage, including configurations where `P < 10`.
- Deterministic weight generation and Python end-to-end validation.
- Optional MNIST input loading, quantization and Python-side 28x28 to 32x32
  padding.

Current limitations:

- `run_cnn.sh` uses deterministic validation weights; its logits verify RTL/Python
  equivalence, not MNIST accuracy. The separate trained demo uses MNIST weights.
- `pred_group_addr` and `pred_group_lane` encode the class with the largest
  final logit; the ten logits are also available through grouped reads.
- The deterministic `run_cnn.sh` fixture uses identity requantization;
  the trained demo passes its layer-specific shifts.
- Audio reduction is parameterized; the selected wrapper setting is `K_PAR=16` at `P=8`. Older LeNet-specific results below should be read with their recorded parameters.
- `run_cnn.sh [P]` regenerates the LeNet golden vectors for `P` (default 16)
  and runs `tb_lenet`. `tb_cnn.sv` and `make_cnn_mem.py` belong to the removed
  `cnn.sv` flow and no longer build.

## File-by-file reference

The files below are the active LeNet path. Unless noted otherwise, interfaces
use a synchronous `clk`/`reset` and a `start`/`busy`/`done` transaction.

### Parameters and memories

| File | Inputs | Outputs / function |
|---|---|---|
| `include/lenet_params.svh` | None | Compile-time dimensions, channel counts, kernel sizes, strides and quantization constants for LeNet. |
| `rtl/packed_row_ram.sv` | Clock, write enable, row address and one `P`-lane row | Synchronous read/write activation RAM row. |
| `rtl/packed_row_rom.sv` | Clock and row address | Synchronous read-only `P`-lane weight ROM; contents are loaded from a hex file. |
| `rtl/bram.sv` | Clock, address, write controls and data | Generic synchronous block-RAM-style primitive used by older examples; it is not required by the current top-level path. |

### Active layer datapath

| File | Inputs | Outputs / function |
|---|---|---|
| `rtl/convLayer.sv` | `start`, packed input-row data/address, dimensions and weight/bias file parameters | Produces one `P`-lane group of convolution accumulations per output address, with write-enable, address, lane mask, `busy` and `done`. It owns convolution weight/bias ROM access. |
| `rtl/addBias.sv` | Convolution results and bias values | Adds the per-output-channel bias; reusable bias stage for convolution datapaths. |
| `rtl/post_proc.sv` | Signed int32 lane results, valid and scaling parameters | Applies multiplier/shift/rounding and saturates each lane to the activation width. It does not perform ReLU. |
| `rtl/packedRelu.sv` | One packed signed activation row and lane mask | Combinational elementwise ReLU across `P` lanes, preserving the mask. |
| `rtl/pool_stream.sv` | Convolution output groups and valid strobe | Streams 2x2 max-pool results into the next layer's buffer. |
| `rtl/lenet.sv` | Blocked input writes, `start`, grouped output read address | Complete FSM: input RAM, Conv1/Pool1, Conv2/Pool2, Conv3, FC1 and FC2, with ping/pong activation buffers. Returns grouped ten-logit output and `done`. |
| `rtl/mlp_core.sv` | `P`-lane grouped input, `start`, weight/bias ROM files | One reusable fully-connected layer; emits grouped output rows with `busy`/`done`. |

### Datapath building blocks and compatibility modules

| File | Role |
|---|---|
| `rtl/matmul_v2.sv` | Matrix-multiply engine: the packed/batched dense implementation. |
| `rtl/mac_array.sv` | Multiply-accumulate array building block. |
| `rtl/reluElement.sv` | Scalar ReLU helper; the active LeNet path uses `packedRelu.sv`. |
| `rtl/addBias.sv` | Bias-only helper kept separate so post-processing remains conversion/scaling only. |

### Python, scripts and verification

Weight and golden-vector generators live in `python/weight_gen/`; input
preparation and validation scripts stay in `python/`. Generated ROMs go to one
folder per model under `mem/` (ignored by Git): `mem/mlp/`, `mem/lenet/`
(trained ROMs in `mem/lenet/trained/`), `mem/audio/`, `mem/bert/`, `mem/gpt/`,
`mem/blocks/<block>/` for the transformer unit tests, and `mem/demo/` for the
demo testbenches.

| File | Purpose |
|---|---|
| `python/weight_gen/gen_lenet_golden.py` | Generates deterministic layer weights, packed ROM hex files, a prepared input image and golden final logits; supports `--p` and optional MNIST loading. |
| `python/weight_gen/gen_conv1_golden.py` | Generates the standalone Conv1 reference vectors. |
| `python/weight_gen/make_cnn_mem.py` | Legacy CNN memory-file generator. |
| `tb/tb_lenet.sv` | Authoritative end-to-end testbench; loads generated files and compares every final logit. |
| `tb/tb_lenet_stages.sv` | Stage-level LeNet/ping-pong diagnostic testbench. |
| `tb/tb_lenet_conv1.sv` | Conv1-only integration testbench. |
| `tb/tb_conv_layer.sv`, `tb/tb_mlp.sv`, `tb/tb_matmul.sv`, `tb/tb_packed_activations.sv` | Unit tests for individual layers and datapath helpers. |
| `run_*.sh` | Convenience compile/run scripts for the corresponding legacy or unit test. |

## Data layout and memories

Activations use HWC order with channels grouped into `P` lanes:

```text
groups  = ceil(channels / P)
address = ((y * width + x) * groups) + channel_group
```

Unused lanes in a final partial group are disabled by its mask. RAM and ROM
reads are synchronous with one clock of latency.

Weights are ordinary tensors conceptually. The Python converter creates wide
hardware ROM rows containing `P` adjacent output-channel weights:

```text
normal weights/checkpoint -> Python converter -> generated packed .hex ROMs
```

Packing is an internal memory implementation detail; users should not manually
pack model weights.

## Ping-pong ownership

| Stage | Reads from | Writes to |
|---|---|---|
| Conv1 | input RAM | ping |
| Pool1 | ping | pong |
| Conv2 | pong | ping |
| Pool2 | ping | pong |
| Conv3 | pong | FC1 input RAM |
| FC1 | FC1 input RAM | FC2 input RAM |
| FC2 | FC2 input RAM | logit output groups |

## End-to-end test commands

### Conv1/Conv2 streaming overlap regression

```bash
bash system_verilog/run_lenet_pipeline.sh 8 5
bash system_verilog/run_lenet_pipeline.sh 8 5 5 8 5
bash system_verilog/run_lenet_pipeline.sh 8 8 8 8 8
```

This generates two different image fixtures with one set of weights, puts both
images in the pipeline, checks both pooled maps and logits in RTL, checks the
transcript with Python, and prints first-image latency and A→B completion
spacing. Run from the repository root. The strategy and buffer-bank schedule
are documented in [the pipeline benchmark](LENET_BENCHMARK.md#pipeline-overlap-conv1-and-conv2).
Arguments 3–5 select the Conv1/Conv2/Conv3 reduction factors separately.
For the continuous image queue, packed activation memories, sustained-stream
regression, and current synthesis comparisons, see
[README_LENET_STREAMING.md](README_LENET_STREAMING.md). The trained custom
image runner below still uses the 5/5/5 ROM layout; this sweep uses separate
random-weight Python goldens for each reduction layout.

### Trained MNIST weights and a custom image

`python/weight_gen/train_weights.py` trains the RTL's 6→16→120→84→10 LeNet shape on MNIST,
uses integer rounding and activation shifts in its forward pass, exports the
packed INT8/INT32 ROM files, and prints per-layer weight zero fractions. It
requires PyTorch and NumPy; the image demo also requires Pillow. From the
repository root:

```bash
bash system_verilog/run_train_weights.sh --download --epochs 6 --train-limit 15000
bash system_verilog/run_lenet_image.sh path/to/your-digit.png
bash system_verilog/run_lenet_image.sh path/to/digit-A.png path/to/digit-B.png
```

The training run in this workspace used 15,000 MNIST training images and all
10,000 test images. Its quantized PyTorch forward reached **9,371/10,000 =
93.71%** test accuracy. The demo runs the exported ROMs in Icarus and prints
all ten RTL logits and the predicted digit, after checking them against an
independent integer Python model. The demo uses the active Python when it has
Pillow and NumPy, otherwise it tries `/usr/bin/python3`. A saved checkpoint and `metrics.json` are in
`system_verilog/mem/lenet/trained/p8_k5/` (ignored by Git, regenerated by the
command above). The sample image at `system_verilog/data/mnist/sample0.png`
predicted digit 7 with 10,322 RTL cycles; its RTL and quantized PyTorch logits
matched exactly.

With two paths, the script loads image B while A is running, checks both sets
of logits, and reports first-image latency, A→B completion spacing, and total
cycles from A's start until B's result. The first two MNIST test images
(`sample0.png`, `sample1.png`, labels 7 and 2) both predicted correctly:
10,322 cycles to A's result, 16,433 cycles to B's result, and 6,111 cycles
between results at `P=8, K_PAR=5`. Running two images serially through the
current one-image pipeline would take 20,644 compute cycles; the older
pre-pipeline design would take 26,132. These serial numbers omit input loading,
whereas the 16,433-cycle observed interval includes loading B while A runs.
Those cycle counts describe the historical two-image controller. The current
runner accepts any positive number of image paths and recycles two image slots
using input-ready and output-ready handshakes. The new controller adds one cycle
to these first-image/steady-interval counts at 5/5/5. For three or more images,
the Python checker reports minimum, mean, and maximum completion spacing.
`IMAGE_SLOTS` can increase residency in RTL; the number of input paths need not
match the number of physical slots. `LENET_ROM_DIR` optionally selects another
directory of compatible P=8, K_PAR=5 ROMs with the same activation shifts.

The trained model uses post-processing shifts C1=0, C2=2, C3=4, FC1=3. They
are explicit `lenet` parameters; the existing synthetic-vector regressions
still use shift 0. The exported weights are 49.3%, 52.2%, 52.4%, 51.9%, and
51.4% zero across C1, C2, C3, FC1, and FC2 after INT8 rounding. On the full
MNIST test set, the corresponding post-activation zero fractions are 63.6%,
23.1%, 44.2%, and 47.1% through FC1. These make a useful measured baseline
for a sparse experiment. LeNet and AudioCNN currently use dense convolution
scheduling. `matmul_v2` is dense only; its compressed-list zero-skip mode was
removed.

Run these commands from the repository root. Always use the same `P` for the
Python generator and testbench compilation.

### `P=16`

```bash
python3 system_verilog/python/weight_gen/gen_lenet_golden.py --p 16

iverilog -g2012 -s tb_lenet -Ptb_lenet.P=16 \
  -I system_verilog/include \
  -o /tmp/tb_lenet_p16.vvp \
  system_verilog/tb/tb_lenet.sv \
  system_verilog/rtl/*.sv

vvp /tmp/tb_lenet_p16.vvp
```

Expected:

```text
PASS LeNet final logits (40876 cycles)
```

### `P=1`

```bash
python3 system_verilog/python/weight_gen/gen_lenet_golden.py --p 1

iverilog -g2012 -s tb_lenet -Ptb_lenet.P=1 \
  -I system_verilog/include \
  -o /tmp/tb_lenet_p1.vvp \
  system_verilog/tb/tb_lenet.sv \
  system_verilog/rtl/*.sv

vvp /tmp/tb_lenet_p1.vvp
```

`P=1` requires far more cycles and much longer Icarus wall-clock time. The
testbench prints FSM transitions so it does not look stalled. `-s tb_lenet` is
important; otherwise unrelated testbench modules can become additional tops.

### MNIST input

Padding and quantization are performed in Python. The RTL receives an already
prepared 32x32 signed-int8 tensor.

```bash
python3 system_verilog/python/weight_gen/gen_lenet_golden.py \
  --p 16 --mnist-root ./data --index 0 --download
```

This requires `torchvision`. Omit `--download` if MNIST already exists, then
compile and run using the matching `P` command above.

## Other tests

The **systolic Conv2 experiment was rejected and its code reverted** because it
lowered projected whole-chip LeNet throughput. Fresh matched full-top Vivado
synthesis and 12-image RTL simulation gave:

| Metric | Original vector Conv2 | Rejected 4×16 systolic Conv2 |
|---|---:|---:|
| First-image cycles | 9,148 | 12,238 |
| Sustained cycles/image | 4,176 | 4,655 |
| Post-synthesis estimated Fmax | 168.55 MHz | 168.55 MHz |
| Resource-feasible chip copies | 98 | 99 |
| Projected whole-chip images/s at estimated Fmax | 3,955,408 | 3,584,604 |

The extra copy did not offset the slower interval: **chip throughput fell 9.37%**.
These are resource-based projections using single-copy synthesis timing, not routed
multicopy measurements. The original vector implementation is restored. Measurements,
resource reports, research readings and archived experimental source are retained in
[SYSTOLIC_RESEARCH.md](SYSTOLIC_RESEARCH.md) and
[SYSTOLIC_RESULTS.json](SYSTOLIC_RESULTS.json).

```bash
cd system_verilog
./run_matmul.sh 16
./run_mlp.sh 16
./run_conv_layer.sh
./run_packed_activations.sh
```

Other testbenches are under `tb/`. Some older layer tests predate the current
self-contained weight-ROM interfaces; `tb_lenet.sv` is the authoritative
integration test.

## Current performance

Behavioral `P=16` cycle counts:

| Stage | Approximate cycles |
|---|---:|
| Conv1 | 20,392 |
| Pool1 | 1,177 |
| Conv2 | 15,108 |
| Pool2 | 151 |
| Conv3 | 3,209 |
| FC1 | 732 |
| FC2 | 96 |
| Total | 40,876 |

These are RTL cycles, not synthesis results. At an assumed 100 MHz, 40,876
cycles are approximately 0.409 ms. Icarus wall-clock runtime is much longer
and is not representative of hardware execution.

`P=16` evaluates up to 16 output channels together, but consumes only one
kernel/reduction value per cycle. Conv1 therefore needs roughly
`28*28*25 = 19,600` accumulation cycles plus control and pipeline overhead.

## Removal of the minimum-`P` matmul stall

An older `matmul_v2` scheduler forced every output-column group to remain in
the `ISSUE` state for at least `P` cycles. Its effective group latency was:

```text
old cycles per output group = max(reduction length K, parallelism P)
```

This was incorrect for the current output-stationary MAC array. `P` is the
number of output columns accumulated in parallel; it is not the number of
reduction values that must be issued. Every lane receives the same activation
and one different weight each issue cycle, so a group is complete immediately
after its `K` reduction elements have passed through the pipeline.

The old final-element control was equivalent to:

```systemverilog
if (is_last && grp_cyc < P - 1)
    grp_cyc <= grp_cyc + 1; // issue no MAC work
else
    issue_reduction_element();
```

`grp_cyc` did not select a column, weight, activation or accumulator. During
these extra cycles `s0_v` remained low, so the MAC array was disabled and no
useful calculation occurred. The fix removed `grp_cyc` and its stall branch.
The `ISSUE` state now emits one valid reduction element every cycle and moves
to the next output group or row as soon as `is_last` is reached:

```text
new cycles per output group = reduction length K
```

The existing `s0 -> s1 -> s2` valid/last pipeline still drains completed work.
Removing the scheduler stall does not remove any required pipeline latency:
the old group's accumulated result is captured before the first element of the
next group overwrites the output-stationary accumulators.

The issue was visible in AudioCNN Conv1 (`38x98` output positions, `K=3x3x1=9`,
eight output channels):

| Configuration | Conv1 groups per position | Conv1 run cycles before | Conv1 run cycles after |
|---|---:|---:|---:|
| `P=8` | 1 | 37,248 | 37,248 |
| `P=16` | 1 | 63,316 | 37,248 |

With `P=16`, the old scheduler inserted `16-9=7` empty cycles at every one of
the `38*98=3,724` positions: exactly `7*3,724=26,068` wasted cycles. After the
fix, AudioCNN `P=16` total latency decreased from 143,714 to 117,646 cycles.
The `matmul_v2` unit test and bit-exact AudioCNN Python/RTL regressions pass for
both `P=8` and `P=16`.

## Future optimizations

### Reduction parallelism (`K_PAR`)

Add a separate reduction-parallelism parameter:

```systemverilog
parameter int P     = 16; // output-channel parallelism
parameter int K_PAR = 5;  // kernel/reduction parallelism
```

The approximate multiplier count becomes `P*K_PAR`. For Conv1, `K_PAR=5`
could reduce 25 reduction cycles per output position to 5. This requires
`K_PAR` activation values and packed weight rows each cycle, so weight memories
must be widened or banked.

### Line buffers and sliding-window caching

```text
activation RAM -> line buffers -> sliding KxK window -> K_PAR MAC inputs
```

Adjacent 5x5 windows share 20 of their 25 pixels. Line buffers and window
registers can reuse those values, reduce RAM traffic and supply multiple
reduction values per cycle. Runtime division/modulo address decoding should
also be replaced with nested spatial, kernel and channel counters.

Suggested implementation order:

1. Add `K_PAR` to the MAC/matmul datapath.
2. Bank or widen weight ROMs for `K_PAR` reads per cycle.
3. Add line buffers and a sliding-window generator to `convLayer`.
4. Select `P` and `K_PAR` per layer using DSP, BRAM and timing results.

### Streaming buffers and pipeline overlap

Replace full-layer ping/pong memory transfers with streaming or tiled buffers:

```text
producer -> line/tile buffer -> consumer
```

This allows a layer to begin consuming a tile while the preceding layer is
still producing the next tile, reducing storage traffic and idle bubbles.
Double-buffered tiles can preserve safe producer/consumer ownership while
supporting back-pressure between layers.

Pipeline the MAC, accumulation, post-processing and ReLU stages so that a new
window or output group is accepted every cycle after pipeline fill. The FSM
must then track pipeline latency and drain cycles explicitly, and buffer
capacity must cover the in-flight rows. Streaming buffers and arithmetic
pipelining should be evaluated together with `P` and `K_PAR` because they
trade BRAM/DSP usage, routing, latency and clock frequency.

###
see if we can just discard garbage values due to large P values then and there only
like dont carry them to buffer and thus no need of the masking and all

also wud have better packing the next time a layer uses it -- like it wont use those garbage values again
