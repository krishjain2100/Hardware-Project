# Packed SystemVerilog CNN/MLP Datapath

This directory is the SystemVerilog version of the two MLP/matmul approaches in the
repository. The design uses one common matmul port contract, so changing the implementation
does not require rewiring the MLP.

## Directory layout

```text
system_verilog/
├── include/mlp_params.svh   Network dimensions and quantization constants
├── rtl/
│   ├── bram.sv              One-cycle-latency block RAM model
│   ├── packed_row_rom.sv    Wide ROM row exposed as an element array
│   ├── mac_array.sv         Reusable parallel multiply-accumulate lanes
│   ├── convBias.sv          P-lane int32 bias addition
│   ├── post_proc.sv         P-lane requantization and saturation
│   ├── matmul_v1.sv         Scalar/reference matmul architecture
│   ├── matmul_v2.sv         P-lane vector matmul architecture
│   ├── matmul.sv            Compile-time matmul selector
│   ├── mlp_core.sv          Reusable single fully-connected layer
│   ├── mlp_v1.sv            Compatibility wrapper for mlp_core
│   └── mlp_v2.sv            Preferred wrapper for mlp_core
├── tb/
│   ├── tb_matmul.sv         Self-checking test for either matmul
│   └── tb_mlp.sv            End-to-end test for any MLP/matmul pairing
├── run_matmul.sh
└── run_mlp.sh
```

The trained weights and golden vectors are not duplicated. The simulations read the canonical
files from `../MLP/mem/`.

## LeNet CNN

`rtl/cnn.sv` implements a basic quantized LeNet-5 for 28x28 grayscale inputs:

```text
28x28x1 -> Conv5x5(6) -> ReLU -> MaxPool2x2
         -> Conv5x5(16) -> ReLU -> MaxPool2x2
         -> FC(120) -> ReLU -> FC(84) -> ReLU -> FC(10)
```

The convolution controller creates an `im2col` matrix and sends it through the same selectable
`matmul` module used by the MLP. All learned layers share one multiplier engine and one packed
weight ROM. The included weights are deterministic demonstration parameters, not trained
parameters; replace the generated values when a trained checkpoint is available.

Run the smoke test (the optional argument is the number of MAC lanes):

```sh
./run_cnn.sh 4
```

This regenerates `mem/cnn_weights_p4.hex` and `mem/cnn_bias.hex` with
`python/make_cnn_mem.py`, compiles the RTL, loads a test image, and checks that inference
completes with a valid class. Inputs are signed int8. Intermediate layers use ReLU and a fixed
Q8 right shift; final `out_data` values are signed int32 logits.

### CNN activation storage, ReLU, and max-pooling

The arithmetic stages are deliberately separate. `convLayer` performs the convolution and
always passes each packed accumulator group through `convBias`; its output remains signed int32.
`post_proc` is an optional conversion layer that applies fixed-point multiplication, rounding,
right shifting, and signed int8 saturation. It does not add bias or apply ReLU. `packedRelu` is
instantiated explicitly wherever the network topology requires an activation:

```text
matmul/conv -> convBias -> optional post_proc -> optional packedRelu -> optional pool
```

The CNN datapath processes `P` signed activation elements in parallel. `reluElement.sv`
implements the combinational signed operation `max(0, x)`. `packedRelu.sv` generates `P`
independent element-level ReLUs, so one packed activation word is transformed at once. ReLU has
no clock or internal state; valid timing, addresses, and writes are controlled by the surrounding
CNN controller.

`packed_row_ram.sv` is the writable activation-memory counterpart of `packed_row_rom.sv`. Each
address stores one `P * ELEMENT_WIDTH`-bit word and exposes it as `P` signed elements. Reads have
one clock of latency, and a write updates all `P` lanes on one rising edge. It uses the existing
single-port `bram`, so one instance cannot read one address and write a different address in the
same cycle. CNN layers can use two instances as ping-pong buffers: read the current layer from one
RAM, write results to the other, then exchange their logical roles for the next layer.

The feature-map layout used by pooling is HWC with channels packed per pixel. A pixel with fewer
than `P` channels leaves the remaining lanes unused; a pixel with more than `P` channels uses
multiple channel-group words. The packed address is:

```text
channel_groups = ceil(C / P)
address = ((y * width + x) * channel_groups) + channel_group
```

`maxPoolElement.sv` finds the signed maximum of one 2x2 window for one channel.
`packedMaxPool.sv` instantiates `P` copies, so it pools all channels in a packed group together:

```text
inRow00 = channels at (2y,   2x)
inRow01 = channels at (2y,   2x+1)
inRow10 = channels at (2y+1, 2x)
inRow11 = channels at (2y+1, 2x+1)
outRow  = one pooled output pixel, with P channel results
```

With the current single-port source RAM, the controller obtains these four packed pixels over
four read cycles, stores them in registers, and then writes the combinational packed-pool result
to the destination activation RAM.

### Possible optimizations

#### Max-pooling

The initial max-pool implementation is the simple baseline: for each 2x2 output window, the
controller reads four packed HWC pixels over four cycles and `packedMaxPool` computes all `P`
channel maxima in parallel. Keep this version working and measured before applying the following
optimizations:

- [ ] Evaluate a true dual-port activation RAM so two packed source pixels can be read per cycle.
  Check the target FPGA's supported BRAM modes and read/write collision behavior; a simple
  dual-port RAM may permit only one read and one write rather than two reads.
- [ ] Add streaming 2x2 max-pooling after convolution, quantization, and ReLU. Use a one-row line
  buffer plus left-pixel registers, emit a pooled value when both `x` and `y` are odd, and write
  only the smaller pooled feature map to activation RAM.
- [ ] Ensure convolution emits packed channel groups in raster pixel order before enabling the
  streaming pool path.
- [ ] Compare cycles, BRAM use, LUT/FF use, and achievable clock frequency against the four-read
  baseline before choosing the final design.

#### Convolution input reuse and spatial parallelism

The current convolution engine presents each sliding window as a logical im2col row and rereads
the window pixels while reducing across its kernel elements. Adjacent windows overlap heavily:
for a 5x5 kernel, horizontally adjacent windows share 20 of their 25 pixels. Conv1 therefore
issues `28 * 28 * 25 = 19,600` activation reads even though its input image contains only
`32 * 32 = 1,024` pixels.

- [ ] Investigate a streaming line-buffer window generator. Retain the latest five image rows
  for a 5x5 convolution, shift the existing window left when moving to the next output pixel,
  and fetch only the new rightmost column. This can reduce external input-memory traffic toward
  one read per input pixel and produce windows continuously.
- [ ] Keep the distinction between bandwidth and compute optimization clear: line buffering
  reuses pixels and reduces RAM traffic, but every required multiply still has to be performed.
- [ ] Evaluate spatial parallelism by computing multiple neighbouring output pixels at once.
  Combining four spatial lanes with the existing 16 output-channel lanes would provide up to
  `4 * 16 = 64` MACs per cycle, at the cost of more DSPs, window-routing logic, registers, and
  potentially a lower maximum clock frequency.
- [ ] Compare the current one-pixel engine, a line-buffered engine, and a spatially parallel
  engine using cycles, BRAM traffic, DSP/LUT/FF use, routing, and post-place-and-route frequency.

## The two matmul approaches

Both modules implement `C = A × B` with signed int8 inputs and signed int32 outputs. They have
the same ports and consume the same packed weight layout.

### `matmul_v1`: scalar/reference

`matmul_v1` computes one output column at a time with one accumulator. It is intentionally
simple: fetch an activation, fetch its weight, multiply, and accumulate until the dot product
is complete. It is useful as a readable baseline and uses less arithmetic hardware, but takes
more cycles.

### `matmul_v2`: vector/parallel

`matmul_v2` computes `P` output columns together. One activation is broadcast to `P` MAC lanes,
and a packed weight word supplies one weight per lane. Finished accumulators are copied into a
shift register and streamed out while the following group starts. It is faster at the cost of
`P` multipliers and accumulators.

### Dense and zero-skip modes

`ZERO_SKIP=0` stores A densely. `ZERO_SKIP=1` stores each row as `(index, value)` entries and
does not issue multiplications for zero activations. Empty rows are handled explicitly. Both
matmul versions support both layouts.

The packed B address is:

```text
b_base + column_group * K + k
```

Each word contains `P` signed bytes. Byte lane 0 is the lowest byte and corresponds to the first
column in the group.

### BRAM bandwidth and array partitioning

A normal FPGA block RAM usually supplies at most two reads per cycle. If an HLS tool unrolls an
8-element dot product, that dot product asks for eight A values and eight B values together. A
single dual-port RAM therefore imposes a lower bound of four cycles even when enough multipliers
exist.

The vector RTL avoids that bottleneck with a packed, banked weight layout:

```text
one A read ────────────────> broadcast to P multipliers
one P-byte weight-ROM read -> P independent weight lanes
```

The `packed_row_rom` in `mlp_core.sv` stores `P` 8-bit weights at every address. Internally it
instantiates `bram` with width `P*8`, then exposes the selected word as the readable array
`row_data[0:P-1]`. FPGA synthesis maps the wide word across parallel BRAM slices, which is the
RTL equivalent of partitioning or reshaping the weight array across its output-column dimension.
Consequently, `matmul_v2` can issue one activation and perform `P` MAC operations every cycle.
Increasing `P` raises throughput but also uses more multipliers, accumulators, routing, and BRAM
width.

For a fixed 8-element dot product, another possible mapping is to partition both matrices along
the reduction (`k`) dimension and read all eight pairs together. That needs eight activation
reads, eight weight reads, and eight multipliers. It is reasonable for an 8x8 design, but it does
not scale well to MLP layers with 128--784 inputs. This design instead partitions across output
columns: one activation is reused by `P` columns, giving `P` useful MACs for only one activation
read. The reduction dimension is streamed at one `k` value per cycle.

`packed_row_rom.sv` is a readability wrapper around the configurable-width `bram.sv`; it does
not create additional independent read addresses. The storage still performs one wide read,
and the wrapper makes each packed byte available to one multiplier as an array element. Timing,
multiplier count, routing, and available BRAM still limit the practical value of `P`.

For the included single-image zero-skip test, Icarus simulation gives:

| Weight banks / MAC lanes (`P`) | Inference cycles | Speedup over `P=1` |
|---:|---:|---:|
| 1  | 84,014 | 1.00x |
| 4  | 21,070 | 3.99x |
| 8  | 10,600 | 7.93x |
| 16 | 5,351  | 15.70x |
| 32 | 2,795  | 30.06x |

These are behavioral cycle counts, not post-place-and-route timing results. A larger `P` reduces
cycles almost linearly here, but may lower the achievable FPGA clock because it creates more
parallel BRAM lanes, DSP paths, and routing.

## Reusable fully-connected layer

`mlp_core` implements one parameterized fully-connected layer. Build a network by instantiating
one core per FC layer:

```text
mlp_core(IN_DIM=120, OUT_DIM=84, RELU=1)
 -> mlp_core(IN_DIM=84, OUT_DIM=10, RELU=0)
```

Inputs and outputs use packed `P`-lane groups with a mask for the final partial group. The core
uses `convBias`, then `post_proc`, then a separate `packedRelu` when `RELU=1`.

## Running the tests

Install Icarus Verilog with SystemVerilog support (`iverilog` and `vvp`), then run from this
directory.

Matmul:

```sh
./run_matmul.sh 2 [P] [ZERO_SKIP]
./run_matmul.sh 2 4 1
```

MLP:

```sh
./run_mlp.sh [P]
./run_mlp.sh 4
```

The testbenches calculate or load golden outputs and terminate with a nonzero status on timeout
or mismatch.

## External interface timing

To run an inference:

1. While `busy=0`, write every input activation with `in_we`, `in_addr`, and `in_data`.
2. Pulse `start` for one clock.
3. Wait until `done=1`.
4. Set `out_addr` to a class index; `out_data` appears after one rising clock edge.

Reset is synchronous and active high. All BRAM reads have one clock of latency.



## PIng pong in lenet
| Stage | Input | Output |
|---|---|---|
| Conv1 | input RAM | ping |
| Pool1 | ping | pong |
| Conv2 | pong | ping |
| Pool2 | ping | pong |
| Conv3 | pong | ping |
| FC1 | ping | pong or FC buffer |
| FC2 | FC1 buffer | output buffer |
## Complete LeNet validation

`python/gen_lenet_golden.py` creates deterministic packed `P=16` memories for
Conv1, Conv2, Conv3, FC1 and FC2, plus an input image and the expected ten
signed 32-bit logits.  Padding is performed by Python; `lenet.sv` receives an
already prepared 32x32 tensor.

```bash
python3 system_verilog/python/gen_lenet_golden.py
```

To generate the same files from an installed MNIST test set:

```bash
python3 system_verilog/python/gen_lenet_golden.py --mnist-root ./data --index 0
```

Add `--download` if torchvision may download the dataset.  MNIST pixels are
quantized to 0..15 and zero-padded from 28x28 to 32x32 in Python.

The end-to-end testbench is `tb/tb_lenet.sv`; it loads all generated memories
and compares every one of the ten final logits against Python.

Compile with `-s tb_lenet` so old unit-test modules are not launched as
additional simulation tops:

```bash
iverilog -g2012 -s tb_lenet -I system_verilog/include -o /tmp/tb_lenet.vvp \
  system_verilog/tb/tb_lenet.sv system_verilog/rtl/*.sv
vvp /tmp/tb_lenet.vvp
```

## Future performance optimizations

### Reduction parallelism (`K_PAR`)

`P` parallelizes output channels: one activation is multiplied by as many as
`P` output-channel weights in the same cycle.  The current convolution engine
still consumes only one kernel/input-channel value per cycle.  A future
`K_PAR` parameter will independently control this reduction parallelism:

```systemverilog
parameter int P     = 16; // output channels evaluated together
parameter int K_PAR = 5;  // kernel/reduction values evaluated together
```

The approximate multiplier count is `P*K_PAR`.  For a 5x5 Conv1 kernel, the
cycles per output position fall from 25 with `K_PAR=1` to 5 with `K_PAR=5`.
The weight storage must be banked or widened so that `K_PAR` packed weight
rows can be supplied every cycle.  The external/model weight format remains
ordinary; the memory-generation script performs any implementation-specific
packing and banking.

### Line buffers and sliding-window caching

Multiple multipliers are useful only if the activation path can supply
multiple input values each cycle.  A future convolution front end should keep
the required image rows in line buffers and maintain the active kernel window
in registers:

```text
activation RAM -> line buffers -> sliding KxK window -> K_PAR MAC inputs
```

As the window moves horizontally, only the newest column is loaded; overlapping
pixels are reused from the cached window.  This reduces repeated RAM reads and
can eventually support one new output position per cycle when the kernel is
fully unrolled.  Runtime division/modulo address decoding should also be
replaced with nested spatial, channel, and kernel counters.

Suggested implementation order:

1. Add `K_PAR` to the MAC/matmul datapath.
2. Bank the weight ROM into `K_PAR` independently readable banks.
3. Add line buffers and a sliding-window generator to `convLayer`.
4. Select `P` and `K_PAR` separately per layer based on available DSPs, BRAMs,
   memory bandwidth, and timing results.

