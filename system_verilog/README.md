# SystemVerilog LeNet accelerator

This directory contains a parameterized signed-int8 LeNet inference datapath:

```text
32x32x1 input
 -> Conv1(5x5,6) -> requantize -> ReLU -> MaxPool2x2
 -> Conv2(5x5,16) -> requantize -> ReLU -> MaxPool2x2
 -> Conv3(5x5,120) -> requantize -> ReLU
 -> FC1(120,84) -> requantize -> ReLU
 -> FC2(84,10) -> ten signed-int32 logits
```

Dimensions are defined in `include/lenet_params.svh`. `P` controls how many
output channels or neurons are evaluated together.

## Current repository state

The complete `rtl/lenet.sv` path is connected and its ten final logits are
validated against `python/gen_lenet_golden.py`.

Working components:

- `convLayer.sv`: parameterized convolution with internal weight/bias ROMs.
- `mlp_core.sv`: reusable single fully-connected layer.
- `post_proc.sv`: aligned int32 result, scaling, rounding and int8 saturation.
- `packedRelu.sv`: combinational `P`-lane signed ReLU.
- `poolWrapper.sv`: synchronous-RAM 2x2 max-pool controller.
- Maximum-sized ping/pong activation RAMs shared by convolution and pooling.
- Grouped final-logit storage, including configurations where `P < 10`.
- Deterministic weight generation and Python end-to-end validation.
- Optional MNIST input loading, quantization and Python-side 28x28 to 32x32
  padding.

Current limitations:

- Generated weights are deterministic validation parameters, not trained
  MNIST weights. MNIST mode verifies RTL/Python equivalence, not accuracy.
- `pred_group_addr` and `pred_group_lane` remain placeholders. The ten logits
  are available through the grouped output interface.
- LeNet currently uses identity requantization (`MULT=1`, `SHIFT=0`).
- Convolution reduction is serial (`K_PAR=1`); `P` parallelizes output channels.
- `cnn.sv`, `tb_cnn.sv`, `make_cnn_mem.py` and `run_cnn.sh` form an older,
  separate demonstration flow.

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

Run these commands from the repository root. Always use the same `P` for the
Python generator and testbench compilation.

### `P=16`

```bash
python3 system_verilog/python/gen_lenet_golden.py --p 16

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
python3 system_verilog/python/gen_lenet_golden.py --p 1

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
python3 system_verilog/python/gen_lenet_golden.py \
  --p 16 --mnist-root ./data --index 0 --download
```

This requires `torchvision`. Omit `--download` if MNIST already exists, then
compile and run using the matching `P` command above.

## Other tests

```bash
cd system_verilog
./run_matmul.sh 2 16 0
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
