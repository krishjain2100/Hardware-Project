# Configurable SystemVerilog MLP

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
│   ├── post_proc.sv         Bias, requantization, clamp, and ReLU
│   ├── matmul_v1.sv         Scalar/reference matmul architecture
│   ├── matmul_v2.sv         P-lane vector matmul architecture
│   ├── matmul.sv            Compile-time matmul selector
│   ├── mlp_core.sv          Shared three-layer MLP controller
│   ├── mlp_v1.sv            MLP entry point, defaults to matmul_v1
│   └── mlp_v2.sv            MLP entry point, defaults to matmul_v2
├── tb/
│   ├── tb_matmul.sv         Self-checking test for either matmul
│   └── tb_mlp.sv            End-to-end test for any MLP/matmul pairing
├── run_matmul.sh
└── run_mlp.sh
```

The trained weights and golden vectors are not duplicated. The simulations read the canonical
files from `../MLP/mem/`.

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

## The two MLP modules

`mlp_v1` and `mlp_v2` are readable top-level configurations around `mlp_core`:

- `mlp_v1` defaults to `MATMUL_IMPL=1`.
- `mlp_v2` defaults to `MATMUL_IMPL=2`.

They otherwise expose the same ports. `mlp_core` reuses one selected matmul engine and one
post-processing pipeline for all three layers:

```text
input (784) -> hidden 1 (256, ReLU) -> hidden 2 (128, ReLU) -> logits (10)
```

Activation buffers ping-pong between A and B. The final int32 logits are stored in a separate
RAM, and `pred_class` tracks the maximum logit.

## Selecting a matmul implementation

Set `MATMUL_IMPL` when instantiating either MLP. No port changes are needed:

```systemverilog
mlp_v2 #(
    .MATMUL_IMPL(1),  // 1 = scalar, 2 = P-lane vector
    .P(16),
    .ZERO_SKIP(1'b1),
    .W_FILE("../MLP/mem/weights_p16.hex"),
    .B_FILE("../MLP/mem/bias.hex")
) inference_engine (
    .clk,
    .reset,
    .in_we,
    .in_addr,
    .in_data,
    .start,
    .busy,
    .done,
    .out_addr,
    .out_data,
    .pred_class
);
```

`P` must match the packed weight file. For example, `P=4` uses `weights_p4.hex` and `P=16`
uses `weights_p16.hex`. Although scalar `matmul_v1` performs one multiply at a time, it still
reads this common packed format so it remains interchangeable with `matmul_v2`.

## Running the tests

Install Icarus Verilog with SystemVerilog support (`iverilog` and `vvp`), then run from this
directory.

Matmul:

```sh
./run_matmul.sh [MATMUL_IMPL] [P] [ZERO_SKIP]
./run_matmul.sh 1 4 1
./run_matmul.sh 2 4 1
```

MLP:

```sh
./run_mlp.sh [MLP_IMPL] [MATMUL_IMPL] [P] [ZERO_SKIP] [NUM_IMAGES]
./run_mlp.sh 1 1 16 1 1
./run_mlp.sh 1 2 16 1 1
./run_mlp.sh 2 1 16 1 1
./run_mlp.sh 2 2 16 1 1
```

The final four commands demonstrate that the MLP choice and matmul choice are independent.
The testbenches calculate or load golden outputs and terminate with a nonzero status on timeout
or mismatch.

## External interface timing

To run an inference:

1. While `busy=0`, write every input activation with `in_we`, `in_addr`, and `in_data`.
2. Pulse `start` for one clock.
3. Wait until `done=1`.
4. Set `out_addr` to a class index; `out_data` appears after one rising clock edge.

Reset is synchronous and active high. All BRAM reads have one clock of latency.
