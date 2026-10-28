# LeNet RTL Optimization Plan

## Scope

This plan targets the repository's signed-INT8 LeNet inference path:

```text
32x32x1
  -> Conv1 5x5x1x6 -> ReLU -> 2x2 max-pool
  -> Conv2 5x5x6x16 -> ReLU -> 2x2 max-pool
  -> Conv3 5x5x16x120 -> ReLU
  -> FC 120x84 -> ReLU -> FC 84x10
```

The recommendations are based on the current RTL in `system_verilog/rtl/lenet.sv`,
`convLayer.sv`, `matmul_v2.sv`, `mac_array.sv`, `poolWrapper.sv`, and
`mlp_core.sv`, and on the measured results in `system_verilog/BENCHMARKS.md`.
The primary objectives are lower end-to-end latency, timing closure at 100 MHz,
and better performance per LUT/DSP/BRAM. A numerical change is not considered
correct merely because one deterministic test vector still passes; it must also
be evaluated for model accuracy.

## What the baseline says

At `P=16`, LeNet takes 40,876 cycles. Conv1 and Conv2 dominate:

| Stage | Cycles | Share |
|---|---:|---:|
| Conv1 | 20,394 | 49.9% |
| Conv2 | 15,110 | 37.0% |
| Conv3 | 3,211 | 7.9% |
| Pool1 + Pool2 | 1,328 | 3.2% |
| FC1 + FC2 + control | 833 | 2.0% |

The existing sweep also shows that simply increasing `P` is no longer useful:

| P | Cycles | LUT | FF | BRAM tiles | DSP | Estimated Fmax |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 117,870 | 5,280 | 4,056 | 33.0 | 33 | 123.44 MHz |
| 8 | 59,510 | 9,151 | 6,825 | 40.5 | 64 | 93.84 MHz |
| 16 | 40,876 | 16,163 | 11,813 | 50.5 | 128 | 52.21 MHz |
| 32 | 38,916 | 29,912 | 22,239 | 70.0 | 256 | 27.49 MHz |

These are post-synthesis, pre-route estimates, not achieved board clocks. On
the current architecture, `P=8` has the lowest estimated latency after the
frequency penalty is included. `P=32` reduces the cycle count by only 4.8%
relative to `P=16`, while roughly doubling DSPs and badly degrading timing.

The cause is structural. `P` only parallelizes output channels; it does not
parallelize the reduction over kernel positions and input channels. Conv1 has
only six output channels and therefore cannot use more than six output lanes.
Conv2 has 16. Its reduction loops remain serial:

- Conv1: `K = 5*5*1 = 25` terms per output.
- Conv2: `K = 5*5*6 = 150` terms per output.
- Conv3: `K = 5*5*16 = 400` terms per output.

The current `matmul_v2` consumes one reduction term per cycle and broadcasts
one activation to `P` output-channel MACs. Optimizing that serial reduction is
more valuable than widening `P` again.

## Priority 0: establish a trustworthy baseline

Before changing the datapath:

1. Preserve the current bit-exact end-to-end test for every supported `P`.
2. Add several nontrivial random layer tests, not only the generated end-to-end
   vector. Check Conv1, pool/repacking, Conv2, Conv3, and both FC layers.
3. Assert every generated activation address, weight address, group address,
   and valid-lane count is in range.
4. Save the Vivado critical-path hierarchy for each baseline point. The current
   WNS proves a timing problem exists, but does not identify its path.
5. Record cycles, LUT, FF, BRAM, DSP, WNS, and post-route Fmax under the same
   part, constraint, Vivado version, weights, and test vectors.

There is a layout issue worth testing explicitly. Pooling stores one packed row
per spatial position and channel group, while convolution requests scalar HWC
addresses. For a tensor such as `14x14x6` at `P=16`, spatial-group packing and
compact scalar packing are not the same layout. Add an address-map test that
writes unique values to every `(y,x,c)` and proves that Conv2 reads the intended
value. Deterministic weights or zeros can hide a packing error.

## Priority 1: replace expensive address arithmetic with counters

### Current issue

`convLayer.sv` decodes every logical matrix address using several `/` and `%`
operations on `integer` temporaries. `lenet.sv` and `mlp_core.sv` also derive
row/lane addresses with `/P` and `%P`. Constant division can sometimes be
optimized well, but the wide arithmetic and resulting mux logic should not be
assumed cheap, especially because timing already fails from `P=8` upward.

### Change

Use nested, explicitly sized counters:

```text
out_y -> out_x -> output_group -> kernel_y -> kernel_x -> input_channel
```

Maintain addresses incrementally:

- Increment `input_channel` by one.
- At the end of a channel group, advance `kernel_x`.
- At the end of a kernel row, add the input-row stride.
- At the end of a window, advance the output column.
- Use bit slicing for row/lane selection only when the lane count is a power of
  two; otherwise use a small rollover counter.

Register the generated activation and weight addresses before the synchronous
RAMs. Use the minimum counter width derived from the actual bound instead of
16- or 32-bit general-purpose arithmetic.

### Expected effect

The main expected benefit is higher Fmax and lower LUT/mux cost, not fewer
algorithmic MAC cycles. It is also a prerequisite for a clean sliding-window
generator. Confirm the effect from the timing report; do not claim it from RTL
inspection alone.

## Priority 2: add reduction parallelism (`K_PAR`)

### Why

Create a second parallelism dimension independent of output lanes:

```systemverilog
parameter int P_OUT = 8;  // simultaneous output channels
parameter int K_PAR = 5;  // simultaneous reduction terms
```

The idealized dense-convolution cycle count is

```text
M * ceil(N / P_OUT) * ceil(K / K_PAR)
```

where `M` is the number of output positions, `N` is the number of output
channels, and `K` is `kernel_h*kernel_w*input_channels`. This excludes pipeline
fill/drain, RAM latency, controller transitions, and stalls.

### RTL shape

- Read `K_PAR` activations and `P_OUT*K_PAR` weights per cycle.
- Form `P_OUT*K_PAR` INT8 products.
- Reduce each output lane's `K_PAR` products with a pipelined adder tree.
- Accumulate the tree result in one INT32 partial sum per output lane.
- Define exact product, tree, and accumulator widths from worst-case bounds.
- Preserve the current rounding and saturation behavior at layer boundaries.

For signed INT8 operands, one product can have magnitude up to 16,384. A safe
accumulator analysis must cover the largest reduction (`K=400`) plus bias;
do not narrow the existing 32-bit accumulator without proving the complete
range, including quantization scales.

### Starting sweep

Use small factors first:

| Layer | Useful `P_OUT` candidates | Useful `K_PAR` candidates | Reason |
|---|---|---|---|
| Conv1 | 6 | 1, 5 | Six outputs; 25-term reduction factors cleanly by five. |
| Conv2 | 8, 16 | 1, 2, 3, 5, 6 | Dominant 150-term reduction; watch memory ports and DSPs. |
| Conv3 | 8, 16 | 1, 2, 4, 5 | More reduction work but only one output position. |
| FC1 | 4, 8 | 1, 2, 4 | Small fraction of total latency. |
| FC2 | 5, 10 | 1, 2 | Optimize only after convolutions. |

`K_PAR=5` is a good architectural experiment, not a promised optimum. The
multiplier count grows approximately as `P_OUT*K_PAR`, and the weight memory
must actually deliver that many values per cycle. Replicating a ROM merely to
create ports can erase the benefit.

## Priority 3: line buffers and a sliding 5x5 window

The on-the-fly im2col logic avoids materializing a large im2col matrix, which is
good, but it repeatedly rereads overlapping input pixels. Adjacent stride-one
5x5 windows share 20 of 25 positions.

Use a row-stationary-inspired front end:

```text
activation stream
  -> four line buffers + current row
  -> 5x5 window registers
  -> K_PAR activation lanes
  -> MAC array
```

For a new output column, shift the window and read only the new rightmost
column. This reduces activation-buffer traffic and, more importantly, supplies
multiple activation values to `K_PAR` without demanding many random RAM ports.
Weights should be widened or banked in the same reduction order.

The line buffer alone may not reduce cycles in the current one-term-per-cycle
engine. Its performance value appears when paired with `K_PAR`, a streaming
pipeline, or both. Its independent value is simpler address generation and
less activation-memory traffic.

This is an adaptation of Eyeriss's reuse principle, not a claim that this small
RTL implements the complete Eyeriss row-stationary architecture.

**Status:** implemented as `conv_line_buffer.sv` (`lenet` parameter
`LINE_BUF=1`, the default), together with removal of the per-output `ROW`
bubble in `matmul_v2` (`STREAM_ROWS`). Measurements and trade-offs are in
`system_verilog/LENET_BENCHMARK.md`, section "Priority 3".

## Priority 4: fuse Conv -> requantize -> ReLU -> pool

The current controller completes an entire convolution, writes it to ping RAM,
then performs pooling as a separate pass into pong RAM. Instead, stream valid
convolution results through post-processing and ReLU into a two-row pooling
buffer. Once both source rows and columns are present, emit the pooled value.

```text
Conv output -> bias/requantize/ReLU -> 2-row pooling buffer -> next layer
```

Potential benefits:

- Hide most or all of the measured 1,328 pooling cycles at `P=16`.
- Eliminate one full intermediate activation write/read round trip.
- Reduce ping/pong storage or allow smaller tile buffers.
- Start the next stage earlier if it can accept tiles or rows.

This requires ready/valid back-pressure, explicit pipeline drain handling, and
enough buffering to prevent the convolution producer from overwriting data.
Implement fusion only after the standalone convolution address order is
well-defined and tested.

Full Conv1-to-Conv2 streaming is more complicated than fusing pooling because a
Conv2 window needs five pooled rows. A staged approach is safer:

1. Fuse ReLU and pool while retaining a complete pooled map.
2. Replace the complete map with five Conv2 input line buffers.
3. Overlap Conv1/pool1 production with Conv2 consumption.

Fused-layer accelerator research supports the data-movement idea, but reported
VGG results are not a predicted LeNet speedup.

## Priority 5: stop carrying invalid lanes

At `P=16`, Conv1 produces only six valid channels, yet activation rows and much
of the downstream wiring are 16 lanes wide. Masks preserve correctness at the
generic interfaces, but they do not recover the wasted BRAM bits, routing, or
MAC lanes.

There are two practical designs:

### A. Layer-local physical widths

Use `P_C1=6`, `P_C2=8 or 16`, and a separate internal width for later layers.
Keep `(spatial_position, channel_group)` as the explicit memory layout, and add
small, tested width converters only at boundaries. This is simple for pooling
because all channels of one spatial position remain together.

### B. Dense stream compaction

Remove invalid lanes at the producer and pack valid values consecutively into
the next buffer. This can reduce row count as well as row width, but pooling
then needs an address generator or repacker that reconstructs `(y,x,c)`.

For this LeNet, layer-local widths are the safer first experiment. Do not merely
delete masks from the external interface: the final class count is ten and
partial groups still require an unambiguous valid count. Keep validity at true
variable-width boundaries while removing dead internal lanes by construction.

## Priority 6: share or rebalance the MAC hardware

`lenet.sv` instantiates three convolution engines and two FC engines. Each owns
a separate `P`-wide MAC array, but the top-level FSM runs the five layers
sequentially. Consequently, most MAC hardware is idle at any instant.

Two alternatives should be compared:

### Area-first: one reusable engine

Use one configurable `(P_OUT,K_PAR)` MAC engine with per-layer descriptors and
separate or bank-selected weight ROMs. Pooling and post-processing can remain
small side units. This should reduce duplicated DSPs, accumulators, controllers,
and wide routing, at the cost of memory muxing and a more complex scheduler.

### Latency-first: heterogeneous dedicated engines

Keep layer-specific blocks but allocate resources according to measured work:
give Conv1 and Conv2 reduction parallelism, narrow their unused output lanes,
and keep Conv3/FC engines smaller. A fully streaming pipeline can then overlap
layers across an image or across successive images.

For single-image latency, a shared engine is often attractive because the
baseline is already sequential. For sustained multi-image throughput, dedicated
streaming stages may win. Report both latency and images/s; they answer different
questions.

## Priority 7: improve the fixed-point implementation

The design already uses INT8 operands and INT32 accumulation, so "quantize to
INT8" is not a new optimization. The current LeNet path uses identity
requantization (`MULT=1`, `SHIFT=0`) even though `post_proc` still contains a
17x32-bit product per lane.

First specialize compile-time identity cases:

- For `MULT=1, SHIFT=0`, bypass the multiplier and perform only saturation.
- For power-of-two scales, use a rounded arithmetic shift.
- For general scales, retain the pipelined integer multiplier.

Then, only with retraining or quantization-aware training, explore lower
precision:

- INT4 weights with INT8 activations.
- Per-output-channel weight scales.
- Narrower accumulators proven from per-layer ranges.
- Binary/ternary variants only as a separate model-quality experiment.

The deterministic RTL golden proves arithmetic equivalence for selected inputs;
it does not establish MNIST accuracy. For any precision change, measure full
test-set accuracy and compare logits around decision boundaries.

## Priority 8: sparsity only after measuring it

Although the modules expose `ZERO_SKIP`, LeNet instantiates dense matmul with
zero skipping disabled. Runtime zero detection without a compressed schedule
often saves multiplier toggles but not cycles: the controller still visits the
zero. To reduce latency, store nonzero values and their indices in a format that
lets the scheduler omit work.

Recommended experiment:

1. Measure weight sparsity per layer and post-ReLU activation sparsity over the
   MNIST test set.
2. Prune and retrain to a target accuracy.
3. Prefer block- or channel-structured sparsity for simple FPGA addressing.
4. Compare index/storage overhead and load imbalance with dense execution.
5. Enable sparse scheduling only where net cycles, BRAM, or energy improve.

SCNN and EIE show that compressed sparsity can be valuable, but their results
come from much larger sparse networks and custom dataflows. They are evidence
for the mechanism, not a speedup prediction for this small LeNet.

## Recommended implementation sequence

| Phase | Change | Main metric | Correctness requirement |
|---:|---|---|---|
| 1 | Add layout/address assertions and randomized stage tests | Coverage | Exact tensor mapping and logits |
| 2 | Counter-based address generation and narrower control | WNS/Fmax, LUT | Bit-exact |
| 3 | Specialize identity requantization | DSP/LUT/WNS | Bit-exact saturation |
| 4 | Add `K_PAR=2`, then `K_PAR=5`, with banked weights | Conv1/Conv2 cycles and Fmax | Bit-exact |
| 5 | Add 5x5 sliding windows/line buffers | BRAM traffic, Fmax, stalls | Bit-exact windows |
| 6 | Fuse ReLU and 2x2 pool | Pool cycles, BRAM | Bit-exact pooled maps |
| 7 | Add layer-local widths and tested repackers | BRAM/LUT/routing | Bit-exact layout |
| 8 | Compare shared versus heterogeneous engines | Latency, throughput, area | Same model outputs |
| 9 | Explore lower precision or pruning | Accuracy plus hardware metrics | Full MNIST evaluation |

Change one mechanism at a time. Re-run the `P` sweep after the architecture
changes because the old conclusion that `P=8` is best may no longer hold.

## Suggested design-space sweep

For the dense architecture, sweep:

```text
P_OUT:  4, 6, 8, 16
K_PAR:  1, 2, 5
buffer: frame, line-buffer, fused-pool
engine: dedicated, shared
```

Reject a configuration if it fails any of these:

- Bit-exact layer and end-to-end regression for scheduling-only changes.
- No out-of-range or unknown (`X`) address/data assertions.
- Post-route timing at the target clock.
- Resource fit with enough margin for routing and the top-level wrapper.

For every accepted point, report:

```text
cycles / image
post-route Fmax
latency = cycles / Fmax
images / second at batch 1 and steady state
LUT, FF, BRAM, DSP
DSP utilization and useful lane utilization
estimated and, if possible, measured power
MNIST accuracy for every numerical/model change
```

An optimization is successful only if the relevant end metric improves. A
cycle reduction that causes a larger Fmax loss, as seen at high `P` in the
baseline, is not a latency improvement.

## Literature basis

| Work | Verified status | Transferable lesson | Important caveat |
|---|---|---|---|
| [Zhang et al., *Optimizing FPGA-based Accelerator Design for Deep Convolutional Neural Networks*, FPGA 2015](https://doi.org/10.1145/2684746.2689060) | Peer-reviewed; author full text inspected | Jointly choose loop parallelism, tiling, and memory bandwidth instead of maximizing MAC count alone. | FP32 CNN on a VC707; reported GFLOPS are not comparable with this INT8 LeNet. |
| [Chen, Emer, and Sze, *Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks*, ISCA 2016](https://dspace.mit.edu/handle/1721.1/102369) | Peer-reviewed; repository metadata, abstract, and author manuscript opening inspected | Reuse activations, weights, and partial sums close to compute; motivates line/window buffering. | ASIC/spatial-array and AlexNet evaluation, not an FPGA LeNet implementation. |
| [Alwani et al., *Fused-Layer CNN Accelerators*, MICRO 2016](https://doi.org/10.1109/MICRO.2016.7783725) | Peer-reviewed; author-copy introduction and reported setup inspected | Stream adjacent layers and retain intermediate regions on chip rather than materializing every full feature map. | VGG convolution layers and off-chip traffic dominate its case study; this LeNet is already all-on-chip. |
| [Umuroglu et al., *FINN: A Framework for Fast, Scalable Binarized Neural Network Inference*, FPGA 2017](https://doi.org/10.1145/3020078.3021744) | Peer-reviewed; preprint metadata and abstract inspected | Tailor per-layer compute resources to a throughput target and use streaming dataflow. | Binarized networks require a different trained model; headline results do not transfer to INT8. |
| [Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018](https://arxiv.org/abs/1712.05877) | Peer-reviewed CVPR paper; preprint metadata and abstract inspected | Use explicit integer scale, rounding, saturation, and quantization-aware training. | CPU/mobile evaluation; supports arithmetic design, not an FPGA speedup claim. |
| [Parashar et al., *SCNN: An Accelerator for Compressed-sparse Convolutional Neural Networks*, ISCA 2017](https://arxiv.org/abs/1708.04485) | Peer-reviewed; preprint metadata and abstract inspected | Compressed weights/activations and a matching dataflow can skip transfers and MACs. | Irregular sparse scheduling and accumulator routing have overhead; sparsity must be measured. |
| [Kang, *AoCStream: All-on-Chip CNN Accelerator With Stream-Based Line-Buffer Architecture*, FPGA 2023](https://arxiv.org/abs/2212.11438) | Peer-reviewed poster; preprint metadata and abstract inspected | Layer-dedicated streaming blocks and line buffers replace frame-sized intermediate storage. | Targets a pruned object-detection CNN; its accuracy/resource results are not directly comparable. |

## Bottom line

The best next optimization is not `P=32`. First make address generation
timing-friendly, then add a modest reduction dimension backed by line buffers
and banked weights. For latency, concentrate those resources on Conv1 and
Conv2. For area, share the otherwise sequential MAC engines and use layer-local
lane widths. Fuse pooling after the convolution datapath is stable. Treat lower
precision and sparsity as model/hardware co-design experiments requiring a real
MNIST accuracy measurement.

### Access and verification note

The cited paper metadata, abstracts, and the full-text portions identified in
the table were checked on 28 October 2026. Some recommendations therefore rely
on abstract-level evidence, as explicitly labelled. Paper-reported results use
different networks, devices, precisions, and evaluation stages, so none is used
as a numerical prediction for this RTL. Repository baseline numbers above come
from `system_verilog/BENCHMARKS.md` and were not independently re-synthesized
while writing this document.
