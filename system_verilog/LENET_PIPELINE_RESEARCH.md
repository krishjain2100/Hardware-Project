# LeNet pipeline and BRAM research note

Reviewed 29 October 2026 against the current RTL and retained synthesis reports.
This is the **pre-implementation architectural analysis**; no RTL modification,
simulation, or new synthesis was performed for this note. The implemented
design, measurements, and decisions are in [README_LENET_STREAMING.md](README_LENET_STREAMING.md).
Descriptions of the "current controller" below refer to the starting revision.
In particular, the implementation chose conservative whole-image slot ownership
instead of the independent boundary allocators proposed here.

The main opportunities are a reusable image scheduler and better mapping of
small memories. More queue entries do not by themselves improve compute rate.

## What the hardware already does

At P=8, the layer-local output lane counts are 6/8/8/8/5 for
Conv1/Conv2/Conv3/FC1/FC2. A convolution lane computes one output channel.
K_PAR specifies reduction terms per lane per issue cycle: with eight lanes and
K_PAR=8, the engine forms 64 INT8 products, reduces eight products per lane,
and accumulates into eight INT32 sums. The sliding window supplies activation
terms; the weight ROM supplies a 512-bit word. These products need not map to
DSP primitives: the retained reports put the convolution MACs in LUT logic.

The data path is:

```text
Input banks -> Conv1 + ReLU + Pool1 -> Pool1 banks
             -> Conv2 + ReLU + Pool2 -> Pool2 banks
             -> Conv3 -> FC1 -> FC2 -> output logits
```

Conv2 starts alongside Conv1 but waits for committed Pool1 packed words.
The watermark counts packed RAM words, not complete spatial image rows.
Conv2's line-buffer reader checks the watermark before issuing each read.
The line buffers retain neighboring pixels so overlapping convolution windows
do not repeatedly fetch the same pixels from the feature-map RAM.

Conv1 can process image B while Conv2 processes A. The tail processes A while
earlier engines advance B. The current controller nevertheless explicitly
tracks `second_accepted`, `c1_started_second`, `c2_started_second`, and
`second_tail`; it is a two-image transaction, not a general streaming queue.
See [lenet.sv](rtl/lenet.sv), especially the bank declarations and second-image
controller, and [conv_line_buffer.sv](rtl/conv_line_buffer.sv).

## Exact BRAM accounting

The original P=8 baseline consumes **40.5 tiles**. The selected, untiled
P=8, K_PAR=8/8/8 pipeline snapshot consumes **51.5 tiles**. The current RTL's
default K_PAR is 5; do not assign the 8/8/8 result to every elaboration.

Counts below come directly from these retained synthesized hierarchies:

- [Original baseline](../benchmark_results/lenet_baseline_a3781c0_xcu250_2L_100mhz/p8/utilization_hierarchical.rpt)
- [8/8/8 pipeline](../benchmark_results/lenet_pipeline_compare_p8_20261029/k8_8_8/utilization_hierarchical.rpt)

| Memory | Baseline tiles | Pipeline tiles |
|---|---:|---:|
| Conv1 weights | 1 | 2 |
| Conv2 weights | 1 | 7.5 |
| Conv3 weights | 11.5 | 14.5 |
| FC1 weights | 4 | 4 |
| FC2 weights | 1 | 1 |
| Conv2 biases | 4 | 4 |
| Conv3 biases | 4 | 4 |
| FC1 biases | 4 | 4 |
| FC2 biases | 4 | 2.5 |
| FC1 + FC2 input memories | 2 | 2 |
| Top-level input and intermediate banks | 4 | 6 |
| **Total** | **40.5** | **51.5** |

Conv1 bias storage contributes no separate BRAM in these reports. Hierarchy
parent and child rows describe the same resources: do not sum both. The
pipeline top contains 49 RAMB36 and five RAMB18 primitives, giving
49 + 5/2 = 51.5 tile equivalents.

Pipeline totals by purpose are **29 weights + 14.5 biases + 8 activations**.
Its line/window and fused-pooling state contributes LUTs, shift registers,
and FFs, with no separate BRAM contribution in this hierarchy.

These full-top reports used deterministic offline ROM fixtures. Different
trained constants and inference decisions can change resource mapping;
recheck the intended trained ROMs before claiming deployed-model savings.

## Why tiny arrays consume large blocks

An FPGA BRAM has fixed port widths and depths. A 36-Kibit block can operate as
512 by 72 bits in simple-dual-port mode, or be divided into two 18-Kibit
blocks. Capacity alone does not determine the number of blocks: required
word width and simultaneous accesses matter. See
[AMD UG573](https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/Block-RAM-Summary).

For example, Conv2 has only 16 INT32 biases: **64 useful bytes**. Its P=8
bias interface requests eight biases at once, producing a memory shape of
**two words by 256 bits**. The retained report allocates four RAMB36 blocks
to it, despite their mostly unused depth. The common memory primitive
[bram.sv](rtl/bram.sv) explicitly requests `ram_style = "block"`.

Conv3 biases are 15 words by 256 bits; FC1 biases are 11 words by 256 bits
including padding; FC2 biases are two words by 160 bits. Together these four
tables contain just **920 useful bytes**, excluding padding, but occupy
**14.5 tiles**. This is the clearest first memory-mapping experiment.

Use synchronous LUT ROMs or constant lookup logic for these shallow, immutable
tables, preserving their one-cycle read latency. Do this selectively rather
than changing the global RAM attribute. Biases remain INT32. The experiment
could remove up to the existing 14.5 bias tiles, but it adds logic and possibly
changes timing; 51.5 - 14.5 = 37 is an arithmetic target, not a measured result.

FC input memories also warrant selective LUTRAM experiments: FC1 receives
120 bytes and FC2 receives 84 bytes, yet each consumes one tile.

Weight bandwidth explains another part of the cost. With K_PAR=8, Conv2
and Conv3 request 8 output lanes × 8 terms × 8 bits = 512 bits per issue.
Changing reduction parallelism changes both the width and depth of ROMs.
Physical packing is discontinuous: the recorded 5/8/5 and 8/8/8 experiments
have 54.5 and 51.5 tiles respectively, despite the latter's wider arithmetic.
Conv3's ROM changes from 18 tiles to 14.5. Synthesize memory layouts rather
than assuming resource use scales smoothly with lane count.

## Expanding beyond two images

Distinguish total images processed from images resident simultaneously. A
bounded queue can process an unlimited sequence by reusing its slots.
Weights and biases are shared across successive images in each engine;
additional in-flight images do not require additional weight copies.

The natural next design has independent ownership for input, Pool1, and
Pool2 banks. An image descriptor records its ID and the bank chosen at each
boundary. The same image need not use the same bank number everywhere.

| Buffer | Producer | Consumer | Conservative release event |
|---|---|---|---|
| Input | Host | Conv1 | Conv1 finishes using the image |
| Pool1 | Conv1/Pool1 | Conv2 | Pool1 producer drains and Conv2 finishes |
| Pool2 | Conv2/Pool2 | Conv3 | Pool2 producer drains and Conv3 finishes |
| Results | FC2 | Host | Host accepts the result |

Earlier release on the final consumed read is possible, but must account for
synchronous memory responses and in-flight prefetches. Start conservatively.

Replace first/second flags with stage-local active descriptors, free-bank
tracking, and small descriptor FIFOs. Preserve early Conv2 launch: its
descriptor can become available before the full Pool1 map, with a watermark
attached to that image. Clear the watermark only when allocating a free bank.
Reserve downstream capacity before launching a stage that cannot stall.

Expose input acceptance with ready/valid or an equivalent explicit ready
signal. Provide output buffering and result IDs, or a documented in-order
contract. A stalled host must not allow FC2 to overwrite unread logits.
Bank reuse needs protection against old descriptors or stale watermarks.

Two banks per boundary are a sensible first implementation candidate, with
backpressure. They can support more than two total images and potentially
three images active in different pipeline portions. Whether they sustain
the desired interval depends on the actual bank lifetimes and schedule;
prove this with a long-stream test before adding banks.

Merely adding a third copy of each of the three top-level buffers would add
approximately three tiles if the existing mapping repeated. That is an
estimate, and need not be necessary. More queue depth primarily absorbs
arrival bursts; it does not increase the slowest engine's service rate.

## Throughput versus latency

For 8/8/8, the recorded first completion is at 7,872 cycles and the second
completion follows 4,175 cycles later. At 100 MHz these are 78.72 microseconds
and 41.75 microseconds respectively. These are simulation cycle measurements
converted at an assumed clock, not board measurements.

For a general stream the desired interval is bounded by the largest service
time of any occupied stage, as well as input/output bandwidth and bank stalls.
Conv1/Pool1 takes 4,175 cycles here; the serial Conv3/FC tail is approximately
813 + 1,332 + 180 = 2,325 cycles plus control. A target interval of 4,175
cycles corresponds to about 23,952 images/s at 100 MHz, **if sustained**.
The two-image test does not establish sustained throughput.

If that interval were attained, an ideal N-image completion estimate would be
7,872 + (N-1) × 4,175 cycles from the first accepted start, assuming enough
input supply, available output capacity, and no additional bubbles.

Conv1 has only five input terms per kernel row. K_PAR above five does not
reduce its number of row chunks. To go beyond the present interval, investigate
its per-position scheduling overhead or parallel output pixels, rather than
only widening K_PAR. Spatial parallelism can reuse weights but requires
additional windows, accumulators, and output bandwidth.

## Research most relevant to the next experiments

The search focused on primary author/project sources for FPGA dataflow,
parameter-memory packing, and interlayer streaming. The works below are
selected for architectural fit; their performance numbers are not a ranking
against this INT8 LeNet.

| Paper and verified status | Mechanism and application | Evidence and limitation |
|---|---|---|
| Petrica et al., **Memory-Efficient Dataflow Inference for Deep CNNs on FPGA**, FPT 2020. [Paper](https://arxiv.org/abs/2011.07317), [project publication list](https://xilinx.github.io/finn/publications.html) | Frequency Compensated Memory Packing: group logical memories into fewer physical blocks, clock memory faster, and stream weights through FIFOs. Relevant after simple ROM mapping fixes. | Architecture and implementation sections inspected. CNV and low-bit ResNet experiments include Zynq and U250/U280; different precisions and models. Requires extra clock-domain/FIFO logic. ResNet configurations suffered timing-related throughput loss; memory packing is not free. |
| Kroes et al., **Evolutionary Bin Packing for Memory-Efficient Dataflow Inference Acceleration on FPGA**, GECCO 2020. [Paper](https://arxiv.org/abs/2003.12449), [published record](https://research.tudelft.nl/en/publications/evolutionary-bin-packing-for-memory-efficient-dataflow-inference-/) | Jointly pack logical parameter memories subject to dimensions and port demand. Suggests sweeping ROM shapes alongside parallelism. | Memory model and packing discussion inspected. Algorithm/mapping evaluation on CNN accelerator layouts; packing more readers than available ports can reduce throughput. An area improvement alone is insufficient. |
| Zhang et al., **DNNBuilder: An Automated Tool for Building High-Performance DNN Hardware Accelerators for FPGAs**, ICCAD 2018. [Author organization page](https://research.ibm.com/publications/dnnbuilder-an-automated-tool-for-building-high-performance-dnn-hardware-accelerators-for-fpgas) | Fine-grained layer pipelines, column caches, and resource allocation. Supports retaining early Conv2 launch and assigning resources to stage bottlenecks. | Primary metadata/abstract inspected. Demonstrated on AlexNet/ZF/VGG16/YOLO and XC7Z045/KU115. Full-paper technical details were not reliably extracted in this review. Large-image memory reductions do not predict LeNet savings. |
| Kang, **AoCStream: All-on-Chip CNN Accelerator With Stream-Based Line-Buffer Architecture**, FPGA 2023 poster; seven-page 2022 preprint. [Paper](https://arxiv.org/abs/2212.11438) | Layer-local streaming and limited row storage replace full intermediate maps; pruning addresses weight storage separately. Relevant to replacing Pool1 frame banks with a flow-controlled stream. | Architecture and FPGA-results sections inspected. Targets pruned MobileNet/SSDLite variants. LeNet already has internal line buffers; the remaining opportunity is interlayer storage and flow control. Its tiny maps give smaller absolute savings. |
| Blott et al., **FINN-R: An End-to-End Deep-Learning Framework for Fast Exploration of Quantized Neural Networks**, ACM TRETS 2018. [Paper](https://arxiv.org/abs/1809.04570), [published manuscript](https://par.nsf.gov/servlets/purl/10106928) | Per-layer output, reduction, and spatial parallelism with explicit memory-fragmentation cost models. Useful for balancing Conv1 against the rest of the pipeline. | Resource-model and evaluation sections inspected; covers low-bit networks on PYNQ, Ultra96, AWS F1, with FPGA evaluations and synthesis-based models. Numerical changes require retraining/accuracy checks. |

Read AoCStream/DNNBuilder for pipeline structure, then the two memory-packing
papers for BRAM efficiency, and FINN-R for balancing parallelism. A local
implementation can adopt these mechanisms without adopting their entire tools.

## Controlled experiment order

1. **Generalize the scheduler with existing banks.** Compare 3, 10, and 100
   distinct images against independent Python logits and pooled maps. Exercise
   bank wraparound, bursty input, output stalls, simultaneous release/allocation,
   and reset. Assert ownership, legal addresses, ordered IDs, and watermark
   bounds. Measure every completion interval, occupancy, and stall cause.
2. **Move only bias ROMs to logic/LUT ROM.** Preserve read latency and arithmetic.
   Run exact golden comparisons and matched full-top synthesis with the intended
   trained ROMs. Measure BRAM saved, added LUT/FF, and timing.
3. **Try LUTRAM for the two tiny FC input buffers.** Keep this separate from
   converting the full activation banks to FFs. The documented tiled-design
   FF experiment saved six tiles but added 38,527 FFs and 10,639 LUTs; it did
   not beat the selected untiled design's projected whole-device rate.
4. **Sweep weight layout and layer factors.** Jointly measure sustained interval,
   ROM dimensions, LUTs, FFs, BRAM, and post-route timing. Consider modest tail
   sharing or memory time-multiplexing only while tail service stays below the
   pipeline bottleneck; cross-image overlap limits what can safely be shared.
5. **Replace frame banks with streams if worthwhile.** Pool1 has 1,176 useful
   bytes per image and Pool2 has 400. Full top-level double buffers hold only
   5,200 useful bytes including inputs. FIFO depth must cover production bursts
   or propagate stalls through the producer, including post-processing drains.
   Do not simply remove frame RAMs because internal line buffers exist.

For unchanged arithmetic, require bit-exact output. For INT4/pruning changes,
also evaluate trained-model test accuracy. Acceptance metrics are sustained
images/s and full-design resources at a clock that closes after routing.
Single-module estimates, post-synthesis timing, and vectorless power remain
distinct from routed timing and board measurements.
