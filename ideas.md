# LeNet optimization ideas

This separates ideas proposed for this RTL from techniques adapted from published work. Cycle and resource results live in [the LeNet benchmark](system_verilog/LENET_BENCHMARK.md); a paper citation does not imply that the paper measured this design.

## Self

| Idea | RTL change | Status / constraint |
|---|---|---|
| Priority 1: counter based convolution addresses | Track output position, kernel position, and channel with counters instead of division and remainder in the request path. | Implemented and tested. |
| Priority 2: reduction parallelism | Evaluate `K_PAR` adjacent reduction terms each cycle with a registered sum and an output lane accumulator. | Implemented and swept; wider `K_PAR` changes weight packing. |
| Priority 3: line buffer and sliding window | Read each input map in raster order, hold recent rows locally, and supply the MAC from the window. | Implemented and tested. |
| Priority 4: fuse convolution, requantization, ReLU, and pooling | Send convolution results directly through post-processing into the pool stream instead of materializing a whole convolution map. | Implemented and tested. |
| Priority 5: remove invalid lanes | Size each layer's physical lanes for its actual output channel count and compact the maps. | Implemented and tested. |
| Proposed: `GROUP_PAR=3` channel tiling | Run up to three `P`-wide output-channel groups for one window at once, broadcasting the activation terms. Serialize their completed groups before the existing post-processing stream. | Implemented and two-image checked. At `P=6`, Conv2 has three groups; at `P=8` it has only two. At `P=8, 8/8/8`, first-image latency improves 7,872 → 6,630 cycles, but BRAM rises 51.5 → 59 tiles and the copy bound falls 52 → 45. Keep it as a latency option, not the chip-throughput choice. |
| Proposed: use FFs for activation banks | Map the two input, two Pool1, and two Pool2 banks to register arrays with `FF_ACTIVATION_RAM=1`. | Implemented and synthesized for the tiled `P=8, 8/8/8` design. BRAM falls 59 → 53 tiles, FFs rise 14,285 → 52,812, LUTs rise 26,385 → 37,024, and the copy limit moves 45 → 46. The untiled baseline still has the better chip-throughput bound. |

The last idea is **output-channel tiling**, not an extra register stage in one MAC and not spatial tiling. A single MAC pipeline with three contexts would improve utilization only if it otherwise had bubbles; it would not make three products per cycle. Three simultaneous groups require three MAC arrays and three weight reads. Pooling still expects groups in position order, so a small result holding buffer and serialized output are necessary. The independent Conv2 group engines share the line-buffer window. This limits memory duplication to the weights in the first experiment, but physical BRAM mapping must be measured.

At `P=8`, the older `5/5/5` pipeline measured Conv1/Pool1 at 4,175 cycles and Conv2/Pool2 at 6,111 cycles. Raising only Conv2 reduction width to eight already reduced **two-image completion spacing to 4,175 cycles**. The current `5/8/5` and `8/8/8` points are therefore limited by Conv1. Conv2 group tiling could shorten first-image latency, but cannot give a threefold sustained inference gain in those points. A later **spatial** tile of Conv1 output positions would address the remaining throughput limit; it needs multiple independent windows or more input bandwidth and ordered output merging.

## Paper-backed adaptations

| Idea used here | Paper and specific connection |
|---|---|
| Overlap adjacent layers and successive images | [Zhang et al., *DNNBuilder*, ICCAD 2018](https://d3ccyth396mz21.cloudfront.net/publications/dnnbuilder-an-automated-tool-for-building-high-performance-dnn-hardware-accelerators-for-fpgas) describes a fine-grained layer pipeline and resource allocation across layers. Our Conv1/Pool1 and Conv2/Pool2 run concurrently, and the two-image test checks separate intermediate maps and logits. |
| Stream through line buffers | [Kang, *AoCStream*, FPGA 2023](https://arxiv.org/abs/2212.11438) describes layer-dedicated pipelined blocks with line buffers for intermediate data. Our pool output feeds Conv2 through a bounded, banked row buffer with a committed-row watermark. |
| Investigate zero activation products | [Parashar et al., *SCNN: An Accelerator for Compressed-sparse Convolutional Neural Networks*, ISCA 2017](https://arxiv.org/abs/1708.04485) keeps sparse activations and weights compressed so zero products need not be issued. This remains a research idea for LeNet and AudioCNN, not an enabled convolution feature. An experimental all-zero-`K_PAR`-chunk scheduler was removed after it gave no LeNet cycle benefit on the random fixture; it did not implement SCNN's per-value compressed dataflow. The pre-existing standalone `matmul_v2.ZERO_SKIP` mode still accepts externally compressed A rows at `K_PAR=1`. |

The implemented pipeline is an adaptation of those scheduling and buffering ideas. Its cycle counts, correctness checks, and synthesis numbers are measurements of this repository's RTL, not results claimed by either paper.
