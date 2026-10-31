# CNN and transformer optimization ideas

This separates ideas proposed for this RTL from techniques adapted from published work. Cycle and resource results live in [the LeNet benchmark](system_verilog/LENET_BENCHMARK.md) and [the transformer optimization log](Transformer_Optimizations.md); a paper citation does not imply that the paper measured this design.

## Transformer (BERT and GPT): one-line ideas

Measured at `P=16` on XCU250, post-synthesis, and bit-exact unless stated. Full numbers are in [the transformer optimization log](Transformer_Optimizations.md); the reading list is in [the synthesis research notes](system_verilog/TRANSFORMER_SYNTHESIS_RESEARCH.md).

### Kept

- **Size arithmetic to its real range:** narrow the softmax divider, LayerNorm and score path to their proven widths (T1, T3, T5): BERT LUT −30.5% from the divider alone, DSP −67.5% after T3 — ordinary range analysis, our work.
- **Remove multiply-by-one:** bypass the `post_proc` multiplier when `MULT=1` and pipeline only the 8-bit result (T2, T2ff) — ordinary strength reduction.
- **Use trees for reductions:** replace 32- and 64-input serial max and sum chains with registered pairwise trees (T5, T9, T10), which removed the first timing walls — ordinary tree reduction.
- **Fix the LM-head bias read:** replace 16 random-read ports and a serial argmax with one group-indexed read and a registered tree (T8): GPT LUT −43.6% — our work, found from the hierarchy report.
- **Iterative exact divider:** spread each softmax division over several cycles with restoring long division (T12, T12b): 62 to 133 MHz estimated at about 0.1% more cycles — our work.
- **Two activations per FFN cycle:** `K_PAR=2` using both block RAM read ports, so weight tables do not change (T13): BERT −34.5% and GPT −28.2% cycles for +1.5% LUT — matching reduction parallelism to memory delivery follows [FlightLLM, FPGA 2024](https://arxiv.org/html/2401.03868v2) and FFN unrolling follows [ProTEA, 2024](https://arxiv.org/html/2409.13975v1); the two-read-port form is ours.
- **Remove dead code and input copies:** drop unused signals, tied-off ports and registers duplicating stable inputs (T14): about −3.7k FF, with about 3% lower estimated Fmax — ordinary cleanup.
- **Share one LayerNorm:** three 64-lane instances never overlap, and together held 47% of LUTs, so one instance serves the embedding, LN1 and LN2 (T15): LUT −28 to −29%, −128 DSP, no extra cycles — our idea, found from the netlist.
- **Write K directly into its transpose:** byte-write enables remove the K RAM and the transpose step (T16): GPT −10.4% and BERT −1.7% cycles, −8 BRAM — our idea.
- **One packed X RAM:** the embedding and LN2 write it directly, replacing the byte reload, two ping-pong buffers and four head copies (T17): BERT −6.9% and GPT −3.6% cycles, −6 BRAM — intermediate-activation reuse is related to [FlightLLM](https://arxiv.org/html/2401.03868v2); this form is ours.
- **More divider cycles:** `DIV_CYCLES` 8 instead of 4, because the divider alone limited the clock (T18): BERT 181 and GPT 194 MHz estimated, up from 140, with about 8–9% fewer LUTs and 4 more cycles per softmax call — retiming proposed in our research notes.
- **Feed scores straight into softmax:** remove the score RAM and let the next row start while softmax runs (T19): −18 BRAM, BERT −603 and GPT −140 cycles — our idea.
- **FFN biases in LUTs:** 15 BRAM tiles held values that fit 12 bits (T20): −15 BRAM for about +1k LUT and +1k FF — our idea, a narrow part of the reverted T4.
- **Parameterize lanes with table repacking:** tables are repacked for any `P >= 2` at run time, and `TRANSFORMER_P` is separate from the wrapper's `P` — our work.
- **Keep `P=16` by default:** `P=8` saves about 10% of LUTs but costs 1.83–1.93× the cycles at the same clock, leaving 38–41% lower whole-chip throughput — measured comparison.

### Deferred

- **`K_PAR=2` on the LM head and `W_O`:** the same two-read trick, with estimated gains of −18.5% cycles per GPT token and −7.2% BERT cycles — next cycle wins.
- **FFN `K_PAR=4`:** estimated −29% BERT cycles, but two read ports are not enough, so weight rows must be packed.
- **One softmax across all heads:** estimated −21k LUT and −192 DSP for about +2% cycles, but heads must then resynchronize; this would supersede T6's shared divider.
- **Local `layer_id` registers:** replicate them if routing is limited by fan-out again, as the T12b BERT route was — supported by [AMD UG949](https://docs.amd.com/r/2021.1-English/ug949-vivado-design-methodology/Use-Physical-Optimization).
- **Reciprocal-plus-multiply softmax:** normalize with one reciprocal per row, as in [Softermax, DAC 2021](https://arxiv.org/html/2103.09301v1); a plain reciprocal is not bit-exact, so it needs an error bound or a golden update.
- **Structured 2:4 FFN sparsity:** after [FlightLLM](https://arxiv.org/html/2401.03868v2); needs pruning, fine-tuning and a sparse schedule, and zero weights alone do not speed up this dense engine.

### Rejected

- **Small memories in LUTRAM everywhere (T4):** −73 BRAM but LUTs rose, and LUTs were the limit then; the narrow version above (T20) was worth keeping once BRAM became the limit.
- **Per-head weight ROM trimming (T7):** saves 0 BRAM, because those ROMs are limited by width, not depth.
- **A plain two-address ROM for FFN weights:** Vivado ignored `rom_style = "block"` and built the tables from LUTs (+18.8k in BERT); a tied-off write port keeps them in block RAM.
- **`P=8` as the transformer default:** see above.

## AudioCNN and trained-model extension: one-line ideas

- **Keep a controlled 2D audio-CNN baseline:** retain the existing topology while optimizing RTL; log-mel convolution/pooling/classifier structure is supported by [Sainath & Parada, Interspeech 2015](https://www.isca-archive.org/interspeech_2015/sainath15b_interspeech.pdf), but exact 8/16/64 widths are local choices, not a paper replica.
- **Identify the dense-head tradeoff:** FC1 owns 99.02% of this model's weights; a pooling head suggested by [Hello Edge](https://arxiv.org/abs/1711.07128) is a future retraining/accuracy experiment, not part of the measured optimization.
- **Question small-kernel frequency coverage:** [TC-ResNet, Interspeech 2019](https://www.isca-archive.org/interspeech_2019/choi19_interspeech.html) motivates investigating temporal convolutions as an alternative, without transferring its phone speedup to our FPGA.
- **Reuse the continuous scheduler for audio:** overlap clips with independent Conv1/Conv2 cursors, bounded slots and result backpressure — ordinary queue engineering adapted from our LeNet implementation.
- **Measure audio slot count independently:** AudioCNN has a different latency/interval ratio, so test two slots instead of assuming LeNet's three-slot choice — ordinary pipeline occupancy analysis.
- **Preserve large FC storage in BRAM:** keep Audio FC1's 188,416 weights and 2,944-byte input in block memory while distributing shallow memories — local policy motivated by [GECCO 2020 memory fragmentation](https://arxiv.org/abs/2003.12449).
- **Copy HWC words directly:** when the lane width divides the pooled channel count exactly, copy one complete packed word/cycle into FC1 instead of serially scanning bytes — ordinary layout-equivalence optimization; padded lanes retain the generic repacker.
- **Balance the class maximum tree:** replace AudioCNN's long serial argmax chain with a masked signed comparison tree, preserving lowest-class ties and cycle counts — ordinary tree reduction, prompted by the baseline's failing 100 MHz timing path.
- **Tune Audio Conv2 separately:** sweep reduction factors and lane counts against copies × samples/s, rather than copying LeNet's factors — resource/performance balancing inspired by [FINN-R](https://arxiv.org/abs/1809.04570).
- **Train the actual integer topology:** use straight-through rounded weights and the exact RTL shifts/saturation, including HWC flattening — general quantization-aware training motivation from [Jacob et al., CVPR 2018](https://arxiv.org/abs/1712.05877), not a reproduction of its full affine quantizer.
- **Prevent speaker leakage:** hash the speaker prefix to keep train/validation/test disjoint and choose the Audio checkpoint on validation only — ordinary evaluation hygiene on [Speech Commands](https://arxiv.org/abs/1804.03209).
- **Compare identical trained weights:** synthesize original and pipelined Audio with the same checkpoint and shifts, and measure LeNet again with trained ROMs — controlled benchmarking, since ROM contents affect mapping.
- **Make trained inference the default:** PNG/WAV scripts select trained exports; synthetic audio regression requires an explicit flag — ordinary workflow correctness.

See [the Audio streaming README](system_verilog/README_AUDIO_STREAMING.md) for measurements, limitations and full design decisions.

## Continuous-stream implementation: one-line ideas

These are the ideas used in the current changes; citations identify inspiration, not a claim that we reproduced a paper's complete architecture. See [the new README](system_verilog/README_LENET_STREAMING.md) for implementation, trade-offs, tests, and measured results.

- **Whole-chip objective:** maximize resource-feasible copies × sustained images/s per copy, counting LUT/FF/BRAM/DSP and restricted resources rather than BRAM alone — your objective; straightforward resource accounting.
- **Reusable image ring:** replace first/second-image flags with ordered slot cursors and IDs so bounded storage handles arbitrarily many images — ordinary queue engineering.
- **Conservative ownership:** retain each image slot until its result is consumed to prevent overwrite races, accepting that a longer tail may need a third slot — our scheduling trade-off.
- **Layer/image overlap:** retain independent Conv1/Conv2 engines and start Conv2 using committed Pool1 words — pipeline motivation from [DNNBuilder, ICCAD 2018](https://research.ibm.com/publications/dnnbuilder-an-automated-tool-for-building-high-performance-dnn-hardware-accelerators-for-fpgas).
- **Line-buffer reuse:** retain raster reads, sliding windows, and fused Conv/ReLU/pooling instead of materializing convolution maps — related streaming architecture in [AoCStream, FPGA 2023 poster](https://arxiv.org/abs/2212.11438); already present in the starting RTL.
- **Share BRAM depth between images:** put same-boundary image slots in separate address regions of one read/one write RAM — your suggestion, implemented within [UG573's physical port limits](https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/Block-RAM-Summary).
- **Cheap bank addressing:** concatenate slot and local address using power-of-two strides, trading padding for simple address logic — ordinary hardware engineering.
- **Small memories in LUTs:** move shallow biases and tiny FC input buffers out of block RAM, preserving synchronous latency at an LUT/FF cost — our mapping policy motivated by [memory-fragmentation analysis, GECCO 2020](https://arxiv.org/abs/2003.12449).
- **Selective weight mapping:** also use distributed Conv1/Conv2/FC2 weights while retaining large Conv3/FC1 weight memories in BRAM — our policy informed by [memory packing, FPT 2020](https://arxiv.org/abs/2011.07317), without its faster-clock/FIFO mechanism.
- **Balance parallelism:** use P=8 and factors 5/8/3 to reduce Conv3 compute/storage while three slots preserve the measured 4,176-cycle interval — per-layer resource/performance balancing from [FINN-R, TRETS 2018](https://arxiv.org/abs/1809.04570).
- **Backpressure and reset:** expose input readiness, hold results until accepted, and cancel slot ownership on reset — ordinary streaming-interface correctness.
- **Retain upstream constant-multiply removal:** keep `MULT_IS_ONE` from `5758b98`, replacing multiplication by one with sign extension at unchanged pipeline latency — ordinary strength reduction, credited to upstream rather than this work.
- **Preserve model values:** keep INT8/INT32 arithmetic and repack existing ROMs when changing factors instead of changing weights or retraining — ordinary layout conversion, checked against independent ROM generation.
- **Measure real steady state:** check 100 distinct images, wraparound, stalls, reset, intermediate tensors, and every logit; use matched full-range weight controls to expose fixture-dependent synthesis — experimental controls, not a paper-derived algorithm.

## Deferred ideas: one-line reasons

- **Faster-clock memory packing:** [FCMP, FPT 2020](https://arxiv.org/abs/2011.07317) can exchange extra memory-clock bandwidth for fewer blocks, but needs clock/FIFO design and demonstrated timing margin; not implemented.
- **Independent buffer allocation per boundary:** release input/Pool1 storage earlier to shorten lifetimes, but require more ownership bookkeeping and drain checks; deferred after simple sharing already proved useful.
- **Smaller Conv3 factor 2:** tested functionally at 5/8/2, but its 4,581-cycle interval makes the serial tail the bottleneck; no synthesis-based whole-chip ranking is claimed for this candidate.
- **Revisit LUT versus DSP MAC mapping:** after BRAM optimization makes LUTs the limit and upstream removes post-processing DSPs, evaluate moving some MACs into available DSPs; not implemented or measured in this memory/scheduling sweep.
- **INT4, pruning, and compressed sparsity:** could reduce arithmetic/storage further but require separate model-accuracy validation; numerical changes are outside this implementation.

## Earlier experiments and research notes

The sections below preserve the historical proposals and measurements; “implemented” there describes the corresponding experiment, not necessarily a feature enabled in the current streaming RTL.

## Self

### Rejected: systolic arrays for LeNet Conv2 (2026-10-30)

Tested a 4×16 output-stationary mesh with four input banks, staggered operand feeds,
repacked weights and an eight-lane output collector. Both versions passed the same
12-image reference checks, including all 19,200 raw Conv2 values, and fresh matched
full-top Vivado synthesis on XCU250.

| Metric | Before: vector Conv2 | Rejected systolic Conv2 |
|---|---:|---:|
| First-image cycles | 9,148 | 12,238 |
| Sustained cycles/image | 4,176 | 4,655 |
| LUT / FF / BRAM tiles | 17,518 / 14,301 / 18.5 | 17,336 / 15,094 / 20.5 |
| Estimated Fmax | 168.55 MHz | 168.55 MHz |
| Resource-feasible chip copies | 98 | 99 |
| Projected whole-chip images/s | 3,955,408 | 3,584,604 |

**Rejected and code reverted:** sustained cycles increased 11.47%, and the small LUT
saving added only one replica, leaving **9.37% lower whole-chip throughput**. Input
preload, operand reads and output collection outweighed the mesh's resource savings;
the FC2 critical path kept estimated Fmax unchanged. Rates use each design's
single-copy post-synthesis Fmax and resource replication bounds, not routed multicopy
measurements. This rejects the tested mapping, not all systolic architectures.

The original vector RTL is restored. Keep the
[research readings, detailed results and archived source](system_verilog/SYSTOLIC_RESEARCH.md)
and [machine-readable measurements](system_verilog/SYSTOLIC_RESULTS.json) as evidence
for this rejected self idea.

### Earlier self ideas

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
