# Speaker notes — 15-minute rehearsal

18 timed slides, 900 seconds total. Appendix is outside the clock.
The script leaves room to point to diagrams and pause between ideas.


| Slide | Duration | Window |
|---|---:|---|
| 01 — From models to efficient RTL | 25s | 00:00–00:25 |
| 02 — Why these workloads? | 35s | 00:25–01:00 |
| 03 — FP32 → INT8 is a numerical contract | 40s | 01:00–01:40 |
| 04 — LeNet · Model structure and quantization | 55s | 01:40–02:35 |
| 05 — LeNet · Why three pipeline stages? | 65s | 02:35–03:40 |
| 06 — LeNet · Overlap layers and successive images | 55s | 03:40–04:35 |
| 07 — LeNet · Why K_PAR, and why 5 / 8 / 3? | 65s | 04:35–05:40 |
| 08 — LeNet · Why wide words wasted BRAM | 55s | 05:40–06:35 |
| 09 — LeNet · Line buffers feed sliding windows | 50s | 06:35–07:25 |
| 10 — LeNet · Two ideas that did not pay off | 55s | 07:25–08:20 |
| 11 — LeNet · The optimization journey | 60s | 08:20–09:20 |
| 12 — Audio · DS-CNN-S on Speech Commands | 55s | 09:20–10:15 |
| 13 — Audio · Depthwise + pointwise savings | 45s | 10:15–11:00 |
| 14 — Audio · Reuse within each pipeline stage | 60s | 11:00–12:00 |
| 15 — Transformers: avoid computing what is not needed | 55s | 12:00–12:55 |
| 16 — Then fix the physical implementation | 45s | 12:55–13:40 |
| 17 — Measured transformer outcome | 50s | 13:40–14:30 |
| 18 — What this project demonstrates | 30s | 14:30–15:00 |
| A1 — Accuracy: show the metric and its scope | 0s | Appendix / Q&A |
| A2 — Common interface, workload-specific engines | 0s | Appendix / Q&A |
| A3 — Dataset and evaluation details | 0s | Appendix / Q&A |
| A4 — What each kind of evidence proves | 0s | Appendix / Q&A |
| A5 — Reading and reproducing the numbers | 0s | Appendix / Q&A |

## 01 — From models to efficient RTL

**25 seconds · 00:00–00:25**

We support five workloads: an MLP on FashionMNIST, LeNet on MNIST, DS-CNN-S on Speech Commands, BERT on SST-2, and GPT on a TinyStories subset. They cover dense layers, two different convolution styles, and attention. Today we focus on how the model shapes led to our hardware choices, especially the LeNet and audio pipelines.

## 02 — Why these workloads?

**35 seconds · 00:25–01:00**

We chose this spread because the same multiply-accumulate operation can create very different bottlenecks. Starting with MACs and matrix multiplication gave us a reusable foundation. Complete models then exposed the harder problems: memory layout, waiting between layers, and timing. We measured those problems and changed the schedule or storage accordingly. The wrapper provides a common interface to five accelerators; it does not make all five use one physical array. Our objective is useful results per second within a resource budget.

## 03 — FP32 → INT8 is a numerical contract

**40 seconds · 01:00–01:40**

The numerical foundation is INT8 weights and activations with wider accumulation. We train or calibrate, export the quantized model, and build an integer reference that the RTL must match. Eight-bit operands use one quarter of the raw storage of FP32, but that is not a claim of four times smaller hardware. Accumulators, control, and memory allocation still matter. Rounding, shifts, saturation, and activation order must agree exactly. We evaluate predictive accuracy separately from the RTL's arithmetic correctness; the LeNet comparison on the next slide illustrates that distinction.

## 04 — LeNet · Model structure and quantization

**55 seconds · 01:40–02:35**

LeNet is our detailed convolution case study because it is small enough to trace end to end. A padded thirty-two by thirty-two digit passes through three five-by-five convolutions. The first two have six and sixteen channels and each is followed by ReLU and two-by-two max pooling. The third produces one hundred and twenty features, followed by dense layers of eighty-four and ten outputs. In the paired software evaluation, FP32 gives 98.88 percent and INT8 gives 98.87 percent: a loss of just 0.01 percentage points. The checkpoint exported for the hardware demo is different and scores 96.98 percent. We keep these results separate rather than assigning the higher software score to the deployed ROMs.

## 05 — LeNet · Why three pipeline stages?

**65 seconds · 02:35–03:40**

We group the work into three stages: the first convolution and pool, the second convolution and pool, and the third convolution plus both dense layers. At our selected configuration, stage one needs 4,175 cycles. Stage two needs about 4,111 with its inputs available, but it starts before stage one finishes; only 1,368 cycles remain afterward. The tail contributes 3,600 cycles, plus separate control overhead. Together that gives 9,148 cycles to the first image in the development runner; the submission counter reports one cycle more. Later results arrive every 4,176 cycles. Why stop at three stages? Splitting the already shorter tail cannot overcome the first stage's rate, and introduces more boundaries and buffering. Three image slots keep the stages supplied; slots and compute stages are different concepts.

## 06 — LeNet · Overlap layers and successive images

**55 seconds · 03:40–04:35**

There are two kinds of overlap. Within one image, Conv2 begins once enough pooled data is available, while Conv1 continues producing the rest. It does not wait for the complete image. Availability checks make sure it never reads data that has not been written yet. Across images, the three stages can process three different images at once. Separate slots keep their inputs and intermediate maps apart, and a slot is released when its result is accepted. The important idea is that we overlap useful work while preserving data ownership. The fine details of the first window are not needed for this presentation.

## 07 — LeNet · Why K_PAR, and why 5 / 8 / 3?

**65 seconds · 04:35–05:40**

Output parallelism alone was not enough. P gives more output channels at once, but Conv1 only has six channels. K_PAR instead handles more terms of each output's reduction. Our implementation chunks one kernel row at a time, so its issue count is five times the ceiling shown here. Five lanes already cover Conv1's five-term row. Raising Conv2 from five to eight brought its completion spacing down to the first-stage limit. We then reduced Conv3 to three terms per issue because its combined tail still fit below that limit. Two image slots could not hide the resulting longer residence time, so we used three. Reducing Conv3 again to two made the tail the bottleneck. The chosen 5/8/3 configuration balances rate, memory layout, and hardware cost rather than minimizing first-image latency.

## 08 — LeNet · Why wide words wasted BRAM

**55 seconds · 05:40–06:35**

The BRAM problem was not just the number of stored bytes. Larger parallelism makes each read word wider. Several physical BRAM blocks must then sit side by side to deliver that word in one clock. If the table is shallow, most rows in every block remain unused. We addressed this in three ways: put small wide tables in LUT memory, pack image slots, and narrow Conv3's reduction width where the pipeline had spare capacity. Conv3's weight storage fell from 14.5 to eleven tiles. We kept Conv2's bandwidth because its speed matters to the pipeline. In the earlier memory-policy sweep, 51.5 tiles became 21.5, allowing fifty-two copies to become eighty-seven. At the same clock and result interval, projected whole-chip throughput rises from 1.245 to 2.083 million images per second.

## 09 — LeNet · Line buffers feed sliding windows

**50 seconds · 06:35–07:25**

Neighboring five-by-five windows share twenty of their twenty-five positions. Re-reading all of those values for every output wastes memory traffic. Our front end reads the packed image in raster order, retains prior rows in line buffers, and exposes a five-by-five window to the MAC engine. During a horizontal advance, one new raster pixel enters; retained rows supply the other values in the new column. The same window also serves multiple output-channel groups. This is what makes K_PAR practical without demanding many random activation-memory ports. For the historical P8, K5 comparison, the schedule-derived packed-read count falls from 22,240 to 374 per image. The buffers add state and filling overhead, so fewer reads should not be presented as an identical cycle or energy reduction.

## 10 — LeNet · Two ideas that did not pay off

**55 seconds · 07:25–08:20**

We also measured ideas that sounded attractive but did not pay off. The tested systolic Conv2 added tile wavefront overhead, operand preparation, and collection into our existing output format. It was correct, but the result interval grew from 4,176 to 4,655 cycles. Its small area saving allowed one extra projected copy, which did not compensate: projected whole-chip throughput fell by 9.37 percent. We reverted that implementation. The sparse experiment skipped only chunks whose activation terms were all zero. Individual zero values were not enough to skip a chunk. On the tested random two-image fixture it saved no total cycles: dense and sparse both gave 10,322 first cycles and a 6,111-cycle gap. This rejects those implementations under those tests, not all systolic arrays or sparse networks.

## 11 — LeNet · The optimization journey

**60 seconds · 08:20–09:20**

Read the two graphs together. The teal bars show projected whole-chip throughput, while the amber line shows BRAM needed by one copy. Starting from the serial baseline, K parallelism cuts compute time but increases memory demand. Line buffers improve local reuse. The large throughput jump arrives when fused pooling and pipelining let successive images overlap. Next, packing and LUT mapping bring BRAM down from fifty-one and a half to twenty-one and a half tiles, allowing more copies to fit. The current trained design uses eighteen and a half tiles and projects 3.754 million images per second. Each throughput bar uses that revision's estimated clock and feasible copy count. These are resource bounds, not board measurements. Earlier fixtures are synthetic, and the early pipeline uses pair spacing as a proxy, so this is our design journey rather than a controlled cumulative speedup.

## 12 — Audio · DS-CNN-S on Speech Commands

**55 seconds · 09:20–10:15**

For audio we selected the published DS-CNN-S architecture from Hello Edge. It targets compact keyword spotting and gives us different operations to map into hardware. Speech Commands V1 provides ten command labels plus unknown and silence. Each one-second clip becomes a forty-nine by ten MFCC feature map. An initial rectangular convolution creates sixty-four channels, followed by four depthwise-separable blocks, global average pooling, and a twelve-class head. The local exported INT8 model scores 91.27 percent on 3,209 test clips. The 91.74-percent reference already uses fake-quantized activations, so it is not a pure FP32 baseline. We reproduce the topology, but our preprocessing and training choices differ; we do not claim the paper's 94.4-percent result as our own.

## 13 — Audio · Depthwise + pointwise savings

**45 seconds · 10:15–11:00**

Depthwise separable convolution factors two jobs. A normal three-by-three convolution from sixty-four channels to sixty-four channels needs 36,864 weights. Depthwise convolution first applies a separate spatial filter to each channel, requiring only 576 weights. Pointwise convolution then mixes channels using 4,096 weights. Together that is 4,672, about 7.9 times fewer. The direct MAC count has the same reduction at equal output size, but the achieved hardware speedup depends on the schedule and memory access. Notice that the feature map is still twenty-five by five by sixty-four. We save weights and arithmetic, while still needing storage and bandwidth for those intermediate activations.

## 14 — Audio · Reuse within each pipeline stage

**60 seconds · 11:00–12:00**

The audio pipeline has three independent engines. The middle engine runs two depthwise-separable blocks by reusing its MAC bank across their successive layers. The final engine does the same for the remaining blocks and classifier, with a separate pooling sum unit. Sharing is within each stage; the three stages retain separate banks so different clips can run concurrently. We also reuse the checked MAC RTL from LeNet, with term generators for rectangular, depthwise, and pointwise accesses. LeNet's existing line buffer does not support all these padding and stride patterns, so audio uses full-map handoffs and local ping-pong buffers. The current design takes 50,161 cycles for the first clip and 22,161 between results. Registered MAC reuse adds drain cycles compared with the earlier audio MAC. Its maintainability benefit is clear; matching FPGA area and timing benefits still need measurement.

## 15 — Transformers: avoid computing what is not needed

**55 seconds · 12:00–12:55**

The same idea of avoiding unnecessary work applies to the transformers. For BERT's final layer, the classifier needs only the CLS output, while keys and values still preserve the full context. In the paired demo that reduces total cycles by forty-four percent with the same outputs. GPT retains past keys and values so generation processes the new token instead of recomputing history. In this particular demo, cycles fall by 91.5 percent. That large ratio is against an uncached baseline that recomputes all thirty-two padded rows; it is not a universal cache speedup. Both experiments compare matching outputs within their own pair. These are small two-layer, width-sixty-four models, chosen to make full RTL experiments practical.

## 16 — Then fix the physical implementation

**45 seconds · 12:55–13:40**

After reducing unnecessary operations, we addressed the physical implementation. Balanced maximum trees and narrower multicycle division shortened the softmax critical path. Two reduction terms per cycle accelerated feed-forward layers. Layer normalization passes that do not overlap can reuse one unit. Packed activation storage, direct writes into the transposed key layout, and streamed attention scores remove copies and intermediate memories. These changes preserve the integer contract. The decision is based on cycles, resources, and timing together, just as in LeNet: faster arithmetic alone is not enough if memory or the critical path becomes worse.

## 17 — Measured transformer outcome

**50 seconds · 13:40–14:30**

The cumulative transformer results show both area and timing improvements. BERT LUT use falls by about sixty-one percent, while GPT falls by seventy-five percent. Complete-run cycle counts and DSP counts also fall. The early full-top designs missed the ten-nanosecond constraint badly; the current designs have positive synthesis slack, and separate routed checks pass at a hundred megahertz. These are implementation results, not board measurements. Also, this cumulative baseline already includes CLS and cache behavior, so we must not multiply the previous slide's ablation speedups into these improvements. The appendix retains the paired accuracy results and their evaluation scopes.

## 18 — What this project demonstrates

**30 seconds · 14:30–15:00**

Across five models, the lesson is to optimize the measured bottleneck. LeNet improved through overlap, balanced reduction widths, and more efficient memory allocation. Audio needed a different convolution mapping and sharing within independent pipeline stages. Transformers benefited from avoiding redundant work and simplifying storage and critical paths. We checked integer correctness throughout. The next validation steps are audio timing closure, stronger quantization evaluation, and physical board measurements.

## A1 — Accuracy: show the metric and its scope

**0 seconds · Appendix / Q&A**

This table needs careful reading. The first three rows are paired software evaluations, not full-dataset RTL simulations. A separate LeNet experiment reaches ninety-eight point eight-eight percent in floating point and ninety-eight point eight-seven after quantization. That is only a zero point zero-one percentage-point drop, but that experiment explicitly does not use the HDL memories. The deployed LeNet checkpoint instead scores ninety-six point nine-eight percent. BERT changes from seventy-seven point eight-seven to seventy-eight point five-six on the SST-2 development set; this small increase is an observed result, not evidence that quantization universally improves accuracy. GPT next-token accuracy falls by about five points on four thousand ninety-six targets, and the retained metric file does not establish a held-out split. Audio compares a model already using fake-quantized activations with its integer export, losing about zero point four-seven points. We have no verified MLP dataset accuracy. Also, the GPT evaluator applies softmax directly to raw integer logits, so its perplexity needs scale correction before comparison.

## A2 — Common interface, workload-specific engines

**0 seconds · Appendix / Q&A**

At the top level, Python handles preprocessing and prepares model memories. The host interface writes packed input words and selects a model. The wrapper contains five accelerator instances and routes control and results to the selected one. Sharing a source module does not mean that all five models execute on one physical compute array; these are distinct instantiated engines. Within each engine we reuse building blocks such as matrix multiplication, requantization, and packed memories. The default host bus is sixty-four bits, carrying eight input bytes, while transformer arithmetic has its own sixteen-lane parameter. For the CNNs, ready and valid signals let inputs and outputs proceed safely even when the host stalls. Result IDs preserve sample ordering.

## A3 — Dataset and evaluation details

**0 seconds · Appendix / Q&A**

Use this slide only if asked about dataset selection or evaluation. The datasets connect each architecture to a concrete task. Audio uses official validation and test file lists, with sampled unknown and silence classes and repository-specific preprocessing. We do not claim to reproduce the reference paper's accuracy. The GPT result is a limited software evaluation whose saved metadata does not identify a held-out split. Keep that limitation explicit. The MLP implementation and synthetic correctness evidence do not establish FashionMNIST classification accuracy.

## A4 — What each kind of evidence proves

**0 seconds · Appendix / Q&A**

The strongest demonstration compares every output, not only the winning class. The rehearsal reports all forty LeNet logits and all forty-eight audio logits matching the independent Python outputs. The transformer ablations also retain the checked outputs. Those are finite-input checks, so they do not replace dataset evaluation. Separately, cycle traces explain scheduling, and implementation reports support timing. Whole-device replication estimates require additional routing, bandwidth, and host-interface validation before becoming measured board throughput.

## A5 — Reading and reproducing the numbers

**0 seconds · Appendix / Q&A**

The Markdown draft links every numerical claim to a repository file. Some raw metrics and logs are ignored by Git and may not exist in another checkout. This presentation therefore includes a small evidence snapshot for the paired accuracy results and demo cycle counts. The deck does not rerun training, synthesis, or RTL benchmarks. It consolidates the recorded evidence and identifies revisions rather than treating all historical reports as the current design.
