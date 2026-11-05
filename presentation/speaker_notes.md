# Speaker notes — 15-minute rehearsal

22 timed slides, 900 seconds total. Appendix is outside the clock.
The script leaves room to point to diagrams and pause between ideas.


| Slide | Duration | Window |
|---|---:|---|
| 01 — From models to efficient RTL | 25s | 00:00–00:25 |
| 02 — Why these workloads? | 35s | 00:25–01:00 |
| 03 — FP32 → INT8 is a numerical contract | 40s | 01:00–01:40 |
| 04 — LeNet · Model structure and quantization | 50s | 01:40–02:30 |
| 05 — LeNet · Why three pipeline stages? | 55s | 02:30–03:25 |
| 06 — LeNet · Overlap layers and successive images | 45s | 03:25–04:10 |
| 07 — Matmul · Why LeNet needed K_PAR | 40s | 04:10–04:50 |
| 08 — LeNet · Why wide words wasted BRAM | 50s | 04:50–05:40 |
| 09 — LeNet · Line buffers feed sliding windows | 50s | 05:40–06:30 |
| 10 — LeNet · Tuning K_PAR to 5 / 8 / 3 | 45s | 06:30–07:15 |
| 11 — LeNet · Match lanes to each layer | 30s | 07:15–07:45 |
| 12 — LeNet · Two ideas that did not pay off | 50s | 07:45–08:35 |
| 13 — LeNet · The optimization journey | 45s | 08:35–09:20 |
| 14 — Audio · DS-CNN-S on Speech Commands | 55s | 09:20–10:15 |
| 15 — Audio · Depthwise + pointwise savings | 45s | 10:15–11:00 |
| 16 — Audio · Reuse within each pipeline stage | 60s | 11:00–12:00 |
| 17 — BERT and GPT: models and shared architecture | 40s | 12:00–12:40 |
| 18 — BERT: the critical path kept moving | 35s | 12:40–13:15 |
| 19 — BERT: one LayerNorm for three jobs | 35s | 13:15–13:50 |
| 20 — Transformers: avoid computing what is not needed | 25s | 13:50–14:15 |
| 21 — Transformer gains after place and route | 25s | 14:15–14:40 |
| 22 — What this project demonstrates | 20s | 14:40–15:00 |
| A1 — Accuracy: show the metric and its scope | 0s | Appendix / Q&A |
| A2 — Common interface, workload-specific engines | 0s | Appendix / Q&A |
| A3 — Dataset and evaluation details | 0s | Appendix / Q&A |
| A4 — What each kind of evidence proves | 0s | Appendix / Q&A |
| A5 — Reading and reproducing the numbers | 0s | Appendix / Q&A |

## 01 — From models to efficient RTL

**25 seconds · 00:00–00:25**

We support five workloads: an MLP on FashionMNIST, LeNet on MNIST, DS-CNN-S on Speech Commands, BERT on SST-2, and GPT on TinyStories. They cover dense layers, two different convolution styles, and attention. Today we focus on how the model shapes led to our hardware choices, especially the LeNet and audio pipelines.

## 02 — Why these workloads?

**35 seconds · 00:25–01:00**

We chose this spread because the same multiply-accumulate operation can create very different bottlenecks. Starting with MACs and matrix multiplication gave us a reusable foundation. Complete models then exposed the harder problems: memory layout, waiting between layers, and timing. We measured those problems and changed the schedule or storage accordingly. The wrapper provides a common interface to five accelerators; it does not make all five use one physical array. Our objective is useful results per second within a resource budget.

## 03 — FP32 → INT8 is a numerical contract

**40 seconds · 01:00–01:40**

The numerical foundation is INT8 weights and activations with wider accumulation. We train or calibrate, export the quantized model, and build an integer reference that the RTL must match. Eight-bit operands use one quarter of the raw storage of FP32, but that is not a claim of four times smaller hardware. Accumulators, control, and memory allocation still matter. Rounding, shifts, saturation, and activation order must agree exactly. We evaluate predictive accuracy separately from the RTL's arithmetic correctness; the LeNet comparison on the next slide illustrates that distinction.

## 04 — LeNet · Model structure and quantization

**50 seconds · 01:40–02:30**

LeNet is our detailed convolution case study because it is small enough to trace end to end. A padded thirty-two by thirty-two digit passes through three five-by-five convolutions. The first two have six and sixteen channels and each is followed by ReLU and two-by-two max pooling. The third produces one hundred and twenty features, followed by dense layers of eighty-four and ten outputs. In the paired software evaluation on ten thousand test digits, FP32 gives 98.88 percent and INT8 gives 98.87 percent: a loss of just 0.01 percentage points. This paired test measures quantization's accuracy effect; it is separate from the hardware demo checkpoint.

## 05 — LeNet · Why three pipeline stages?

**55 seconds · 02:30–03:25**

Conv1 outputs stream through post-processing, ReLU, and Pool1; we store the pooled map in a per-image Pool1 slot, not a full Conv1 feature map. Conv2 similarly streams into Pool2 RAM and can read Pool1 words as they become committed, before Stage 1 finishes. Stage 3 waits for Pool2 to drain. Then Conv3 finishes before FC1 starts, and FC1 finishes before FC2 starts; their local input buffers hold the intermediate values. These three operations are one sequential tail, not three concurrent stages. The standalone stage costs are 4,175, about 4,111, and 3,600 cycles. The first result takes 9,148 cycles; later results arrive every 4,176. Stage 1 limits the steady rate, so splitting the shorter tail further would not improve it.

## 06 — LeNet · Overlap layers and successive images

**45 seconds · 03:25–04:10**

There are two kinds of overlap. Within one image, Conv2 starts as pooled data arrives, rather than waiting for Conv1 to finish. About 2,743 of its standalone cycles are hidden behind the first stage in our selected configuration; that value is derived from the schedule and measured exposed time. Availability checks prevent unwritten reads. Across images, the three stages work on three different digits at once, with separate slots protecting their maps. This gives a 4,176-cycle result interval while preserving data ownership.

## 07 — Matmul · Why LeNet needed K_PAR

**40 seconds · 04:10–04:50**

Every convolution is logically a matrix multiply: A contains streamed image patches, B the weights, and C the outputs. For one A term, P reads several weights across a B row and updates P output columns. The original engine still advanced only one reduction term per cycle. Conv1 has six output channels but twenty-five dot-product terms; Conv2 has sixteen output channels but one hundred fifty terms. More P quickly runs out of useful columns in these front layers. K_PAR instead reads several A columns and their matching B rows per issue. Conv3 has more output channels, but it was not the front-stage bottleneck. The patch matrix in this drawing is conceptual; our hardware streams those values.

## 08 — LeNet · Why wide words wasted BRAM

**50 seconds · 04:50–05:40**

The BRAM problem was not just the number of stored bytes. At P eight and K eight, one weight read can be 512 bits wide. The drawing splits that logical word across eight illustrative 64-bit BRAM ports. If the table is shallow, most depth in every tile is wasted. We put small wide tables in LUT memory, packed image slots, and selected K parallelism of five, eight, and three for Conv1, Conv2, and Conv3. Narrowing Conv3 from eight to three cut its weight storage from 14.5 to eleven tiles. With three image slots, the 4,176-cycle result interval remained intact. The separate matched memory-policy sweep reduced total BRAM from 51.5 to 21.5 tiles; the final trained design uses 18.5.

## 09 — LeNet · Line buffers feed sliding windows

**50 seconds · 05:40–06:30**

Neighboring five-by-five windows share twenty of their twenty-five positions. Re-reading all of those values for every output wastes memory traffic. Our front end reads the packed image in raster order, retains prior rows in line buffers, and exposes a five-by-five window to the MAC engine. During a horizontal advance, one new raster pixel enters; retained rows supply the other values in the new column. The same window also serves multiple output-channel groups. This makes K_PAR practical without demanding many random activation-memory ports. In the historical P8, K5 schedule, packed reads fell from 22,240 to 374 per image: about 59 times fewer. These are access counts, not a direct cycle or energy saving.

## 10 — LeNet · Tuning K_PAR to 5 / 8 / 3

**45 seconds · 06:30–07:15**

The old engine accumulated one product per cycle in each P output lane. K_PAR makes five products per lane in parallel, sums them through a registered tree, then updates the accumulator. In the matched P8 test, K one took 59,510 cycles and K five took 15,033: 3.96 times faster. Both used counter-based addresses; that earlier address change alone saved no cycles. This comparison predates the three-stage layer pipeline, though the K five sum tree has its own register. We then tuned Conv1, Conv2, and Conv3 to K five, eight, and three. With three image slots, the later design gives a 4,176-cycle result gap.

## 11 — LeNet · Match lanes to each layer

**30 seconds · 07:15–07:45**

Output-lane width is separate from K_PAR. At global P eight, Conv1 has six outputs, so two lanes sit idle; we build six instead. FC2 has ten outputs: eight-lane groups issue eight then two, wasting six lanes in the second group. Two five-lane groups still finish in two issues. The cycle schedule is unchanged while MACs and weight words narrow. The measured resource saving also includes fused pooling, so it is a combined result.

## 12 — LeNet · Two ideas that did not pay off

**50 seconds · 07:45–08:35**

We tested two attractive ideas and reverted both. The systolic Conv2 tile added wavefront fill and drain, operand preparation, and output collection. Its small area saving did not offset the slower interval: projected whole-chip throughput fell by 9.37 percent in the matched comparison. The sparse scheduler could skip only chunks whose terms were all zero. In its two-image simulation, dense and sparse had equal first-result cycles and completion spacing, so it gave no cycle gain. We did not synthesize that sparse variant, so we cannot claim a chip-throughput percentage or a measured drop for it. These tests reject our implementations, not every systolic or sparse design.

## 13 — LeNet · The optimization journey

**45 seconds · 08:35–09:20**

Read the two graphs together. The teal bars show projected whole-chip throughput, while the amber line shows BRAM needed by one copy. Starting from the serial baseline, K parallelism cuts compute time but increases memory demand. Line buffers improve local reuse. The large throughput jump arrives when fused pooling and pipelining let successive images overlap. Next, packing and LUT mapping bring BRAM down from fifty-one and a half to twenty-one and a half tiles, allowing more copies to fit. The current trained design uses eighteen and a half tiles and projects 3.754 million images per second. Each throughput bar uses that revision's estimated clock and feasible copy count. These are resource bounds, not board measurements. Earlier fixtures are synthetic, and the early pipeline uses pair spacing as a proxy, so this is our design journey rather than a controlled cumulative speedup.

## 14 — Audio · DS-CNN-S on Speech Commands

**55 seconds · 09:20–10:15**

For audio we selected the published DS-CNN-S architecture from Hello Edge. It targets compact keyword spotting and gives us different operations to map into hardware. Speech Commands V1 provides ten command labels plus unknown and silence. Each one-second clip becomes a forty-nine by ten MFCC feature map. An initial rectangular convolution creates sixty-four channels, followed by four depthwise-separable blocks, global average pooling, and a twelve-class head. The local exported INT8 model scores 91.27 percent on 3,209 test clips. The 91.74-percent reference already uses fake-quantized activations, so it is not a pure FP32 baseline. We reproduce the topology, but our preprocessing and training choices differ; we do not claim the paper's 94.4-percent result as our own.

## 15 — Audio · Depthwise + pointwise savings

**45 seconds · 10:15–11:00**

Depthwise separable convolution factors two jobs. A normal three-by-three convolution from sixty-four channels to sixty-four channels needs 36,864 weights. Depthwise convolution first applies a separate spatial filter to each channel, requiring only 576 weights. Pointwise convolution then mixes channels using 4,096 weights. Together that is 4,672, about 7.9 times fewer. The direct MAC count has the same reduction at equal output size, but the achieved hardware speedup depends on the schedule and memory access. Notice that the feature map is still twenty-five by five by sixty-four. We save weights and arithmetic, while still needing storage and bandwidth for those intermediate activations.

## 16 — Audio · Reuse within each pipeline stage

**60 seconds · 11:00–12:00**

The audio pipeline has three independent engines. The middle engine runs two depthwise-separable blocks by reusing its MAC bank across their successive layers. The final engine does the same for the remaining blocks and classifier, with a separate pooling sum unit. Sharing is within each stage; the three stages retain separate banks so different clips can run concurrently. We also reuse the checked MAC RTL from LeNet, with term generators for rectangular, depthwise, and pointwise accesses. LeNet's existing line buffer does not support all these padding and stride patterns, so audio uses full-map handoffs and local ping-pong buffers. The current design takes 50,161 cycles for the first clip and 22,161 between results. Registered MAC reuse adds drain cycles compared with the earlier audio MAC. Its maintainability benefit is clear; matching FPGA area and timing benefits still need measurement.

## 17 — BERT and GPT: models and shared architecture

**40 seconds · 12:00–12:40**

BERT and GPT share two logical layers, width 64, four heads and a 256-wide feed-forward network. BERT uses SST-2 and bidirectional attention for sentiment; GPT uses TinyStories and causal attention for next-token prediction. Their vocabularies reflect different trained tokenizers. The orange bypasses carry a sublayer's input to the addition after attention or the FFN; the block still executes. Compact dimensions prioritize correct RTL that synthesizes in Vivado; inference accuracy is not the target. Next, see what synthesis revealed about BERT timing.

## 18 — BERT: the critical path kept moving

**35 seconds · 12:40–13:15**

Ten nanoseconds is our common comparison constraint, not a standard clock we must use. Initially the serial softmax maximum missed it by 24.64 nanoseconds. Reduction-tree work exposed the classifier sum; serializing that exposed a one-cycle divider. We replaced it with a restoring divider that reuses eight bit-steps over three clocks. This added just 66 cycles, improved slack by 6.3 nanoseconds, and cut LUTs 12 percent. The next slide targets area.

## 19 — BERT: one LayerNorm for three jobs

**35 seconds · 13:15–13:50**

The report is a hierarchy list: u-ln, u-ln-one, and u-ln-two are separate physical units. The image itself is not the before-and-after comparison. The schedule shows their jobs never overlap, so one selected LayerNorm can handle all three. In the matched revision, LUTs fell from 109,922 to 79,191, DSPs from 640 to 512, and cycles stayed at 64,060. That is a large area saving with no runtime penalty.

## 20 — Transformers: avoid computing what is not needed

**25 seconds · 13:50–14:15**

BERT's final layer needs only the CLS output, but its attention still uses every token's keys and values. The paired demo cuts cycles by forty-four percent. GPT caches prior keys and values and processes the next token; this particular demo cuts cycles by ninety-one point five percent. Its uncached comparison recomputes all thirty-two padded rows. Both pairs preserve checked outputs.

## 21 — Transformer gains after place and route

**25 seconds · 14:15–14:40**

Our goal was higher throughput within FPGA resources, preserving outputs. Area limits copies; cycles and clock set each copy's rate. Ten nanoseconds was a shared comparison constraint, not the clock ceiling. After routing, both critical paths are about 7.5 nanoseconds in this run. The RTL also cut area and cycles. These are implementation results, not board measurements.

## 22 — What this project demonstrates

**20 seconds · 14:40–15:00**

Across five models, the common method is to check correctness, measure the bottleneck, change the hardware, and recheck. LeNet benefited from overlap and better memory use; audio from its own mapping; transformers from less redundant work and storage. Next come audio timing closure and board validation.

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
