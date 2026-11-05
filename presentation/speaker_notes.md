# Speaker notes — 15-minute rehearsal

22 timed slides, 900 seconds total. Appendix is outside the clock.
The script leaves room to point to diagrams and pause between ideas.


| Slide | Duration | Window |
|---|---:|---|
| 01 — From models to efficient RTL | 20s | 00:00–00:20 |
| 02 — Why these workloads? | 25s | 00:20–00:45 |
| 03 — FP32 → INT8 is a numerical contract | 25s | 00:45–01:10 |
| 04 — LeNet · Model structure and quantization | 40s | 01:10–01:50 |
| 05 — LeNet · Pipeline stages and layer overlap | 60s | 01:50–02:50 |
| 06 — LeNet · Line buffers feed sliding windows | 35s | 02:50–03:25 |
| 07 — LeNet · Why wide words wasted BRAM | 40s | 03:25–04:05 |
| 08 — LeNet · Parallel MAC computation | 75s | 04:05–05:20 |
| 09 — LeNet · Match lanes to each layer | 25s | 05:20–05:45 |
| 10 — LeNet · Two ideas that did not pay off | 30s | 05:45–06:15 |
| 11 — LeNet · The optimization journey | 35s | 06:15–06:50 |
| 12 — Audio · DS-CNN-S on Speech Commands | 35s | 06:50–07:25 |
| 13 — Audio · Depthwise + pointwise savings | 30s | 07:25–07:55 |
| 14 — Audio · Reuse within each pipeline stage | 35s | 07:55–08:30 |
| 15 — BERT and GPT: models and shared architecture | 40s | 08:30–09:10 |
| 16 — Share hardware when jobs do not overlap | 50s | 09:10–10:00 |
| 17 — Spend parallelism on the dominant computation | 50s | 10:00–10:50 |
| 18 — A few extra cycles can shorten the critical path | 50s | 10:50–11:40 |
| 19 — Remove intermediate storage and copying | 50s | 11:40–12:30 |
| 20 — Skip unnecessary work: CLS-only and KV cache | 70s | 12:30–13:40 |
| 21 — Results · Did the optimizations survive place and route? | 60s | 13:40–14:40 |
| 22 — What this project demonstrates | 20s | 14:40–15:00 |
| A1 — Accuracy: show the metric and its scope | 0s | Appendix / Q&A |
| A2 — Common interface, workload-specific engines | 0s | Appendix / Q&A |
| A3 — Dataset and evaluation details | 0s | Appendix / Q&A |
| A4 — What each kind of evidence proves | 0s | Appendix / Q&A |
| A5 — Reading and reproducing the numbers | 0s | Appendix / Q&A |

## 01 — From models to efficient RTL

**20 seconds · 00:00–00:20**

We support five workloads: FashionMNIST MLP, MNIST LeNet, Speech Commands DS-CNN-S, SST-2 BERT, and TinyStories GPT. Together they span dense layers, two convolution styles, and attention. I will focus on how those model shapes guided our hardware design.

## 02 — Why these workloads?

**25 seconds · 00:20–00:45**

We chose this spread because similar arithmetic creates different hardware bottlenecks. MACs and matrix multiplication gave us a reusable starting point. Complete models then exposed memory layout, interlayer waits, and timing limits. We measured each bottleneck and changed the schedule or storage. The five engines share a host interface; our objective is resource-constrained throughput.

## 03 — FP32 → INT8 is a numerical contract

**25 seconds · 00:45–01:10**

The datapaths use INT8 weights and activations with wider accumulation. We export quantized models and check RTL against an integer reference, including rounding, saturation, and activation order. INT8 operands take one quarter of FP32's raw storage; total hardware has other costs. Predictive accuracy and arithmetic correctness are separate checks, as the LeNet example shows.

## 04 — LeNet · Model structure and quantization

**40 seconds · 01:10–01:50**

LeNet is small enough to trace end to end. A padded digit passes through three five-by-five convolutions; the first two feed ReLU and max pooling. The third produces 120 features, then dense layers produce 84 and ten outputs. On ten thousand test digits, a paired software evaluation gives 98.88 percent FP32 and 98.87 percent INT8, a 0.01-point loss. That comparison is separate from the hardware demo checkpoint.

## 05 — LeNet · Pipeline stages and layer overlap

**60 seconds · 01:50–02:50**

LeNet has three physical pipeline stages. The first streams Conv1 through ReLU and Pool1, storing only pooled results in Pool1 RAM. The second does the same for Conv2 and Pool2; it starts reading Pool1 words as soon as they are committed, while Conv1 continues. In the first-image schedule, this hides about 2,743 cycles of Conv2 work, leaving 1,368 cycles after Stage 1 finishes. The 1,368 figure is the remaining portion, not the total work performed by Stage 2. The third stage runs Conv3, then FC1, then FC2 in sequence, using local buffers for their handoffs. The standalone service counts are 4,175, about 4,111, and 3,600 cycles. The shaded interval shows both layers running at once, with Conv2 starting before Conv1 finishes. The first stage sets the sustained rate, so splitting the shorter tail again would add storage without making results arrive faster. The hidden-work figure is approximate because Stage 2's data-ready service count comes from the schedule.

## 06 — LeNet · Line buffers feed sliding windows

**35 seconds · 02:50–03:25**

Follow the path across the top: prefetch packed RAM words into a FIFO, assemble the pixel channels, retain four prior rows, then feed the five-by-five window into parallel term selection and the MACs. Adjacent windows share twenty positions, so keeping this data nearby avoids repeated random reads. A horizontal step brings in one new pixel per row, and the window serves multiple output-channel groups. In the historical P8/K5 schedule, packed reads fell from 22,240 to 374 per image: about 59 times fewer. That is an access count, not measured energy.

## 07 — LeNet · Why wide words wasted BRAM

**40 seconds · 03:25–04:05**

BRAM was the bottleneck, so we checked utilization by memory instance. Conv2's biases held only 64 bytes but used four BRAM blocks. The mapping report explained why: two words deep, but 256 bits wide. Several blocks served each read, leaving most depth unused. Vivado explicitly flagged shallow memory and recommended distributed RAM. Moving biases and FC inputs saved sixteen and a half tiles, with a small LUT increase. Small-ROM mapping and slot packing brought BRAM to 21.5 and shifted the area limit to LUTs, with the same result interval. Later Conv3 narrowing and a third slot brought it to 18.5.

## 08 — LeNet · Parallel MAC computation

**75 seconds · 04:05–05:20**

Convolution maps to matrix multiplication: A holds image patches, B weights, and C outputs. P parallelizes output columns, but the original engine advanced only one reduction term per cycle. Conv1 has just six output channels versus 25 terms; Conv2 has sixteen channels versus 150 terms. Increasing P soon leaves lanes idle. K_PAR instead processes several A columns and matching B rows per issue. The patch matrix is conceptual; hardware streams its values. In the historical P8 comparison, K_PAR=1 took 59,510 cycles and K_PAR=5 took 15,033: a 3.96-times speedup. Both used counter-based addressing, before layer pipelining.


For layer-specific tuning: Here we tune parallelism rather than maximize it. Eight-eight-eight gives a result every 4,176 cycles: about 23,946 images per second per engine at the simulation clock of 100 megahertz. Conv1 only needs five terms per row, so five lanes still finish that row in one issue. Conv2 keeps eight, while Conv3 drops to three. With two image slots, the longer tail causes bubbles; a third slot restores the original result rate. Going down to two in Conv3 increases the gap to 4,581 cycles, dropping throughput to 21,829 images per second. We therefore choose five-eight-three: Conv3 weight BRAM falls from 14.5 to eleven tiles, while sustained rate is preserved.

## 09 — LeNet · Match lanes to each layer

**25 seconds · 05:20–05:45**

Output-lane width is separate from K_PAR. With global P8, Conv1 has six outputs, so two lanes are idle. We build six. FC2 has ten outputs: two five-lane groups finish in the same two issues as eight plus two. The schedule stays unchanged as arithmetic and weight words narrow. The measured resource result also includes fused pooling.

## 10 — LeNet · Two ideas that did not pay off

**30 seconds · 05:45–06:15**

Two ideas did not pay off. The systolic Conv2 tile added fill, drain, and collection work; projected whole-chip throughput fell 9.37 percent in the matched comparison. The sparse scheduler skipped only entirely zero chunks. In a two-image test, it had the same result spacing as dense execution, so there was no cycle gain. We did not synthesize that sparse variant; we cannot give its hardware-throughput change.

## 11 — LeNet · The optimization journey

**35 seconds · 06:15–06:50**

Read the graphs together: teal is projected whole-chip throughput; amber is BRAM per copy. K parallelism cuts compute time but raises memory demand. Line buffers improve reuse, then pooling and pipelining overlap successive images. Packing and LUT mapping reduce BRAM and permit more resource-feasible copies. The final trained design uses 18.5 BRAM tiles and projects 3.754 million images per second. These projections use each revision's estimated clock; they are not board measurements or a controlled ablation across the historical fixtures.

## 12 — Audio · DS-CNN-S on Speech Commands

**35 seconds · 06:50–07:25**

For audio we selected DS-CNN-S from the Hello Edge paper. Speech Commands supplies ten commands plus unknown and silence. Each clip becomes a 49-by-10 MFCC map. A rectangular convolution builds 64 channels, followed by four depthwise-separable blocks, global pooling, and a 12-class head. Our INT8 model scores 91.27 percent on 3,209 test clips. The 91.74-percent reference is already fake-quantized, so it is not a pure FP32 comparison.

## 13 — Audio · Depthwise + pointwise savings

**30 seconds · 07:25–07:55**

Depthwise separable convolution splits spatial filtering from channel mixing. A dense three-by-three, 64-to-64 layer needs 36,864 weights. Depthwise uses 576, then pointwise mixing uses 4,096: together 4,672, about 7.9 times fewer. Arithmetic falls too, but hardware speed still depends on schedule and memory access. The intermediate feature map remains 25 by 5 by 64, so activation storage is still important.

## 14 — Audio · Reuse within each pipeline stage

**35 seconds · 07:55–08:30**

Audio uses three independent engines, each with its own MAC bank. Within an engine, successive depthwise and pointwise layers reuse that bank and local buffers. Across engines, different clips overlap. We reuse checked LeNet MAC RTL with address generators for audio's different convolution shapes. Full-map handoffs handle its padding and stride patterns. The current run takes 50,161 cycles for the first clip and 22,161 between results. The registered MAC adds drain cycles; its physical area and timing benefits still need measurement.

## 15 — BERT and GPT: models and shared architecture

**40 seconds · 08:30–09:10**

Both models use two logical layers, width 64, four heads, and a 256-wide feed-forward network. BERT uses bidirectional attention for SST-2 sentiment; GPT uses causal attention for TinyStories generation. Their tokenizers give different vocabulary sizes. These compact models let us check synthesizable RTL, rather than target leading predictive accuracy. Next are selected optimization examples, grouped by design principle rather than implementation order. We finish with the combined resource, cycle and routed-timing results.

## 16 — Share hardware when jobs do not overlap

**50 seconds · 09:10–10:00**

The hierarchy showed three LayerNorm units, but the embedding pass, LN1 and LN2 never need them together. The schedule has five calls across two layers, all sequential. We put a selector before one shared LayerNorm unit: the same arithmetic circuits and registers serve each call, with the appropriate inputs and parameters. In before/after comparisons, BERT LUTs fell 28 percent and GPT LUTs 29 percent, with no cycle penalty. The report image is earlier evidence of duplication, not the before value in those measurements.

## 17 — Spend parallelism on the dominant computation

**50 seconds · 10:00–10:50**

Profiling showed the feed-forward network consumed 69 percent of BERT cycles and 57 percent of GPT cycles, although it used little area. So we process two adjacent reduction terms at once. The activations come from one packed read and the weights from two BRAM ports. The matched runs cut BERT cycles by 34.5 percent and GPT cycles by 28.2 percent for about 1.5 percent more LUTs, without changing the checked outputs.

## 18 — A few extra cycles can shorten the critical path

**50 seconds · 10:50–11:40**

After simpler paths were fixed, the softmax divider limited the clock. A single cycle had to do the full quotient. We reused a shorter six-step divider stage over four cycles, keeping exactly the same integer answer. In this milestone, BERT adds only 99 whole-run cycles, about a tenth of a percent, while the estimated critical period falls from 16.07 to 7.54 nanoseconds. The final design tunes this further to eight divider cycles. We will show final routed timing with the combined results.

If asked about this intermediate version: its separate out-of-context route met the 10 ns constraint with +0.982 ns BERT and +1.726 ns GPT setup slack. These belong to the earlier four-cycle divider, not the final design.

## 19 — Remove intermediate storage and copying

**50 seconds · 11:40–12:30**

The strongest storage example is direct score delivery. The old attention core wrote every score row into RAM, then read it back for softmax, even though nothing reused it. The new path streams the groups directly and starts normalization at the last group. In a matched comparison that removes 18 BRAM tiles per model and saves 603 BERT cycles. Direct K-transpose writes and a single packed X RAM apply the same principle elsewhere, removing a copy step and duplicate activation stores. FlightLLM motivates locality, but these numbers are ours and come from separate comparisons.

## 20 — Skip unnecessary work: CLS-only and KV cache

**70 seconds · 12:30–13:40**

Both models avoid producing rows that nobody consumes. BERT's classifier only reads CLS, so the final layer computes that output row alone. The earlier layer still processes every row, and the final layer retains all tokens' keys and values: CLS still attends to the full context. The paired builds save 44 percent of complete-run cycles with identical logits. GPT instead keeps past keys and values across generation steps and computes the new token's row. That saves 91.5 percent in this paired demo, with identical generated tokens. The baseline matters: our uncached mode recomputes all 32 padded rows each step. These are two paired comparisons, not additional multipliers on the cumulative results.

## 21 — Results · Did the optimizations survive place and route?

**60 seconds · 13:40–14:40**

Do those improvements survive physical implementation? The top table combines the cumulative results: BERT falls from about 98 thousand to 58 thousand cycles, and GPT from 72 thousand to 45 thousand. LUTs and DSPs also fall substantially. Both models save 62 BRAM tiles: BERT falls from 178 to 116, and GPT from 164.5 to 102.5. These are full-top benchmark counts and post-synthesis resources; the paired demos on the previous slide use different baselines and counters. Below are separate routed checks. Both models meet our 100 megahertz comparison target with roughly plus 2.5 nanoseconds setup slack, positive hold slack and no routing errors. Shared LayerNorm now limits timing: the normalization step for BERT and the variance calculation for GPT. This establishes internal timing closure, not board throughput.

## 22 — What this project demonstrates

**20 seconds · 14:40–15:00**

Across five models, the common method is to check correctness, measure the bottleneck, change the hardware, and recheck. LeNet benefited from overlap and better memory use; audio from its own mapping; transformers from less redundant work and storage. Next come audio timing closure and board validation.

## A1 — Accuracy: show the metric and its scope

**0 seconds · Appendix / Q&A**

This table needs careful reading. The first three rows are paired software evaluations, not full-dataset RTL simulations. A separate LeNet experiment reaches ninety-eight point eight-eight percent in floating point and ninety-eight point eight-seven after quantization. That is only a zero point zero-one percentage-point drop, but that experiment explicitly does not use the HDL memories. The deployed LeNet checkpoint instead scores ninety-six point nine-eight percent. BERT changes from seventy-seven point eight-seven to seventy-eight point five-six on the SST-2 development set; this small increase is an observed result, not evidence that quantization universally improves accuracy. GPT next-token accuracy falls by about five points on four thousand ninety-six targets, and the retained metric file does not establish a held-out split. Audio compares a model already using fake-quantized activations with its integer export, losing about zero point four-seven points. We have no verified MLP dataset accuracy. The retained GPT perplexity calculation lacks the integer-logit scale correction needed for comparison.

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
