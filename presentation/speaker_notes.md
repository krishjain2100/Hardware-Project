# Speaker notes — rehearsal

31 timed slides, 1,350 seconds (22:30) total.
The script leaves room to point to diagrams and pause between ideas.


| Slide | Duration | Window |
|---|---:|---|
| 01 — NPU Hardware Accelerator | 15s | 00:00–00:15 |
| 02 — From models to efficient RTL | 20s | 00:15–00:35 |
| 03 — INT8 · Store in INT8, accumulate in INT32 | 60s | 00:35–01:35 |
| 04 — INT8 · Does it work? FP32 vs INT8 | 40s | 01:35–02:15 |
| 05 — Matmul · One input, 16 MACs, 16 accumulators | 80s | 02:15–03:35 |
| 06 — MLP · FashionMNIST, 784 → 256 → 128 → 10 | 40s | 03:35–04:15 |
| 07 — MLP · Speedup from P lanes | 35s | 04:15–04:50 |
| 08 — LeNet · Model structure and quantization | 40s | 04:50–05:30 |
| 09 — LeNet · Pipeline stages and layer overlap | 60s | 05:30–06:30 |
| 10 — LeNet · Line buffers feed sliding windows | 35s | 06:30–07:05 |
| 11 — LeNet · Why wide words wasted BRAM | 40s | 07:05–07:45 |
| 12 — LeNet · Parallel MAC computation | 75s | 07:45–09:00 |
| 13 — LeNet · Match lanes to each layer | 25s | 09:00–09:25 |
| 14 — LeNet · Two ideas that did not pay off | 30s | 09:25–09:55 |
| 15 — LeNet · The optimization journey | 35s | 09:55–10:30 |
| 16 — Audio · DS-CNN-S on Speech Commands | 35s | 10:30–11:05 |
| 17 — Audio · Depthwise + pointwise savings | 30s | 11:05–11:35 |
| 18 — Audio · Reuse within each pipeline stage | 35s | 11:35–12:10 |
| 19 — LayerNorm | 75s | 12:10–13:25 |
| 20 — Softmax · Six steps in 17 cycles, with a max tree | 40s | 13:25–14:05 |
| 21 — Softmax · Scale, exp ROM and divider | 60s | 14:05–15:05 |
| 22 — On to Transformers | 10s | 15:05–15:15 |
| 23 — BERT and GPT: models and shared architecture | 65s | 15:15–16:20 |
| 24 — 1 · Share hardware when jobs do not overlap | 50s | 16:20–17:10 |
| 25 — 2 · Parallelize the dominant computation | 45s | 17:10–17:55 |
| 26 — 3 · Shorten the critical path | 45s | 17:55–18:40 |
| 27 — 4 · Remove intermediate storage and copying | 45s | 18:40–19:25 |
| 28 — 5 · Skip unnecessary work | 55s | 19:25–20:20 |
| 29 — Results · Did the optimizations survive place and route? | 55s | 20:20–21:15 |
| 30 — Unified top · One accelerator, five models | 60s | 21:15–22:15 |
| 31 — Contributions | 15s | 22:15–22:30 |

## 01 — NPU Hardware Accelerator

**15 seconds · 00:00–00:15**

Good morning. We are Arjav, Harit and Krish, and this is our NPU hardware accelerator for COL861: one INT8 FPGA design that runs five neural networks.

## 02 — From models to efficient RTL

**20 seconds · 00:15–00:35**

We support five workloads: FashionMNIST MLP, MNIST LeNet, Speech Commands DS-CNN-S, SST-2 BERT, and TinyStories GPT. Together they span dense layers, two convolution styles, and attention. I will focus on how those model shapes guided our hardware design.

## 03 — INT8 · Store in INT8, accumulate in INT32

**60 seconds · 00:35–01:35**

Our hardware works with two number sizes. Everything we store and pass between layers, the weights, the activations and the inputs, is 8-bit. That is four times smaller than floating point, so every model fits on chip, and 8-bit multipliers are tiny. Inside a layer, though, we add up hundreds of 8-bit products, and that sum quickly outgrows 8 and even 16 bits. So we accumulate in 32 bits and add the bias in 32 bits too. That leaves one problem: the next layer expects 8-bit inputs, so after every layer the 32-bit result must come back down to 8 bits. That is the job of post_proc. Think of it as rescaling. In the float model, the output would be multiplied by a small scale, for example about 0.0007 in the MLP's first layer. Hardware has no floating point, so offline we write that scale as an integer M divided by a power of two, 2 to the s; for that layer M is 24,809 and s is 25. In hardware this becomes one integer multiply by M, then a right shift by s, which is just a cheap division by 2 to the s. Before shifting we add half of 2 to the s, so the result rounds to the nearest integer instead of always rounding down; otherwise the error would build up layer after layer. Finally we clamp to the 8-bit range: anything above 127 becomes 127 instead of wrapping around to a negative number. When the layer has a ReLU, the clamp goes to zero to 127, so the ReLU comes for free. post_proc is pipelined over 16 lanes, so it converts 16 values every cycle and keeps up with the matmul engine. Only the last layer skips it: we keep its 32-bit logits, because we just need the largest one.

## 04 — INT8 · Does it work? FP32 vs INT8

**40 seconds · 01:35–02:15**

To check accuracy, we first made sure our INT8 Python model is bit-exact with the hardware: same integer logic, identical outputs. Then we compared it with the float model on the full test sets. In each figure, blue is float and orange is INT8. They look the same, and the mistakes are in the same places, like shirts confused with T-shirts. The green matrix compares the two models directly, and almost everything is on the diagonal. Only 11 of ten thousand images change for LeNet, 48 for the MLP, and 15 of 872 sentences for BERT. So INT8 costs well under half a percent of accuracy on these classifiers.

## 05 — Matmul · One input, 16 MACs, 16 accumulators

**80 seconds · 02:15–03:35**

Every layer in our accelerators is a matrix multiply, so we built one engine and reuse it everywhere: the MLP, LeNet and the transformers. Each cycle, it reads one activation from A and broadcasts it to 16 lanes. B is stored packed, so a single memory read gives the 16 weights of that row, one per lane. Each lane multiplies and adds into its own 32-bit accumulator. This is an output-stationary design: each lane owns one output, and its partial sum stays in that lane's accumulator for all K steps of the dot product, so partial sums never travel to memory and back. After K cycles, the 16 accumulators hold 16 finished outputs of C, which come out together. Then the engine moves to the next 16 columns, and then to the next row. The reads, the multiply and the accumulate are pipelined, so a new term enters every cycle. The cost is one multiplier per lane, so DSPs grow linearly with P. On the whole LeNet accelerator, the speedup is close to linear up to 8 lanes and flattens after 16, because small layers, with 6 to 10 outputs, cannot fill the lanes. Going from 16 to 32 gives under 5 percent for double the hardware, so P equals 16 is our sweet spot. Later, in the LeNet section, K_PAR adds a second kind of parallelism inside each lane.

## 06 — MLP · FashionMNIST, 784 → 256 → 128 → 10

**40 seconds · 03:35–04:15**

The MLP classifies FashionMNIST clothing images with three fully connected layers, all in INT8. Quantizing cost only 0.09 points of accuracy, and the hardware matches the INT8 model exactly. Each layer is one mlp_core: the matmul engine we just saw, followed by a bias, requantization and ReLU pipeline that overlaps with the next group's MACs. ReLU costs nothing, because requantization already clamps to zero to 127. h1 and h2 are the hidden-layer activations, the 256 outputs of FC1 and the 128 outputs of FC2. Each layer writes its outputs straight into one of these small on-chip RAMs, which is the next layer's input, and a small FSM starts the next layer when the previous one is done. The logits go through a running argmax, so the class is ready as soon as the last logit is written.

## 07 — MLP · Speedup from P lanes

**35 seconds · 04:15–04:50**

Each doubling of P halves the cycles, down to about 15 thousand cycles, or 0.15 milliseconds per image at 16 lanes. The reason is that an MLP uses every weight exactly once per image, so the time is just the number of weights divided by P. FC1 and FC2 have 256 and 128 outputs, so all the lanes stay busy; only FC3, with 10 outputs, leaves some idle, and it is 1 percent of the time. FC1 alone holds 200 thousand of the 235 thousand weights, so it takes 85 percent of the time.

## 08 — LeNet · Model structure and quantization

**40 seconds · 04:50–05:30**

LeNet is small enough to trace end to end. A padded digit passes through three five-by-five convolutions; the first two feed ReLU and max pooling. The third produces 120 features, then dense layers produce 84 and ten outputs. On ten thousand test digits, a paired software evaluation gives 98.88 percent FP32 and 98.87 percent INT8, a 0.01-point loss. That comparison is separate from the hardware demo checkpoint.

## 09 — LeNet · Pipeline stages and layer overlap

**60 seconds · 05:30–06:30**

First reveal: LeNet has three physical pipeline stages. The first streams Conv1 through ReLU and Pool1 into Pool1 RAM; the second streams Conv2 through ReLU and Pool2 into Pool2 RAM. The third runs Conv3, then FC1, then FC2 sequentially. Their standalone service counts are 4,175, about 4,111, and 3,600 cycles. Second reveal: highlight Stage 1 as the bottleneck because its standalone service count is the largest and sets the sustained rate. Third reveal: Conv2 starts reading Pool1 words as soon as they are committed, while Conv1 continues. The shaded timeline shows this overlap, hiding approximately 2,743 cycles of Conv2 work. The label beneath Stage 2 appears with this timeline: only 1,368 cycles remain after Stage 1 finishes. This is the exposed portion, not Stage 2's total work. The first stage sets the sustained rate, so splitting the shorter tail again would add storage without making results arrive faster. The hidden-work figure is approximate because Stage 2's data-ready service count comes from the schedule.

## 10 — LeNet · Line buffers feed sliding windows

**35 seconds · 06:30–07:05**

Follow the path across the top: prefetch packed RAM words into a FIFO, assemble the pixel channels, retain four prior rows, then feed the five-by-five window into parallel term selection and the MACs. Adjacent windows share twenty positions, so keeping this data nearby avoids repeated random reads. A horizontal step brings in one new pixel per row, and the window serves multiple output-channel groups. In the historical P8/K5 schedule, packed reads fell from 22,240 to 374 per image: about 59 times fewer. That is an access count, not measured energy.

## 11 — LeNet · Why wide words wasted BRAM

**40 seconds · 07:05–07:45**

BRAM was the bottleneck, so we checked utilization by memory instance. Conv2's biases held only 64 bytes but used four BRAM blocks. The mapping report explained why: two words deep, but 256 bits wide. Several blocks served each read, leaving most depth unused. Vivado explicitly flagged shallow memory and recommended distributed RAM. Moving biases and FC inputs saved sixteen and a half tiles, with a small LUT increase. Small-ROM mapping and slot packing brought BRAM to 21.5 and shifted the area limit to LUTs, with the same result interval. Later Conv3 narrowing and a third slot brought it to 18.5.

## 12 — LeNet · Parallel MAC computation

**75 seconds · 07:45–09:00**

First reveal: convolution maps to matrix multiplication: A holds image patches, B weights, and C outputs. Use the table and P arrow to show that P parallelizes output columns, but the original engine advanced only one reduction term per cycle. Conv1 has just six output channels versus 25 terms; Conv2 has sixteen channels versus 150 terms. Increasing P soon leaves lanes idle. Second reveal: K_PAR instead processes several A columns and matching B rows per issue. The patch matrix is conceptual; hardware streams its values. In the historical P8 comparison, K_PAR=1 took 59,510 cycles and K_PAR=5 took 15,033: a 3.96-times speedup. Both used counter-based addressing, before layer pipelining.


For layer-specific tuning: Here we tune parallelism rather than maximize it. Eight-eight-eight gives a result every 4,176 cycles: about 23,946 images per second per engine at the simulation clock of 100 megahertz. Conv1 only needs five terms per row, so five lanes still finish that row in one issue. Conv2 keeps eight, while Conv3 drops to three. With two image slots, the longer tail causes bubbles; a third slot restores the original result rate. Going down to two in Conv3 increases the gap to 4,581 cycles, dropping throughput to 21,829 images per second. We therefore choose five-eight-three: Conv3 weight BRAM falls from 14.5 to eleven tiles, while sustained rate is preserved.

## 13 — LeNet · Match lanes to each layer

**25 seconds · 09:00–09:25**

First reveal: output-lane width is separate from K_PAR. With global P8, Conv1 has six outputs, so two lanes are idle. FC2 has ten outputs, requiring one full eight-lane group and a second group with only two useful lanes. Second reveal: build six lanes for Conv1 and five for FC2. Conv1 still needs one group, and FC2 still needs two. The schedule stays unchanged as arithmetic and weight words narrow. The measured resource result also includes fused pooling.

## 14 — LeNet · Two ideas that did not pay off

**30 seconds · 09:25–09:55**

Two ideas did not pay off. The systolic Conv2 tile added fill, drain, and collection work; projected whole-chip throughput fell 9.37 percent in the matched comparison. The sparse scheduler skipped only entirely zero chunks. In a two-image test, it had the same result spacing as dense execution, so there was no cycle gain. We did not synthesize that sparse variant; we cannot give its hardware-throughput change.

## 15 — LeNet · The optimization journey

**35 seconds · 09:55–10:30**

Read the graphs together: teal is projected whole-chip throughput; amber is BRAM per copy. K parallelism cuts compute time but raises memory demand. Line buffers improve reuse, then pooling and pipelining overlap successive images. Packing and LUT mapping reduce BRAM and permit more resource-feasible copies. The final trained design uses 18.5 BRAM tiles and projects 3.754 million images per second. These projections use each revision's estimated clock; they are not board measurements or a controlled ablation across the historical fixtures.

## 16 — Audio · DS-CNN-S on Speech Commands

**35 seconds · 10:30–11:05**

For audio we selected DS-CNN-S from the Hello Edge paper. Speech Commands supplies ten commands plus unknown and silence. Each clip becomes a 49-by-10 MFCC map. A rectangular convolution builds 64 channels, followed by four depthwise-separable blocks, global pooling, and a 12-class head. Our INT8 model scores 91.27 percent on 3,209 test clips. The 91.74-percent reference is already fake-quantized, so it is not a pure FP32 comparison.

## 17 — Audio · Depthwise + pointwise savings

**30 seconds · 11:05–11:35**

Depthwise separable convolution splits spatial filtering from channel mixing. A dense three-by-three, 64-to-64 layer needs 36,864 weights. Depthwise uses 576, then pointwise mixing uses 4,096: together 4,672, about 7.9 times fewer. Arithmetic falls too, but hardware speed still depends on schedule and memory access. The intermediate feature map remains 25 by 5 by 64, so activation storage is still important.

## 18 — Audio · Reuse within each pipeline stage

**35 seconds · 11:35–12:10**

Reveals 1–3 introduce the engines one at a time: initial convolution; DW1/PW1 and DW2/PW2; then DW3/PW3, DW4/PW4 and FC after pooling. Reveal 4 shows that each engine has its own MAC bank. Within an engine, successive depthwise and pointwise layers reuse that bank and local buffers. Across engines, different clips overlap. We reuse checked LeNet MAC RTL with address generators for audio's different convolution shapes. Full-map handoffs handle its padding and stride patterns. Reveal 5: the current run takes 50,161 cycles for the first clip and 22,161 between results. The registered MAC adds drain cycles; its physical area and timing benefits still need measurement.

## 19 — LayerNorm

**75 seconds · 12:10–13:25**

LayerNorm takes each token's 64 values and rescales them to mean zero and variance one, then applies a learned scale and shift. Transformers add each block's output back onto its input, so without this the values drift layer by layer. For us it matters even more, because INT8 has only 256 levels: rows that grow saturate, and rows that shrink lose precision. In hardware the hard parts are the square root and the divide, and we have neither. The divide is by 64, which is just a shift, and one over root-variance comes from a 1,024-entry ROM. Variance can reach about 16 thousand, so for big variances we divide by 4 or 16 before the lookup and shift the answer back. Our hidden width is 64, so a token row has 64 values, and we give each value its own lane: all 64 are normalized at once, and a row takes about 10 cycles. At the start, BERT had three separate LayerNorm copies, and together they used 79 percent of its DSPs. With INT8 inputs, x minus mean always fits in 9 bits, so we cut the 32-bit multipliers to 9 bits: 61 percent fewer DSPs. The three copies also took about half the LUTs but never ran at the same time, so we kept one and shared it: 28 percent fewer LUTs, at zero extra cycles. We come back to that sharing in the transformer section. Every output is still bit-exact.

## 20 — Softmax · Six steps in 17 cycles, with a max tree

**40 seconds · 13:25–14:05**

Softmax turns each row of attention scores into probabilities, using an exponential and a division. Our context is 32 tokens, so each row compares one query with 32 keys and holds 32 scores. We give each score its own lane, so all 32 work in parallel: find the row maximum, subtract it, look up the exponential in a small ROM, add them up, and divide each lane by the sum. A row takes 17 cycles. Range analysis showed the divider only needs 23 by 13 bits, not 48 by 32, which alone halved the softmax LUTs. The first step, the maximum, started as a chain of 31 comparisons, the slowest path on the whole chip. As a tree it is only 5 comparisons deep. Ties go to the lower index, so the result is identical to the scan, and the clock doubled.

## 21 — Softmax · Scale, exp ROM and divider

**60 seconds · 14:05–15:05**

Q and K are INT8 with four fractional bits, so their dot product comes out 256 times too large. Attention also divides by root d_k, where d_k is the width of one attention head: our hidden width of 64 split over 4 heads gives 16, and the square root of 16 is 4. So the true logit is the raw dot product divided by 1,024. Shifting by 10 would give exactly that, but only as a whole number, and one step in the exponent is a factor of 2.7. So we shift by 7 and keep three fractional bits; the last factor of one eighth is built into the exponential ROM. Subtracting the row maximum does not change softmax, but makes every exponent e to the minus d, which is at most one, so nothing overflows. In this example the hardware gives 84, 31, 11 and 1, against 84.1, 31, 11.4 and 0.6 in float. The last step is the division that makes the probabilities: each lane divides its own exponential, e_j, by the sum of all 32. That division first did all 24 steps of long division in one cycle and limited the clock. Now each lane has a small stage that does three steps per cycle and reuses it for eight cycles, keeping the remainder in registers: 194 megahertz, with less logic, for seven extra cycles per row. Altogether, each softmax went from 29 thousand LUTs to under 7 thousand and stayed bit-exact. Classifiers skip softmax entirely: the largest logit is also the most probable class, so they only need an argmax.

## 22 — On to Transformers

**10 seconds · 15:05–15:15**

Now we move on to transformers: BERT and GPT. I will first recap the architecture, then explain what motivated our changes to the baseline, and finish with the measured results.

## 23 — BERT and GPT: models and shared architecture

**65 seconds · 15:15–16:20**

We started with a compact BERT for SST-2 sentiment classification. The dimensions were a practical starting point, not the outcome of a size sweep: two layers, width 64 and four heads. SST-2 gives us a binary task while still exercising the encoder. The aim was correct RTL with manageable simulation and synthesis. We then used the same building blocks for a small GPT on TinyStories. As a quick recap: embeddings enter multi-head attention, then residual plus normalization, the feed-forward network, and another residual plus normalization. BERT uses bidirectional attention and a CLS classifier; GPT uses causal masking and a next-token head. One physical block runs the two logical layers with different weights. The RTL is modular, so adding decoder layers can reuse the existing attention, FFN and normalization blocks. We would still need to extend the layer controller, layer indexing and per-layer storage, then verify the deeper configuration.

## 24 — 1 · Share hardware when jobs do not overlap

**50 seconds · 16:20–17:10**

The LUT count was higher than we expected for a small model. The hierarchy report revealed three separate LayerNorm units; the accompanying netlist analysis also traced variance logic into the parent hierarchy. Together, normalization was a major area cost. But these units never needed to run together. We replaced them with one unit and selected the input and parameters for each of five calls. LUTs fell by 28 percent for BERT and 29 percent for GPT. Removing duplicated registers also cut FFs by 16.9 and 16.4 percent, respectively. The matched cycle counts were exactly unchanged. The report image is an earlier snapshot. In a larger design, the same principle applies within a group of non-overlapping calls, rather than necessarily sharing globally.

## 25 — 2 · Parallelize the dominant computation

**45 seconds · 17:10–17:55**

Area was only one bottleneck. In the simulation waveforms, the FFN occupied long stretches of execution; the measured profile put it at 69 percent of BERT cycles and 57 percent of GPT cycles. That motivated spending a little more hardware there. As discussed in the CNN section, K_PAR processes multiple terms of a dot product in parallel. We brought that same idea into the transformer FFN: with K_PAR equal to two, each output lane accumulates two products per cycle. One packed activation read and two weight-memory ports feed the calculation. Complete-run cycles fall by 34.5 and 28.2 percent, for about 1.5 percent more LUTs and 0.6 percent more FFs. BRAM and DSP counts stay unchanged, and checked outputs match.

## 26 — 3 · Shorten the critical path

**45 seconds · 17:55–18:40**

Cycle profiling tells us where execution time goes; timing reports tell us what limits the clock. Here the softmax divide was the longest path. We kept the integer calculation exact but reused a shorter divider stage across four cycles. The same division work is spread across clock edges, so less logic must settle within one cycle. The estimated critical period falls from 16.074 to 7.537 ns, while the complete BERT run gains only 99 cycles. Retaining intermediate divider state raises FF usage by 6.6 percent. At a fixed clock this improves timing closure, not cycle count.

## 27 — 4 · Remove intermediate storage and copying

**45 seconds · 18:40–19:25**

Next we looked at movement that did no useful computation. Matmul wrote scores into RAM, then reread them for softmax. Direct delivery removes that intermediate store: softmax starts when the row is complete, and can overlap the next row’s score computation. This saves 18 BRAM tiles per model, plus 603 BERT cycles and 140 GPT cycles in the matched comparison. Direct K-transpose writes and shared packed activations apply the same idea elsewhere. The tradeoff is tighter producer-consumer coordination. These figures come from separate matched comparisons.

## 28 — 5 · Skip unnecessary work

**55 seconds · 19:25–20:20**

The last category uses what each model actually consumes. BERT’s classifier needs only CLS, so we compute only the final layer’s CLS output. Earlier layers still process every token, and final-layer keys and values retain the full context. The paired demo saves 44 percent of cycles with matching logits. GPT uses causal attention, so previous tokens’ keys and values remain reusable when a new token arrives. We cache them and compute the new row. Our demo saves 91.5 percent, but its uncached baseline recomputes all 32 padded rows each step. That percentage belongs to this comparison; it is not an additional gain to multiply into the final results.

## 29 — Results · Did the optimizations survive place and route?

**55 seconds · 20:20–21:15**

Finally, the cumulative comparison shows 40.4 percent fewer BERT cycles and 38.0 percent fewer GPT cycles, alongside the resource reductions in the table. FFs also fall by 37.7 percent for BERT and 33.0 percent for GPT. The post-synthesis resource budget projects up to 23 BERT copies or 24 GPT copies on the XCU250, each model alone. That is a resource ceiling before integration overhead, not a verified multi-copy implementation. We used 100 MHz as a common benchmark target across models and revisions. Our objective was to reduce resources and execution cycles while meeting that timing constraint. Separate routed checks pass setup and hold, with about plus 2.5 ns setup slack and no routing errors. Shared LayerNorm now limits timing. This is not the maximum clock: a separate GPT run targeting 6 ns reached a 6.052 ns timing estimate, missing by 0.052 ns. These are implementation results, not measured board throughput.

## 30 — Unified top · One accelerator, five models

**60 seconds · 21:15–22:15**

Instead of five separate designs, we built one accelerator with one interface. The host picks a model with model_sel, writes the input over a shared 8-lane INT8 bus, and pulses start. A small FSM routes the data to that engine, and an output mux returns the logits, the class or GPT's tokens, and a cycle count. All five models are bit-exact with our Python reference, and each finishes in under 0.6 milliseconds at 100 megahertz. Each engine runs at its best width: 8 lanes for the CNNs and MLP, 16 inside the transformers. The two CNNs are pipelined, so the next image goes in before the previous one is out, and results come back in order with an ID. And the transformers reuse one physical block for all their layers, with a KV cache for GPT.

## 31 — Contributions

**15 seconds · 22:15–22:30**

Finally, the split of work. Arjav built the matmul engine, the MLP, the INT8 hardware, LayerNorm, softmax and the unified top. Harit handled complete RTL implementation, architectural and performance optimizations, verification, and benchmarking for LeNet and AudioCNN. Krish built the transformers, BERT and GPT, and their optimizations. Thank you.
