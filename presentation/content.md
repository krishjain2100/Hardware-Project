# From models to efficient RTL — presentation draft 4

**Format:** editable Beamer, 16:9, static PDF. **Talk:** 18 main slides, exactly 15:00 planned; five backup slides outside the clock.

Revision: all models and datasets appear on slide 1; LeNet occupies slides 4–11 in the requested eight-part order; AudioCNN occupies slides 12–14. Timings reserve 7:40 for LeNet, 2:40 for audio, 1:40 for the opening / quantization, 2:30 for transformers and 0:30 for the closing. No live demo or separate Q&A is included.

The Markdown holds slide content, notes, and evidence. Update visible content in `slides.tex` too; `prepare_notes.py` regenerates notes only. Historical milestones, controlled comparisons, predictive accuracy and RTL correctness are explicitly distinguished.

Revision 3 removes source footers, course/section footers and visible section counters. Sources stay under Evidence. Model descriptions use editable tensor and operation diagrams.

## 01 — From models to efficient RTL
Duration: 25 seconds | Window: 00:00–00:25

### On slide
| Model | Dataset | Task |
|---|---|---|
| MLP | FashionMNIST | Clothing classification |
| LeNet | MNIST | Handwritten digits |
| DS-CNN-S / AudioCNN | Speech Commands V1 | 10 commands + unknown + silence |
| Small BERT | SST-2 | Sentiment classification |
| Small GPT | TinyStories subset | Next-token prediction |
- Hand-written SystemVerilog; INT8 inference; FPGA design.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
We support five workloads: an MLP on FashionMNIST, LeNet on MNIST, DS-CNN-S on Speech Commands, BERT on SST-2, and GPT on a TinyStories subset. They cover dense layers, two different convolution styles, and attention. Today we focus on how the model shapes led to our hardware choices, especially the LeNet and audio pipelines.

### Evidence
- `../system_verilog/WRAPPER_README.md`
- `../system_verilog/AUDIO_README.md`
- `../submission/01_MLP_FashionMNIST/README.md`

## 02 — Why these workloads?
Duration: 35 seconds | Window: 00:25–01:00

### On slide
- MLP exposes weight movement; CNNs expose local reuse and stage balance; transformers expose attention and token history.
- Build MAC → matmul → complete models → profile / synthesize → fix bottlenecks.
- Goal: useful results per second within available hardware.
- Common host interface, five instantiated accelerators.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
We chose this spread because the same multiply-accumulate operation can create very different bottlenecks. Starting with MACs and matrix multiplication gave us a reusable foundation. Complete models then exposed the harder problems: memory layout, waiting between layers, and timing. We measured those problems and changed the schedule or storage accordingly. The wrapper provides a common interface to five accelerators; it does not make all five use one physical array. Our objective is useful results per second within a resource budget.

### Evidence
- `../README.md`
- `../Lenet_Optimizations.md`
- `../Transformer_Optimizations.md`

## 03 — FP32 → INT8 is a numerical contract
Duration: 40 seconds | Window: 01:00–01:40

### On slide
- Train / calibrate → quantize and export → integer reference → RTL.
- INT8 operands × INT8 operands → INT32 accumulation + bias.
- Requantize: scale, round, shift, saturate; then the layer's activation.
- 4× smaller operand payload than FP32; not a measured 4× total-area saving.
- CNN training uses quantization-aware operations; transformer export uses fixed-point scales.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
The numerical foundation is INT8 weights and activations with wider accumulation. We train or calibrate, export the quantized model, and build an integer reference that the RTL must match. Eight-bit operands use one quarter of the raw storage of FP32, but that is not a claim of four times smaller hardware. Accumulators, control, and memory allocation still matter. Rounding, shifts, saturation, and activation order must agree exactly. We evaluate predictive accuracy separately from the RTL's arithmetic correctness; the LeNet comparison on the next slide illustrates that distinction.

### Evidence
- `../system_verilog/python/weight_gen/train_weights.py`
- `../system_verilog/python/weight_gen/train_audio_weights.py`
- `../system_verilog/python/weight_gen/train_bert.py`
- `../system_verilog/python/weight_gen/train_tinystories.py`

## 04 — LeNet · Model structure and quantization
Duration: 55 seconds | Window: 01:40–02:35

### On slide
- MNIST: 60,000 training / 10,000 test digits; 28×28 input padded to 32×32.
- Conv1: 5×5, 6 channels → 28×28×6 → ReLU → 2×2 max pool → 14×14×6.
- Conv2: 5×5, 16 channels → 10×10×16 → ReLU → pool → 5×5×16.
- Conv3: 5×5, 120 channels → 1×1×120 → ReLU → FC 120→84 → ReLU → FC 84→10.
- Paired software accuracy: FP32 98.88%, INT8 98.87%, −0.01 percentage points, n=10,000.
- Separate deployed INT8 checkpoint: 96.98% (9,698/10,000).

### Visual
A digit image feeds drawn stacks of feature maps whose spatial sizes shrink through convolution and pooling. Channel dimensions are labelled; a neuron-and-connection diagram represents the dense layers. Depth is schematic, not one drawn sheet per channel.

### Speaker notes
LeNet is our detailed convolution case study because it is small enough to trace end to end. A padded thirty-two by thirty-two digit passes through three five-by-five convolutions. The first two have six and sixteen channels and each is followed by ReLU and two-by-two max pooling. The third produces one hundred and twenty features, followed by dense layers of eighty-four and ten outputs. In the paired software evaluation, FP32 gives 98.88 percent and INT8 gives 98.87 percent: a loss of just 0.01 percentage points. The checkpoint exported for the hardware demo is different and scores 96.98 percent. We keep these results separate rather than assigning the higher software score to the deployed ROMs.

### Evidence
- `../Lenet_Optimizations.md` — Scope
- `../system_verilog/results/analysis/lenet/run/metrics.json`
- `../system_verilog/results/analysis/lenet/python/train_and_compare_lenet.py`
- `../system_verilog/mem/lenet/trained/p8_k5_8_3/metrics.json`

## 05 — LeNet · Why three pipeline stages?
Duration: 65 seconds | Window: 02:35–03:40

### On slide
| Pipeline stage | Cycles and interpretation |
|---|---|
| 1: Conv1 + ReLU + Pool1 | 4,175 cycles |
| 2: Conv2 + ReLU + Pool2 | Approximately 4,111 with inputs ready; measured 1,368 cycles remain after Stage 1 |
| 3: Conv3 → FC1 → FC2 | 2,088 + 1,332 + 180 = 3,600, excluding control |
- First image: 4,175 + 1,368 + 3,600 + 5 control = 9,148 cycles (development); submission counter gives 9,149.
- Later images: 4,176 cycles/image with three resident slots; at a reference 100 MHz, 91.48 µs first and 41.76 µs between results.
- Extra boundaries in the shorter tail would add buffering / control without removing the Stage 1 bottleneck.
- This is a balance argument for this configuration, not a measured sweep of every possible stage partition.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
We group the work into three stages: the first convolution and pool, the second convolution and pool, and the third convolution plus both dense layers. At our selected configuration, stage one needs 4,175 cycles. Stage two needs about 4,111 with its inputs available, but it starts before stage one finishes; only 1,368 cycles remain afterward. The tail contributes 3,600 cycles, plus separate control overhead. Together that gives 9,148 cycles to the first image in the development runner; the submission counter reports one cycle more. Later results arrive every 4,176 cycles. Why stop at three stages? Splitting the already shorter tail cannot overcome the first stage's rate, and introduces more boundaries and buffering. Three image slots keep the stages supplied; slots and compute stages are different concepts.

### Evidence
- `../system_verilog/README_LENET_STREAMING.md` — First-image stage accounting and continuous-stream checks
- `../system_verilog/LENET_BENCHMARK.md` — Priority 3 cycle model
- Derived Stage 2 no-producer-stall estimate: 100×2×5×ceil(30/8) + 61 fill + 36 wrap + 13 = 4,110 convolution cycles; approximately one fused-pool drain cycle gives 4,111. This is not its measured busy interval while waiting for Pool1.
- `../demo lenet audiocnn.md` — submission timing

## 06 — LeNet · Overlap layers and successive images
Duration: 55 seconds | Window: 03:40–04:35

### On slide
- Conv2 starts as soon as enough pooled data is ready, while Conv1 continues producing the rest.
- Availability checks prevent reading unwritten data.
- Across images: Stage 1 processes C while Stage 2 processes B and Stage 3 processes A.
- Separate image slots protect intermediate maps until result acceptance.
- Schematic overlap; complete pooled-map capacity is still retained per slot.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
There are two kinds of overlap. Within one image, Conv2 begins once enough pooled data is available, while Conv1 continues producing the rest. It does not wait for the complete image. Availability checks make sure it never reads data that has not been written yet. Across images, the three stages can process three different images at once. Separate slots keep their inputs and intermediate maps apart, and a slot is released when its result is accepted. The important idea is that we overlap useful work while preserving data ownership. The fine details of the first window are not needed for this presentation.

### Evidence
- `../system_verilog/README_LENET_STREAMING.md` — Architecture and interface
- `../demo lenet audiocnn.md` — “MAC issue starts around 60 words, not 70—why?” and slot lifetime

## 07 — LeNet · Why K_PAR, and why 5 / 8 / 3?
Duration: 65 seconds | Window: 04:35–05:40

### On slide
- P parallelizes output channels; K_PAR parallelizes the kernel/channel reduction.
- Conv1 has only six output channels, so widening P saturates quickly.
- Actual row-chunk schedule: issues/output-channel group = 5×ceil(5×input_channels/K_PAR). Partial final chunks are zero padded; chunks do not cross kernel rows.
| C1/C2/C3 K_PAR | Slots | Completion gap | Interpretation |
|---|---:|---:|---|
| 5/5/5 | 2 | 6,111 | Conv2 bottleneck, historical pair |
| 5/8/5 | 2 | 4,175 | Conv2 widened; Conv1 limit, historical pair |
| 8/8/8 | 2 | 4,176 | Continuous stream; no better steady rate |
| 5/8/3 | 2 | 4,176–5,230 | Tail residency causes alternating delays |
| 5/8/3 | 3 | 4,176 | Selected configuration |
| 5/8/2 | 3 | 4,581 | Tail now limits throughput |
- K1=5 finishes a five-term kernel row in one issue; K2=8 balances Conv2; K3=3 keeps the combined tail below the bottleneck.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
Output parallelism alone was not enough. P gives more output channels at once, but Conv1 only has six channels. K_PAR instead handles more terms of each output's reduction. Our implementation chunks one kernel row at a time, so its issue count is five times the ceiling shown here. Five lanes already cover Conv1's five-term row. Raising Conv2 from five to eight brought its completion spacing down to the first-stage limit. We then reduced Conv3 to three terms per issue because its combined tail still fit below that limit. Two image slots could not hide the resulting longer residence time, so we used three. Reducing Conv3 again to two made the tail the bottleneck. The chosen 5/8/3 configuration balances rate, memory layout, and hardware cost rather than minimizing first-image latency.

### Evidence
- `../Lenet_Optimizations.md` — Priority 2 and balancing reduction lanes
- `../system_verilog/LENET_BENCHMARK.md` — reduction order and per-layer experiment
- `../system_verilog/README_LENET_STREAMING.md` — queue-depth experiment

## 08 — LeNet · Why wide words wasted BRAM
Duration: 55 seconds | Window: 05:40–06:35

### On slide
- A wide logical word is assembled from several physical BRAM outputs in parallel. If the table is shallow, most of each block's depth is unused.
- Weight read width = 8 × P × K_PAR bits for the output/reduction lanes: larger P or K requires more read width.
- Move small wide bias/weight tables into LUT memory; pack image slots into shared activation memories.
- Narrow Conv3 from K=8 to K=3: its weight memory falls from 14.5 to 11 BRAM tiles. Keep Conv2's required bandwidth.
- Historical memory-policy sweep: 51.5 → 21.5 tiles, 52 → 87 feasible replicas, unchanged 4,176-cycle interval.
- Whole-chip throughput = resource-feasible replicas × clock / result interval. At reference 100 MHz: 1.245 → 2.083 million images/s, projected.
- Conv3 narrowing then contributes to the final 18.5-tile design (third slot costs 0.5 tile, so net 21.5 → 18.5).

### Visual
Side-by-side physical BRAM blocks expose a small used region and a large unused depth. A single wide read concatenates their outputs. The right side lists LUT mapping, slot packing and Conv3 narrowing.

### Speaker notes
The BRAM problem was not just the number of stored bytes. Larger parallelism makes each read word wider. Several physical BRAM blocks must then sit side by side to deliver that word in one clock. If the table is shallow, most rows in every block remain unused. We addressed this in three ways: put small wide tables in LUT memory, pack image slots, and narrow Conv3's reduction width where the pipeline had spare capacity. Conv3's weight storage fell from 14.5 to eleven tiles. We kept Conv2's bandwidth because its speed matters to the pipeline. In the earlier memory-policy sweep, 51.5 tiles became 21.5, allowing fifty-two copies to become eighty-seven. At the same clock and result interval, projected whole-chip throughput rises from 1.245 to 2.083 million images per second.

### Evidence
- `../system_verilog/README_LENET_STREAMING.md` — Why narrow/deep storage cannot provide a free 512-bit read; deterministic memory-policy sweep; compact 30-tile decomposition; narrow-tail storage accounting.
- `../Lenet_Optimizations.md` — small-memory mapping and per-layer parallelism.
## 09 — LeNet · Line buffers feed sliding windows
Duration: 50 seconds | Window: 06:35–07:25

### On slide
- Adjacent stride-one 5×5 windows share 20 of 25 spatial positions.
- Packed sequential RAM reads → prefetch FIFO → pixel assembler → four line buffers + 5×5 window → K_PAR terms → MAC array.
- Reuse prior rows and the window across output-channel groups; supply parallel terms without multiple random activation reads.
- One new raster pixel per horizontal advance; row wrap needs extra shifts. The line buffers supply the older rows' values for the new window column.
- Historical P8/K5 computed traffic: 22,240 → 374 packed input-RAM reads per image, approximately 59× fewer.
- These counts are derived from the access schedule, not a power measurement.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
Neighboring five-by-five windows share twenty of their twenty-five positions. Re-reading all of those values for every output wastes memory traffic. Our front end reads the packed image in raster order, retains prior rows in line buffers, and exposes a five-by-five window to the MAC engine. During a horizontal advance, one new raster pixel enters; retained rows supply the other values in the new column. The same window also serves multiple output-channel groups. This is what makes K_PAR practical without demanding many random activation-memory ports. For the historical P8, K5 comparison, the schedule-derived packed-read count falls from 22,240 to 374 per image. The buffers add state and filling overhead, so fewer reads should not be presented as an identical cycle or energy reduction.

### Evidence
- `../system_verilog/LENET_BENCHMARK.md` — Priority 3 design, cycle model and activation-memory traffic
- `../system_verilog/rtl/conv_line_buffer.sv`

## 10 — LeNet · Two ideas that did not pay off
Duration: 55 seconds | Window: 07:25–08:20

### On slide
| Experiment | Observation | Why it did not help |
|---|---|---|
| 4×16 systolic Conv2 | 4,176 → 4,655 cycles/image; resource copies 98 → 99; projected chip rate −9.37% at equal estimated clock | Tile fill/drain plus operand-feed / collection work; area gain too small to offset slower spacing |
| Sparse all-zero-chunk scheduler | Dense and sparse both 10,322 first / 6,111 pair gap | Only a whole K_PAR chunk could be skipped; individual zeros do not remove an issued chunk; no net cycle saving in tested random fixture |
- Both experiments were removed; current convolution schedule is dense.
- Systolic numbers come from its own matched snapshot; its replica count is not the earlier trained-current row's 93.
- Sparse test used P8/K5,5,5 random fixture; no synthesis comparison or trained sparse speedup was measured.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
We also measured ideas that sounded attractive but did not pay off. The tested systolic Conv2 added tile wavefront overhead, operand preparation, and collection into our existing output format. It was correct, but the result interval grew from 4,176 to 4,655 cycles. Its small area saving allowed one extra projected copy, which did not compensate: projected whole-chip throughput fell by 9.37 percent. We reverted that implementation. The sparse experiment skipped only chunks whose activation terms were all zero. Individual zero values were not enough to skip a chunk. On the tested random two-image fixture it saved no total cycles: dense and sparse both gave 10,322 first cycles and a 6,111-cycle gap. This rejects those implementations under those tests, not all systolic arrays or sparse networks.

### Evidence
- `../system_verilog/SYSTOLIC_RESEARCH.md` — integrated matched test and isolated tile overhead
- `../benchmark_results/lenet_systolic_20261030/comparison.md`
- `../Lenet_Optimizations.md` — Priority 8 (removed bitmap scheduler)

## 11 — LeNet · The optimization journey
Duration: 60 seconds | Window: 08:20–09:20

### On slide
Two aligned graphs share the six optimization milestones: teal bars show projected whole-chip throughput; an amber line shows BRAM tiles per copy. Throughput is a **whole-chip resource bound at each row's post-synthesis estimated clock**, not measured board throughput.

### Supporting data (not displayed on slide)

Latency, clock details, and projection assumptions remain here for reference; the slide shows only the two graphs.

| P8 milestone | First cycles | Gap cycles | BRAM tiles | Estimated MHz | Projected million images/s |
|---|---:|---:|---:|---:|---:|
| Initial serial baseline | 59,510 | — | 40.5 | 93.84 | 0.104 |
| K_PAR=5 + counters | 15,033 | — | 56 | 101.04 | 0.323 |
| Line buffers + no row bubbles | 14,542 | — | 54 | 107.09 | 0.361 |
| Fused pool + pipeline, 8/8/8 | 7,872 | 4,175 (pair proxy) | 51.5 | 151.06 | 1.881 |
| Ring + packing + LUT memories | 7,873 | 4,176 | 21.5 | 168.55 | 3.511 |
| Current trained 5/8/3 | 9,148 | 4,176 | 18.5 | 168.55 | 3.754 |

- Formula: feasible copies × frequency / cycles per image for serial rows; / completion interval for pipeline rows.
- Feasible replica counts in row order: 66, 48, 49, 52, 87, 93. Serial rates omit host loading and restart overhead; pair spacing is an optimistic sustained-rate proxy.
- Historical synthetic milestones versus trained final row: design progression, not a controlled cumulative ablation. No cross-fixture speedup claim.

### Visual
Two static, editable TikZ plots with shared milestone labels. Throughput bars use a zero-based 0–4 million images/s scale; the BRAM line uses a zero-based 0–60 tile scale. Every point has its numeric value. No overlays.

### Speaker notes
Read the two graphs together. The teal bars show projected whole-chip throughput, while the amber line shows BRAM needed by one copy. Starting from the serial baseline, K parallelism cuts compute time but increases memory demand. Line buffers improve local reuse. The large throughput jump arrives when fused pooling and pipelining let successive images overlap. Next, packing and LUT mapping bring BRAM down from fifty-one and a half to twenty-one and a half tiles, allowing more copies to fit. The current trained design uses eighteen and a half tiles and projects 3.754 million images per second. Each throughput bar uses that revision's estimated clock and feasible copy count. These are resource bounds, not board measurements. Earlier fixtures are synthetic, and the early pipeline uses pair spacing as a proxy, so this is our design journey rather than a controlled cumulative speedup.

### Evidence
- `../system_verilog/LENET_BENCHMARK.md` — P8 baseline, Priority 2, Priority 3, full-top 8/8/8 comparison
- `../system_verilog/README_LENET_STREAMING.md` — deterministic compact-memory row and current trained result
- `../system_verilog/README_AUDIO_STREAMING.md` — trained LeNet synthesis (only its LeNet section)

## 12 — Audio · DS-CNN-S on Speech Commands
Duration: 55 seconds | Window: 09:20–10:15

### On slide
- Select DS-CNN-S from Zhang et al., *Hello Edge: Keyword Spotting on Microcontrollers*, Table 7 (2017 preprint; revised 2018).
- Rationale: compact keyword-spotting architecture with separately schedulable spatial filtering and channel mixing.
- Speech Commands V1, 12 labels: yes, no, up, down, left, right, on, off, stop, go, unknown, silence.
- 1-second 16 kHz audio → 49×10 MFCC → Conv 10×4/stride 2/SAME, 64 outputs → four [DW 3×3 + PW 1×1] blocks → average pool → FC 64→12.
- Local test set: 3,209 clips. Reference with fake-quantized activations: 91.74%; exported INT8: 91.27%.
- Paper's 94.4% belongs to its training/evaluation setup, not our RTL checkpoint.

### Visual
A schematic waveform and MFCC heatmap feed stacked feature maps, four separately drawn DS blocks, an average-pooled vector and classifier neurons. No generic flowchart boxes. Shapes and channel counts are labelled.

### Speaker notes
For audio we selected the published DS-CNN-S architecture from Hello Edge. It targets compact keyword spotting and gives us different operations to map into hardware. Speech Commands V1 provides ten command labels plus unknown and silence. Each one-second clip becomes a forty-nine by ten MFCC feature map. An initial rectangular convolution creates sixty-four channels, followed by four depthwise-separable blocks, global average pooling, and a twelve-class head. The local exported INT8 model scores 91.27 percent on 3,209 test clips. The 91.74-percent reference already uses fake-quantized activations, so it is not a pure FP32 baseline. We reproduce the topology, but our preprocessing and training choices differ; we do not claim the paper's 94.4-percent result as our own.

### Evidence
- [Zhang et al., Hello Edge, §3.5 and Table 7](https://arxiv.org/html/1711.07128) — primary full-text sections inspected
- `../system_verilog/AUDIO_README.md` — active model, local implementation and measured results
- `../system_verilog/mem/audio/dscnn_s/metrics.json`

## 13 — Audio · Depthwise + pointwise savings
Duration: 45 seconds | Window: 10:15–11:00

### On slide
- Dense 3×3 convolution, 64 input and 64 output channels: 3×3×64×64 = 36,864 weights.
- Depthwise: independent 3×3 spatial filter per channel = 576 weights.
- Pointwise: 1×1 channel mixing = 64×64 = 4,096 weights.
- Total 4,672; 7.89× fewer weights (87.33% reduction), excluding biases and normalization.
- Same ratio for direct-convolution MAC counts at equal output geometry; not an observed hardware speedup.
- Feature maps remain 25×5×64. DW reduces 9 terms/output; PW reduces 64.

### Visual
Channel-coloured planes show independent depthwise spatial filters. A second drawing selects the same spatial position across channels and forms a weighted pointwise sum; every output channel has its own weights. Three channels stand in for sixty-four.

### Speaker notes
Depthwise separable convolution factors two jobs. A normal three-by-three convolution from sixty-four channels to sixty-four channels needs 36,864 weights. Depthwise convolution first applies a separate spatial filter to each channel, requiring only 576 weights. Pointwise convolution then mixes channels using 4,096 weights. Together that is 4,672, about 7.9 times fewer. The direct MAC count has the same reduction at equal output size, but the achieved hardware speedup depends on the schedule and memory access. Notice that the feature map is still twenty-five by five by sixty-four. We save weights and arithmetic, while still needing storage and bandwidth for those intermediate activations.

### Evidence
- `../system_verilog/AUDIO_README.md` — DS-CNN-S shape specification
- [Hello Edge §3.5](https://arxiv.org/html/1711.07128) — depthwise/pointwise factorization
- Parameter and MAC-count ratios are direct arithmetic for the repository model dimensions.

## 14 — Audio · Reuse within each pipeline stage
Duration: 60 seconds | Window: 11:00–12:00

### On slide
- Engine 1: initial convolution, private MAC bank.
- Engine 2: DW1 → PW1 → DW2 → PW2 reuse a second bank.
- Engine 3: DW3 → PW3 → DW4 → PW4, then pool/classifier; a third MAC bank serves its convolution/FC work (pool has a separate summation unit).
- Sharing is across sequential layers **within a stage**, not one physical bank across all pipeline stages. Independent engines preserve cross-clip concurrency.
- Benefits: avoid a MAC instance for every sequential layer; reuse the checked LeNet MAC RTL; configurable term generators. These are structural benefits, not a measured area percentage.
- Audio has rectangular/stride-2/SAME input convolution and depthwise/pointwise access patterns. The existing LeNet line buffer supports stride 1/unpadded standard convolutions and is not used here.
- Full feature-map handoffs, packed channel-group words, local ping-pong buffers and three clip slots.
- P8/K16 current: 50,161 first / 22,161 later cycles. Earlier combinational MAC: 41,159 / 18,159; registered MAC reuse adds drain cycles, about 18.1% lower clips/clock. Matching FPGA timing/resources remain unmeasured.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
The audio pipeline has three independent engines. The middle engine runs two depthwise-separable blocks by reusing its MAC bank across their successive layers. The final engine does the same for the remaining blocks and classifier, with a separate pooling sum unit. Sharing is within each stage; the three stages retain separate banks so different clips can run concurrently. We also reuse the checked MAC RTL from LeNet, with term generators for rectangular, depthwise, and pointwise accesses. LeNet's existing line buffer does not support all these padding and stride patterns, so audio uses full-map handoffs and local ping-pong buffers. The current design takes 50,161 cycles for the first clip and 22,161 between results. Registered MAC reuse adds drain cycles compared with the earlier audio MAC. Its maintainability benefit is clear; matching FPGA area and timing benefits still need measurement.

### Evidence
- `../system_verilog/AUDIO_README.md` — repository implementation and current registered-MAC results
- `../system_verilog/rtl/audioCNN.sv`
- `../demo lenet audiocnn.md` — audio engine mapping and MAC timing

## 15 — Transformers: avoid computing what is not needed
Duration: 55 seconds | Window: 12:00–12:55

### On slide
- BERT: final layer computes only the CLS output; retain K/V context from every token.
- GPT: cache prior keys and values; process the new token and skip the LM head during prefill-only steps.
| Demo ablation | Off | On | Cycle reduction |
|---|---:|---:|---:|
| BERT CLS-only final layer | 103,903 | 58,147 | 44.0% |
| GPT KV cache, 6 prompt + 5 generated | 529,795 | 44,885 | 91.5% |
- Same outputs within each paired demo; GPT “off” recomputes all 32 padded rows.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
The same idea of avoiding unnecessary work applies to the transformers. For BERT's final layer, the classifier needs only the CLS output, while keys and values still preserve the full context. In the paired demo that reduces total cycles by forty-four percent with the same outputs. GPT retains past keys and values so generation processes the new token instead of recomputing history. In this particular demo, cycles fall by 91.5 percent. That large ratio is against an uncached baseline that recomputes all thirty-two padded rows; it is not a universal cache speedup. Both experiments compare matching outputs within their own pair. These are small two-layer, width-sixty-four models, chosen to make full RTL experiments practical.

### Evidence
- `../demo_transformer/waves/bert_nocls/simulation.log`
- `../demo_transformer/waves/bert_current/simulation.log`
- `../demo_transformer/waves/gpt_nokv/simulation.log`
- `../demo_transformer/waves/gpt_current/simulation.log`
- `../system_verilog/demo/TRANSFORMER_OPT_EXPERIMENTS.md`

## 16 — Then fix the physical implementation
Duration: 45 seconds | Window: 12:55–13:40

### On slide
| Bottleneck | Change | Why it helps |
|---|---|---|
| Serial softmax max / wide divider | Balanced tree + narrower, multicycle division | Shorter critical path |
| FFN dominates cycle count | Two reduction terms per cycle | More work per memory access |
| Three non-overlapping LayerNorm units | One shared unit | Less duplicated hardware |
| Repeated activation / transpose copies | Packed X RAM; write K directly to KT | Remove storage and copy states |
| Score RAM and tiny bias ROMs | Stream scores; use LUT memory for biases | Avoid unnecessary BRAM allocation |
- Keep the integer arithmetic contract; measure area, cycles, and timing after each change.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
After reducing unnecessary operations, we addressed the physical implementation. Balanced maximum trees and narrower multicycle division shortened the softmax critical path. Two reduction terms per cycle accelerated feed-forward layers. Layer normalization passes that do not overlap can reuse one unit. Packed activation storage, direct writes into the transposed key layout, and streamed attention scores remove copies and intermediate memories. These changes preserve the integer contract. The decision is based on cycles, resources, and timing together, just as in LeNet: faster arithmetic alone is not enough if memory or the critical path becomes worse.

### Evidence
- `../Transformer_Optimizations.md` — T13–T20
- `../system_verilog/TRANSFORMER_BENCHMARK.md` — T1, T5/T10, T12

## 17 — Measured transformer outcome
Duration: 50 seconds | Window: 13:40–14:30

### On slide
| Metric | BERT T0 → current | GPT T0 → current |
|---|---:|---:|
| Complete-run cycles | 97,622 → 58,149 | 72,390 → 44,887 |
| LUTs | 187,618 → 73,334 | 284,092 → 70,126 |
| DSPs | 2,176 → 512 | 2,176 → 320 |
| Post-synthesis WNS @ 10 ns | −24.640 → +4.482 ns | −24.148 → +4.855 ns |
- LUT reduction: BERT 60.9%; GPT 75.3%.
- Current routed 100 MHz checks pass: BERT WNS +2.516 ns; GPT +2.504 ns.
- Full standalone tops, P16, Vivado 2022.1, XCU250. No board execution claim.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
The cumulative transformer results show both area and timing improvements. BERT LUT use falls by about sixty-one percent, while GPT falls by seventy-five percent. Complete-run cycle counts and DSP counts also fall. The early full-top designs missed the ten-nanosecond constraint badly; the current designs have positive synthesis slack, and separate routed checks pass at a hundred megahertz. These are implementation results, not board measurements. Also, this cumulative baseline already includes CLS and cache behavior, so we must not multiply the previous slide's ablation speedups into these improvements. The appendix retains the paired accuracy results and their evaluation scopes.

### Evidence
- `../system_verilog/TRANSFORMER_BENCHMARK.md` — T0 and current full-top rows; current routed results
- `../system_verilog/GPT_PLACE_AND_ROUTE.md`

## 18 — What this project demonstrates
Duration: 30 seconds | Window: 14:30–15:00

### On slide
- Breadth: five workloads spanning dense, convolutional, and attention-based inference.
- Method: establish numerical correctness → profile → optimize → recheck.
- Main gains: reuse data, overlap independent work, remove redundant storage, shorten critical paths.
- Next: audio timing closure, stronger quantization evaluation, and board-level validation.
- Closing thought: optimize the bottleneck the measurements reveal.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
Across five models, the lesson is to optimize the measured bottleneck. LeNet improved through overlap, balanced reduction widths, and more efficient memory allocation. Audio needed a different convolution mapping and sharing within independent pipeline stages. Transformers benefited from avoiding redundant work and simplifying storage and critical paths. We checked integer correctness throughout. The next validation steps are audio timing closure, stronger quantization evaluation, and physical board measurements.

### Evidence
- Sources cited throughout slides 1–14.

## A1 — Accuracy: show the metric and its scope
Duration: 0 seconds | Window: Appendix / Q&A

### On slide
| Evaluation | FP32 / training reference | INT8 | Change |
|---|---:|---:|---:|
| LeNet software-only pair, MNIST 10,000 | 98.88% | 98.87% | −0.01 pp |
| BERT software pair, SST-2 dev 872 | 77.87% | 78.56% | +0.69 pp |
| GPT software pair, 4,096 next-token targets | 43.16% | 38.18% | −4.98 pp |
| DS-CNN-S test 3,209 | 91.74% fake-quant | 91.27% | −0.47 pp |
- Deployed LeNet checkpoint: 96.98% on 10,000 MNIST test images; different from the software-only pair above.
- MLP: no verified dataset-accuracy result located.
- GPT evaluation split provenance is not recorded; its raw-logit perplexity is not a valid calibrated FP32/INT8 comparison.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
This table needs careful reading. The first three rows are paired software evaluations, not full-dataset RTL simulations. A separate LeNet experiment reaches ninety-eight point eight-eight percent in floating point and ninety-eight point eight-seven after quantization. That is only a zero point zero-one percentage-point drop, but that experiment explicitly does not use the HDL memories. The deployed LeNet checkpoint instead scores ninety-six point nine-eight percent. BERT changes from seventy-seven point eight-seven to seventy-eight point five-six on the SST-2 development set; this small increase is an observed result, not evidence that quantization universally improves accuracy. GPT next-token accuracy falls by about five points on four thousand ninety-six targets, and the retained metric file does not establish a held-out split. Audio compares a model already using fake-quantized activations with its integer export, losing about zero point four-seven points. We have no verified MLP dataset accuracy. Also, the GPT evaluator applies softmax directly to raw integer logits, so its perplexity needs scale correction before comparison.

### Evidence
- `../system_verilog/results/analysis/lenet/run/metrics.json`
- `../system_verilog/results/analysis/lenet/python/train_and_compare_lenet.py` — explicitly software-only
- `../system_verilog/results/analysis/bert/evaluation/metrics.json`
- `../system_verilog/results/analysis/gpt/evaluation/metrics.json`
- `../system_verilog/results/analysis/gpt/python/evaluate_gpt_fp32_int8.py`
- `../system_verilog/mem/audio/dscnn_s/metrics.json`
- `../system_verilog/mem/lenet/trained/p8_k5_8_3/metrics.json`
- `../system_verilog/out/mlp_parallel/results.json`

## A2 — Common interface, workload-specific engines
Duration: 0 seconds | Window: Appendix / Q&A

### On slide
- Python preprocessing / ROM export → packed host interface → selected model engine → logits or tokens.
- Unified wrapper selects among five instantiated accelerators.
- Shared RTL building blocks: MAC / matmul, requantization, packed RAM / ROM.
- Default host bus: 64 bits; CNN lanes P=8; transformer lanes independently configured at P=16.
- CNN ready/valid handshake supports ordered streams and output stalls.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
At the top level, Python handles preprocessing and prepares model memories. The host interface writes packed input words and selects a model. The wrapper contains five accelerator instances and routes control and results to the selected one. Sharing a source module does not mean that all five models execute on one physical compute array; these are distinct instantiated engines. Within each engine we reuse building blocks such as matrix multiplication, requantization, and packed memories. The default host bus is sixty-four bits, carrying eight input bytes, while transformer arithmetic has its own sixteen-lane parameter. For the CNNs, ready and valid signals let inputs and outputs proceed safely even when the host stalls. Result IDs preserve sample ordering.

### Evidence
- `../system_verilog/WRAPPER_README.md`
- `../system_verilog/rtl/unified_accelerator_top.sv`

## A3 — Dataset and evaluation details
Duration: 0 seconds | Window: Appendix / Q&A

### On slide
- MNIST deployed LeNet: 60,000 train / 10,000 test; 5 epochs, seed 2026.
- Audio: official V1 file-list partition; sampled 12-class splits 23,172 / 3,221 / 3,209; 25 epochs; checkpoint selected using validation.
- BERT paired result: all 872 SST-2 dev examples; local compact vocabulary.
- GPT paired result: 128 sequences / 4,096 next-token targets; retained metrics do not establish the input corpus split.
- FashionMNIST MLP: architecture present; verified dataset accuracy unavailable.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
Use this slide only if asked about dataset selection or evaluation. The datasets connect each architecture to a concrete task. Audio uses official validation and test file lists, with sampled unknown and silence classes and repository-specific preprocessing. We do not claim to reproduce the reference paper's accuracy. The GPT result is a limited software evaluation whose saved metadata does not identify a held-out split. Keep that limitation explicit. The MLP implementation and synthetic correctness evidence do not establish FashionMNIST classification accuracy.

### Evidence
- `../system_verilog/mem/lenet/trained/p8_k5_8_3/metrics.json`
- `../system_verilog/mem/audio/dscnn_s/metrics.json`
- `../system_verilog/results/analysis/bert/python/evaluate_bert_fp32_int8.py`
- `../system_verilog/results/analysis/gpt/python/evaluate_gpt_fp32_int8.py`

## A4 — What each kind of evidence proves
Duration: 0 seconds | Window: Appendix / Q&A

### On slide
| Evidence | Establishes | Does not establish |
|---|---|---|
| Dataset evaluation | Predictive quality for that checkpoint / split | RTL correctness |
| Integer reference vs RTL | Numerical agreement on checked inputs | Full-dataset accuracy |
| Cycle trace | Latency, spacing, overlap under stated host schedule | Attainable FPGA clock |
| Synthesis / routed timing | Resource use / implementation timing | Board power or host throughput |
- Demo: LeNet 40/40 logits; audio 48/48 logits matched Python for four inputs each.
- BERT ablations match features / logits; GPT ablations match generated tokens.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
The strongest demonstration compares every output, not only the winning class. The rehearsal reports all forty LeNet logits and all forty-eight audio logits matching the independent Python outputs. The transformer ablations also retain the checked outputs. Those are finite-input checks, so they do not replace dataset evaluation. Separately, cycle traces explain scheduling, and implementation reports support timing. Whole-device replication estimates require additional routing, bandwidth, and host-interface validation before becoming measured board throughput.

### Evidence
- `../demo lenet audiocnn.md`
- `../system_verilog/demo/TRANSFORMER_OPT_EXPERIMENTS.md`
- `../system_verilog/TRANSFORMER_BENCHMARK.md`

## A5 — Reading and reproducing the numbers
Duration: 0 seconds | Window: Appendix / Q&A

### On slide
- LeNet architecture / sweep: `system_verilog/README_LENET_STREAMING.md`
- Active audio model: `system_verilog/AUDIO_README.md`
- Transformer synthesis / route: `system_verilog/TRANSFORMER_BENCHMARK.md`
- FP32 / INT8 analysis: `system_verilog/results/analysis/`
- Submission rehearsal: `demo lenet audiocnn.md`
- Source inventory and caveats: `presentation/README.md` and `content.md`

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
The Markdown draft links every numerical claim to a repository file. Some raw metrics and logs are ignored by Git and may not exist in another checkout. This presentation therefore includes a small evidence snapshot for the paired accuracy results and demo cycle counts. The deck does not rerun training, synthesis, or RTL benchmarks. It consolidates the recorded evidence and identifies revisions rather than treating all historical reports as the current design.

### Evidence
- All paths above are relative to the repository root.
