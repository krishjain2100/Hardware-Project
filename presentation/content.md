# From models to efficient RTL — presentation draft 4

**Format:** editable Beamer, 16:9, static PDF. **Talk:** 22 main slides, exactly 15:00 planned; five backup slides outside the clock.

Revision: all models and datasets appear on slide 1; the LeNet and matmul story occupies slides 4–13; AudioCNN occupies slides 14–16; transformer model structure and optimizations occupy slides 17–21. Timings reserve 7:40 for LeNet/matmul, 2:40 for audio, 1:40 for the opening / quantization, 2:40 for transformers and 0:20 for the closing. No live demo or separate Q&A is included.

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
| BERT | SST-2 | Sentiment classification |
| GPT | TinyStories | Next-token prediction |
- Hand-written SystemVerilog; INT8 inference; FPGA design.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
We support five workloads: an MLP on FashionMNIST, LeNet on MNIST, DS-CNN-S on Speech Commands, BERT on SST-2, and GPT on TinyStories. They cover dense layers, two different convolution styles, and attention. Today we focus on how the model shapes led to our hardware choices, especially the LeNet and audio pipelines.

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
Duration: 50 seconds | Window: 01:40–02:30

### On slide
- MNIST: 60,000 training / 10,000 test digits; 28×28 input padded to 32×32.
- Conv1: 5×5, 6 channels → 28×28×6 → ReLU → 2×2 max pool → 14×14×6.
- Conv2: 5×5, 16 channels → 10×10×16 → ReLU → pool → 5×5×16.
- Conv3: 5×5, 120 channels → 1×1×120 → ReLU → FC 120→84 → ReLU → FC 84→10.
- Paired software accuracy: FP32 98.88%, INT8 98.87%, −0.01 percentage points, n=10,000.

### Visual
A digit image feeds drawn stacks of feature maps whose spatial sizes shrink through convolution and pooling. Channel dimensions are labelled; a neuron-and-connection diagram represents the dense layers. Depth is schematic, not one drawn sheet per channel.

### Speaker notes
LeNet is our detailed convolution case study because it is small enough to trace end to end. A padded thirty-two by thirty-two digit passes through three five-by-five convolutions. The first two have six and sixteen channels and each is followed by ReLU and two-by-two max pooling. The third produces one hundred and twenty features, followed by dense layers of eighty-four and ten outputs. In the paired software evaluation on ten thousand test digits, FP32 gives 98.88 percent and INT8 gives 98.87 percent: a loss of just 0.01 percentage points. This paired test measures quantization's accuracy effect; it is separate from the hardware demo checkpoint.

### Evidence
- `../Lenet_Optimizations.md` — Scope
- `../system_verilog/results/analysis/lenet/run/metrics.json`
- `../system_verilog/results/analysis/lenet/python/train_and_compare_lenet.py`

## 05 — LeNet · Why three pipeline stages?
Duration: 55 seconds | Window: 02:30–03:25

### On slide
| Pipeline stage | Standalone service cycles, before overlap |
|---|---|
| 1: Conv1 + ReLU + Pool1 | 4,175 cycles |
| 2: Conv2 + ReLU + Pool2 | Approximately 4,111 with inputs ready; measured 1,368 cycles remain after Stage 1 |
| 3: Conv3 → FC1 → FC2 | 2,088 + 1,332 + 180 = 3,600, excluding control |
- Pool1 RAM sits between Stages 1 and 2; Pool2 RAM sits between Stages 2 and 3. Conv1/Conv2 full output maps are not separately stored before pooling.
- Stages 1 and 2 stream and can overlap. Stage 3 waits for Pool2 to finish, then runs Conv3, FC1, and FC2 in sequence for that image.
- First result: 9,148 cycles (development benchmark).
- Later-result gap: 4,176 cycles with three resident image slots.
- Extra boundaries in the shorter tail would add buffering / control without removing the Stage 1 bottleneck.

### Visual
Centered pipeline diagram with Pool1 RAM between Stages 1 and 2 and Pool2 RAM between Stages 2 and 3. Stage 1 and Stage 2 have teal STREAMING labels. Stage 3 has a SEQUENTIAL TAIL label, a dashed boundary arrow, and a vertical Conv3 ↓ FC1 ↓ FC2 stack to show that those operations start one after another rather than forming three concurrent pipeline stages. The 4,175 / approximately 4,111 / 3,600 standalone stage costs appear beneath the stage boxes; Stage 1 uses amber as the bottleneck. First-result and later-result timings appear as two large numbers beneath the diagram. No overlays.

### Speaker notes
Conv1 outputs stream through post-processing, ReLU, and Pool1; we store the pooled map in a per-image Pool1 slot, not a full Conv1 feature map. Conv2 similarly streams into Pool2 RAM and can read Pool1 words as they become committed, before Stage 1 finishes. Stage 3 waits for Pool2 to drain. Then Conv3 finishes before FC1 starts, and FC1 finishes before FC2 starts; their local input buffers hold the intermediate values. These three operations are one sequential tail, not three concurrent stages. The standalone stage costs are 4,175, about 4,111, and 3,600 cycles. The first result takes 9,148 cycles; later results arrive every 4,176. Stage 1 limits the steady rate, so splitting the shorter tail further would not improve it.

### Evidence
- `../system_verilog/README_LENET_STREAMING.md` — First-image stage accounting and continuous-stream checks
- `../system_verilog/rtl/lenet.sv` — Conv1 and Conv2 feed post-processing, ReLU, and pool directly; `p1Buffer` and `p2Buffer` store the pooled maps. Conv3 and FC1 feed the local input memories of FC1 and FC2 inside the third stage.
- `../system_verilog/LENET_BENCHMARK.md` — Priority 3 cycle model
- First-result accounting: 4,175 + 1,368 exposed Stage 2 + 3,600 + 5 control = 9,148 cycles (development); the submission counter gives 9,149. At a reference 100 MHz, this is 91.48 µs first and 41.76 µs between results.
- This is a balance argument for the selected configuration, not a measured sweep of every possible stage partition. The older K=5/5/5 experiment had 4,175 / 6,111 / 2,780 serial stage costs; these do not describe the selected K=5/8/3 pipeline.
- Derived Stage 2 no-producer-stall estimate: 100×2×5×ceil(30/8) + 61 fill + 36 wrap + 13 = 4,110 convolution cycles; approximately one fused-pool drain cycle gives 4,111. This is not its measured busy interval while waiting for Pool1.
- At K_PAR=5, ceil(30/5)=6 issues/kernel row; at K_PAR=8, ceil(30/8)=4. For 100 spatial positions, 16/8=2 output-channel groups and five kernel rows, the reduction is 100×2×5×(6−4)=2,000 issue cycles. The historical 6,111-cycle Stage 2 row and selected approximately 4,111-cycle no-producer-stall estimate have the same fixed 111-cycle remainder in this accounting.
- `../demo lenet audiocnn.md` — submission timing

## 06 — LeNet · Overlap layers and successive images
Duration: 45 seconds | Window: 03:25–04:10

### On slide
- Conv2 starts as soon as enough pooled data is ready, while Conv1 continues producing the rest.
- Availability checks prevent reading unwritten data.
- Across images: Stage 1 processes C while Stage 2 processes B and Stage 3 processes A.
- Separate image slots protect intermediate maps until result acceptance.
- In the selected configuration, approximate standalone Conv2 service is 4,111 cycles but only 1,368 remain after Stage 1. Thus about **2,743 cycles of Conv2 work are hidden** by same-image overlap; 4,175 + 4,111 + 3,600 + 5 = 11,891 versus 9,148 for the first result. The 4,111 is schedule-derived, so the saving is approximate.

### Visual
An editable within-image timeline shows Conv1/Conv2 concurrent work; an amber figure calls out approximately 2,743 hidden cycles for the first image. A separate three-row snapshot shows different images resident in the three stages. No overlays.

### Speaker notes
There are two kinds of overlap. Within one image, Conv2 starts as pooled data arrives, rather than waiting for Conv1 to finish. About 2,743 of its standalone cycles are hidden behind the first stage in our selected configuration; that value is derived from the schedule and measured exposed time. Availability checks prevent unwritten reads. Across images, the three stages work on three different digits at once, with separate slots protecting their maps. This gives a 4,176-cycle result interval while preserving data ownership.

### Evidence
- `../system_verilog/README_LENET_STREAMING.md` — Architecture and interface
- `../demo lenet audiocnn.md` — “MAC issue starts around 60 words, not 70—why?” and slot lifetime

## 07 — Matmul · Why LeNet needed K_PAR
Duration: 40 seconds | Window: 04:10–04:50

### On slide
- A convolution can be read logically as A (output-position patches, M×K) × B (weights, K×N) = C (outputs, M×N). Patches are streamed by the RTL; no materialized im2col matrix is claimed.
- Conv2 example: A is 100×150, B is 150×16, C is 100×16. P covers B's output columns N; K_PAR covers A's reduction columns and the matching B rows K.
| LeNet convolution | A / patches | B / weights | C / outputs |
|---|---:|---:|---:|
| Conv1 | 784×25 | 25×6 | 784×6 |
| Conv2 | 100×150 | 150×16 | 100×16 |
| Conv3 | 1×400 | 400×120 | 1×120 |
- The original matmul consumed one reduction term per cycle while already computing P output channels. The front bottleneck layers have small N (6, 16) but longer K (25, 150), so increasing P alone saturates; K_PAR reduces along K. Conv3 has more output channels, but it was not the original front-stage bottleneck.

### Visual
Three editable matrix grids illustrate the logical Conv2 multiplication. A teal arrow crosses B's N columns for P; amber arrows cross A's K columns and descend the matching B rows for K_PAR. A compact table gives the exact logical A, B and C dimensions of all three LeNet convolutions. A takeaway connects the matrix dimensions to the missing reduction parallelism. No overlays.

### Speaker notes
Every convolution is logically a matrix multiply: A contains streamed image patches, B the weights, and C the outputs. For one A term, P reads several weights across a B row and updates P output columns. The original engine still advanced only one reduction term per cycle. Conv1 has six output channels but twenty-five dot-product terms; Conv2 has sixteen output channels but one hundred fifty terms. More P quickly runs out of useful columns in these front layers. K_PAR instead reads several A columns and their matching B rows per issue. Conv3 has more output channels, but it was not the front-stage bottleneck. The patch matrix in this drawing is conceptual; our hardware streams those values.

### Evidence
- `../Lenet_Optimizations.md` — original P-only reduction bottleneck and Conv1/2/3 K and N dimensions.
- `../system_verilog/rtl/matmul_v2.sv` — A is M×K, B is K×N, C is M×N; original K_PAR=1 behavior and widened K_PAR input ports.
- `../system_verilog/rtl/convLayer.sv` — packed input row width can default to `IN_P=P`, but the matmul receives `K_PAR` A terms and produces `P` output-channel lanes; storage packing and MAC parallelism are distinct.
- `../system_verilog/LENET_BENCHMARK.md` — convolution output dimensions and reduction order.

## 08 — LeNet · Why wide words wasted BRAM
Duration: 50 seconds | Window: 04:50–05:40

### On slide
- A wide logical word is assembled from several physical BRAM outputs in parallel. If the table is shallow, most of each block's depth is unused.
- Weight read width = 8 × P × K_PAR bits for the output/reduction lanes: larger P or K requires more read width.
- Move small wide bias/weight tables into LUT memory; pack image slots into shared activation memories.
- Select Conv1/Conv2/Conv3 K_PAR = 5/8/3; narrowing Conv3 from K=8 to K=3 cuts its weight memory from 14.5 to 11 BRAM tiles. Keep Conv2's required bandwidth.
- With three image slots, the selected configuration preserves the 4,176-cycle sustained result interval.
- Historical memory-policy sweep: 51.5 → 21.5 BRAM tiles with unchanged 4,176-cycle interval.
- Conv3 narrowing then contributes to the final 18.5-tile design (third slot costs 0.5 tile, so net 21.5 → 18.5).

### Visual
An illustrative 512-bit P8/K8 logical word is divided into eight parallel 64-bit BRAM slices. Each drawn BRAM exposes only a small used depth, making the width-driven tile cost visible. The right side lists LUT mapping, slot packing and Conv3 narrowing.

### Speaker notes
The BRAM problem was not just the number of stored bytes. At P eight and K eight, one weight read can be 512 bits wide. The drawing splits that logical word across eight illustrative 64-bit BRAM ports. If the table is shallow, most depth in every tile is wasted. We put small wide tables in LUT memory, packed image slots, and selected K parallelism of five, eight, and three for Conv1, Conv2, and Conv3. Narrowing Conv3 from eight to three cut its weight storage from 14.5 to eleven tiles. With three image slots, the 4,176-cycle result interval remained intact. The separate matched memory-policy sweep reduced total BRAM from 51.5 to 21.5 tiles; the final trained design uses 18.5.

### Evidence
- `../system_verilog/README_LENET_STREAMING.md` — Why narrow/deep storage cannot provide a free 512-bit read; deterministic memory-policy sweep; compact 30-tile decomposition; narrow-tail storage accounting.
- `../Lenet_Optimizations.md` — small-memory mapping and per-layer parallelism.

## 09 — LeNet · Line buffers feed sliding windows
Duration: 50 seconds | Window: 05:40–06:30

### On slide
- Adjacent stride-one 5×5 windows share 20 of 25 spatial positions.
- Faster reads → prefetch FIFO → pixel assembler → four line buffers + 5×5 window → K_PAR terms → MAC array.
- Reuse prior rows and the window across output-channel groups; supply parallel terms without multiple random activation reads.
- One new raster pixel per horizontal advance; row wrap needs extra shifts. The line buffers supply the older rows' values for the new window column.
- Historical P8/K5 computed traffic: **22,240 → 374 packed input-RAM reads per image, approximately 59× fewer**.
- These counts are derived from the access schedule, not a power measurement.

### Visual
Editable overlapping-window diagram and short read path. A large 59× callout sits above the 22,240 → 374 packed-read counts. Provenance remains here in the source document. No overlays.

### Speaker notes
Neighboring five-by-five windows share twenty of their twenty-five positions. Re-reading all of those values for every output wastes memory traffic. Our front end reads the packed image in raster order, retains prior rows in line buffers, and exposes a five-by-five window to the MAC engine. During a horizontal advance, one new raster pixel enters; retained rows supply the other values in the new column. The same window also serves multiple output-channel groups. This makes K_PAR practical without demanding many random activation-memory ports. In the historical P8, K5 schedule, packed reads fell from 22,240 to 374 per image: about 59 times fewer. These are access counts, not a direct cycle or energy saving.

### Evidence
- `../system_verilog/LENET_BENCHMARK.md` — Priority 3 design, cycle model and activation-memory traffic
- `../system_verilog/rtl/conv_line_buffer.sv`

## 10 — LeNet · Tuning K_PAR to 5 / 8 / 3
Duration: 45 seconds | Window: 06:30–07:15

### On slide
- Serial K_PAR=1: one product per output lane per cycle, accumulated across K terms. K_PAR=5: five products per output lane feed a registered sum tree before the accumulator update.
- Matched pre-layer-pipeline full-model result at P=8: **59,510 → 15,033 cycles**, a **3.96× speedup** from K_PAR=1 to K_PAR=5 with the same counter-based addressing in both runs. The earlier counter-only revision had no cycle change; this is not the current three-stage pipeline's latency.
- Conv1: K_PAR=5 covers its five kernel-row terms in one issue.
- Conv2: K_PAR=8 covers 30 terms per kernel row in four issues, down from six at K_PAR=5.
- Conv3: K_PAR=3 keeps the combined tail below the Stage 1 rate when three image slots are available.
- Selected 5/8/3 with three slots: one result every 4,176 cycles.

### Supporting data (not displayed on slide)

Actual row-chunk schedule: issues/output-channel group = 5×ceil(5×input_channels/K_PAR). Partial final chunks are zero padded; chunks do not cross kernel rows. The historical pair rows below and later continuous-stream rows are different measurement contexts.

| C1/C2/C3 K_PAR | Slots | Completion gap | Interpretation |
|---|---:|---:|---|
| 5/5/5 | 2 | 6,111 | Conv2 bottleneck, historical pair |
| 5/8/5 | 2 | 4,175 | Conv2 widened; Conv1 limit, historical pair |
| 8/8/8 | 2 | 4,176 | Continuous stream; no better steady rate |
| 5/8/3 | 2 | 4,176–5,230 | Tail residency causes alternating delays |
| 5/8/3 | 3 | 4,176 | Selected configuration |
| 5/8/2 | 3 | 4,581 | Tail now limits throughput |

### Visual
The left half compares one serial MAC lane with five parallel product lanes feeding an adder tree and accumulator. The right half makes the matched P8 cycle result prominent: 59,510 → 15,033 and 3.96×, explicitly labelled before layer pipelining with counter addresses on both sides. Three compact choices below explain the selected Conv1/2/3 K_PAR values; the 4,176-cycle later-result gap belongs to that later streaming configuration. The detailed sweep remains here in Markdown. No overlays.

### Speaker notes
The old engine accumulated one product per cycle in each P output lane. K_PAR makes five products per lane in parallel, sums them through a registered tree, then updates the accumulator. In the matched P8 test, K one took 59,510 cycles and K five took 15,033: 3.96 times faster. Both used counter-based addresses; that earlier address change alone saved no cycles. This comparison predates the three-stage layer pipeline, though the K five sum tree has its own register. We then tuned Conv1, Conv2, and Conv3 to K five, eight, and three. With three image slots, the later design gives a 4,176-cycle result gap.

### Evidence
- `../Lenet_Optimizations.md` — Priority 2 and balancing reduction lanes
- `../system_verilog/LENET_BENCHMARK.md` — Priority 1 confirms counter-based addresses leave P8 at 59,510 cycles; Priority 2 changes K_PAR=1 to K_PAR=5 on the same counter-address baseline and yields 15,033 cycles at P8, a 74.74% reduction and 3.959× speedup. The layer-pipeline work appears later. This was a historical synthetic fixture, not the final trained checkpoint.
- `../system_verilog/rtl/mac_tree_array.sv` — five products per output lane, registered partial sum, then accumulator update.
- `../system_verilog/README_LENET_STREAMING.md` — queue-depth experiment

## 11 — LeNet · Match lanes to each layer
Duration: 30 seconds | Window: 07:15–07:45

### On slide
- Global P=8 can leave arithmetic lanes idle in layers with fewer outputs or an awkward final group.
- Conv1 has six output channels: eight physical lanes become six, with one output group in either design.
- FC2 has ten outputs: two eight-lane groups become two five-lane groups. Both designs need two output groups.
- Same output-group schedule, fewer MAC lanes, narrower weight and bias words.

### Visual
Two editable lane diagrams. Conv1 shows six active plus two idle lanes becoming six active lanes, with one group before and after. FC2 shows an eight-active group and a two-active/six-idle group becoming two five-active groups. Teal marks useful lanes; amber marks idle lanes. No overlays.

### Speaker notes
Output-lane width is separate from K_PAR. At global P eight, Conv1 has six outputs, so two lanes sit idle; we build six instead. FC2 has ten outputs: eight-lane groups issue eight then two, wasting six lanes in the second group. Two five-lane groups still finish in two issues. The cycle schedule is unchanged while MACs and weight words narrow. The measured resource saving also includes fused pooling, so it is a combined result.

### Evidence
- `../system_verilog/rtl/lenet.sv` — layer-local Conv1 and FC2 lane/group calculations and module instantiations.
- `../system_verilog/LENET_BENCHMARK.md` — Priorities 4 + 5 were benchmarked together; P8 lane counts 8→6 for Conv1 and 8→5 for FC2; group count and cycles unchanged by layer-local widths. The reported −1,430 LUT and −5.5 BRAM for that revision also include fused pooling and must not be attributed solely to lane narrowing.

## 12 — LeNet · Two ideas that did not pay off
Duration: 50 seconds | Window: 07:45–08:35

### On slide
| Experiment | Observation | Why it did not help |
|---|---|---|
| 4×16 systolic Conv2 | Projected whole-chip throughput −9.37% in the matched comparison | Tile fill/drain plus operand-feed / collection work; area gain too small to offset slower spacing |
| Sparse all-zero-chunk scheduler | No cycle gain in the tested two-image fixture; no synthesis-based throughput comparison | Only a whole K_PAR chunk could be skipped; individual zeros do not remove an issued chunk |
- Both experiments were removed; current convolution schedule is dense.
- Systolic numbers come from its own matched snapshot; its replica count is not the earlier trained-current row's 93.
- Sparse test used P8/K5,5,5 random fixture; no synthesis comparison or trained sparse speedup was measured.

### Visual
Two columns show the outcome and cause for each rejected idea. The systolic side shows its supported projected throughput percentage; the sparse side says “No cycle gain” because no sparse synthesis-based throughput comparison exists. Absolute cycle and copy counts, gray notes, and the blue takeaway box remain off the slide. No overlays.

### Speaker notes
We tested two attractive ideas and reverted both. The systolic Conv2 tile added wavefront fill and drain, operand preparation, and output collection. Its small area saving did not offset the slower interval: projected whole-chip throughput fell by 9.37 percent in the matched comparison. The sparse scheduler could skip only chunks whose terms were all zero. In its two-image simulation, dense and sparse had equal first-result cycles and completion spacing, so it gave no cycle gain. We did not synthesize that sparse variant, so we cannot claim a chip-throughput percentage or a measured drop for it. These tests reject our implementations, not every systolic or sparse design.

### Evidence
- `../system_verilog/SYSTOLIC_RESEARCH.md` — integrated matched test and isolated tile overhead
- `../benchmark_results/lenet_systolic_20261030/comparison.md`
- `../Lenet_Optimizations.md` — Priority 8 (removed bitmap scheduler)
- `../ideas.md` — separately notes that `matmul_v2` zero skip was removed after worse synthesis results; that is a different experiment from LeNet's all-zero-chunk scheduler and supplies no LeNet sparse-throughput percentage.

## 13 — LeNet · The optimization journey
Duration: 45 seconds | Window: 08:35–09:20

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

## 14 — Audio · DS-CNN-S on Speech Commands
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

## 15 — Audio · Depthwise + pointwise savings
Duration: 45 seconds | Window: 10:15–11:00

### On slide
- Dense 3×3 convolution, 64 input and 64 output channels: 3×3×64×64 = 36,864 weights.
- Depthwise: independent 3×3 spatial filter per channel = 576 weights.
- Pointwise: 1×1 channel mixing = 64×64 = 4,096 weights.
- Total 4,672; 7.89× fewer weights (87.33% reduction), excluding biases and normalization.

### Visual
Channel-coloured planes show independent depthwise spatial filters. A second drawing selects the same spatial position across channels and forms a weighted pointwise sum; every output channel has its own weights. Three channels stand in for sixty-four in the drawing. The gray explanatory sentence has been removed from the slide; the parameter comparison remains.

### Speaker notes
Depthwise separable convolution factors two jobs. A normal three-by-three convolution from sixty-four channels to sixty-four channels needs 36,864 weights. Depthwise convolution first applies a separate spatial filter to each channel, requiring only 576 weights. Pointwise convolution then mixes channels using 4,096 weights. Together that is 4,672, about 7.9 times fewer. The direct MAC count has the same reduction at equal output size, but the achieved hardware speedup depends on the schedule and memory access. Notice that the feature map is still twenty-five by five by sixty-four. We save weights and arithmetic, while still needing storage and bandwidth for those intermediate activations.

### Evidence
- `../system_verilog/AUDIO_README.md` — DS-CNN-S shape specification
- [Hello Edge §3.5](https://arxiv.org/html/1711.07128) — depthwise/pointwise factorization
- Parameter and MAC-count ratios are direct arithmetic for the repository model dimensions. Counts exclude biases and normalization; the ratio is not measured RTL speedup.

## 16 — Audio · Reuse within each pipeline stage
Duration: 60 seconds | Window: 11:00–12:00

### On slide
- Engine 1: initial convolution, private MAC bank.
- Engine 2: DW1 → PW1 → DW2 → PW2 reuse a second bank.
- Engine 3: DW3 → PW3 → DW4 → PW4, then pool/classifier; a third MAC bank serves its convolution/FC work (pool has a separate summation unit).
- Sharing is across sequential layers **within a stage**, not one physical bank across all pipeline stages. Independent engines preserve cross-clip concurrency.
- Benefits: avoid a MAC instance for every sequential layer; reuse the checked LeNet MAC RTL; configurable term generators. These are structural benefits, not a measured area percentage.
- Full feature-map handoffs, packed channel-group words, local ping-pong buffers and three clip slots.
- P8/K16 current: 50,161 first / 22,161 later cycles.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
The audio pipeline has three independent engines. The middle engine runs two depthwise-separable blocks by reusing its MAC bank across their successive layers. The final engine does the same for the remaining blocks and classifier, with a separate pooling sum unit. Sharing is within each stage; the three stages retain separate banks so different clips can run concurrently. We also reuse the checked MAC RTL from LeNet, with term generators for rectangular, depthwise, and pointwise accesses. LeNet's existing line buffer does not support all these padding and stride patterns, so audio uses full-map handoffs and local ping-pong buffers. The current design takes 50,161 cycles for the first clip and 22,161 between results. Registered MAC reuse adds drain cycles compared with the earlier audio MAC. Its maintainability benefit is clear; matching FPGA area and timing benefits still need measurement.

### Evidence
- `../system_verilog/AUDIO_README.md` — repository implementation and current registered-MAC results
- `../system_verilog/rtl/audioCNN.sv`
- `../demo lenet audiocnn.md` — audio engine mapping and MAC timing

## 17 — BERT and GPT: models and shared architecture
Duration: 40 seconds | Window: 12:00–12:40

### On slide
| Configuration | BERT | GPT |
|---|---|---|
| Dataset | SST-2 | TinyStories |
| Task | Sentiment classification | Next-token prediction |
| Vocabulary | 2,048 tokens | 512 tokens |
| Context window | 32 tokens, including CLS | 32 tokens |
| Logical layers | 2 encoder layers | 2 decoder layers |
| Hidden width | 64 | 64 |
| Attention heads | 4 × 16 dimensions | 4 × 16 dimensions |
| FFN width | 256 | 256 |
| Attention visibility | Bidirectional | Causal |
| Output head | CLS vector → 2 sentiment logits | 512 vocabulary scores for the next token |
- Shared architecture: token + position embeddings → embedding LayerNorm → two transformer blocks → task head.
- Each block: multi-head self-attention → residual + LayerNorm → FFN (64 → 256 → ReLU → 64) → residual + LayerNorm.
- Why compact? Correct RTL that synthesizes in Vivado. Inference accuracy is not the target.

### Visual
Side-by-side model configuration table headed “Our transformer models” and editable transformer block schematic. Amber bypass arrows on the left carry the original input around attention and the FFN into a residual addition; they do not skip executing those blocks. The two addition boxes now say “input + attention output” and “input + FFN output” before LayerNorm. Dots mark each branch from the main path; a right-side bracket marks two logical layers. Main-path arrows connect box edges, clear of labels. These are the repository's hardware-aligned models, including post-normalization and ReLU. GPT uses causal self-attention with no encoder cross-attention.

### Speaker notes
BERT and GPT share two logical layers, width 64, four heads and a 256-wide feed-forward network. BERT uses SST-2 and bidirectional attention for sentiment; GPT uses TinyStories and causal attention for next-token prediction. Their vocabularies reflect different trained tokenizers. The orange bypasses carry a sublayer's input to the addition after attention or the FFN; the block still executes. Compact dimensions prioritize correct RTL that synthesizes in Vivado; inference accuracy is not the target. Next, see what synthesis revealed about BERT timing.

### Evidence
- `../system_verilog/include/bert_params.svh` — model topology and vocabulary
- `../system_verilog/include/gpt_params.svh` — model topology and context limit
- `../system_verilog/python/weight_gen/train_bert.py` — SST-2, model definition and ReLU
- `../system_verilog/python/weight_gen/train_tinystories.py` — TinyStories subset and decoder model
- `../system_verilog/rtl/transformer_block.sv` — attention, residual and normalization order
- `../system_verilog/rtl/ffn_core.sv` — FFN expansion, ReLU and contraction

## 18 — BERT: the critical path kept moving
Duration: 35 seconds | Window: 12:40–13:15

### On slide
- Vivado post-synthesis snapshots at a common 10 ns reference constraint show the limiting path moving across cumulative BERT revisions: initial serial softmax maximum, −24.640 ns WNS; after score and registered reduction-tree work, classifier sum, −12.906 ns; after classifier serialization and a resource-neutral refactor, softmax divider, −6.074 ns; after a multi-cycle divider, +0.227 ns WNS. The reference permits comparable WNS across runs; it is not a universal FPGA target or a claimed clock ceiling.
- The divider fix is an **iterative restoring divider**, not a three-stage pipeline: each lane reuses eight long-division steps per clock for three clocks. Against the immediately preceding revision, BERT WNS improves −6.074 → +0.227 ns (+6.301 ns), LUTs fall 132,591 → 116,619 (−12.0%), and the complete run costs 97,754 → 97,820 cycles (+66, +0.07%). The integer quotient remains exact. This is the visible timing/area tradeoff; the earlier bit-width reduction is omitted from the talk.
- These are **historical cumulative revision snapshots**, with other changes between milestones. The numbers do not isolate one optimization's timing contribution.

### Visual
Editable four-card timing progression. Each card pairs the critical path reported by synthesis with that snapshot's worst setup slack. The bottom callout gives the measured local tradeoff when the iterative divider replaced the single-cycle divider. The cards explain how reports directed the next change, without repeating the model diagram or the CLS ablation.

### Speaker notes
Ten nanoseconds is our common comparison constraint, not a standard clock we must use. Initially the serial softmax maximum missed it by 24.64 nanoseconds. Reduction-tree work exposed the classifier sum; serializing that exposed a one-cycle divider. We replaced it with a restoring divider that reuses eight bit-steps over three clocks. This added just 66 cycles, improved slack by 6.3 nanoseconds, and cut LUTs 12 percent. The next slide targets area.

### Evidence
- `../Transformer_Optimizations.md` — historical BERT cumulative post-synthesis ledger: baseline, score/tree revisions, classifier serialization, resource-neutral refactor, and multi-cycle divider, with critical-path account
- `../system_verilog/TRANSFORMER_BENCHMARK.md` — detailed timing bottleneck progression and logic-level/path audit

## 19 — BERT: one LayerNorm for three jobs
Duration: 35 seconds | Window: 13:15–13:50

### On slide
- The highlighted Vivado hierarchy rows `u_ln`, `u_ln1`, and `u_ln2` are three separate LayerNorm-related hardware instances, each with its own LUT and DSP count. The excerpt proves duplication, not a before/after saving.
- Embedding LN, LN1 and LN2 are sequential jobs; their active periods do not overlap. One selectable LayerNorm datapath can serve all three while preserving the output and schedule.
- Matched post-synthesis sharing revision: LUTs 109,922 → 79,191 (−28.0%); DSPs 640 → 512; complete-run cycles unchanged at 64,060.
- The rendered report excerpt comes from an **earlier pre-sharing revision** whose total is 111,310 LUTs; its top row is omitted from the pictured selection to avoid conflating that snapshot with the 109,922-LUT baseline of the later matched comparison. A separate netlist attribution audit estimates the three jobs at about 47% of BERT LUTs; that percentage is not computed from the three rows pictured.

### Visual
Two short explanations decode the evidence: the report lists three physical instances, while the schedule shows three non-overlapping jobs. A full-width matched before/after card gives the actual saving. The lower image is a readable, amber-highlighted rendering of only the three relevant rows from an actual saved Vivado hierarchy report. The caption explicitly distinguishes the earlier report from the later paired comparison. No internal optimization IDs appear on the slide.

### Speaker notes
The report is a hierarchy list: u-ln, u-ln-one, and u-ln-two are separate physical units. The image itself is not the before-and-after comparison. The schedule shows their jobs never overlap, so one selected LayerNorm can handle all three. In the matched revision, LUTs fell from 109,922 to 79,191, DSPs from 640 to 512, and cycles stayed at 64,060. That is a large area saving with no runtime penalty.

### Evidence
- `../Transformer_Optimizations.md` — adjacent historical synthesis comparison for shared LayerNorm and separate netlist attribution audit
- `../benchmark_results/transformers_20261031_current/bert/utilization_hierarchical.rpt` — local copy of an earlier pre-sharing Vivado-server hierarchy report; its header records the original run, and a read-only SSH checksum check on 2026-11-05 matched the server original
- `assets/bert_layernorm_report_excerpt.png` — three highlighted LN rows and selected columns; `render_layernorm_report.py` regenerates it from the report
- `../system_verilog/rtl/transformer_block.sv` — selectable LayerNorm

## 20 — Transformers: avoid computing what is not needed
Duration: 25 seconds | Window: 13:50–14:15

### On slide
- BERT: final layer computes only the CLS output; retain K/V context from every token.
- GPT: cache prior keys and values; process the new token and skip the LM head during prefill-only steps.
| Demo ablation | Off | On | Cycle reduction |
|---|---:|---:|---:|
| BERT CLS-only final layer | 103,903 | 58,147 | 44.0% |
| GPT KV cache, 6 prompt + 5 generated | 529,795 | 44,885 | 91.5% |
- Same outputs within each paired demo; GPT “off” recomputes all 32 padded rows.
- Related work note moved here from the LayerNorm slide: FlightLLM says, “Activations reside in the on-chip memory during the decode stage.” GPT's K/V cache also keeps prior state on chip, but FlightLLM addresses off-chip traffic in a different LLM setting. It is a design analogy, not evidence for our cycle result.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
BERT's final layer needs only the CLS output, but its attention still uses every token's keys and values. The paired demo cuts cycles by forty-four percent. GPT caches prior keys and values and processes the next token; this particular demo cuts cycles by ninety-one point five percent. Its uncached comparison recomputes all thirty-two padded rows. Both pairs preserve checked outputs.

### Evidence
- `../demo_transformer/waves/bert_nocls/simulation.log`
- `../demo_transformer/waves/bert_current/simulation.log`
- `../demo_transformer/waves/gpt_nokv/simulation.log`
- `../demo_transformer/waves/gpt_current/simulation.log`
- `../system_verilog/demo/TRANSFORMER_OPT_EXPERIMENTS.md`
- [Zeng et al., *FlightLLM*, FPGA '24](https://arxiv.org/pdf/2401.03868), §4.1 — exact short quotation about on-chip decode; the paper addresses a different workload and memory bottleneck

## 21 — Transformer gains after place and route
Duration: 25 seconds | Window: 14:15–14:40

### On slide
- Optimization objective: improve useful inference throughput within the FPGA's LUT/BRAM/DSP capacity while preserving exact outputs. Area, cycle count, and achievable clock are the relevant levers; power and energy are not primary optimization claims. The common 10 ns constraint was chosen for comparable benchmark reports, not because 100 MHz is a standard or a demonstrated maximum clock.
| Cumulative baseline → current RTL | BERT | GPT |
|---|---:|---:|
| Complete-run cycles | 97,622 → 58,149 | 72,390 → 44,887 |
| LUTs, post-synthesis | 187,618 → 73,334 (−60.9%) | 284,092 → 70,126 (−75.3%) |
| DSPs, post-synthesis | 2,176 → 512 | 2,176 → 320 |
- Same-run physical validation at a 10 ns reference constraint, **not** the separate synthesis rows above: BERT post-synthesis WNS +4.619 ns → routed +2.516 ns; GPT +4.992 ns → +2.504 ns. The routed critical-path periods inferred from that WNS are 7.484 ns and 7.496 ns respectively; those are run-specific observations, not independently demonstrated maximum clocks.
- Both standalone tops meet 100 MHz after placement and routing, with positive hold slack and zero routing errors. A tighter constraint requires its own implementation run to establish timing closure.
- The shared LayerNorm is the routed critical path: BERT reciprocal-root ROM → DSP input, 59.3% route delay; GPT mean → variance, 66.6% route delay.
- XCU250, Vivado 2022.1, P16. Timing applies to these standalone out-of-context runs, not board execution or external I/O timing.
- A whole-device throughput estimate would multiply resource-feasible replicas by per-copy rate; simultaneous replicas and host bandwidth were not routed or measured. The benchmark's vectorless power figures are estimates without real switching activity, so they do not establish measured energy savings.

### Visual
An objective line frames the compact cumulative-result table and editable paired-bar chart of setup WNS from each implementation run's own synthesis step to final routing. The chart makes the lost timing margin visible without mixing the separate in-context synthesis run with the routed run. A final callout explains that 10 ns is the comparison constraint and gives the approximately 7.5 ns routed path periods, with no measured board throughput or energy claim.

### Speaker notes
Our goal was higher throughput within FPGA resources, preserving outputs. Area limits copies; cycles and clock set each copy's rate. Ten nanoseconds was a shared comparison constraint, not the clock ceiling. After routing, both critical paths are about 7.5 nanoseconds in this run. The RTL also cut area and cycles. These are implementation results, not board measurements.

### Evidence
- `../system_verilog/TRANSFORMER_BENCHMARK.md` — cumulative T0/current full-top rows and same-run implementation summary
- `../system_verilog/GPT_PLACE_AND_ROUTE.md` — GPT routed timing, critical path and same-run synthesis comparison
- `../system_verilog/GPT_PLACE_AND_ROUTE.md` also documents a separate 6 ns GPT implementation attempt: 6.052 ns critical path and −0.052 ns WNS. It did not meet 6 ns, but demonstrates why the 10 ns run's inferred 133.4 MHz is not a proven clock ceiling.
- `../Transformer_Optimizations.md` — BERT and GPT implementation summary, including routed critical paths

## 22 — What this project demonstrates
Duration: 20 seconds | Window: 14:40–15:00

### On slide
- Breadth: five workloads spanning dense, convolutional, and attention-based inference.
- Method: establish numerical correctness → profile → optimize → recheck.
- Main gains: reuse data, overlap independent work, remove redundant storage, shorten critical paths.
- Next: audio timing closure, stronger quantization evaluation, and board-level validation.
- Closing thought: optimize the bottleneck the measurements reveal.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
Across five models, the common method is to check correctness, measure the bottleneck, change the hardware, and recheck. LeNet benefited from overlap and better memory use; audio from its own mapping; transformers from less redundant work and storage. Next come audio timing closure and board validation.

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
