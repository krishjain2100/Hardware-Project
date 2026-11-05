# From models to efficient RTL — presentation draft 4

**Format:** editable Beamer, 16:9, static PDF. **Talk:** 23 main slides, exactly 15:00 planned; five backup slides outside the clock.

Revision: all models and datasets appear on slide 1; LeNet/matmul occupies slides 4–12; AudioCNN occupies slides 13–15; transformer architecture is slide 16, shared hardware transformations are slides 17–20, paired CLS/KV comparisons are slide 21, combined results are slide 22, followed directly by the closing slide 23. The 15-minute schedule reserves 1:10 for the opening, 5:40 for LeNet/matmul, 1:40 for audio, 6:10 for transformer architecture/shared changes/combined results, and 0:20 for closing. No live demo or separate Q&A is included.

The Markdown holds slide content, notes, and evidence. Update visible content in `slides.tex` too; `prepare_notes.py` regenerates notes only. Historical milestones, controlled comparisons, predictive accuracy and RTL correctness are explicitly distinguished.

Revision 3 removes source footers, course/section footers and visible section counters. Sources stay under Evidence. Model descriptions use editable tensor and operation diagrams.

## 01 — From models to efficient RTL
Duration: 20 seconds | Window: 00:00–00:20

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
We support five workloads: FashionMNIST MLP, MNIST LeNet, Speech Commands DS-CNN-S, SST-2 BERT, and TinyStories GPT. Together they span dense layers, two convolution styles, and attention. I will focus on how those model shapes guided our hardware design.

### Evidence
- `../system_verilog/WRAPPER_README.md`
- `../system_verilog/AUDIO_README.md`
- `../submission/01_MLP_FashionMNIST/README.md`

## 02 — Why these workloads?
Duration: 25 seconds | Window: 00:20–00:45

### On slide
- MLP exposes weight movement; CNNs expose local reuse and stage balance; transformers expose attention and token history.
- Build MAC → matmul → complete models → profile / synthesize → fix bottlenecks.
- Goal: useful results per second within available hardware.
- Common host interface, five instantiated accelerators.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
We chose this spread because similar arithmetic creates different hardware bottlenecks. MACs and matrix multiplication gave us a reusable starting point. Complete models then exposed memory layout, interlayer waits, and timing limits. We measured each bottleneck and changed the schedule or storage. The five engines share a host interface; our objective is resource-constrained throughput.

### Evidence
- `../README.md`
- `../Lenet_Optimizations.md`
- `../Transformer_Optimizations.md`

## 03 — FP32 → INT8 is a numerical contract
Duration: 25 seconds | Window: 00:45–01:10

### On slide
- Train / calibrate → quantize and export → integer reference → RTL.
- INT8 operands × INT8 operands → INT32 accumulation + bias.
- Requantize: scale, round, shift, saturate; then the layer's activation.
- 4× smaller operand payload than FP32; not a measured 4× total-area saving.
- CNN training uses quantization-aware operations; transformer export uses fixed-point scales.

### Visual
Static, editable vector diagram or table; no overlays.

### Speaker notes
The datapaths use INT8 weights and activations with wider accumulation. We export quantized models and check RTL against an integer reference, including rounding, saturation, and activation order. INT8 operands take one quarter of FP32's raw storage; total hardware has other costs. Predictive accuracy and arithmetic correctness are separate checks, as the LeNet example shows.

### Evidence
- `../system_verilog/python/weight_gen/train_weights.py`
- `../system_verilog/python/weight_gen/train_audio_weights.py`
- `../system_verilog/python/weight_gen/train_bert.py`
- `../system_verilog/python/weight_gen/train_tinystories.py`

## 04 — LeNet · Model structure and quantization
Duration: 40 seconds | Window: 01:10–01:50

### On slide
- MNIST: 60,000 training / 10,000 test digits; 28×28 input padded to 32×32.
- Conv1: 5×5, 6 channels → 28×28×6 → ReLU → 2×2 max pool → 14×14×6.
- Conv2: 5×5, 16 channels → 10×10×16 → ReLU → pool → 5×5×16.
- Conv3: 5×5, 120 channels → 1×1×120 → ReLU → FC 120→84 → ReLU → FC 84→10.
- Paired software accuracy: FP32 98.88%, INT8 98.87%, −0.01 percentage points, n=10,000.

### Visual
A digit image feeds drawn stacks of feature maps whose spatial sizes shrink through convolution and pooling. Channel dimensions are labelled; a neuron-and-connection diagram represents the dense layers. Depth is schematic, not one drawn sheet per channel.

### Speaker notes
LeNet is small enough to trace end to end. A padded digit passes through three five-by-five convolutions; the first two feed ReLU and max pooling. The third produces 120 features, then dense layers produce 84 and ten outputs. On ten thousand test digits, a paired software evaluation gives 98.88 percent FP32 and 98.87 percent INT8, a 0.01-point loss. That comparison is separate from the hardware demo checkpoint.

### Evidence
- `../Lenet_Optimizations.md` — Scope
- `../system_verilog/results/analysis/lenet/run/metrics.json`
- `../system_verilog/results/analysis/lenet/python/train_and_compare_lenet.py`

## 05 — LeNet · Pipeline stages and layer overlap
Duration: 60 seconds | Window: 01:50–02:50

### On slide
- Stage 1 streams Conv1 → ReLU → Pool1 into Pool1 RAM: 4,175 standalone service cycles. Stage 2 streams Conv2 → ReLU → Pool2 into Pool2 RAM: approximately 4,111 data-ready cycles. Stage 3 runs Conv3 → FC1 → FC2 sequentially: 3,600 cycles.
- We do not store a full Conv1 or Conv2 output map before pooling. Conv2 starts from committed Pool1 words while Conv1 is still active.
- Approximately 2,743 Conv2 cycles are hidden behind Stage 1 in the first-image schedule; this is derived from the approximately 4,111-cycle standalone estimate and 1,368 exposed cycles after Stage 1.
- First-result latency is 9,148 cycles in the development benchmark; later results are 4,176 cycles apart.

### Visual
One centered pipeline diagram shows Stage 1, Pool1 RAM, Stage 2, Pool2 RAM and the sequential Stage 3 tail. The bottleneck stage is amber; the other stage boxes are unfilled. Standalone service counts appear immediately below them. Beneath, two staggered bars illustrate Conv1/Conv2 overlap within one image, with an approximately 2,743-cycle hidden-work callout. Two large numbers show first-result latency and later-result spacing. Image-letter labels, the across-images paragraph, and bottom blue takeaway boxes are removed.

### Speaker notes
LeNet has three physical pipeline stages. The first streams Conv1 through ReLU and Pool1, storing only pooled results in Pool1 RAM. The second does the same for Conv2 and Pool2; it starts reading Pool1 words as soon as they are committed, while Conv1 continues. In the first-image schedule, this hides about 2,743 cycles of Conv2 work. The third stage runs Conv3, then FC1, then FC2 in sequence, using local buffers for their handoffs. The standalone service counts are 4,175, about 4,111, and 3,600 cycles. The first result takes 9,148 cycles; after the pipeline fills, results arrive 4,176 cycles apart. The first stage sets that rate, so splitting the shorter tail again would add storage without making results arrive faster. The hidden-work figure is approximate because Stage 2's data-ready service count comes from the schedule.

### Evidence
- ../system_verilog/README_LENET_STREAMING.md — stage accounting, continuous-stream checks and image-slot ownership.
- ../system_verilog/rtl/lenet.sv — fused convolution/post-processing/pool handoffs, p1Buffer and p2Buffer, stage control and the sequential Conv3/FC1/FC2 tail.
- ../system_verilog/LENET_BENCHMARK.md — Priority 3 cycle model.
- ../demo lenet audiocnn.md — submission timing and committed-word behavior.
- Development first-result accounting: 4,175 + 1,368 exposed Stage 2 + 3,600 + 5 control = 9,148 cycles; the submission counter gives 9,149. The selected design's Stage 2 no-producer-stall service is approximately 4,111 cycles, derived from its row-chunk schedule. Subtracting 1,368 exposed cycles gives approximately 2,743 hidden cycles. This is not a direct measured standalone Stage 2 busy interval.
- This three-stage balance argument is for the selected configuration, not an exhaustive partition sweep.

## 06 — LeNet · Line buffers feed sliding windows
Duration: 35 seconds | Window: 02:50–03:25

### On slide
- Adjacent stride-one 5×5 windows share 20 of 25 spatial positions.
- Faster reads → prefetch FIFO → pixel assembler → four line buffers + 5×5 window → parallel term selection → MAC array.
- Reuse prior rows and the window across output-channel groups; supply parallel terms without multiple random activation reads.
- One new raster pixel per horizontal advance; row wrap needs extra shifts. The line buffers supply the older rows' values for the new window column.
- Historical P8/K5 computed traffic: **22,240 → 374 packed input-RAM reads per image, approximately 59× fewer**.
- These counts are derived from the access schedule, not a power measurement.

### Visual
Editable overlapping-window diagram and short read path. A large 59× callout sits above the 22,240 → 374 packed-read counts. Provenance remains here in the source document. No overlays.

### Speaker notes
Adjacent five-by-five windows share twenty positions. Line buffers retain image rows so the MAC engine sees a sliding window without repeated random reads. A horizontal step brings in one new pixel per row, and the window serves multiple output-channel groups. In the historical P8/K5 schedule, packed reads fell from 22,240 to 374 per image: about 59 times fewer. That is an access count, not measured energy.

### Evidence
- `../system_verilog/LENET_BENCHMARK.md` — Priority 3 design, cycle model and activation-memory traffic
- `../system_verilog/rtl/conv_line_buffer.sv`

## 07 — LeNet · Why wide words wasted BRAM
Duration: 40 seconds | Window: 03:25–04:05

### On slide
- A wide logical word is assembled from several physical BRAM outputs in parallel. If the table is shallow, most of each block's depth is unused.
- Weight read width = 8 × P × K_PAR bits for the output/reduction lanes, where P counts output lanes and K_PAR counts reduction terms per output lane per cycle: larger P or K requires more read width.
- Move small wide bias/weight tables into LUT memory; pack image slots into shared activation memories.
- Select Conv1/Conv2/Conv3 K_PAR = 5/8/3; narrowing Conv3 from K=8 to K=3 cuts its weight memory from 14.5 to 11 BRAM tiles. Keep Conv2's required bandwidth.
- With three image slots, the selected configuration preserves the 4,176-cycle sustained result interval.
- Historical memory-policy sweep: 51.5 → 21.5 BRAM tiles with unchanged 4,176-cycle interval.
- Conv3 narrowing then contributes to the final 18.5-tile design (third slot costs 0.5 tile, so net 21.5 → 18.5).

### Visual
An illustrative 512-bit P8/K8 logical word is divided into eight parallel 64-bit BRAM slices. Each drawn BRAM exposes only a small used depth, making the width-driven tile cost visible. The right side lists LUT mapping, slot packing and Conv3 narrowing.

### Speaker notes
The bottleneck was word width, not just stored bytes. At P8/K8, one weight read can be 512 bits wide, spreading a shallow table across several BRAM tiles. We mapped small wide tables into LUT memory and narrowed Conv3's K parallelism from eight to three. Conv3 weight BRAM fell from 14.5 to eleven tiles while the 4,176-cycle result gap held. A separate matched memory-policy sweep cut total BRAM from 51.5 to 21.5 tiles.

### Evidence
- `../system_verilog/README_LENET_STREAMING.md` — Why narrow/deep storage cannot provide a free 512-bit read; deterministic memory-policy sweep; compact 30-tile decomposition; narrow-tail storage accounting.
- `../Lenet_Optimizations.md` — small-memory mapping and per-layer parallelism.

## 08 — Matmul · Why LeNet needed K_PAR
Duration: 35 seconds | Window: 04:05–04:40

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
Convolution maps to matrix multiplication: A holds image patches, B weights, and C outputs. P parallelizes output columns, but the original engine advanced only one reduction term per cycle. Conv1 has just six output channels versus 25 terms; Conv2 has sixteen channels versus 150 terms. Increasing P soon leaves lanes idle. K_PAR instead processes several A columns and matching B rows per issue. The patch matrix is conceptual; hardware streams its values.

### Evidence
- `../Lenet_Optimizations.md` — original P-only reduction bottleneck and Conv1/2/3 K and N dimensions.
- `../system_verilog/rtl/matmul_v2.sv` — A is M×K, B is K×N, C is M×N; original K_PAR=1 behavior and widened K_PAR input ports.
- `../system_verilog/rtl/convLayer.sv` — packed input row width can default to `IN_P=P`, but the matmul receives `K_PAR` A terms and produces `P` output-channel lanes; storage packing and MAC parallelism are distinct.
- `../system_verilog/LENET_BENCHMARK.md` — convolution output dimensions and reduction order.

## 09 — LeNet · Tuning K_PAR to 5 / 8 / 3
Duration: 40 seconds | Window: 04:40–05:20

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
The old engine accumulated one term per cycle in each P lane. K_PAR computes several terms and sums them through a registered tree. In a matched P8 test, K1 took 59,510 cycles; K5 took 15,033, about 3.96 times faster. Both used counter-based addresses, and this predates the layer pipeline. We then tuned Conv1, Conv2, and Conv3 to K5, K8, and K3. Narrowing the nonlimiting Conv3 also saved BRAM.

### Evidence
- `../Lenet_Optimizations.md` — Priority 2 and balancing reduction lanes
- `../system_verilog/LENET_BENCHMARK.md` — Priority 1 confirms counter-based addresses leave P8 at 59,510 cycles; Priority 2 changes K_PAR=1 to K_PAR=5 on the same counter-address baseline and yields 15,033 cycles at P8, a 74.74% reduction and 3.959× speedup. The layer-pipeline work appears later. This was a historical synthetic fixture, not the final trained checkpoint.
- `../system_verilog/rtl/mac_tree_array.sv` — five products per output lane, registered partial sum, then accumulator update.
- `../system_verilog/README_LENET_STREAMING.md` — queue-depth experiment

## 10 — LeNet · Match lanes to each layer
Duration: 25 seconds | Window: 05:20–05:45

### On slide
- Global P=8 can leave arithmetic lanes idle in layers with fewer outputs or an awkward final group.
- Conv1 has six output channels: eight physical lanes become six, with one output group in either design.
- FC2 has ten outputs: two eight-lane groups become two five-lane groups. Both designs need two output groups.
- Same output-group schedule, fewer MAC lanes, narrower weight and bias words.

### Visual
Two editable lane diagrams. Conv1 shows six active plus two idle lanes becoming six active lanes, with one group before and after. FC2 shows an eight-active group and a two-active/six-idle group becoming two five-active groups. Teal marks useful lanes; amber marks idle lanes. No overlays.

### Speaker notes
Output-lane width is separate from K_PAR. With global P8, Conv1 has six outputs, so two lanes are idle. We build six. FC2 has ten outputs: two five-lane groups finish in the same two issues as eight plus two. The schedule stays unchanged as arithmetic and weight words narrow. The measured resource result also includes fused pooling.

### Evidence
- `../system_verilog/rtl/lenet.sv` — layer-local Conv1 and FC2 lane/group calculations and module instantiations.
- `../system_verilog/LENET_BENCHMARK.md` — Priorities 4 + 5 were benchmarked together; P8 lane counts 8→6 for Conv1 and 8→5 for FC2; group count and cycles unchanged by layer-local widths. The reported −1,430 LUT and −5.5 BRAM for that revision also include fused pooling and must not be attributed solely to lane narrowing.

## 11 — LeNet · Two ideas that did not pay off
Duration: 30 seconds | Window: 05:45–06:15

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
Two ideas did not pay off. The systolic Conv2 tile added fill, drain, and collection work; projected whole-chip throughput fell 9.37 percent in the matched comparison. The sparse scheduler skipped only entirely zero chunks. In a two-image test, it had the same result spacing as dense execution, so there was no cycle gain. We did not synthesize that sparse variant; we cannot give its hardware-throughput change.

### Evidence
- `../system_verilog/SYSTOLIC_RESEARCH.md` — integrated matched test and isolated tile overhead
- `../benchmark_results/lenet_systolic_20261030/comparison.md`
- `../Lenet_Optimizations.md` — Priority 8 (removed bitmap scheduler)
- `../ideas.md` — separately notes that `matmul_v2` zero skip was removed after worse synthesis results; that is a different experiment from LeNet's all-zero-chunk scheduler and supplies no LeNet sparse-throughput percentage.

## 12 — LeNet · The optimization journey
Duration: 35 seconds | Window: 06:15–06:50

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
Read the graphs together: teal is projected whole-chip throughput; amber is BRAM per copy. K parallelism cuts compute time but raises memory demand. Line buffers improve reuse, then pooling and pipelining overlap successive images. Packing and LUT mapping reduce BRAM and permit more resource-feasible copies. The final trained design uses 18.5 BRAM tiles and projects 3.754 million images per second. These projections use each revision's estimated clock; they are not board measurements or a controlled ablation across the historical fixtures.

### Evidence
- `../system_verilog/LENET_BENCHMARK.md` — P8 baseline, Priority 2, Priority 3, full-top 8/8/8 comparison
- `../system_verilog/README_LENET_STREAMING.md` — deterministic compact-memory row and current trained result
- `../system_verilog/README_AUDIO_STREAMING.md` — trained LeNet synthesis (only its LeNet section)

## 13 — Audio · DS-CNN-S on Speech Commands
Duration: 35 seconds | Window: 06:50–07:25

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
For audio we selected DS-CNN-S from the Hello Edge paper. Speech Commands supplies ten commands plus unknown and silence. Each clip becomes a 49-by-10 MFCC map. A rectangular convolution builds 64 channels, followed by four depthwise-separable blocks, global pooling, and a 12-class head. Our INT8 model scores 91.27 percent on 3,209 test clips. The 91.74-percent reference is already fake-quantized, so it is not a pure FP32 comparison.

### Evidence
- [Zhang et al., Hello Edge, §3.5 and Table 7](https://arxiv.org/html/1711.07128) — primary full-text sections inspected
- `../system_verilog/AUDIO_README.md` — active model, local implementation and measured results
- `../system_verilog/mem/audio/dscnn_s/metrics.json`

## 14 — Audio · Depthwise + pointwise savings
Duration: 30 seconds | Window: 07:25–07:55

### On slide
- Dense 3×3 convolution, 64 input and 64 output channels: 3×3×64×64 = 36,864 weights.
- Depthwise: independent 3×3 spatial filter per channel = 576 weights.
- Pointwise: 1×1 channel mixing = 64×64 = 4,096 weights.
- Total 4,672; 7.89× fewer weights (87.33% reduction), excluding biases and normalization.

### Visual
Channel-coloured planes show independent depthwise spatial filters. A second drawing selects the same spatial position across channels and forms a weighted pointwise sum; every output channel has its own weights. Three channels stand in for sixty-four in the drawing. The gray explanatory sentence has been removed from the slide; the parameter comparison remains.

### Speaker notes
Depthwise separable convolution splits spatial filtering from channel mixing. A dense three-by-three, 64-to-64 layer needs 36,864 weights. Depthwise uses 576, then pointwise mixing uses 4,096: together 4,672, about 7.9 times fewer. Arithmetic falls too, but hardware speed still depends on schedule and memory access. The intermediate feature map remains 25 by 5 by 64, so activation storage is still important.

### Evidence
- `../system_verilog/AUDIO_README.md` — DS-CNN-S shape specification
- [Hello Edge §3.5](https://arxiv.org/html/1711.07128) — depthwise/pointwise factorization
- Parameter and MAC-count ratios are direct arithmetic for the repository model dimensions. Counts exclude biases and normalization; the ratio is not measured RTL speedup.

## 15 — Audio · Reuse within each pipeline stage
Duration: 35 seconds | Window: 07:55–08:30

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
Audio uses three independent engines, each with its own MAC bank. Within an engine, successive depthwise and pointwise layers reuse that bank and local buffers. Across engines, different clips overlap. We reuse checked LeNet MAC RTL with address generators for audio's different convolution shapes. Full-map handoffs handle its padding and stride patterns. The current run takes 50,161 cycles for the first clip and 22,161 between results. The registered MAC adds drain cycles; its physical area and timing benefits still need measurement.

### Evidence
- `../system_verilog/AUDIO_README.md` — repository implementation and current registered-MAC results
- `../system_verilog/rtl/audioCNN.sv`
- `../demo lenet audiocnn.md` — audio engine mapping and MAC timing

## 16 — BERT and GPT: models and shared architecture
Duration: 40 seconds | Window: 08:30–09:10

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
| Output head | CLS vector → 2 sentiment logits | 512 next-token logits |
- Shared model structure: token and position embeddings → embedding LayerNorm → two transformer blocks → task head. Each block has self-attention, residual + LayerNorm, a 64 → 256 → ReLU → 64 FFN, then residual + LayerNorm.
- Why compact? Correct RTL that synthesizes in Vivado. Inference accuracy is not the target.

### Visual
The existing model comparison table and editable shared-block schematic remain unchanged. Amber arrows carry inputs into residual sums, rather than skipping attention or the FFN. The right bracket marks two logical layers.

### Speaker notes
Both models use two logical layers, width 64, four heads, and a 256-wide feed-forward network. BERT uses bidirectional attention for SST-2 sentiment; GPT uses causal attention for TinyStories generation. Their tokenizers give different vocabulary sizes. These compact models let us check synthesizable RTL, rather than target leading predictive accuracy. Next are selected optimization examples, grouped by design principle rather than implementation order. We finish with the combined resource, cycle and routed-timing results.

### Evidence
- `../system_verilog/include/bert_params.svh` and `../system_verilog/include/gpt_params.svh` — topology and vocabulary sizes.
- `../system_verilog/rtl/transformer_block.sv` — attention, FFN, residual and LayerNorm order.
- `../system_verilog/python/weight_gen/train_bert.py` and `../system_verilog/python/weight_gen/train_tinystories.py` — datasets and trained tokenizers.

## 17 — Share hardware when jobs do not overlap
Duration: 50 seconds | Window: 09:10–10:00

### On slide
- An earlier pre-sharing hierarchy showed three physical LayerNorm instances for embedding, LN1 and LN2. Across two logical layers they run as five non-overlapping calls, so one physical LayerNorm unit can serve them all. These are selected optimization examples, not a chronological sequence.
- Matched sharing revision: BERT LUTs **109,922 → 79,191 (−28.0%)**, DSPs **640 → 512**, cycles **64,060 unchanged**; GPT LUTs **107,205 → 76,135 (−29.0%)**, cycles unchanged.
- The displayed report is an earlier pre-sharing snapshot (111,310 top-level LUTs), not the 109,922-LUT before row of the matched revision.

### Visual
Compact LUT comparison table on the left; a shared datapath and five-call schedule on the right. The saved hierarchy excerpt sits below, with a short provenance caption. Typography follows the architecture slide; no oversized metric headlines.

### Speaker notes
The hierarchy showed three LayerNorm units, but the embedding pass, LN1 and LN2 never need them together. The schedule has five calls across two layers, all sequential. We put a selector before one shared LayerNorm unit: the same arithmetic circuits and registers serve each call, with the appropriate inputs and parameters. In before/after comparisons, BERT LUTs fell 28 percent and GPT LUTs 29 percent, with no cycle penalty. The report image is earlier evidence of duplication, not the before value in those measurements.

### Evidence
- `../Transformer_Optimizations.md` — T15 shared LayerNorm matched BERT/GPT results and five sequential jobs.
- `../benchmark_results/transformers_20261031_current/bert/utilization_hierarchical.rpt` and `assets/bert_layernorm_report_excerpt.png` — earlier report and rendered excerpt; distinct from the matched revision.

## 18 — Spend parallelism on the dominant computation
Duration: 50 seconds | Window: 10:00–10:50

### On slide
- The FFN occupied **69% of BERT cycles** and **57% of GPT cycles**, yet only about 3% of LUTs. This made it the right place to spend extra arithmetic.
- `K_PAR=2` reduces two adjacent activation-weight terms per cycle. One packed activation read supplies both values; dual-port BRAM supplies two weight rows. Accumulation, bias, requantization and output remain bit-exact.
- Matched full runs: BERT **97,848 → 64,060 cycles (−34.5%)**; GPT **72,527 → 52,087 (−28.2%)**. LUTs rise about **1.5%**, while BRAM, DSP count and estimated clock are unchanged.

### Visual
Bars labelled “Cycles spent in the FFN” and a matched cycle table on the left; two operand pairs, parallel multipliers, an adder and the unchanged accumulator on the right. Metrics use body-sized table text.

### Speaker notes
Profiling showed the feed-forward network consumed 69 percent of BERT cycles and 57 percent of GPT cycles, although it used little area. So we process two adjacent reduction terms at once. The activations come from one packed read and the weights from two BRAM ports. The matched runs cut BERT cycles by 34.5 percent and GPT cycles by 28.2 percent for about 1.5 percent more LUTs, without changing the checked outputs.

### Evidence
- `../Transformer_Optimizations.md` — T13 profile, hardware mapping and matched full-top measurements.
- `../system_verilog/rtl/ffn_core.sv` and `../system_verilog/rtl/packed_row_ram_2r.sv` — implemented two-way reduction and two-read weight storage.

## 19 — A few extra cycles can shorten the critical path
Duration: 50 seconds | Window: 10:50–11:40

### On slide
- After earlier optimization, one 23÷13-bit softmax divide was the longest single-cycle path. The first timing-closing iterative milestone reused a six-step restoring-divider stage for **four cycles**.
- Matched BERT post-synthesis critical period **16.074 → 7.537 ns**; complete-run cycles **97,754 → 97,853 (+99, +0.10%)**. Exact integer quotient and bit-exact regression were retained.
- The final RTL later uses eight divide cycles; this slide isolates the earlier four-cycle clock-versus-cycle tradeoff. Routed validation is presented with the final combined results on slide 22.

### Visual
Compact critical-period and cycle table on the left, followed by the +99-cycle tradeoff. On the right, a restoring-divider stage feeds remainder/quotient registers and a feedback arrow shows iterative reuse. The clock tradeoff is explained without a large numeric headline.

### Speaker notes
After simpler paths were fixed, the softmax divider limited the clock. A single cycle had to do the full quotient. We reused a shorter six-step divider stage over four cycles, keeping exactly the same integer answer. In this milestone, BERT adds only 99 whole-run cycles, about a tenth of a percent, while the estimated critical period falls from 16.07 to 7.54 nanoseconds. The final design tunes this further to eight divider cycles. We will show final routed timing with the combined results.

If asked about this intermediate version: its separate out-of-context route met the 10 ns constraint with +0.982 ns BERT and +1.726 ns GPT setup slack. These belong to the earlier four-cycle divider, not the final design.

### Evidence
- `../system_verilog/TRANSFORMER_BENCHMARK.md` — T12/T12b post-synthesis path, exactness, cycles and separately routed timing.
- `../Transformer_Optimizations.md` — T12/T18 notes on divider iteration and later eight-cycle choice.

## 20 — Remove intermediate storage and copying
Duration: 50 seconds | Window: 11:40–12:30

### On slide
- Lead example: score groups now feed softmax as matmul produces them, removing four intermediate score RAMs and the reread stage. In its matched six-cycle-divider comparison, BRAM falls **149 → 131** for BERT and **135.5 → 117.5** for GPT: **18 tiles per model**. BERT also saves **603 cycles**; GPT saves **140**.
- Supporting examples from separate revisions: direct writes to Kᵀ remove the K copy/transpose (**eight BRAM tiles per model**); one packed X RAM removes activation reloads and private head copies (**six BRAM tiles per model**).
- FlightLLM's statement, “Activations reside in the on-chip memory during the decode stage,” motivates locality. Its HBM result is distinct from our on-chip copy elimination. These separate matched improvements are not additive.

### Visual
A compact score-delivery comparison and two supporting examples occupy the left column. Aligned vertical before/after paths on the right show the removed score RAM. The FlightLLM quote is a separate bottom line.

### Speaker notes
The strongest storage example is direct score delivery. The old attention core wrote every score row into RAM, then read it back for softmax, even though nothing reused it. The new path streams the groups directly and starts normalization at the last group. In a matched comparison that removes 18 BRAM tiles per model and saves 603 BERT cycles. Direct K-transpose writes and a single packed X RAM apply the same principle elsewhere, removing a copy step and duplicate activation stores. FlightLLM motivates locality, but these numbers are ours and come from separate comparisons.

### Evidence
- `../Transformer_Optimizations.md` — T19 direct scores on the same divider setting, T16 direct Kᵀ, T17 packed X matched revisions.
- `../system_verilog/rtl/attention_core.sv`, `../system_verilog/rtl/matmul_v2.sv` and `../system_verilog/demo/TRANSFORMER_OPT_EXPERIMENTS.md` — implemented path and activation trace.
- [Zeng et al., *FlightLLM*, introduction and §4.1](https://arxiv.org/html/2401.03868v2) — exact short quotation and off-chip locality context.

## 21 — Skip unnecessary work: CLS-only and KV cache
Duration: 70 seconds | Window: 12:30–13:40

### On slide
- **BERT:** earlier layer computes all rows. The final layer computes only the CLS query and output, retaining every token's K/V context.
- Paired demo: **103,903 → 58,147 cycles; 44.0% fewer cycles**. Baseline computes all final-layer rows; CLS features and logits match.
- **GPT:** compute the new token's Q/K/V, append its K/V to the cache, and reuse earlier K/V for attention.
- Paired demo: **529,795 → 44,885 cycles; 91.5% fewer cycles**. Six prompt tokens plus five generated tokens; generated IDs match.
- Explicit GPT baseline: **recompute all 32 padded rows each step**.

### Visual
Two compact, aligned diagrams each show one query, the retained K/V context, attention, and a simple output label. BERT keeps all tokens' K/V; GPT highlights the newly appended cache row. A single small comparison table below both diagrams holds the baselines, cycle counts, and 44.0% / 91.5% reductions at body-text size. No standalone metric headlines.

### Speaker notes
Both models avoid producing rows that nobody consumes. BERT's classifier only reads CLS, so the final layer computes that output row alone. The earlier layer still processes every row, and the final layer retains all tokens' keys and values: CLS still attends to the full context. The paired builds save 44 percent of complete-run cycles with identical logits. GPT instead keeps past keys and values across generation steps and computes the new token's row. That saves 91.5 percent in this paired demo, with identical generated tokens. The baseline matters: our uncached mode recomputes all 32 padded rows each step. These are two paired comparisons, not additional multipliers on the cumulative results.

### Evidence
- `../system_verilog/demo/TRANSFORMER_OPT_EXPERIMENTS.md` — CLS-only build-time comparison and KV-cache runtime comparison.
- `../demo_transformer/waves/bert_nocls/simulation.log` and `../demo_transformer/waves/bert_current/simulation.log` — 103,903 versus 58,147 cycles; matching CLS features/logits.
- `../demo_transformer/waves/gpt_nokv/simulation.log` and `../demo_transformer/waves/gpt_current/simulation.log` — 529,795 versus 44,885 cycles; matching generated IDs.
- `evidence_snapshot.json` — archived demo metrics; BERT reduction 44.037227% and GPT reduction 91.528%.
- BERT changes the last-layer flag in a separate build; it is not a runtime mode switch. Its final Q, scores, AV, output projection, FFN and both LayerNorm calls compute row 0; K/V retain all 32 rows. GPT prompt processing fills the cache before generation.

## 22 — Results · Did the optimizations survive place and route?
Duration: 60 seconds | Window: 13:40–14:40

### On slide
| Cumulative full-top RTL metric | BERT baseline → final | GPT baseline → final |
|---|---:|---:|
| Cycles / complete run | 97,622 → 58,149 | 72,390 → 44,887 |
| LUTs / post-synthesis | 187,618 → 73,334 | 284,092 → 70,126 |
| BRAM tiles / post-synthesis | 178 → 116 | 164.5 → 102.5 |
| DSPs / post-synthesis | 2,176 → 512 | 2,176 → 320 |
- Workloads: BERT one classification; GPT six prompt plus five generated tokens.
- **Both meet 100 MHz after routing**, with positive hold slack and zero routing errors.
| Model | Routed setup slack | Limiting path: shared LayerNorm |
|---|---:|---|
| BERT | +2.516 ns | LayerNorm — normalization step |
| GPT | +2.504 ns | LayerNorm — variance calculation |
- Next timing bottleneck: LayerNorm arithmetic and its interconnect.
- P16, XCU250, Vivado 2022.1; separate out-of-context implementation runs at a 10 ns constraint, not board measurements.

### Visual
A compact four-row cumulative table above a routed-timing table. Use restrained teal emphasis for final values, a modest 100 MHz headline, and name the two LayerNorm paths. Keep post-synthesis resource comparisons distinct from separate physical implementation results.

### Speaker notes
Do those improvements survive physical implementation? The top table combines the cumulative results: BERT falls from about 98 thousand to 58 thousand cycles, and GPT from 72 thousand to 45 thousand. LUTs and DSPs also fall substantially. Both models save 62 BRAM tiles: BERT falls from 178 to 116, and GPT from 164.5 to 102.5. These are full-top benchmark counts and post-synthesis resources; the paired demos on the previous slide use different baselines and counters. Below are separate routed checks. Both models meet our 100 megahertz comparison target with roughly plus 2.5 nanoseconds setup slack, positive hold slack and no routing errors. Shared LayerNorm now limits timing: the normalization step for BERT and the variance calculation for GPT. This establishes internal timing closure, not board throughput.

### Evidence
- `../Transformer_Optimizations.md` — cumulative T0/current tables, and BERT/GPT final implementation summaries.
- `../system_verilog/TRANSFORMER_BENCHMARK.md` — full-top cycle/resource data and routed critical paths.
- `../system_verilog/GPT_PLACE_AND_ROUTE.md` — GPT routed timing and scope.
- The paired demos report 58,147 / 44,885 cycles; full-top counters report 58,149 / 44,887. Their two-cycle differences are counter conventions, not improvements.
- GPT's cumulative baseline already uses caching; do not apply the 91.5% paired reduction to its baseline again. The cumulative history includes several changes beyond the examples shown.
- Route runs have their own resource totals; the table deliberately retains the standalone post-synthesis cumulative comparison. Do not pair unrelated synthesis WNS with routed timing. Routed hold slack is +0.009 ns BERT / +0.005 ns GPT.
- BERT's critical path is `rsqrt_addr_reg → pp_in_data_reg[38]` (59.3% routing); GPT's is `mean_val_reg → vsum_reg` (66.6% routing). The 10 ns constraint is a comparison target, not a proven maximum clock or a standard.
- Generated GPT IDs 9, 40, 53, 66, 26 match the INT8 Python reference. Correct RTL execution, not predictive accuracy, is the validation objective.

## 23 — What this project demonstrates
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
- Sources cited throughout slides 1–23.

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
This table needs careful reading. The first three rows are paired software evaluations, not full-dataset RTL simulations. A separate LeNet experiment reaches ninety-eight point eight-eight percent in floating point and ninety-eight point eight-seven after quantization. That is only a zero point zero-one percentage-point drop, but that experiment explicitly does not use the HDL memories. The deployed LeNet checkpoint instead scores ninety-six point nine-eight percent. BERT changes from seventy-seven point eight-seven to seventy-eight point five-six on the SST-2 development set; this small increase is an observed result, not evidence that quantization universally improves accuracy. GPT next-token accuracy falls by about five points on four thousand ninety-six targets, and the retained metric file does not establish a held-out split. Audio compares a model already using fake-quantized activations with its integer export, losing about zero point four-seven points. We have no verified MLP dataset accuracy. The retained GPT perplexity calculation lacks the integer-logit scale correction needed for comparison.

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
