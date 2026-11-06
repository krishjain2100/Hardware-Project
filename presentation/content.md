# From models to efficient RTL — presentation draft 4

**Format:** editable Beamer, 16:9, static PDF. **Talk:** 23 main slides, exactly 15:00 planned; five backup slides outside the clock.

Revision: all models and datasets appear on slide 1; LeNet/matmul occupies slides 4–11; AudioCNN occupies slides 12–14; the transformer roadmap is slide 15, architecture is slide 16, four common optimization categories occupy slides 17–20, model-specific CLS/KV comparisons are slide 21, results are slide 22, followed by closing slide 23. The 15-minute schedule reserves 1:10 for the opening, 5:40 for LeNet/matmul, 1:40 for audio, 6:10 for transformer architecture/shared changes/combined results, and 0:20 for closing. No live demo or separate Q&A is included.

LeNet/matmul slides 4–12 now follow the transformer section’s visual style: compact tables, body-sized comparisons, aligned diagrams and restrained highlights. Recent pipeline, buffer, BRAM and centering edits are preserved.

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
A centered editable tensor/channel diagram shows the complete LeNet model. The lower quantization section stays centered and uses a compact FP32 / INT8 / change table instead of a large metric headline. Only the paired software accuracies appear; no deployed-checkpoint figure is added.

### Speaker notes
LeNet is small enough to trace end to end. A padded digit passes through three five-by-five convolutions; the first two feed ReLU and max pooling. The third produces 120 features, then dense layers produce 84 and ten outputs. On ten thousand test digits, a paired software evaluation gives 98.88 percent FP32 and 98.87 percent INT8, a 0.01-point loss. That comparison is separate from the hardware demo checkpoint.

### Evidence
- `../Lenet_Optimizations.md` — Scope
- `../system_verilog/results/analysis/lenet/run/metrics.json`
- `../system_verilog/results/analysis/lenet/python/train_and_compare_lenet.py`

## 05 — LeNet · Pipeline stages and layer overlap
Duration: 60 seconds | Window: 01:50–02:50

### On slide
- Stage 1 streams Conv1 → ReLU → Pool1 into Pool1 RAM: 4,175 standalone service cycles. Stage 2 streams Conv2 → ReLU → Pool2 into Pool2 RAM: approximately 4,111 total data-ready service cycles, with 1,368 cycles remaining after Stage 1 ends. Stage 3 runs Conv3 → FC1 → FC2 sequentially: 3,600 cycles.
- The two-lane timeline highlights Conv1/Pool1 and Conv2/Pool2 executing concurrently for the same image.
- Approximately 2,743 Conv2 cycles are hidden behind Stage 1 in the first-image schedule; this is derived from the approximately 4,111-cycle standalone estimate and 1,368 exposed cycles after Stage 1.

### Visual
A centered three-stage pipeline retains Pool1/Pool2 RAM buffers, the amber bottleneck stage and the sequential tail. Compact counts include both approximately 4,111 total Stage 2 cycles and 1,368 cycles after Stage 1 ends. Below, the two-lane overlap timeline retains its shaded common interval, dashed boundaries and approximately 2,743-cycle bracket. The first-result and later-gap figures and committed-words sentence remain off the slide. The timeline is schematic.

### Speaker notes
LeNet has three physical pipeline stages. The first streams Conv1 through ReLU and Pool1, storing only pooled results in Pool1 RAM. The second does the same for Conv2 and Pool2; it starts reading Pool1 words as soon as they are committed, while Conv1 continues. In the first-image schedule, this hides about 2,743 cycles of Conv2 work, leaving 1,368 cycles after Stage 1 finishes. The 1,368 figure is the remaining portion, not the total work performed by Stage 2. The third stage runs Conv3, then FC1, then FC2 in sequence, using local buffers for their handoffs. The standalone service counts are 4,175, about 4,111, and 3,600 cycles. The shaded interval shows both layers running at once, with Conv2 starting before Conv1 finishes. The first stage sets the sustained rate, so splitting the shorter tail again would add storage without making results arrive faster. The hidden-work figure is approximate because Stage 2's data-ready service count comes from the schedule.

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
- RAM prefetch → FIFO → pixel assembler → four line buffers → 5×5 window → term selection feeding the MAC array. Group the path into fetching/assembly, local reuse, and computation.
- Reuse prior rows and the window across output-channel groups; supply parallel terms without multiple random activation reads.
- One new raster pixel per horizontal advance; row wrap needs extra shifts. The line buffers supply the older rows' values for the new window column.
- Historical P8/K5 computed traffic: **22,240 → 374 packed input-RAM reads per image, approximately 59× fewer**.
- These counts are derived from the access schedule, not a power measurement.

### Visual
Six connected workflow blocks span the top: RAM prefetch, FIFO, pixel assembly, four line buffers, 5×5 window and term selection/MACs. Group labels identify fetching/assembly, local reuse and computation. Below, the window-overlap illustration is centered on the left; concise explanations and moderately emphasized 22,240 → 374 counts sit on the right. The 59× line remains smaller than the counts.

### Speaker notes
Follow the path across the top: prefetch packed RAM words into a FIFO, assemble the pixel channels, retain four prior rows, then feed the five-by-five window into parallel term selection and the MACs. Adjacent windows share twenty positions, so keeping this data nearby avoids repeated random reads. A horizontal step brings in one new pixel per row, and the window serves multiple output-channel groups. In the historical P8/K5 schedule, packed reads fell from 22,240 to 374 per image: about 59 times fewer. That is an access count, not measured energy.

### Evidence
- `../system_verilog/LENET_BENCHMARK.md` — Priority 3 design, cycle model and activation-memory traffic
- `../system_verilog/rtl/conv_line_buffer.sv`

## 07 — LeNet · Why wide words wasted BRAM
Duration: 40 seconds | Window: 03:25–04:05

### On slide
- **The clue:** Conv2 biases store only **64 bytes**, yet use **4 BRAM tiles**.
- **Vivado final memory mapping / Conv2:** biases are **2 × 256 bits → 4 RAMB36, 0 RAMB18**; weights are **40 × 512 bits → 7 RAMB36, 1 RAMB18**. These dimensions and primitive counts are directly reported; 64 bytes is the exact bias payload, not an estimated resource figure.
- Wide reads require parallel blocks; shallow tables leave their depth unused.

| Memory policy | BRAM tiles | Total LUTs | Area limit |
|---|---:|---:|---|
| Original block memories | 51.5 | 20,911 | BRAM |
| Biases + FC inputs → LUT memory | 35 | 21,532 | BRAM |
| Small weight ROMs → LUTs; pack image slots | 21.5 | 19,737 | LUT |

- Result interval: **4,176 cycles throughout**. Later Conv3 narrowing + third slot: **18.5 tiles**.
- Vivado `[Synth 8-7082]`: “The depth (1 address bits) is shallow.” The same message recommends `ram_style = "distributed"`.

### Visual
Use the transformer slides' restrained typography and two-column layout. Left: a dark report panel matching the BERT hierarchy excerpt, with original RAMB36/RAMB18 counts and the bias row outlined in amber. The exact 64-byte clue sits above it. Right: a 256-bit bias word split across four BRAM blocks, with only two logical rows needed. Below: the three-step synthesis comparison, then a matching dark log excerpt quoting the real Vivado message. This is editable typeset report evidence, not a GUI screenshot; the diagram is schematic rather than depth-scaled.

### Speaker notes
BRAM was the bottleneck, so we checked utilization by memory instance. Conv2's biases held only 64 bytes but used four BRAM blocks. The mapping report explained why: two words deep, but 256 bits wide. Several blocks served each read, leaving most depth unused. Vivado explicitly flagged shallow memory and recommended distributed RAM. Moving biases and FC inputs saved sixteen and a half tiles, with a small LUT increase. Small-ROM mapping and slot packing brought BRAM to 21.5 and shifted the area limit to LUTs, with the same result interval. Later Conv3 narrowing and a third slot brought it to 18.5.

### Evidence
- Rendered extracts: `assets/lenet_memory_report_excerpt.png` and `assets/lenet_shallow_memory_message.png`, generated by `render_lenet_report.py` from the saved log, with source assertions. Same colors and monospaced styling as the BERT hierarchy panel.
- [Vivado final memory mapping](../benchmark_results/lenet_stream_27907eb/scheduler/vivado.log): lines 1425–1426 list `40 x 512`, 7 RAMB36 + 1 RAMB18, and `2 x 256`, 4 RAMB36. A RAMB18 counts as half a tile. The hierarchy identifies these as Conv2 weights and biases.
- [Vivado synthesis message](../benchmark_results/lenet_stream_27907eb/scheduler/vivado.log): line 818, `[Synth 8-7082]`, explicitly flags shallow memory and recommends distributed RAM. This is evidence supporting the diagnosis; it does not establish the historical order in which a person read the reports.
- Conv2 bias payload: 16 outputs × 32 bits = 512 bits = 64 bytes. At P8 this is two packed 256-bit words. Diagram block depth is illustrative.
- Historical deterministic-fixture full-top synthesis, P8, same continuous scheduler, 100 MHz constraint. The table uses `scheduler`, `bias`, and `compact` from `../benchmark_results/lenet_stream_27907eb/`.
- [Original utilization](../benchmark_results/lenet_stream_27907eb/scheduler/utilization.rpt), [bias/FC-input mapping](../benchmark_results/lenet_stream_27907eb/bias/utilization.rpt), [compact utilization](../benchmark_results/lenet_stream_27907eb/compact/utilization.rpt).
- [Original hierarchy](../benchmark_results/lenet_stream_27907eb/scheduler/utilization_hierarchical.rpt), [compact hierarchy](../benchmark_results/lenet_stream_27907eb/compact/utilization_hierarchical.rpt): 14.5 bias + 2 FC-input + 10.5 small-weight + 3 activation-bank tiles saved. LUTRAMs exclude the 398 SRL LUTs present in all three runs; Vivado's broader “LUT as Memory” counts are 398 / 1,159 / 1,857.
- Area limit is derived from device resource capacities, not a timing-critical-path claim or a placed multi-engine measurement. No replica counts are shown on the slide.
- Total LUTs: 20,911 → 21,532 → 19,737. The initial mapping costs 621 LUTs; combined mapping and packing saves 1,174 overall. Do not attribute the net saving solely to LUTRAM inference.
- `../system_verilog/README_LENET_STREAMING.md` — historical memory-policy comparison and exact 30-tile decomposition. Later Conv3 weight BRAM 14.5 → 11, plus a 0.5-tile third slot, takes total 21.5 → 18.5. This later step is separate from the three-row table.

## 08 — LeNet · Parallel MAC computation
Duration: 75 seconds | Window: 04:05–05:20

### On slide
- A convolution can be read logically as A (output-position patches, M×K) × B (weights, K×N) = C (outputs, M×N). Patches are streamed by the RTL; no materialized im2col matrix is claimed.
- Conv2 example: A is 100×150, B is 150×16, C is 100×16. P covers B's output columns N; K_PAR covers A's reduction columns and the matching B rows K.
| LeNet convolution | A / patches | B / weights | C / outputs |
|---|---:|---:|---:|
| Conv1 | 784×25 | 25×6 | 784×6 |
| Conv2 | 100×150 | 150×16 | 100×16 |
| Conv3 | 1×400 | 400×120 | 1×120 |
- The original matmul consumed one reduction term per cycle while already computing P output channels. The front bottleneck layers have small N (6, 16) but longer K (25, 150), so increasing P alone saturates; K_PAR reduces along K. Conv3 has more output channels, but it was not the original front-stage bottleneck.

- Historical P8 comparison before layer pipelining: **K_PAR=1: 59,510 → K_PAR=5: 15,033 full-image cycles; 3.96× speedup**.

### Visual
Retain the editable A × B = C matrix diagram with P along output columns and K_PAR along reduction terms. A compact dimensions table follows, then a centered before-and-after line: 59,510 cycles → 15,033 cycles, with small K_PAR=1/5 labels above and 3.96× speedup alongside. No table borders around this single result. The patch matrix remains a logical view of streamed image patches.

### Speaker notes
Convolution maps to matrix multiplication: A holds image patches, B weights, and C outputs. P parallelizes output columns, but the original engine advanced only one reduction term per cycle. Conv1 has just six output channels versus 25 terms; Conv2 has sixteen channels versus 150 terms. Increasing P soon leaves lanes idle. K_PAR instead processes several A columns and matching B rows per issue. The patch matrix is conceptual; hardware streams its values. In the historical P8 comparison, K_PAR=1 took 59,510 cycles and K_PAR=5 took 15,033: a 3.96-times speedup. Both used counter-based addressing, before layer pipelining.


For layer-specific tuning: Here we tune parallelism rather than maximize it. Eight-eight-eight gives a result every 4,176 cycles: about 23,946 images per second per engine at the simulation clock of 100 megahertz. Conv1 only needs five terms per row, so five lanes still finish that row in one issue. Conv2 keeps eight, while Conv3 drops to three. With two image slots, the longer tail causes bubbles; a third slot restores the original result rate. Going down to two in Conv3 increases the gap to 4,581 cycles, dropping throughput to 21,829 images per second. We therefore choose five-eight-three: Conv3 weight BRAM falls from 14.5 to eleven tiles, while sustained rate is preserved.

### Evidence
- `../Lenet_Optimizations.md` — original P-only reduction bottleneck and Conv1/2/3 K and N dimensions.
- `../system_verilog/rtl/matmul_v2.sv` — A is M×K, B is K×N, C is M×N; original K_PAR=1 behavior and widened K_PAR input ports.
- `../system_verilog/rtl/convLayer.sv` — packed input row width can default to `IN_P=P`, but the matmul receives `K_PAR` A terms and produces `P` output-channel lanes; storage packing and MAC parallelism are distinct.
- `../system_verilog/LENET_BENCHMARK.md` — convolution output dimensions and reduction order.

Parameter-tuning evidence (covered verbally on this slide):
- Throughput is per engine, calculated from measured steady gaps at the simulation clock: 100,000,000 / gap, rounded to the nearest image/s. `../system_verilog/tb/tb_lenet_stream.sv` uses a 1 ns timescale and toggles the clock every 5 ns (100 MHz). These are simulated steady rates, not board measurements or whole-chip replication projections.
- `../system_verilog/README_LENET_STREAMING.md` — “Queue depth versus tail width”: measured 12-image P8 simulation with explicit output consumption and no intentional stalls; all four rows pass. These are historical deterministic fixtures, not a model accuracy comparison. The selected configuration also passes 100 distinct images with all 99 intervals equal to 4,176.
- `../benchmark_results/lenet_stream_27907eb/local/streams_snapshot/p8_k8_8_8_s2_m2_n12_stall0_reset0_pack1/simulation.log` — first=7873, interval_min=max=4176.
- `../benchmark_results/lenet_stream_27907eb/local/streams_snapshot/p8_k5_8_3_s2_m2_n12_stall0_reset0_pack1/simulation.log` — first=9148, interval_min=4176, interval_max=5230.
- `../benchmark_results/lenet_stream_27907eb/local/streams_snapshot/p8_k5_8_3_s3_m2_n12_stall0_reset0_pack1/simulation.log` — first=9148, interval_min=max=4176.
- `../benchmark_results/lenet_stream_27907eb/local/p8_k5_8_2_s3_m2_n12_stall0_reset0_pack1_wsmall/simulation.log` — first=10123, interval_min=max=4581. Timing-only run; no LUT/BRAM claim for this configuration.
- `../benchmark_results/lenet_stream_27907eb/compact/utilization_hierarchical.rpt` and `../benchmark_results/lenet_stream_27907eb/tail3/utilization_hierarchical.rpt` — Conv3 weight BRAM 14 RAMB36 + 1 RAMB18 → 11 RAMB36. Third slot adds 0.5 activation tile, so the complete design changes 21.5 → 18.5 tiles.
- `../system_verilog/rtl/convLayer.sv` — row chunks = ceil(KERNEL × IN_C / K_PAR). Chunks do not cross kernel rows; final partial chunks are zero-padded.
- `../system_verilog/LENET_BENCHMARK.md` — retained background: counter-only changes leave P8 at 59,510 cycles; K_PAR=5 gives 15,033 before later layer-pipeline work.

## 09 — LeNet · Match lanes to each layer
Duration: 25 seconds | Window: 05:20–05:45

### On slide
- Global P=8 can leave arithmetic lanes idle in layers with fewer outputs or an awkward final group.
- Conv1 has six output channels: eight physical lanes become six, with one output group in either design.
- FC2 has ten outputs: two eight-lane groups become two five-lane groups. Both designs need two output groups.
- Same output-group schedule, fewer MAC lanes, narrower weight and bias words.

### Visual
Retain both editable lane diagrams: Conv1 changes six useful plus two idle lanes into six lanes; FC2 changes eight-plus-two output groups into two five-lane groups. Teal marks useful lanes and amber idle lanes. Use compact labels and a plain summary sentence, with no large takeaway box.

### Speaker notes
Output-lane width is separate from K_PAR. With global P8, Conv1 has six outputs, so two lanes are idle. We build six. FC2 has ten outputs: two five-lane groups finish in the same two issues as eight plus two. The schedule stays unchanged as arithmetic and weight words narrow. The measured resource result also includes fused pooling.

### Evidence
- `../system_verilog/rtl/lenet.sv` — layer-local Conv1 and FC2 lane/group calculations and module instantiations.
- `../system_verilog/LENET_BENCHMARK.md` — Priorities 4 + 5 were benchmarked together; P8 lane counts 8→6 for Conv1 and 8→5 for FC2; group count and cycles unchanged by layer-local widths. The reported −1,430 LUT and −5.5 BRAM for that revision also include fused pooling and must not be attributed solely to lane narrowing.

## 10 — LeNet · Two ideas that did not pay off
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
Two aligned columns use small diagrams: systolic fill/feed → MAC tile → drain/collect, and illustrative all-zero versus nonzero K_PAR chunks. Compact outcome lines −9.37% projected throughput and No cycle gain share one baseline below the diagrams. No large callouts, absolute cycle/copy counts, or blue takeaway box.

### Speaker notes
Two ideas did not pay off. The systolic Conv2 tile added fill, drain, and collection work; projected whole-chip throughput fell 9.37 percent in the matched comparison. The sparse scheduler skipped only entirely zero chunks. In a two-image test, it had the same result spacing as dense execution, so there was no cycle gain. We did not synthesize that sparse variant; we cannot give its hardware-throughput change.

### Evidence
- `../system_verilog/SYSTOLIC_RESEARCH.md` — integrated matched test and isolated tile overhead
- `../benchmark_results/lenet_systolic_20261030/comparison.md`
- `../Lenet_Optimizations.md` — Priority 8 (removed bitmap scheduler)
- `../ideas.md` — separately notes that `matmul_v2` zero skip was removed after worse synthesis results; that is a different experiment from LeNet's all-zero-chunk scheduler and supplies no LeNet sparse-throughput percentage.

## 11 — LeNet · The optimization journey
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
Preserve both aligned graphs and all six milestones. Use the same compact typography as the transformer slides, with restrained teal throughput bars and an amber BRAM line. Values, labels and projection scope stay unchanged; no source footer is added.

### Speaker notes
Read the graphs together: teal is projected whole-chip throughput; amber is BRAM per copy. K parallelism cuts compute time but raises memory demand. Line buffers improve reuse, then pooling and pipelining overlap successive images. Packing and LUT mapping reduce BRAM and permit more resource-feasible copies. The final trained design uses 18.5 BRAM tiles and projects 3.754 million images per second. These projections use each revision's estimated clock; they are not board measurements or a controlled ablation across the historical fixtures.

### Evidence
- `../system_verilog/LENET_BENCHMARK.md` — P8 baseline, Priority 2, Priority 3, full-top 8/8/8 comparison
- `../system_verilog/README_LENET_STREAMING.md` — deterministic compact-memory row and current trained result
- `../system_verilog/README_AUDIO_STREAMING.md` — trained LeNet synthesis (only its LeNet section)

## 12 — Audio · DS-CNN-S on Speech Commands
Duration: 35 seconds | Window: 06:50–07:25

### On slide
- Select DS-CNN-S from Zhang et al., *Hello Edge: Keyword Spotting on Microcontrollers*, Table 7 (2017 preprint; revised 2018).
- Rationale: compact keyword-spotting architecture with separately schedulable spatial filtering and channel mixing.
- Speech Commands V1, 12 labels: yes, no, up, down, left, right, on, off, stop, go, unknown, silence.
- 1-second 16 kHz audio → 49×10 MFCC → Conv 10×4/stride 2/SAME, 64 outputs → four [DW 3×3 + PW 1×1] blocks → average pool → FC 64→12.
- Local test set: 3,209 clips. Reference with fake-quantized activations: 91.74%; exported INT8: 91.27%.
- Paper's 94.4% belongs to its training/evaluation setup, not our RTL checkpoint.

### Visual
Use the transformer slides’ compact typography and top alignment. Retain the waveform, MFCC heatmap, stacked feature maps, four DS blocks, pooling vector and classifier diagram, with consistent thin arrows and smaller labels. Beneath it, align dataset/model rationale on the left with a small reference-versus-INT8 accuracy table on the right.

### Speaker notes
For audio we selected DS-CNN-S from the Hello Edge paper. Speech Commands supplies ten commands plus unknown and silence. Each clip becomes a 49-by-10 MFCC map. A rectangular convolution builds 64 channels, followed by four depthwise-separable blocks, global pooling, and a 12-class head. Our INT8 model scores 91.27 percent on 3,209 test clips. The 91.74-percent reference is already fake-quantized, so it is not a pure FP32 comparison.

### Evidence
- [Zhang et al., Hello Edge, §3.5 and Table 7](https://arxiv.org/html/1711.07128) — primary full-text sections inspected
- `../system_verilog/AUDIO_README.md` — active model, local implementation and measured results
- `../system_verilog/mem/audio/dscnn_s/metrics.json`

## 13 — Audio · Depthwise + pointwise savings
Duration: 30 seconds | Window: 07:25–07:55

### On slide
- Dense 3×3 convolution, 64 input and 64 output channels: 3×3×64×64 = 36,864 weights.
- Depthwise: independent 3×3 spatial filter per channel = 576 weights.
- Pointwise: 1×1 channel mixing = 64×64 = 4,096 weights.
- Total 4,672; 7.89× fewer weights (87.33% reduction), excluding biases and normalization.

### Visual
Use two balanced columns with channel-coloured depthwise and pointwise drawings, matching arrow and label sizes. Three channels stand in for sixty-four; every output has its own weights. Replace oversized numbers with a compact weight-count table and a body-sized 7.89× reduction. No gray schematic footer.

### Speaker notes
Depthwise separable convolution splits spatial filtering from channel mixing. A dense three-by-three, 64-to-64 layer needs 36,864 weights. Depthwise uses 576, then pointwise mixing uses 4,096: together 4,672, about 7.9 times fewer. Arithmetic falls too, but hardware speed still depends on schedule and memory access. The intermediate feature map remains 25 by 5 by 64, so activation storage is still important.

### Evidence
- `../system_verilog/AUDIO_README.md` — DS-CNN-S shape specification
- [Hello Edge §3.5](https://arxiv.org/html/1711.07128) — depthwise/pointwise factorization
- Parameter and MAC-count ratios are direct arithmetic for the repository model dimensions. Counts exclude biases and normalization; the ratio is not measured RTL speedup.

## 14 — Audio · Reuse within each pipeline stage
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
Three evenly spaced engine outlines each contain their layer sequence and a distinct MAC-bank box. Connect engines with short arrows. Below, align sequential reuse and concurrent execution explanations in two columns; show latency and result spacing in one compact table instead of oversized numbers. Pooling retains its own summation unit; the diagram identifies FC as occurring after pooling.

### Speaker notes
Audio uses three independent engines, each with its own MAC bank. Within an engine, successive depthwise and pointwise layers reuse that bank and local buffers. Across engines, different clips overlap. We reuse checked LeNet MAC RTL with address generators for audio's different convolution shapes. Full-map handoffs handle its padding and stride patterns. The current run takes 50,161 cycles for the first clip and 22,161 between results. The registered MAC adds drain cycles; its physical area and timing benefits still need measurement.

### Evidence
- `../system_verilog/AUDIO_README.md` — repository implementation and current registered-MAC results
- `../system_verilog/rtl/audioCNN.sv`
- `../demo lenet audiocnn.md` — audio engine mapping and MAC timing

## 15 — On to Transformers
Duration: 10 seconds | Window: 08:30–08:40

### On slide
- Attention Operation / Masking / Multi-headed / KV Cache
- On to Transformers
- BERT and GPT
- Architecture → Baseline bottlenecks and optimizations → Results

### Visual
A simple section divider with a large left-aligned title, teal model names and generous whitespace, matching the deck’s background and typography.

### Speaker notes
Now we move on to transformers: BERT and GPT. I will first recap the architecture, then explain what motivated our changes to the baseline, and finish with the measured results.

### Evidence
- Section transition introducing the transformer models on the following slide.

## 16 — BERT and GPT: models and shared architecture
Duration: 65 seconds | Window: 08:40–09:45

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
- Why compact? A practical scale for correct RTL, simulation and synthesis; dimensions were not selected by an optimal-size sweep.

### Visual
The existing model comparison table and editable shared-block schematic remain unchanged. Amber arrows carry inputs into residual sums, rather than skipping attention or the FFN. The right bracket marks two logical layers.

### Speaker notes
We started with a compact BERT for SST-2 sentiment classification. The dimensions were a practical starting point, not the outcome of a size sweep: two layers, width 64 and four heads. SST-2 gives us a binary task while still exercising the encoder. The aim was correct RTL with manageable simulation and synthesis. We then used the same building blocks for a small GPT on TinyStories. As a quick recap: embeddings enter multi-head attention, then residual plus normalization, the feed-forward network, and another residual plus normalization. BERT uses bidirectional attention and a CLS classifier; GPT uses causal masking and a next-token head. One physical block runs the two logical layers with different weights. The RTL is modular, so adding decoder layers can reuse the existing attention, FFN and normalization blocks. We would still need to extend the layer controller, layer indexing and per-layer storage, then verify the deeper configuration.

### Evidence
- `../system_verilog/include/bert_params.svh` and `../system_verilog/include/gpt_params.svh` — topology and vocabulary sizes.
- `../system_verilog/rtl/transformer_block.sv` — attention, FFN, residual and LayerNorm order.
- `../system_verilog/rtl/gpt_decoder_top.sv` — reusable physical decoder block, but explicit `S_DEC_L0` / `S_DEC_L1` states and a one-bit layer ID. `transformer_block.sv` also accepts a one-bit layer ID; increasing `NUM_LAYERS` alone does not implement arbitrary depth.
- `../system_verilog/python/weight_gen/train_bert.py` and `../system_verilog/python/weight_gen/train_tinystories.py` — datasets and trained tokenizers.
- [Stanford SST documentation](https://github.com/stanfordnlp/sentiment-treebank) — binary versus five-class sentiment labels. The simpler task is a presentation rationale, not a measured SST-1/SST-2 hardware comparison.

## 17 — 1 · Share hardware when jobs do not overlap
Duration: 50 seconds | Window: 09:45–10:35

### On slide
- An earlier pre-sharing hierarchy showed three physical LayerNorm instances for embedding, LN1 and LN2. Across two logical layers they run as five non-overlapping calls, so one physical LayerNorm unit can serve them all. The categories group changes by motivation, rather than chronological implementation order.
- Matched sharing revision: BERT LUTs **109,922 → 79,191 (−28.0%)**, DSPs **640 → 512 (−20.0%)**, cycles **64,060 unchanged**; GPT LUTs **107,205 → 76,135 (−29.0%)**, DSPs **448 → 320 (−28.6%)**, cycles unchanged. Include both models' DSPs as rows in the resource table.
- Matched FFs: BERT **38,474 → 31,959 (−16.9%)**; GPT **39,552 → 33,068 (−16.4%)**, reflecting removal of duplicated register state.
- The displayed report is an earlier pre-sharing snapshot (111,310 top-level LUTs), not the 109,922-LUT before row of the matched revision.

### Visual
Compact LUT comparison table on the left; a shared datapath and five-call schedule on the right. The saved hierarchy excerpt sits below, with a short provenance caption. Typography follows the architecture slide; no oversized metric headlines.

### Speaker notes
The LUT count was higher than we expected for a small model. The hierarchy report revealed three separate LayerNorm units; the accompanying netlist analysis also traced variance logic into the parent hierarchy. Together, normalization was a major area cost. But these units never needed to run together. We replaced them with one unit and selected the input and parameters for each of five calls. LUTs fell by 28 percent for BERT and 29 percent for GPT. Removing duplicated registers also cut FFs by 16.9 and 16.4 percent, respectively. The matched cycle counts were exactly unchanged. The report image is an earlier snapshot. In a larger design, the same principle applies within a group of non-overlapping calls, rather than necessarily sharing globally.

### Evidence
- `../Transformer_Optimizations.md` — T15 shared LayerNorm matched BERT/GPT results and five sequential jobs. The documented counts are exactly cycle-identical: BERT 64,060 and GPT 52,087. Its netlist analysis attributes additional variance logic to the parent hierarchy; the displayed hierarchy excerpt alone does not establish the complete LayerNorm cost.
- `../benchmark_results/transformers_20261031_current/bert/utilization_hierarchical.rpt` and `assets/bert_layernorm_report_excerpt.png` — earlier report and rendered excerpt; distinct from the matched revision.

## 18 — 2 · Parallelize the dominant computation
Duration: 45 seconds | Window: 10:35–11:20

### On slide
- The FFN occupied **69% of BERT cycles** and **57% of GPT cycles**, yet only about 3% of LUTs. This made it the right place to spend extra arithmetic.
- `K_PAR=2` reduces two adjacent activation-weight terms per cycle. One packed activation read supplies both values; dual-port BRAM supplies two weight rows. Accumulation, bias, requantization and output remain bit-exact.
- Matched full runs: BERT **97,848 → 64,060 cycles (−34.5%)**; GPT **72,527 → 52,087 (−28.2%)**. LUTs rise about **1.5%** and FFs about **0.6%** in both models; BRAM and DSP count are unchanged. Matched FFs: BERT **41,896 → 42,164**; GPT **43,100 → 43,365**.

### Visual
Bars labelled “Cycles spent in the FFN” and a matched cycle table on the left; two operand pairs, parallel multipliers, an adder and the unchanged accumulator on the right. Metrics use body-sized table text.

### Speaker notes
Area was only one bottleneck. In the simulation waveforms, the FFN occupied long stretches of execution; the measured profile put it at 69 percent of BERT cycles and 57 percent of GPT cycles. That motivated spending a little more hardware there. As discussed in the CNN section, K_PAR processes multiple terms of a dot product in parallel. We brought that same idea into the transformer FFN: with K_PAR equal to two, each output lane accumulates two products per cycle. One packed activation read and two weight-memory ports feed the calculation. Complete-run cycles fall by 34.5 and 28.2 percent, for about 1.5 percent more LUTs and 0.6 percent more FFs. BRAM and DSP counts stay unchanged, and checked outputs match.

### Evidence
- `../Transformer_Optimizations.md` — T13 profile (69% BERT / 57% GPT), hardware mapping and matched full-top measurements.
- `../system_verilog/demo/TRANSFORMER_OPT_EXPERIMENTS.md`, BERT/GPT flow views — waveforms show long FFN state intervals. These demo traces are different revisions/scopes from the pre-T13 percentage profile; do not assign their durations to that baseline.
- `../system_verilog/rtl/ffn_core.sv` and `../system_verilog/rtl/packed_row_ram_2r.sv` — implemented two-way reduction and two-read weight storage.

## 19 — 3 · Shorten the critical path
Duration: 45 seconds | Window: 11:20–12:05

### On slide
- After earlier optimization, one 23÷13-bit softmax divide was the longest single-cycle path. The first timing-closing iterative milestone reused a six-step restoring-divider stage for **four cycles**.
- Matched BERT post-synthesis critical period **16.074 → 7.537 ns**; complete-run cycles **97,754 → 97,853 (+99, +0.10%)**. Exact integer quotient and bit-exact regression were retained.
- Matched BERT FFs: **43,468 → 46,354 (+2,886; +6.6%)**. The iterative divider retains intermediate state in registers.
- This slide isolates the measured four-cycle clock-versus-cycle tradeoff. Routed validation is presented with the final combined results on slide 22.

### Visual
Compact critical-period and cycle table on the left, followed by the +99-cycle tradeoff. On the right, a restoring-divider stage feeds remainder/quotient registers and a feedback arrow shows iterative reuse. The clock tradeoff is explained without a large numeric headline.

### Speaker notes
Cycle profiling tells us where execution time goes; timing reports tell us what limits the clock. Here the softmax divide was the longest path. We kept the integer calculation exact but reused a shorter divider stage across four cycles. The same division work is spread across clock edges, so less logic must settle within one cycle. The estimated critical period falls from 16.074 to 7.537 ns, while the complete BERT run gains only 99 cycles. Retaining intermediate divider state raises FF usage by 6.6 percent. At a fixed clock this improves timing closure, not cycle count.

### Evidence
- `../system_verilog/TRANSFORMER_BENCHMARK.md` — T12/T12b post-synthesis path, exactness, cycles and separately routed timing.
- `../Transformer_Optimizations.md` — T12/T12b notes on the iterative divider and four-cycle comparison.

## 20 — 4 · Remove intermediate storage and copying
Duration: 45 seconds | Window: 12:05–12:50

### On slide
- Lead example: score groups now feed softmax as matmul produces them, removing four intermediate score RAMs and the reread stage. In its matched six-cycle-divider comparison, BRAM falls **149 → 131** for BERT and **135.5 → 117.5** for GPT: **18 tiles per model**. BERT also saves **603 cycles**; GPT saves **140**.
- Supporting examples from separate revisions: direct writes to Kᵀ remove the K copy/transpose (**eight BRAM tiles per model**); one packed X RAM removes activation reloads and private head copies (**six BRAM tiles per model**).
- These separate matched improvements are not additive.

### Visual
A compact score-delivery comparison and two supporting examples occupy the left column. Aligned vertical before/after paths on the right show the removed score RAM.

### Speaker notes
Next we looked at movement that did no useful computation. Matmul wrote scores into RAM, then reread them for softmax. Direct delivery removes that intermediate store: softmax starts when the row is complete, and can overlap the next row’s score computation. This saves 18 BRAM tiles per model, plus 603 BERT cycles and 140 GPT cycles in the matched comparison. Direct K-transpose writes and shared packed activations apply the same idea elsewhere. The tradeoff is tighter producer-consumer coordination. These figures come from separate matched comparisons.

### Evidence
- `../Transformer_Optimizations.md` — T19 direct scores on the same divider setting, T16 direct Kᵀ, T17 packed X matched revisions.
- `../system_verilog/rtl/attention_core.sv`, `../system_verilog/rtl/matmul_v2.sv` and `../system_verilog/demo/TRANSFORMER_OPT_EXPERIMENTS.md` — implemented path and activation trace.

## 21 — 5 · Skip unnecessary work
Duration: 55 seconds | Window: 12:50–13:45

### On slide
- **BERT:** earlier layer computes all rows. The final layer computes only the CLS query and output, retaining every token's K/V context.
- Paired demo: **103,903 → 58,147 cycles; 44.0% fewer cycles**. Baseline computes all final-layer rows; CLS features and logits match.
- **GPT:** compute the new token's Q/K/V, append its K/V to the cache, and reuse earlier K/V for attention.
- Paired demo: **529,795 → 44,885 cycles; 91.5% fewer cycles**. Six prompt tokens plus five generated tokens; generated IDs match.
- Explicit GPT baseline: **recompute all 32 padded rows each step**.

### Visual
Two compact, aligned diagrams each show one query, the retained K/V context, attention, and a simple output label. BERT keeps all tokens' K/V; GPT highlights the newly appended cache row. A single small comparison table below both diagrams holds the baselines, cycle counts, and 44.0% / 91.5% reductions at body-text size. No standalone metric headlines.

### Speaker notes
The last category uses what each model actually consumes. BERT’s classifier needs only CLS, so we compute only the final layer’s CLS output. Earlier layers still process every token, and final-layer keys and values retain the full context. The paired demo saves 44 percent of cycles with matching logits. GPT uses causal attention, so previous tokens’ keys and values remain reusable when a new token arrives. We cache them and compute the new row. Our demo saves 91.5 percent, but its uncached baseline recomputes all 32 padded rows each step. That percentage belongs to this comparison; it is not an additional gain to multiply into the final results.

### Evidence
- `../system_verilog/demo/TRANSFORMER_OPT_EXPERIMENTS.md` — CLS-only build-time comparison and KV-cache runtime comparison.
- `../demo_transformer/waves/bert_nocls/simulation.log` and `../demo_transformer/waves/bert_current/simulation.log` — 103,903 versus 58,147 cycles; matching CLS features/logits.
- `../demo_transformer/waves/gpt_nokv/simulation.log` and `../demo_transformer/waves/gpt_current/simulation.log` — 529,795 versus 44,885 cycles; matching generated IDs.
- `evidence_snapshot.json` — archived demo metrics; BERT reduction 44.037227% and GPT reduction 91.528%.
- BERT changes the last-layer flag in a separate build; it is not a runtime mode switch. Its final Q, scores, AV, output projection, FFN and both LayerNorm calls compute row 0; K/V retain all 32 rows. GPT prompt processing fills the cache before generation.

## 22 — Results · Did the optimizations survive place and route?
Duration: 55 seconds | Window: 13:45–14:40

### On slide
| Cumulative full-top RTL metric | BERT baseline → final | Reduction | GPT baseline → final | Reduction |
|---|---:|---:|---:|---:|
| Cycles / complete run | 97,622 → 58,149 | 40.4% | 72,390 → 44,887 | 38.0% |
| LUTs / post-synthesis | 187,618 → 73,334 | 60.9% | 284,092 → 70,126 | 75.3% |
| FFs / post-synthesis | 52,395 → 32,658 | 37.7% | 51,828 → 34,745 | 33.0% |
| BRAM tiles / post-synthesis | 178 → 116 | 34.8% | 164.5 → 102.5 | 37.7% |
| DSPs / post-synthesis | 2,176 → 512 | 76.5% | 2,176 → 320 | 85.3% |
- Workloads: BERT one classification; GPT six prompt plus five generated tokens.
- **Both meet 100 MHz after routing**, with positive hold slack and zero routing errors.
| Model | Routed setup slack | Limiting path: shared LayerNorm |
|---|---:|---|
| BERT | +2.516 ns | LayerNorm – normalization step |
| GPT | +2.504 ns | LayerNorm – variance calculation |
- Next timing bottleneck: LayerNorm arithmetic and its interconnect.
- Post-synthesis resource ceiling: **23 BERT or 24 GPT copies**, each model alone. Excludes integration overhead; not board-tested.
- P16, XCU250, Vivado 2022.1; 10 ns target.

### Visual
A compact five-row cumulative table above a routed-timing table. Use teal emphasis for the percentage reductions beside each model’s baseline and final values, a modest 100 MHz headline, and name the two LayerNorm paths. Below the resource table, show the projected capacity of 23 BERT or 24 GPT copies, each model alone. Keep post-synthesis resource comparisons distinct from separate physical implementation results.

### Speaker notes
Finally, the cumulative comparison shows 40.4 percent fewer BERT cycles and 38.0 percent fewer GPT cycles, alongside the resource reductions in the table. FFs also fall by 37.7 percent for BERT and 33.0 percent for GPT. The post-synthesis resource budget projects up to 23 BERT copies or 24 GPT copies on the XCU250, each model alone. That is a resource ceiling before integration overhead, not a verified multi-copy implementation. We used 100 MHz as a common benchmark target across models and revisions. Our objective was to reduce resources and execution cycles while meeting that timing constraint. Separate routed checks pass setup and hold, with about plus 2.5 ns setup slack and no routing errors. Shared LayerNorm now limits timing. This is not the maximum clock: a separate GPT run targeting 6 ns reached a 6.052 ns timing estimate, missing by 0.052 ns. These are implementation results, not measured board throughput.

### Evidence
- `../Transformer_Optimizations.md` — cumulative T0/current tables, and BERT/GPT final implementation summaries.
- `../system_verilog/TRANSFORMER_BENCHMARK.md` — full-top cycle/resource data and routed critical paths.
- `../system_verilog/GPT_PLACE_AND_ROUTE.md` — GPT routed timing and scope.
- The paired demos report 58,147 / 44,885 cycles; full-top counters report 58,149 / 44,887. Their two-cycle differences are counter conventions, not improvements.
- GPT's cumulative baseline already uses caching; do not apply the 91.5% paired reduction to its baseline again. The cumulative history includes several changes beyond the examples shown.
- Copy estimate: take the minimum whole-copy count across 1,728,000 LUTs, 3,456,000 FFs, 2,688 BRAM tiles and 12,288 DSPs. BERT limits are 23 / 105 / 23 / 24; GPT limits are 24 / 99 / 26 / 38. Counts use the post-synthesis totals displayed above, matching `../system_verilog/TRANSFORMER_BENCHMARK.md`, “Current design (T13–T20)”. Assume shared host I/O rather than separate external pins per copy; shell/control overhead, bandwidth, power and multi-copy routing/timing are not included.
- Route runs have their own resource totals; the table deliberately retains the standalone post-synthesis cumulative comparison. Do not pair unrelated synthesis WNS with routed timing. Routed hold slack is +0.009 ns BERT / +0.005 ns GPT.
- BERT's critical path is `rsqrt_addr_reg → pp_in_data_reg[38]` (59.3% routing); GPT's is `mean_val_reg → vsum_reg` (66.6% routing). The 10 ns constraint is a comparison target, not a proven maximum clock or a standard.
- The separate GPT 6 ns target run reached a 6.052 ns timing estimate (WNS −0.052 ns), narrowly missing the tighter constraint; see `../system_verilog/GPT_PLACE_AND_ROUTE.md`, “6 ns target”.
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
