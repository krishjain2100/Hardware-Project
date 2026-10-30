> **Historical document.** This describes the retired 40×100 two-convolution AudioCNN. The active paper-defined DS-CNN-S model and commands are in [AUDIO_README.md](AUDIO_README.md). Its measurements do not apply to DS-CNN-S.

# Trained AudioCNN: continuous inference and resource-aware pipelining

This extends the LeNet work to `rtl/audioCNN.sv`. The objective is **resource-feasible copies × sustained samples/second per copy**, on XCU250 `xcu250-figd2104-2L-e`, Vivado 2022.1, with a 100 MHz synthesis target. Because the original design misses that target, matched timing-qualified comparisons use a common 80 MHz; 100 MHz rates are reported only for points whose timing estimate supports them. A sample is one already-preprocessed, one-second audio clip, represented by a 40×100 log-mel tensor. This is CNN inference throughput; WAV decoding, feature extraction and host transport are outside the RTL measurements.

## Selected pipeline

The trained WAV scripts select **P=16, C1_K_PAR=3, C2_K_PAR=6, two shared slots, MEMORY_OPT=2 and output backpressure enabled**. Both convolutions overlap different samples with the FC tail. An arbitrarily long stream reuses the two slots; it is not limited to a pair of inputs. The final output stage uses a balanced argmax tree. Raw RTL defaults retain P16/3/3 ROM packing, three slots and automatic result retirement for compatibility; instantiate explicit parameters or use the trained scripts. This work benchmarks the direct CNN tops; the existing unified wrapper still uses its legacy ROM paths and shifts.

```text
Host -> two input slots -> Conv1/ReLU/Pool1 -> two Pool1 slots
     -> Conv2/ReLU/Pool2 -> two Pool2 slots -> word copy -> FC1 -> FC2/argmax -> Host
```

Conv2 streams committed Pool1 words while Conv1 is still producing the same clip. Separately, the convolution front end processes a later clip while the FC tail processes an earlier clip. The final default command's four-clip test recorded **34,716 cycles of cross-sample convolution/FC overlap**. Finite slots are reused on result acceptance; they do not limit the total number of clips.

<!-- CHIP_TABLE_START -->
## Whole-chip AudioCNN throughput: filling the XCU250

This is the user's objective: **fill the FPGA with independent copies of AudioCNN**, then multiply the number of copies by each copy's sustained clip rate. Each row uses the same trained model. The common comparison clock is **80 MHz**, because the original design fails the 100 MHz timing target.

```
copies = min_resource floor(device_capacity / resources_per_AudioCNN)
whole_chip_clips_per_second = copies × clock_Hz / measured_completion_interval
```

The copy bound checks LUTs, registers, BRAM, DSPs, LUT-memory, carry/mux resources and URAM. Zero consumption imposes no limit. These numbers assume the whole device is devoted to AudioCNN, not a mixture with LeNet.

| Design | BRAM tiles / copy | Copies / limiting resource | Sustained cycles / clip | Whole-chip clips/s at 80 MHz | Speedup |
|---|---:|---|---:|---:|---:|
| Original AudioCNN P16 3/3 | 63 | 42 / BRAM | 36,554 | **91,919** | **1.000×** |
| Stream P16 3/3, three slots; serial argmax | 59.5 | 45 / BRAM | 19,323 | **186,306** | **2.027×** |
| Stream P16 3/4, two slots; serial argmax | 53 | 50 / BRAM | 14,529 | **275,311** | **2.995×** |
| Final P16 3/6, two slots; balanced argmax | 53 | 50 / BRAM | 12,056 | **331,785** | **3.610×** |

For the final design, **50 copies × (100,000,000 / 12,056) = 414,731 audio clips/s at 100 MHz**, which its post-synthesis timing supports. Its estimated maximum clock is **183.45 MHz**, giving a separate theoretical resource-bound rate of **760,835 clips/s**. Do not substitute this estimated clock rate into the fixed-clock comparison above.

These are **resource-arithmetic throughput bounds**, not a routed multi-copy FPGA or measured board rates. Ingress/egress logic, routing, clock distribution, WAV preprocessing and host bandwidth are not included. Clips arrive as preprocessed 40×100 tensors.

<!-- CHIP_TABLE_END -->

## Training and numerical contract

Both models now have actual trained weights in this workspace:

| Model | Dataset / split | Quantized test accuracy | Training |
|---|---|---:|---|
| LeNet | MNIST standard 60,000 train / 10,000 test | 9,698 / 10,000 = **96.98%** | 5 epochs, seed 2026 |
| AudioCNN | mini Speech Commands; 6,278 train / 793 validation / 929 test | 712 / 929 = **76.64%** | 15 epochs, seed 2026; select checkpoint by validation accuracy |

Audio classes 0..7 are `yes, no, up, down, left, right, go, stop`. Logits 8/9 remain reserved; there are no trained unknown/silence examples, and they must not be presented as validated detectors. Accuracy is over all ten output logits. Audio splits use `SHA256(speaker_id)[:8] % 10`: 0..7 training, 8 validation, 9 test, where the speaker ID is the filename prefix before `_nohash_`. Thus clips from the same speaker cannot appear across splits. This is our reproducible split of the mini subset, **not** the official full Speech Commands benchmark partition.

[`train_audio_weights.py`](python/weight_gen/train_audio_weights.py) is new. It trains the exact two-convolution/64-hidden-unit topology, uses the existing 0..31 log-mel preprocessing, and explicitly converts NCHW tensors to HWC before FC1. It uses rounded signed INT8 weights, rounded INT32 biases, and straight-through gradients through the integer forward pass. The post-activation shifts are **1/3/5** for Audio Conv1/Conv2/FC1; LeNet uses **0/2/4/3**. Requantization rounds `(acc + 2^(shift-1)) >> shift`, saturates to INT8, then applies ReLU. FC2 exposes raw INT32 logits. Changing packing factors does not change model values.

The trained audio checkpoint and its independent NumPy integer model produce identical logits on all 12 selected held-out clips. RTL tests then compare every pooled word and all ten logits against this reference. LeNet's image validator independently decodes exported ROMs and checks every logit. Test accuracy above is Python quantized-model evaluation; the RTL validation subset is explicitly smaller.

The learned weights happen to have small magnitudes (Audio layers lie within -4..3); storage and logic mapping can depend on the ROM contents. These measured trained-ROM resources are neither full-range random-weight estimates nor a bound for every future checkpoint. No explicit INT4 datapath or sparsity skipping was introduced.

## Why this AudioCNN structure? Research basis and local choices

**This exact 8/16-channel, 3×3, 64-hidden-unit network was inherited from the repository's AudioCNN, not copied from a paper or chosen by an architecture search in this work.** We kept its layer topology fixed so that the before/after experiment measures hardware scheduling and storage changes on the same trained model. The papers below support the architectural family and identify its limitations; the exact dimensions remain local engineering choices.

The closest precedent is Sainath and Parada's **[Convolutional Neural Networks for Small-footprint Keyword Spotting](https://www.isca-archive.org/interspeech_2015/sainath15b_interspeech.pdf)**, Interspeech 2015, §§2–3 and Table 1. It uses 40-dimensional log-mel features and studies time–frequency convolutions, pooling, and a two-convolution classifier with dense stages. Its filters, widths, low-rank layer, context window and output targets differ from ours. This supports using a small 2D CNN for keyword classification, **not** claiming that the paper validates our exact 3×3/8/16/64 configuration.

Zhang et al.'s **[Hello Edge: Keyword Spotting on Microcontrollers](https://arxiv.org/abs/1711.07128)**, §§3.2, 3.5 and 4, discusses CNN feature maps, ReLU/pooling, and architecture selection under memory/compute budgets. It also evaluates depthwise-separable models with an average-pooling classifier head. This supports measuring accuracy and hardware cost together, rather than treating our dimensions as universally best. Its MFCC features, dataset/classes and evaluation platform differ from this experiment.

### Layer-by-layer rationale

The following explanations are our engineering interpretation of the retained topology. Parameter/MAC counts are calculated directly from this repository's shapes; MACs exclude bias, pooling and activation operations.

| Retained block | Output shape | Weights / MACs per clip | Why it is a reasonable implementation baseline; tradeoff |
|---|---|---:|---|
| Log-mel input | 40×100×1 | No learned weights | Time and frequency are explicit axes for local convolutions. Our 25 ms / 10 ms preprocessing produces 98 frames for one second, padded to 100. The exact padding and per-clip 0..31 normalization are local choices, not a paper's prescribed quantizer. |
| Conv1, 3×3, 8 channels | 38×98×8 | 72 / 268,128 | Learn several local patterns with a small kernel and short line buffers. Eight outputs fit eight physical lanes without padding; at P=16 we trim the unused lanes. Eight channels and valid padding keep the existing interface and resource footprint; no accuracy sweep proves eight optimal. |
| ReLU + MaxPool 2×2 | 19×49×8 | 0 learned weights | ReLU supplies a cheap nonlinear operation. Pooling reduces 29,792 activation bytes to 7,448 before Conv2, easing its work/storage. Pooling also discards detail, and time/frequency are not interchangeable axes; symmetric 2×2 pooling is an inherited implementation choice. |
| Conv2, 3×3, 16 channels | 17×47×16 | 1,152 / 920,448 | Combine the first layer's eight feature channels after downsampling. Sixteen outputs fill P=16 lanes; each output reduces 72 terms. Doubling the channel count increases representational capacity but widens the MAC/weight paths. The chosen width was not established by a model search. |
| ReLU + MaxPool 2×2 | 8×23×16 | 0 learned weights | Reduce FC1's input from 12,784 to 2,944 elements. Odd final rows/columns are dropped. Fused streaming pooling avoids storing full convolution maps; this fusion was already in the baseline. |
| HWC flatten + FC1, 64 units + ReLU | 64 | 188,416 / 188,416 | Combine features from the whole clip while preserving spatial/time position. It reuses `mlp_core`, and 64 outputs form four P=16 groups. This is the expensive choice: FC1 holds **99.02% of all 190,280 weights**, and its weight ROM consumes **43 of the final 53 BRAM tiles**. We retained it to preserve the network in the hardware comparison, not because it is memory-optimal. |
| FC2, 64→10, raw logits + argmax | 10 | 640 / 640 | Preserve the shared ten-logit classifier interface: eight trained commands, two reserved outputs. Argmax of logits equals argmax after softmax, so hardware classification does not need exponentiation/division. A 64→8 head would be a different interface/model; the two extra outputs are not validated unknown/silence detectors. |

There are 98 additional bias parameters. The two convolution/pool stages give each final pooled feature a **10×10 input-bin receptive field** with a four-bin stride, by direct kernel/stride accounting. FC1 connects these local features across the full remaining feature map. A shallow small-kernel front end is therefore a capacity/coverage tradeoff, not automatically the best acoustic model.

Choi et al.'s **[Temporal Convolution for Real-Time Keyword Spotting on Mobile Devices](https://www.isca-archive.org/interspeech_2019/choi19_interspeech.html)**, Interspeech 2019, §2, explicitly examines limited frequency coverage in shallow 2D small-kernel networks and proposes temporal convolutions with spectral features treated as channels. It provides a useful counterpoint to our 2D baseline; its residual architecture and phone latency results are not results for this FPGA.

### What would need a new model experiment?

A promising next experiment, motivated by Hello Edge's pooling head, is **global average pooling before the classifier**. For our current 16-channel Pool2 map, that would change FC1 from 2,944→64 to 16→64: **188,416 → 1,024 FC1 weights**, a 184× matrix-size reduction. This arithmetic is our counterfactual, **not an implemented or accuracy-validated result**. It removes position information and changes the model; simply pooling the current trained activations would not preserve predictions. It needs new training, held-out-speaker accuracy evaluation, quantization/export validation, and matched RTL synthesis. Depthwise-separable or temporal-convolution backbones would likewise require new kernels/model training rather than just changing a scheduler parameter.

We do not directly compare our 76.64% accuracy with these papers: datasets, labels, preprocessing, model sizes and training protocols differ. Our “continuous pipeline” processes independent complete clips; it does not implement the papers' full always-on wake-word segmentation or posterior-smoothing systems.

### Architecture references and evidence inspected

- **Tara N. Sainath and Carolina Parada**, *Convolutional Neural Networks for Small-footprint Keyword Spotting*, Interspeech 2015, pp. 1478–1482, DOI [10.21437/Interspeech.2015-352](https://doi.org/10.21437/Interspeech.2015-352). Full primary-source PDF inspected, especially §§2–3 and Table 1.
- **Yundong Zhang, Naveen Suda, Liangzhen Lai and Vikas Chandra**, *Hello Edge: Keyword Spotting on Microcontrollers*, [arXiv:1711.07128](https://arxiv.org/abs/1711.07128), 2017 preprint, v3 revised February 2018. Full text inspected, especially §§3.2, 3.5 and 4; not represented here as a verified conference publication.
- **Seungwoo Choi, Seokjun Seo, Beomjun Shin, Hyeongmin Byun, Martin Kersner, Beomsu Kim, Dongyoung Kim and Sungjoo Ha**, *Temporal Convolution for Real-Time Keyword Spotting on Mobile Devices*, Interspeech 2019, pp. 3372–3376, DOI [10.21437/Interspeech.2019-1363](https://doi.org/10.21437/Interspeech.2019-1363). [Full paper](https://arxiv.org/abs/1904.03814) and primary proceedings metadata inspected; §2 and Figure 2 establish the architecture comparison.

## Hardware changes and tradeoffs

| Decision | Why | Cost / constraint |
|---|---|---|
| Independent ordered Conv1, Conv2 and FC-tail cursors | Process different clips concurrently, repeatedly reusing bounded storage | Queue ownership, IDs and watermark registers; more resident activation memory than the single-sample baseline |
| Shared depth within each activation boundary | One read port and one write port serve different sample regions | Input/Pool1/Pool2 remain separate memories because the boundaries have simultaneous independent accesses |
| Slot retained until result acceptance | Prevent producer overwrite while an earlier consumer is stalled | Conservative lifetime; slot count must be measured against full latency and stage interval |
| Power-of-two slot stride | Concatenate slot index with local address | Some unused addresses, avoiding multiplication in the address path |
| Distributed biases, Conv1/Conv2/FC2 weight ROMs, and FC2 input | Avoid wasting block RAM on shallow memories | More LUTs; selected by `MEMORY_OPT=2`; mode 0 keeps block mapping |
| Keep FC1 weights and FC1 input in block RAM | Audio FC1 has 188,416 weights and 2,944 input bytes; it is much larger than LeNet's tiny FC inputs | BRAM remains a potential limit; copying LeNet's entire small-memory policy would consume too much LUT RAM |
| Fast HWC word copy before FC1 | When PC2 divides 16, pooled words already match FC1 input words; copy one synchronous RAM word per cycle | FC1 retains a private input RAM; the tail still includes a short copy, and padding-lane cases retain `flatten_hwc` |
| Per-layer reduction factors | Widen only a stage that limits steady-state throughput | Wider MAC/ROM paths cost LUTs and can hurt the number of replicas |
| Balanced masked argmax tree | Replace the original ten-comparison serial chain with logarithmic tree depth while preserving signed comparisons and lowest-class tie breaking | Some parallel comparator/mux logic; no extra cycles or changed logits |
| Result backpressure | Hold logits, class and ID until consumed | A stalled result blocks the serial FC tail and eventually admission |

Already-present optimizations retained: line buffers, sliding windows, streamed requantization/ReLU/pooling, physical lane trimming, committed-Pool1-word guarding and multiply-by-one removal. These are not credited as new changes.

### Deliberate limits and next experiments

FC1 still owns a private activation RAM. Reading FC1 operands directly from the selected Pool2 slot could remove the copy and one 2,944-byte buffer, but requires an external-memory mode in the shared `mlp_core` with verified synchronous read/lane alignment. That extension is not implemented here. Independent per-boundary slot release could also reduce residency; current ownership remains conservative. No multi-pumped BRAM clock, new precision, pruning or sparse skip mechanism is introduced. The sweep is a measured candidate comparison, not an exhaustive claim of global optimality.

### Timing correction found by synthesis

The trained original AudioCNN reports **WNS -1.525 ns** against 10 ns: its estimated critical period is **11.525 ns**, or **86.77 MHz**. The path runs from FC2's output mask to `pred_class`; the original combinational loop chains ten class comparisons. Hence its normalized 100 MHz cycle rate is not a timing-qualified hardware rate.

The final Audio RTL uses `argmax_tree.sv`: a power-of-two padded, masked comparison tree, selecting the left (lower-index) candidate on equal signed values. Group winners then update the running maximum with strict greater-than, preserving earlier classes on cross-group ties. No pipeline stage is added, so latency and steady-state interval remain unchanged. The tree test exhausts masks for 1/5/8/10 lanes with negative ties, signed extrema and random values; full trained-model tests check partial FC2 groups at P=8 as well as P=16. This is an ordinary reduction-tree transformation, not a paper-specific algorithm. Pre-tree synthesis candidates are explicitly labelled in the comparison.

## Interface

`input_ready` means the host may write the next sample's complete packed words. Write all `ceil(4000/P)` words before pulsing `start`; `start && input_ready` admits that sample. `in_group_mask` does not implement partial-byte updates, so provide complete words (zero unused lanes in the last word). `busy` means at least one sample is allocated, and is not the admission signal.

`OUTPUT_BACKPRESSURE=1` enables `result_valid/result_ready`; while stalled, all logits, `pred_class` and the 32-bit `result_id` remain stable. IDs start at zero after reset, remain ordered, and wrap after 2^32 admissions. `done` pulses for a newly available result. Compatibility default `OUTPUT_BACKPRESSURE=0` auto-retires results for old single-sample callers. The trained stream runner enables the handshake. Reset cancels all in-flight samples; stale RAM data is inaccessible until new writes and committed-word counts authorize it.

The stream accepts an unlimited total number of samples with bounded resident slots. The host must obey readiness; it cannot overwrite a full queue. A chip filled with CNNs still needs ingress/egress bandwidth and routing resources.

## Reproduce training and predictions

From the repository root, with PyTorch/NumPy available in `.venv` or `python3`, and Icarus Verilog installed:

```bash
# The dataset is already cached in this workspace; this fetches it elsewhere.
python3 system_verilog/preProcess/fetch_speech_commands.py --per-class 2
bash system_verilog/run_train_audio_weights.sh
bash system_verilog/run_train_weights.sh --download

# Arbitrarily many WAVs; the runner prints the class and saves every logit.
bash system_verilog/run_audio_cnn.sh path/to/one.wav path/to/two.wav path/to/three.wav

# Arbitrarily many PNGs; default P=8, factors 5/8/3, three reusable slots.
bash system_verilog/run_lenet_image.sh \
  system_verilog/data/mnist/test_00001_digit_2.png \
  system_verilog/data/mnist/test_00002_digit_1.png \
  system_verilog/data/mnist/test_00003_digit_0.png
```

LeNet prints all ten logits, the predicted digit, first latency and completion spacing. Audio prints the path, predicted command and timing; all ten logits per sample are in `system_verilog/out/audio_stream/simulation.log`. LeNet logs are in `system_verilog/out/lenet_images/`. `RESULT_DIR` overrides either location; use separate directories for separate audio runs. The LeNet input preparation uses fixed temporary memory names, so run LeNet image invocations sequentially.

Training writes `system_verilog/mem/audio/trained/{checkpoint.pt,weights.npz,metrics.json,history.json}` and `system_verilog/mem/lenet/trained/p8_k5_8_3/`. These large/generated artifacts are ignored by Git but remain in this workspace; scripts and metrics retained with benchmark artifacts make the runs reproducible. LeNet's raw RTL compatibility defaults remain unchanged; the user-facing training/image scripts select the recommendation.

`AUDIO_WEIGHTS` selects another exported NPZ; `LENET_ROM_DIR` selects another LeNet ROM directory. The Audio generator reads quantization shifts from the trained export and passes them to RTL. LeNet checks the packing/shift metadata when present. `P`, `C1_K_PAR`, `C2_K_PAR`, `AUDIO_SLOTS`, `MEMORY_OPT` control Audio experiments. `STALL=1 RESET_MID=1` enables input bubbles, long output stalls, stable-output checks and reset with work in flight.

The old deterministic synthetic Audio regression is now explicit:

```bash
bash system_verilog/run_audio_cnn.sh --synthetic
```

It verifies arithmetic/layout but is not trained inference. Trained user-facing runs never silently regenerate synthetic weights.

## Measured functional sweep

All rows use the same trained Audio checkpoint. Every reported interval is constant across the listed clips, not just one selected pair. Results are from the direct full-top self-checking RTL simulation.

| Configuration | Clips checked | First latency, cycles | Sustained interval, cycles | Per-core samples/s, 100 MHz |
|---|---:|---:|---:|---:|
| Original single-sample, P16 3/3 | 12 | 36,302 | 36,554 | 2,735.7 |
| Stream, P16 3/3, three slots | 12 | 32,991 | 19,323 | 5,175.2 |
| Stream, P16 3/4, three slots | 12 | 28,197 | 14,529 | 6,882.8 |
| Stream, P16 3/4, two slots | 8 | 28,197 | 14,529 | 6,882.8 |
| Stream, P16 3/6, three slots | 12 | 23,819 | 12,056 | 8,294.6 |
| Stream, P16 3/6, two slots | 12 | 23,819 | 12,056 | 8,294.6 |
| Stream, P8 3/3, two slots | 8 | 64,191 | 38,499 | 2,597.5 |

Two slots sustain the same interval as three at both 3/4 and 3/6; they reduce activation-memory residency. At 3/6, first latency is 23,819 cycles and the interval is 12,056: two intervals cover the conservative slot lifetime plus the 250-word host upload under the tested ready/valid schedule. This is a small scheduling margin, not permission to ignore input stalls. With bubbles or output backpressure, correctness holds but throughput can fall.

Why 3/6: Conv1 has only three HWC terms per kernel row, so K=3 already consumes that row in one reduction cycle. Conv2 has 3×8=24 terms per kernel row; K=4 needs six chunks and K=6 needs four. At P=16, its 17×47 output positions therefore require 799×18=14,382 reduction steps at K=4 versus 799×12=9,588 at K=6, before front-end/control overhead. That explains why the measured 14,529-cycle K=4 stage limits the pipeline and why K=6 lets FC1 become the limit. These step counts are architectural accounting, not substituted measurements.

At P=16, FC1 computes four groups of 16 outputs over 2,944 inputs: at least **4 × 2,944 = 11,776 MAC steps**, plus input copying, FC2 and controller/pipeline overhead. The 3/6 configuration reaches a 12,056-cycle tail interval, so wider convolutions alone cannot remove this bottleneck. P=8 with K=3/3 is functionally checked but slower; it is not ranked for whole-chip throughput without an area measurement. Slot-only and 3/6 three-slot rows above likewise are cycle comparisons, not extra synthesis claims.

## Full-top synthesis and remaining BRAM usage

All five direct top-level synthesis runs completed on the supplied Vivado VM; reports contain no synthesis errors or critical warnings. The original AudioCNN and the two intermediate candidates retain the serial argmax where stated. The final row includes the balanced tree. The RTL first/steady-state cycles are unchanged by that timing correction.

| Design | First / interval cycles | LUT | FF | BRAM | DSP | WNS ns at 100 MHz | Critical ns | Est. Fmax MHz | Copies / limit | Chip samples/s at 80 MHz | Chip speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Original AudioCNN P16 3/3 | 36,302 / 36,554 | 16,400 | 15,064 | 63 | 0 | -1.525 | 11.525 | 86.77 | 42 / BRAM | 91,919 | 1.000× |
| Stream P16 3/3, three slots; serial argmax | 32,991 / 19,323 | 17,240 | 15,758 | 59.5 | 0 | -1.089 | 11.089 | 90.18 | 45 / BRAM | 186,306 | 2.027× |
| Stream P16 3/4, two slots; serial argmax | 28,197 / 14,529 | 18,299 | 15,958 | 53 | 0 | -1.175 | 11.175 | 89.49 | 50 / BRAM | 275,311 | 2.995× |
| Final P16 3/6, two slots; balanced argmax | 23,819 / 12,056 | 20,757 | 16,123 | 53 | 0 | +4.549 | 5.451 | 183.45 | 50 / BRAM | 331,785 | 3.610× |

Against the original AudioCNN, the final design reduces BRAM **63 → 53 tiles (15.87%)**, increases LUTs **16,400 → 20,757 (26.57%)**, and increases registers **15,064 → 16,123 (7.03%)**. BRAM remains the replication limit: the additional logic buys throughput without reducing the 50-copy bound. First latency falls **36,302 → 23,819 cycles (34.39%)**. Sustained per-core throughput improves **3.032×**, and the 42→50 copy increase makes the same-clock whole-chip improvement **3.610×**.

The final critical path is now **FC1 weight BRAM → FC1 accumulator**, rather than the original FC2 mask → predicted-class chain. Its critical period is **5.451 ns** using `10 - WNS`; this includes the timing overhead reflected in slack and is not simply the report's data-path-delay field. The script applies a clock constraint after synthesis; it does not perform placement/routing or constrain host I/O delays.

| Final Audio memory | BRAM tiles | Interpretation |
|---|---:|---|
| FC1 weight ROM | 43 | 188,416 dense INT8 weights; dominant model storage |
| FC1 private input RAM | 2 | 2,944 activations loaded by the fast word-copy stage |
| Shared input RAM, two slots | 2 | Packed clip regions share a one-read/one-write memory |
| Shared Pool1 RAM, two slots | 4 | Larger 19×49×8 maps require more depth |
| Shared Pool2 RAM, two slots | 2 | Two packed 8×23×16 maps |
| Biases and other small memories | 0 BRAM | Distributed storage or constant-folded trained biases |
| **Total** | **53** | **floor(2,688 / 53) = 50 copies**, 38 tiles left over |

The three-slot 3/3 candidate used **59.5** tiles: input 4, Pool1 6.5, Pool2 4, plus the same 45-tile FC1 storage. The half-tile is an actual inferred RAMB18, not a rounding assumption. Two slots preserve the measured interval at the selected factors while using fewer physical activation memories. Buffers at different boundaries are not merged because their simultaneous accesses require separate ports.

### Trained LeNet synthesis in the same run

| Configuration | LUT | FF | BRAM tiles | DSP | First / interval cycles | WNS / critical period | Est. Fmax | Copies / limit | Chip images/s at 100 MHz | Chip images/s at est. Fmax |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|
| P8, 5/8/3, three slots, trained MNIST | 18,436 | 13,581 | 18.5 | 0 | 9,148 / 4,176 | +4.067 ns / 5.933 ns | 168.55 MHz | 93 / LUT | **2,227,011** | **3,753,601** |

This is the actual trained checkpoint's result. The earlier **4.278M images/s** row used a different repeating verification fixture and estimated clock; it is not the trained LeNet result. Accuracy, cycle equivalence and ROM provenance are documented above. Source archives, checkpoints and raw reports remain in `benchmark_results/audio_stream_trained/`.

## Controlled comparison and retained evidence

Raw data is under `benchmark_results/audio_stream_trained/`. The original AudioCNN source was saved before scheduler/memory edits. Its only baseline change is exposing the same quantization-shift parameters needed by the trained model; both variants use shifts 1/3/5. All shared layer implementations, trained weight values, FPGA part, Vivado version and clock constraint match. Repacking across parallel factors changes layout only.

First latency excludes host input preload. The single-sample baseline cannot overlap host loading with inference; its sustained interval includes the next 250 input-word writes at P=16 and controller/admission cycles. Report both latency and actual sustained intervals, rather than calling latency alone throughput. The optimized stream loads later clips while earlier clips compute.

Synthesis is direct full-top, with explicit nonempty ROM paths. Retain flat/hierarchical utilization, timing, generics, checkpoint, synthesis logs and vectorless power. Resource-feasible copy count is the minimum over LUT, FF, BRAM, DSP, LUT-memory, carry, mux and URAM capacities. Post-synthesis estimated Fmax is `1000 / (10 - WNS)` MHz; it is not routed multi-copy timing. Projected chip rates are resource arithmetic, not measured board rates.

## Sources and idea attribution

- **Layer parallelism and resource/performance balancing:** [FINN-R: An End-to-End Deep-Learning Framework for Fast Exploration of Quantized Neural Networks](https://arxiv.org/abs/1809.04570), Blott et al., ACM TRETS 2018. Used as architectural motivation for measuring independently chosen layer factors and replication limits, not as a claim of reproducing FINN-R or its throughput.
- **Memory shape/fragmentation:** [Evolutionary Bin Packing for Memory-Efficient Dataflow Inference Acceleration on FPGA](https://arxiv.org/abs/2003.12449), Kroes, Petrica, Cotofana and Blott, GECCO 2020, DOI [10.1145/3377930.3389808](https://doi.org/10.1145/3377930.3389808). Its memory-mapping analysis motivates checking physical BRAM geometry. We use a fixed same-boundary slot layout, not its evolutionary packing algorithm. Full text inspected.
- **Training with quantized inference:** [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877), Jacob et al., CVPR 2018. General motivation for quantization-aware training; our existing RTL uses signed operands and fixed power-of-two shifts rather than the paper's complete affine quantization scheme. Abstract/metadata verified for this extension.
- **Dataset:** [Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition](https://arxiv.org/abs/1804.03209), Pete Warden, 2018 preprint; data obtained from Google's official mini Speech Commands archive. Our split and model are described above and are not directly compared with the paper's baseline accuracy.
- **Engineering/user ideas:** reusable queue slots, ownership, handshake/reset checks, packing adjacent samples into one physical RAM, word-copy flattening, and keeping the large Audio FC1 storage in BRAM are local design decisions. Shared-depth storage follows the user's suggestion and physical one-writer/one-reader constraints. See [the LeNet README](README_LENET_STREAMING.md) for the earlier streaming/BRAM references and explanations.

### Direct synthesis commands

Source Vivado 2022.1's `settings64.sh` on the supplied VM, then run from the transferred source root. The optimized Audio command uses a vector directory produced by `run_audio_stream.sh` with the **same P and K values**. Set the chosen slot/factor values explicitly; the Audio command below selects the final 3/6, two-slot design.

```bash
export AUDIO_ROM_DIR=benchmark_results/audio_stream_trained/local/final36_s2/vectors
export AUDIO_C1_K_PAR=3 AUDIO_C2_K_PAR=6 AUDIO_IMAGE_SLOTS=2
export AUDIO_C1_SHIFT=1 AUDIO_C2_SHIFT=3 AUDIO_FC1_SHIFT=5
export AUDIO_MEMORY_OPT=2 AUDIO_OUTPUT_BACKPRESSURE=1
mkdir -p out_audio
vivado -mode batch -log out_audio/vivado.log -journal out_audio/vivado.jou \
  -source system_verilog/vivado/benchmark_module_synth.tcl \
  -tclargs xcu250-figd2104-2L-e audioCNN 16 10.0 out_audio

export LENET_ROM_DIR=system_verilog/mem/lenet/trained/p8_k5_8_3
export LENET_IMAGE_SLOTS=3 LENET_MEMORY_OPT=2 LENET_PACK_ACTIVATIONS=1 LENET_OUTPUT_BACKPRESSURE=1
export LENET_C1_SHIFT=0 LENET_C2_SHIFT=2 LENET_C3_SHIFT=4 LENET_FC1_SHIFT=3
mkdir -p out_lenet
vivado -mode batch -log out_lenet/vivado.log -journal out_lenet/vivado.jou \
  -source system_verilog/vivado/benchmark_module_synth.tcl \
  -tclargs xcu250-figd2104-2L-e lenet 8 10.0 out_lenet 8 1 5 8 3
```

Use the saved `baseline_source` tree for the Audio baseline, P=16/K=3/3, with the same shifts and trained values; do not pass new stream-only generics to the old module. Baseline/optimized source archives and `generics.txt` capture the exact runs. `trained_models.json` records checkpoint/ROM SHA-256 hashes and training metrics, and `trained_checkpoints.tar.gz` retains the checkpoints independently of the active memory folders.
