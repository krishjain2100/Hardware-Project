# Audio keyword spotting: paper-defined DS-CNN-S

The active audio model is **DS-CNN-S** from Yundong Zhang, Naveen Suda, Liangzhen Lai, and Vikas Chandra, [*Hello Edge: Keyword Spotting on Microcontrollers*](https://arxiv.org/abs/1711.07128), 2017 preprint, Section 3.5 and Appendix A, Table 7. The authors' [DS-CNN model code](https://github.com/ARM-software/ML-KWS-for-MCU/blob/master/models.py) confirms `SAME` padding, batch normalization, and global average pooling. The paper uses **Google Speech Commands V1**, described by Pete Warden in [*Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*](https://arxiv.org/abs/1804.03209), 2018. The full V1 archive is the training target; the earlier eight-word `mini_speech_commands.zip` is no longer the training dataset. A peer-reviewed follow-up using DS-CNN for this task is Sørensen, Epp, and May, [*A depthwise separable convolutional neural network for keyword spotting on an embedded system*](https://doi.org/10.1186/s13636-020-00176-2), EURASIP Journal on Audio, Speech, and Music Processing, 2020.

## Paper model and task

| Block | DS-CNN-S specification used here |
|---|---|
| Input | One second, 16 kHz mono audio; 10 MFCC coefficients from 40 ms frames every 20 ms, giving 49×10 coefficients |
| Initial convolution | 64 output channels, 10×4 kernel, stride 2×2, `SAME` padding; output 25×5×64 |
| DS blocks ×4 | Each block has 3×3 depthwise convolution and 1×1 pointwise convolution, 64 channels, stride 1, `SAME` padding; output remains 25×5×64 |
| Activation | Batch normalization and ReLU after each convolution; batch normalization is folded into the exported integer weights and biases |
| Head | Global average pooling over 25×5 positions, then a 64→12 fully connected classifier |
| Labels | `yes, no, up, down, left, right, on, off, stop, go, unknown, silence` |

The paper reports **94.4% test accuracy, 38.6 KB model-plus-activation memory, and 5.4 million arithmetic operations per inference** for DS-CNN-S on its Speech Commands task (Tables 5 and 7). These are **paper results**, not results for this RTL or this training script. Memory and operations in that paper use its microcontroller accounting; FPGA LUT/BRAM/DSP use must be measured separately. The paper's small model has 22,016 convolution and classifier weights by direct count from its architecture.

## Repository implementation

- [`preProcess/preprocess_audio.py`](preProcess/preprocess_audio.py) produces signed INT8 49×10 MFCC features. The paper fixes MFCC count and frame geometry; this repository's 1024-point FFT, 40-band mel bank, DCT, and fixed ×4 input quantizer are explicit local choices. They affect reproducibility and accuracy.
- [`preProcess/fetch_speech_commands.py`](preProcess/fetch_speech_commands.py) fetches the full V1 archive. The training loader uses the release's validation and test file lists. It samples `unknown` and `silence` to about 10% each; silence examples come from disjoint time segments of the release background-noise files (or zeros if those files are absent). The paper also augments spoken words with time shifts and background noise; that training augmentation is not yet reproduced here. Therefore any accuracy measured by this training script is a local result, not a reproduction of the paper's 94.4%.
- [`python/weight_gen/train_audio_weights.py`](python/weight_gen/train_audio_weights.py) trains the DS-CNN-S topology with batch normalization and quantized ReLU activations, then folds batch normalization into INT8 weights and INT32 biases. It writes a checkpoint, history, model export, and `metrics.json`.
- [`python/weight_gen/gen_audio_cnn_vectors.py`](python/weight_gen/gen_audio_cnn_vectors.py) packs ROMs and computes an independent integer reference. The RTL test compares the final feature map, pooled vector, every logit, and argmax.
- [`rtl/audioCNN.sv`](rtl/audioCNN.sv) has three independently scheduled engines: initial convolution; the first two depthwise-separable blocks; and the final two blocks plus pooling/classifier. Each engine has `P` output lanes and `K_PAR` convolution reduction terms per cycle; pooling uses at most eight terms per cycle to bound feature-memory read ports. Slot-indexed 25×5×64 feature maps after the initial convolution and second block let different clips occupy different engines concurrently. Each feature map is a flat array of `P`-channel packed words, indexed by pixel and channel group; the middle and tail engines reuse separate ping-pong maps. A `WRITE` cycle stores one group word through one explicit write port. Depthwise and pooling reads fetch only the active output group; pointwise reads fetch adjacent input groups. Input slots are bounded (`IMAGE_SLOTS=3` by default) and recycled after result acceptance, so an arbitrarily long ordered stream is possible with backpressure. The boundary handoff waits for a whole feature map; LeNet can hand off committed rows earlier. The previous line-buffer block handles only stride-one, unpadded standard convolutions and is not used here. A balanced argmax tree selects the final class.
- The top owns each layer's weight and bias ROM, clip-slot schedule, feature memories, and three shared MAC banks. [`rect_conv_terms.sv`](rtl/rect_conv_terms.sv) maps the initial rectangular kernel to padded input positions; [`depthwise_conv_terms.sv`](rtl/depthwise_conv_terms.sv) selects the matching input channel at each padded position; [`pointwise_conv_terms.sv`](rtl/pointwise_conv_terms.sv) selects channels from packed feature words. These modules prepare terms for the MAC and can be parameterized for other CNNs; they do not instantiate separate MACs or own the feature memories. Each audio engine reuses LeNet's [`mac_tree_array.sv`](rtl/mac_tree_array.sv) with `P=1` per output lane. The MAC registers a partial sum before accumulation, so AudioCNN waits one cycle after the last term before writing the group. Bias is added to the completed accumulator at the write boundary. [`global_avg_pool.sv`](rtl/global_avg_pool.sv) owns the final 125-position channel sums and rounded average.

```text
host -> input slots -> Conv0 -> per-slot feature maps -> DS blocks 1–2
     -> per-slot feature maps -> DS blocks 3–4 + GAP + FC -> host
```

The integer contract is signed INT8 features and weights, signed INT32 bias/accumulation, a per-layer rounded right shift, INT8 saturation, and ReLU. The final classifier produces 12 signed INT32 logits. Global average pooling rounds the 125-position channel sum to the nearest nonnegative integer. The output class is the maximum logit, with lower class index winning ties.

## Measured results

The four-clip trained sweep at `P=8, K_PAR=16, IMAGE_SLOTS=3` passed with the reused `mac_tree_array`: every final feature value, pooled value, logit, and class matched the Python integer reference. First-result latency was **50,161 cycles** and all three completion gaps were **22,161 cycles**. The earlier combinational audio MAC took **41,159 cycles** for the first result and **18,159 cycles** per later result on the same four-clip sweep. Reusing the registered LeNet MAC adds one cycle per convolution or classifier output group, reducing measured clips per cycle by about **18%** at this setting. The new MAC's FPGA resource and timing effects remain unmeasured. The sweep log is under `system_verilog/out/audio_mac_reuse_sweep/` (ignored by Git).

The other cycle counts and synthesis attempts below describe earlier AudioCNN RTL snapshots with the separate combinational audio MAC. They remain historical comparison data.

A 25-epoch run (seed 2026) on the full Speech Commands V1 archive selected its checkpoint by validation accuracy. The sampled 12-class splits contained 23,172 training, 3,221 validation, and 3,209 test examples. The validation result was **2,924/3,221 = 90.78%**. On the held-out test set, the PyTorch model with quantized activations reached **2,944/3,209 = 91.74%**; the exported INT8 weight and activation network reached **2,929/3,209 = 91.27%**. These are repository-specific results with the feature and augmentation choices above. They are not a reproduction of the paper's 94.4%.

The exported checkpoint uses per-layer right shifts `10, 6, 7, 6, 7, 6, 7, 6, 7`, with no clipped convolution weights. The three-stage RTL passed four held-out WAV clips (`yes`, `no`, `on`, `off`) at `P=16, K_PAR=1`, with output backpressure. Every final 8,000-value feature map, 64-value pooled vector, 12 logits, and class matched the Python integer reference. The first-clip latency was **175,577 cycles**; subsequent observed completion gaps were **77,777, 98,044, and 77,777 cycles**. At `P=16, K_PAR=4`, two held-out clips also passed with output stalls; the second arrived **23,357 cycles** after the first, and the testbench observed **22,778 cycles** of simultaneous compute. These are Icarus simulation cycle counts under these host schedules, not timing-qualified FPGA throughput. The former single-engine baseline's first latency was 175,575 cycles and completion interval 175,577 cycles under its earlier three-clip schedule. The tracked result record is [`AUDIO_DSCNN_RESULTS.json`](AUDIO_DSCNN_RESULTS.json); raw new run artifacts are in `system_verilog/out/audio_pipeline_trained_4/` and `system_verilog/out/audio_pipeline_trained_k4/`, and the checkpoint in `system_verilog/mem/audio/dscnn_s/` (all ignored by Git).

## Run

```bash
python3 system_verilog/preProcess/fetch_speech_commands.py
bash system_verilog/run_train_audio_weights.sh
bash system_verilog/run_audio_cnn.sh path/to/yes.wav path/to/no.wav
```

The archive is roughly 1.5 GB and is **not** included in this repository. Training requires PyTorch and NumPy. Generated weights live in `system_verilog/mem/audio/dscnn_s/weights.npz`; training metrics live alongside them. The trained runner refuses to use synthetic weights when that export is missing.

`AUDIO_SLOTS` sets the number of resident clip slots; it does not cap the total stream length. A `P=8, K_PAR=4` regression with mid-stream reset and output stalls also passed. FPGA resource and timing effects of the added stage buffers remain unmeasured.

### Earlier throughput configuration

The public wrapper now defaults to a 64-bit input bus (**P=8**). We compared the two configurations used in the bounded Vivado synthesis attempts on the same four held-out Speech Commands V1 clips (`yes`, `no`, `on`, `off`) with the trained checkpoint and no output stalls. The testbench checked every final feature value, pooled value, logit, and class against the integer reference. Each row uses three clip slots and reports **Icarus simulation cycles**; a smaller completion gap means more clips per clock cycle.

| `K_PAR` | First result latency | Completion gaps for clips 2–4 | Relative clips per cycle vs K=4 |
|---:|---:|---:|---:|
| 4 | 104,311 | 46,311 / 46,311 / 46,311 | 1.00× |
| **16** | **41,159** | **18,159 / 18,159 / 18,159** | **2.55×** |

The default remains **`P=8, K_PAR=16, IMAGE_SLOTS=3`**; the table above compares the earlier combinational-MAC configurations and does not measure the new K=4 setting. The latest RTL keeps the 14-bit pool average and stores each feature-map channel group in its own `P×8`-bit word. Both historical runs matched every integer-reference feature, pool value, logit, and class. This is a cycle-level choice: the bounded Vivado attempts did not produce timing or utilization reports, so FPGA clock speed and wall-clock throughput are unmeasured. The earlier P=16 sweep remains recorded in [`AUDIO_DSCNN_RESULTS.json`](AUDIO_DSCNN_RESULTS.json) as a historical comparison. The paper specifies the model; `P`, `K_PAR`, and slot settings are this repository's hardware choices.

Reproduce the comparison with the trained checkpoint and local V1 test clips:

```bash
bash system_verilog/run_audio_throughput_sweep.sh
# Use AUDIO_K_VALUES='1 4 8 16' to include the slower K=1 baseline.
# Use AUDIO_SLOTS=2 or AUDIO_SLOTS=4 for the slot comparison.
```

The script writes per-run logs and `summary.csv` under `system_verilog/out/audio_throughput_sweep/`. `AUDIO_K_PAR` and `AUDIO_SLOTS` override the default in the individual runners; `AUDIO_K_PAR` and `AUDIO_IMAGE_SLOTS` override it in the unified-wrapper stream runner.

### Synthesis status

Vivado 2022.1 on `xcu250-figd2104-2L-e` did not produce a utilization or timing report for the earlier flat-feature-memory source after bounded 30-minute P=8 and 40-minute P=16 runs at K=1. Its front-end log no longer showed the old 3D-RAM inference warnings (`Synth 8-5856`/`8-10225`). Packed-memory revisions with dynamic byte writes and then multiple apparent writers failed `Synth 8-3391`. Giving each feature memory one explicit writer allowed the previous RTL at **P=1, K=1** to synthesize: **30,839 LUTs, 3,091 registers, 0 BRAM, 0 DSP, and post-synthesis WNS +2.927 ns** at a 10 ns clock. At **P=8, K=16**, that revision still exceeded Vivado's memory-port limit.

The shared-word RTL snapshot (`ff5f8c15…`) caps pooling at eight reads. Its **P=1, K=1** `RuntimeOptimized` synthesis completed with **31,140 LUTs, 3,034 registers, 0 BRAM, 0 DSP, and post-synthesis WNS −11.881 ns** against a 10 ns clock. The worst path runs from an accumulator register to a pooled-feature register through a 32-bit constant division by 125. This is a diagnostic parameter point, not a timing result for a full-width configuration. The P=8, K=16 standard and `RuntimeOptimized` runs timed out after 20 and 15 minutes, respectively, after front-end synthesis and constraint validation; neither produced a utilization report. P=16, K=4 `RuntimeOptimized`, P=16, K=8 standard, and P=16, K=16 standard and `RuntimeOptimized` runs timed out after 20, 30, 40, and 30 minutes before a report.

The pool-narrow RTL snapshot (`29df6fb1…`) passes the trained four-clip and unified wrapper checks. Its **P=1, K=1** `RuntimeOptimized` synthesis completed with **18,437 LUTs, 2,457 registers, 0 BRAM, 0 DSP, and post-synthesis WNS +1.976 ns** at 10 ns. Its **P=16, K=4**, **K=8**, and **K=16** runs timed out after 20, 30, and 40 minutes before a report.

The grouped-word RTL snapshot (`cc434545…`) was used for the final two bounded `P=8` Vivado runs. The checked-in source (`65919301…`) differs only by changing the default `P` from 16 to 8; both runs passed `P=8` explicitly, so this default change does not alter their elaborated circuit. With Vivado 2022.1, `RuntimeOptimized`, `xcu250-figd2104-2L-e`, and a 10 ns clock, **K=4** and **K=16** both timed out after 600 seconds before a utilization or timing report. K=4 reached RTL optimization phase 2; K=16 completed synthesis and constraint validation. The old 3D-RAM and too-many-port errors did not recur. The logs still contain `Synth 8-3848` undriven internal nets, `Synth 8-4767` register inference, and constant output-mask warnings, so the design is not warning-free. The selected P=8, K=16 setting has **no measured FPGA clock speed, resource count, or wall-clock throughput**. The tracked record is [`AUDIO_DSCNN_RESULTS.json`](AUDIO_DSCNN_RESULTS.json); raw attempt logs and the earlier P=1 report are under `system_verilog/out/audio_synth_group_p8/` and `system_verilog/out/audio_synth_pool14/p1_k1_runtime/` (ignored by Git).

The unified wrapper now forwards `input_ready`, `result_valid`, `result_ready`, and `result_id` for both audio and LeNet. Run `bash system_verilog/run_unified_cnn_stream.sh` to check three ordered clips/images through the public wrapper ports. The host can submit later clips while `busy=1` when `input_ready=1`; results remain valid until `result_ready=1`.

Run the deterministic integer and RTL check without downloading the dataset:

```bash
bash system_verilog/run_audio_cnn.sh --synthetic
STALL=1 P=8 bash system_verilog/run_audio_cnn.sh --synthetic
AUDIO_K_PAR=4 bash system_verilog/run_audio_cnn.sh --synthetic  # comparison setting
P=8 AUDIO_SLOTS=3 AUDIO_K_PAR=16 bash system_verilog/run_audio_cnn.sh sample1.wav sample2.wav sample3.wav sample4.wav
```

`run_unified_cnn_stream.sh` is the focused, passing wrapper regression at the default P=8. `run_unified_accelerator.sh audio` also packs the trained checkpoint and a held-out `yes` WAV when the full dataset is present, but its all-model elaboration expects the unrelated BERT/GPT ROMs. Set `AUDIO_SYNTHETIC=1` to select a deterministic untrained fixture explicitly. For a different checkpoint, pass its exported right shifts as the `AUDIO_S0`…`AUDIO_S8` wrapper parameters; the runner reads them from `vectors.json` automatically. Direct Vivado module synthesis accepts `AUDIO_ROM_DIR`, `AUDIO_K_PAR`, `AUDIO_IMAGE_SLOTS`, and `AUDIO_S0`…`AUDIO_S8` environment variables. `K_PAR=16` and three slots are the defaults; K=4 remains the measured comparison setting. The old AudioCNN results in [`README_AUDIO_STREAMING.md`](README_AUDIO_STREAMING.md) and [`BENCHMARKS.md`](BENCHMARKS.md) belong to the retired two-convolution model and cannot be transferred to DS-CNN-S.

## Suggested report claim

> We implemented the DS-CNN-S architecture from Zhang et al. for the 12-class Speech Commands V1 keyword-spotting task and mapped its quantized inference to RTL. Our exported INT8 model reached 91.27% test accuracy, and direct RTL simulations matched the integer reference on held-out clips. FPGA resource and timing results remain to be measured.

The paper's 94.4% is a reference result, not a claim about our checkpoint.
