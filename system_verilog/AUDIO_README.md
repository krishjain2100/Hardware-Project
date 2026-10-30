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
- [`rtl/audioCNN.sv`](rtl/audioCNN.sv) uses a shared vector MAC with `P` parallel output lanes and selectable `K_PAR` reduction terms per cycle, two reusable input slots, folded batch normalization, on-chip feature buffers, a balanced argmax tree, and result backpressure. It evaluates layers sequentially. The previous line-buffer block only handles stride-one, unpadded standard convolutions, so this version uses ping-pong feature buffers. Cross-sample convolution overlap from the retired model has not yet been re-established for DS-CNN-S. No new timing or throughput claim is made until a matched synthesis run is recorded.

The integer contract is signed INT8 features and weights, signed INT32 bias/accumulation, a per-layer rounded right shift, INT8 saturation, and ReLU. The final classifier produces 12 signed INT32 logits. Global average pooling rounds the 125-position channel sum to the nearest nonnegative integer. The output class is the maximum logit, with lower class index winning ties.

## Measured results for this implementation

A 25-epoch run (seed 2026) on the full Speech Commands V1 archive selected its checkpoint by validation accuracy. The sampled 12-class splits contained 23,172 training, 3,221 validation, and 3,209 test examples. The validation result was **2,924/3,221 = 90.78%**. On the held-out test set, the PyTorch model with quantized activations reached **2,944/3,209 = 91.74%**; the exported INT8 weight and activation network reached **2,929/3,209 = 91.27%**. These are repository-specific results with the feature and augmentation choices above. They are not a reproduction of the paper's 94.4%.

The exported checkpoint uses per-layer right shifts `10, 6, 7, 6, 7, 6, 7, 6, 7`, with no clipped convolution weights. On three held-out WAV clips (`yes`, `no`, `on`) at `P=16`, and one held-out `yes` clip at `P=8` with output backpressure, the direct RTL regression matched the Python integer reference for the final 8,000-value feature map, all 64 pooled values, and all 12 logits. At `P=16, K_PAR=1` it recorded **175,575 cycles** for an unqueued clip and a **175,577-cycle** completion interval. These are Icarus simulation cycle counts, not timing-qualified FPGA throughput. The tracked result record is [`AUDIO_DSCNN_RESULTS.json`](AUDIO_DSCNN_RESULTS.json); raw run artifacts are in `system_verilog/out/audio_trained_final/` and `system_verilog/mem/audio/dscnn_s/` (both ignored by Git).

## Run

```bash
python3 system_verilog/preProcess/fetch_speech_commands.py
bash system_verilog/run_train_audio_weights.sh
bash system_verilog/run_audio_cnn.sh path/to/yes.wav path/to/no.wav
```

The archive is roughly 1.5 GB and is **not** included in this repository. Training requires PyTorch and NumPy. Generated weights live in `system_verilog/mem/audio/dscnn_s/weights.npz`; training metrics live alongside them. The trained runner refuses to use synthetic weights when that export is missing.

Run the deterministic integer and RTL check without downloading the dataset:

```bash
bash system_verilog/run_audio_cnn.sh --synthetic
STALL=1 P=8 bash system_verilog/run_audio_cnn.sh --synthetic
AUDIO_K_PAR=4 bash system_verilog/run_audio_cnn.sh --synthetic
```

`run_unified_accelerator.sh audio` now packs the trained checkpoint and, when the full dataset is present, a held-out `yes` WAV for the unified-wrapper check. Set `AUDIO_SYNTHETIC=1` to select a deterministic untrained fixture explicitly. For a different checkpoint, pass its exported right shifts as the `AUDIO_S0`…`AUDIO_S8` wrapper parameters; the runner reads them from `vectors.json` automatically. Direct Vivado module synthesis accepts `AUDIO_ROM_DIR`, `AUDIO_K_PAR`, and `AUDIO_S0`…`AUDIO_S8` environment variables. `K_PAR=1` is the default; `K_PAR=4` also passed a held-out `yes` clip, taking 52,155 cycles at `P=16`. Larger values trade additional MACs and memory reads for fewer reduction cycles and need their own timing/resource measurements. The old AudioCNN results in [`README_AUDIO_STREAMING.md`](README_AUDIO_STREAMING.md) and [`BENCHMARKS.md`](BENCHMARKS.md) belong to the retired two-convolution model and cannot be transferred to DS-CNN-S.

## Suggested report claim

> We implemented the DS-CNN-S architecture from Zhang et al. for the 12-class Speech Commands V1 keyword-spotting task and mapped its quantized inference to RTL. Our exported INT8 model reached 91.27% test accuracy, and direct RTL simulations matched the integer reference on held-out clips. FPGA resource and timing results remain to be measured.

The paper's 94.4% is a reference result, not a claim about our checkpoint.
