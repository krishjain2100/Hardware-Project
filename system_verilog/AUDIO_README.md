# AudioCNN: trained inference and streaming RTL

See [README_AUDIO_STREAMING.md](README_AUDIO_STREAMING.md) for the current training results, pipeline design, synthesis comparison, resource tradeoffs, citations and reproduction commands.

The user-facing inference flow uses **trained Speech Commands weights**:

```bash
bash system_verilog/run_train_audio_weights.sh
bash system_verilog/run_audio_cnn.sh first.wav second.wav third.wav
```

The archive is already cached in this workspace. On another checkout, first run:

```bash
python3 system_verilog/preProcess/fetch_speech_commands.py --per-class 2
```

The trainer reads all 8,000 clips from the archive, even if the downloader only extracts two examples per class. It trains on eight labels: `yes, no, up, down, left, right, go, stop`. Output logits 8 and 9 are reserved, without validated unknown/silence training. A new Python training/export script lives at [train_audio_weights.py](python/weight_gen/train_audio_weights.py).

For a paper-backed, layer-by-layer explanation of the retained network and its limitations, see [why this AudioCNN structure](README_AUDIO_STREAMING.md#why-this-audiocnn-structure-research-basis-and-local-choices).

## Preprocessing and network

`preProcess/preprocess_audio.py` converts mono 16-bit PCM WAV to mono 16 kHz, takes 25 ms Hann windows with a 10 ms hop, computes 40 mel bands and log(1+x), then percentile-normalizes to signed-INT8 values in 0..31. Clips are cropped or padded to one second; the CNN input is 40×100×1 in HWC order.

```text
40×100×1 input
 -> Conv 3×3, 8 channels       = 38×98×8
 -> rounded shift / INT8 saturation / ReLU
 -> MaxPool 2×2                = 19×49×8
 -> Conv 3×3, 16 channels      = 17×47×16
 -> rounded shift / INT8 saturation / ReLU
 -> MaxPool 2×2                = 8×23×16
 -> HWC flatten               = 2944 values
 -> FC 2944×64 / rounded shift / saturation / ReLU
 -> FC 64×10                   = ten signed-INT32 logits
```

Odd final rows/columns are discarded by valid 2×2 pooling. Conv1/Conv2 use line buffers, sliding windows, fused streaming pooling and committed-word guards. The new scheduler overlaps different samples using reusable shared-depth input and pooled buffers. The FC tail copies already-packed HWC words directly when possible; padded-lane configurations retain the generic `flatten_hwc` repacker.

`P` sets the maximum output lane count. Conv1 uses `min(P,8)`, Conv2 `min(P,16)`, FC1 `min(P,64)`, and FC2 `min(P,10)`. `C1_K_PAR` and `C2_K_PAR` independently select convolution reduction terms per cycle. ROM generation always uses the same values as RTL. Masks are reconstructed from channel counts; no mask RAMs are allocated.

## Tests and files

The trained stream runner checks **every Pool1/Pool2 word, every logit, result ordering and predicted class**, and prints each WAV's prediction. Results and full logits are retained under `system_verilog/out/audio_stream/`. `RESULT_DIR` selects another output directory.

For the old deterministic arithmetic/layout regression, explicitly select synthetic mode:

```bash
bash system_verilog/run_audio_cnn.sh --synthetic
```

The historical single-sample design took 36,302 compute cycles at P=16, K=3/3. Current multi-sample timings and the matched trained-ROM synthesis results are documented in the streaming README; the historical all-zero-chunk skipping experiment is not part of the current design.

| File | Purpose |
|---|---|
| `rtl/audioCNN.sv` | Continuous CNN scheduler, buffers and datapath |
| `python/weight_gen/train_audio_weights.py` | Exact-topology quantization-aware training and NPZ export |
| `python/weight_gen/gen_audio_cnn_vectors.py` | Trained/synthetic ROM packing and independent integer reference |
| `tb/tb_audio_stream.sv` | Multi-sample checks, output stalls, reset and cycle measurements |
| `run_audio_cnn.sh` / `run_audio_stream.sh` | Trained WAV inference entrypoints |
| `run_audio_regression.sh` / `tb/tb_audio_cnn.sv` | Explicit synthetic single-sample regression |
| `preProcess/preprocess_audio.py` | WAV-to-log-mel conversion |
