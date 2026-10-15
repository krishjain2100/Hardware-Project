# Audio dataset, preprocessing, RTL and validation (TODO: verify and check once)

This flow demonstrates that the reusable CNN layers can classify image-like
audio features. Audio feature extraction runs in Python; the RTL receives a
fixed-size signed-int8 log-mel spectrogram and performs CNN inference.

## Dataset

The supported real dataset is Google's mini Speech Commands dataset. It
contains one-second spoken commands in eight folders:

```text
yes  no  up  down  left  right  go  stop
```

The RTL has ten output logits. Outputs 0-7 can represent these commands, while
outputs 8 and 9 are reserved for `unknown` and `silence` when trained weights
are added.

Download the official archive and extract two examples per command:

```sh
python3 system_verilog/preProcess/fetch_speech_commands.py --per-class 2
```

The archive is about 182 MB and is ignored by Git. Extracted examples are put
under `system_verilog/preProcess/samples/speech_commands/<label>/`.

The repository also contains a generated `synthetic_command.wav` used by the
offline regression. This keeps the test runnable without network access.

## Preprocessing

`preProcess/preprocess_audio.py` converts mono 16-bit PCM WAV audio into the
input format expected by the hardware:

```text
WAV -> mono 16 kHz -> 25 ms Hann windows -> 10 ms hop
    -> power spectrum -> 40-bin mel filterbank -> log(1+x)
    -> percentile normalization -> signed-int8 values 0..31
    -> 40x100x1 HWC tensor
```

Short clips are zero-padded and long clips are cropped to one second. The
spectrogram's height is mel frequency and its width is time.

Convert a WAV directly to a packed memory file:

```sh
python3 system_verilog/preProcess/preprocess_audio.py sample.wav \
  --output system_verilog/mem/audio_input.hex --p 16
```

Lane zero occupies the least-significant byte of each hexadecimal memory row.

## RTL architecture

`rtl/audioCNN.sv` connects the existing parameterized layers as follows:

```text
40x100x1 input
 -> Conv 3x3, 8 channels       = 38x98x8
 -> int32-to-int8 post-process
 -> ReLU
 -> MaxPool 2x2                = 19x49x8
 -> Conv 3x3, 16 channels      = 17x47x16
 -> int32-to-int8 post-process
 -> ReLU
 -> MaxPool 2x2                = 8x23x16
 -> HWC flatten                = 2944 values
 -> FC 2944x64
 -> ReLU
 -> FC 64x10
 -> ten signed-int32 logits
```

Activations use HWC order. A packed feature-map row contains `P` adjacent
channels for one spatial position and channel group.

### Mask handling

The design does not allocate mask ping-pong memories. Layer channel counts are
compile-time constants, so valid masks can be reconstructed from the channel
group number whenever a stored activation is read.

Masks are carried directly through convolution and post-processing pipelines.
The final pooled mask is generated from the known 16-channel layout and passed
to `flatten_hwc`. The flatten controller removes invalid source lanes, compacts
the HWC stream, and emits correctly masked FC input groups.

### Flatten timing

`flatten_hwc` accounts for the one-cycle synchronous activation-RAM latency:

```text
READ address -> WAIT_DATA -> scan masked lanes -> emit packed FC groups
```

It supports channel counts smaller than `P` and channel counts that are not a
multiple of `P`.

## Weights and generated files

`python/gen_audio_cnn_vectors.py` generates:

```text
audio_input.hex
audio_c1_weights.hex       audio_c1_bias.hex
audio_c2_weights.hex       audio_c2_bias.hex
audio_fc1_weights.hex      audio_fc1_bias.hex
audio_fc2_weights.hex      audio_fc2_bias.hex
audio_expected.hex
audio_reference.npz
```

These files are written under `system_verilog/mem/`, which is ignored by Git.
Weights are packed in output-group, reduction-index, lane order, matching
`convLayer.sv` and `mlp_core.sv`.

The current weights are deterministic verification weights, not trained Speech
Commands weights. They validate memory layout, masks, layer sequencing,
quantization and bit-exact RTL arithmetic. Their predicted class is therefore
not an accuracy result.

## Python versus RTL validation

The complete test flow is:

```text
WAV
 -> Python log-mel preprocessing
 -> Python integer CNN golden model
 -> packed input/weight/bias/expected files
 -> tb_audio_cnn.sv
 -> audioCNN.sv
 -> RTL logits text file
 -> validate_audio_cnn.py exact comparison
```

Run with the deterministic offline WAV:

```sh
sh system_verilog/run_audio_cnn.sh
```

Select the packed datapath parallelism with `-p` or `--p`. The same value is
used by the Python memory packer, RTL parameter override and testbench:

```sh
sh system_verilog/run_audio_cnn.sh --p 8
```

Run with an extracted Google Speech Commands example:

```sh
sh system_verilog/run_audio_cnn.sh \
  system_verilog/preProcess/samples/speech_commands/yes/93ec8b84_nohash_0.wav
```

Both options can be combined:

```sh
sh system_verilog/run_audio_cnn.sh -p 8 path/to/audio.wav
```

During simulation, the testbench prints the cycle at which every top-level FSM
state begins. This makes the per-layer latency and the effect of changing `P`
visible in the console output.

The testbench compares every signed-int32 logit against
`audio_expected.hex`. It also writes `audio_rtl_logits.txt`, and
`python/validate_audio_cnn.py` independently checks that file against the
saved Python reference.

A successful run ends with messages similar to:

```text
PASS audioCNN Python/RTL logits in 143714 cycles
PASS Python == RTL [...] class ...
```

## Main files

| File | Purpose |
|---|---|
| `rtl/audioCNN.sv` | End-to-end audio CNN and controller. |
| `rtl/flatten_hwc.sv` | Mask-aware HWC-to-FC repacker. |
| `preProcess/preprocess_audio.py` | WAV-to-log-mel conversion and input packing. |
| `preProcess/fetch_speech_commands.py` | Official mini-dataset downloader/subset extractor. |
| `python/gen_audio_cnn_vectors.py` | Deterministic weights and Python golden model. |
| `python/validate_audio_cnn.py` | Exact saved Python/RTL logit comparison. |
| `tb/tb_audio_cnn.sv` | Self-checking SystemVerilog testbench. |
| `run_audio_cnn.sh` | One-command generator, compile, simulation and validation. |

## Moving to trained weights

For meaningful command accuracy, train this exact topology using the same
40x100 preprocessing, quantize activations and weights to int8, and export the
four layer weight matrices and biases in the existing packed order. The RTL
topology and testbench do not need to change.
