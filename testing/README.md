# Testing with your own inputs

This is the local testing guide, separate from the submission README. It provides **three inputs for each demo workload**, including the transformer comparison variants, and **five model/input options for the unified accelerator**.

Run the commands below from the **Hardware-Project repository root**. The same helper is also included as `submission/prepare_inputs.py`. With only the extracted submission, run `python3 prepare_inputs.py ...` from its root and omit the `submission/` prefix from input-file paths. Current-model preparation is self-contained; only `--variant bert-before` requires the full repository's historical RTL.

## 1. Setup and choose an input PNG

Use a Python environment with NumPy and Pillow; audio additionally needs CPU PyTorch. For a fresh environment:

```bash
python3 -m venv /tmp/accelerator-test-env
source /tmp/accelerator-test-env/bin/activate
python -m pip install numpy pillow
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
export PYTHON="$(command -v python)"
```

An existing environment with these dependencies also works: set `PYTHON` to its Python executable. The shell HDL runners require `iverilog`, `vvp`, Bash and GNU `timeout` (`sudo apt install iverilog` on Ubuntu/WSL if needed). The package was originally checked with Icarus Verilog 12.0. If you run the HDL in Vivado instead, follow the GUI steps below.

The six input PNGs are already included:

| Folder (relative to the repository root) | Three input files |
|---|---|
| `submission/01_MLP_FashionMNIST/Miscellaneous/inputs/` | `test_0_label_9.png`, `test_1_label_2.png`, `test_2_label_1.png` |
| `submission/02_LeNet_MNIST/Miscellaneous/inputs/` | `test_0_label_7.png`, `test_1_label_2.png`, `test_2_label_1.png` |

Use these files directly with `--image`. The `--case 1/2/3` shortcuts also work without downloading anything: the helper uses the downloaded cache when available, otherwise these bundled PNGs.

If you want to download the original **test split** again, this optional command verifies its checksums and extracts the same three PNGs per dataset:

```bash
"$PYTHON" testing/prepare_inputs.py --download
```

Files go into `/tmp/accelerator-inputs/`. Sources: [official FashionMNIST repository](https://github.com/zalandoresearch/fashion-mnist) and [CVDF MNIST mirror](https://github.com/cvdfoundation/mnist). The helper downloads the image and label IDX archives, then writes the first three images. It downloads no training data or model checkpoints. Rerunning the download command reuses verified archives.

| Workload | Case 1 | Case 2 | Case 3 |
|---|---|---|---|
| MLP / FashionMNIST | `fashion/test_0_label_9.png`: ankle boot | `fashion/test_1_label_2.png`: pullover | `fashion/test_2_label_1.png`: trouser |
| Trained LeNet / MNIST | `mnist/test_0_label_7.png`: digit 7 | `mnist/test_1_label_2.png`: digit 2 | `mnist/test_2_label_1.png`: digit 1 |

The labels above are dataset truth. The model's prediction is computed separately; an HDL correctness PASS means it matches the integer Python model, even if that model misclassifies the input.

## 2. Prepare and run one input

For example, prepare the first clothing image and test the MLP:

```bash
"$PYTHON" testing/prepare_inputs.py --model mlp --case 1 --output /tmp/test-mlp-1
bash /tmp/test-mlp-1/run_custom.sh
```

`prepare_inputs.py` makes a **new copy** of `submission/`, preprocesses the input, and regenerates matching expected activations/logits/token IDs using the copied model's integer reference. It keeps the weights and the correct P/K packing. The original submission stays unchanged. Output directories must be new and outside the repository; choose another name when preparing a new run.

`run_custom.sh` runs the selected correctness testbench. Add `demo` to run the waveform-producing demo bench instead:

```bash
bash /tmp/test-mlp-1/run_custom.sh demo
```

Logs and optional waveforms stay under the test copy's `results/`. A failure gives a nonzero exit status and prints the simulation log. `SIM_TIMEOUT=3600 bash .../run_custom.sh` increases the default 1,800-second simulation timeout on slower machines.

For trained LeNet, a case uses your chosen image first, followed by the original three fixed images. MLP, audio and the P/K sweep repeat the chosen input in all four existing testbench slots. Use the original submission runners when you want the original batches.

## Using LeNet in the Vivado GUI — no Tcl

**The image is supplied through `INPUT_FILE`; the model weights are supplied through `ROM`.** Both are ordinary parameters at the top of `02_LeNet_MNIST/HDL/tb/demo/tb_demo_lenet.sv`. Vivado reads the prepared HEX files when simulation starts; there is no PNG upload dialog in the testbench.

**To choose the input, save your digit as a PNG and pass its path with `--image`.** You can use your own PNG without downloading the example dataset. Run this from the repository root after the Python setup above:

```bash
"$PYTHON" testing/prepare_inputs.py --model lenet \
  --image submission/02_LeNet_MNIST/Miscellaneous/inputs/test_0_label_7.png \
  --label 7 --output /tmp/vivado-lenet
```

Replace the `--image` path with another supplied PNG or your own file. `--label 7` is optional: change it to the known digit or omit it if unknown. It records the label for reporting and does not force the model's prediction. Use `--invert` for a dark digit on a white background.

The helper converts the PNG into packed image pixels and writes:

```text
/tmp/vivado-lenet/02_LeNet_MNIST/HDL/mem/p8_k5_8_3/lenet_input.hex
```

That file contains **your selected image first, followed by the three fixed images (digits 2, 1, 0)**. The helper also regenerates the intermediate and final expected outputs for that same four-image batch. It copies the existing trained weights unchanged; it does not train a model or create new weights from your image.

Use the **copied files in `/tmp/vivado-lenet`** in your Vivado project. In that copy's `tb_demo_lenet.sv`, edit the existing parameter declarations to:

```systemverilog
parameter ROM = "/tmp/vivado-lenet/02_LeNet_MNIST/HDL/mem/p8_k5_8_3";
parameter REFERENCE_DIR = "/tmp/vivado-lenet/02_LeNet_MNIST/HDL/mem/p8_k5_8_3";
parameter INPUT_FILE = {REFERENCE_DIR, "/lenet_input.hex"};
parameter bit DUMP_WAVES = 0;  // Vivado's native Wave window needs no VCD/FST file
```

Use absolute paths **visible to the machine running Vivado**. For Windows Vivado, copy the prepared folder to Windows and use paths such as `C:/HardwareTests/vivado-lenet/...`; a Linux `/tmp/...` path is not a Windows path.

| Parameter | What it selects |
|---|---|
| `INPUT_FILE` | Packed P=8 image pixels in `lenet_input.hex`, prepared from your PNG |
| `ROM` | The ten weight/bias HEX files: `tb_c1_*`, `tb_c2_*`, `tb_c3_*`, `tb_fc1_*`, `tb_fc2_*` |
| `REFERENCE_DIR` | Matching `lenet_pool1`, `lenet_pool2`, `lenet_c3`, `lenet_fc1`, `lenet_logits`, `lenet_pred`, `lenet_label` HEX files |
| `NUM_IMG` | Leave at 4: your selected first image followed by the original three fixed images |

`ROM` may also point to the original supplied weight folder, since its weights are identical to the copied weights. **When changing the image, update `INPUT_FILE` and `REFERENCE_DIR` together** to use the newly prepared batch and its matching expected outputs. The weight path can stay unchanged. For another image, run the helper with a new `--output` directory, update those paths, and relaunch the simulation.

**The trained weights are already included** in that ROM directory; you do not download or select a `.pt`/`.pth` file in Vivado. This testbench expects P=8, convolution K=5/8/3 and shifts 0/2/4/3. If you replace the trained weights, they must be exported in that layout and the reference files must be regenerated with those same weights. Changing only `ROM` while keeping unrelated golden outputs is not a valid correctness test; the image helper currently uses the bundled weights.

For a fresh Vivado project, add the copy's `common/HDL/rtl/*.sv` and `02_LeNet_MNIST/HDL/rtl/*.sv` as design sources. Add `tb_demo_lenet.sv` as a simulation source and set it as the simulation top. Add `common/HDL/include` to the Verilog include search path. Keep only this demo testbench in the active simulation set. The memories are opened by their absolute paths above.

Choose **Run Simulation → Run Behavioral Simulation**. After changing the parameters or source files, use **Relaunch Simulation**, then **Run All**. Relaunch recompiles the design; Restart alone only resets the existing simulation. See AMD's [simulation run controls](https://docs.amd.com/r/2024.2-English/ug900-vivado-logic-simulation/Run-Menu).

### Keep the Vivado Wave window small

The `$dumpvars` selection controls VCD/FST files. Vivado's native Wave window has its own selection; internal checker variables remain available in Objects without needing to be displayed.

1. Click inside the Wave window's signal-name column, select the existing entries and delete them from the waveform.
2. Select the `tb_demo_lenet` scope. In **Objects**, select only the individual signals you want, then right-click **Add to Wave Window** or drag them into Wave. Adding the entire scope adds all its objects.
3. For a compact result view, use `clk`, `start`, `result_valid`, `result_id`, `pred`, `golden_pred`, `true_label`, and `correct`. Add `c1_busy`, `c2_busy`, `c3_busy`, `fc1_busy`, `fc2_busy` for stage activity. Add the `value` signal under each `logit[0]`…`logit[9]` scope only when showing logits; display them as signed decimal.
4. After choosing signals, click **Restart**, then **Run All**, so their history is available from time zero. You may save the wave configuration locally for your next session.

AMD documents selecting objects and restarting to capture their earlier history in the [Scope/Objects waveform workflow](https://docs.amd.com/r/en-US/ug900-vivado-logic-simulation/Scope-Window). No Tcl script or extra waveform file needs to be added to the submission.

### Selected views for shell-generated waveforms

The MLP and LeNet demo benches now dump only signals from one of your existing GTKWave layouts, rather than the complete testbench/DUT hierarchy:

| Demo | Default view | Other `VIEW` choices |
|---|---|---|
| MLP | `overview` (20 signals) | `layers`, `handoff`, `result` |
| Trained LeNet | `pipeline` (44 signals) | `result`, `overview`, `streaming`, `conv1`, `pool1`, `tail` |
| Audio | Existing `audio_stream` selection (29 signals) | Fixed |
| LeNet sweep | Existing `lenet_sweep` selection (17 signals) | Fixed |
| Unified | Existing `unified_all` selection (22 signals) | Fixed |

For example, `VIEW=result bash /tmp/vivado-lenet/run_custom.sh demo` produces only the LeNet result view's 21 signals. The original `system_verilog/demo/run_demo.sh` also accepts `VIEW`. BERT/GPT keep their explicit focused dump lists. These choices affect dump files; select the corresponding signals manually when using Vivado's native Wave window.

## 3. Three choices for every standalone workload

Choose `--case 1`, `--case 2` or `--case 3` using this table:

| Demo sheet entry | `--model` | Case 1 | Case 2 | Case 3 |
|---|---|---|---|---|
| 1: FashionMNIST MLP | `mlp` | Ankle-boot PNG above | Pullover PNG above | Trouser PNG above |
| 2: trained MNIST LeNet | `lenet` | Digit 7 PNG | Digit 2 PNG | Digit 1 PNG |
| 3: Speech Commands DS-CNN-S | `audio` | Bundled `yes` clip | Bundled `no` clip | Bundled `on` clip |
| 4a, 4b, 4c: BERT and its comparisons | `bert` | “A great movie for the whole family.” | “This movie is terrible and boring.” | “The acting was good but the story was bad.” |
| 5a, 5b: GPT and its cache comparison | `gpt` | IDs `45,50,9,39,37,10` | IDs `9,39,37,10,9,40` | IDs `37,10,9,40,53,66` |
| 6: LeNet P/K sweep | `sweep` | Existing deterministic image 0 | Existing deterministic image 1 | Existing deterministic image 2 |

Example commands for the second choice of each model:

```bash
for model in mlp lenet audio bert gpt sweep; do
  "$PYTHON" testing/prepare_inputs.py --model "$model" --case 2 --output "/tmp/test-$model-2"
  bash "/tmp/test-$model-2/run_custom.sh"
done
```

To run all three choices, wrap that loop in `for case in 1 2 3; do ...; done`, using `--case "$case"` and a new output path containing the case number. Transformer simulations can take several minutes each.

The sweep cases are synthetic hardware validation inputs, **not trained MNIST recognition**. Each selected image is repacked for all five configurations: P=4/8/16 with K=8/8/8, plus P=8 with K=5/8/3 and K=5/8/2. The runner checks all five.

### Audio inputs and additional downloads

The three WAV files are already available; no audio download is needed for the examples:

```text
submission/03_DSCNN_SpeechCommands/Miscellaneous/clips/yes/022cd682_nohash_0.wav
submission/03_DSCNN_SpeechCommands/Miscellaneous/clips/no/096456f9_nohash_0.wav
submission/03_DSCNN_SpeechCommands/Miscellaneous/clips/on/022cd682_nohash_0.wav
```

Choose the WAV with `--wav`, then use the generated memories in your testbench:

```bash
"$PYTHON" testing/prepare_inputs.py --model audio \
  --wav submission/03_DSCNN_SpeechCommands/Miscellaneous/clips/yes/022cd682_nohash_0.wav \
  --output /tmp/test-audio-yes
bash /tmp/test-audio-yes/run_custom.sh
```

These existing clips are reused without duplicate copies. The `off` clip is also retained for the original four-clip testbench batch. `--case 1`, `2`, and `3` select `yes`, `no`, and `on`, respectively.

For more examples, download the [Speech Commands V1 archive](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz). This is a large download, so it is optional:

```bash
mkdir -p /tmp/speech-commands-v1
curl -fL --retry 3 \
  https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz \
  -o /tmp/speech_commands_v0.01.tar.gz
tar -xzf /tmp/speech_commands_v0.01.tar.gz -C /tmp/speech-commands-v1

"$PYTHON" testing/prepare_inputs.py --model audio \
  --wav /tmp/speech-commands-v1/yes/022cd682_nohash_0.wav \
  --output /tmp/test-audio-download
bash /tmp/test-audio-download/run_custom.sh
```

Use mono, 16-bit PCM WAV files. The existing preprocessor resamples to 16 kHz, pads/truncates to one second and produces the model's 49×10 MFCC input. Keyword classes are `yes, no, up, down, left, right, on, off, stop, go, unknown, silence` in that order.

### BERT and GPT input files

Three editable inputs for each model are included under `Miscellaneous/inputs/`:

| Model/folder | Files | Contents |
|---|---|---|
| `submission/04_BERT_SST2/Miscellaneous/inputs/` | `case_1.txt`, `case_2.txt`, `case_3.txt` | The three review sentences listed above, in UTF-8 text |
| `submission/05_GPT_TinyStories/Miscellaneous/inputs/` | `case_1_tokens.txt`, `case_2_tokens.txt`, `case_3_tokens.txt` | The three six-token prompts listed above, as decimal IDs |

Select a file, prepare its memory inputs and matching expected outputs, then update the testbench paths to the prepared directory:

```bash
"$PYTHON" testing/prepare_inputs.py --model bert \
  --text-file submission/04_BERT_SST2/Miscellaneous/inputs/case_1.txt \
  --output /tmp/test-bert-file
bash /tmp/test-bert-file/run_custom.sh

"$PYTHON" testing/prepare_inputs.py --model gpt \
  --tokens-file submission/05_GPT_TinyStories/Miscellaneous/inputs/case_1_tokens.txt \
  --output /tmp/test-gpt-file
bash /tmp/test-gpt-file/run_custom.sh
```

Change the filename to choose another input. `--case 1/2/3` reads the corresponding bundled file automatically. You can also supply your own sentence file or token-ID file. GPT files must contain exactly six IDs from 0 to 511, separated by commas or whitespace; they are not natural-language text files because the matching trained word vocabulary is not bundled.

For Vivado, the audio/BERT/GPT benches use `INPUT_DIR` for input and expected-output files. Point it to the prepared model's `HDL/mem/p8` (audio) or `HDL/mem/p16` (BERT/GPT) folder. Keep `ROM_DIR` (audio) or `MEM_DIR` (BERT/GPT) pointing to the corresponding weight folder. Use absolute paths accessible to Vivado, then relaunch simulation.

### Your own image, sentence or token prompt

```bash
# A white digit on a black background; --label is optional dataset truth.
"$PYTHON" testing/prepare_inputs.py --model lenet --image /path/to/digit.png \
  --label 7 --output /tmp/test-my-digit
bash /tmp/test-my-digit/run_custom.sh

# A new sentence, using the repository's matching BERT vocabulary.
"$PYTHON" testing/prepare_inputs.py --model bert --text "This film is good." \
  --output /tmp/test-my-review
bash /tmp/test-my-review/run_custom.sh

# Exactly six IDs from this project's 512-token GPT vocabulary.
"$PYTHON" testing/prepare_inputs.py --model gpt --tokens 45,50,9,39,37,10 \
  --output /tmp/test-my-prompt
bash /tmp/test-my-prompt/run_custom.sh
```

Images become grayscale 28×28. Add `--invert` for a dark digit/object on a white background. MLP pixels are quantized to 0…127. Trained LeNet pixels are quantized to 0…15 and zero-padded to 32×32. Use `--model mlp --image ...` for your own clothing image. These small classifiers expect dataset-like images; resizing an arbitrary photograph does not make it a suitable classification example.

BERT inserts CLS/SEP, pads to 32 tokens and truncates the text to 30 word/punctuation tokens. Unknown vocabulary words are reported and use UNK. The example sentences are test inputs, not promises of particular sentiment predictions.

GPT case 1 is the stored prompt; cases 2 and 3 are six-token windows from its saved prompt/continuation. **The matching GPT word vocabulary is not bundled**, so these are explicitly token-ID tests. Do not use a generic GPT/BERT tokenizer or interpret the IDs as its vocabulary. Every test generates five new tokens and compares the full eleven-token sequence with a fresh integer reference.

## 4. Transformer comparison scenarios

Use the **same case number** on both sides. The default is the current optimized RTL. These examples use BERT case 1 and GPT case 1; cases 2 and 3 work with the same flags.

```bash
# 4a / 4b / 4c: current BERT, CLS-only enabled, shared packed activation RAM.
"$PYTHON" testing/prepare_inputs.py --model bert --case 1 --output /tmp/bert-current
bash /tmp/bert-current/run_custom.sh

# 4b: disable the final-layer CLS-only optimization in the temporary RTL copy.
"$PYTHON" testing/prepare_inputs.py --model bert --case 1 --variant bert-no-cls \
  --output /tmp/bert-full-last-layer
bash /tmp/bert-full-last-layer/run_custom.sh

# 4c: historical RTL from system_verilog/demo/rtl_before (d1d1bbe).
"$PYTHON" testing/prepare_inputs.py --model bert --case 1 --variant bert-before \
  --output /tmp/bert-before-packed-ram
bash /tmp/bert-before-packed-ram/run_custom.sh

# 5a / 5b: GPT with KV cache enabled.
"$PYTHON" testing/prepare_inputs.py --model gpt --case 1 --output /tmp/gpt-cache-on
bash /tmp/gpt-cache-on/run_custom.sh

# 5b: same prompt with runtime KV caching disabled.
"$PYTHON" testing/prepare_inputs.py --model gpt --case 1 --variant gpt-no-kv \
  --output /tmp/gpt-cache-off
bash /tmp/gpt-cache-off/run_custom.sh
```

The historical BERT copy uses its matching historical testbench with added CLS/logit/prediction checks. The other variants retain their normal correctness benches. Compare cycles in the logs and confirm identical reference outputs. Add `demo` to any `run_custom.sh` command for a waveform. Cycle comparisons are simulation results, not new FPGA resource/timing measurements.

## 5. Five input options for the unified accelerator

These use the same wrapper host interface and test **one selected engine per run**:

| Option | Model select | Input | Configuration |
|---|---|---|---|
| 1: `mlp` | `000` | FashionMNIST ankle boot, case 1 | P=8 MLP memories |
| 2: `lenet` | `001` | MNIST digit-7-shaped input, case 1 | Existing synthetic LeNet weights, P=8, K=5/5/5, zero shifts |
| 3: `audio` | `010` | Bundled “yes” WAV, case 1 | P=8, K=16, calibrated shifts |
| 4: `bert` | `011` | “A great movie for the whole family.” | Transformer P=16 |
| 5: `gpt` | `100` | IDs `45,50,9,39,37,10` | Transformer P=16, five new tokens |

Prepare and run all five, or run one loop iteration manually:

```bash
for model in mlp lenet audio bert gpt; do
  "$PYTHON" testing/prepare_inputs.py --model "$model" --case 1 --unified \
    --output "/tmp/unified-$model"
  bash "/tmp/unified-$model/run_custom.sh"
done
```

You can also use `--case 2/3`, `--image`, `--wav`, `--text`/`--text-file` or `--tokens`/`--tokens-file` with the corresponding unified model. The helper recomputes expectations using the **wrapper's own memories**, including its P=8 MLP and synthetic LeNet. The unified LeNet result is a numerical hardware test; it is **not a meaningful trained digit prediction**. Use standalone `--model lenet` for trained MNIST recognition.

The temporary unified benches retain all output checks and replace old input-specific spot checks with expectations for the selected input. They select the model with `+MODEL=...` and use regenerated files at the normal memory paths. Merely passing the original unified runner `+INPUT_FILE=...` disables its normal golden comparisons, so that alone is not a correctness test.

The filtered run's existing “ALL ACCELERATOR WORKLOADS PASSED” banner refers only to the selected model. The five iterations above exercise all five engines separately; the original submission unified runner exercises the original five inputs sequentially in one simulation.

## Keep generated files outside the submission

Everything produced by these examples goes into `/tmp`: downloaded inputs, prepared copies, logs, compiled simulations and optional waveforms. Keep this `testing/` guide/helper outside the final ZIP. `/tmp` may be cleared on reboot; choose another directory outside the repository with `--inputs` and `--output` if you want to keep your tests.
