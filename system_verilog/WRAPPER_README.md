# COL-8085 Unified AI Inference Hardware Accelerator Wrapper

This directory contains the synthesizable SystemVerilog implementation of the **Unified AI Inference Hardware Accelerator Wrapper** ([unified_accelerator_top.sv](file:///Users/krishjain/Desktop/Hardware-Project/system_verilog/rtl/unified_accelerator_top.sv)). The wrapper integrates all five neural network benchmarks specified in the COL-8085 curriculum into a single, high-throughput, hardware-controlled System-on-Chip (SoC) accelerator IP.

---

## 1. Supported Neural Network Workloads

| `model_sel` | Workload | Dataset / Domain | Architecture Highlights | Primary Output |
| :---: | :--- | :--- | :--- | :--- |
| `3'b000` | **MLP** | FashionMNIST | $784 \to 256 \to 128 \to 10$, ReLU activations, 16-way SIMD | 10 Logits & Argmax Class (`pred_class`) |
| `3'b001` | **CNN (Image)** | LeNet-5 (Images) | Conv2D $\to$ MaxPool $\to$ Conv2D $\to$ MaxPool $\to$ Dense layers | 10 Logits & Argmax Class (`pred_class`) |
| `3'b010` | **CNN (Audio)** | Audio Spectrogram | $40 \times 100 \times 1$ Log-Mel Spectrogram $\to$ Conv $\to$ Pool $\to$ Dense | 10 Logits & Argmax Class (`pred_class`) |
| `3'b011` | **BERT** | SST-2 Sentiment | Bidirectional Transformer Encoder ($N=32, d=64, 4$ heads), QKV MatMul, Softmax, FFN | Binary Sentiment Logits & Class ($0=\text{Neg}, 1=\text{Pos}$) |
| `3'b100` | **GPT** | TinyStories Language Model | Autoregressive Decoder ($N=32, d=64, V=512$, Causal Mask, KV-Cache) | Generated Next-Token Stream (`gen_token_ids`) |

---

## 2. Top-Level Port Architecture

The accelerator exposes a standard memory-mapped host interface with a 128-bit wide input bus (16 lanes of signed INT8 data), matching the parallel SIMD lanes ($P=16$) used throughout the execution datapaths.

```
                         +-----------------------------------------------+
                         |          unified_accelerator_top              |
                         |                                               |
  clk, reset ------------>                                               |
  start ----------------->                                    done ----->
  model_sel [2:0] ------->                                    busy ----->
  param_0, param_1 ------>                                               |
                         |   Demux               Submodules       Mux    |
  in_addr [11:0] -------->    |----> MLP Net        --------|      |----> out_logits [9:0][31:0]
  in_data [15:0][7:0] --->    |----> LeNet CNN      --------|      |----> pred_class [15:0]
  in_mask [15:0] -------->    |----> Audio CNN      --------|      |----> gen_token_ids [31:0][15:0]
  in_we ----------------->    |----> BERT SST-2     --------|      |----> gen_tokens_count [15:0]
                         |    |----> GPT Decoder    --------|      |----> total_cycles [31:0]
                         +-----------------------------------------------+
```

### Signal Definitions

| Signal | Direction | Width | Description |
| :--- | :---: | :---: | :--- |
| `clk` | Input | 1 | Master positive-edge system clock |
| `reset` | Input | 1 | Synchronous active-high reset |
| `start` | Input | 1 | Pulsed high for 1 cycle to launch inference on selected model |
| `model_sel` | Input | 3 | Selects target workload (`000`: MLP, `001`: LeNet, `010`: AudioCNN, `011`: BERT, `100`: GPT) |
| `param_0` | Input | 16 | Optional workload parameter (e.g. GPT prompt length $T_{\text{prompt}}$) |
| `param_1` | Input | 16 | Optional workload parameter (e.g. GPT total generation sequence limit $T_{\text{max}}$) |
| `in_addr` | Input | 12 | Input row/token index buffer address |
| `in_data` | Input | 128 (16$\times$8) | 16 packed signed INT8 input bytes per cycle |
| `in_mask` | Input | 16 | Byte-write enable strobe (1 bit per byte) |
| `in_we` | Input | 1 | Host input write enable |
| `done` | Output | 1 | Pulses high for 1 cycle when inference completes |
| `busy` | Output | 1 | Asserted high while computation is actively executing |
| `pred_class` | Output | 16 | Hardware-calculated Argmax predicted class label |
| `out_logits` | Output | 10$\times$32 | 10 output class logits (signed INT32 accumulators) |
| `gen_token_ids`| Output | 32$\times$16 | Autoregressively generated token IDs (GPT workload) |
| `gen_tokens_count` | Output | 16 | Total tokens present in generated buffer |
| `total_cycles` | Output | 32 | Hardware cycle counter measuring exact wall-clock latency |

---

## 3. Workload Data Ingestion Protocols

### 3.1 FashionMNIST MLP (`model_sel = 3'b000`)
- **Input Dimensions:** 784 pixels ($28 \times 28$).
- **Bus Transfers:** 49 rows $\times$ 16 bytes = 784 bytes.
- **Write Sequence:** Host drives `in_addr = 0..48`, `in_data = img[r]`, `in_we = 1`.
- **Trigger:** Host pulses `start = 1`.

### 3.2 LeNet-5 Image CNN (`model_sel = 3'b001`)
- **Input Dimensions:** 1024 pixels ($32 \times 32 \times 1$).
- **Bus Transfers:** 64 rows $\times$ 16 bytes = 1024 bytes.
- **Write Sequence:** Host drives `in_addr = 0..63`, `in_data = img[r]`, `in_we = 1`.
- **Trigger:** Host pulses `start = 1`.

### 3.3 Audio Spectrogram CNN (`model_sel = 3'b010`)
- **Software Pre-processing:** 16 kHz mono WAV input is converted to a $40 \times 100$ log-mel spectrogram via [preprocess_audio.py](file:///Users/krishjain/Desktop/Hardware-Project/system_verilog/preProcess/preprocess_audio.py) and quantized to signed INT8, producing 4000 bytes.
- **Bus Transfers:** 250 rows $\times$ 16 bytes = 4000 bytes.
- **Write Sequence:** Host drives `in_addr = 0..249`, `in_data = spectrogram[r]`, `in_we = 1`.
- **Trigger:** Host pulses `start = 1`.

### 3.4 BERT SST-2 Sentiment (`model_sel = 3'b011`)
- **Input Dimensions:** 32 sequence token IDs.
- **Bus Transfers:** 32 transfers writing `token_id[10:0]` into `in_data[1:0]` (16-bit word).
- **Write Sequence:** Host drives `in_addr = 0..31`, `in_data[0] = tok[7:0]`, `in_data[1] = tok[15:8]`, `in_we = 1`.
- **Trigger:** Host pulses `start = 1`.

### 3.5 TinyStories GPT Generative Decoder (`model_sel = 3'b100`)
- **Input Dimensions:** Variable prompt length $T_{\text{prompt}} \le 32$.
- **Parameters:** `param_0 = prompt_len`, `param_1 = max_tokens`.
- **Write Sequence:** Host loads prompt token IDs into addresses `0..prompt_len-1`.
- **Trigger:** Host pulses `start = 1`. The hardware iteratively runs autoregressive decode steps with KV-caching until `max_tokens` is reached or an `<eos>` token is sampled.

---

## 4. Verification and Benchmark Results

The complete unified accelerator has been verified using Icarus Verilog (`iverilog 12.0`) with bit-exact parity against PyTorch / NumPy golden models across all 5 benchmarks:

| Model | Target Dataset | Status | Latency (Clock Cycles) | Golden Hardware Output |
| :--- | :--- | :---: | :---: | :--- |
| **MLP** | FashionMNIST | **PASS** | 14,761 cycles | Class `9` (Ankle boot), Logit: `+8658` |
| **LeNet-5** | Image Dataset | **PASS** | 40,878 cycles | Class `3`, Logits: `[3584, -1, -3586, 3587, ...]` |
| **AudioCNN** | Log-Mel Spectrogram | **PASS** | 117,648 cycles | Class `0`, Logits: `[320, -402, 6, -235, ...]` |
| **BERT** | SST-2 Sentiment | **PASS** | 97,361 cycles | Class `0` (Negative), Logits: `[27, -39]` |
| **GPT** | TinyStories LM | **PASS** | 72,292 cycles | Generated 5 tokens: `[9, 40, 53, 66, 26]` ("a little girl named lily") |

---

## 5. Execution Guide

To simulate the unified accelerator wrapper on any workload:

```bash
# 1. Simulate an individual workload:
./system_verilog/run_unified_accelerator.sh mlp
./system_verilog/run_unified_accelerator.sh lenet
./system_verilog/run_unified_accelerator.sh audio
./system_verilog/run_unified_accelerator.sh bert
./system_verilog/run_unified_accelerator.sh gpt

# 2. Run the complete sequential regression across all 5 models:
./system_verilog/run_unified_accelerator.sh all
```

---

## 6. How to Provide Custom Inputs

Custom inputs can be supplied either **directly from the CLI** or **via the hardware bus protocol in RTL / testbenches**:

### 6.1 CLI / Script Invocation with Custom Inputs

The runner script [`run_unified_accelerator.sh`](file:///Users/krishjain/Desktop/Hardware-Project/system_verilog/run_unified_accelerator.sh) supports passing custom hex files and runtime parameters:

```bash
# FashionMNIST MLP with a custom image:
./system_verilog/run_unified_accelerator.sh mlp path/to/my_image.hex

# LeNet-5 CNN with a custom 32x32 image:
./system_verilog/run_unified_accelerator.sh lenet path/to/my_lenet_input.hex

# Audio Spectrogram CNN with a custom log-mel spectrogram:
./system_verilog/run_unified_accelerator.sh audio path/to/my_audio_spectrogram.hex

# BERT with custom token sequence:
./system_verilog/run_unified_accelerator.sh bert path/to/my_tokens.mem

# GPT with custom prompt and sequence length (prompt_len=8, total_tokens=16):
./system_verilog/run_unified_accelerator.sh gpt path/to/prompt.mem 8 16
```

### 6.2 Preprocessing Raw Inputs into Hardware Formats

| Workload | Raw Input Type | Preprocessor Command | Generated Output |
| :--- | :--- | :--- | :--- |
| **Audio CNN** | 16 kHz Mono WAV | `python3 system_verilog/preProcess/preprocess_audio.py <audio.wav> <out.hex>` | 250 rows of 16 signed bytes (`mem/audio/audio_input.hex`) |
| **GPT LM** | Text Prompt String | `python3 system_verilog/python/verify_tinystories.py --prompt "your text here" --num_tokens 5` | Tokenized prompt IDs (`mem/gpt/prompt_tokens.mem`) |
| **BERT** | Sentence String | `python3 system_verilog/python/test_sst2.py --text "your text here"` | 32 token IDs (`mem/bert/input_tokens.mem`) |
| **MLP / LeNet** | Image / NumPy | `python3 system_verilog/python/weight_gen/export_mlp_tables.py` | 16-byte packed hex words |

### 6.3 Hardware Bus Protocol (RTL / Testbench Integration)

When interfacing to `unified_accelerator_top` from a host controller, DMA engine, or testbench:

```systemverilog
// 1. Select the target model:
model_sel = 3'b000; // 0=MLP, 1=LeNet, 2=Audio, 3=BERT, 4=GPT

// 2. Set runtime parameters (if model requires them):
param_0 = 16'd6;   // GPT: prompt length
param_1 = 16'd11;  // GPT: max sequence length

// 3. Stream data rows over the 128-bit bus:
for (int r = 0; r < NUM_ROWS; r++) begin
    @(negedge clk);
    in_we   = 1'b1;
    in_addr = r;
    in_mask = 16'hFFFF;
    in_data = my_data_row[r]; // 16 bytes: in_data[15:0][7:0]
end
@(negedge clk);
in_we = 1'b0;

// 4. Pulse start for 1 cycle:
start = 1'b1;
@(negedge clk);
start = 1'b0;

// 5. Wait for done and read results:
while (!done) @(negedge clk);
// Read: pred_class, out_logits, gen_token_ids, total_cycles
```
