# INT8 TinyStories GPT Autoregressive Decoder Accelerator with KV-Cache

This directory contains the complete, pure synthesizable SystemVerilog RTL implementation of an **INT8 GPT Autoregressive Decoder Accelerator** designed for the **TinyStories language generation task** (`VOCAB_SIZE = 512`, `SEQ_LEN = 32`, `D_MODEL = 64`, `NUM_HEADS = 4`, `D_FF = 256`, `NUM_LAYERS = 2`, `P = 16`).

The architecture implements **causal self-attention masking** ($i \le \text{cur\_pos}$) and a **hardware KV-Cache** (`kv_cache_en`), reducing per-token incremental generation time by **~17×** compared to full-sequence recomputation. The entire design is 100% vendor-independent SystemVerilog RTL with zero proprietary IP blocks, verifiable locally using Icarus Verilog (`iverilog`) and PyTorch.

---

## 1. Quick Start Commands

### A. Run Hardware Inference & Verification (Fast, ~4 seconds)
Runs the trained model on any custom English prompt, calculates the PyTorch golden tokens, executes the SystemVerilog hardware simulation with `kv_cache_en = 1`, and verifies bit-exactness:
```bash
# Default prompt: "once upon a time there was" generating 5 new tokens:
./verify_tinystories.sh

# Or provide your own prompt and number of generated tokens:
./verify_tinystories.sh "one day a little boy was" 5
./verify_tinystories.sh "there was a little girl named" 5
```

### B. Train PyTorch Model & Export Calibrated RTL Weights
Downloads a ~2MB slice of Microsoft Research's TinyStories dataset, trains the 167K-parameter PyTorch model with Cosine Annealing and gradient clipping, calibrates fixed-point INT8 scales, and exports all `.mem` files:
```bash
./train_tinystories.sh [EPOCHS] [MAX_STEPS] [LEARNING_RATE] [GEN_TOKENS]
# Example:
./train_tinystories.sh 5 2500 2e-3 5
```

### C. Run Full Hardware Speedup Benchmark (`kv_cache_en = 0` vs. `kv_cache_en = 1`)
Runs the exact same prompt with both full sequence recomputation and KV-cache decode, asserting 100% bit-exact token equality and printing the cycle speedup factor:
```bash
./run_gpt_top.sh
```

---

## 2. Model & Hardware Architecture Specifications

All model and hardware dimensions are power-of-two values chosen so that layer normalization division, variance shifts, attention head slicing, and attention scale factor ($1/\sqrt{d_k}$) map directly to **arithmetic right shifts (`>>>`)**:

| Parameter | Symbol | Value | Hardware / Arithmetic Rationale |
| :--- | :---: | :---: | :--- |
| **Vocabulary Size** | $V$ | `512` | 9-bit address space (`logic [8:0]`), covering ~87% of TinyStories text. |
| **Sequence Length** | $N$ | `32` | Maximum autoregressive context window. |
| **Model Dimension** | $d$ | `64` | $\log_2(d) = 6$ for LayerNorm mean and variance shift (`>>> 6`). |
| **Attention Heads** | $H$ | `4` | Parallel multi-head self-attention processing ($d_k = 16, d_v = 16$). |
| **Head Dimension** | $d_k, d_v$ | `16` | $\sqrt{d_k} = \sqrt{16} = 4 \implies$ exact `>>> 2` arithmetic right shift. |
| **FFN Expansion** | $d_{ff}$ | `256` | $4 \times d$ hidden expansion with saturating ReLU activation. |
| **Decoder Layers** | $L$ | `2` | 2 logical layers folded onto **1 physical `transformer_block`** (`CAUSAL=1`). |
| **Vector Parallelism** | $P$ | `16` | SIMD execution lanes (16 parallel MACs and byte lanes). |
| **Special Tokens** | — | `0..3` | `0`: `<pad>`, `1`: `<unk>`, `2`: `<bos>`, `3`: `<eos>` |

### Data Representation & Precision
* **Activations & Weights:** Signed 8-bit integers (`logic signed [7:0]`, range $[-128, 127]$).
* **Accumulators & Biases:** Signed 32-bit integers (`logic signed [31:0]`).
* **Fixed-Point Requantization:** Handled by [`post_proc.sv`](rtl/post_proc.sv) with rounding bias and saturation clamping:
  $$\text{INT8} = \text{clamp}\left(\frac{\text{acc} \times \text{mult} + 2^{\text{shift}-1}}{2^{\text{shift}}}\right)$$

---

## 3. Mathematical Formulation

### 3.1 Causal Multi-Head Attention with KV-Cache
For a new token $x_{\text{new}}$ generated at position $t = \text{cur\_pos}$:
1. **Query Projection ($1 \times 64 \cdot 64 \times 64$):**
   $$q_t = x_{\text{new}} W_Q + b_Q$$
2. **Key & Value Incremental Projections ($1 \times 64 \cdot 64 \times 64$):**
   $$k_t = x_{\text{new}} W_K + b_K, \quad v_t = x_{\text{new}} W_V + b_V$$
3. **KV-Cache Update (Zero-recompute append):**
   $$K_{0:t} = \begin{bmatrix} K_{0:t-1} \\ k_t \end{bmatrix}, \quad V_{0:t} = \begin{bmatrix} V_{0:t-1} \\ v_t \end{bmatrix}$$
4. **Scaled Dot-Product Attention with Causal Mask:**
   $$\text{Attn}(q_t, K_{0:t}, V_{0:t}) = \text{Softmax}\left(\frac{q_t K_{0:t}^T}{\sqrt{d_k}} + M_{\le t}\right) V_{0:t}$$
   Where $M_{\le t}[j] = 0$ for $j \le t$ and $-\infty$ (masked out) for $j > t$.

### 3.2 Transformer Decoder Block
$$\tilde{x}_1 = \text{LayerNorm}_1(x_{\text{new}} + \text{MHSA}(x_{\text{new}}))$$
$$\tilde{x}_2 = \text{LayerNorm}_2(\tilde{x}_1 + \text{FFN}(\tilde{x}_1))$$
Where $\text{FFN}(u) = \text{ReLU}(u W_1 + b_1) W_2 + b_2$.

### 3.3 Language Model Head & Greedy Argmax
$$z_t = \tilde{x}_{2, L-1} W_{\text{LM}} + b_{\text{LM}} \quad (1 \times 512)$$
$$\hat{y}_{t+1} = \arg\max_{c \in \{0, \dots, V-1\}} z_t[c]$$

---

## 4. Top-Level Datapath & System Architecture

```mermaid
graph TD
    Prompt[Prompt Token IDs] -->|cur_pos = 0..P_LEN-1| EMB[embedding_layer: Token + Pos + LN]
    EMB -->|Single token or full seq| BUF_A[Ping-Pong Activation BUF_A]
    
    subgraph Folded Decoder Core [transformer_block.sv - CAUSAL=1, Layer Folded]
        BUF_A -->|layer_id = 0| DEC_L0[transformer_block: MHSA + LN1 + FFN + LN2]
        DEC_L0 -->|Write intermediate| BUF_B[Ping-Pong Activation BUF_B]
        BUF_B -->|layer_id = 1| DEC_L1[transformer_block: MHSA + LN1 + FFN + LN2]
        DEC_L1 -->|Write final rep| BUF_A
    end

    subgraph KV Cache [attention_core.sv]
        K_RAM[(K RAM: Layer 0 & 1)]
        V_RAM[(V RAM: Layer 0 & 1)]
        KT_RAM[(K^T RAM: Layer 0 & 1)]
    end

    DEC_L0 <-->|Read / Append K, V| KV_Cache
    DEC_L1 <-->|Read / Append K, V| KV_Cache

    BUF_A -->|cur_pos vector| LM[lm_head: 1x64 . 64x512 Projection]
    LM --> ArgMax[Parallel Streaming Argmax]
    ArgMax -->|next_token_id| Append[Append to token_id_mem at cur_pos + 1]
    Append -->|Increment cur_pos| EMB
```

### Top-Level FSM States:
1. **`S_IDLE`**: Latches prompt tokens, resets cycle counter, and initializes `cur_pos` (starts at `0` for KV-cache prefill).
2. **`S_INIT_POS` / `S_EMBED`**: Runs [`embedding_layer.sv`](rtl/embedding_layer.sv). In KV-cache mode, fetches, normalizes, and emits only the single row `cur_pos` at `out_row = 0`.
3. **`S_DEC_L0_LD` $\to$ `S_DEC_L0`**: Loads activations into [`transformer_block.sv`](rtl/transformer_block.sv) and executes Layer 0 with `layer_id = 0`.
4. **`S_DEC_L1_LD` $\to$ `S_DEC_L1`**: Streams Layer 0 output into [`transformer_block.sv`](rtl/transformer_block.sv) with `layer_id = 1`. During prompt prefill, skips LM Head and advances `cur_pos`.
5. **`S_LM_HEAD_LD` $\to$ `S_LM_HEAD`**: Passes the final layer's representation vector into [`lm_head.sv`](rtl/lm_head.sv) to compute vocabulary logits and extract `argmax`.
6. **`S_STEP_TOKEN` $\to$ `S_ADVANCE_POS`**: Appends predicted `next_token_id` into `token_id_mem[cur_pos + 1]`, increments `cur_pos`, and launches the next single-token decode step.
7. **`S_DONE`**: Generation complete; asserts `ap_done` and outputs complete token sequence.

---

## 5. Hardware KV-Cache Implementation (`kv_cache_en = 1`)

### 5.1 Layer-Folded Cache Memories
In [`attention_core.sv`](rtl/attention_core.sv), the Key and Value RAMs are sized to hold keys and values for all `NUM_LAYERS = 2` without collision:
* `u_k`, `u_kt`, and `u_v` address depths are multiplied by `NUM_LAYERS = 2`.
* Addressed via `layer_offset_k`, `layer_offset_kt`, and `layer_offset_v` (`layer_id * DEPTH`).

### 5.2 Zero-Touch Single-Row Appends
When `kv_cache_en = 1`:
* **Projection Dimensions**: Matrix multiplication operates with $m\_dim = 1$ for `PROJ_Q`, `PROJ_K`, and `PROJ_V`.
* **Value ($V$) Cache Write**: The new token's $V$ vector is written directly into slot `cur_pos`:
  ```verilog
  pp_in_base = AW'(layer_offset_v + (mm_c_base >> LP) * SEQ_LEN + cur_pos);
  ```
* **Key ($K$) Cache Write**: Directly written to row `cur_pos`:
  ```verilog
  pp_in_base = AW'(layer_offset_k + (cur_pos * DK_GROUPS) + (mm_c_base >> LP));
  ```
  Tokens $0 \dots \text{cur\_pos}-1$ remain cached in BRAM.

### 5.3 Single-Group $K^T$ Transpose Optimization
Because $K^T$ is column-packed in 16-token groups ($P = 16$), writing the new key at row `cur_pos` only affects the single group containing `cur_pos`:
```verilog
tk_g <= cur_pos >> 4; // group 0 for tokens 0..15, group 1 for tokens 16..31
```
`TRANSP_K` transposes only that active 16-token group and immediately advances to `SCORES`, cutting transpose time from 544 cycles to **272 cycles**.

### 5.4 Causal Masking in Hardware Softmax
The attention scores evaluate up to all 32 columns, but future tokens are masked out before the exponential LUT:
```verilog
sm_in_mask[i] <= (i < SEQ_LEN) && (!is_causal || (i <= cur_pos));
```

### 5.5 Single-Row Execution Across Core Modules
When `kv_cache_en = 1`, all subsequent modules operate on $m\_dim = 1$:
* `u_matmul_wo` in [`mhsa_core.sv`](rtl/mhsa_core.sv): $1 \times 64 \cdot 64 \times 64$
* LayerNorm 1 in [`transformer_block.sv`](rtl/transformer_block.sv): 1 row ($D=64$)
* `u_ffn` in [`ffn_core.sv`](rtl/ffn_core.sv): $1 \times 64 \cdot 64 \times 256 \to 1 \times 256 \cdot 256 \times 64$
* LayerNorm 2 in [`transformer_block.sv`](rtl/transformer_block.sv): 1 row ($D=64$)

---

## 6. Detailed SystemVerilog Module Breakdown

| Module | File | Function & Microarchitectural Details |
| :--- | :--- | :--- |
| **`gpt_decoder_top`** | [`rtl/gpt_decoder_top.sv`](rtl/gpt_decoder_top.sv) | Top-level controller managing prompt prefill, autoregressive loop, ping-pong RAMs, token ID memory, and simulation cycle counting. |
| **`transformer_block`** | [`rtl/transformer_block.sv`](rtl/transformer_block.sv) | Transformer block (shared with BERT; `CAUSAL=1` here) folding Layer 0 & 1 onto one physical instance. Instantiates MHSA, FFN, and dual integer LayerNorms with residual adders. |
| **`mhsa_core`** | [`rtl/mhsa_core.sv`](rtl/mhsa_core.sv) | Multi-Head Self-Attention wrapper that dispatches 4 heads through `attention_core`, followed by $W_O$ output projection. |
| **`attention_core`** | [`rtl/attention_core.sv`](rtl/attention_core.sv) | Scaled dot-product attention engine with folded KV-cache BRAMs, causal softmax masking, single-group transpose, and attention-value accumulation. |
| **`ffn_core`** | [`rtl/ffn_core.sv`](rtl/ffn_core.sv) | Two-layer feed-forward network ($64 \to 256 \to 64$) with signed saturating ReLU activation and $P=16$ SIMD lanes. |
| **`embedding_layer`** | [`rtl/embedding_layer.sv`](rtl/embedding_layer.sv) | Dual ROM lookup (Token + Positional embeddings), vector addition, and integer LayerNorm. Features `single_token_en` for single-row KV-cache fetch. |
| **`lm_head`** | [`rtl/lm_head.sv`](rtl/lm_head.sv) | Vocabulary projection ($1 \times 64 \cdot 64 \times 512$) via `matmul_v2.sv`, clocked activation alignment, and streaming 1-cycle argmax across all 512 classes. |
| **`layernorm`** | [`rtl/layernorm.sv`](rtl/layernorm.sv) | Fixed-point integer LayerNorm computing mean, variance, reciprocal square root via 256-entry Q8.8 `rsqrt_rom`, and affine scale/shift. |
| **`softmax`** | [`rtl/softmax.sv`](rtl/softmax.sv) | 32-element fixed-point softmax with max-subtraction, negative exponential ROM lookup (`exp_rom`), causal masking, and fixed-point normalization. |
| **`matmul_v2`** | [`rtl/matmul_v2.sv`](rtl/matmul_v2.sv) | Parameterized $P$-lane matrix multiplication engine ($P=16$) with packed RAM/ROM interfaces and accumulator register stages. |
| **`post_proc`** | [`rtl/post_proc.sv`](rtl/post_proc.sv) | Requantization unit applying signed multiplier, rounding bias, arithmetic right shift, and $[-128, 127]$ saturation clamping. |

---

## 7. Performance Benchmark & Speedup

Benchmarking the exact same prompt with 6 prompt tokens + 2 generated tokens:

```text
==================================================================
  CYCLE SPEEDUP BENCHMARK
==================================================================
  No-Cache Cycles  (kv_cache_en = 0): 354,516
  KV-Cache Cycles  (kv_cache_en = 1):  47,417
  Overall Speedup Factor:             7.48x FASTER (including prefill)
==================================================================
```

* **Incremental Per-Token Generation Time**:
  * Without KV-Cache (`kv_cache_en = 0`): **$\sim 177,258\text{ cycles}$** per token
  * With KV-Cache (`kv_cache_en = 1`): **$\sim 10,415\text{ cycles}$** per token
  * **Per-Token Speedup: $\sim 17.0\times$ Faster**

---

## 8. PyTorch Training & Bit-Exact Verification

### 8.1 Training on Microsoft TinyStories
* **Dataset**: Real children's story corpus ([`data/tinystories/TinyStories-subset.txt`](data/tinystories/TinyStories-subset.txt)).
* **Training Script**: [`python/weight_gen/train_tinystories.py`](python/weight_gen/train_tinystories.py) trains with AdamW, Cosine Annealing learning rate schedule, and gradient clipping.
* **Calibrated INT8 Quantization**:
  * **Dynamic Range Preservation**: LayerNorm right-shift is calibrated to `4` (`GPT_LN1_SHIFT = 4`, `GPT_LN2_SHIFT = 4`), scaling normalized activations to $S_x = 16.0$ ($\sigma \approx 16.0$, dynamic range $[-48, +48]$). This prevents the activation collapse to $[-2, +2]$ that occurs with uncalibrated post-processing.
  * **Smooth Softmax Exponentials**: [`rtl/exp_rom.sv`](rtl/exp_rom.sv) uses a fractional step size `STEP_SIZE = 0.125` ($1/8$), ensuring attention score differences $\Delta \ge 6$ do not prematurely collapse to zero.
  * **Scale Matching**: Weights are scaled by $S_w = 32.0$ (cancelled by projection shifts `>>> 5`), and biases are strictly scaled by $S_b = S_x \times S_w = 512.0$.
  * **Special Token Suppression**: Special tokens (`<pad>`, `<unk>`, `<bos>`) are masked out in `b_lm.mem` ($b_{\text{LM}} = -200000$).

### 8.2 Bit-Exact Comparison on 5 Generated Tokens
Using prompt: `"once upon a time there was"` $\to$ Tokens `[45, 50, 9, 39, 37, 10]`:
* **Generated Tokens**: `[9, 40, 53, 66, 26]` (`"a little girl named lily"`)
* **Complete Sentence**: `"once upon a time there was a little girl named lily"`

```text
==================================================================
  VERIFICATION & BIT-EXACT COMPARISON
==================================================================
Pos    | Expected (PyTorch) | Hardware (KV-Cache) | Decoded Word | Status  
-------------------------------------------------------------------------
0      | 45                 | 45                  | "once"       | PASS    
1      | 50                 | 50                  | "upon"       | PASS    
2      | 9                  | 9                   | "a"          | PASS    
3      | 39                 | 39                  | "time"       | PASS    
4      | 37                 | 37                  | "there"      | PASS    
5      | 10                 | 10                  | "was"        | PASS    
6      | 9                  | 9                   | "a"          | PASS    
7      | 40                 | 40                  | "little"     | PASS    
8      | 53                 | 53                  | "girl"       | PASS    
9      | 66                 | 66                  | "named"      | PASS    
10     | 26                 | 26                  | "lily"       | PASS    
==================================================================
[SUCCESS] TEST PASSED: All generated tokens match Python golden reference bit-for-bit!
Total Hardware Cycles: 72,290 cycles (100 MHz ~ 0.72 ms)
```

### 8.3 Additional Verified English Continuations

| Input Prompt | Hardware Generated Tokens | Decoded Sentence Continuation | Status |
| :--- | :--- | :--- | :---: |
| `"one day a little boy was"` | `[22, 44, 6, 5, 103]` | `"one day a little boy was so happy and the park"` | **PASS** |
| `"there was a little girl named"` | `[26, 4, 11, 68, 8]` | `"there was a little girl named lily. he loved to"` | **PASS** |
| `"the little dog liked to play"` | `[25, 16, 4, 11, 10]` | `"the little dog liked to play with her. he was"` | **PASS** |

---

## 9. File Structure

```text
system_verilog/
├── include/
│   └── gpt_params.svh             # Global dimensions, special tokens, fixed shifts/mults
├── rtl/
│   ├── gpt_decoder_top.sv         # Top-level autoregressive wrapper & generation FSM
│   ├── transformer_block.sv       # Layer-folded block shared with BERT (CAUSAL=1 here)
│   ├── mhsa_core.sv               # Multi-head attention orchestrator & W_O projection
│   ├── attention_core.sv          # Attention core with KV-cache BRAMs, causal softmax, & transpose
│   ├── ffn_core.sv                # Feed-forward network (W1 -> ReLU -> W2)
│   ├── embedding_layer.sv         # Token & positional embedding addition + LayerNorm
│   ├── lm_head.sv                 # LM head projection & parallel streaming argmax
│   ├── layernorm.sv               # Integer LayerNorm with Q8.8 rsqrt LUT
│   ├── softmax.sv                 # Fixed-point causal softmax with exp_rom LUT
│   ├── matmul_v2.sv               # P-lane matrix multiplier with packed ROM/RAM interfaces
│   └── post_proc.sv               # Rounding, scaling, and INT8 clamping
├── tb/
│   └── tb_gpt_decoder_top.sv      # SystemVerilog verification testbench
├── python/
│   ├── weight_gen/
│   │   └── train_tinystories.py   # PyTorch training, tokenizer, quantization, & emulator
│   └── verify_tinystories.py      # Golden reference generator for any input prompt
├── data/tinystories/
│   ├── TinyStories-subset.txt     # Downloaded TinyStories text corpus
│   └── vocab.json                 # 512-word vocabulary mapping
├── mem/gpt/               # Generated INT8 & INT32 hex memory tables
├── train_tinystories.sh           # Standalone training script
├── verify_tinystories.sh          # Fast hardware inference & verification script (~4s)
└── run_gpt_top.sh                 # Full benchmark runner (kv_cache=0 vs. kv_cache=1)
```
