# INT8 BERT Transformer Accelerator (SST-2 Sentiment Classification)

This directory contains the complete, pure synthesizable SystemVerilog RTL implementation of an **INT8 BERT Transformer Encoder Accelerator** configured for the **SST-2 (Stanford Sentiment Treebank) binary sentiment classification task** (Negative = 0, Positive = 1).

The model architecture is a 2-layer bidirectional **BERT Encoder** with a terminal `[CLS]` classification head. SST-2 is the evaluation dataset. The design is 100% vendor-independent RTL with zero black-box IP blocks, enabling bit-level verification and cycle-accurate simulation locally on macOS using Icarus Verilog (`iverilog`) or Verilator.

---

## 1. Quick Start & Simulation Command

To run the complete end-to-end simulation (weight/embedding generation, RTL compilation, execution of all 6 phases, and benchmark report):

### From repository root:
```bash
sh system_verilog/run_bert_top.sh
```

### Or inside `system_verilog/`:
```bash
cd system_verilog
./run_bert_top.sh
```

The script accepts optional command-line overrides for parameters:
```bash
./run_bert_top.sh [VOCAB_SIZE] [SEQ_LEN] [D_MODEL] [NUM_HEADS] [D_FF] [P]
# Default: ./run_bert_top.sh 2048 32 64 4 256 16
```

---

## 2. Global Model & Hardware Architecture

All model and hardware dimensions are power-of-two values chosen so that every layer division, mean calculation, and attention scaling factor ($1/\sqrt{d_k}$) reduces to **exact arithmetic right shifts (`>>>`)**:

| Parameter | Symbol | Value | Hardware / Arithmetic Rationale |
|:---|:---:|:---:|:---|
| **Vocabulary Size** | $V$ | `2048` | Compact 11-bit token address space (`logic [10:0]`), fits on-chip. |
| **Sequence Length** | $N$ | `32` | Index 0 is reserved for the `[CLS]` token; indices 1..31 for words. |
| **Hidden Dimension** | $d$ | `64` | $\log_2(d) = 6$ for LayerNorm mean and variance shift (`>>> 6`). |
| **Number of Heads** | $H$ | `4` | Parallel multi-head attention processing. |
| **Head Dimension** | $d_k, d_v$ | `16` | $\sqrt{d_k} = \sqrt{16} = 4 \implies$ exact `>>> 2` arithmetic right shift. |
| **FFN Expansion** | $d_{ff}$ | `256` | $4 \times d$ expansion with saturating ReLU activation. |
| **Encoder Layers** | $L$ | `2` | 2 logical layers folded onto **1 physical `transformer_block`** (`CAUSAL=0`). |
| **Number of Classes**| $C$ | `2` | Binary sentiment: 0 = Negative, 1 = Positive. |
| **SIMD Parallelism** | $P$ | `16` | Hardware execution lanes (16 parallel MACs / byte-lanes). |

### Data Representation
* **Activations & Weights:** Signed 8-bit integers (`logic signed [7:0]`, range $[-128, 127]$).
* **Biases & Accumulators:** Signed 32-bit integers (`logic signed [31:0]`).
* **Requantization:** Handled by [`post_proc.sv`](rtl/post_proc.sv) via fixed-point multiplier, rounding bias, and shift with clamping:
  $$\text{INT8} = \text{clamp}\left(\frac{\text{acc} \times \text{mult} + 2^{\text{shift}-1}}{2^{\text{shift}}}\right)$$

---

## 3. Top-Level Datapath & Ping-Pong Memory Architecture

The top-level wrapper ([`bert_encoder_top.sv`](rtl/bert_encoder_top.sv)) folds 2 logical encoder layers onto a single physical [`transformer_block.sv`](rtl/transformer_block.sv) using ping-pong activation buffers:

```
[Token IDs] -> embedding_layer -> BUF_A (32x64)
                                    |
            +-----------------------+
            |
            v
     transformer_block (Layer 0, full 32 tokens) -> BUF_B (32x64)
                                                 |
            +------------------------------------+
            |
            v
     transformer_block (Layer 1, [CLS] row 0 only) -> BUF_A[0] (1x64)
                                                  |
            +-------------------------------------+
            |
            v
     classifier_head -> {logit_neg, logit_pos, prediction}
```

### FSM State Machine:
1. **`S_IDLE`**: Awaits `ap_start`.
2. **`S_EMBED`**: Runs [`embedding_layer.sv`](rtl/embedding_layer.sv), writing initial $32 \times 64$ activations into `BUF_A`.
3. **`S_ENC_L0_LD` $\to$ `S_ENC_L0`**: Streams `BUF_A` into `transformer_block` with `layer_id = 0` and `is_last_layer = 0`. Computes all 32 tokens and writes results into `BUF_B`.
4. **`S_ENC_L1_LD` $\to$ `S_ENC_L1`**: Streams `BUF_B` into `transformer_block` with `layer_id = 1` and `is_last_layer = 1`. Computes keys/values for all 32 tokens, but only computes Queries, Softmax, FFN, and LayerNorms for **Row 0 (`[CLS]`)**.
5. **`S_CLASSIFY`**: Passes Row 0 from `BUF_A` (`cls_vec`) into [`classifier_head.sv`](rtl/classifier_head.sv).
6. **`S_DONE`**: Asserts `ap_done`, holding `prediction`, `logit_pos`, and `logit_neg`.

---

## 4. Module Details

### 4.1 On-Chip Embedding Layer ([`embedding_layer.sv`](rtl/embedding_layer.sv))
* **ROM Lookups:**
  * `TOKEN_EMBED_ROM`: $2048 \times 64$ INT8 table initialized with `$readmemh("token_embed.mem", ...)`.
  * `POS_EMBED_ROM`: $32 \times 64$ INT8 table initialized with `$readmemh("pos_embed.mem", ...)`.
* **Processing:** For each position $i \in [0, 31]$, reads `token_vec` and `pos_vec`, performs saturating signed addition (`token_vec[j] + pos_vec[j]`), and processes the row through an instantiated [`layernorm.sv`](rtl/layernorm.sv) ($D=64$) to output the normalized initial matrix $X$.

### 4.2 Reusable Physical Transformer Block ([`transformer_block.sv`](rtl/transformer_block.sv), `CAUSAL=0`)
Contains the full BERT-style encoder datapath:
* **Multi-Head Self-Attention ([`mhsa_core.sv`](rtl/mhsa_core.sv)):** 4 parallel [`attention_core.sv`](rtl/attention_core.sv) heads computing $Q, K, V$, scaled dot-product attention scores ($S = Q K^T \ggg 2$), LUT-based [`softmax.sv`](rtl/softmax.sv), and value projection ($O = A V$), followed by output projection $W_O$.
* **Residual Connection 1 & LayerNorm 1 ([`layernorm.sv`](rtl/layernorm.sv)):** Element-wise addition $X + \text{Attn}(X)$ saturated to INT8 and normalized.
* **Feed-Forward Network ([`ffn_core.sv`](rtl/ffn_core.sv)):** Two-stage MLP with intermediate dimension $d_{ff} = 256$, utilizing [`packedRelu.sv`](rtl/packedRelu.sv).
* **Residual Connection 2 & LayerNorm 2 ([`layernorm.sv`](rtl/layernorm.sv)):** Final addition $X_{\text{mid}} + \text{FFN}(X_{\text{mid}})$ and normalization.

### 4.3 Classification Head ([`classifier_head.sv`](rtl/classifier_head.sv))
* **Input:** Final $1 \times 64$ INT8 vector for `[CLS]` token (Row 0 of Layer 1).
* **Weights:** $W_{\text{cls}}$ ($64 \times 2$, INT8) and $B_{\text{cls}}$ ($1 \times 2$, INT32).
* **Computation:**
  $$\text{logit\_neg} = \sum_{j=0}^{63} \left(X_{\text{CLS}}[j] \times W_{\text{cls}}[j, 0]\right) + B_{\text{cls}}[0]$$
  $$\text{logit\_pos} = \sum_{j=0}^{63} \left(X_{\text{CLS}}[j] \times W_{\text{cls}}[j, 1]\right) + B_{\text{cls}}[1]$$
* **Decision:** Single-cycle comparator:
  ```systemverilog
  assign prediction = (logit_pos > logit_neg) ? 1'b1 : 1'b0;
  ```

---

## 5. `[CLS]` Last-Layer Optimization & Performance Benchmark

Because sentiment classification only depends on the final representation of the `[CLS]` token (Row 0), computing Rows 1..31 in the final encoder layer is redundant.

* **During Layer 0 (`is_last_layer = 0`):** Full $32 \times 32$ attention, Softmax, FFN, and LayerNorms are evaluated for all 32 tokens.
* **During Layer 1 (`is_last_layer = 1`):** Keys ($K$) and Values ($V$) are evaluated for all 32 tokens (allowing `[CLS]` to attend across the entire sequence), but Query projection ($Q$), Attention scores ($1 \times 32$), Softmax ($1 \times 32$), Value multiplication ($1 \times 64$), FFN ($1 \times 64 \to 256 \to 64$), and LayerNorms are **only calculated for Row 0**. Rows 1..31 are skipped.

### Measured Simulation Latency:
```text
================================================================================
   SST-2 INFERENCE SUMMARY & BENCHMARK REPORT
================================================================================
Phase 1: Embedding Layer Execution:            867 cycles
Phase 2: Layer 0 Input Buffer Load:           2048 cycles
Phase 3: Layer 0 Encoder Block (Full 32):    84956 cycles
Phase 4: Layer 1 Input Buffer Load:           2048 cycles
Phase 5: Layer 1 Encoder Block ([CLS] Opt):   7301 cycles
Phase 6: Classifier Head Execution:              5 cycles
--------------------------------------------------------------------------------
TOTAL INFERENCE LATENCY:                     97232 cycles
================================================================================
>>> [CLS] OPTIMIZATION BENCHMARK VERIFICATION <<<
  Layer 0 Compute (32 tokens): 84956 cycles
  Layer 1 Compute ([CLS] only): 7301 cycles
  Cycles Saved on Layer 1:      77655 cycles (91.4% reduction!)
  [VERIFIED] Layer 1 executed significantly faster than Layer 0 due to [CLS] skip!
--------------------------------------------------------------------------------
FINAL SENTIMENT PREDICTION:
  Logit Neg (Class 0): -6
  Logit Pos (Class 1): 152
  Predicted Class:     1 -> POSITIVE SENTIMENT (1)
================================================================================
```
The `[CLS]` optimization achieves a **91.4% cycle reduction** on Layer 1, cutting total inference time by nearly half.

---

## 7. PyTorch Model Training & Hardware-Aligned Weight Export

The repository contains an in-tree PyTorch training pipeline directly aligned with our synthesizable hardware RTL:
* **Script:** [`python/weight_gen/train_bert.py`](python/weight_gen/train_bert.py)
* **Launcher:** [`train_sst2.sh`](train_sst2.sh)

### 7.1 Running Model Training
To train the model on the official GLUE SST-2 dataset (downloads automatically to `data/SST-2`):
```bash
cd system_verilog
./train_sst2.sh --epochs 2 --outdir /tmp/sst2_top
```
Optional flags:
* `--epochs N`: Number of training epochs (default: 3).
* `--batch-size B`: Batch size (default: 64 or 128).
* `--max-train-samples K`: Limit training samples for rapid testing (e.g., `--max-train-samples 10000`).
* `--export-only`: Skip retraining and re-export weights from an existing checkpoint (`best_sst2_model.pt`).

### 7.2 Hardware Weight Quantization & Packaging
Upon training completion, `train_sst2.py` automatically:
1. Quantizes all float weights to signed INT8 $[-127, 127]$ and biases to INT32.
2. Packages weights into row-packed format (`token_embed.mem`, `pos_embed.mem`) and group-major format (`top_wq.mem`, `top_wk.mem`, `top_wv.mem`, `top_wo.mem`, `top_w1.mem`, `top_w2.mem`).
3. Computes bit-exact integer golden reference outputs (`expected_cls_vec.mem`, `expected_logits.mem`) for the active test sentence.

### 7.3 Simulating Trained Weights in RTL
To simulate the trained weights in SystemVerilog:
```bash
./run_sst2_top.sh --trained
```
Example simulation output using trained weights on `"a great movie for the whole family ."`:
```text
FINAL SENTIMENT PREDICTION:
  Logit Neg (Class 0): -2330
  Logit Pos (Class 1): 1056
  Predicted Class:     1 -> POSITIVE SENTIMENT (1)
--------------------------------------------------------------------------------
  [VERIFIED] All 64 [CLS] features and both final logits bit-exact with Python golden model!
================================================================================
>>> PASS: FULL SST-2 TRANSFORMER TOP SIMULATION SUCCESSFUL! <<<
```

