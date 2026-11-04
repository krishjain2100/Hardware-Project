# Transformer demo: what to show and say

Open the waveforms from `demo_transformer/` (commands in `open_waveforms.txt`).
1 cycle = 10 ns. Inputs: BERT "a great movie for the whole family .", GPT "once upon a time there was".

---

## The hardware in one minute

- BERT and GPT share **one `transformer_block`**: d_model 64, 4 heads (d_k 16), FFN 256, 32 tokens, INT8.
- The block is **folded**: 2 layers run one after the other on the same hardware. `layer_id` selects which half of the weight ROMs is read.
- Each matmul is **P = 16 lanes** (16 MACs per cycle).
- GPT = the same block with a **causal mask**, an **LM head** instead of a classifier, and an autoregressive loop.

**How to read any waveform:** go top-down. The top FSM tells you which lower FSM is active; everything else is IDLE at that moment.

```
TOP            which pass / which token
 └ BLOCK         EMBED | MHSA → LN1 → FFN → LN2 → FINISH
    ├ MHSA         ATTN_HEADS → PROJ_WO
    │  └ HEAD        PROJ_Q → PROJ_K → PROJ_V → SCORES → ATTN_V
    └ FFN          FC1 → FC2
 └ CLASSIFIER (BERT) / LM HEAD (GPT: COMPUTE)
```

---

## 2a. BERT complete flow

**Show, zoomed out:** `fsm_state`, `enc_layer_id`, `num_rows`, `ap_done`, logits.

> "The whole BERT inference: embedding, encoder layer 0, encoder layer 1, classifier. One physical block is used three times: once for the embedding LayerNorm, then once for each layer. `enc_layer_id` picks the weights. Layer 1 is about 9× shorter because only the [CLS] row is computed: `num_rows` drops from 32 to 1. `ap_done` rises at 58,147 cycles and the logits appear."

| Top state | Cycles | What happens |
|---|---|---|
| EMBED | 899 | token + position embedding → embedding LayerNorm → X RAM |
| ENC_L0 | 51,499 | layer 0, all 32 rows |
| ENC_L1 | 5,743 | layer 1, [CLS] row only (K, V still 32 rows) |
| CLASSIFY | 6 | 64 → 2 linear layer on the [CLS] vector |

**Zoom into ENC_L0:** block, MHSA and head states.

> "Inside a layer: attention, LayerNorm, FFN, LayerNorm. The 4 heads run in parallel: Q, K, V projections, scores streamed into softmax, then A·V. Then W_O, the output projection. Then the FFN: FC1 64→256, FC2 256→64."

Head 0 in ENC_L0: PROJ_Q, PROJ_K, PROJ_V 2,090 cycles each, SCORES 1,268, ATTN_V 1,066.

**End:** `logit_neg` −27,989, `logit_pos` 17,260 → positive. "Python integer model prints the same numbers: bit-exact."

### Points to have ready
- **Why `enc_done` pulses after EMBED:** `enc_done` is the block's single done output. It pulses after every pass (embed, L0, L1). The block has two start inputs (`embed_start`, `enc_start`) but one done; the top FSM knows which one it started.
- **The 4 heads run in parallel:** 4 copies of `attention_core`, started together, in lockstep. Attention runs at 64 MACs/cycle (4 × 16). Not "P = 64": W_O, FFN and LM head are 16 wide (FFN gets 32 with K_PAR = 2).
- **Multi-head splits the weights, not the input:** every head reads the full 64-value X row and multiplies by its own 64×16 slice of Wq/Wk/Wv. The 64 output features are split into four 16-dim subspaces; scores are computed inside each subspace (inner dimension 16). W_O mixes them back.
- **Shared LayerNorm (T15):** one LN unit for the embedding, LN1 and LN2 (`sel_embed`, `sel_ln2`). The three copies were ~47% of the LUTs and idle 97% of the time, never overlapping. −28% LUT, zero cycles. Ours, from our synthesis reports; general idea = resource sharing / shared special-function units.
- **LayerNorm is per row:** mean and variance over that token's 64 values only, so in the [CLS] layer only one row is normalised, exactly.
- **Residuals have no state:** residual 1 (x + attention) is added as W_O streams out; residual 2 (x_mid + FFN) as FC2 streams out. Fused, so no extra cycles.
- **Stages are sequential, not pipelined:** LN1 waits for all of MHSA. Inside stages everything streams (matmul → requant, scores → softmax, K → Kᵀ, residuals). Attention needs all of K and V before any output, and LN is shared.
- **Why the heads are IDLE inside MHSA for ~8k cycles:** that's PROJ_WO, a 64×64 matmul on one 16-lane unit (32×64×64 / 16 = 8,192 cycles). Next bottleneck; reusing the 4 idle head matmuls would cut it ~4×.
- **`mm_c_row` = X at the start:** matmul output index, not reset; only valid with `c_valid`.
- **Classifier:** one linear layer (64 → 2) on the [CLS] vector, not an MLP. No hidden layer, no activation.
- **No [PAD] masking in BERT:** the mask is only `i < SEQ_LEN`. Training did the same, so it's consistent.

---

## 2b. [CLS]-only last layer: off vs on

**Show:** both windows, same time scale. `fsm_state`, `enc_is_last_layer`, `num_rows`, head `state`, `mm_c_row`.

> "BERT puts a special [CLS] token at position 0. Through attention it gathers the whole sentence, and the classifier reads only that row. So in the last layer we compute just row 0. But [CLS] attends to every token, so K and V are still computed for all 32 rows."

| | Off | On |
|---|---|---|
| ENC_L1 | 51,499 | 5,743 |
| `num_rows` in L1 | 32 | 1 |
| Total | 103,903 | 58,147 (1.79×) |
| Logits | −27,989 / 17,260 | identical |

In ENC_L1 (on): PROJ_Q 75 cycles (1 row), PROJ_K and PROJ_V 2,090 each (32 rows), SCORES 59, ATTN_V 43. **K and V are most of the remaining 5,743.**

### Points to have ready
- **"Off" still classifies from [CLS]:** off computes all 32 rows of the last layer and throws 31 away. Same logits prove they were never needed.
- **Why only the last layer:** layer 0's 32 outputs feed layer 1's K and V.
- **Without [CLS] (mean pooling):** every row would matter, no skip. It works because the model was trained to summarise in [CLS].
- **Same idea as the KV cache:** both reduce to one query row (`single_row = is_last_layer || kv_cache_en` in the RTL). [CLS] skips work that would be thrown away; the KV cache skips work that would be repeated.

---

## 2c. One shared activation RAM (T17): before vs after

**Before window:**

> "After the embedding, the old design spends 2,176 cycles in L0_LOAD. The embedding went into ping-pong buffer A (`buf_a_we`). LOAD copies 2,048 bytes one per cycle (`ld_cnt` 0→2047, `enc_x_we`). Each head had its own private copy of X, so the four `x_we` pulse together: each byte read once and written into all four copies in parallel. The same happens again before layer 1 (L1_LOAD, from buffer B)."

**After window:**

> "EMBED goes straight to ENC_L0. LayerNorm writes its output directly into one shared X RAM, 16 bytes per write (`ln_writes_x`, `ln_wr_addr`). That is already layer 0's input. During ATTN_HEADS, all four heads' `x_raddr` are identical every cycle: they run in lockstep, so one read port feeds all four."

**Result:** −4,352 cycles (2 × 2,176), −6 BRAM.

> "Keeping activations where the next step reads them and fusing the transfer is FlightLLM's idea; the single shared RAM is ours."

### Points to have ready
- **Why there was a ping-pong buffer:** the old heads had private byte-wide X RAMs (an easy standalone interface), so each layer's input had to be staged outside and loaded in. Double buffering was the safe default.
- **Why one RAM is enough:** X is last read at residual 1 (during PROJ_WO); the new X is written only by LN2, two stages later. Reads finish before writes, so X is updated in place.
- **X RAM size:** 32 × 64 bytes = 2 KB, packed 16 bytes per word → 128 words (row r = words 4r…4r+3). Before, the same 2 KB existed six times (A, B, 4 head copies).
- **"Heads in lockstep":** same start, same shapes, so every cycle they're in the same state and want the same X row. A simulation-only `$error` check enforces it (no hardware cost).
- **`x_raddr` stuck at 124 after ATTN_HEADS:** combinational address = row × 4 + group. After the last read (row 31), the column counter resets but the row stays 31 → 124. Nobody reads it. The MHSA row shows 127 because in PROJ_WO it follows the output address.
- **ENC_L1 writes no buffer:** it's the last layer; its [CLS] row goes straight into a 64-byte register for the classifier.
- **Don't compare total cycles (97,846 vs 58,147):** the old RTL also lacks K_PAR = 2, the direct Kᵀ write and streaming softmax. Only the LOAD bands belong to this change.
- **FlightLLM / HBM:** FlightLLM runs 7B LLMs on a U280 FPGA with HBM (High Bandwidth Memory, stacked DRAM next to the FPGA). It keeps decode activations on-chip ("always-on-chip decode") and fuses operations to avoid HBM round trips. Our model is entirely on-chip; we applied the same principle to on-chip copies.
- **TRANSP_K in the old head (T16):** the score matmul needs Kᵀ, but PROJ_K produces K row by row. Old: store K, then a separate transpose pass. Now each K value is written straight into its transposed slot as it comes out, using byte-write-enable BRAM, overlapped with the next computation. BERT −1,088, GPT −5,440 cycles, −8 BRAM.

---

## 3a. GPT complete flow

**Show:** `fsm_state`, `cur_pos_out`, `lm_done`, `last_gen_token`.

> "Text generation one token at a time. The prompt is 'once upon a time there was', 6 tokens. Positions 0 to 4 are prefill: EMBED → layer 0 → layer 1 → ADVANCE, no LM head. They only fill the KV cache. From position 5 every pass ends in LM_HEAD, which scores all 512 words and picks the best. That word is fed back in as the next input. That's autoregression."

| Phase | Positions | Per position |
|---|---|---|
| Prefill | 0–4 | 3,458 (31 + 1,713 + 1,713 + 1) |
| Generate | 5–9 | 5,519 (same + LM head 2,060 + 1) |

`last_gen_token`: 9 → 40 → 53 → 66 → 26 = **"a little girl named lily"**, at cycles 22,808, 28,327, 33,846, 39,365, 44,884. Total 44,885.

**Top FSM states:**

| State | Meaning |
|---|---|
| IDLE | wait for start, load prompt, `cur_pos` = 0 |
| INIT | 1 cycle: let `cur_pos` settle, start the first embedding |
| EMBED | the word at `cur_pos` → 64-value vector |
| DEC_L0 / DEC_L1 | layer 0 / layer 1 on that one token |
| LM_HEAD | score 512 words, argmax |
| STEP | 1 cycle: store the word, decide continue or stop |
| ADVANCE | 1 cycle: `cur_pos` + 1, start the next embedding |
| DONE | `ap_done` |

After DEC_L1: still in the prompt → ADVANCE; else → LM_HEAD → STEP → ADVANCE (or DONE).

### Points to have ready
- **`cur_pos`:** the position being processed (0…9 here). It selects the position embedding, the KV-cache row to write, the mask limit (attend to 0…`cur_pos`) and where the prediction is stored. 16 bits is our standard index width; it only needs 6. Synthesis trims most of it.
- **INIT (and why BERT has none):** GPT embeds one token chosen by `cur_pos`, which is being set in IDLE; INIT/ADVANCE give it a cycle to update. They're the same code. BERT embeds all 32 rows once, from IDLE.
- **`dec_done` after EMBED:** same as BERT. One done output for both the embedding pass and the layer passes.
- **LM_HEAD vs COMPUTE:** LM_HEAD is the top FSM waiting; COMPUTE is the LM head module's own state while it works. Each module has its own controller with a start/done handshake.
- **Why no LM head in prefill:** the next word is already known (it's in the prompt).
- **Why prefill is one token at a time:** with the cache each pass is one row. A 6-row prefill block would be faster but needs a different schedule (FlightLLM separates prefill and decode). Future work.
- **LM head cost:** 64 × 512 MACs on 16 lanes = 2,060 cycles, 37% of each generated token.
- **Masking:** done in the softmax. `sm_in_mask[i] = i ≤ row` (or `≤ cur_pos` with the cache). Masked lanes are excluded from the max, zeroed after exp and get weight 0. BERT: `CAUSAL = 0`, all ones.
- **32-token limit, no eviction:** generation stops at 32 positions, `max_gen_len` (11 here) or `<eos>`. The cache holds all 32 rows. The model has learned position embeddings for only 32 positions, so it can't go further anyway. A sliding window would need relative/rotary positions (RoPE, ALiBi): future work.

---

## 3b. KV cache on vs off

**Show:** both windows, same time scale. `kv_cache_en`, `cur_pos_out`, `num_rows`, head `state`, `mm_c_row`, `kt_busy`, `kt_row`.

> "The causal mask means earlier tokens never change, so their keys and values never change. With the cache we compute them once and keep them. Each new token computes only its own Q, K, V, writes its K and V at row `cur_pos` (`kt_row`), and attends over the stored ones. Without the cache every step recomputes the whole sequence."

| | On | Off |
|---|---|---|
| `num_rows` | 1 | 32 |
| DEC_L0 | 1,713 | 51,499 |
| Per token | 5,519 | 105,959 (19.2×) |
| Total | 44,885 | 529,795 (11.8×) |
| Text | a little girl named lily | identical |

`kv_cache_en` is a runtime input: same RTL both runs.

### Points to have ready
- **Be precise:** off recomputes all 32 positions including padding, so 19× is against our own no-cache mode, not an ideal no-cache design.
- **Off has no prefill:** `cur_pos` starts at 5; each step recomputes everything.

---

## Signal reference: every signal in the waveforms

Signals are listed top to bottom as they appear in each layout. `dut` = the accelerator top;
`u_encoder` / `u_decoder` = the one `transformer_block`; head 0 stands for all four heads (lockstep).

### 2a BERT flow (`t1_bert_flow`)

| Signal | What it is | Why it matters |
|---|---|---|
| `fsm_state` | Top FSM: IDLE → EMBED → ENC_L0 → ENC_L1 → CLASSIFY → DONE | The whole inference at a glance; ENC_L1 is ~9× shorter than ENC_L0 |
| `embed_start` | 1-cycle pulse starting the embedding pass | Start of the block's first pass |
| `enc_start` | 1-cycle pulse starting a layer pass | One per layer: the same block reused |
| `enc_done` | Block finished a pass (embed, L0 or L1) | Pulses 3×: one block, three passes; it means "block done", not "encoder done" |
| `enc_layer_id` | 0 = layer 0, 1 = layer 1 | Selects the weight slice and KV region: this is the folding |
| `enc_is_last_layer` | 1 during ENC_L1 | Turns on [CLS]-only mode |
| `cls_start` / `cls_done` | Classifier start/finish | The 6-cycle 64→2 linear layer at the end |
| `u_encoder.state` | Block FSM: EMBED / MHSA → LN1 → FFN → LN2 → FINISH | The order of work inside one layer |
| `u_encoder.num_rows` | Rows the block computes | 32 in ENC_L0, 1 in ENC_L1: the clearest single signal for [CLS]-only |
| `u_ln.en` | Shared LayerNorm active | One LN unit serves three jobs (T15) |
| `u_ln.sel_embed` | LN doing the embedding LayerNorm | High only in EMBED |
| `u_ln.sel_ln2` | LN doing LN2 | High in LN2; both selects low = LN1 |
| `u_mhsa.state` | ATTN_HEADS → PROJ_WO → FINISH | Heads in parallel, then the output projection (~8k cycles, heads idle) |
| head 0 `state` | PROJ_Q → PROJ_K → PROJ_V → SCORES → ATTN_V → FINISH | Steps inside a head; all 4 heads identical |
| head 0 `mm_c_row` | Row the head's matmul is outputting | Sweeps 0→31 for 32 rows; X before the first output (not reset) |
| `u_ffn.state` | FC1 → FC2 → FINISH | The feed-forward network: 64→256→64 |
| `ap_done` | Inference finished | Result valid from here |
| `logit_neg` / `logit_pos` | The two classifier outputs | Compared with the Python reference: bit-exact |
| `prediction` | 1 = positive, 0 = negative | Larger logit wins |
| `total_cycles` | Cycle counter, stops at `ap_done` | 58,147 for BERT |

### 2b [CLS]-only, on vs off (`t3_bert_cls_on`, `t3_bert_cls_off`)

Same signals in both windows; compare them during ENC_L1.

| Signal | On | Off | Why it matters |
|---|---|---|---|
| `fsm_state` | ENC_L1 5,743 cycles | ENC_L1 51,499 | The saving, visible as width |
| `enc_layer_id` | 0 then 1 | 0 then 1 | Same layers, same weights |
| `enc_is_last_layer` | 1 in ENC_L1 | 0 | The one control bit that differs |
| `u_encoder.num_rows` | 1 in ENC_L1 | 32 | Rows computed in the last layer |
| `u_encoder.state` | MHSA/LN1/FFN/LN2 much shorter | Full length | Every stage after the K/V projections shrinks |
| head 0 `state` | PROJ_Q 75, PROJ_K/V 2,090, SCORES 59, ATTN_V 43 | All ~2,090 / 1,268 / 1,066 | Q shrinks, K and V don't: [CLS] attends to every token |
| head 0 `mm_c_row` | Stays 0, except 0→31 in PROJ_K/V | 0→31 everywhere | Shows exactly which steps are 1 row vs 32 |
| `u_ffn.state` | FC1/FC2 short | Full | FFN runs on 1 row |
| `ap_done`, `total_cycles` | 58,147 | 103,903 | 1.79× overall |
| `logit_neg`, `logit_pos`, `prediction` | −27,989 / 17,260 / 1 | identical | Proves the skipped rows were never needed |

### 2c Shared activation RAM, before (`t4_bert_before`)

| Signal | What it is | Why it matters |
|---|---|---|
| `fsm_state` | Old top FSM with **L0_LOAD** and **L1_LOAD** | The 2,176-cycle copy phases this optimisation removes |
| `u_encoder.state` | Block FSM | IDLE during LOAD: the compute sits waiting |
| `buf_a_we` | Write into ping-pong buffer A | The embedding went into a staging buffer, not into the layer's input |
| `buf_b_we` | Write into ping-pong buffer B | Layer 0's output staged for layer 1 |
| `ld_cnt` | LOAD byte counter, 0 → 2,047 | Copying 2,048 bytes one per cycle |
| `enc_x_we` | Write strobe during LOAD | High every cycle of the copy |
| head 0–3 `x_we` | Write into each head's private X copy | All four pulse together: 4 copies of the same data |
| head 0 `x_waddr` | Byte address in the head's X copy | Steps by 1: one byte per cycle |
| head 0 `state` | Old head FSM (includes TRANSP_K, SOFTMAX) | Extra states later removed by T16 and T19 |
| `total_cycles` | Cycle counter | Don't compare totals: the old RTL lacks other optimisations |

### 2c Shared activation RAM, after (`t4_bert_after`)

| Signal | What it is | Why it matters |
|---|---|---|
| `fsm_state` | EMBED → ENC_L0 directly | No LOAD state |
| `u_encoder.state` | Block FSM | Goes straight from EMBED to MHSA |
| `ln_writes_x` | LayerNorm writing into the X RAM | The LN output *is* the next layer's input: no copy |
| `ln_wr_addr` | X RAM word being written | One 16-byte word per write (packed), not one byte |
| `u_ln.sel_embed` / `sel_ln2` | Which LN job is writing X | Embedding LN and LN2 are the only writers of X |
| `u_mhsa.state` | ATTN_HEADS → PROJ_WO | When the heads read X |
| `u_mhsa.x_raddr` | Address actually sent to the X RAM | Follows head 0 in ATTN_HEADS, the output address in PROJ_WO (residual 1) |
| head 0–3 `x_raddr` | Each head's requested X address | Identical every cycle: lockstep, so one read port serves all four. Stays at 124 after the last read (idle value) |
| head 0 `state` | Current head FSM | No TRANSP_K / SOFTMAX states |
| `total_cycles` | Cycle counter | 58,147 |

### 3a GPT flow (`t1_gpt_flow`)

| Signal | What it is | Why it matters |
|---|---|---|
| `fsm_state` | IDLE → INIT → EMBED → DEC_L0 → DEC_L1 → (ADVANCE / LM_HEAD → STEP) → DONE | Prefill (no LM_HEAD) for positions 0–4, generation after |
| `cur_pos_out` | Position being processed, 0 → 9 | Selects the position embedding, KV row, mask limit |
| `kv_cache_en` | 1 = cache on | Runtime input; same RTL for 3b |
| `embed_start` | Starts the embedding for this position | Once per position |
| `dec_start` / `dec_done` | Start / finish of a block pass | 3 passes per position (embed, L0, L1); `dec_done` = "block done" |
| `dec_layer_id` | 0 / 1 | Weight slice and KV-cache region |
| `lm_start` / `lm_done` | LM head start / finish | Only in generate steps; each `lm_done` = one new token |
| `u_decoder.state` | Block FSM | Same block as BERT, causal mask on |
| `u_decoder.num_rows` | 1 | One token per pass (cache on) |
| `u_ln.en`, `sel_embed`, `sel_ln2` | Shared LayerNorm and its job | Same T15 sharing as BERT |
| `u_mhsa.state` | ATTN_HEADS → PROJ_WO | Short: one query row |
| head 0 `state` | PROJ_Q/K/V 75 each, SCORES 59, ATTN_V 43 | One row each; K/V for the new token only |
| `u_ffn.state` | FC1 → FC2 (525 each) | FFN on one row |
| `u_lm_head.state` | IDLE → COMPUTE → DONE | Scores 512 words + argmax (2,060 cycles); the module's own FSM |
| `gen_tokens_count` | 0 → 5 | Tokens generated so far |
| `last_gen_token` | 9 → 40 → 53 → 66 → 26 | "a little girl named lily", fed back as the next input |
| `ap_done` | Generation finished | After 5 tokens (`max_gen_len` = 11) |
| `total_cycles` | Cycle counter | 44,885 |

### 3b KV cache on vs off (`t2_gpt_kv_on`, `t2_gpt_kv_off`)

| Signal | On | Off | Why it matters |
|---|---|---|---|
| `kv_cache_en` | 1 | 0 | The only difference: a runtime input |
| `fsm_state` | DEC_L0 1,713 cycles | DEC_L0 51,499 | 30× per layer pass |
| `cur_pos_out` | 0 → 9 (prefill one by one) | Starts at 5, no prefill | Without a cache there's nothing to prefill |
| `u_decoder.num_rows` | 1 | 32 | Rows recomputed per step |
| `u_decoder.state` | Short stages | Full-length stages | Every stage scales with rows |
| head 0 `state` | PROJ_Q/K/V 75 each | 2,090 each | Same |
| head 0 `mm_c_row` | Stays 0 | Counts 0 → 31 | One row vs the whole sequence |
| head 0 `kt_busy` | Short burst per token | Long, every token | Kᵀ being written (T16: K written straight into Kᵀ) |
| head 0 `kt_row` | = `cur_pos` | 0 → 31 every token | With the cache only the new token's K is written, at row `cur_pos`; earlier rows stay |
| `u_ffn.state` | 525 per FC | 16,428 per FC | FFN on 1 vs 32 rows |
| `lm_done` | Every 5,519 cycles | Every 105,959 | Per-token cost: 19.2× |
| `gen_tokens_count`, `last_gen_token` | 9 40 53 66 26 | identical | Same text: the cache is exact |
| `ap_done`, `total_cycles` | 44,885 | 529,795 | 11.8× overall |

---

## Python comparison

From `demo_transformer/`, the reference reads `input.txt`:
```
python3 transformer_reference.py bert
python3 transformer_reference.py gpt
```
Or from `submission/`: `python3 04_BERT_SST2/Python/inference.py --case 1` (prints `image=0`: just the input index, left over from the CNN code).
