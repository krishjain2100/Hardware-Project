# BERT/GPT waveform demo

Four things, shown as waveforms:

1. The complete flow of BERT and of GPT: FSM states, active modules and layers.
2. GPT with the KV cache on vs off.
3. BERT with the `[CLS]`-only last layer on vs off.
4. One packed X RAM (FlightLLM-inspired), before vs after.

Three demo testbenches run the scenarios: `demo/tb/tb_demo_bert.sv` and
`demo/tb/tb_demo_gpt.sv` against the current `rtl/`, and
`demo/tb/tb_demo_bert_before.sv` against `demo/rtl_before/`, the 25 BERT RTL files
and `bert_params.svh` from commit `d1d1bbe`, before the packed X RAM. Each dumps only
signals that exist in its design, so there is no build macro. They only simulate: they dump the waveform and print the hardware
outputs as `RESULT` lines (BERT: input tokens, all 64 `[CLS]` features, both logits,
prediction, cycles; GPT: prompt, generated tokens, cycles). They hold no expected
values. `demo/transformer_reference.py` computes the outputs for the same input from
the same `.mem` tables with its own plain-Python integer model of the datapath (no
`torch`, no training code), and prints them in the same `RESULT` format, so the two
can be read against each other in the terminal. The GPT reference recomputes the
whole sequence for every token, with no cache, so it also stands in for the
KV-cache run. These are
RTL cycle comparisons. BRAM, LUT and clock figures come from the
Vivado tables in [`Transformer_Optimizations.md`](../../Transformer_Optimizations.md);
say so when you quote them.

## Generate the traces

You need `iverilog` 12 or later (an older build fails on `unsigned'(sq)` in
`rtl/layernorm.sv`), `gtkwave` and Python 3. Run everything from `system_verilog/`.

`mem/bert` and `mem/gpt` are gitignored. If they are missing, train first:

```bash
./train_tinystories.sh       # GPT on TinyStories, writes mem/gpt
./train_bert.sh              # BERT on SST-2, writes mem/bert
```

Your weights, logits and possibly tokens will differ from the values below. That is
fine: the Python reference reads the same tables the RTL loads. Cycle counts do not
depend on the weights, unless GPT generates `<eos>` early: `mem/gpt/expected_tokens.mem`
must have no `0003` in positions 6 to 10.

```bash
COMPILE_ONLY=1 bash demo/run_transformer_opt_sweep.sh   # quick build check
bash demo/run_transformer_opt_sweep.sh                  # about 12 minutes; gpt_nokv is most of it
```

Each run writes `out/transformer_opt/<run>/simulation.log` (the testbench's
`RESULT` lines) and `trace.fst`. The sweep ends by printing every run's `RESULT`
lines, then the Python outputs for each model (also saved as
`out/transformer_opt/reference_<model>.log`). To show it live, from `system_verilog/`:

```bash
grep RESULT out/transformer_opt/bert_current/simulation.log
python3 demo/transformer_reference.py bert --mem-dir out/transformer_opt/tables/bert
grep RESULT out/transformer_opt/gpt_current/simulation.log
python3 demo/transformer_reference.py gpt --mem-dir out/transformer_opt/tables/gpt
```

The Python run takes under a second. `[CLS]`
off is a one-line patch applied to a throwaway copy of the RTL. The old design is the
copy in `demo/rtl_before/`. The tracked `rtl/` is never edited.

| Run | Used by | Cycles | Notes |
|---|---|---:|---|
| `bert_current` | 1, 3, 4 | 58,147 | Logits −41,670 / 31,127, positive |
| `gpt_current` | 1, 2 | 44,885 | Tokens 9 40 53 66 26 |
| `gpt_nokv` | 2 | 529,795 | Same tokens |
| `bert_nocls` | 3 | 103,903 | Same logits |
| `bert_before` | 4 | 97,846 | `d1d1bbe`, same logits |

Measured 2026-11-02; every run's outputs equal the Python reference's. Cycles
are the testbench's `RESULT cycles`: BERT counts from `ap_start`, GPT is the top's
`total_cycles`. The per-state counts below are band lengths read from the traces.

## Open the views

```bash
gtkwave out/transformer_opt/<run>/trace.fst demo/gtkw/<view>.gtkw
```

The first line of each view names its run. Pairs open at the **same time scale**,
so you can compare band lengths directly. Clock: 10 ns per cycle.

| Point | View | Run |
|---|---|---|
| 1 | `t1_bert_flow` | `bert_current` |
| 1 | `t1_gpt_flow` | `gpt_current` |
| 2 | `t2_gpt_kv_on` / `t2_gpt_kv_off` | `gpt_current` / `gpt_nokv` |
| 3 | `t3_bert_cls_on` / `t3_bert_cls_off` | `bert_current` / `bert_nocls` |
| 4 | `t4_bert_before` / `t4_bert_after` | `bert_before` / `bert_current` |

---

## 1a. BERT flow (`t1_bert_flow`)

| Level | Signals | Measured |
|---|---|---|
| Top FSM | `fsm_state`, `embed_start`, `enc_start`, `enc_done`, `enc_layer_id`, `enc_is_last_layer`, `cls_start`, `cls_done` | EMBED 899 → ENC_L0 51,499 → ENC_L1 5,743 → CLASSIFY 6 → DONE |
| Block | `u_encoder.state`, `num_rows` | EMBED_STAGE 896. L0: MHSA 16,845 → LN1 896 → FFN 32,859 → LN2 896. L1: MHSA 4,631 → LN1 28 → FFN 1,053 → LN2 28 |
| LayerNorm | `u_ln.en`, `sel_embed`, `sel_ln2` | One instance, five runs: embed, then LN1 and LN2 of each layer |
| Attention | `u_mhsa.state`, head 0 `state`, `mm_c_row` | ATTN_HEADS (PROJ_Q 2,090 → PROJ_K 2,090 → PROJ_V 2,090 → SCORES 1,268 → ATTN_V 1,066), then PROJ_WO |
| FFN | `u_ffn.state` | FC1 16,428 → FC2 16,428 |
| Result | `ap_done`, `logit_neg`, `logit_pos`, `prediction`, `total_cycles` | Logits are signed; the terminal shows the Python match |

> "There is one physical encoder block. The top FSM runs it three times: as the
> embedding pass, through the block's LayerNorm, then as layer 0, then as layer 1.
> `enc_layer_id` selects the weights. Each level starts the one below it and waits for
> its `done`. Inside a layer: attention, residual add + LN1, FFN, residual add + LN2.
> The four heads run in parallel; head 0 is shown. Attention projects Q, K and V, then
> computes the scores, softmax and A·V, and finishes with the W_O projection. FFN is
> the biggest band, about 64% of layer 0. Layer 1 is nine times shorter: that is point 3."

## 1b. GPT flow (`t1_gpt_flow`, marker at the first generated token)

| Level | Signals | Measured |
|---|---|---|
| Top FSM | `fsm_state`, `cur_pos_out`, `kv_cache_en`, `embed_start`, `dec_start`, `dec_done`, `dec_layer_id`, `lm_start`, `lm_done` | **Prefill**, pos 0–4: EMBED 31 → DEC_L0 1,713 → DEC_L1 1,713 → ADVANCE = 3,458 per position, no LM head. **Generate**, pos 5–9: the same, plus LM_HEAD 2,060 → STEP = 5,519 per token |
| Block | `u_decoder.state`, `num_rows` | EMBED_STAGE 28 → MHSA 601 → LN1 28 → FFN 1,053 → LN2 28, one row each |
| LayerNorm | `u_ln.en`, `sel_embed`, `sel_ln2` | The same shared instance |
| Attention | `u_mhsa.state`, head 0 `state` | PROJ_Q 75 → PROJ_K 75 → PROJ_V 75 → SCORES 59 → ATTN_V 43 |
| FFN, LM head | `u_ffn.state`, `u_lm_head.state` | FC1 525, FC2 525. LM head COMPUTE 2,060: logit groups, bias, argmax tree |
| Tokens | `gen_tokens_count`, `last_gen_token`, `ap_done`, `total_cycles` | 9, 40, 53, 66, 26, matched by Python in the terminal |

> "GPT uses the same block, with a causal mask. The prompt is 6 tokens. Positions 0
> to 4 are prefill: they only fill the KV cache, so the FSM skips LM_HEAD and goes
> straight to ADVANCE. From position 5 on, every pass ends in LM_HEAD.
> `last_gen_token` changes at each `lm_done`, and that token is embedded on the next
> pass. That is autoregression. Prefill costs 3,458 cycles per position, and each
> generated token 5,519: the same pass plus 2,060 for the LM head."

## 2. KV cache on vs off (`t2_gpt_kv_on`, `t2_gpt_kv_off`)

`kv_cache_en` is a top-level input. Both runs use the same RTL; `tb_demo_gpt` drives
it from `+kv=0` for the off run. Both views open at the same time scale, so the cached run
finishes its whole generation before the uncached run finishes layer 0 of its first
token. Use **Zoom Full** on the off view to see all 530k cycles.

| Signal | On | Off |
|---|---|---|
| `kv_cache_en` | 1 | 0 |
| `cur_pos_out` | 0 → 9: prefill one position at a time | Starts at 5, with no prefill |
| `num_rows` | 1 | 32 |
| `fsm_state` EMBED | 31 | 899 |
| `fsm_state` DEC_L0 / DEC_L1 | 1,713 each | 51,499 each, 30× longer |
| Head 0 `state` | PROJ_Q/K/V 75 each | 2,090 each |
| `mm_c_row` | Stays 0 | Counts 0 → 31 |
| `kt_busy`, `kt_row` | `kt_row` = `cur_pos`: only the new token's K is written | All 32 rows rewritten every token |
| `u_ffn.state` FC1/FC2 | 525 | 16,428 |
| Gap between `lm_done` pulses | 5,519 | 105,959, 19.2× |
| `total_cycles` | 44,885 | 529,795, 11.8× |
| `last_gen_token` | 9 40 53 66 26 | Identical |

> "Without a cache, every new token re-embeds and recomputes the whole sequence
> through both layers. With the cache, PROJ_K and PROJ_V compute only the new
> token's K and V and write them at row `cur_pos` of that layer's K-transpose and V
> memories (`kt_row` here). The earlier rows stay put. Q, K and V become 1 row instead
> of 32, the scores become 1×32 instead of 32×32, and the FFN does 1 row. `mm_c_row`
> never leaves 0. Same tokens, 105,959 down to 5,519 cycles per token."

Be precise if asked: with the cache off, this hardware recomputes all 32 positions,
padding included, rather than only `cur_pos + 1`. So 19× is against this design's
no-cache mode, not against an ideal no-cache design.

## 3. `[CLS]`-only last layer on vs off (`t3_bert_cls_on`, `t3_bert_cls_off`)

This is a build-time choice, not a runtime input: `bert_encoder_top.sv` sets
`enc_is_last_layer <= 1'b1` for layer 1, and the off run is built from a copy with
that line set to 0. Call it "built with and without", not a mode switch.

| Signal | Off | On |
|---|---|---|
| `enc_is_last_layer` | Stays 0 | Rises for layer 1 |
| `num_rows` in layer 1 | 32 | 1 |
| `fsm_state` ENC_L1 | 51,499, the same as L0 | 5,743 |
| `u_encoder.state` in L1 | MHSA 16,845, FFN 32,859, LN 896 | MHSA 4,631, FFN 1,053, LN 28 |
| Head 0 `state` in L1 | Q 2,090, K 2,090, V 2,090, SCORES 1,268, AV 1,066 | **Q 75**, K 2,090, V 2,090, **SCORES 59, AV 43** |
| `mm_c_row` in L1 | 0 → 31 in every state | 0 in PROJ_Q, SCORES and ATTN_V; still 0 → 31 in PROJ_K and PROJ_V |
| `total_cycles`, logits | 103,903 | 58,147 (1.79×), identical logits |

> "The classifier reads only the `[CLS]` row of the last layer, so that layer computes
> only row 0 for Q, the scores, A·V, W_O, the FFN and both LayerNorms. But PROJ_K and
> PROJ_V stay full length: `[CLS]` attends to all 32 tokens, so it still needs every K
> and V row. PROJ_Q collapses from 2,090 to 75 while PROJ_K and PROJ_V stay at 2,090.
> That is why the saving is 1.79×, not more."

## 4. One packed X RAM, FlightLLM-inspired (`t4_bert_before`, `t4_bert_after`)

Paper-inspired: keeping activations on-chip and fusing the transfers is from FlightLLM; the single-RAM form is ours.

Before, each layer boundary copied activations: the output went to ping-pong buffer
A or B, then was serialised **one byte per cycle** into a byte-wide X copy inside each
of the four heads. Now the embedding pass and LN2 write
one packed X RAM directly, 16 bytes at a time, and all four heads read it through one
port.

Shown on BERT (window: the first 4,000 cycles; marker at the end of EMBED)

| Before (`bert_before`) | After (`bert_current`) |
|---|---|
| `fsm_state`: EMBED → **L0_LOAD, 2,176 cycles** → ENC_L0 | EMBED → ENC_L0 immediately |
| `buf_a_we` during EMBED: the embedding goes to buffer A | `ln_writes_x` with `sel_embed`: LayerNorm writes X directly; `ln_wr_addr` steps one 16-byte group per write |
| `ld_cnt` 0 → 2,047, `enc_x_we` every cycle | No counter: nothing to copy |
| Head 0–3 `x_we` all pulse together and `x_waddr` steps one byte at a time: four copies of the same data | `u_mhsa.x_raddr` and head 0–3 `x_raddr` are **identical every cycle** during ATTN_HEADS |

2,176 = 32 rows × 64 bytes + one read cycle per 16-byte group. BERT does two of these
loads, so the saving is **4,352 cycles**.

> "Before, every layer boundary copied activations byte by byte into four separate
> head copies. Those are the LOAD bands. Now there is one packed X
> RAM. The embedding pass and LN2 write it directly, and that is already the next
> layer's input. All four heads share one read port. That only works because they run
> in lockstep, and here are their four read addresses, identical every cycle. In
> simulation, `mhsa_core.sv` checks this every cycle and raises `$error` if a head
> ever drifts. The check is excluded from synthesis, so it costs no hardware.
> BERT −4,352 cycles and −6 BRAM from Vivado. Keeping activations
> on-chip and fusing the transfers is from FlightLLM; the single-RAM form is ours."

Only the LOAD bands are attributable to the packed X RAM in this pair. The old traces
also predate the FFN `K_PAR = 2`, direct K-transpose write and streaming-softmax
changes, so compare the LOAD states and reload signals, not total cycles.

## State filters

The views load these `tx_*.flt` files from `demo/gtkw/`. They are gitignored; the sweep
writes them, so run it once before opening a view. The old commit numbers its states
differently.

| Signal | Current (`*_current.flt`) | `d1d1bbe` (`*_old.flt`) |
|---|---|---|
| BERT `fsm_state` | 0 IDLE, 1 EMBED, 2 ENC_L0, 3 ENC_L1, 4 CLASSIFY, 5 DONE | 0 IDLE, 1 EMBED, 2 L0_LOAD, 3 ENC_L0, 4 L1_LOAD, 5 ENC_L1, 6 CLASSIFY, 7 DONE |
| GPT `fsm_state` | 0 IDLE, 1 INIT, 2 EMBED, 3 DEC_L0, 4 DEC_L1, 5 LM_HEAD, 6 STEP, 7 ADVANCE, 8 DONE | not shown |
| Block `state` | 0 IDLE, 1 MHSA, 2 LN1, 3 FFN, 4 LN2, 5 FINISH, 6 EMBED | 0 IDLE, 1 MHSA, 2 LN1, 3 FFN, 4 LN2, 5 FINISH |
| `u_mhsa.state` (`tx_mhsa.flt`) | 0 IDLE, 1 ATTN_HEADS, 2 PROJ_WO, 3 FINISH | not shown |
| Head `state` | 0 IDLE, 1 PROJ_Q, 2 PROJ_K, 3 PROJ_V, 4 SCORES, 5 ATTN_V, 6 FINISH | 0 IDLE, 1 PROJ_Q, 2 PROJ_K, 3 PROJ_V, 4 TRANSP_K, 5 SCORES, 6 SOFTMAX, 7 ATTN_V, 8 FINISH |
| `u_ffn.state` (`tx_ffn.flt`) | 0 IDLE, 1 FC1, 2 FC2, 3 FINISH | same |
| `u_lm_head.state` (`tx_lm_head.flt`) | 0 IDLE, 1 COMPUTE, 2 DONE | not shown |

## Order for the demo (about 4 minutes)

Same order as scenarios 4a–5b in [DEMO_SCENARIOS_SHEET.md](DEMO_SCENARIOS_SHEET.md):

1. 4a BERT flow, 45 s
2. 4b `[CLS]` off vs on, 45 s; say why K and V stay full length
3. 4c BERT packed X RAM before vs after, 30 s, ending on the lockstep addresses
4. 5a GPT flow, 45 s
5. 5b KV cache on vs off, 75 s
