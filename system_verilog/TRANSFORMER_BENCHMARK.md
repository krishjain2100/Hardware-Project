# Transformer (BERT / GPT) Quick-Win Benchmark

This records the measured effect of the first quick wins from
`Transformer_Optimizations.md` (T1, T2, T3, T8) on the complete BERT and GPT tops.
Every row is a direct synthesis of the full `bert_encoder_top` or `gpt_decoder_top`.
No module-level extrapolation is used. Rows are cumulative: each step contains all
earlier steps.

## Configuration

- Source revision: `54a578a` (`File structure and local bit match`) plus the listed working-tree changes
- FPGA: `xcu250-figd2104-2L-e`
- Tool: Vivado 2022.1, build 3526262, on `vivado.cse.iitd.ac.in`
- Clock constraint: 10.000 ns (100 MHz)
- Synthesis tops: `bert_encoder_top`, `gpt_decoder_top`, both at canonical `P=16`
- Model shape: `SEQ_LEN=32`, `D_MODEL=64`, 4 heads, `D_K=D_V=16`, `D_FF=256`, 2 logical layers folded onto one physical block
- Weights: the trained/quantized tables currently in `system_verilog/mem/bert/` and `system_verilog/mem/gpt/`
- Flow: `system_verilog/vivado/benchmark_module_synth.tcl`. Its new BERT/GPT branch passes all 18 ROM files explicitly. Without that, the standalone tops synthesize empty ROMs, and Vivado optimizes the datapath away.
- Remote result directories: `~/Hardware-Project-tx-<step>/benchmark_results/tx_<step>_*_xcu250_2L_100mhz/{bert_encoder_top,gpt_decoder_top}/`

| Step | Change | Files |
|---|---|---|
| T0 | Baseline | — |
| T1 | Softmax divider narrowed from 48÷32 to 22÷12 bits (exact value ranges) | `softmax.sv` |
| T2 | `post_proc` skips its multiplier when every selectable `mult` is 1 (`MULT_IS_ONE`) | `post_proc.sv` and all callers |
| T3 | LayerNorm arithmetic narrowed: 9-bit `x-mean`, 18-bit squares, 19-bit `norm`, 32-bit wrap-around for scale + bias | `layernorm.sv` |
| T8 | LM-head bias read as `b_mem[group*P + lane]` plus a registered, tie-preserving argmax tree; also the `post_proc` product-register trim | `lm_head.sv`, `post_proc.sv` |

## Functional verification

Every step was simulated with Icarus before synthesis. Every result is bit-exact
with the integer Python goldens. "—" means the test was not rerun at that step. The
final T8 tree ran the complete set.

| Test | T0 | T1 | T2 | T3 | T8 |
|---|---|---|---|---|---|
| `tb_layernorm`, `tb_softmax` (80 checks each) | — | PASS | PASS | PASS | PASS |
| `tb_attention` (512 elements) | — | PASS | PASS | — | PASS |
| `tb_mhsa` (256 elements) | — | — | PASS | — | PASS |
| `tb_encoder_block` (256 elements) | — | — | PASS | PASS | PASS |
| `tb_embedding` (256 elements) | — | — | — | PASS | PASS |
| BERT top: 64 `[CLS]` features + logits `[-41670, 31127]` | PASS | PASS | PASS | PASS | PASS |
| GPT top: 11 tokens `[45, 50, 9, 39, 37, 10, 9, 40, 53, 66, 26]` | PASS | PASS | PASS | PASS | PASS |
| LeNet `tb_lenet` (`P=8`) and AudioCNN (they share `post_proc`) | — | — | PASS | — | PASS |

The current BERT tables give logits `[-41670, 31127]` (class 1). The
`[-3124, 4795]` in `BENCHMARKS.md` comes from an earlier export.

The first T2 version failed most transformer tests: an element of a `signed`
packed array is unsigned in SystemVerilog, so `48'(s1_data[lane])` zero-extended
negative values. The measured version uses `48'($signed(s1_data[lane]))`.

### Cycles

| Step | BERT cycles | GPT total cycles | GPT cycles per generated token |
|---|---:|---:|---:|
| T0–T3 | 97,622 | 72,390 | 8,303 |
| T8 | 97,622 | 72,395 | 8,304 |

T1–T3 change no schedule. T8 adds one pipeline cycle to each LM-head call. GPT
makes five of them, so the total is +5 cycles.

**BERT stage breakdown** (from the `tb_bert_encoder_top` trace, identical for every step):

| Embedding | Layer 0 load | Layer 0 encoder (32 tokens) | Layer 1 load | Layer 1 encoder (`[CLS]` only) | Classifier + control | Total |
|---:|---:|---:|---:|---:|---:|---:|
| 867 | 2,176 | 85,085 | 2,176 | 7,306 | 12 | 97,622 |

**GPT steady-state token breakdown** (`cur_pos=6`, from the `tb_gpt_decoder_top` FSM trace):

| Step | Embed | L0 load | Decoder L0 | L1 load | Decoder L1 | LM-head load | LM head + argmax | Step/advance | Token spacing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 | 30 | 68 | 3,004 | 68 | 3,004 | 68 | 2,059 | 2 | 8,303 |
| T8 | 30 | 68 | 3,004 | 68 | 3,004 | 68 | 2,060 | 2 | 8,304 |

Each of the six prompt tokens costs 6,175 cycles (no LM head). The five generated
tokens complete at cycles 39,177 / 47,481 / 55,785 / 64,089 / 72,393 in T8, against
39,176 / 47,479 / 55,782 / 64,085 / 72,388 in T0.

## Direct post-synthesis results

### BERT (`bert_encoder_top`): direct post-synthesis results

| Step | LUT | FF | BRAM tiles | DSP | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Cycles | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| T0 baseline | 187,618 | 52,395 | 178 | 2,176 | -24.640 | 34.640 | 28.87 | Missed | 6.929 | 97,622 | 3.38163 |
| T1 softmax divider | 130,484 | 51,607 | 178 | 2,176 | -25.124 | 35.124 | 28.47 | Missed | 6.054 | 97,622 | 3.42888 |
| T2 post_proc MULT=1 | 129,533 | 60,581 | 178 | 1,792 | -24.906 | 34.906 | 28.65 | Missed | 6.112 | 97,622 | 3.40759 |
| T3 LayerNorm widths | 136,527 | 55,397 | 178 | 707 | -24.683 | 34.683 | 28.83 | Missed | 5.613 | 97,622 | 3.38582 |
| T8 LM head + pp FF | 136,590 | 55,383 | 178 | 705 | -24.657 | 34.657 | 28.85 | Missed | 5.593 | 97,622 | 3.38329 |

### BERT (`bert_encoder_top`): change against the previous step

| Step | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 softmax divider vs T0 baseline | -57,134 (-30.45%) | -788 (-1.50%) | +0 | +0 (+0.00%) | -0.484 | -1.38% | +0 (+0.00%) | **+1.40%** | -0.875 |
| T2 post_proc MULT=1 vs T1 softmax divider | -951 (-0.73%) | +8,974 (+17.39%) | +0 | -384 (-17.65%) | +0.218 | +0.62% | +0 (+0.00%) | **-0.62%** | +0.058 |
| T3 LayerNorm widths vs T2 post_proc MULT=1 | +6,994 (+5.40%) | -5,184 (-8.56%) | +0 | -1,085 (-60.55%) | +0.223 | +0.64% | +0 (+0.00%) | **-0.64%** | -0.499 |
| T8 LM head + pp FF vs T3 LayerNorm widths | +63 (+0.05%) | -14 (-0.03%) | +0 | -2 (-0.28%) | +0.026 | +0.08% | +0 (+0.00%) | **-0.07%** | -0.020 |
| **T8 LM head + pp FF vs T0 baseline (cumulative)** | -51,028 (-27.20%) | +2,988 (+5.70%) | +0 | -1,471 (-67.60%) | -0.017 | -0.05% | +0 (+0.00%) | **+0.05%** | -1.336 |

### BERT (`bert_encoder_top`): timing bottleneck

| Step | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share |
|---|---|---:|---:|---:|
| T0 baseline | `head0 softmax mask_reg → exp_rom_addr_reg (max search)` | 130 | 34.485 | 74.0% |
| T1 softmax divider | `head0 softmax mask_reg → exp_rom_addr_reg (max search)` | 133 | 34.969 | 73.5% |
| T2 post_proc MULT=1 | `head0 softmax s_reg → exp_rom_addr_reg (max search)` | 144 | 34.751 | 71.3% |
| T3 LayerNorm widths | `head0 softmax → exp_rom_addr_reg (max search)` | 130 | 34.528 | 73.9% |
| T8 LM head + pp FF | `head0 softmax → exp_rom_addr_reg (max search)` | 130 | 34.502 | 73.9% |

### BERT (`bert_encoder_top`): capacity for parallel copies

| Step | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies | Limiting resource | Per-copy inferences/s | Max inferences/s at estimated Fmax |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| T0 baseline | 9 | 65 | 15 | 5 | **5** | DSP | 296 | **1,479** |
| T1 softmax divider | 13 | 66 | 15 | 5 | **5** | DSP | 292 | **1,458** |
| T2 post_proc MULT=1 | 13 | 57 | 15 | 6 | **6** | DSP | 293 | **1,761** |
| T3 LayerNorm widths | 12 | 62 | 15 | 17 | **12** | LUT | 295 | **3,544** |
| T8 LM head + pp FF | 12 | 62 | 15 | 17 | **12** | LUT | 296 | **3,547** |

### GPT (`gpt_decoder_top`): direct post-synthesis results

| Step | LUT | FF | BRAM tiles | DSP | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Cycles | Estimated latency at Fmax (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| T0 baseline | 284,092 | 51,828 | 164.5 | 2,176 | -24.148 | 34.148 | 29.28 | Missed | 7.206 | 72,390 | 2.47197 |
| T1 softmax divider | 225,221 | 51,096 | 164.5 | 2,176 | -24.258 | 34.258 | 29.19 | Missed | 6.193 | 72,390 | 2.47994 |
| T2 post_proc MULT=1 | 224,105 | 65,554 | 164.5 | 1,600 | -24.262 | 34.262 | 29.19 | Missed | 6.105 | 72,390 | 2.48023 |
| T3 LayerNorm widths | 227,109 | 59,950 | 164.5 | 565 | -24.769 | 34.769 | 28.76 | Missed | 5.651 | 72,390 | 2.51693 |
| T8 LM head + pp FF | 128,129 | 60,398 | 164.5 | 572 | -24.852 | 34.852 | 28.69 | Missed | 5.660 | 72,395 | 2.52311 |

### GPT (`gpt_decoder_top`): change against the previous step

| Step | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change | Power change (W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 softmax divider vs T0 baseline | -58,871 (-20.72%) | -732 (-1.41%) | +0 | +0 (+0.00%) | -0.110 | -0.32% | +0 (+0.00%) | **+0.32%** | -1.013 |
| T2 post_proc MULT=1 vs T1 softmax divider | -1,116 (-0.50%) | +14,458 (+28.30%) | +0 | -576 (-26.47%) | -0.004 | -0.01% | +0 (+0.00%) | **+0.01%** | -0.088 |
| T3 LayerNorm widths vs T2 post_proc MULT=1 | +3,004 (+1.34%) | -5,604 (-8.55%) | +0 | -1,035 (-64.69%) | -0.507 | -1.46% | +0 (+0.00%) | **+1.48%** | -0.454 |
| T8 LM head + pp FF vs T3 LayerNorm widths | -98,980 (-43.58%) | +448 (+0.75%) | +0 | +7 (+1.24%) | -0.083 | -0.24% | +5 (+0.01%) | **+0.25%** | +0.009 |
| **T8 LM head + pp FF vs T0 baseline (cumulative)** | -155,963 (-54.90%) | +8,570 (+16.54%) | +0 | -1,604 (-73.71%) | -0.704 | -2.02% | +5 (+0.01%) | **+2.07%** | -1.546 |

### GPT (`gpt_decoder_top`): timing bottleneck

| Step | Worst path | Logic levels | Data-path delay (ns) | Estimated routing share |
|---|---|---:|---:|---:|
| T0 baseline | `head0 softmax mask_reg → exp_rom_addr_reg (max search)` | 157 | 33.993 | 69.7% |
| T1 softmax divider | `head0 softmax → exp_rom_addr_reg (max search)` | 157 | 34.103 | 69.6% |
| T2 post_proc MULT=1 | `head0 softmax → exp_rom_addr_reg (max search)` | 157 | 34.107 | 69.6% |
| T3 LayerNorm widths | `head0 softmax → exp_rom_addr_reg (max search)` | 156 | 34.614 | 69.4% |
| T8 LM head + pp FF | `head0 softmax mask_reg → exp_rom_addr_reg (max search)` | 156 | 34.697 | 69.3% |

### GPT (`gpt_decoder_top`): capacity for parallel copies

| Step | LUT-limited | FF-limited | BRAM-limited | DSP-limited | Max copies | Limiting resource | Per-copy generated tokens/s | Max generated tokens/s at estimated Fmax |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| T0 baseline | 6 | 66 | 16 | 5 | **5** | DSP | 3,527 | **17,635** |
| T1 softmax divider | 7 | 67 | 16 | 5 | **5** | DSP | 3,516 | **17,578** |
| T2 post_proc MULT=1 | 7 | 52 | 16 | 7 | **7** | LUT/DSP | 3,515 | **24,607** |
| T3 LayerNorm widths | 7 | 57 | 16 | 21 | **7** | LUT | 3,464 | **24,248** |
| T8 LM head + pp FF | 13 | 57 | 16 | 21 | **13** | LUT | 3,455 | **44,919** |

`Critical path = 10.000 - WNS`. `Estimated Fmax = 1000 / critical path`. Latency
combines that post-synthesis estimate with the measured cycles. These are
pre-place-and-route figures: not routed timing, and not board-measured power.
Vectorless power is a low-confidence Vivado estimate. Every run finished with 0
errors and 0 critical warnings.

## Where the changes come from

From the hierarchical utilization reports (`utilization_hierarchical.rpt`). LUT / DSP
values are per instance. There are 4 attention heads and 3 LayerNorms
(embedding, LN1, LN2) per model.

| Instance | Metric | T0 | T1 | T2 | T3 | T8 |
|---|---|---:|---:|---:|---:|---:|
| BERT `gen_heads[h].u_head/u_softmax` (each of 4) | LUT | 29,211 | **14,018** | 14,018 | — | — |
| GPT `gen_heads[0].u_head` (whole head) | LUT | 33,168 | **18,548** | 18,671 | 18,488 | 18,487 |
| LayerNorm `u_post_proc` (each of 3, BERT and GPT) | DSP | 128 | 128 | **0** | 0 | 0 |
| LayerNorm `u_post_proc` (each of 3) | FF | 1,603 | 1,603 | **4,611** | 4,611 | 4,611 |
| LayerNorm own logic (each of 3) | DSP | 448 | 448 | 448 | **64–127** | 64–69 (BERT) |
| GPT attention-head DSP (`post_proc` with `MULT=1`) | DSP | 96 | 96 | **64** | 64 | 64 |
| GPT `u_lm_head` (excluding its matmul) | LUT | 82,591 | 82,591 | 82,591 | 82,591 | **1,751** |
| GPT `u_lm_head/u_matmul_lm` | LUT | 19,647 | 19,647 | 19,647 | 19,647 | **1,432** |
| BRAM tiles (both models) | BRAM | 178 / 164.5 | same | same | same | same |

"—" means the instance was not broken out in that run's extract.

- **T1, softmax divider.** Each BERT softmax roughly halves, 29,211 → 14,018 LUTs.
  Four heads account for −52,772 of BERT's −57,134 LUTs (92%). GPT sees the same
  per-head effect, −58,871 LUTs in total. Power falls by about 0.9–1.0 W.
- **T2, `MULT_IS_ONE`.** This removes every DSP that multiplied by 1. In BERT that
  is the 3 LayerNorm `post_proc`s (3 × 128 = −384). GPT has `MULT=1` everywhere, so
  the attention, W_O and FFN `post_proc`s also lose theirs (−576 in total).
  **The DSP's internal pipeline registers move into the fabric:** each LayerNorm
  `post_proc` rises from 1,603 to 4,611 FFs. Those are the `s1_data`/`s2_data`
  stages, 64 lanes × (32 + 32 + 8) bits. So FFs rise by about 9k (BERT) and
  14.5k (GPT).
- **T3, LayerNorm widths.** The LayerNorm's own DSPs fall from 448 to 64–127 per
  instance, because 32×32 squares become 9×9, etc. Some of the narrow multipliers
  map to LUTs, so LUTs rise by about +3k to +7k. Overall this is the biggest DSP
  step: BERT −1,085 DSPs, GPT −1,035 DSPs. FFs fall by about 5k, because the
  wide `diff_reg` shrinks from 32 to 9 bits.
- **T8, `post_proc` FF trim: no effect.** It stopped registering the 48-bit
  product when `MULT_IS_ONE`, but the extra FFs are the `s1`/`s2` stage
  registers, not the product (still 4,611 FFs per LayerNorm `post_proc`). Removing
  them means dropping a pipeline stage, which changes latency; that is deferred.
- **T8, LM head (GPT only):** `u_lm_head` falls from 102,686 to **3,613 LUTs** (−96.5%), and GPT overall falls −98,980 LUTs (−43.6%) against T3. The old `b_mem[mm_c_base + l]` read was a general 512-way mux for each of 16 lanes, followed by a 16-step serial compare chain, all in the same cycle. The new index makes each lane a 32-entry function of the group number. The registered tree also lets Vivado stop duplicating the matmul output logic that fed that cone: `u_matmul_lm` drops from 19,647 to 1,432 LUTs. DSP +7 and FF +448 come from the registered tree. BERT is unaffected (±63 LUTs).
- **BRAM is unchanged in every step.** None of T1–T8 touches memories. T4 (LUTRAM
  for shallow, wide memories) is the BRAM item.
- **Hierarchy caveat.** From T3 on, Vivado assigns several thousand LUTs to the
  top-level `(bert_encoder_top)` / `(gpt_decoder_top)` row instead of child
  instances (BERT 7.8k → 14.1k). Compare the totals, not that row.

## Observations

- **Area improved a lot, timing did not move.** BERT: −27% LUT and −68% DSP. GPT:
  −54.9% LUT and −73.7% DSP. Estimated Fmax stays at about 28.5–29.3 MHz throughout, and
  every step misses 100 MHz by about 24.5 ns.
- **Every worst path is the same softmax path:** the `STEP1_MAX_SUB` 32-lane serial
  max search over 32-bit scores, then the subtract/clamp into `exp_rom_addr`.
  It has 130–157 logic levels, about 34.5 ns, and ~70–74% estimated routing. The divider (T1)
  was never on this path. T5 (13-bit scores) and T10 (a registered max tree)
  target it directly.
- **DSP no longer limits replication.** With T3, the limit moves from DSP to LUT for
  both models (see the capacity tables). More copies fit even though each copy runs
  at the same Fmax. BERT goes from 5 to 12 copies (1,479 → 3,547 inferences/s,
  **2.40×**). GPT goes from 5 to 13 copies (17,635 → 44,919 generated tokens/s,
  **2.55×**), because T8 halves its LUTs. The ceiling is a resource-arithmetic
  upper bound: it ignores routing, I/O, memory bandwidth and power.
- **Cycle cost is negligible:** 0 cycles for T1–T3, +1 per LM-head call for T8.

## Next steps (not done yet)

1. **T5 + T10:** narrow the score path and register the softmax max/sum trees.
   This is the first change expected to move WNS.
2. **T4:** LUTRAM for shallow, wide memories (score RAM, Q/K/V/A RAMs, FFN biases,
   7.5 BRAM each).
3. **`post_proc` stage trim for `MULT_IS_ONE`:** recover the ~3k FFs per LayerNorm.
   It adds latency-dependent control changes, so it needs the full regression.

## Reproduction

```bash
# local: bit-exact checks
./system_verilog/run_transformer_blocks.sh
./system_verilog/run_attention.sh
./system_verilog/run_bert_top.sh
./system_verilog/run_gpt_top.sh

# Vivado host, inside an isolated copy of the working tree
source /tools/Xilinx/Vivado/2022.1/settings64.sh
for top in bert_encoder_top gpt_decoder_top; do
  out=benchmark_results/tx_<step>_xcu250_2L_100mhz/$top; mkdir -p $out
  vivado -mode batch -log $out/vivado.log -journal $out/vivado.jou \
    -source system_verilog/vivado/benchmark_module_synth.tcl \
    -tclargs xcu250-figd2104-2L-e $top 16 10.0 $out
done
```

Each output directory keeps the checkpoint, flat and hierarchical utilization,
timing summary, high-fanout, clock-utilization and vectorless-power reports, plus
`summary.csv`, the log and the journal. Steps T0–T8 were run as separate
snapshots (`~/Hardware-Project-tx-T0` … `-T8`), some of them concurrently. Resource
and timing results do not depend on server load.
