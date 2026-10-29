# Transformer (BERT / GPT) RTL Optimization Plan: Quick Wins

## Scope

This plan covers the two transformer tops and everything below them:

```text
bert_encoder_top / gpt_decoder_top
  -> embedding_layer (token + position ROM -> layernorm)
  -> encoder_block / decoder_block      (one physical block, 2 logical layers)
       -> mhsa_core -> 4 x attention_core (Q/K/V proj, QK^T, softmax, AV) -> W_O
       -> residual + layernorm (LN1)
       -> ffn_core (W1 + b1 -> ReLU -> W2 + b2)
       -> residual + layernorm (LN2)
  -> classifier_head (BERT) / lm_head + argmax (GPT)
```

Both models use `SEQ_LEN=32`, `D_MODEL=64`, `NUM_HEADS=4`, `D_K=D_V=16`,
`D_FF=256`, `P=16` ([bert_params.svh](system_verilog/include/bert_params.svh),
[gpt_params.svh](system_verilog/include/gpt_params.svh)).

This document is limited to **obvious, low-risk changes**. Each one is bit-exact
or adds only a few cycles, and each can be tested on its own. Architectural work
(merging heads, `K_PAR` for matmuls, streaming) is listed at the end and is out
of scope for now.

## What the baseline says

| Metric | BERT | GPT | Source |
|---|---:|---:|---|
| Cycles (Icarus, `P=16`) | 97,622 | 72,390 (8,303 per generated token) | `BENCHMARKS.md` |
| Bit-exact golden | logits `[-3124, 4795]` | tokens `[9, 40, 53, 66, 26]` | `BENCHMARKS.md` |
| Standalone Vivado synthesis | **none yet** | **none yet** | see T0 |

The only synthesis number that includes the transformers is the full unified top
at `P=16`: **423,405 LUT, 124,161 FF, 525.5 BRAM, 4,630 DSP, WNS -24.699 ns
(28.8 MHz estimated)**. LeNet + AudioCNN account for only about 45k LUT, 127.5 BRAM
and 210 DSP of that, so the **two transformers use roughly 90% of the LUTs and
95% of the DSPs**. The items below explain where most of that comes from.

## Quick-win summary

> [!IMPORTANT]
> These are the trivial optimizations. Do them in this order, one per commit.
> After each one, run the simulation regression and one Vivado synthesis.

| ID | Change | Files | Bit-exact? | Cycle cost | Expected effect (estimate, to be measured) | Status |
|---|---|---|---|---|---|---|
| **T0** | Standalone BERT/GPT synthesis with real weights | `benchmark_module_synth.tcl` | n/a | 0 | Makes every later comparison possible | ☑ done |
| **T1** | Narrow softmax divider from 48÷32 bits to 22÷12 bits | `softmax.sv` | Yes | 0 | Largest LUT cut and critical-path cut (256 dividers in total) | ☑ measured |
| **T2** | Bypass the multiplier in `post_proc` when `MULT==1` | `post_proc.sv` + instances | Yes | 0 | DSPs: LeNet shows about 32 DSPs per instance wasted on `x*1` | ☑ measured |
| **T3** | Narrow LayerNorm arithmetic (32×32 → 9×9 squares, etc.) | `layernorm.sv` | Yes | 0 | Large DSP cut: 6 LN instances × 64 lanes | ☑ measured |
| **T4** | Put small memories in LUTRAM instead of forcing BRAM | `bram.sv`, `packed_row_*.sv` | Yes | 0 | Possibly about 100 BRAM36 per model. Shallow, wide RAMs waste whole tiles | ↩ measured, then reverted: −73 BRAM/model, but both models are LUT-limited, and it cost GPT one copy |
| **T5** | Narrow the attention score path from 32 to 20/13 bits | `attention_core.sv`, `softmax.sv` | Yes | 0 | Score RAM 512 → 320 bits per row; smaller softmax max tree | ☑ measured |
| **T6** | Share one pipelined divider per softmax instead of 32 lane dividers | `softmax.sv` | Yes | about +31 per softmax row (on top of T12) | Estimate after T12: about −6.8k LUT per model (~6%), one more copy on the device | ☐ |
| **T7** | Each head stores only its own W_Q/W_K/W_V slices | `attention_core.sv` | Yes | 0 | W_Q/K/V ROM storage drops 4× | ✗ skip: width-bound, 0 BRAM saved |
| **T8** | LM-head bias in a packed ROM and a pipelined argmax | `lm_head.sv` | Yes | about +2–4 per token | Removes 16 random-read ports on a 512×32 array, plus a long compare chain | ☑ measured |
| **T9** | Serialize the classifier dot product | `classifier_head.sv` | Yes | about +8, once | Removes up to 128 multipliers used once per inference | ☑ measured (BERT) |
| **T10** | Register the LayerNorm / softmax reductions (adder trees) | `layernorm.sv`, `softmax.sv` | Yes | +1–2 per call | Fmax: removes 64-input and 32-input single-cycle reductions | ☑ measured |
| **T11** | Share one X input RAM across the 4 heads | `mhsa_core.sv`, `attention_core.sv` | Yes | 0 | −1.5 BRAM per model (<1%); BRAM is not the limit, so no throughput change | ☐ |
| **T12** | Multi-cycle softmax divider (3 cycles, 8 quotient bits per cycle) | `softmax.sv` | Yes | +2 per softmax call | Measured: both models meet 100 MHz post-synthesis (102.3 MHz), LUT −12% | ☑ measured |
| **T12b** | `DIV_CYCLES = 4`: 6 quotient bits per cycle instead of 8 | `softmax.sv` | Yes | +1 per softmax call | Measured: post-synthesis WNS +2.46 ns, LUT −4.4%; **routed: BERT 110.9 MHz, GPT 120.9 MHz** | ☑ measured (current default) |

"Bit-exact" means the RTL must still produce the same BERT logits and GPT tokens
as the integer golden, and the LayerNorm/Softmax unit tests must still pass 80/80.

## Measurement workflow

### Per change (local)

```bash
./system_verilog/run_transformer_blocks.sh   # LayerNorm + Softmax, 80/80 each
./system_verilog/run_attention.sh            # touches attention_core / softmax
./system_verilog/run_bert_top.sh             # logits [-3124, 4795], 97,622 cycles
./system_verilog/run_gpt_top.sh              # tokens [9,40,53,66,26], 72,390 cycles
```

Reject a change that alters a logit or a token. Record any change in cycle count.

### Per change (Vivado over SSH)

Use the host in `ssh.txt` (`vivado.cse.iitd.ac.in`, Vivado 2022.1). Never copy
credentials into scripts, reports, or commits. Sync an isolated copy of the working
tree for each experiment (respects `.rsyncignore`):

```bash
rsync -az --exclude-from=.rsyncignore ./ <user>@vivado.cse.iitd.ac.in:~/Hardware-Project-tx-<ID>/
ssh <user>@vivado.cse.iitd.ac.in
cd ~/Hardware-Project-tx-<ID>
for top in bert_encoder_top gpt_decoder_top; do
  out=benchmark_results/tx_<ID>_$(git rev-parse --short HEAD 2>/dev/null || echo wt)_xcu250_2L_100mhz/$top
  mkdir -p $out
  vivado -mode batch -log $out/vivado.log -journal $out/vivado.jou \
    -source system_verilog/vivado/benchmark_module_synth.tcl \
    -tclargs xcu250-figd2104-2L-e $top 16 10.0 $out
done
```

Copy `summary.csv`, `utilization*.rpt` and `timing_summary.rpt` back. Use the same
part (`xcu250-figd2104-2L-e`), 10 ns clock, `P=16` and weight files for every row.

### Results table (fill one row per model per change)

| Step | Model | LUT | FF | BRAM | DSP | WNS (ns) | Crit. path (ns) | Est. Fmax (MHz) | Cycles | Est. latency (ms) | Δ LUT | Δ BRAM | Δ DSP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 baseline | BERT | 187,618 | 52,395 | 178 | 2,176 | −24.640 | 34.640 | 28.87 | 97,622 | 3.382 | — | — | — |
| T1 softmax div | BERT | 130,484 | 51,607 | 178 | 2,176 | −25.124 | 35.124 | 28.47 | 97,622 | 3.429 | **−30.5%** | 0 | 0 |
| T1+T2 mult=1 | BERT | 129,533 | 60,581 | 178 | 1,792 | −24.906 | 34.906 | 28.65 | 97,622 | 3.408 | −31.0% | 0 | **−17.6%** |
| T1+T2+T3 LN width | BERT | 136,527 | 55,397 | 178 | 707 | −24.683 | 34.683 | 28.83 | 97,622 | 3.386 | −27.2% | 0 | **−67.5%** |
| T1–T3+T8 LM head | BERT | 136,590 | 55,383 | 178 | 705 | −24.657 | 34.657 | 28.85 | 97,622 | 3.383 | −27.2% | 0 | −67.6% |
| T1–T3+T8+T5+T10 scores/trees | BERT | 134,112 | 52,222 | 166 | 640 | −12.906 | 22.906 | 43.66 | 97,753 | 2.239 | −28.5% | −12 | −70.6% |
| +T2ff q pipeline | BERT | 134,072 | 43,021 | 166 | 640 | −12.906 | 22.906 | 43.66 | 97,753 | 2.239 | −28.5% | −12 | −70.6% |
| +T9 classifier tree | BERT | 132,595 | 43,338 | 166 | 640 | −6.047 | 16.047 | 62.32 | 97,754 | 1.569 | −29.3% | −12 | −70.6% |
| +Refactor (no functional change) | BERT | 132,591 | 43,468 | 166 | 640 | −6.074 | 16.074 | 62.21 | 97,754 | 1.571 | −29.3% | −12 | −70.6% |
| +T12 divider | BERT | 116,619 | 46,231 | 166 | 640 | +0.227 | 9.773 | 102.32 | 97,820 | 0.956 | −37.8% | −12 | −70.6% |
| **+T12b DIV_CYCLES=4 (final)** | BERT | 111,495 | 46,354 | 166 | 640 | +2.463 | 7.537 | 132.68 | 97,853 | 0.738 | **−40.6%** | −12 | **−70.6%** |
| T4 LUTRAM (reverted; on T2ff) | BERT | 138,370 | 47,040 | 93 | 640 | −12.906 | 22.906 | 43.66 | 97,753 | 2.239 | −26.2% | −85 | −70.6% |
| T0 baseline | GPT | 284,092 | 51,828 | 164.5 | 2,176 | −24.148 | 34.148 | 29.28 | 72,390 | 2.472 | — | — | — |
| T1 softmax div | GPT | 225,221 | 51,096 | 164.5 | 2,176 | −24.258 | 34.258 | 29.19 | 72,390 | 2.480 | −20.7% | 0 | 0 |
| T1+T2 mult=1 | GPT | 224,105 | 65,554 | 164.5 | 1,600 | −24.262 | 34.262 | 29.19 | 72,390 | 2.480 | −21.1% | 0 | −26.5% |
| T1+T2+T3 LN width | GPT | 227,109 | 59,950 | 164.5 | 565 | −24.769 | 34.769 | 28.76 | 72,390 | 2.517 | −20.1% | 0 | −74.0% |
| T1–T3+T8 LM head | GPT | **128,129** | 60,398 | 164.5 | 572 | −24.852 | 34.852 | 28.69 | 72,395 | 2.523 | **−54.9%** | 0 | **−73.7%** |
| T1–T3+T8+T5+T10 scores/trees | GPT | 129,314 | 58,492 | 152.5 | 448 | −6.097 | 16.097 | 62.12 | 72,465 | 1.166 | −54.5% | −12 | −79.4% |
| +T2ff q pipeline | GPT | 129,405 | 44,477 | 152.5 | 448 | −6.046 | 16.046 | 62.32 | 72,465 | 1.163 | −54.4% | −12 | −79.4% |
| +Refactor (no functional change) | GPT | 130,271 | 44,610 | 152.5 | 448 | −6.074 | 16.074 | 62.21 | 72,465 | 1.165 | −54.1% | −12 | −79.4% |
| +T12 divider | GPT | 113,978 | 47,365 | 152.5 | 448 | +0.227 | 9.773 | 102.32 | 72,505 | 0.709 | −59.9% | −12 | −79.4% |
| **+T12b DIV_CYCLES=4 (final)** | GPT | 108,901 | 47,493 | 152.5 | 448 | +2.463 | 7.537 | 132.68 | 72,525 | 0.547 | **−61.7%** | −12 | **−79.4%** |
| T4 LUTRAM (reverted; on T2ff) | GPT | 133,896 | 48,944 | 79.5 | 448 | −6.046 | 16.046 | 62.32 | 72,465 | 1.163 | −52.9% | −85 | −79.4% |

Measured on `vivado.cse.iitd.ac.in`, Vivado 2022.1, `xcu250-figd2104-2L-e`, 10 ns,
`P=16`, source `54a578a` plus the listed changes. Rows are cumulative; the T4 rows were measured on T2ff and then reverted. The full LeNet-style observation tables for every step (T0–T12b, plus routed results) are in
`system_verilog/TRANSFORMER_BENCHMARK.md`. The current
BERT weights give logits `[-41670, 31127]`. The `[-3124, 4795]` in `BENCHMARKS.md`
comes from an earlier export.

**What the hierarchy shows (BERT):**

- **T1:** each head's softmax went from 29,211 to 14,018 LUTs (−52%).
- **T2:** each LayerNorm `post_proc` went from 128 DSPs to 0. In return, each gained
  about 3k FFs: the 48-bit product register had been absorbed into the DSPs. A
  follow-up stops registering the product when `MULT_IS_ONE`; it's measured with T3.
- **T3:** each LayerNorm's own logic went from 448 DSPs to 64–127, and its LUTs rose
  2–3k, because the narrow multipliers now map partly to LUTs. The T3 snapshot
  predates the T2 FF follow-up.
- **GPT T0:** `u_lm_head` uses **82,591 LUTs, 29% of GPT**. That's the 16-port
  combinational `b_mem` read plus the serial argmax. Its `matmul_v2` adds 19.6k more.
  T8 is GPT's biggest single item.
- **Critical path:** T0–T8 all stop at the softmax `STEP1_MAX_SUB` 32-lane serial
  max (130–157 logic levels, ~35 ns). T5 + T10 remove it. The next walls are BERT's
  classifier sum (fixed by T9) and the single-cycle softmax divide (fixed by T12).
  **After T12 both models meet 100 MHz post-synthesis** (WNS +0.227 ns, 102.3 MHz).
  T12b (`DIV_CYCLES = 4`) raises that to +2.463 ns, and **place and route confirms it:
  BERT +0.982 ns (110.9 MHz), GPT +1.726 ns (120.9 MHz)**, hold met, fully routed.
- **T2ff:** pipelining only the 8-bit `q` in `post_proc` recovers the FFs from T2
  (BERT −17.6%, GPT −24.0%).
- **Refactor:** resource-neutral (LUT −4 BERT, +866 GPT; WNS within 0.03 ns).
- **T12:** each softmax drops from about 12.7k to 8.6k LUTs (−32%), so both models
  lose about 12% of their LUTs.

Critical path = `10 - WNS`; estimated Fmax = `1000 / (10 - WNS)`; latency =
`cycles / Fmax`. All values are post-synthesis, not routed.

---

## T0: standalone synthesis with real weights

> [!TIP]
> **Prerequisite, not an optimization.** Do this first.

**Issue.** `benchmark_module_synth.tcl` passes ROM file generics only for `lenet`
and `audioCNN`. If you synthesize `bert_encoder_top` directly, the defaults are
`""` for every layer weight ([bert_encoder_top.sv:60-73](system_verilog/rtl/bert_encoder_top.sv#L60-L73)),
and the GPT defaults are bare filenames with no directory
([gpt_decoder_top.sv:48-65](system_verilog/rtl/gpt_decoder_top.sv#L48-L65)).
Either way the ROMs load as zeros. Vivado then deletes the multipliers and
memories, and the result is meaningless.

**Change.** Add `bert_encoder_top` and `gpt_decoder_top` branches that pass absolute
paths into `system_verilog/mem/bert/` and `system_verilog/mem/gpt/`, in the same way
as the `lenet` branch.

**Check.** The Vivado log lists every `.mem` file being read, and BRAM/DSP counts
are nonzero. Also record the hierarchical utilization. Every item below cites a
module, so attribute each saving to that module.

## T1: narrow the softmax divider

> [!TIP]
> **Quick win: probably the single biggest LUT and timing item.**

**Issue.** [softmax.sv:223](system_verilog/rtl/softmax.sv#L223) does
`scaled_num / exp_sum` with a **48-bit numerator and a 32-bit denominator**, fully
combinational, for every lane in one cycle. `attention_core` builds softmax with
`SM_LANES = 32`. That gives 32 dividers per head × 4 heads × 2 models = **256
wide array dividers**. A 48÷32 array divider costs on the order of 1–2k LUTs and
a very deep carry chain. This is the most likely source of the −24.7 ns WNS.

**The real value ranges** (all from the RTL):

- `exp_vals[j]` ≤ 127 (8-bit ROM output).
- `exp_sum` ≤ 32 × 127 = 4,064 → **12 bits** unsigned.
- `scaled_num = exp_vals << 15` ≤ 4,161,536 → **22 bits**.
- quotient ≤ 2^15 because `exp_sum ≥ exp_vals[j]` → **16 bits**.

**Change.** Declare the numerator as `[21:0]`, the sum as `[11:0]` (or a localparam
`$clog2(P*127+1)`), and the quotient as `[15:0]`. Then zero-extend into
`pp_in_data`. The integer result is identical.

**Expected.** The divider area drops roughly with (N×M): 1536 → 264 cells, about
5.8× smaller. Logic depth drops a similar amount. Measure LUT and WNS.

## T2: bypass the multiplier in `post_proc` when `MULT==1`

> [!TIP]
> **Quick win. It also applies to LeNet** (see `Lenet_Optimizations.md`, Q2).

**Issue.** [post_proc.sv:50](system_verilog/rtl/post_proc.sv#L50) always computes a
32×17 product. `mult` is a port, so it is not a parameter. The LeNet P=16
hierarchical report (`benchmark_results/lenet_priority3_lb_k5_71ab27d_.../p16/utilization_hierarchical.rpt`)
shows that **`c1/c2/c3_post_proc` and `fc1/u_post` each use 32 DSPs even though they
are instantiated with `mult=17'sd1`**. All 128 LeNet DSPs come from this, because the
MACs are LUT-mapped. Vivado does not fold the constant through the pipelined product.

Transformer instances with `MULT==1` at compile time:

| Instance | Lanes | BERT | GPT |
|---|---:|---|---|
| 3 × `layernorm` → `post_proc` (embedding LN, LN1, LN2) | 64 each | MULT=1 | MULT=1 |
| `attention_core` proj/AV `post_proc` (× 4 heads) | 16 | 35 / 1 (muxed) | 1 / 1 |
| `mhsa_core` W_O `post_proc` | 16 | 35 | 1 |
| `ffn_core` `post_proc` | 16 | 39 / 35 | 1 / 1 |
| `softmax` `post_proc` (× 4 heads) | 32 | 127 | 127 |

**Change.** Add `parameter bit MULT_IS_ONE = 1'b0` to `post_proc`. When it is set, use
`s2_prod <= 48'(s1_data)` (sign-extended) instead of the multiply. Set it wherever
every selectable `mult` is 1. A cleaner alternative is to make `MULT`/`SHIFT`
parameters and use `if (MULT == 1)` in a generate block. That needs the
state-muxed callers (`attention_core`, `ffn_core`) to pass both constants as parameters.

Softmax uses `MULT=127`. You can compute `x*127` as `(x<<7) - x`, which is also
bit-exact and needs no DSP.

**Expected.** Up to ~2 DSP per lane on every listed instance. The LN instances alone
are 3 × 64 lanes per model. Measure it: the per-instance count is what matters.

## T3: narrow the LayerNorm datapath

> [!TIP]
> **Quick win: a large DSP cut, bit-exact by range analysis.**

**Issue.** Every LayerNorm runs at `P = D = 64` lanes. The encoder and decoder each
instantiate it with `.P(D_MODEL)`, plus one in `embedding_layer`, so there are 3 per
model. All of its arithmetic is 32- or 48-bit:

- [layernorm.sv:213-215](system_verilog/rtl/layernorm.sv#L213-L215): `d` is 32-bit,
  so `d*d` is a **32×32 multiply × 64 lanes**.
- [layernorm.sv:253-254](system_verilog/rtl/layernorm.sv#L253-L254): 32×17 → 48-bit,
  then 48×8, × 64 lanes.

**The real value ranges.**

- `x` ∈ [−128, 127] and the mean ∈ [−128, 127], so `d` ∈ [−255, 255] → **9 bits**.
- `d²` ≤ 65,025 → 17 bits. The sum of 64 terms is ≤ 4.2M → **23 bits**.
- `rsqrt_val` ≤ 256 (ROM entry 0 = 256/√1) → 9 bits unsigned.
- `norm_step = d × rsqrt` → **19 bits** signed. It needs the exact value because it
  is right-shifted next.
- `scaled_step` only keeps `[31:0]`, so `norm × gamma + beta` can be computed
  modulo 2^32 (32 bits) and give the same low 32 bits.

**Change.** Use `logic signed [8:0] d`, `[22:0]` for the variance sum,
`[18:0] norm_step`, and 32-bit wrap-around for the scale + bias. Keep `diff_reg`
at 9 bits.

**Expected.** Each lane goes from about 6–8 DSPs to about 1–2 (or a few LUTs) across
3 LN instances × 64 lanes × 2 models. This is probably the second-largest DSP item
after T2.

## T4: put small memories in LUTRAM instead of forcing BRAM

> [!TIP]
> **Quick win: a one-line attribute plus a parameter. It also applies to LeNet**
> (see `Lenet_Optimizations.md`, Q1).

**Issue.** [bram.sv:14](system_verilog/rtl/bram.sv#L14) forces
`(* ram_style = "block" *)` on **every** memory. A BRAM36 is at most 72 bits wide,
so a 512-bit row costs about 8 tiles whether it is 8 entries deep or 512. Many
transformer memories are shallow and wide:

| Memory | Rows × bits | Count per model | BRAM36 (est.) each | LUTRAM candidate |
|---|---|---:|---:|---|
| `ffn_core.u_b1` (bias) | 32 × 512 | 1 | ~8 | yes |
| `ffn_core.u_b2` (bias) | 8 × 512 | 1 | ~8 | yes, or registers |
| `attention_core.u_score_ram` | 64 × 512 | 4 | ~8 | yes (or T5 first) |
| `attention_core.u_q / u_k / u_kt / u_v / u_a` | 64 × 128 | 5 × 4 | ~2 | yes |
| `encoder/decoder res1_x, res1_sum, res2_x, res2_sum` | 128 × 128 | 4 | ~2 | maybe |
| `mhsa_core.u_concat_ram` | 128 × 128 | 1 | ~2 | maybe |

If those numbers hold, the 64-row memories alone are ~72 BRAM36 per model.
LeNet shows the same pattern: `conv3.u_biases` uses 7.5 BRAM and `fc1.u_bias` uses
6.5 BRAM for fewer than 200 bias values.

**Change.** Add `parameter string RAM_STYLE = "block"` to `bram` and pass it through
`packed_row_ram` / `packed_row_rom`. Use `"distributed"` when `NUM_ROWS <= 64`.
Keep the registered read, so latency and the cycle count do not change.

**Expected.** BRAM falls sharply and LUTRAM rises (~1 LUT per bit-column per 64 rows).
Make sure that LUTRAM growth does not cancel the gain.

## T5: narrow the attention score path

**Issue.** `attention_core` stores scores as 32-bit
([attention_core.sv:324](system_verilog/rtl/attention_core.sv#L324)) and instantiates
softmax with `SCORE_WIDTH(32)` ([attention_core.sv:367](system_verilog/rtl/attention_core.sv#L367)).
The 32-lane max search, the subtract, and the clamp in `STEP1_MAX_SUB` are therefore
32-bit, and the search is a serial `first_active` chain.

**The real value ranges.** |q·k| ≤ 16 × 128 × 128 = 262,144 → **20 bits** signed.
After `>>> SCALE_SHIFT(7)` the range is ≤ 2,048 → **13 bits** signed.

**Change.** Either store 20-bit scores, or apply the shift before the write and
store 13 bits. Then use `SCORE_WIDTH=13`. The score RAM row goes from 512 to 320
(or 208) bits, and the max/subtract logic shrinks by about 2.5×.

## T6: time-multiplex the softmax divider

**Status after T12.** T12 kept one divider per lane (32 per softmax) and spread each
division over 3 cycles. T6 is the next step on the same speed-for-area trade: one
shared divider per softmax.

**Issue.** The 32 lane dividers are used only during the 3 `STEP3_DIVIDE` cycles of
each row and sit idle otherwise. They are about 2k of each softmax's 8.6k LUTs
(estimated from the measured T12 change).

**Change.** Keep one divider per softmax, pipelined as three 8-step stages, and issue
one lane per cycle, collecting the quotients into `pp_in_data`. A row then takes 32
issue cycles plus 2 to drain the pipeline: 34 cycles instead of 3, so **+31 per row**.
It is the same algorithm as T12, so the result stays bit-exact.

**Expected (estimate).** About −1.7k LUT per softmax, so about −6.8k per model (~6%).
Both models are LUT-limited, so that is one more copy on the device (BERT 14 → 15,
GPT 15 → 16), about +6% throughput at the same Fmax. Cycle cost: about +1,023 for
BERT (+1%; layer 0 has 32 rows) and +62 per GPT token (+0.75%). The per-cycle path
is the same as T12's, but the new 32:1 lane-select mux and the quotient write-back
need checking in the timing report.

## T7: each head stores only its own W_Q/W_K/W_V slices

**Issue.** Every `attention_core` instantiates W_Q/W_K/W_V ROMs of depth
`TOTAL_SLOTS * slice` = 8 slices
([attention_core.sv:192-204](system_verilog/rtl/attention_core.sv#L192-L204)). Each
head ever reads only its own 2 slices (layer 0 and layer 1). Because the address
is `b_base + counter` through an adder, Vivado probably cannot trim the unused 75%.

**Change.** Size each ROM to `NUM_LAYERS * slice`. In the `initial` block, read the
full file into a temporary array and copy this head's slices, or pre-split the
`.mem` files per head. The address becomes `layer_id * slice + counter`.

**Check.** The hierarchical report should show the head ROM BRAM dropping by about 4×.
If Vivado had already trimmed it, this change does nothing. Record either outcome.

## T8: LM-head bias in a packed ROM, plus a pipelined argmax (GPT)

**Issue.** [lm_head.sv:124-138](system_verilog/rtl/lm_head.sv#L124-L138) reads
`b_mem[mm_c_base + l]` for 16 lanes **in the same cycle, combinationally**, from a
512×32 array. That is 16 read ports, so the array becomes distributed ROM with
large muxes. The same cycle then runs a 16-step serial compare chain on 32-bit
values. This is the same pattern as LeNet's `best_class` loop, which is LeNet's
critical path (75 logic levels).

**Change.**
1. Store the bias as `VOCAB_GROUPS × P` packed rows in a `packed_row_rom`, indexed
   by `mm_c_base >> LP`. Delay `mm_c_*` by one cycle to match, in the same way
   `ffn_core` does for `b1/b2`.
2. Register `logit = acc + bias`, then reduce 16 → 1 with a registered tree. On ties
   the left (lower-index) input must win, to preserve the `>` tie-breaking.

**Cost.** About +2–4 cycles per generated token, out of 8,303.

## T9: serialize the classifier dot product (BERT)

**Issue.** [classifier_head.sv:136-156](system_verilog/rtl/classifier_head.sv#L136-L156)
computes 2 × 64 INT8 products in parallel (**128 multipliers**) and a 130-input sum
in one cycle. It runs once per inference and currently takes 5 cycles out of 97,622.

**Change.** Accumulate P=16 products per cycle over 4 cycles (or 1 per cycle over
64 cycles). The result is bit-exact and costs up to about +60 cycles in total.

## T10: register the LayerNorm / softmax reductions

**Issue.** These reductions all finish in a single cycle:

- `CALC_MEAN`: a 64-input sum, then a divide.
- `CALC_VAR`: 64 squares, a 64-input sum, a divide, then the ROM-range compare.
- softmax `STEP1_MAX_SUB`: a 32-lane max.
- softmax `STEP3_SUM`: a 32-input sum.

**Change.** Split each one into a registered adder or max tree with 1–2 extra FSM
states. Each LN or softmax call gets +1–2 cycles. A BERT layer makes about 32 LN
calls, so the total cost is a few hundred cycles. This change only affects Fmax.
Do it after T1/T3/T5, because those shrink the trees first.

## T11: share one X input RAM across the 4 heads

**Issue.** `mhsa_core` broadcasts the same `x_we/x_waddr/x_wdata` to every head, and
each head holds its own `u_x` copy
([attention_core.sv:181](system_verilog/rtl/attention_core.sv#L181)). All heads start
on the same cycle with the same dimensions, so their `mm_a_addr` streams are
identical.

**Change.** Move one X RAM into `mhsa_core` and feed `x_rdata` to all heads. First
add a simulation assertion that all four `mm_a_addr` values are equal every cycle.

**Expected.** −1.5 BRAM per model: four half-tile copies (32 × 64 bytes = 16 Kb each)
become one, so BERT goes from 166 to 164.5 and GPT from 152.5 to 151. BRAM is not the
replication limit, so throughput does not change. The gain is mostly structural (one
input buffer instead of four identical ones). Do it last.

## T12: multi-cycle softmax divider (done)

> [!TIP]
> **Measured: both models meet 100 MHz post-synthesis.** This item was added after
> the original list, once T5 + T10 and T9 had removed the earlier worst paths.

**Issue.** After T9, the worst path in both models was the softmax's single-cycle
divide in `STEP3_DIVIDE` ([softmax.sv](system_verilog/rtl/softmax.sv)). It computes
`(e_j << 15) / exp_sum` for all 32 lanes in one cycle: 23÷13 bits after T1, 65 logic
levels, 15.9 ns (about 62 MHz).

**Change.** An iterative restoring divider in each lane:

- `STEP3_SUM` loads each lane's numerator (padded to 24 bits) and clears the
  remainder and quotient.
- `STEP3_DIVIDE` runs 8 long-division steps per cycle for `DIV_CYCLES = 3` cycles,
  then hands the quotients to `post_proc`. Each step brings down one numerator bit,
  subtracts `exp_sum` if it fits, and shifts the quotient bit in.
- It is not a 3-stage pipeline. Softmax divides one row per call, so a pipeline would
  never fill. Reusing one 8-step stage for 3 cycles gives the same latency and the
  same per-cycle path, with about a third of the divider logic.

**Why it's exact.** Restoring long division computes `floor(num / den)` exactly, the
same as `/`. The quotient never exceeds 2^15, so it fits the same 16 bits, and the
`exp_sum > 0` guard is kept for the divide-by-zero case. A bit-accurate model of the
RTL loop matches floor division for all 3,068,670 reachable (exponent, sum) pairs at
`P = 16` and `P = 32`, and the full regression is bit-exact.

**Cost.** +2 cycles per softmax call: BERT +66 (+0.07%), GPT +4 per token. About +690
FFs per softmax for the divider registers (+6% FFs overall). FFs are not the
replication limit.

**Measured** (full tables in `system_verilog/TRANSFORMER_BENCHMARK.md`, section T12):

| Model | LUT | WNS (ns) | Est. Fmax (MHz) | Worst path after T12 |
|---|---:|---:|---:|---|
| BERT | 132,591 → 116,619 (−12.0%) | −6.074 → **+0.227** | 62.2 → **102.3** | one 8-step divider stage: 26 levels, 9.6 ns |
| GPT | 130,271 → 113,978 (−12.5%) | −6.074 → **+0.227** | 62.2 → **102.3** | same |

The +0.227 ns margin was a pre-route estimate. Routing costs 0.7–1.5 ns on these designs, so it
would very likely not have held. **The default is now `DIV_CYCLES = 4` (T12b):** 6 steps per cycle
and one more cycle per softmax call (BERT +33, GPT +2 per token). It also uses about 4.4% fewer
LUTs. Post-synthesis WNS is +2.463 ns, and **after place and route (out of context) both models
meet 100 MHz**: BERT +0.982 ns (110.9 MHz) and GPT +1.726 ns (120.9 MHz), with hold met and 0
routing errors. BERT's routed worst path is the `layer_id` fan-out to the LayerNorms (97%
routing); GPT's is still a divider stage.

---

## Checked and not worth doing

- **`/ P` and `% P` in the top-level loaders** (`bert_encoder_top.sv`,
  `gpt_decoder_top.sv`): `ld_cnt` is an unsigned 16-bit value and `P` is a power of
  two, so synthesis already turns these into a shift and a mask.
- **Unused `out_raw` / `out_group_raw` outputs**: Vivado trims unloaded registers.
  Confirm this in the hierarchical report rather than editing the RTL.
- **LayerNorm `in_mask`**: the callers tie it to all ones, so it folds away as a
  constant.

## Later (not trivial, out of scope here)

- Merge the 4 heads' Q/K/V projections into one `P=64` matmul pass, since they share
  the same A stream.
- Reciprocal-multiply softmax (one `1/sum` per row). This is not bit-exact and needs
  a golden update.
- `K_PAR` reduction parallelism for the FFN and projection matmuls, which dominate
  layer-0 cycles.
- Overlap LN1/LN2 row processing with the producer (streaming) instead of running
  them as separate passes.
