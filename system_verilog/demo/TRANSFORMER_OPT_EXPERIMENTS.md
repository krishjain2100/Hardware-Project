# BERT/GPT optimisation experiments

This is the work list for a new demo scenario: the transformer equivalent of the LeNet
`P`/`K_PAR` sweep (scenario 6). The testbenches and the run script already exist. You generate
the model tables, run one script, capture GTKWave traces and fill in the results table.

**Status:** every configuration has been compiled, but none has been simulated yet. If a result
differs from the expected value, record it and report it instead of adjusting anything to match.

## Rules

- Every run must print its pass message. A run that fails does not go in the demo.
- Use one set of tables for all runs, and compare traces at the same GTKWave time range. Simulation time is 10 ns per cycle.
- These are RTL cycle comparisons. Area and clock numbers come from existing Vivado reports. Do not run Vivado.
- Do not edit `rtl/`. The script patches `K_PAR = 1` and `[CLS]` off into throwaway copies, so the Vivado results still describe the tracked RTL.

## Step 1: set up

You need `iverilog`, `vvp`, `gtkwave`, bash, Python 3 with `torch`, internet access for the first
training run, and a full clone of the repo (commit `d1d1bbe` must be available).

**Use a recent Icarus.** If `rtl/layernorm.sv` gives a syntax error on `unsigned'(sq)`, your build
is too old. The build `12.0 (devel) s20150603-1539` fails this way. Upgrade it, and do not edit the RTL.

Run all commands from `system_verilog/`.

### Generate `mem/bert` and `mem/gpt`

These folders are gitignored, so create them by training. Each script downloads its dataset, trains
the model, and exports the tables and the Python goldens:

```bash
./train_tinystories.sh       # GPT on TinyStories, writes mem/gpt
./train_bert.sh              # BERT on SST-2, writes mem/bert
```

Then check that these exist: `mem/gpt/top_w1.mem`, `mem/gpt/expected_tokens.mem`,
`mem/bert/top_w1.mem` and `mem/bert/expected_logits.mem`.

- **Your weights will differ from the ones in the docs.** `train_bert.py` sets no seed, and GPT results can vary between machines. Your logits and possibly your generated tokens will not match the README values. That is fine: every check compares against the goldens exported with your tables.
- **Cycle counts should still match the tables below.** They do not depend on weight values, with one exception: GPT stops early if it generates `<eos>`. Check that `mem/gpt/expected_tokens.mem` has no `0003` among the 5 generated tokens (positions 6 to 10).
- **Check BERT's training result:** the training log prints validation accuracy; the previous run reached 77.64%.
- **After training, do not run `run_bert_top.sh` or `verify_tinystories.sh`** until the sweep is done. They rewrite the input and golden files in `mem/`.

## Step 2: run

```bash
COMPILE_ONLY=1 bash demo/run_transformer_opt_sweep.sh   # quick check that everything builds
bash demo/run_transformer_opt_sweep.sh
```

A failed run does not stop the sweep, and the end of the output counts failures. Each run writes
`out/transformer_opt/<name>/simulation.log` and `trace.fst`.

**Check `gpt_nokv` first.** GPT without the KV cache has not been verified on the current RTL. If
it reports a token mismatch, tell Arjav. Experiment 1 then comes out of the demo until it is
resolved, and experiment 2 opens the scenario.

Reading the cycle counts:
- **GPT:** the `Total Cycles` line. It should match the table exactly.
- **BERT:** `TOTAL INFERENCE LATENCY`. It includes 5 cycles before the design starts, so subtract 5 (58,154 → 58,149).
- **GPT token spacing:** the difference between successive `[Token n Generated]` cycle values.

## Step 3: capture, full model

Most to least impressive. `~` means an estimate or a figure from older RTL.

| Order | Experiment | Runs | BERT cycles | GPT cycles | Speedup |
|---:|---|---|---:|---:|---:|
| 1 | GPT KV cache off vs on | `gpt_nokv`, `gpt_current` | n/a | ~534,000 → 44,887 | ~11.9× |
| 2 | T13–T20, before vs after | `*_before`, `*_current` | 97,848 → 58,149 | 72,527 → 44,887 | 1.68× / 1.62× |
| 3 | BERT `[CLS]`-only last layer off vs on | `bert_nocls`, `bert_current` | ~103,900 → 58,149 | n/a | ~1.79× |
| 4 | FFN `K_PAR` 1 vs 2 | `*_k1`, `*_current` | ~91,937 → 58,149 | ~65,327 → 44,887 | ~1.58× / ~1.46× |
| 5 | `P` = 4 / 8 / 16 | `*_p4`, `*_p8`, `*_current` | 226,671 / 114,199 / 58,149 | 170,527 / 86,767 / 44,887 | 3.90× / 3.80× |

Experiment 2 matters most for the demo, because it is the set of optimisations we made. If time is
short, cut experiment 5 first, because `P` is a design-space sweep rather than an optimisation.

Open a trace, add the signals, apply the filters from the table in Step 5 and save the layout as
`demo/gtkw/bert_opt.gtkw` or `gpt_opt.gtkw`.

### 1. GPT KV cache (5.4 ms range)

- `kv_cache_en`, then head 0 `mm_c_row`: without the cache each step runs rows 0 to 31; with it, one row.
- `cur_pos_out` and `last_gen_token`: the same tokens arrive far apart without the cache and close together with it.
- Without the cache, generation starts at the end of the prompt. With it, the prompt is first prefilled one position at a time.

### 2. Before vs after T13–T20 (BERT 1 ms, GPT 0.75 ms)

- `fsm_state`: the `*_LOAD` states are gone (T17).
- Head 0 `state`: `TRANSP_K` and `SOFTMAX` are gone (T16, T19).
- `u_ffn.state`: the FFN bands are shorter (T13).
- GPT token spacing: about 8,317 → 5,519 cycles.
- In the current trace, `u_ln.sel_embed` and `sel_ln2` with `en` show one LayerNorm serving the embedding, LN1 and LN2 (T15).

Quote these from the Vivado tables, saying that they come from there and not from the trace:

| Model | LUT | Fmax, post-synthesis (MHz) | Routed Fmax (MHz) | Max runs/s, post-synthesis |
|---|---:|---:|---:|---:|
| BERT | 108,727 → 73,334 | 143.5 → 181.2 | 133.6 | 21,994 → 71,681 (3.26×) |
| GPT | 106,376 → 70,126 | 143.5 → 194.4 | 133.4 | 31,651 → 103,921 (3.28×) |

### 3. BERT `[CLS]` (1.05 ms)

- `enc_is_last_layer`, then the `ENC_L1` band in `fsm_state`: about as long as layer 0 when off, and 5,743 cycles when on.
- `logit_neg`, `logit_pos` and `prediction` are identical at `ap_done`.

### 4. FFN `K_PAR` (BERT 0.93 ms, GPT 0.66 ms)

- `u_ffn.state`: FC1 and FC2 take about half as long at `K_PAR = 2`.
- GPT token spacing: about 7,567 → 5,519 cycles (estimate).

### 5. Lane width (BERT 2.3 ms, GPT 1.75 ms)

- `total_cycles` at `ap_done` roughly halves each time `P` doubles, unlike LeNet, which saturates from P=8 to P=16.
- Do not state area for P=4 or P=8. These cycle counts have no matching synthesis on the current RTL.

## Step 4: capture, per module

Most to least impressive. Each run is self-checking. Where two versions of a module can be built,
they run **side by side in one simulation**, so one trace shows the difference. The other
testbenches check the module against a wide or serial reference written in the testbench.

The trace shows the behaviour and that results are unchanged. The savings column comes from the
Vivado tables in `TRANSFORMER_BENCHMARK.md` and `Transformer_Optimizations.md`; say so when quoting it.

| Order | Module | Run | Optimisation | How it is checked | Savings (Vivado) |
|---:|---|---|---|---|---|
| 1 | `lm_head` | `mod_lm_head` | T8: group-indexed bias, registered argmax tree | Against a serial scan of all 512 logits | 102,686 → 3,613 LUT |
| 2 | `layernorm` | `mod_layernorm` | T3: 32-bit → 9-bit datapath; T10: registered trees | Against a wide 32-bit reference, including extreme rows | Own DSP 448 → 64–127 per instance |
| 3 | `softmax` | `mod_softmax` | T12, T18: multi-cycle divider | `DIV_CYCLES` 1, 4, 8 side by side; quotients against floor division | T12: about 12.7k → 8.6k LUT per softmax; T18: 139.7 → 181.2 / 194.4 MHz |
| 4 | `post_proc` | `mod_post_proc` | T2, T2ff: no multiplier when `MULT == 1` | `MULT_IS_ONE` 0 and 1 side by side, every cycle | 128 → 0 DSP; 4,610 → 1,538 FF per LayerNorm instance |
| 5 | `attention_core` | `mod_attention` | T16: K written straight into KT; T19: scores straight into softmax | Existing `tb_attention` against Python goldens | T16: −8 BRAM; T19: 149 → 131 BRAM (BERT) |
| 6 | `ffn_core` | `mod_ffn` | T13: `K_PAR = 2` | `K_PAR` 1 and 2 side by side on trained weights | +1.5% LUT for 1.53× (BERT) / 1.39× (GPT) fewer cycles at the time |
| 7 | `classifier_head` | `mod_classifier` | T9: two-stage adder tree | Existing `tb_classifier_head` | Worst path 22.9 → 16.0 ns (BERT) |

Zoom to one operation unless noted, and show these signals:

| Run | Signals | What to point at |
|---|---|---|
| `mod_lm_head` | `state`, `mm_valid`, `s1_valid`, `s2_valid`, `group_best`, `best_logit`, `next_token`, `ref_token`, `token_ok` | One group flows through the bias and tree stages per cycle; `next_token` equals `ref_token`. Expect about 2,060 cycles |
| `mod_layernorm` | `state`, `d_narrow`, `d_wide`, `vsum_narrow`, `ref_vsum`, `out0`, `ref_out0`, `row_ok` | On the first rows, 9-bit `d_narrow` equals 32-bit `d_wide` at the largest values. The log prints the largest values seen |
| `mod_softmax` | `start`, `state1`, `state4`, `state8`, `done1`, `done4`, `done8`, `prob1_0`, `prob4_0`, `prob8_0`, `outputs_equal` | The same start and the same result; only the time in `STEP3_DIVIDE` grows. Latencies must differ by exactly 3 and 4 cycles |
| `mod_post_proc` | `in_valid`, `in0`, `shift`, `valid_full`, `valid_one`, `q0_full`, `q0_one`, `same` | Both outputs are identical in value and timing, and `same` stays high |
| `mod_attention` | `state`, `mm_c_valid`, `mm_c_row`, `kt_busy`, `kt_k`, `sm_start`, `sm_done`, `sm_active`, `a_we` | `kt_busy` pulses during `PROJ_K` with no transpose state after it; `mm_c_row` advances while `sm_active` is high |
| `mod_ffn` | `state_k1`, `state_k2`, `valid1`, `valid2`, `y0_k1`, `y0_k2`, `done1`, `done2` | Same start; `done2` arrives at about half the time. The log compares all output groups |
| `mod_classifier` | `state`, `part_neg`, `acc_neg`, `logit_neg`, `logit_pos`, `prediction` | `MULT`, `ACCUM`, `ACCUM2`, `DONE`: the sum is split over two registered stages. Expect 6 cycles |

Enum signals in these traces show numbers. Add filters from these values:

| Signal | Values |
|---|---|
| `state1`, `state4`, `state8` | 0 IDLE, 1 MAX, 2 MAX_SUB, 3 EXP_WAIT, 4 SUM, 5 DIVIDE, 6 DRAIN |
| `layernorm` `state` | 0 IDLE, 1 MEAN, 2 VAR, 3 ADDR, 4 RSQRT_WAIT, 5 SCALE, 6 DRAIN |
| `lm_head` `state` | 0 IDLE, 1 COMPUTE, 2 DONE |
| `ffn` `state_k1`, `state_k2` | 0 IDLE, 1 FC1, 2 FC2, 3 FINISH |
| `classifier` `state` | 0 IDLE, 1 MULT, 2 ACCUM, 3 ACCUM2, 4 DONE |

## Step 5: full-model state filters

The old and new commits number their states differently, so a state signal needs the matching
filter for the trace you opened. The filter format is one `value NAME` per line. If the names for
values 10 and 11 do not appear, write them as `a` and `b`.

| Signal | Current RTL | `d1d1bbe` |
|---|---|---|
| BERT `fsm_state` | 0 IDLE, 1 EMBED, 2 ENC_L0, 3 ENC_L1, 4 CLASSIFY, 5 DONE | 0 IDLE, 1 EMBED, 2 L0_LOAD, 3 ENC_L0, 4 L1_LOAD, 5 ENC_L1, 6 CLASSIFY, 7 DONE |
| GPT `fsm_state` | 0 IDLE, 1 INIT, 2 EMBED, 3 DEC_L0, 4 DEC_L1, 5 LM_HEAD, 6 STEP, 7 ADVANCE, 8 DONE | 0 IDLE, 1 INIT, 2 EMBED, 3 L0_LOAD, 4 DEC_L0, 5 L1_LOAD, 6 DEC_L1, 7 LM_LOAD, 8 LM_HEAD, 9 STEP, 10 ADVANCE, 11 DONE |
| Block `state` | 0 IDLE, 1 MHSA, 2 LN1, 3 FFN, 4 LN2, 5 FINISH, 6 EMBED | 0 IDLE, 1 MHSA, 2 LN1, 3 FFN, 4 LN2, 5 FINISH |
| Head 0 `state` | 0 IDLE, 1 PROJ_Q, 2 PROJ_K, 3 PROJ_V, 4 SCORES, 5 ATTN_V, 6 FINISH | 0 IDLE, 1 PROJ_Q, 2 PROJ_K, 3 PROJ_V, 4 TRANSP_K, 5 SCORES, 6 SOFTMAX, 7 ATTN_V, 8 FINISH |
| `u_ffn.state` | 0 IDLE, 1 FC1, 2 FC2, 3 FINISH | same |

## Step 6: fill in the results

Add the measured values, then send this file and the screenshots to Arjav.

| Run | Expected | Measured | Pass? | Screenshot |
|---|---:|---:|:---:|---|
| `gpt_nokv` | ~534,000 | | | |
| `gpt_current` | 44,887 | | | |
| `bert_before` | 97,848 | | | |
| `gpt_before` | 72,527 | | | |
| `bert_current` | 58,149 | | | |
| `bert_nocls` | ~103,900 | | | |
| `bert_k1` | ~91,937 | | | |
| `gpt_k1` | ~65,327 | | | |
| `bert_p8` | 114,199 | | | |
| `gpt_p8` | 86,767 | | | |
| `bert_p4` | 226,671 | | | |
| `gpt_p4` | 170,527 | | | |
| `mod_lm_head` | ~2,060 | | | |
| `mod_layernorm` | PASS | | | |
| `mod_softmax` | latencies differ by 3 and 4 | | | |
| `mod_post_proc` | PASS | | | |
| `mod_attention` | PASS | | | |
| `mod_ffn` | K_PAR=2 about half | | | |
| `mod_classifier` | PASS | | | |

## Pass checks

- **Every run prints its pass message.** BERT matches all 64 `[CLS]` features and both logits in `expected_*.mem`, and GPT matches `expected_tokens.mem`.
- **The current design is unchanged.** `bert_current` and `gpt_current` give exactly 58,149 and 44,887 cycles.
- **The old commit reproduces its figures:** 97,848 and 72,527. Report any difference.
- **The existing flows still pass with the edited testbenches.** Do this last, because these rewrite `mem/bert`:

```bash
cp -r mem/bert out/transformer_opt/mem_bert_backup
./run_gpt_top.sh
./run_bert_top.sh                    # creates mem/bert/input_tokens.mem, which the next line reads
./run_unified_accelerator.sh all
rm -rf mem/bert && mv out/transformer_opt/mem_bert_backup mem/bert
```

## For the demo sheet, once the numbers are measured

Update the numbers if they differ, then paste this as scenario 7 in `DEMO_SCENARIOS_SHEET.md`:

```markdown
| 7 | BERT + **SST-2** and GPT + **TinyStories**: optimisation comparison, full model and per module | Behav. | Every run bit-exact. Full model: GPT KV cache off vs on, pre-optimisation vs current RTL (BERT 97,848 → 58,149 cycles, GPT 72,527 → 44,887), BERT `[CLS]`-only last layer off vs on. Modules: `softmax` with `DIV_CYCLES` 1/4/8 side by side, `lm_head` argmax tree against a serial scan. FFN `K_PAR`, `P`, `layernorm`, `post_proc`, `attention_core` and `classifier_head` traces are ready if asked. Area and clock gains are quoted from Vivado reports, not inferred from waveforms. **4 min.** | |
```

Renumber the unified top to 8. The core demo becomes 20 minutes (18 for scenarios 1–7, plus the
introduction and summary), so the unified top runs only if earlier scenarios finish early.
