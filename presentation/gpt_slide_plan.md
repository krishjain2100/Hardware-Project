# GPT section plan — original five-slide reference

Current status: the dedicated GPT generation, direct-Kᵀ and LM-head slides have been removed from the active deck. KV caching remains on combined slide 21 and results on slide 22. This original plan is retained only as a reference; `content.md` defines the active 23-slide, 15-minute talk.

Story: generate one token at a time → reuse previous computation → make cache updates cheap → remove expensive selection logic → verify correctness and physical implementation.

| Slide | Title | Duration | Section clock |
|---|---|---:|---|
| G1 | GPT: from a prompt to the next token | 35 s | 0:00–0:35 |
| G2 | KV cache: compute only the new token | 50 s | 0:35–1:25 |
| G3 | Write keys directly into the attention layout | 40 s | 1:25–2:05 |
| G4 | A small indexing change removed a large mux | 45 s | 2:05–2:50 |
| G5 | GPT results: correct tokens and routed timing | 45 s | 2:50–3:35 |

## G1 — GPT: from a prompt to the next token

**Main point:** this is a compact autoregressive workload with two logical layers executed on one physical decoder core.

**On slide**

- TinyStories; 512-token vocabulary; 32-token context; hidden width 64; four attention heads; FFN width 256.
- Token + position embedding → embedding LayerNorm → decoder layer 0 → decoder layer 1 → 512 vocabulary scores → argmax → next token.
- The generated token feeds the next iteration. Causal attention uses only the current and earlier positions.
- Example: “once upon a time there was” → “a little girl named lily”.

**Visual:** a large editable generation loop. Draw one physical decoder box with a “layer 0, then layer 1” label, rather than two boxes that imply two instantiated cores. Keep dimensions in a small strip. Use a different color for the five generated words.

**Speaking emphasis:** briefly connect to the shared transformer diagram already introduced with BERT. The block uses attention, residual additions, post-normalization and a ReLU FFN. Explain autoregression rather than repeating the entire transformer introduction. INT8 arithmetic and P=16 are implementation choices, separate from model dimensions.

**Evidence:** `../system_verilog/include/gpt_params.svh`; `../system_verilog/GPT_README.md`, sections 2–4; `../demo_transformer/waves/gpt_current/simulation.log`.

## G2 — KV cache: compute only the new token

**Main point:** earlier keys and values remain useful when the next token arrives.

**On slide**

- For token t, calculate its Q, K and V; append the new K/V; use the new query against the cached history.
- Prior token rows do not repeat their projections, FFN or normalization. Attention still consumes historical K/V.
- During prompt processing, skip the LM head until a next-token prediction is needed.
- Paired demo, six prompt tokens and five generated tokens: **529,795 → 44,885 cycles; 11.80× fewer cycles (91.5% reduction)**. Generated token IDs match in both modes.
- Visible qualification: the uncached implementation recomputes all **32 padded rows** each generation step.

**Visual:** left, repeated full-sequence processing across generation steps; right, a persistent K/V rectangle plus one highlighted new row. Below, one horizontal cycle comparison. Label the baseline explicitly in the chart.

**Speaking emphasis:** distinguish prompt processing from generation. This implementation processes prompt tokens sequentially to populate the cache. This result is specific to the tested uncached baseline; it is not a universal cache speedup. These cycle savings are not an extra multiplier on the cumulative optimization results.

**Evidence:** `../demo_transformer/waves/gpt_nokv/simulation.log`; `../demo_transformer/waves/gpt_current/simulation.log`; `../system_verilog/GPT_README.md`, sections 4–5.

## G3 — Write keys directly into the attention layout

**Main point:** caching saves computation, but the memory layout must also make incremental updates cheap.

**On slide**

- Attention reads transposed keys, Kᵀ. Previously: produce K → store K → copy/transpose into Kᵀ.
- Now: write each key directly into Kᵀ while projection proceeds.
- Per-lane write enables update only the new token's lane; older cached lanes retain their values. Layer-dependent offsets keep the two logical layers' caches separate.
- Matched historical revision: **52,087 → 46,647 cycles (−10.4%)** and **149.5 → 141.5 BRAM tiles**; checked outputs unchanged.

**Visual:** before/after data paths, with the temporary K RAM and transpose state crossed out in the before path. An enlarged packed Kᵀ word shows 16 token lanes, with exactly one highlighted write lane.

**Speaking emphasis:** Kᵀ remains stored; the temporary K copy and separate transpose pass disappear. New bytes are placed in their final layout during idle cycles between projection output groups. The matched experiment removes 5,440 whole-run cycles. Do not present this historical intermediate run as the current 44,887-cycle result.

**Evidence:** `../Transformer_Optimizations.md`, “T16: write K straight into KT”; `../system_verilog/rtl/attention_core.sv`; `../system_verilog/rtl/packed_row_ram_bwe.sv`.

## G4 — A small indexing change removed a large mux

**Main point:** expressing known address structure can substantially change the synthesized hardware.

**On slide**

- The LM head produces 512 scores in groups of 16 lanes.
- Before: a general bias address exposed a 512-way selection for every lane, followed by a serial maximum search.
- After: express the aligned group index, reducing each lane's bias selection to 32 entries; register the bias addition and use a pairwise argmax tree.
- Matched revision: **whole-GPT LUTs 227,109 → 128,129 (−43.6%)**; **+1 cycle per LM-head call**, or five cycles for five generated tokens.
- Preserve the lowest-index-wins tie rule; checked generated tokens remain identical.

**Visual:** sixteen lanes selecting from 512 entries versus sixteen lanes each selecting from 32 groups. Below, replace a serial comparison chain with a registered tree. Use the whole-top LUT reduction as the single large result.

**Speaking emphasis:** vocabulary and scores are unchanged. The optimization makes an existing alignment property explicit. This historical revision combined bias addressing and argmax changes; the measured saving is for that revision, not an isolated attribution to the address expression. This slide makes an area claim.

**Evidence:** `../system_verilog/TRANSFORMER_BENCHMARK.md`, “T8: LM-head bias read and registered argmax tree (GPT)”. Its hierarchy audit records LM-head LUTs 102,686 → 3,613; keep this detail in speaker notes or backup to avoid mixing whole-top and module counts on the slide.

## G5 — GPT results: correct tokens and routed timing

**Main point:** the optimized standalone GPT has checked output tokens and a completed implementation that meets the 100 MHz constraint.

**On slide: three compact evidence groups**

1. **RTL simulation:** generated IDs `9, 40, 53, 66, 26` match the integer reference for the example. Current full-top benchmark: **44,887 cycles** for six prompt plus five generated tokens; measured steady token spacing **5,519 cycles**.
2. **Cumulative synthesis results:** LUTs **284,092 → 70,126 (−75.3%)**; DSPs **2,176 → 320**. These include multiple optimizations, including shared hardware already discussed with BERT.
3. **Physical implementation:** at a 10 ns constraint, the same implementation run goes from **+4.992 ns post-synthesis WNS → +2.504 ns routed WNS**; hold slack **+0.005 ns**; **zero routing errors**. Shared LayerNorm is now the critical path.

Visible scope line: “Standalone GPT, P16, XCU250, Vivado 2022.1; out-of-context implementation; external I/O timing and board execution not validated.”

**Visual:** a checked token strip, a small resource table, and paired synthesis/routed slack bars. Keep all synthesis resource figures together; do not put routed LUTs into that before/after table.

**Speaking emphasis:** simulation checks tokens; implementation checks physical timing. The cycle count corresponds to about **0.449 ms at 100 MHz**, calculated from simulation rather than measured on a board. The two-cycle difference from G2 is a counter convention, not a performance change. The 10 ns target is the common comparison constraint; this run does not establish a maximum clock.

**Evidence:** `../system_verilog/TRANSFORMER_BENCHMARK.md`, current GPT row; `../system_verilog/GPT_PLACE_AND_ROUTE.md`, current design and same-run timing; `evidence_snapshot.json` for demo output tokens.

## Fit into the existing deck

- Keep the shared BERT/GPT architecture slide as a brief introduction; G1 concentrates on generation and the folded physical core.
- Put these five slides after the BERT optimization story. Move GPT's current shared KV-cache content into G2 and its result content into G5. Keep BERT's packed-X, shared-LayerNorm, and routed results in the BERT section; CLS-only optimization is reserved for questions rather than a main slide.
- The active deck now gives the combined transformer section 6:10; no separate GPT detail section follows it.
- Keep the current static, editable Beamer style. Use one main diagram and one numerical takeaway per optimization slide; source paths belong in notes.

## Backup material

- **Accuracy:** saved software pair gives 43.16% FP32 versus 38.18% INT8 next-token accuracy over 4,096 targets (−4.98 percentage points). Split provenance is not recorded. This is separate from token agreement with the integer RTL reference.
- **Tighter timing attempt:** the separate 6 ns implementation had −0.052 ns WNS and did not close at 166.7 MHz. The 10 ns run's inferred 133.4 MHz is not a proven frequency ceiling.
- **Routed resources:** 68,640 LUTs, 34,745 FFs, 102.5 BRAM tiles, 320 DSPs. These belong to the implementation run, distinct from the 70,126-LUT synthesis comparison.
- **Further sharing and memory changes:** refer to the existing BERT discussion for shared LayerNorm; use the optimization ledger for packed X RAM, direct attention-score delivery, and FFN parallelism if asked.
- Keep multi-copy throughput and vectorless power estimates out of the main GPT story; they are not measured board results.
