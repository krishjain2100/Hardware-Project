# Transformer speaking outline — slides 15–22

The transformer section is **6:10 (08:30–14:40)** within the 15-minute talk. This is a narrative organized by motivation; the optimization slides are not a chronological changelog. The timed script is also generated into `speaker_notes.md` from `content.md`.

| Slide | Time | Purpose |
|---|---:|---|
| 15. On to Transformers | 0:10 | Architecture → baseline bottlenecks and optimizations → results. |
| 16. Architecture recap | 1:05 | Explain the practical model scale, then give a brief architecture recap. |
| 17. 1 · Share hardware when jobs do not overlap | 0:50 | Use area evidence to motivate sharing non-overlapping work. |
| 18. 2 · Parallelize the dominant computation | 0:45 | Use simulation profiles to motivate FFN parallelism. |
| 19. 3 · Shorten the critical path | 0:45 | Use the critical path to motivate iterative division. |
| 20. 4 · Remove intermediate storage and copying | 0:45 | Remove storage and movement that do not add computation. |
| 21. 5 · Skip unnecessary work | 0:55 | Use output requirements and causal reuse to avoid unnecessary work. |
| 22. Cumulative results and routed checks | 0:55 | Separate cumulative savings from routed validation. |

## 15 — On to Transformers

**10 seconds · 08:30–08:40**

Now we move on to transformers: BERT and GPT. I will first recap the architecture, then explain what motivated our changes to the baseline, and finish with the measured results.

## 16 — Architecture recap

**65 seconds · 08:40–09:45**

We started with a compact BERT for SST-2 sentiment classification. The dimensions were a practical starting point, not the outcome of a size sweep: two layers, width 64 and four heads. SST-2 gives us a binary task while still exercising the encoder. The aim was correct RTL with manageable simulation and synthesis. We then used the same building blocks for a small GPT on TinyStories. As a quick recap: embeddings enter multi-head attention, then residual plus normalization, the feed-forward network, and another residual plus normalization. BERT uses bidirectional attention and a CLS classifier; GPT uses causal masking and a next-token head. One physical block runs the two logical layers with different weights. The RTL is modular, so adding decoder layers can reuse the existing attention, FFN and normalization blocks. We would still need to extend the layer controller, layer indexing and per-layer storage, then verify the deeper configuration.

## 17 — 1 · Share hardware when jobs do not overlap

**50 seconds · 09:45–10:35**

The LUT count was higher than we expected for a small model. The hierarchy report revealed three separate LayerNorm units; the accompanying netlist analysis also traced variance logic into the parent hierarchy. Together, normalization was a major area cost. But these units never needed to run together. We replaced them with one unit and selected the input and parameters for each of five calls. LUTs fell by 28 percent for BERT and 29 percent for GPT. Removing duplicated registers also cut FFs by 16.9 and 16.4 percent, respectively. The matched cycle counts were exactly unchanged. The report image is an earlier snapshot. In a larger design, the same principle applies within a group of non-overlapping calls, rather than necessarily sharing globally.

## 18 — 2 · Parallelize the dominant computation

**45 seconds · 10:35–11:20**

Area was only one bottleneck. In the simulation waveforms, the FFN occupied long stretches of execution; the measured profile put it at 69 percent of BERT cycles and 57 percent of GPT cycles. That motivated spending a little more hardware there. As discussed in the CNN section, K_PAR processes multiple terms of a dot product in parallel. We brought that same idea into the transformer FFN: with K_PAR equal to two, each output lane accumulates two products per cycle. One packed activation read and two weight-memory ports feed the calculation. Complete-run cycles fall by 34.5 and 28.2 percent, for about 1.5 percent more LUTs and 0.6 percent more FFs. BRAM and DSP counts stay unchanged, and checked outputs match.

## 19 — 3 · Shorten the critical path

**45 seconds · 11:20–12:05**

Cycle profiling tells us where execution time goes; timing reports tell us what limits the clock. Here the softmax divide was the longest path. We kept the integer calculation exact but reused a shorter divider stage across four cycles. The same division work is spread across clock edges, so less logic must settle within one cycle. The estimated critical period falls from 16.074 to 7.537 ns, while the complete BERT run gains only 99 cycles. Retaining intermediate divider state raises FF usage by 6.6 percent. At a fixed clock this improves timing closure, not cycle count.

## 20 — 4 · Remove intermediate storage and copying

**45 seconds · 12:05–12:50**

Next we looked at movement that did no useful computation. Matmul wrote scores into RAM, then reread them for softmax. Direct delivery removes that intermediate store: softmax starts when the row is complete, and can overlap the next row’s score computation. This saves 18 BRAM tiles per model, plus 603 BERT cycles and 140 GPT cycles in the matched comparison. Direct K-transpose writes and shared packed activations apply the same idea elsewhere. The tradeoff is tighter producer-consumer coordination. These figures come from separate matched comparisons.

## 21 — 5 · Skip unnecessary work

**55 seconds · 12:50–13:45**

The last category uses what each model actually consumes. BERT’s classifier needs only CLS, so we compute only the final layer’s CLS output. Earlier layers still process every token, and final-layer keys and values retain the full context. The paired demo saves 44 percent of cycles with matching logits. GPT uses causal attention, so previous tokens’ keys and values remain reusable when a new token arrives. We cache them and compute the new row. Our demo saves 91.5 percent, but its uncached baseline recomputes all 32 padded rows each step. That percentage belongs to this comparison; it is not an additional gain to multiply into the final results.

## 22 — Cumulative results and routed checks

**55 seconds · 13:45–14:40**

Finally, the cumulative comparison shows 40.4 percent fewer BERT cycles and 38.0 percent fewer GPT cycles, alongside the resource reductions in the table. FFs also fall by 37.7 percent for BERT and 33.0 percent for GPT. The post-synthesis resource budget projects up to 23 BERT copies or 24 GPT copies on the XCU250, each model alone. That is a resource ceiling before integration overhead, not a verified multi-copy implementation. We used 100 MHz as a common benchmark target across models and revisions. Our objective was to reduce resources and execution cycles while meeting that timing constraint. Separate routed checks pass setup and hold, with about plus 2.5 ns setup slack and no routing errors. Shared LayerNorm now limits timing. This is not the maximum clock: a separate GPT run targeting 6 ns reached a 6.052 ns timing estimate, missing by 0.052 ns. These are implementation results, not measured board throughput.

## Rehearsal guidance and questions to prepare

**How to explain the small dimensions.** Say “a practical starting configuration for an end-to-end RTL implementation.” The choice was not established by a model-size sweep, so do not imply that two layers or width 64 is optimal. BERT is an encoder; GPT is a decoder. Describe the goal as manageable simulation, synthesis and implementation turnaround, rather than a long decoder chain “loading into Vivado.” Logical depth and physical replication are different: this design reuses a physical block across layers, so adding layers does not automatically duplicate all arithmetic hardware. It still increases work and model storage.

**Can we add more decoder layers easily?** The computation modules can be reused, which avoids redesigning attention, FFN and normalization. However, the current GPT top explicitly schedules `S_DEC_L0` and `S_DEC_L1`, and layer IDs are one bit through the block interfaces. More than two layers needs generalized scheduling, wider layer indexing, suitable per-layer weight and KV-cache storage/addressing, matching exported weights and regression checks. Say “the modular RTL makes extension easier,” rather than “changing NUM_LAYERS is enough” or claiming deeper configurations have already been verified. [GPT top](../system_verilog/rtl/gpt_decoder_top.sv), [transformer block](../system_verilog/rtl/transformer_block.sv)

**Why SST-2 rather than SST-1?** SST-2 provides positive/negative classification; SST-1 is the five-class sentiment task, including neutral and sentiment intensity. Binary classification is a simpler training/evaluation target for this compact hardware demonstrator while retaining attention, FFN and normalization. Do not claim that going from five classes to two materially shrinks the transformer body: it chiefly changes the task and final classification head. This is a defensible explanation of the scope, not a recorded experiment comparing the two datasets. [Stanford dataset documentation](https://github.com/stanfordnlp/sentiment-treebank) distinguishes the binary and five-class labels.

**How to recap the diagram.** Say “As a quick recap” and trace one path with the pointer: embeddings → attention → residual/normalization → FFN → residual/normalization. Spend roughly 15 seconds on that path, then point out the useful differences: bidirectional versus causal attention, and CLS classification versus next-token prediction. State that the bracket means two logical layers, with one physical block reused and different weights selected. “Shared logical block structure” means the models use these common ingredients; it does not mean the unified wrapper shares one physical engine between BERT and GPT. This diagram describes our implemented compact variants, not every normalization arrangement used by published BERT/GPT models.

**How general are the optimization principles?** The first four principles are common to both workloads; the fifth has model-specific conditions. Prefer “we organized the changes around reusable hardware principles” to claiming that grouping the slides itself prevents overfitting. The examples are measured on our compact models. Larger models still require checking memory bandwidth, scheduling, timing and concurrency; the same percentages are not guaranteed.

**What did the LayerNorm report establish?** The displayed image establishes three separate instances in an earlier BERT snapshot. T15's accompanying netlist analysis found additional variance logic attributed to the parent hierarchy and estimated normalization at about 47% of that design while active for about 3% of cycles. Do not attribute that full estimate to the screenshot alone, or describe LayerNorm as the sole source of all baseline LUTs. The screenshot's top total was 111,310 LUTs; the matched table starts at 109,922. The documented sharing comparison is exactly cycle-identical: BERT 64,060 and GPT 52,087. In a larger architecture, share among a subset of calls that do not overlap; sharing across simultaneously active layers could add stalls. [T15 evidence](../Transformer_Optimizations.md#t15-one-shared-layernorm)

**How to introduce FFN profiling.** “The waveforms showed long FFN intervals, so we quantified where the cycles went.” The 69%/57% values are the recorded pre-T13 profile, not a new measurement from the current waveform screenshot. Current demo traces provide a visual explanation of execution, but have different scopes and revisions. K_PAR changes terms per output lane; P changes concurrent output lanes. Two BRAM reads supply two weight rows. Higher K_PAR would require memory reorganization or additional bandwidth, not just a constant change in the current FFN interface. [T13 comparison](../Transformer_Optimizations.md#t13-two-way-ffn-reduction-k_par--2)

**Why can the divider help so much?** The same arithmetic is spread across cycles, shortening the path that limits the whole clock. The four-cycle milestone adds only 99 full-run cycles. At a fixed 100 MHz this is a timing-closure improvement, not a cycle reduction; a faster clock would need its own timing validation. A fully pipelined divider could accept independent operations more often, but needs additional physical stages and enough work to keep them occupied. The four-cycle intermediate route had +0.982 ns BERT / +1.726 ns GPT slack, distinct from final results.

**What is the direct-delivery tradeoff?** The intermediate score RAM supplied scheduling flexibility. Direct delivery needs explicit producer/consumer coordination. Softmax still waits for a complete row and uses input buffering. The current RTL overlaps softmax for one row with matmul for the next and stalls the final group when necessary. The last row remains a drain cost, and single-query cached decode does not have a following query row to overlap. Direct K-transpose writes and packed X remove separate copies. [Current control](../system_verilog/rtl/attention_core.sv)

**Why is model-specific skipping valid?** BERT skips unused outputs only in the final layer: intermediate layers still need all token representations, and CLS still attends to every token's final-layer K/V. GPT's causal attention allows old K/V to remain valid as new tokens arrive; retaining the cache also costs memory. The 91.5% reduction is specifically against our all-32-padded-rows recomputation baseline, not a universal KV-cache speedup. BERT's comparison uses separate builds; GPT's paired demo selects its cache mode. Both compare checked outputs, not exhaustive correctness.

**What must accompany the final results?** State the workloads, compare baseline and final values within the same measurement convention, and distinguish post-synthesis resources from separate routed checks. The four common categories do not exhaust the cumulative revision history, and their matched percentage gains should not be added or multiplied. The cumulative GPT baseline already uses caching. Demo counts 58,147 / 44,885 differ by two cycles from full-top counts 58,149 / 44,887 because of counter conventions. Positive hold slack means data remains stable long enough after the capturing edge; the reported margins are +0.009 ns BERT / +0.005 ns GPT. The separate 6 ns GPT run reached 6.052 ns and missed by 0.052 ns; it is not timing closure at 166.7 MHz. These reports establish neither measured board throughput nor energy savings. [Final timing evidence](../system_verilog/GPT_PLACE_AND_ROUTE.md#6-ns-target)

**Closing transition.** “Across all five workloads, the method stayed the same: check correctness, identify the measured bottleneck, change the hardware, and recheck.” Then hand over to slide 23.

**LUTs versus FFs.** LUTs implement combinational logic; flip-flops store bits across clock edges. The final post-synthesis FF reductions are BERT 52,395 → 32,658 (37.7%) and GPT 51,828 → 34,745 (33.0%). The sharing comparison reduces FFs by 16.9% / 16.4%; FFN K_PAR=2 adds about 0.6% in both models. The divider slide compares the same BERT revisions as its timing and cycles: 43,468 → 46,354 FFs (+6.6%), paying for retained intermediate state. These local changes are separate comparisons, not additive percentages. [Matched and cumulative tables](../Transformer_Optimizations.md)
