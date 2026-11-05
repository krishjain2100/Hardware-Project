# Transformer speaking outline — slides 15–21

This cue sheet covers only the transformer portion: **6:10, from 08:30 to 14:40**. The full 15-minute script and exact windows are generated from `content.md` into `speaker_notes.md`.

| Slide | Time | Speaking cue |
|---|---:|---|
| 15. BERT and GPT | 0:40 | Both are compact, two-layer transformer models with one physical block reused across logical layers. BERT is bidirectional for SST-2 sentiment; GPT is causal for TinyStories generation. The objective is correct synthesizable RTL, not best inference accuracy. Introduce the following slides as selected examples grouped by design principle, not implementation order. |
| 16. Shared LayerNorm | 0:50 | Five non-overlapping calls across embedding and two layers share one physical LayerNorm unit—the same arithmetic circuits and registers, with selected inputs and parameters. Matched LUTs fall 28.0% for BERT and 29.0% for GPT with unchanged cycles. The image is an earlier hierarchy snapshot, not the matched before row. |
| 17. FFN parallelism | 0:50 | Profiling found 69% of BERT cycles and 57% of GPT cycles in the FFN. Two adjacent terms per cycle through one packed activation read and dual-port weights reduce BERT cycles 97,848 → 64,060 and GPT cycles 72,527 → 52,087 for about 1.5% more LUTs. |
| 18. Iterative divider | 0:50 | One-cycle softmax division limited timing. A four-cycle restoring divider lowers the post-synthesis BERT critical period 16.07 → 7.54 ns for +99 complete-run cycles. The final design later uses eight divider cycles. Keep routed validation for the combined results slide. |
| 19. Remove copies | 0:50 | Direct score delivery removes the score RAM and reread: −18 BRAM per model and −603 BERT cycles in its matched revision. Direct Kᵀ writes and packed X RAM are supporting separate examples; FlightLLM motivates locality, not our numerical gains. |
| 20. CLS-only and KV cache | 1:10 | BERT computes only the final CLS output, keeping every token's K/V and a full earlier layer: 103,903 → 58,147 cycles (−44.0%). GPT computes the new row and reuses cached K/V: 529,795 → 44,885 (−91.5%). Explicitly label GPT's baseline as all 32 padded rows recomputed per step. Checked outputs match in both pairs. |
| 21. Combined results | 1:00 | Cumulative BERT/GPT cycles: 97,622 → 58,149 / 72,390 → 44,887. LUTs: 187,618 → 73,334 / 284,092 → 70,126. DSPs: 2,176 → 512 / 2,176 → 320. BRAM tiles: 178 → 116 / 164.5 → 102.5. Separate routed runs both meet 100 MHz at +2.516 / +2.504 ns setup slack, with positive hold and no routing errors. Shared LayerNorm now limits timing. |

The hardware objective is **resource-constrained inference throughput with exact RTL outputs and timing closure**. Area limits feasible parallel hardware; cycles and achievable clock govern each copy's rate. No board throughput, energy saving, or maximum clock is established by these reports. The 10 ns constraint is a common comparison reference, not a standard or board measurement.

The slide 16 image is a rendered excerpt from `../benchmark_results/transformers_20261031_current/bert/utilization_hierarchical.rpt`, not the matched before/after sharing result. The FlightLLM line on slide 19 is quoted from [Zeng et al., *FlightLLM*, introduction and §4.1](https://arxiv.org/html/2401.03868v2); our packed X RAM reduces on-chip copies in a much smaller design.

The GPT KV result compares a cached mode against this project's 32-padded-row recomputation mode. Its 44,885-cycle demo and the 44,887-cycle current full-top benchmark differ by counter convention. The direct Kᵀ saving mentioned on slide 19 is a historical matched revision; the final LUT and cycle changes are cumulative. The GPT route values are from one implementation run and must not be paired with separate in-context synthesis timing. For the tighter-clock question, a separate 6 ns GPT attempt missed timing by 0.052 ns.

BERT CLS-only is a build-time comparison, not a runtime switch. The paired demo counters are two cycles below the full-top benchmarks for both models. Neither paired reduction is an extra multiplier on the cumulative table; the GPT cumulative baseline already uses a cache.

If asked about the intermediate four-cycle divider: its separate routed runs met the 10 ns constraint at +0.982 ns BERT / +1.726 ns GPT. Those values stay in the notes; slide 21 is the main presentation of final routed timing.
