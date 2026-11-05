# COL8085 presentation — draft 4

Start with **[slides.pdf](slides.pdf)**. It contains **22 main slides for a 15-minute talk**, followed by five backup slides. All pages are static and self-contained; no PDF animation support is required.

## Files to review and edit

| File | Purpose |
|---|---|
| [content.md](content.md) | Slide-by-slide content, visual intent, timed speaker notes, and source paths |
| [slides.tex](slides.tex) | Editable Beamer layout, vector diagrams, tables, and charts |
| [speaker_notes.md](speaker_notes.md) | Rehearsal script with a timing table; generated from `content.md` |
| [talk_track.md](talk_track.md) | Transformer-only speaking outline for slides 17–21 |
| [slides_with_notes.pdf](slides_with_notes.pdf) | Each slide followed by its speaker-note page |
| [notes.tex](notes.tex) | Beamer notes generated from the Markdown |
| [evidence_snapshot.json](evidence_snapshot.json) | Small snapshot of numerical evidence, with original paths and hashes |
| [build.sh](build.sh) | Rebuild notes and both PDFs |
| [preview.png](preview.png) | Overview of the slide designs |

The `.tex` source is fully editable. The PDF is the presentation output, not the authoring format. This is a Beamer deck rather than a PowerPoint `.pptx` file, as confirmed in the request.

## Design and pacing

- 16:9, DejaVu Serif typography, warm white background, dark text, teal highlights, amber for measured costs.
- Static diagrams and chart pairs. No animation or duplicate overlay pages.
- 22 main slides total exactly 900 seconds. The timed script is generated from `content.md`; rehearse once and shorten explanations if pointing at diagrams needs more time.
- Appendix is outside the 15 minutes. No live-demo time or separate Q&A time is included.
- Names are not invented. Add the presenting team's names to the title slide when ready.

## Editing and rebuilding

Use Tectonic, or XeLaTeX with Beamer, TikZ, fontspec, booktabs, and DejaVu Serif / DejaVu Sans Mono fonts installed:

```bash
bash presentation/build.sh
```

To regenerate notes alone, without a TeX installation:

```bash
python3 presentation/prepare_notes.py
```

To build manually from `presentation/`:

```bash
tectonic --keep-logs slides.tex
tectonic --keep-logs slides_with_notes.tex
```

The current workspace build uses a portable Tectonic under `/tmp/hardware-presentation-tools/`; this temporary compiler is not part of the deliverable. Its cache is also under `/tmp`. A first build on another machine may download TeX packages. No training or synthesis dependencies are required to build the presentation.

For Overleaf, upload the `.tex` files, select XeLaTeX, and set `slides.tex` or `slides_with_notes.tex` as the main document. If DejaVu fonts are unavailable there, replace the font names in `slides.tex` with available fonts such as TeX Gyre Pagella and TeX Gyre Cursor.

**Content synchronization:** edit `content.md` for wording and notes, and update visible wording / diagrams in `slides.tex`. `prepare_notes.py` updates the notes automatically but deliberately does not generate the designed slide bodies. `speaker_notes.md` and `notes.tex` are generated outputs; edit their source notes in `content.md`.

## Evidence choices and important distinctions

This draft consolidates existing project evidence; it does not rerun training, RTL simulations, synthesis, or place-and-route.

1. **LeNet has two different accuracy records.** The paired software experiment is 98.88% FP32 / 98.87% INT8 on 10,000 MNIST test samples. Its script explicitly states that it uses no HDL memories. The deployed integer checkpoint's separate accuracy is 96.98%. The paired result is not assigned to the deployed hardware checkpoint.
2. **BERT's paired software result** is 77.87% / 78.56% on 872 SST-2 dev samples. Older documentation also reports a different best validation accuracy of 79.47%. The slide uses the saved paired evaluation, not a blend of runs. Checkpoint-to-submission-ROM identity is not established by the paired metrics alone.
3. **GPT's paired result** is next-token accuracy, 43.16% / 38.18% over 4,096 targets. The saved metadata does not identify a held-out corpus split. The evaluator applies log-softmax to raw integer LM-head logits without restoring their scale; its INT8 perplexity overflows. The deck therefore does not present its perplexity as a meaningful calibrated comparison. Resolving this requires a separate evaluation task.
4. **Audio's 91.74% reference is fake-quantized**, not pure FP32. Its integer export achieves 91.27% over 3,209 test clips. The active model is DS-CNN-S / Speech Commands V1, not the retired two-convolution AudioCNN.
5. **Current audio performance:** 50,161 first cycles / 22,161 later-gap cycles for the registered-MAC P8/K16 revision. The older 41,159 / 18,159 values are used only for the explicitly labelled MAC tradeoff. FPGA resource and timing results for this current revision remain unmeasured.
6. **Cycle counter conventions differ.** Submission LeNet first latency is 9,149 cycles; the development benchmark reports 9,148. The transformer demo reports BERT/GPT 58,147 / 44,885, whereas the full-top benchmark uses 58,149 / 44,887. Each slide names its own measurement context; these small differences are not performance improvements.
7. **Ablations and cumulative comparisons are different.** The 91.5% GPT cache cycle reduction is against a demo that recomputes all 32 padded rows each step. It is not a generic KV-cache speedup, nor an additional multiplier to apply to the baseline→current synthesis comparison. That baseline already includes cache / CLS optimizations.
8. **Synthesis and routing stay separate.** Slide 21's cumulative resource/cycle table uses the standalone post-synthesis benchmark. Its setup-slack chart uses each *implementation run's own* synthesis step and final routed result (BERT +4.619 → +2.516 ns; GPT +4.992 → +2.504 ns at 10 ns). Do not pair the separate in-context synthesis WNS (+4.482/+4.855 ns) with the routed figures as if they were the same run. The routed critical paths are in shared LayerNorm, with substantial interconnect delay. There is no measured board execution or board-power claim. Resource-feasible replication is only an arithmetic bound; the rejected systolic experiment's aggregate-throughput comparison is labelled projected.
   The 10 ns (100 MHz) clock is a shared comparison constraint, with no documented claim that it is a standard or required board clock. The routed BERT/GPT path periods in these runs are 7.484/7.496 ns; a separate GPT run at a 6 ns constraint reached 6.052 ns but missed timing. Thus the 10 ns run's inferred rate is not the design's proven clock ceiling.
9. **Unified does not mean one shared physical array.** The wrapper instantiates five accelerators. Source modules are reused, while some units are physically shared within an engine (for example LayerNorm across passes).
10. **MLP accuracy remains unavailable.** Synthetic arithmetic checks and a model architecture do not establish FashionMNIST accuracy. The deck intentionally supplies no invented percentage.

Exact source paths appear under every slide in `content.md`. Many raw training / simulation artifacts are ignored by Git, so the compact evidence snapshot preserves the key inspected metrics and demo counts for review. The source hashes identify what was read, not a newly executed experiment.

## Current structure

- Slide 1 lists all five models and their datasets.
- Slides 4–13 cover the LeNet narrative: model/accuracy, three stages, overlap, the matrix-level reason for K_PAR, BRAM/LUT throughput, line buffers, K_PAR tuning, layer-specific output lanes, rejected systolic/sparse experiments, and optimization milestones.
- Slides 14–16 explain the paper-defined audio model, depthwise/pointwise parameter savings, and MAC sharing within independent pipeline engines.
- The main talk is 22 slides / 900 seconds: 1:40 opening and quantization, 7:40 LeNet and matmul, 2:40 audio, 2:40 transformers, 0:20 closing. Five appendix slides contain the all-model accuracy table, interface, evaluation details, evidence distinctions, and source guide.
- Local ZIP archives preserve earlier drafts; the repository tracks the editable current source and PDFs directly.

## Additional evidence choices in revision 2

- LeNet Stage 2's approximately 4,111-cycle data-ready service time is derived from the documented row-chunk schedule and pooling drain. Its measured 1,368-cycle residual is only the part after Stage 1 completes. The first-image exclusive accounting totals 9,148 cycles; do not add overlapping full busy durations.
- The three-stage rationale compares the 3,600-cycle tail against the 4,175-cycle front stage. This is a balance argument for the selected architecture, not an exhaustive partition experiment.
- The prominent 59,510 → 15,033-cycle P8 comparison is an earlier full-image simulation, before line buffers and the three-stage layer pipeline: K_PAR=1 versus K_PAR=5 with the same counter-based addressing in both runs. The counter-only revision had no cycle gain. K_PAR=5 uses a registered internal sum tree, which is distinct from the later layer pipeline. The 3.96× speedup is not the final 5/8/3 stream's throughput improvement.
- The line-buffer slide's 22,240 → 374 packed-read count (≈59×) is a historical P8/K5 access-schedule comparison, not a cycle or energy measurement.
- The layer-local width slide shows Conv1 8→6 and FC2 8→5 physical lanes at P8, with output-group counts unchanged at one and two. Fused pooling and lane widths were benchmarked together, so their combined synthesis savings are not attributed to lane widths alone.
- The memory-policy table is a historical matched synthetic-fixture comparison with unchanged 4,176-cycle result spacing. Whole-chip throughput means resource-feasible replicas × clock / interval. These are arithmetic bounds without routed distribution/collection infrastructure.
- The milestone table preserves the actual recorded order. It includes earlier synthetic-fixture runs and a final trained-ROM row, so it is not a controlled cumulative ablation and does not assert cross-fixture area reductions.
- The sparse scheduler only skipped all-zero chunks and produced no net cycle saving in its random two-image fixture. There is no trained sparse-model speedup or sparse synthesis comparison to report.
- Audio parameter savings are calculated for a 3×3, 64-input, 64-output block, excluding biases/normalization: 36,864 dense versus 4,672 depthwise-plus-pointwise weights. The 7.89× ratio is not a measured RTL speedup.
- Audio has three physical MAC banks, reused across sequential layers within their own engine. Pooling has separate summation logic. Reusing LeNet's registered MAC source adds drain cycles versus the earlier combinational audio MAC; matching area/timing benefits remain unmeasured.
- The paper reference is [Zhang et al., *Hello Edge: Keyword Spotting on Microcontrollers*](https://arxiv.org/abs/1711.07128), first submitted 2017, revised 2018. Section 3.5 and Table 7 were inspected for the factorization and model specification. Its MCU results are not FPGA results for this project.

## Revision 3

- Removed source footers, course/section footers and all visible slide counters. Markdown Evidence sections retain provenance.
- Replaced LeNet and DS-CNN-S flowcharts with editable TikZ feature-map stacks, input illustrations and dense-layer neurons; depthwise/pointwise operations now have channel diagrams.
- Simplified early Conv2 overlap to “start when enough pooled data is ready,” without the first-window word count.
- Explained BRAM width fragmentation and the combination of LUT mapping, packed slots, and reduced Conv3 K_PAR. Narrower storage cannot supply the same wide read for free.
- Added projected whole-chip throughput and each revision's estimated clock to the LeNet milestone table. Rates are resource bounds, not measured board rates. Historical serial rows use cycles/image, while the early pipeline row uses pair spacing as a proxy. Earlier synthetic versus current trained fixtures remain labelled.

## Revision 4

- Replaced the LeNet optimization journey table with aligned throughput bars and a BRAM line graph, with numeric labels for all six milestones. The complete supporting table remains in `content.md`.
- Removed the fixed 100 MHz throughput line from that slide and its speaker notes. Each bar retains the revision-specific estimated-clock projection.
- Main talk timing remains 900 seconds.

## Transformer model overview

- Slide 17 introduces the BERT and GPT datasets, context, vocabulary, layer counts, hidden width, attention heads, FFN width and output heads.
- The shared block diagram follows the repository implementation: embedding LayerNorm, self-attention, residual/LayerNorm, ReLU FFN, residual/LayerNorm. BERT uses bidirectional attention; GPT uses causal attention.
- Slide 18 shows how BERT's critical path moved across historical synthesis revisions, emphasizing the measured iterative-divider timing tradeoff. Slide 19 explains and highlights the three LayerNorm rows in an earlier Vivado hierarchy report, then shows the matched sharing result. Slide 20 shows the CLS/KV ablations and the related FlightLLM quote. Slide 21 frames the objective as higher resource-constrained throughput before showing cumulative results and place-and-route validation; the closing is slide 22. Transformer timings are 40 / 35 / 35 / 25 / 25 seconds, preserving the 900-second talk.

## BERT architecture and evidence

- Slide 17 compares BERT and GPT. Slide 18 follows the historical BERT Vivado timing bottleneck from a serial softmax maximum through the classifier sum and divider to positive post-synthesis slack. The visible local step is the iterative divider: +66 BERT cycles for +6.30 ns setup slack and −12% LUTs. These milestones are cumulative, with other edits between them; they are not isolated ablations or the present routed result. Slide 19 now focuses only on sharing three sequential LayerNorm jobs; no FFN `K_PAR=2` discussion remains in the transformer talk. The smaller divider-width and packed-X results remain in the optimization ledger, outside the short talk.
- Slide 19 includes a rendered, highlighted excerpt of the three LayerNorm-related rows in the locally archived Vivado post-synthesis hierarchy report at `benchmark_results/transformers_20261031_current/bert/utilization_hierarchical.rpt`. The report header records its original synthesis run on the Vivado server; `Transformer_Optimizations.md` documents the SSH workflow and copying reports back. The image is `assets/bert_layernorm_report_excerpt.png`, regenerated with `python3 presentation/render_layernorm_report.py` when Pillow is available. It is **not** a literal Vivado GUI screenshot or the before row of the adjacent comparison. The earlier report's 111,310-LUT total is deliberately excluded from the image; the approximately 47% attribution comes from a separate netlist audit documented in `Transformer_Optimizations.md`.
- A read-only SSH check on 2026-11-05 confirmed that this archived hierarchy report is byte-for-byte identical to the original file on the Vivado server (SHA-256 `df6a742a9dad68fe50b81f0c1fbe454b408aa60b8c69ff6923ae2bd13e63ce57`). This check validates the pictured report's provenance; the adjacent comparison figures come from the separate optimization ledger.
- The LayerNorm card is transcribed from adjacent historical rows in `Transformer_Optimizations.md`. Numerous earlier and smaller changes are outside that pair. Do not sum local steps or treat it as an independently isolated portion of baseline-to-current improvement. Internal revision IDs stay in the evidence record, not visible slides.
- The FlightLLM quote is now on slide 20 with GPT caching. It is from [Zeng et al., *FlightLLM*, §4.1](https://arxiv.org/pdf/2401.03868). FlightLLM addresses off-chip access in large-model decode; our GPT cache avoids recomputing prior K/V. The paper is a related design principle, not evidence for our measured gains.
