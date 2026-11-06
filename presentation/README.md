# COL861 presentation: NPU Hardware Accelerator

Start with **[slides.pdf](slides.pdf)**. Content slides throughout the deck use progressive reveals; title and section-divider slides remain single views. Each reveal is a separate PDF page, so ordinary PDF viewers work without animation support. The live preview groups these pages under their original slide number and shows the current reveal step.

In the live preview, press **Right Arrow / Space** or click the slide to reveal the next part; **Left Arrow** goes back one step. The slide-number field jumps to the first step of a slide. Two-column slides introduce the left column before the right; stacked layouts introduce the main diagram before the supporting table or chart. Substantial lower evidence can have a third step. Footers and brief takeaways appear with the related content, never as a separate step. Already visible content stays in place.

Order: intro (1), workloads (2), INT8 and `post_proc` (3–4), shared matmul engine (5), MLP (6–7), LeNet (8–15), audio (16–18), LayerNorm (19), softmax (20–21), transformers (22–29), unified top (30), contributions (31). Slide numbers mentioned further below are from draft 4.

Build on Windows (MiKTeX): `python prepare_notes.py`, then run `xelatex slides.tex` and `xelatex slides_with_notes.tex` twice each. `local_fonts.tex` points the DejaVu fonts at MiKTeX's `dejavu` package.

## Files to review and edit

| File | Purpose |
|---|---|
| [content.md](content.md) | Slide-by-slide content, visual intent, timed speaker notes, and source paths |
| [slides.tex](slides.tex) | Editable Beamer layout, vector diagrams, tables, and charts |
| [gpt_slides.tex](gpt_slides.tex) | Retained source for three removed GPT detail slides; excluded from the deck |
| [speaker_notes.md](speaker_notes.md) | Rehearsal script with a timing table; generated from `content.md` |
| [talk_track.md](talk_track.md) | Transformer-only speaking outline for slides 15–22 |
| [slides_with_notes.pdf](slides_with_notes.pdf) | Each slide followed by its speaker-note page |
| [notes.tex](notes.tex) | Beamer notes generated from the Markdown |
| [evidence_snapshot.json](evidence_snapshot.json) | Small snapshot of numerical evidence, with original paths and hashes |
| [build.sh](build.sh) | Rebuild notes and both PDFs |
| [preview.png](preview.png) | Overview of the slide designs |

The `.tex` source is fully editable. The PDF is the presentation output, not the authoring format. This is a Beamer deck rather than a PowerPoint `.pptx` file, as confirmed in the request.

The transformer section now runs from slides 15–22: roadmap, architecture, four common optimization categories, model-specific work reduction, and results. Architecture leads directly into the numbered optimization slides. Revised speaking notes retain 6:10 for transformers and 15:00 overall. Earlier revision notes below use their original slide numbering.

## Design and pacing

- 16:9, DejaVu Serif typography, warm white background, dark text, teal highlights, amber for measured costs.
- Static diagrams and chart pairs. No animation or duplicate overlay pages.
- 32 main slides total 1,390 seconds (23:10). The timed script is generated from `content.md`; rehearse once and adjust delivery if pointing at diagrams needs more time.
- Appendix is outside the 15 minutes. No live-demo time or separate Q&A time is included.
- Names are not invented. Add the presenting team's names to the title slide when ready.

## Editing and rebuilding

For an automatically refreshing browser preview on macOS:

```bash
python3 presentation/preview.py
```

Open <http://127.0.0.1:8765>. Use the arrow keys or slide number to navigate.
Saving the presentation sources or assets rebuilds both PDFs and refreshes the
current slide. Failed builds keep the last successful preview visible and expose
a build-log link. Stop with Ctrl+C; use `--port 8766` if the default port is busy.
The preview uses Python, Swift/PDFKit (from Apple's developer tools), and the TeX
compiler below. Generated preview files live in ignored `.preview/`. When
Matplotlib is installed, its bundled DejaVu fonts are used without installing
system fonts; otherwise the fonts must already be installed.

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
3. **GPT's paired result** is next-token accuracy, 43.16% / 38.18% over 4,096 targets. The saved metadata does not identify a held-out corpus split. The evaluator does not restore the raw integer LM-head logits to their proper scale; its INT8 perplexity overflows. The deck therefore does not present its perplexity as a meaningful calibrated comparison. Resolving this requires a separate evaluation task.
4. **Audio's 91.74% reference is fake-quantized**, not pure FP32. Its integer export achieves 91.27% over 3,209 test clips. The active model is DS-CNN-S / Speech Commands V1, not the retired two-convolution AudioCNN.
5. **Current audio performance:** 50,161 first cycles / 22,161 later-gap cycles for the registered-MAC P8/K16 revision. The older 41,159 / 18,159 values are used only for the explicitly labelled MAC tradeoff. FPGA resource and timing results for this current revision remain unmeasured.
6. **Cycle counter conventions differ.** Submission LeNet first latency is 9,149 cycles; the development benchmark reports 9,148. The transformer demo reports BERT/GPT 58,147 / 44,885, whereas the full-top benchmark uses 58,149 / 44,887. Each slide names its own measurement context; these small differences are not performance improvements.
7. **Ablations and cumulative comparisons are different.** The 91.5% GPT cache cycle reduction on slide 20 is against a demo that recomputes all 32 padded rows each step. It is not a generic KV-cache speedup, nor an additional multiplier to apply to the baseline→current synthesis comparison. The direct-Kᵀ and LM-head figures are separate historical matched revisions.
8. **Synthesis and routing stay separate.** Slide 21 shows cumulative resource/cycle comparisons from standalone post-synthesis benchmarks, and separate routed timing checks (BERT +2.516 ns; GPT +2.504 ns at 10 ns). Do not pair separate in-context synthesis WNS (+4.482/+4.855 ns) with the routed figures as if they were the same run. The routed critical paths are in shared LayerNorm, with substantial interconnect delay. There is no measured board execution or board-power claim. Resource-feasible replication is only an arithmetic bound; the rejected systolic experiment's aggregate-throughput comparison is labelled projected.
   The 10 ns (100 MHz) clock is a shared comparison constraint, with no documented claim that it is a standard or required board clock. The routed BERT/GPT path periods in these runs are 7.484/7.496 ns; a separate GPT run at a 6 ns constraint reached 6.052 ns but missed timing. Thus the 10 ns run's inferred rate is not the design's proven clock ceiling.
9. **Unified does not mean one shared physical array.** The wrapper instantiates five accelerators. Source modules are reused, while some units are physically shared within an engine (for example LayerNorm across passes).
10. **MLP accuracy remains unavailable.** Synthetic arithmetic checks and a model architecture do not establish FashionMNIST accuracy. The deck intentionally supplies no invented percentage.

Exact source paths appear under every slide in `content.md`. Many raw training / simulation artifacts are ignored by Git, so the compact evidence snapshot preserves the key inspected metrics and demo counts for review. The source hashes identify what was read, not a newly executed experiment.

## Current structure

- Slide 1 lists all five models and their datasets.
- Slides 4–12 cover the LeNet narrative: model/accuracy, a combined pipeline-and-overlap slide, line buffers, BRAM/data locality, the matrix-level reason for K_PAR, K_PAR tuning, layer-specific output lanes, rejected systolic/sparse experiments, and optimization milestones.
- Slides 13–15 explain the paper-defined audio model, depthwise/pointwise parameter savings, and MAC sharing within independent pipeline engines.
- The main talk is 22 slides / 900 seconds: 1:10 opening and quantization, 5:40 LeNet and matmul, 1:40 audio, 6:10 transformer architecture/shared changes/combined results, and 0:20 closing. Five appendix slides contain the all-model accuracy table, interface, evaluation details, evidence distinctions, and source guide.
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

## LeNet visual refresh

Slides 4–12 use the transformer section as the design reference: consistent 8.3 pt body text, compact comparison tables, editable diagrams and restrained metrics. Quantization stays centered; pipeline buffers and both Stage 2 counts remain; the line-buffer workflow and small 59× comparison are preserved. The BRAM strip contains only tile counts. K_PAR now uses a per-layer table and reduction diagram with a separate historical cycle table; rejected ideas have small diagrams and aligned outcomes. Lane diagrams and journey graphs retain their data. Content and the 15-minute timing are unchanged.

## Transformer section in the main talk

- Slides 17–20 follow the architecture slide's compact typography: small comparison tables on the left, editable hardware diagrams on the right, and restrained teal highlights. Large standalone metric headlines have been removed.
- Slide 15 keeps the BERT/GPT model and dataset comparison, with the shared logical attention/FFN structure. Its speaking transition introduces selected optimization examples grouped by principle, not implementation order. Final routed validation is consolidated on slide 21.
- Slide 16 shares LayerNorm across five non-overlapping calls and shows an earlier pre-sharing hierarchy excerpt. The image is evidence of duplication, not the before row of the matched comparison or a Vivado GUI capture.
- Slide 17 uses the FFN cycle profile to motivate two-way reduction and shows matched BERT/GPT cycle gains. Slide 18 shows only the four-cycle iterative divider's post-synthesis clock-versus-cycle tradeoff; its intermediate routed check stays in speaker notes. The final divider setting is eight cycles.
- Slide 19 leads with direct score delivery, then gives direct Kᵀ writes and packed X RAM as supporting memory-copy examples. Their measured changes come from separate matched revisions.
- Slide 20 pairs BERT final-layer CLS-only computation with GPT KV caching: 44.0% / 91.5% fewer cycles in their separate matched demos. GPT's uncached baseline explicitly recomputes all 32 padded rows per step; BERT keeps every token's K/V context.
- Slide 21 combines both models' cumulative full-top cycles and post-synthesis LUT/BRAM/DSP counts, followed by separate routed checks. Both meet 100 MHz with about +2.5 ns setup slack; shared LayerNorm is now the limiting path. Positive hold and zero routing errors are confirmed. This is not board performance or a proven maximum clock.
- Removed the three GPT detail slides after the combined results. Slide 21 now leads directly to the closing slide 22. Their editable source remains in `gpt_slides.tex` as a reference, excluded from the PDF and speaking outline.
- Retained transformer timings are 40 / 50 / 50 / 50 / 50 / 70 / 60 seconds = 6:10. The freed detail-slide time allows more explanation of the shared diagrams and results. The 22-slide main talk remains exactly 15:00.

The hierarchy image on slide 16 is generated from `benchmark_results/transformers_20261031_current/bert/utilization_hierarchical.rpt` by `python3 presentation/render_layernorm_report.py`. It highlights three distinct LayerNorm-related instances in an earlier pre-sharing snapshot whose whole-top total is 111,310 LUTs. The later matched sharing comparison begins at **109,922 LUTs**, so the image is evidence of duplication, not the before row of the adjacent comparison. The previously recorded read-only SSH checksum matched the archived report to its Vivado-server original.

Packed X RAM removes on-chip activation copies, with measured −4,352 BERT cycles and −6 BRAM tiles in its matched revision. These gains come from a separate comparison from the LayerNorm change and should not be added to its results.

The separate LeNet K_PAR tuning slide has been removed. Its explanation and source references are retained in the matmul/K_PAR slide notes; that slide now has 75 seconds, preserving the 15-minute schedule.
