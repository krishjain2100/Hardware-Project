# COL8085 presentation — draft 4

Start with **[slides.pdf](slides.pdf)**. It contains **18 main slides for a 15-minute talk**, followed by five backup slides. All pages are static and self-contained; no PDF animation support is required.

## Files to review and edit

| File | Purpose |
|---|---|
| [content.md](content.md) | Slide-by-slide content, visual intent, timed speaker notes, and source paths |
| [slides.tex](slides.tex) | Editable Beamer layout, vector diagrams, tables, and charts |
| [speaker_notes.md](speaker_notes.md) | Rehearsal script with a timing table; generated from `content.md` |
| [slides_with_notes.pdf](slides_with_notes.pdf) | Each slide followed by its speaker-note page |
| [notes.tex](notes.tex) | Beamer notes generated from the Markdown |
| [evidence_snapshot.json](evidence_snapshot.json) | Small snapshot of numerical evidence, with original paths and hashes |
| [build.sh](build.sh) | Rebuild notes and both PDFs |
| [preview.png](preview.png) | Overview of the slide designs |

The `.tex` source is fully editable. The PDF is the presentation output, not the authoring format. This is a Beamer deck rather than a PowerPoint `.pptx` file, as confirmed in the request.

## Design and pacing

- 16:9, warm white background, dark text, teal highlights, amber for measured costs.
- Static diagrams and chart pairs. No animation or duplicate overlay pages.
- 18 main slides total exactly 900 seconds; the main script is 1,932 spoken words, roughly 129 words per minute including transitions. Rehearse once and shorten your spoken explanation if pointing at the diagrams needs more time.
- Appendix is outside the 15 minutes. No live-demo time or separate Q&A time is included.
- Names are not invented. Add the presenting team's names to the title slide when ready.

## Editing and rebuilding

Use Tectonic, or XeLaTeX with Beamer, TikZ, fontspec, booktabs, and DejaVu Sans / DejaVu Sans Mono fonts installed:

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

For Overleaf, upload the `.tex` files, select XeLaTeX, and set `slides.tex` or `slides_with_notes.tex` as the main document. If DejaVu fonts are unavailable there, replace the two font names in `slides.tex` with available fonts such as TeX Gyre Heros and TeX Gyre Cursor.

**Content synchronization:** edit `content.md` for wording and notes, and update visible wording / diagrams in `slides.tex`. `prepare_notes.py` updates the notes automatically but deliberately does not generate the designed slide bodies. `speaker_notes.md` and `notes.tex` are generated outputs; edit their source notes in `content.md`.

## Evidence choices and important distinctions

This draft consolidates existing project evidence; it does not rerun training, RTL simulations, synthesis, or place-and-route.

1. **LeNet has two different accuracy records.** The paired software experiment is 98.88% FP32 / 98.87% INT8 on 10,000 MNIST test samples. Its script explicitly states that it uses no HDL memories. The deployed integer checkpoint's separate accuracy is 96.98%. The paired result is not assigned to the deployed hardware checkpoint.
2. **BERT's paired software result** is 77.87% / 78.56% on 872 SST-2 dev samples. Older documentation also reports a different best validation accuracy of 79.47%. The slide uses the saved paired evaluation, not a blend of runs. Checkpoint-to-submission-ROM identity is not established by the paired metrics alone.
3. **GPT's paired result** is next-token accuracy, 43.16% / 38.18% over 4,096 targets. The saved metadata does not identify a held-out corpus split. The evaluator applies log-softmax to raw integer LM-head logits without restoring their scale; its INT8 perplexity overflows. The deck therefore does not present its perplexity as a meaningful calibrated comparison. Resolving this requires a separate evaluation task.
4. **Audio's 91.74% reference is fake-quantized**, not pure FP32. Its integer export achieves 91.27% over 3,209 test clips. The active model is DS-CNN-S / Speech Commands V1, not the retired two-convolution AudioCNN.
5. **Current audio performance:** 50,161 first cycles / 22,161 later-gap cycles for the registered-MAC P8/K16 revision. The older 41,159 / 18,159 values are used only for the explicitly labelled MAC tradeoff. FPGA resource and timing results for this current revision remain unmeasured.
6. **Cycle counter conventions differ.** Submission LeNet first latency is 9,149 cycles; the development benchmark reports 9,148. The transformer demo reports BERT/GPT 58,147 / 44,885, whereas the full-top benchmark uses 58,149 / 44,887. Each slide names its own measurement context; these small differences are not performance improvements.
7. **Ablations and cumulative comparisons are different.** The 91.5% GPT cache cycle reduction is against a demo that recomputes all 32 padded rows each step. It is not a generic KV-cache speedup, nor an additional multiplier to apply to the T0→current synthesis comparison. T0 already includes cache / CLS optimizations.
8. **Synthesis and routing stay separate.** Slide 17's resource and WNS table uses full standalone post-synthesis results; routed setup checks are reported separately. There is no measured board execution or board-power claim. Resource-feasible replication is only an arithmetic bound; the rejected systolic experiment's aggregate-throughput comparison is labelled projected.
9. **Unified does not mean one shared physical array.** The wrapper instantiates five accelerators. Source modules are reused, while some units are physically shared within an engine (for example LayerNorm across passes).
10. **MLP accuracy remains unavailable.** Synthetic arithmetic checks and a model architecture do not establish FashionMNIST accuracy. The deck intentionally supplies no invented percentage.

Exact source paths appear under every slide in `content.md`. Many raw training / simulation artifacts are ignored by Git, so the compact evidence snapshot preserves the key inspected metrics and demo counts for review. The source hashes identify what was read, not a newly executed experiment.

## Revision 2 structure

- Slide 1 lists all five models and their datasets.
- Slides 4–11 follow the requested eight-slide LeNet narrative: model/accuracy, three stages, overlap, K_PAR tuning, BRAM/LUT throughput, line buffers, rejected systolic/sparse experiments, and optimization milestones.
- Slides 12–14 explain the paper-defined audio model, depthwise/pointwise parameter savings, and MAC sharing within independent pipeline engines.
- The main talk is 18 slides / 900 seconds: 1:40 opening and quantization, 7:40 LeNet, 2:40 audio, 2:30 transformers, 0:30 closing. Five appendix slides contain the all-model accuracy table, interface, evaluation details, evidence distinctions, and source guide.
- Local ZIP archives preserve earlier drafts; the repository tracks the editable current source and PDFs directly.

## Additional evidence choices in revision 2

- LeNet Stage 2's approximately 4,111-cycle data-ready service time is derived from the documented row-chunk schedule and pooling drain. Its measured 1,368-cycle residual is only the part after Stage 1 completes. The first-image exclusive accounting totals 9,148 cycles; do not add overlapping full busy durations.
- The three-stage rationale compares the 3,600-cycle tail against the 4,175-cycle front stage. This is a balance argument for the selected architecture, not an exhaustive partition experiment.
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
