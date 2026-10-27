# Unified Accelerator Benchmark Ledger

This file tracks the original baseline and the corrected RTL state. Numbers are comparable only when the source state, Vivado version, FPGA part, clock constraint, synthesis strategy, memory images, and test vectors are identical.

## Fixed methodology

- RTL top: `unified_accelerator_top`
- Parallelism sweep: `P = 1, 2, 4, 8, 16, 32`
- Functional evaluation: golden-output RTL simulation plus accelerator cycle counter
- Resource evaluation: Vivado post-synthesis utilization
- Timing evaluation: Vivado post-synthesis WNS at one fixed clock constraint
- Power: Vivado vectorless post-synthesis estimate, labelled as an estimate
- Original comparison revision: `99c2e75` (`Wrapper Done`)
- Corrected benchmark revision: `1b9e5fe` (`clean up`), with the SystemVerilog fixes introduced by parent `982f809` (`benchmark fixes`)
- Optimization state: interface, memory-layout, warning-remediation, and correctness fixes are present and itemized in `BENCHMARK_PROCEDURE.md`; corrected results are not silently compared with the original RTL

- FPGA part: `xcu250-figd2104-2L-e`
- Vivado: 2022.1, build 3526262
- Clock constraint: 10.000 ns (100 MHz)

## Baseline reproducibility audit

| Check | Result | Notes |
|---|---:|---|
| Unified RTL and testbench, all six `P` values | Passes elaboration | Icarus exits successfully for `P=1, 2, 4, 8, 16, 32`. Inputs and outputs now use calculated row counts, sufficient address widths, output groups, and a valid-lane mask. |
| LeNet and AudioCNN, all six `P` values | Pass | Dedicated self-checking RTL simulations match their Python golden outputs. |
| BERT/GPT memory provenance | Pass | Transformer tables were regenerated with `train_bert.py` and `train_tinystories.py`. Outputs from the deleted seeded-random generators are excluded. Both trained/quantized top-level RTL regressions pass bit-exactly. |
| Transformer unit regressions | Pass | LayerNorm and Softmax each pass all 80 focused checks. The Softmax golden now uses the RTL exponential-ROM score step of `0.125`; its previous `1.0` assumption caused 56 false mismatches. |
| MLP memories | Functional checkpoint unavailable | The ignored PyTorch checkpoint and FashionMNIST artifacts are absent. Deterministic nonzero synthesis-only ROMs preserve structure but are never used for an accuracy claim. |

The low-`P` interface limitations in the original audit were repaired by `982f809`. The original failures remain documented in `BENCHMARK_PROCEDURE.md`; the corrected sweep reports the fixed interface as a separate source state.

### Baseline-enabling synthesis fix

Vivado 2022.1 rejected the original `lenet.sv:320` because it selected ten bits from the seven-bit `c2_pp_addr`. Icarus also warned that it was filling the out-of-range upper bits with X. The expression was changed to `PING_AW'(c2_pp_addr)`, an explicit zero-extension to the destination width. This preserves the intended numeric address and removes X-valued/out-of-range behavior; it is a correctness and tool-portability fix, not a performance optimization.

## Corrected baseline functional simulation

The active trained-weight baseline is **PASS** for both transformers at their canonical `P=16`: BERT passes in 97,622 cycles and GPT passes in 72,390 cycles. The old random-weight XSIM failures are discarded diagnostic runs documented only for provenance in `BENCHMARK_PROCEDURE.md`; they are not baseline results.

| P | MLP | LeNet | AudioCNN | BERT (trained) | GPT (trained) | Corrected result |
|---:|---:|---:|---:|---:|---:|---|
| 1 | — | Pass / 426,922 | Pass / 1,456,336 | — | — | Dedicated LeNet and AudioCNN tests pass; other workloads remain pending. |
| 2 | — | Pass / 213,934 | Pass / 731,928 | Pending | Pending | Unified testbench elaborates; transformer tables have not been repacked and verified for this `P`. |
| 4 | — | Pass / 117,870 | Pass / 369,756 | Pending | Pending | Unified testbench elaborates; transformer tables have not been repacked and verified for this `P`. |
| 8 | — | Pass / 59,510 | Pass / 188,670 | Pending | Pending | Unified testbench elaborates; transformer tables have not been repacked and verified for this `P`. |
| 16 | Pending | Pass / 40,876 | Pass / 117,646 | **PASS / 97,622** | **PASS / 72,390** | Both transformer tops pass bit-exactly against their trained/quantized integer goldens. |
| 32 | Pending | Pass / 38,916 | Pass / 114,610 | Pending | Pending | Unified testbench elaborates; transformer tables have not been repacked and verified for this `P`. |

`—` means the transformer flow is canonical `P=16` only, so no valid trained-weight result exists at that `P`. `Pending` means the required trained artifact or simulator run is still outstanding. Remote synthesis status is tracked separately below and does not change these functional PASS results.

### LeNet parallelism tradeoff

All six dedicated LeNet simulations produced the same ten golden logits. Cycles measure the testbench's accelerator execution interval and exclude input loading.

| P | Correctness | Cycles | Latency at 100 MHz (ms) | Speedup vs P=1 |
|---:|---|---:|---:|---:|
| 1 | Pass | 426,922 | 4.26922 | 1.000x |
| 2 | Pass | 213,934 | 2.13934 | 1.996x |
| 4 | Pass | 117,870 | 1.17870 | 3.622x |
| 8 | Pass | 59,510 | 0.59510 | 7.174x |
| 16 | Pass | 40,876 | 0.40876 | 10.444x |
| 32 | Pass | 38,916 | 0.38916 | 10.970x |

The diminishing return above `P=8` is real for this architecture: several LeNet layers have fewer than 16 output channels, so wider lanes are idle while serial reduction and fixed controller/pooling overhead remain.

### LeNet stage cycles

Stage boundaries come from the existing `tb_lenet.sv` state-transition trace. Conv stage values include their two-cycle post-processing drain. The five-cycle control overhead covers the initial/start-state transitions not assigned to a compute stage.

| P | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 118,394 | 7,057 | 240,110 | 2,401 | 48,011 | 10,092 | 852 | 5 | 426,922 |
| 2 | 59,594 | 3,529 | 120,110 | 1,201 | 24,011 | 5,052 | 432 | 5 | 213,934 |
| 4 | 39,994 | 2,353 | 60,110 | 601 | 12,011 | 2,532 | 264 | 5 | 117,870 |
| 8 | 20,394 | 1,177 | 30,110 | 301 | 6,011 | 1,332 | 180 | 5 | 59,510 |
| 16 | 20,394 | 1,177 | 15,110 | 151 | 3,211 | 732 | 96 | 5 | 40,876 |
| 32 | 20,394 | 1,177 | 15,110 | 151 | 1,611 | 372 | 96 | 5 | 38,916 |

At `P=16`, Conv1 is 49.9% and Conv2 is 37.0% of total cycles. Conv1 stops improving beyond `P=8` because it has only six output channels; Conv2 stops beyond `P=16` because it has sixteen. FC2 also stops improving because it has only ten outputs. Conv3 and FC1 still improve at `P=32`, but together they are too small to offset the idle-lane and fixed overhead elsewhere.

### AudioCNN parallelism and stage cycles

All six `P` values match the Python golden logits exactly. For `P=1`, lane-index signals use a one-bit fallback because `$clog2(1)` is zero. Stages are measured from each `*_START` state to the next stage's `*_START`; the one remaining cycle is final controller overhead.

| P | Conv1 | Pool1 | Conv2 | Pool2 | Flatten | FC1 | FC2 | Control | Total | Latency at 100 MHz (ms) | Speedup vs P=2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 271,863 | 44,689 | 921,258 | 17,665 | 11,778 | 188,429 | 653 | 1 | 1,456,336 | 14.56336 | 0.503x |
| 2 | 137,799 | 22,345 | 461,034 | 8,833 | 7,362 | 94,221 | 333 | 1 | 731,928 | 7.31928 | 1.000x |
| 4 | 70,767 | 11,173 | 230,922 | 4,417 | 5,154 | 47,117 | 205 | 1 | 369,756 | 3.69756 | 1.979x |
| 8 | 37,251 | 5,587 | 115,866 | 2,209 | 4,050 | 23,565 | 141 | 1 | 188,670 | 1.88670 | 3.879x |
| 16 | 37,251 | 5,587 | 58,338 | 1,105 | 3,498 | 11,789 | 77 | 1 | 117,646 | 1.17646 | 6.222x |
| 32 | 37,251 | 5,587 | 58,338 | 1,105 | 6,350 | 5,901 | 77 | 1 | 114,610 | 1.14610 | 6.386x |

At `P=16`, Conv2 is 49.6% and Conv1 is 31.7% of total cycles. `P=32` cannot accelerate either convolution because their output-channel counts are 8 and 16; it only halves FC1. Flattening actually regresses from 3,498 to 6,350 cycles because the controller serially scans all 32 lanes even though only 16 channels are valid. This directly supports replacing the scalar flatten buffer with streaming/repacking.

### BERT canonical trained-weight Icarus profile (`P=16`)

The exact 32-token input is:

```text
IDs:  [101, 6, 259, 1137, 2005, 118, 39, 90, 1012, 102,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
Text: [CLS] a great movie for the whole family . [SEP] [PAD] x22
```

The IDs are the repository's compact SST-2 vocabulary mapping, which preserves the listed fixed IDs. They are not IDs from a stock pretrained BERT tokenizer.

| Phase | Cycles | Share of total |
|---|---:|---:|
| Embedding | 867 | 0.9% |
| Layer 0 buffer load | 2,176 | 2.2% |
| Layer 0 encoder, all 32 tokens | 85,085 | 87.2% |
| Layer 1 buffer load | 2,176 | 2.2% |
| Layer 1 encoder, `[CLS]` only | 7,306 | 7.5% |
| Classifier | 5 | <0.1% |
| Controller/unassigned | 7 | <0.1% |
| **Total** | **97,622** | **100%** |

The `[CLS]` last-layer optimization reduces encoder compute from 85,085 to 7,306 cycles (91.4%). At 100 MHz, total latency is 0.97622 ms. The corrected packed synchronous activation buffers take 2,176 cycles per layer load, 128 cycles more than the old flat-array run.

Correctness is **PASS** with trained weights. Icarus reports all 64 Layer-1 `[CLS]` features and both classifier logits bit-exact with the integer Python golden. RTL and Python both produce logits `[-3124, 4795]` and predict class 1 (positive).

The exact externally visible comparison is:

| Source | Negative logit | Positive logit | Predicted class |
|---|---:|---:|---:|
| Python trained/quantized golden | -3124 | 4795 | 1 (positive) |
| RTL / Icarus | -3124 | 4795 | 1 (positive) |

The trained PyTorch model reached 79.47% best validation accuracy on SST-2 before quantization/export. That software accuracy and the bit-exact RTL check answer different questions: the former measures model quality, while the latter verifies hardware equivalence for the canonical input.

### GPT canonical trained-weight Icarus profile (`P=16`)

The exact six-token prompt is `[45, 50, 9, 39, 37, 10]`, which the vocabulary decodes as “once upon a time there was.” The trained integer golden continues it with `[9, 40, 53, 66, 26]`, or “a little girl named lily.”

| Metric | Result |
|---|---:|
| Prompt tokens | 6 |
| Newly generated tokens | 5 |
| Total tokens | 11 |
| Total cycles | 72,390 |
| Latency at 100 MHz | 0.72390 ms |
| Steady-state cycles per generated token | 8,303 |

After prompt prefill, successive token-completion timestamps are 39,176, 47,479, 55,782, 64,085, and 72,388 cycles, exactly 8,303 cycles apart. Within a steady-state token, the dominant stages are decoder layer 0 (3,004 cycles), decoder layer 1 (3,004 cycles), and LM head/argmax (2,058 cycles). The corrected packed synchronous buffers require 68 cycles for each of the three scalar loads, four cycles more per load than the old flat-array flow and 12 additional cycles per generated token.

Correctness is **PASS**. All six prompt tokens and all five generated tokens match the trained/quantized Python integer golden:

```text
Python golden: [9, 40, 53, 66, 26]
RTL / Icarus:  [9, 40, 53, 66, 26]
```

The complete Python and RTL sequences are therefore:

```text
Python: [45, 50, 9, 39, 37, 10, 9, 40, 53, 66, 26]
RTL:    [45, 50, 9, 39, 37, 10, 9, 40, 53, 66, 26]
```

Icarus does not propagate the unpacked output-array port to the testbench net and displays `X` there. The testbench therefore reads the same DUT output storage hierarchically for its Icarus regression; the external unpacked port still requires an XSIM check. Any token mismatch now calls `$fatal`, so a failed comparison returns a failing simulation status.

## Baseline Vivado synthesis

The full unified top is synthesized once at canonical `P=16`; it instantiates all five accelerators simultaneously. The `P` scaling sweep is performed on the independently verified LeNet and AudioCNN tops so that six copies of the very expensive transformer-heavy unified synthesis are not mistaken for useful model-level scaling data.

### Per-model synthesis sweep

| Model | P | LUT | FF | BRAM tiles | DSP | WNS (ns) | Estimated Fmax (MHz) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| LeNet | 1 | Pending | | | | | | |
| LeNet | 2 | Pending | | | | | | |
| LeNet | 4 | Pending | | | | | | |
| LeNet | 8 | Pending | | | | | | |
| LeNet | 16 | 13,350 | 9,171 | 37.5 | 128 | +2.483 | 133.03 | Historical original+cast result |
| LeNet | 32 | Pending | | | | | | |
| AudioCNN | 1 | Pending | | | | | | Functional simulation passes |
| AudioCNN | 2 | Pending | | | | | | |
| AudioCNN | 4 | Pending | | | | | | |
| AudioCNN | 8 | Pending | | | | | | |
| AudioCNN | 16 | Pending | | | | | | |
| AudioCNN | 32 | Pending | | | | | | |

LeNet `P=16` is the first completed per-model Vivado point, produced from the original RTL plus the required address cast. Its 7.517 ns post-synthesis critical-path delay is calculated as `10.000 - 2.483`, giving the 133.03 MHz estimate. The design has not been placed or routed, so this is not a routed Fmax. The raw report also shows 12,798 LUTs as logic and 552 LUTs as memory; its 37.5 BRAM tiles comprise 36 RAMB36 plus three RAMB18 blocks. It is not a corrected-revision resource result.

The first reporting-script version incorrectly queried the `PRIMITIVE_GROUP` cell property and generated four `[Vivado 12-180] No cells matched ...` warnings, producing zeros in `summary.csv`. Those zeros were discarded. The values above come from the authoritative `utilization.rpt`; the script now parses those architectural totals directly.

### Full unified-top synthesis

| P | Synthesis | LUT | FF | BRAM | DSP | WNS (ns) | Estimated Fmax (MHz) | Vectorless power (W) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Pending | | | | | | | |
| 2 | Pending | | | | | | | |
| 4 | Pending | | | | | | | |
| 8 | Pending | | | | | | | |
| 16 | Pending | | | | | | | |
| 32 | Pending | | | | | | | |

Raw Vivado reports will be retained under a directory named by revision, part, clock, and `P`. A failed synthesis is a benchmark result and will include its Vivado error rather than a blank or estimated resource count.

Vivado is not installed locally. The corrected-revision `P=16` unified synthesis is therefore running on the IITD course server with Vivado 2022.1; pending resource, timing, power, and warning-removal cells remain blank until the batch run completes rather than being estimated from simulation.

## Optimization comparisons

The corrected revision already contains packed transformer buffers, AudioCNN flatten streaming, flattened logit storage, LayerNorm ROM cleanup, and wrapper/interface fixes. Resource or timing improvements are claimed only after a fresh Vivado run at the same part, clock, tool version, and memory contents. Later changes must report correctness, cycles, resources, timing, and percentage deltas against an explicitly named source revision.
