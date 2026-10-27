# Unified Accelerator Benchmark Ledger

This file tracks the unoptimized baseline and every later RTL optimization. Numbers are comparable only when the Vivado version, FPGA part, clock constraint, synthesis strategy, memory images, and test vectors are identical.

## Fixed methodology

- RTL top: `unified_accelerator_top`
- Parallelism sweep: `P = 1, 2, 4, 8, 16, 32`
- Functional evaluation: golden-output RTL simulation plus accelerator cycle counter
- Resource evaluation: Vivado post-synthesis utilization
- Timing evaluation: Vivado post-synthesis WNS at one fixed clock constraint
- Power: Vivado vectorless post-synthesis estimate, labelled as an estimate
- Source revision: `99c2e75` (`Wrapper Done`)
- Optimization state: no accelerator optimization; one baseline-enabling address-width cast is applied as documented below

- FPGA part: `xcu250-figd2104-2L-e`
- Vivado: 2022.1, build 3526262
- Clock constraint: 10.000 ns (100 MHz)

## Baseline reproducibility audit

| Check | Result | Notes |
|---|---:|---|
| Unified RTL, `P=1` | Fail | Icarus elaboration aborts at `unified_accelerator_top.sv:161`; the wrapper reads `in_data[1]` although only lane 0 exists. |
| Unified RTL, `P=2/4/8` | Elaborates with warnings | The wrapper truncates MLP/LeNet input addresses to 6 bits and AudioCNN addresses to 8 bits; these widths are insufficient at low `P`. |
| Unified testbench, `P=1/2/4/8` | Fail | The testbench and wrapper directly index logits 0 through 9 on a `P`-wide bus. Icarus aborts during elaboration. |
| Unified testbench, `P=16/32` | Passes elaboration | Functional simulation still requires correctly packed memory images for that `P`. |
| Checked-in/generated memories | Incomplete | LeNet and AudioCNN images exist locally. BERT/GPT can be regenerated deterministically. MLP needs the ignored PyTorch checkpoint and dataset, which are absent locally. Deterministic nonzero synthesis-only MLP ROMs are used to preserve structure, but never for accuracy claims. |

These are baseline limitations, not optimization changes. Unsupported configurations remain in the final sweep and will be reported as failures unless the benchmarking interface is repaired in a separately measured change.

### Baseline-enabling synthesis fix

Vivado 2022.1 rejected the original `lenet.sv:320` because it selected ten bits from the seven-bit `c2_pp_addr`. Icarus also warned that it was filling the out-of-range upper bits with X. The expression was changed to `PING_AW'(c2_pp_addr)`, an explicit zero-extension to the destination width. This preserves the intended numeric address and removes X-valued/out-of-range behavior; it is a correctness and tool-portability fix, not a performance optimization.

## Baseline functional simulation

| P | MLP | LeNet | AudioCNN | BERT | GPT | Status / cycles |
|---:|---:|---:|---:|---:|---:|---|
| 1 | — | Pass / 426,922 | Pass / 1,456,336 | — | — | Dedicated LeNet and AudioCNN tests pass; other workloads remain pending. |
| 2 | — | Pass / 213,934 | Pass / 731,928 | Pending | Pending | Unified testbench does not elaborate; dedicated model tests pass. |
| 4 | — | Pass / 117,870 | Pass / 369,756 | Pending | Pending | Unified testbench does not elaborate; dedicated model tests pass. |
| 8 | — | Pass / 59,510 | Pass / 188,670 | Pending | Pending | Unified testbench does not elaborate; dedicated model tests pass. |
| 16 | Pending | Pass / 40,876 | Pass / 117,646 | Fail / 97,365 | Fail / 72,290 | BERT has 44 mismatches; all five generated GPT tokens mismatch in Vivado XSIM. |
| 32 | Pending | Pass / 38,916 | Pass / 114,610 | Pending | Pending | Unified stimulus still requires corrected row counts. |

`—` means that the current unified interface cannot represent or drive the configuration correctly. `Pending` means that the remote/generated artifacts or run are still required.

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

### BERT canonical Vivado XSIM profile (`P=16`)

The exact 32-token input is:

```text
IDs:  [101, 6, 259, 1137, 2005, 118, 39, 90, 1012, 102,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
Text: [CLS] a great movie for the whole family . [SEP] [PAD] x22
```

The IDs are the repository's compact synthetic vocabulary mapping; the comments/text labels above come from the testbench and are not IDs from a stock pretrained BERT tokenizer.

| Phase | Cycles | Share of total |
|---|---:|---:|
| Embedding | 867 | 0.9% |
| Layer 0 buffer load | 2,048 | 2.1% |
| Layer 0 encoder, all 32 tokens | 85,085 | 87.4% |
| Layer 1 buffer load | 2,048 | 2.1% |
| Layer 1 encoder, `[CLS]` only | 7,306 | 7.5% |
| Classifier | 5 | <0.1% |
| Controller/unassigned | 6 | <0.1% |
| **Total** | **97,365** | **100%** |

The `[CLS]` last-layer optimization reduces encoder compute from 85,085 to 7,306 cycles (91.4%). At 100 MHz, total latency is 0.97365 ms.

Correctness is currently **FAIL**. Vivado XSIM reports 42 mismatched `[CLS]` features plus two logit mismatches. RTL logits are `[27, -39]` and prediction 0; the regenerated Python golden expects `[4, -71]` and prediction 0. The class happens to match, but that is not bit-exact verification. These cycles describe the current RTL execution and must not be presented as a passing model result.

Thus the exact externally visible comparison is:

| Source | Negative logit | Positive logit | Predicted class |
|---|---:|---:|---:|
| Python golden | 4 | -71 | 0 (negative) |
| RTL / XSIM | 27 | -39 | 0 (negative) |

The failure is not only a final-logit rounding difference: 42 of the 64 Layer-1 `[CLS]` features differ before the classifier. The exact per-index `got`/`expected` messages are retained in the XSIM log and the Python reference vector is `mem/sst2/expected_cls_vec.mem`.

### GPT canonical Vivado XSIM profile (`P=16`)

The exact six-token prompt is `[42, 105, 17, 88, 203, 14]`, labelled by the generator as “Once upon a time there was.” As with BERT, this is a synthetic compact vocabulary rather than a standard public tokenizer.

| Metric | Result |
|---|---:|
| Prompt tokens | 6 |
| Newly generated tokens | 5 |
| Total tokens | 11 |
| Total cycles | 72,290 |
| Latency at 100 MHz | 0.72290 ms |
| Steady-state cycles per generated token | 8,291 |

After prompt prefill, successive token-completion timestamps are 39,124, 47,415, 55,706, 63,997, and 72,288 cycles, exactly 8,291 cycles apart. Within a steady-state token, the dominant stages are decoder layer 0 (3,004 cycles), decoder layer 1 (3,004 cycles), and LM head/argmax (2,058 cycles); embedding and buffer/control transitions make up the remainder.

Correctness is currently **FAIL**. The six prompt tokens match, but all five generated tokens mismatch:

```text
Python golden: [55, 127, 482, 151, 202]
RTL / XSIM:    [370, 370, 370, 106, 395]
```

The complete Python and RTL sequences are therefore:

```text
Python: [42, 105, 17, 88, 203, 14,  55, 127, 482, 151, 202]
RTL:    [42, 105, 17, 88, 203, 14, 370, 370, 370, 106, 395]
```

The cycle profile is valid for current RTL execution, but it is not a passing language-model result.

## Baseline Vivado synthesis

The full unified top is synthesized once at canonical `P=16`; it instantiates all five accelerators simultaneously. The `P` scaling sweep is performed on the independently verified LeNet and AudioCNN tops so that six copies of the very expensive transformer-heavy unified synthesis are not mistaken for useful model-level scaling data.

### Per-model synthesis sweep

| Model | P | LUT | FF | BRAM tiles | DSP | WNS (ns) | Estimated Fmax (MHz) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| LeNet | 1 | Pending | | | | | | |
| LeNet | 2 | Pending | | | | | | |
| LeNet | 4 | Pending | | | | | | |
| LeNet | 8 | Pending | | | | | | |
| LeNet | 16 | 13,350 | 9,171 | 37.5 | 128 | +2.483 | 133.03 | Pass |
| LeNet | 32 | Pending | | | | | | |
| AudioCNN | 1 | Pending | | | | | | Functional simulation passes |
| AudioCNN | 2 | Pending | | | | | | |
| AudioCNN | 4 | Pending | | | | | | |
| AudioCNN | 8 | Pending | | | | | | |
| AudioCNN | 16 | Pending | | | | | | |
| AudioCNN | 32 | Pending | | | | | | |

LeNet `P=16` is the first completed per-model Vivado point. Its 7.517 ns post-synthesis critical-path delay is calculated as `10.000 - 2.483`, giving the 133.03 MHz estimate. The design has not been placed or routed, so this is not a routed Fmax. The raw report also shows 12,798 LUTs as logic and 552 LUTs as memory; its 37.5 BRAM tiles comprise 36 RAMB36 plus three RAMB18 blocks.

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

## Optimization comparisons

No RTL optimization has been applied yet. Each future change gets its own table with correctness, cycles, resources, timing, and percentage deltas against the baseline above.
