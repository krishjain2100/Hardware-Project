# GPT/BERT synthesis and optimization investigation — 2026-10-31

> **Dated snapshot of the pre-T13 RTL.** Numbers and code references below describe that RTL. What happened to each recommendation:
>
> | Recommendation | Status |
> |---|---|
> | 1. FFN `K_PAR=2` | Done as T13, but with both block RAM read ports rather than the repacked 256-bit weights sketched below |
> | 2. Divider retiming | Done as T18; 8 cycles kept. The clock limit has moved to the softmax max tree |
> | 3. Fixed `×127` softmax scaling | **Not done.** All 256 softmax DSPs remain |
> | 4. Packed input transfers | Done as T17, which removed the input loads completely |
>
> Current results are in [`Transformer_Optimizations.md`](../Transformer_Optimizations.md) and open ideas are in [`ideas.md`](../ideas.md).

**Recommendation: implement two-way FFN reduction parallelism first if the goal is one throughput optimization that benefits both models.** FFN consumes 69.19% of BERT cycles and 57.22% of this GPT generation run. The clock bottleneck is different: both designs' worst 50 reported paths are in the softmax divider. A third, newly measured opportunity is softmax's fixed-factor output scaling, which consumes 256 DSPs per model.

Both standalone full-top syntheses completed, and both integer-golden RTL tests pass. No functional RTL optimization was implemented in this investigation. No CNN or unified accelerator was synthesized.

## Fresh baseline

- RTL revision: `e5b81040f9aecb9daaa0af92685f23015b9b7f4a`; benchmark-only scripts and documentation were added.
- Vivado 2022.1, build 3526262; U250 `xcu250-figd2104-2L-e`; 10 ns clock.
- P=16, sequence length 32, hidden dimension 64, FFN dimension 256, four heads, two logical layers folded onto one physical transformer block. BERT vocabulary 2048; GPT vocabulary 512.
- Fresh artifacts: [`benchmark_results/transformers_20261031_current/`](../benchmark_results/transformers_20261031_current/). `summary.json` contains parsed timing, resources, cycles, profiles and provenance. Raw reports and simulation logs are retained alongside it.
- Remote snapshot and full checkpoints: `vivado.cse.iitd.ac.in:~/Hardware-Project-transformers-current-20261031-hvtGYp/benchmark_results/{bert,gpt}/post_synth.dcp`.
- All RTL/include/testbench/Tcl/memory hashes match between local simulation and remote synthesis. Model-export recovery is documented below. Historical results in `TRANSFORMER_BENCHMARK.md` were not substituted for fresh measurements.

| Metric | BERT | GPT |
|---|---:|---:|
| LUTs | 111,310 (6.44%) | 108,896 (6.30%) |
| FFs | 46,359 (1.34%) | 47,492 (1.37%) |
| BRAM tiles | 166 (6.18%) | 152.5 (5.67%) |
| DSPs | 640 (5.21%) | 448 (3.65%) |
| Setup WNS at 100 MHz | +2.463 ns | +2.463 ns |
| Actual reported worst data-path delay | 7.382 ns | 7.382 ns |
| Slack-derived effective minimum period | 7.537 ns | 7.537 ns |
| Post-synthesis Fmax estimate | 132.68 MHz | 132.68 MHz |
| Vectorless power estimate, **low confidence** | 4.815 W | 4.779 W |
| Synthesis errors / critical warnings | 0 / 0 | 0 / 0 |

These are **post-synthesis, not routed or board-measured results**. `10-WNS` includes clock effects and is not the same quantity as data-path delay. The Fmax estimate is `1000/(10-WNS)`. No fresh placement/routing or board power measurement was performed.

Both designs have zero unclocked register pins, zero unconstrained internal endpoints and zero timing loops. External I/O delays are unspecified: BERT has 382 inputs/71 outputs without delay constraints, GPT 349/407. Thus this is internal setup analysis, not complete board-interface or hold timing closure. Ordinary trim/unused-port/constant-output warnings remain; the logs report 532 synthesis warnings for BERT and 471 for GPT, with repeated messages suppressed. Representative classes are Synth 8-6014, 8-7129, 8-3332, 8-3917 and 8-3936. No missing-memory error or critical warning was found.

## Critical-path diagnosis

Both worst paths start at softmax's denominator register `exp_sum_reg[0]` and end at `div_rem_reg[19][12]`. Hierarchy prefix: BERT `u_encoder/u_mhsa/gen_heads[0].u_head/u_softmax/`; GPT `u_decoder/u_mhsa/gen_heads[0].u_head/u_softmax/`.

The path contains **20 logic levels: 13 CARRY8, one LUT3 and six LUT4**. Its 7.382 ns comprises 2.935 ns logic and 4.447 ns **estimated** routing. All 50 detailed worst-path destinations are in softmax for each model.

| Destination block | BERT worst data-path delay | GPT worst data-path delay | Interpretation |
|---|---:|---:|---|
| Softmax | 7.382 ns | 7.382 ns | Clock bottleneck: six restoring-division steps in one cycle |
| LayerNorm | 5.009 ns | 5.009 ns | Mean-to-variance path; could become limiting after divider improvements |
| FFN | 3.931 ns | 3.910 ns | Weight BRAM to MAC accumulator; many cycles, but currently substantial timing margin |

This is why “speed up softmax” and “speed up FFN” mean different things: the former can raise the clock; the latter can reduce cycle count.

## Fresh functional and cycle results

Both top-level Icarus regressions pass against independent Python integer goldens. BERT's 64 CLS features, logits `[-39181, 33806]` and positive class match. GPT's six input tokens plus five new tokens `[9, 40, 53, 66, 26]` match.

| Metric | BERT | GPT cached generation |
|---|---:|---:|
| Total cycles | 97,853 | 72,525 |
| FFN, all invocations | 67,700 (69.19%) | 41,500 (57.22%) |
| Attention stage, including output projection | 23,035 | 17,520 |
| LN1 + LN2 | 1,848 | 1,120 |
| Transformer FINISH | 2 | 20 |
| Top-level work outside active transformer states | 5,268 | 12,365 |
| Latency at 100 MHz | 0.97853 ms/inference | 0.72525 ms/5 new tokens |

These categories sum to total cycles. Head-0 counters overlap attention and must not be added again. The four heads execute concurrently. Stage profiles come from a separate read-only observer; design RTL is unchanged.

GPT outputs occur at cycles 39,255, 47,572, 55,889, 64,206 and 72,523. At 100 MHz:

- First-output latency: **0.39255 ms**.
- Steady decode spacing: **8,317 cycles**, or **12,023.57 new tokens/s**.
- End-to-end throughput, including prompt processing: **6,894.17 new tokens/s**.
- BERT throughput: **1,021.94 inferences/s**.

The six supplied prompt tokens are not generated output. The current GPT test exercises cached mode only, despite older comments claiming a cache-off comparison. Its Icarus workaround reads DUT token storage hierarchically; it does not verify external unpacked-array propagation in another simulator. These tests establish correctness for the retained workload, not dataset-level model accuracy.

## Best four optimization experiments

| Rank | Change shared by BERT and GPT | Evidence / expected benefit | Cost and correctness condition |
|---|---|---|---|
| **1 — throughput** | **Two-way FFN reduction parallelism (`K_PAR=2`)** | FFN dominates cycles yet occupies only 3,141 BERT / 3,139 GPT hierarchical LUTs. Ideal ceilings if the complete stage halves: **1.53× BERT**, **1.40× GPT full-run**, **1.33× steady GPT decode**, at unchanged clock | Double multiplication throughput and weight-read width; repack memories and change addressing. Actual gain will be lower due to setup/drain overhead and any clock loss. Preserve exact accumulation/quantization. |
| **2 — clock speed** | **Retiming the existing exact softmax divider: sweep `DIV_CYCLES=6,8` from 4** | All 50 worst paths are in this divider. Six or eight cycles reduce the serial work per stage from six quotient steps to four or three | Six-cycle division adds 66 BERT cycles and 40 cycles to this GPT run, about 0.067%/0.055%. It helps throughput only if the usable clock rises. Retain exact floor division and verify routing. |
| **3 — area / DSP efficiency** | **Specialize softmax's fixed `×127`, `>>15` requantization** | Each 32-lane softmax has 64 DSPs, all in `u_post_proc`: **256 DSPs per model**, 40% of BERT's total and 57.14% of GPT's | Replace the general multiplier with explicitly sized shift/subtract arithmetic. Target removal of those 256 multiplier DSPs; new LUT/FF mapping must be measured. Preserve three-cycle valid/mask/raw alignment and rounding. This alone does not promise throughput improvement. |
| **4 — modest cycle reduction** | **Packed block-input transfers instead of scalar serialization** | BERT spends 4,352 cycles on two layer-input loads; steady GPT spends 204 cycles on three loads. Rough opportunity: **~4% BERT / ~2% GPT** | Transfer 16-byte words into compatible packed/banked input memories. Keep synchronous-read latency, residual copies and single-row handling correct. Full elimination is impossible because packed transfers still take cycles. |

### 1. FFN implementation sketch

Today `ffn_core.sv:171` uses `matmul_v2` at K_PAR=1: one activation and 16 weights per cycle. For K_PAR=2, supply two adjacent activations and 32 corresponding weights; retain 16 output lanes. Activation RAM already returns packed 16-byte words, so two adjacent lanes can be selected together. Repack each layer's W1/W2 ROM from 128-bit to 256-bit words with half the reduction-word depth.

In this engine, `k_dim`, `a_addr`, `b_addr` and group strides count **packed reduction words**, not the original scalar dimension when K_PAR>1. Change the FC1/FC2 reduction counts, row strides, layer offsets, lane selection and pipeline alignment together. Setting only `.K_PAR(2)` is incorrect. `mac_tree_array` adds a pipeline stage. Preserve INT32 accumulation and apply bias/rounding only at the original boundaries.

The current FFN arithmetic is largely LUT-mapped: BERT's FFN has 32 DSPs in its post-processing block; GPT's FFN has none. Therefore doubling product lanes does **not** imply a predictable exact DSP-count increase. Inspect actual LUT/DSP inference after synthesis.

The speedup ceilings use `1/((1-f)+f/2)`. For steady GPT, FFN consumes 4,150 of 8,317 cycles. A realistic experiment must measure both cycle count and clock: throughput ratio is `(old_cycles/new_cycles)*(new_frequency/old_frequency)`.

### 2. Divider experiment and reciprocal alternative

The existing implementation already has max/sum trees and a four-cycle iterative divider; do not propose those as new work. Sweep 4/6/8 cycles in isolated configurations, keeping memories and all other RTL identical. The added cycles are small because softmax-stage occupancy is only 693 BERT cycles and 420 GPT cycles, including surrounding work.

A more ambitious alternative is a reciprocal computed once per row followed by per-lane multiplication. A plain approximate reciprocal is not bit-exact. To preserve outputs, prove a reciprocal-error bound and correct the quotient when required, then exhaustively compare legal numerator/denominator pairs. Do not replace the exponent base or alter the golden model merely to make a changed implementation pass. This alternative is inspired by reciprocal-based normalization in Softermax; divider retiming itself is our engineering proposal.

### 3. Fixed softmax scaling experiment

For a valid quotient `q` in `[0,32768]`, the current result is:

```
min(127, (q * 127 + 16384) >> 15)
```

Implement multiplication exactly as `(q << 7) - q`, using a **23-bit intermediate** so the shift does not overflow, then preserve round-half-up and saturation. The final sum fits the proven bounds; do not use a 16-bit shift expression. Keep the raw quotient output zero-extended and preserve valid, mask and busy timing. Specialize only when MULT=127 and SHIFT=15; retain the generic path for other parameter values.

Exhaustively test all 32,769 legal quotient values, plus masks, zero-denominator handling and consecutive transactions. Then rerun both full tops. If all 256 multiplier DSPs are eliminated without new DSP use, totals would become 384 BERT / 192 GPT; these are **targets, not synthesized optimization results**. This is a direct simplification identified from our RTL and hierarchy reports, not a claimed FlightLLM invention.

## Research supporting the choices

Primary-source search focused on FPGA transformer compute organization, nonlinear hardware, and data movement. Full-text architecture/evaluation sections were inspected for the three papers below. We compare mechanisms, not headline speedups across different platforms.

| Work | Verified setup and evidence | Transfer to this design | Important limitation |
|---|---|---|---|
| [FlightLLM: Efficient Large Language Model Inference with a Complete Mapping Flow on FPGAs](https://arxiv.org/html/2401.03868v2), Shulin Zeng, Jun Liu, Guohao Dai et al., FPGA 2024, DOI 10.1145/3626202.3637562 | Real U280 implementation; OPT-6.7B/LLaMA2-7B, batch 1; VHK158 evaluation is simulated | Match reduction parallelism to memory delivery; retain intermediate activations and fuse transfers | Our small models already fit on chip. Dense K_PAR=2 is a general adaptation, not its distinctive configurable sparse DSP-chain contribution. HBM savings do not transfer directly. |
| [ProTEA: Programmable Transformer Encoder Acceleration on FPGA](https://arxiv.org/html/2409.13975v1), Ehsan Kabir, Jason D. Bakos, David Andrews, Miaoqing Huang, 2024 preprint marked accepted to SC24 Workshop Proceedings | U55C runtime evaluation, 8-bit fixed point, reported 200 MHz; much larger encoder configurations | Tune FFN unrolling and memory partitioning together, independently of attention | HLS and different dimensions/platform; its reported acceleration ratios are not predictions for this RTL. |
| [Softermax: Hardware/Software Co-Design of an Efficient Softmax for Transformers](https://arxiv.org/html/2103.09301v1), Jacob R. Stevens, Rangharajan Venkatesan, Steve Dai, Brucek Khailany, Anand Raghunathan, DAC 2021 | HLS/ASIC synthesis and power analysis, TSMC 7 nm; BERT Base/Large with quantization-aware fine-tuning | Reciprocal-plus-multiply normalization and carefully bounded integer nonlinear hardware | Base-2 exponentials and approximate reciprocal change arithmetic; its ASIC energy results do not establish FPGA throughput gains here. |

Structured 2:4 FFN sparsity remains a higher-risk research alternative: it requires pruning/fine-tuning, compressed indices and a sparse schedule. Zero weights alone do not accelerate the current dense engine. AWQ/SmoothQuant-style compression and FlashAttention are lower priorities for this already-INT8, 32-token, on-chip baseline.

The historical routed BERT result in `TRANSFORMER_BENCHMARK.md` had a LayerNorm layer-select fan-out bottleneck. That is **not** the fresh post-synthesis bottleneck; different recovered weights can also change constant propagation. Keep local parameter registers/driver replication as a routing follow-up, supported by [AMD UG949](https://docs.amd.com/r/2021.1-English/ug949-vivado-design-methodology/Use-Physical-Optimization), rather than claiming a measured gain now.

## Model recovery and reproducibility

The workspace initially lacked model memories. Retained exports were recovered from the configured IITD server's `~/Hardware-Project-benchmark/system_verilog/mem/{sst2,tinystories}/`. Both were from older quantization conventions:

- **BERT:** 65 golden mismatches. The old export used projection MULT=1/SHIFT=1; current RTL uses calibrated 35/2^14 and FC1=39/2^14. The unchanged trained checkpoint was recovered and re-exported with the current `train_bert.py --export-only`, preserving input tokens. No retraining occurred. Exporter/checkpoint/input hashes, package versions and export log are retained. New Python logits `[-39181,33806]` match RTL.
- **GPT:** five generated-token mismatches. All legacy LayerNorm gamma entries were 1 and beta entries 0. After checking that convention against the old exporter, identity gamma was migrated to current Q3.4 encoding 16. Matrix weights, biases and prompt remain byte-identical. The existing Python integer model independently regenerated exactly the original 11-token sequence; only three gamma files changed. `restore_gpt_export.py`, before/after hashes and log are retained.

The initial failed tests and old memories remain in `benchmark_results/transformers_20261031/` as diagnostic evidence. The initial synthesis using incompatible tables was stopped and excluded. Accepted results use only `transformers_20261031_current/` and the matching remote snapshot. Do not treat differences from historical tables as optimization deltas.

Reproduce local verification with a **new** output directory:

```bash
python3 system_verilog/python/benchmark_transformers.py simulate \
  --out benchmark_results/<new_run>
```

For a matching Git checkout on a Vivado host, the same runner supports `synth` mode and requires matching successful simulation manifests. For an isolated remote snapshot, verify source/memory hashes against local simulation and invoke:

```bash
source /tools/Xilinx/Vivado/2022.1/settings64.sh
mkdir -p <out>
vivado -mode batch -log <out>/vivado.log -journal <out>/vivado.jou \
  -source system_verilog/vivado/benchmark_transformers.tcl \
  -tclargs xcu250-figd2104-2L-e bert_encoder_top 16 10.0 <out>
# Repeat for gpt_decoder_top with a separate output directory.
```

The reusable skill is [benchmark-transformers](../.agents/skills/benchmark-transformers/SKILL.md). It documents model recovery, source hashing, cycle accounting, remote execution and timing limitations. Both new scripts were exercised in this investigation; skill validation passed. Future optimization comparisons should change one feature at a time, retain these model tables, pass correctness tests and report absolute resources, cycles and timing before percentage gains.
