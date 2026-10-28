# LeNet Baseline Benchmark

This is the optimization baseline for the complete `lenet` RTL top. Every row is synthesized directly; no layer/module extrapolation is used.

## Baseline configuration

- Source revision: `a3781c0cc372f8ba23e17436d4e3cc14fde4c5ee` (`baseline`)
- FPGA: `xcu250-figd2104-2L-e`
- Tool: Vivado 2022.1, build 3526262
- Clock constraint: 10.000 ns (100 MHz)
- Synthesis top: `lenet`
- Sweep: `P = 1, 2, 4, 8, 16, 32`
- Inputs and weights: deterministic offline LeNet fixture generated independently for each `P`
- Functional testbench: `system_verilog/tb/tb_lenet.sv`
- Remote result directory: `~/Hardware-Project-lenet-baseline/benchmark_results/lenet_baseline_a3781c0_xcu250_2L_100mhz/`

The generator repacks all ten ROM images for each lane count. The synthesis script passes every ROM filename explicitly, preventing empty default memories from being optimized away.

## Functional baseline

All configurations produced the same expected logits:

```text
[3584, -1, -3586, 3587, 2, -3583, 3581, -4, -3580, 3584]
```

| P | Result | Cycles | Latency at 100 MHz (ms) | Speedup vs P=1 |
|---:|---|---:|---:|---:|
| 1 | PASS | 426,922 | 4.26922 | 1.000x |
| 2 | PASS | 213,934 | 2.13934 | 1.996x |
| 4 | PASS | 117,870 | 1.17870 | 3.622x |
| 8 | PASS | 59,510 | 0.59510 | 7.174x |
| 16 | PASS | 40,876 | 0.40876 | 10.444x |
| 32 | PASS | 38,916 | 0.38916 | 10.970x |

Cycles cover accelerator execution and exclude host-side input loading.

### Layer/stage cycle breakdown

Stage boundaries come from the `tb_lenet.sv` state-transition trace. Convolution values include their two-cycle post-processing drain. The five control cycles are the initial/start transitions not assigned to a compute stage.

| P | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 118,394 | 7,057 | 240,110 | 2,401 | 48,011 | 10,092 | 852 | 5 | 426,922 |
| 2 | 59,594 | 3,529 | 120,110 | 1,201 | 24,011 | 5,052 | 432 | 5 | 213,934 |
| 4 | 39,994 | 2,353 | 60,110 | 601 | 12,011 | 2,532 | 264 | 5 | 117,870 |
| 8 | 20,394 | 1,177 | 30,110 | 301 | 6,011 | 1,332 | 180 | 5 | 59,510 |
| 16 | 20,394 | 1,177 | 15,110 | 151 | 3,211 | 732 | 96 | 5 | 40,876 |
| 32 | 20,394 | 1,177 | 15,110 | 151 | 1,611 | 372 | 96 | 5 | 38,916 |

Conv1 stops scaling beyond `P=8` because it has six output channels. Conv2 stops beyond `P=16` because it has sixteen, and FC2 is capped by its ten outputs. Only Conv3 and FC1 materially improve at `P=32`, so total speedup is nearly saturated.

## Direct post-synthesis results

| P | LUT | FF | BRAM tiles | DSP | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Provenance |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | 2,449 | 2,101 | 23.5 | 7 | +2.187 | 7.813 | 127.99 | Met | 3.008 | Fresh run |
| 2 | 3,415 | 2,683 | 27 | 17 | +2.125 | 7.875 | 126.98 | Met | 3.045 | Fresh run |
| 4 | 5,280 | 4,056 | 33 | 33 | +1.899 | 8.101 | 123.44 | Met | 3.113 | Fresh run |
| 8 | 9,151 | 6,825 | 40.5 | 64 | -0.656 | 10.656 | 93.84 | Missed | 3.235 | Fresh run |
| 16 | 16,163 | 11,813 | 50.5 | 128 | -9.152 | 19.152 | 52.21 | Missed | Not measured | Existing direct run |
| 32 | 29,912 | 22,239 | 70 | 256 | -26.380 | 36.380 | 27.49 | Missed | Not measured | Existing direct run |

`Critical path = 10.000 - WNS`. `Estimated Fmax = 1000 / critical path`. These are post-synthesis, pre-place-and-route estimates. Vectorless power is a low-confidence Vivado estimate, not measured board power. The `P=16` and `P=32` resource/timing rows are reused from the direct full-top measurements in `BENCHMARKS.md`; they have the same revision, lane-packed memories, part, clock, Vivado version, and synthesis flow. They are measurements, not extrapolations. The newly started `P=16` rerun was cancelled at the user's request before power reporting, and `P=32` was not rerun.

### Baseline observations

- The 100 MHz constraint is met through `P=4`; `P=8` is the first failing point.
- `P=8` gives the lowest cycle/Fmax-combined latency among these direct measurements. Wider configurations save relatively few cycles while their critical paths grow sharply.
- From `P=16` to `P=32`, cycles improve only 4.8%, while LUTs rise 85.1%, FFs 88.3%, BRAM 38.6%, and DSPs 100%.

## Reproduction

Prepare and functionally verify all memory packings with the project skill:

```bash
.agents/skills/benchmark-lenet/scripts/prepare_sweep.sh
```

Then run each complete top on the Vivado host:

```bash
for p in 1 2 4 8 16 32; do
  out="benchmark_results/lenet_baseline_a3781c0_xcu250_2L_100mhz/p${p}"
  mkdir -p "$out"
  vivado -mode batch \
    -log "$out/vivado.log" \
    -journal "$out/vivado.jou" \
    -source system_verilog/vivado/benchmark_module_synth.tcl \
    -tclargs xcu250-figd2104-2L-e lenet "$p" 10.0 "$out"
done
```

Each point retains the checkpoint, utilization, hierarchical utilization, timing, high-fanout, clock-utilization, vectorless-power, summary CSV, log, and journal artifacts.

## Optimization comparison rules

An optimization result is comparable only when it uses the same part, clock constraint, Vivado version, lane-specific memories, and synthesis flow. It must pass the matching self-checking RTL simulation before its synthesis numbers are accepted. Report both absolute values and percentage changes against the corresponding baseline `P` row.

## Priority 1: counter-based convolution addresses

Working-tree RTL based on `1d4b21970398934b457601618c30a0eb6368becc` replaces the divisions and remainders in the `convLayer` im2col decoder with bounded counters for output position, kernel position, and input channel. Registered row/window bases and a kernel offset advance the HWC image address. The `matmul_v2` engine exports issue and row-advance strobes to keep the counters aligned with its existing reduction schedule. A registered padding flag aligns zero padding with the synchronous input RAM response. For power-of-two `P`, scalar row/lane extraction and result-group indexing in `lenet`, `mlp_core`, and `convLayer` use constant shifts and masks; other `P` values retain their existing quotient/remainder mapping. The final address is formed from registered counter state and presented to the synchronous RAM in the same cycle, preserving the original pipeline latency.

The independent `tb_conv_address_counter.sv` compares every issued address and RAM-response padding value with the original mathematical HWC mapping. It passes for a padded, strided `7x8x3` case at `P=4` and `P=6`, plus the Conv2 `14x14x6` (`30,000` requests at `P=8`) and Conv3 `5x5x16` (`3,200` requests at `P=16`) shapes. The full `tb_lenet.sv` sweep uses regenerated, lane-packed ROMs at `P=1, 2, 4, 8, 16`; `P=32` is excluded by request.

| P | Functional result | Cycles | 100 MHz latency (ms) | Cycle change vs baseline |
|---:|---|---:|---:|---:|
| 1 | PASS | 426,922 | 4.26922 | 0.0% |
| 2 | PASS | 213,934 | 2.13934 | 0.0% |
| 4 | PASS | 117,870 | 1.17870 | 0.0% |
| 8 | PASS | 59,510 | 0.59510 | 0.0% |
| 16 | PASS | 40,876 | 0.40876 | 0.0% |

Stage cycles come from the `tb_lenet.sv` state-transition trace. The five control cycles and convolution drain cycles use the same accounting as the baseline; every row sums to its total.

| P | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 118,394 | 7,057 | 240,110 | 2,401 | 48,011 | 10,092 | 852 | 5 | 426,922 |
| 2 | 59,594 | 3,529 | 120,110 | 1,201 | 24,011 | 5,052 | 432 | 5 | 213,934 |
| 4 | 39,994 | 2,353 | 60,110 | 601 | 12,011 | 2,532 | 264 | 5 | 117,870 |
| 8 | 20,394 | 1,177 | 30,110 | 301 | 6,011 | 1,332 | 180 | 5 | 59,510 |
| 16 | 20,394 | 1,177 | 15,110 | 151 | 3,211 | 732 | 96 | 5 | 40,876 |

### Direct post-synthesis optimization results

Vivado 2022.1 synthesized the complete `lenet` top sequentially at the same XCU250 part and 10.000 ns constraint as the baseline. The ten ROM files for every `P` are byte-identical to the retained baseline snapshot (`diff -qr` returned no differences). Every run completed with no errors or critical warnings. The source snapshot contains the working-tree RTL based on `1d4b219`, not an unmodified Git commit; its archive SHA-256 is `c160dfbefbacd0bc7519d9e8959df4e51314fea76a6720f740e94ee3bdd9b976`.

| P | LUT | LUT use, baseline → new (% of FPGA) | FF | FF use, baseline → new (% of FPGA) | BRAM tiles | DSP | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 2,065 | 0.142 → 0.120 | 2,198 | 0.061 → 0.064 | 23.5 | 7 | +4.504 | 5.496 | 181.95 | Met | 3.000 | 2.34636 |
| 2 | 3,039 | 0.198 → 0.176 | 2,780 | 0.078 → 0.080 | 27 | 17 | +5.171 | 4.829 | 207.08 | Met | 3.036 | 1.03309 |
| 4 | 4,892 | 0.306 → 0.283 | 4,153 | 0.117 → 0.120 | 33 | 33 | +4.888 | 5.112 | 195.62 | Met | 3.100 | 0.60255 |
| 8 | 8,761 | 0.530 → 0.507 | 6,922 | 0.197 → 0.200 | 40.5 | 64 | -0.656 | 10.656 | 93.84 | Missed | 3.219 | 0.63414 |
| 16 | 15,772 | 0.935 → 0.913 | 11,910 | 0.342 → 0.345 | 50.5 | 128 | -9.152 | 19.152 | 52.21 | Missed | 3.429 | 0.78286 |

LUT and FF use are percentages of the XCU250's 1,728,000 available CLB LUTs and 3,456,000 available CLB registers, respectively, calculated from the baseline and new counts. They measure device capacity consumed; WNS and the path reports identify the timing bottleneck. `Critical path = 10.000 - WNS`; estimated Fmax is `1000 / critical path`. Estimated latency at Fmax combines that post-synthesis clock estimate with the measured cycles above. It is not routed or board-measured latency. Power is Vivado's vectorless estimate, not a board measurement.

### Capacity for parallel LeNet copies

The table below divides the XCU250's total LUT, FF, BRAM, and DSP capacities by one LeNet instance's measured usage, then takes the smallest whole-number result. These are resource-arithmetic upper bounds; placement, routing, interfaces, memory bandwidth, and power can lower the achievable count. In particular, `P=8` and `P=16` still miss the 100 MHz constraint.

| P | LUT-limited copies, baseline → new | FF-limited copies, baseline → new | BRAM-limited copies | DSP-limited copies | Ideal overall copies, baseline → new | Limiting resource | BRAM per copy (% of device) | Estimated Fmax (MHz), baseline → new | Max inferences/s at estimated Fmax, baseline → new | Max inferences/s at 100 MHz |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 705 → 836 | 1,644 → 1,572 | 114 | 1,755 | 114 → 114 | BRAM | 0.87% | 127.99 → 181.95 | 34,177 → **48,586** (+42.2%) | 26,703 |
| 2 | 506 → 568 | 1,288 → 1,243 | 99 | 722 | 99 → 99 | BRAM | 1.00% | 126.98 → 207.08 | 58,763 → **95,829** (+63.1%) | 46,276 |
| 4 | 327 → 353 | 852 → 832 | 81 | 372 | 81 → 81 | BRAM | 1.23% | 123.44 → 195.62 | 84,829 → **134,428** (+58.5%) | 68,720 |
| 8 | 188 → 197 | 506 → 499 | 66 | 192 | 66 → 66 | BRAM | 1.51% | 93.84 → 93.84 | 104,078 → **104,078** (+0.0%) | n/a (misses 100 MHz) |
| 16 | 106 → 109 | 292 → 290 | 53 | 96 | 53 → 53 | BRAM | 1.88% | 52.21 → 52.21 | 67,701 → **67,701** (+0.0%) | n/a (misses 100 MHz) |

`Max inferences/s = ideal overall copies × estimated Fmax / cycles per image`. The cycle counts are identical in the baseline and Priority 1. Every copy runs its own image (batch 1 per copy) with no host or memory-bandwidth limit, so this is an upper bound for a chip filled with LeNets. The 100 MHz column applies only where 100 MHz is met. The XCU250 provides 1,728,000 CLB LUTs, 3,456,000 CLB registers, 2,688 BRAM tiles and 12,288 DSPs.

The extra 97 FFs per instance reduce FF-only replication capacity slightly, but FFs remain far from the limiting resource. LUT savings increase LUT-only capacity. Since BRAM use did not change, the ideal overall copy count does not increase at any measured P. The throughput gain therefore comes entirely from the higher estimated Fmax at `P<=4`, and `P=4` is the best Priority 1 chip-filling point (134,428 inferences/s).

| P | LUT change vs baseline | FF change vs baseline | BRAM / DSP change | WNS change (ns) | Estimated Fmax change | Estimated latency change |
|---:|---:|---:|---|---:|---:|---:|
| 1 | -384 (-15.68%) | +97 (+4.62%) | 0 / 0 | +2.317 | +42.16% | -29.66% |
| 2 | -376 (-11.01%) | +97 (+3.62%) | 0 / 0 | +3.046 | +63.08% | -38.68% |
| 4 | -388 (-7.35%) | +97 (+2.39%) | 0 / 0 | +2.989 | +58.47% | -36.90% |
| 8 | -390 (-4.26%) | +97 (+1.42%) | 0 / 0 | 0.000 | 0.00% | 0.00% |
| 16 | -391 (-2.42%) | +97 (+0.82%) | 0 / 0 | 0.000 | 0.00% | 0.00% |

The removed decoder was the baseline critical path at `P=1` and `P=2`, from the Conv1 reduction counter to the input RAM address. Their new worst paths run from the Conv3 weight ROM to a MAC accumulator. At `P=4`, the new worst path is already in the final class-selection logic.

At `P=8`, the critical path did not improve because the address decoder is absent from the worst path. Both baseline and optimized timing reports identify the **same** path from `fc2/u_post/out_group_raw_reg[0][1]` to `best_class_reg[0]/CE`: 39 logic levels, 10.415 ns data-path delay, and −0.656 ns WNS. Of that delay, 7.939 ns is estimated routing (76.2%). The `lenet.sv` class-selection loop compares the P final logits and updates `next_best`/`next_class` through a priority chain in one clock cycle; this optimization leaves that logic intact. `P=16` has the same class-selection bottleneck and unchanged −9.152 ns WNS. The routing component in these post-synthesis reports is Vivado's estimate for unplaced nets.

Under the post-synthesis Fmax estimate, `P=4` now has the lowest single-image latency (0.60255 ms), narrowly ahead of `P=8` (0.63414 ms). Routing may change that ranking.

Raw artifacts are retained locally under `benchmark_results/lenet_priority1_1d4b219_xcu250_2L_100mhz/` and on the Vivado host under `~/Hardware-Project-lenet-priority1/benchmark_results/lenet_priority1_1d4b219_xcu250_2L_100mhz/`. Each `P` directory contains the checkpoint, utilization and timing reports, vectorless power report, CSV summary, log, and journal. The transferred artifact archive SHA-256 is `794e266629ebd9f031c48d870925eb2bc4ceca45e0c09ef94af5f11959648bc5`.

Reproduce the functional sweep with `.agents/skills/benchmark-lenet/scripts/prepare_sweep.sh 1 2 4 8 16`. On the Vivado host, source `/tools/Xilinx/Vivado/2022.1/settings64.sh` and run `benchmark_module_synth.tcl` as shown in the baseline reproduction section for those five P values, using the optimization result directory above. The `P=32` optimization point was intentionally omitted.

## Priority 2: reduction parallelism (`K_PAR`)

Working-tree RTL based on `b966d7948b93fb292f6373ddb0fc8c944dca4697` (Priority 1 RTL; the intervening commit changes only analysis scripts and results) adds a second parallelism dimension to the three convolution engines. `P` still selects simultaneous output channels; `K_PAR` selects how many reduction terms each output lane consumes per cycle. The FC layers are unchanged (`K_PAR=1`).

### Design

- **Reduction order.** Within one kernel row, the `KERNEL*IN_C` HWC terms are contiguous in the activation buffer (5, 30 and 80 terms for Conv1/2/3). `convLayer` walks each kernel row in chunks of `K_PAR` contiguous terms using bounded `kernel_y` and `chunk` counters. A chunk never crosses a kernel row. The matrix engine's reduction length becomes `KERNEL*ceil(KERNEL*IN_C/K_PAR)`. When `K_PAR` does not divide the row, the last chunk's unused lanes are zeroed by a registered chunk mask aligned with the synchronous RAM response. `K_PAR=5` divides all three row lengths, so it has no masked lanes.
- **Activation fetch.** The input image RAM and the pong buffer, which feed Conv1 and Conv2/Conv3, gain a second read port (`packed_row_ram_2r`) that reads the packed row after the addressed one. `lenet` selects `K_PAR` adjacent lanes from the two rows, starting at the scalar address's lane. This is why the top caps the value at `KP = min(K_PAR, P+1)`: `P=1` runs `K_PAR=2`, `P=2` runs `K_PAR=3`, and `P>=4` runs the requested 5. Scalar address mapping is unchanged.
- **Weights.** Conv weight ROM rows are widened to `K_PAR*P` bytes, ordered as output group → kernel row → chunk. Term `i` of the chunk occupies lanes `i*P .. i*P+P-1`. Masked terms are stored as zero. `gen_lenet_golden.py --kpar K` produces this layout; `--kpar 1` reproduces the previous ROMs byte for byte.
- **Arithmetic.** `mac_tree_array` forms `P*K_PAR` INT8×INT8 products, sums each lane's `K_PAR` products into a registered `2*8+clog2(K_PAR)+1`-bit tree result, and then adds that result to the unchanged INT32 accumulator. The 5-term tree magnitude is at most 81,920, which fits its 20-bit width. The worst-case Conv3 reduction is 400×16,384 plus bias, far below 2³¹, so the INT32 accumulator is unchanged. The tree register adds one pipeline stage, which `matmul_v2` absorbs with one extra result-alignment stage when `K_PAR>1`. Rounding, saturation and post-processing are unchanged. `matmul_v2` defaults to `K_PAR=1`, which keeps the existing `mac_array` path, so the MLP, attention and FFN users are not affected.
- **Restriction.** `K_PAR>1` requires `PADDING=0`, which all LeNet convolutions satisfy, and dense mode (`ZERO_SKIP=0`). Both are checked at elaboration.

### Functional verification

1. **Default fixture, K_PAR=5.** `tb_lenet.sv` passes at `P=1, 2, 4, 8, 16` with the same expected logits as the baseline, `[3584, -1, -3586, 3587, 2, -3583, 3581, -4, -3580, 3584]`.
2. **K_PAR=1 regression.** At `P=8` and `P=16`, `K_PAR=1` reproduces the Priority 1 cycle counts exactly (59,510 and 40,876).
3. **Differential test with a random fixture.** The default fixture's weights do not depend on the reduction index (`(k*3+...)%3` cancels `k`), so it cannot detect a mis-ordered reduction. A new `--seed` generator option produces random k-dependent weights, biases and inputs, and a new `+dump=<file>` testbench option records every raw INT32 output group of Conv1, Conv2, Conv3, FC1 and FC2. With seed 7, the `K_PAR=5` dumps are **identical** to the `K_PAR=1` dumps at every P: 6,518 / 3,259 / 2,022 / 1,012 / 899 groups at `P=1/2/4/8/16`.
4. **Pool → Conv layout defect, found and fixed.** Before the fix, on the random fixture the Python golden matched the RTL at `P=1` and `P=2` but **not** at `P=4, 8, 16`, for both `K_PAR=1` and `K_PAR=5`. Pool1 wrote one row per `(position, channel group)`, while Conv2 reads compact scalar HWC rows (`row = addr/P`). The two layouts agree only when `P` divides 6. Conv3 was unaffected because `P` divides 16. The deterministic fixture hid the defect because its weights ignore the reduction index and the activations saturate. **Fix:** `poolWrapper` has a new `COMPACT_OUT` parameter, which `lenet` sets for both pools. When the channel count is not a multiple of `P`, each pooled group's valid lanes are appended to a `P`-lane packing buffer, and a compact row is written whenever `P` values are ready. When it is a multiple (Pool2 at every swept P, and Pool1 at `P=1, 2`), the layouts already agree and the original path is used unchanged. A final flush cycle is generated only if the last group would straddle a row boundary, which never happens for LeNet, so **all cycle counts are unchanged**. `audioCNN` translates the grouped layout itself and keeps the default (`COMPACT_OUT=0`). **After the fix**, random fixture seed 7 matches the Python golden at every `P = 1, 2, 4, 8, 16`, for both `K_PAR=1` and `K_PAR=5`. Seeds 11 (`P=4, 16`) and 23 (`P=8, 16`) also pass, the `K_PAR=1`/`K_PAR=5` raw dumps remain identical, and the default-fixture sweep still passes with unchanged cycle counts.

### Cycles (`K_PAR=5`)

| P | Effective K_PAR | Result | Cycles | 100 MHz latency (ms) | Priority 1 cycles | Cycle change | Speedup |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 2 | PASS | 235,885 | 2.35885 | 426,922 | -44.75% | 1.810x |
| 2 | 3 | PASS | 82,757 | 0.82757 | 213,934 | -61.32% | 2.585x |
| 4 | 5 | PASS | 28,913 | 0.28913 | 117,870 | -75.47% | 4.077x |
| 8 | 5 | PASS | 15,033 | 0.15033 | 59,510 | -74.74% | 3.959x |
| 16 | 5 | PASS | 10,639 | 0.10639 | 40,876 | -73.97% | 3.842x |

| P | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 71,355 | 7,057 | 120,111 | 2,401 | 24,012 | 10,092 | 852 | 5 | 235,885 |
| 2 | 24,315 | 3,529 | 40,111 | 1,201 | 8,112 | 5,052 | 432 | 5 | 82,757 |
| 4 | 8,635 | 2,353 | 12,111 | 601 | 2,412 | 2,532 | 264 | 5 | 28,913 |
| 8 | 4,715 | 1,177 | 6,111 | 301 | 1,212 | 1,332 | 180 | 5 | 15,033 |
| 16 | 4,715 | 1,177 | 3,111 | 151 | 652 | 732 | 96 | 5 | 10,639 |

Stage cycles use the same `tb_lenet.sv` trace accounting as the baseline; every row sums to its total. Convolution stages now cost one extra drain cycle (tree register).

### K_PAR sweep at P=8 and P=16 (cycles)

Every point passes the default-fixture `tb_lenet.sv` with ROMs regenerated for that `K_PAR`. These are simulation results only; only `K_PAR=5` was synthesized.

**P=8**

| K_PAR | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total | Speedup vs K_PAR=1 | Conv share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20,394 | 1,177 | 30,110 | 301 | 6,011 | 1,332 | 180 | 5 | 59,510 | 1.000x | 95.0% |
| 2 | 12,555 | 1,177 | 15,111 | 301 | 3,012 | 1,332 | 180 | 5 | 33,673 | 1.767x | 91.1% |
| 3 | 8,635 | 1,177 | 10,111 | 301 | 2,037 | 1,332 | 180 | 5 | 23,778 | 2.503x | 87.4% |
| 4 | 8,635 | 1,177 | 8,111 | 301 | 1,512 | 1,332 | 180 | 5 | 21,253 | 2.800x | 85.9% |
| 5 | 4,715 | 1,177 | 6,111 | 301 | 1,212 | 1,332 | 180 | 5 | 15,033 | 3.959x | 80.1% |
| 6 | 4,715 | 1,177 | 5,111 | 301 | 1,062 | 1,332 | 180 | 5 | 13,883 | 4.287x | 78.4% |
| 8 | 4,715 | 1,177 | 4,111 | 301 | 762 | 1,332 | 180 | 5 | 12,583 | 4.729x | 76.2% |
| 10 (runs as 9) | 4,715 | 1,177 | 4,111 | 301 | 687 | 1,332 | 180 | 5 | 12,508 | 4.758x | 76.1% |

**P=16**

| K_PAR | Conv1 | Pool1 | Conv2 | Pool2 | Conv3 | FC1 | FC2 | Control | Total | Speedup vs K_PAR=1 | Conv share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20,394 | 1,177 | 15,110 | 151 | 3,211 | 732 | 96 | 5 | 40,876 | 1.000x | 94.7% |
| 2 | 12,555 | 1,177 | 7,611 | 151 | 1,612 | 732 | 96 | 5 | 23,939 | 1.708x | 91.0% |
| 3 | 8,635 | 1,177 | 5,111 | 151 | 1,092 | 732 | 96 | 5 | 16,999 | 2.405x | 87.3% |
| 4 | 8,635 | 1,177 | 4,111 | 151 | 812 | 732 | 96 | 5 | 15,719 | 2.600x | 86.3% |
| 5 | 4,715 | 1,177 | 3,111 | 151 | 652 | 732 | 96 | 5 | 10,639 | 3.842x | 79.7% |
| 6 | 4,715 | 1,177 | 2,611 | 151 | 572 | 732 | 96 | 5 | 10,059 | 4.064x | 78.5% |
| 8 | 4,715 | 1,177 | 2,111 | 151 | 412 | 732 | 96 | 5 | 9,399 | 4.349x | 77.0% |
| 10 | 4,715 | 1,177 | 1,611 | 151 | 332 | 732 | 96 | 5 | 8,819 | 4.635x | 75.5% |

Observations:

- **Conv1 saturates at K_PAR=5.** Each 5-term kernel row needs at least one cycle, so Conv1 costs 784 positions × (5 chunks + 1 row-setup cycle) ≈ 4,715 cycles for any `K_PAR >= 5`. `K_PAR=4` is no better than 3 for Conv1 (two chunks per 5-term row). Beyond 5, the per-output `ROW` state of `matmul_v2` (one idle cycle per output position, about 1/6 of Conv1) and Pool1 (1,177) are the next fixed costs. Removing them belongs to Priority 3 (sliding window) and Priority 4 (fused pooling).
- **Conv2 and Conv3 keep scaling** with factors that divide 30 and 80. Above `K_PAR=5`, gains come only from them: at P=16, K_PAR=10 saves 1,820 more cycles (17%) but doubles the multiplier count again.
- **K_PAR=5 is the knee.** It is the smallest value that collapses Conv1, and it divides all three kernel-row lengths, so no product lane is wasted.

### Direct post-synthesis results (`K_PAR=5`)

Same part (`xcu250-figd2104-2L-e`), Vivado 2022.1, 10.000 ns constraint and `benchmark_module_synth.tcl` flow as the baseline. The script's new optional sixth argument passes `K_PAR=5` and selects the `benchmark_mem_sweeps/lenet/p<P>_k5/` ROMs. ROMs are regenerated from the same deterministic matrices in the K_PAR=5 layout, so their files differ from the Priority 1 snapshot by construction. Points ran sequentially. All five runs completed with no errors or critical warnings, and each log records all ten ROM initialization files.

| P | Effective K_PAR | LUT | FF | BRAM tiles | DSP | WNS (ns) | Critical path (ns) | Estimated Fmax (MHz) | 100 MHz status | Vectorless power (W) | Estimated latency at Fmax (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 2 | 2,383 | 2,172 | 25 | 7 | +5.442 | 4.558 | 219.39 | Met | 3.007 | 1.07516 |
| 2 | 3 | 4,062 | 2,846 | 28 | 17 | +4.599 | 5.401 | 185.15 | Met | 3.061 | 0.44697 |
| 4 | 5 | 8,841 | 4,389 | 39.5 | 33 | +4.666 | 5.334 | 187.48 | Met | 3.183 | 0.15422 |
| 8 | 5 | 16,557 | 7,389 | 56 | 64 | +0.103 | 9.897 | 101.04 | Met | 3.389 | 0.14878 |
| 16 | 5 | 31,471 | 13,030 | 71 | 128 | -10.335 | 20.335 | 49.18 | Missed | 3.757 | 0.21634 |

Change against the matching Priority 1 row:

| P | LUT change | FF change | BRAM change | DSP change | WNS change (ns) | Estimated Fmax change | Cycle change | Estimated latency change |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | +318 (+15.40%) | -26 (-1.18%) | +1.5 (+6.38%) | +0 (+0.00%) | +0.938 | +20.58% | -44.75% | -54.18% |
| 2 | +1,023 (+33.66%) | +66 (+2.37%) | +1 (+3.70%) | +0 (+0.00%) | -0.572 | -10.59% | -61.32% | -56.73% |
| 4 | +3,949 (+80.72%) | +236 (+5.68%) | +6.5 (+19.70%) | +0 (+0.00%) | -0.222 | -4.16% | -75.47% | -74.41% |
| 8 | +7,796 (+88.99%) | +467 (+6.75%) | +15.5 (+38.27%) | +0 (+0.00%) | +0.759 | +7.67% | -74.74% | -76.54% |
| 16 | +15,699 (+99.54%) | +1,120 (+9.40%) | +20.5 (+40.59%) | +0 (+0.00%) | -1.183 | -5.82% | -73.97% | -72.36% |

`Critical path = 10.000 - WNS`; estimated Fmax is `1000 / critical path`. Estimated latency at Fmax combines that post-synthesis estimate with the measured cycles. It is not a routed or board-measured latency.

Vivado maps the INT8 MACs and adder trees to LUT/CARRY8 logic, not DSPs, as it did for the baseline MACs. The reported DSPs belong to the `post_proc` requantization multipliers, so DSP count stays flat while LUTs absorb the extra products. At `P=2`, the new worst path runs from the Conv3 weight ROM through a lane's adder tree to its `sum_q` register (20 logic levels, 5.246 ns). At `P=4`, the worst path is again the unchanged final class-selection logic (`fc2/u_post/out_group_raw_reg` → `best_class_reg[0]/CE`, 19 logic levels, 5.093 ns, 73.7% estimated routing), not the new reduction datapath. The extra LUTs at `P=4` (+3,949) come from two places in the hierarchical report. Each conv `mac_tree_array` uses 1,084 LUTs, against 268 for a P=4 `mac_array` (about +2.4k for three engines). Each 160-bit-wide conv weight ROM also carries 700 LUTs of read logic, which accounts for most of the remainder. No Priority 1 hierarchical report is available on this account for a per-ROM before/after comparison. BRAM rises by 6.5 tiles, mostly in the wider weight ROMs and the second read port on the image and pong buffers.

At `P=8` the 100 MHz constraint is nominally met (+0.103 ns), but **not because of this optimization**. The worst path is the same unchanged class-selection path that failed in Priority 1 (`fc2/u_post/out_group_raw_reg[0][1]` → `best_class_reg[0]/CE`). This run reports 37 logic levels and 9.656 ns (75.1% estimated routing), against 39 levels and 10.415 ns before. The difference is Vivado optimizing and estimating that untouched logic differently in a larger netlist. The margin is too small to expect it to survive place-and-route. Pipelining the class-selection loop remains the fix for `P>=8`. At `P=16` the same path fails as in Priority 1, now with 79 logic levels, 20.180 ns of data-path delay and 75.7% estimated routing (WNS -10.335 ns, against -9.152 ns before). The reduction datapath is not the limiter: each Conv `mac_tree_array` uses 2,136 LUTs and each 320-bit conv weight ROM 1,400 LUTs of read logic, which together account for most of the +7,796 LUTs.

**Synthesis provenance after the layout fix.** At the user's request, the synthesis results above were **not rerun** after the Pool → Conv layout fix. At `P=1` and `P=2`, `COMPACT_OUT` elaborates to the original pool logic, so those netlists are logically unchanged. At `P=4, 8, 16`, Pool1 gains the packing buffer: a `P`-lane register, a fill counter, a row counter and a `2P`-lane append shifter. These rows therefore slightly understate LUT/FF for the fixed design. The extra logic is unmeasured. It adds registers and LUT logic but no memory arrays or multipliers, so the BRAM-limited copy counts should not change. The timing rows are likewise pre-fix, and the packer's own paths are unmeasured.

### Capacity for parallel LeNet copies (`K_PAR=5`)

This uses the same method as the Priority 1 table. Max copies is the smallest of the per-resource limits. `Max inferences/s = max copies × estimated Fmax / cycles per image`, an upper bound with batch 1 per copy and no host, I/O, routing or power limit. `P=16` misses 100 MHz, and `P=8` meets it only by 0.103 ns before routing.

| P | LUT-limited copies | FF-limited copies | BRAM-limited copies | DSP-limited copies | Max copies | Limiting resource | BRAM per copy (% of device) | Estimated Fmax (MHz) | Cycles | Per-copy inferences/s | Max inferences/s at estimated Fmax | Max inferences/s at 100 MHz |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 725 | 1,591 | 107 | 1,755 | **107** | BRAM | 0.93% | 219.39 | 235,885 | 930 | **99,520** | 45,361 |
| 2 | 425 | 1,214 | 96 | 722 | **96** | BRAM | 1.04% | 185.15 | 82,757 | 2,237 | **214,779** | 116,002 |
| 4 | 195 | 787 | 68 | 372 | **68** | BRAM | 1.47% | 187.48 | 28,913 | 6,484 | **440,923** | 235,188 |
| 8 | 104 | 467 | 48 | 192 | **48** | BRAM | 2.08% | 101.04 | 15,033 | 6,721 | **322,621** | 319,298 |
| 16 | 54 | 265 | 37 | 96 | **37** | BRAM | 2.64% | 49.18 | 10,639 | 4,622 | **171,024** | n/a (misses 100 MHz) |

### Trade-off: Priority 1 → Priority 2

| P | Max copies | Per-copy inferences/s | Max inferences/s at estimated Fmax | Single-image latency at estimated Fmax (ms) |
|---:|---:|---:|---:|---:|
| 1 | 114 → 107 (-6.1%) | 426 → 930 (2.18x) | 48,586 → 99,520 (**2.05x**) | 2.34636 → 1.07516 |
| 2 | 99 → 96 (-3.0%) | 968 → 2,237 (2.31x) | 95,829 → 214,779 (**2.24x**) | 1.03309 → 0.44697 |
| 4 | 81 → 68 (-16.0%) | 1,660 → 6,484 (3.91x) | 134,428 → 440,923 (**3.28x**) | 0.60255 → 0.15422 |
| 8 | 66 → 48 (-27.3%) | 1,577 → 6,721 (4.26x) | 104,078 → 322,621 (**3.10x**) | 0.63414 → 0.14878 |
| 16 | 53 → 37 (-30.2%) | 1,277 → 4,622 (3.62x) | 67,701 → 171,024 (**2.53x**) | 0.78286 → 0.21634 |

K_PAR costs 3–30% of the copies that fit on the chip, because the wider weight ROMs and second read ports add BRAM. Each copy, however, gets 2.2–4.3x faster, so the filled chip does 2.0–3.3x more inferences per second. `P=4, K_PAR=5` is the best chip-filling point (440,923 inferences/s, timing met with +4.666 ns of slack). `P=8` has the lowest single-image latency, but its timing margin is marginal.

### Bottleneck analysis (`K_PAR=5`)

| P | Replication bottleneck | Timing bottleneck (worst path) | Logic levels | Data-path delay (ns) | Estimated routing share | Largest cycle stage |
|---:|---|---|---:|---:|---:|---|
| 1 | BRAM (25 tiles) | Conv3 weight ROM → adder-tree `sum_q` | 16 | 4.403 | 32.8% | Conv2, 120,111 (50.9%) |
| 2 | BRAM (28 tiles) | Conv3 weight ROM → adder-tree `sum_q` | 20 | 5.246 | 32.4% | Conv2, 40,111 (48.5%) |
| 4 | BRAM (39.5 tiles) | `fc2` logits → `best_class` (class selection) | 19 | 5.093 | 73.7% | Conv2, 12,111 (41.9%) |
| 8 | BRAM (56 tiles) | `fc2` logits → `best_class` (class selection) | 37 | 9.656 | 75.1% | Conv2, 6,111 (40.7%) |
| 16 | BRAM (71 tiles) | `fc2` logits → `best_class` (class selection) | 79 | 20.180 | 75.7% | Conv1, 4,715 (44.3%) |

BRAM limits replication at every P, in both priorities. Timing is limited by the new reduction datapath only at `P<=2`; from `P=4` up, the unchanged class-selection loop is the limiter. Cycle time is still dominated by Conv2, and by Conv1 at `P=16`.

### Priority 2 conclusions

- `K_PAR=5` cuts cycles by 74–75% for `P>=4` and is bit-exact with the Priority 1 datapath (differential raw-output test).
- **Single-image latency:** the best estimated points are now `P=8` (0.14878 ms; its timing is marginal) and `P=4` (0.15422 ms, +4.666 ns slack). That is 3.9–4.0x faster than the previous best, Priority 1 `P=4` at 0.60255 ms. `P=16` is slower than both because the class-selection path limits it to 49 MHz.
- **Cost:** LUTs rise 15–100% and BRAM 4–41%, while DSPs are unchanged because the MACs are LUT-mapped. BRAM, the limiting resource for replication, admits fewer copies, but each copy is about 4x faster, so ideal whole-device throughput still rises 2.0–3.3x (+105% to +228%). `P=4, K_PAR=5` is the best throughput point.
- **Next bottlenecks:** (1) the unpipelined final class-selection loop limits Fmax from `P=8` up. (2) Conv1 is now 44% of `P=16` cycles and cannot shrink further with `K_PAR`. Its per-output `ROW` cycle and the separate Pool1 pass (Priorities 3/4) are the next targets. (3) BRAM is the replication limit at every point, so trimming BRAM (narrower conv weight rows, layout-aware buffers; Priority 5) directly raises chip-level inferences/s.

Raw artifacts are on the Vivado host under `~/Hardware-Project-lenet-priority2/benchmark_results/lenet_priority2_k5_b966d79_xcu250_2L_100mhz/` and locally under `benchmark_results/lenet_priority2_k5_b966d79_xcu250_2L_100mhz/`. Each `P` directory contains the checkpoint, utilization (flat and hierarchical), timing, high-fanout, clock-utilization and vectorless-power reports, the CSV summary, the log and the journal. The transferred source archive SHA-256 is `ba732adb94000647fc4b6febaa85f2482cf31fd508195d1dc42faea98ff7d4b2`; the returned artifact archive SHA-256 is `11a19f24fa3345b8c29f6216e5c04a5da4f694eac4f5ccfc64f82f73b6ad98e7`.

Reproduce with `K_PAR=5 .agents/skills/benchmark-lenet/scripts/prepare_sweep.sh 1 2 4 8 16`. Then, on the Vivado host, run the baseline command with `K_PAR` appended to the Tcl arguments: `-tclargs xcu250-figd2104-2L-e lenet <P> 10.0 <out> 5`.
