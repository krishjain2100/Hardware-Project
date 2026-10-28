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

| P | LUT-limited copies, baseline → new | FF-limited copies, baseline → new | BRAM-limited copies | DSP-limited copies | Ideal overall copies, baseline → new | Limiting resource |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 705 → 836 | 1,644 → 1,572 | 114 | 1,755 | 114 → 114 | BRAM |
| 2 | 506 → 568 | 1,288 → 1,243 | 99 | 722 | 99 → 99 | BRAM |
| 4 | 327 → 353 | 852 → 832 | 81 | 372 | 81 → 81 | BRAM |
| 8 | 188 → 197 | 506 → 499 | 66 | 192 | 66 → 66 | BRAM |
| 16 | 106 → 109 | 292 → 290 | 53 | 96 | 53 → 53 | BRAM |

The extra 97 FFs per instance reduce FF-only replication capacity slightly, but FFs remain far from the limiting resource. LUT savings increase LUT-only capacity. Since BRAM use did not change, the ideal overall copy count does not increase at any measured P.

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
